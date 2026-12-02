"""Fast parallel /data/train/extra/ pool builder & schema normalizer for Group B (`sr-42`).

Key discoveries verified on /data/train/extra/ (2026-12-02 00:40 UTC):
  1. `b2` & `b5` are 0% `<think>` agents (spamming `think` tool) -> strictly excluded in curated pools.
  2. `c11`, `c12`, `c8` (11.83B tok, ~6.0B resolved=1, 100% `<think>`, multilingual) share the EXACT
     `<tool_call>` + `str_replace_editor` + `bash({"command": ...})` JSON schema as `/data/train`.
     A 1-line lossless replacement (`"name": "bash"` -> `"name": "execute_bash"`) aligns >96% of calls.
  3. `b1`, `b4`, `c11`, `c12` are language-sorted in gzip (100% Python for the first ~55% of bytes),
     whereas `b3` and `c8` are shuffled multilingual (~75% Go/TS/JS/Rust/Java/PHP) from byte 0.
  4. All pools strictly exclude `val_repo_keys` so internal unseen-repo validation remains 100% disjoint.
"""

import collections
import json
import os
import re
import time
import numpy as np
import pyarrow as pa


_RE_REPO = re.compile(rb'"repo_key"\s*:\s*"([^"]+)"')
_RE_RES = re.compile(rb'"resolved"\s*:\s*([0-9-]+|null|true|false)')
_RE_LANG = re.compile(rb'"language"\s*:\s*"([^"]+)"')
_RE_SYS_BLOCK = re.compile(r"<\|start_header_id\|>system<\|end_header_id\|>.*?<\|eot_id\|>", re.DOTALL)


def extract_sys_block(text: str) -> str:
    """Extract canonical `<|start_header_id|>system...<|eot_id|>` header from a `/data/train` session."""
    if not text:
        return ""
    m = _RE_SYS_BLOCK.search(text[:20000])
    return m.group(0) if m else ""


def _parse_res_fast(raw_hdr: bytes) -> int:
    m = _RE_RES.search(raw_hdr)
    if not m:
        return -1
    v = m.group(1)
    if v in (b"1", b"true"):
        return 1
    if v in (b"0", b"false"):
        return 0
    return -1


def normalize_c_schema_text(txt: str, repo_key: str = "", target_sys_block: str = "") -> str:
    """Lossless 4-rule deterministic OpenHandsNorm for c11/c12/c8:
      1. `bash` -> `execute_bash` (identical `{"command": ...}` arguments)
      2. `<tool_response>OBSERVATION:\\n` -> `<tool_response>`
      3. `/testbed` -> `/workspace/<org>__<repo>__1.0` (derived from `repo_key`)
      4. System prompt block -> `/data/train`'s exact OpenHands system prompt header (extracted at runtime).
    Note: leaves `submit` untouched because `submit` takes `{}` while OpenHands `finish` takes `{"message": ...}`.
    """
    if target_sys_block and txt.startswith("<|start_header_id|>system<|end_header_id|>"):
        end_i = txt.find("<|eot_id|>")
        if 0 < end_i < 16384:
            txt = target_sys_block + txt[end_i + 10:]
    if '"name": "bash"' in txt:
        txt = txt.replace('<tool_call>\n{"name": "bash",', '<tool_call>\n{"name": "execute_bash",')
        txt = txt.replace('<tool_call>{"name": "bash",', '<tool_call>{"name": "execute_bash",')
    if "<tool_response>OBSERVATION:\n" in txt:
        txt = txt.replace("<tool_response>OBSERVATION:\n", "<tool_response>")
    if "/testbed" in txt:
        ws_name = (repo_key.replace("_", "__", 1) + "__1.0") if repo_key else "repo__1.0"
        txt = txt.replace("/testbed", f"/workspace/{ws_name}")
    return txt


def strip_bos_eos(txt: str) -> str:
    if txt.startswith("<|begin_of_text|>"):
        txt = txt[17:]
    if txt.endswith("<|end_of_text|>"):
        txt = txt[:-15]
    return txt


# Pool definitions: each pool is built independently on a rank and saved to shared_dir as memmaps.
# Each entry in `sources` is (subset_name, frac_of_target_toks, require_res1, require_think, norm_c, lang_filter)
# lang_filter: None (any), "non_py" (prefer non-python), "py" (python only)
POOL_SPECS = {
    "a": {
        "sources": [
            ("a", 1.00, True, True, False, None),
        ],
    },
    "ab_raw": {
        # Unfiltered a+b1..b5 matching real corpus proportions (~10% a + 90% b1..b5, no res1/<think> filter)
        "sources": [
            ("a",  0.10, False, False, False, None),
            ("b1", 0.18, False, False, False, None),
            ("b2", 0.18, False, False, False, None),
            ("b3", 0.18, False, False, False, None),
            ("b4", 0.18, False, False, False, None),
            ("b5", 0.18, False, False, False, None),
        ],
    },
    "b_good_seq": {
        # Curated res=1 + <think>, sequential byte-0 from b1, b4, b3 (excludes b2/b5)
        "sources": [
            ("b1", 0.40, True, True, False, None),
            ("b4", 0.40, True, True, False, None),
            ("b3", 0.20, True, True, False, None),
        ],
    },
    "b_good_ml": {
        # Curated res=1 + <think>, multilingual-balanced (b3 non-py + b1/b4 py)
        "sources": [
            ("b3", 0.50, True, True, False, "non_py"),
            ("b1", 0.25, True, True, False, None),
            ("b4", 0.25, True, True, False, None),
        ],
    },
    "c_norm_seq": {
        # Schema-normalized c11/c12/c8 (res=1, <think>, bash->execute_bash), sequential byte-0
        "sources": [
            ("c11", 0.40, True, True, True, None),
            ("c12", 0.40, True, True, True, None),
            ("c8",  0.20, True, True, True, None),
        ],
    },
    "c_norm_ml": {
        # Schema-normalized c11/c12/c8 (res=1, <think>, bash->execute_bash), multilingual-balanced
        "sources": [
            ("c8",  0.50, True, True, True, "non_py"),
            ("c11", 0.25, True, True, True, None),
            ("c12", 0.25, True, True, True, None),
        ],
    },
}


def build_single_pool(
    pool_name: str,
    extra_root: str,
    ctok,
    tagger,
    val_repo_keys: set,
    target_tokens: int,
    out_dir: str,
    num_threads: int = 4,
    max_wall_s: float = 45.0,
    target_sys_block: str = "",
) -> dict:
    """Stream-filter, optionally schema-normalize, encode, and tag one /data/train/extra pool."""
    t0 = time.perf_counter()
    spec = POOL_SPECS[pool_name]
    bos_id, eos_id = ctok.bos_id, ctok.eos_id

    all_toks = []
    all_cats = []
    all_offs = []
    cur_pos = 0
    lang_counts = collections.Counter()
    repos_seen = set()
    n_res1 = 0
    n_think = 0
    n_docs = 0
    n_args_toks = 0

    for sub_name, frac, req_res1, req_think, norm_c, lang_flt in spec["sources"]:
        sub_target = max(16_384, int(round(target_tokens * frac)))
        path = os.path.join(extra_root, sub_name, "sessions.jsonl.gz")
        if not os.path.exists(path):
            continue
        sub_toks = 0
        batch_sz = 4 if sub_target < 1_000_000 else 32
        batch_texts = []
        batch_meta = []

        def _flush_batch():
            nonlocal cur_pos, sub_toks, n_docs, n_args_toks
            if not batch_texts:
                return
            enc_list = ctok.encode_batch(batch_texts, num_threads=num_threads)
            for ids, (res_v, lg, rk, has_thk) in zip(enc_list, batch_meta):
                n_i = len(ids) + 2
                arr = np.empty(n_i, dtype=np.uint32)
                arr[0] = bos_id
                if ids:
                    arr[1:1 + len(ids)] = ids
                arr[n_i - 1] = eos_id
                ids_no_eos = np.asarray(arr[:n_i - 1], dtype=np.int64)
                cats = tagger.tag_session_slice(ids_no_eos, 0, n_i)
                n_args_toks += int(np.count_nonzero((cats == 6) | (cats == 7)))
                all_toks.append(arr)
                all_cats.append(cats)
                all_offs.append((cur_pos, cur_pos + n_i))
                cur_pos += n_i
                sub_toks += n_i
                n_docs += 1
                lang_counts[lg] += 1
                if rk:
                    repos_seen.add(rk)
            batch_texts.clear()
            batch_meta.clear()

        try:
            with pa.input_stream(path, compression="gzip", buffer_size=8 << 20) as s:
                buf = b""
                while sub_toks < sub_target and (time.perf_counter() - t0) < max_wall_s:
                    ch = s.read(4 << 20)
                    if not ch:
                        break
                    buf += ch
                    parts = buf.split(b"\n")
                    buf = parts.pop()
                    for ln in parts:
                        if not ln:
                            continue
                        hdr = ln[:1024]
                        # Fast byte pre-filter BEFORE json.loads
                        res_v = _parse_res_fast(hdr)
                        if req_res1 and res_v != 1:
                            continue
                        mr = _RE_REPO.search(hdr)
                        rk = mr.group(1).decode("utf-8", errors="ignore") if mr else ""
                        if rk and rk in val_repo_keys:
                            continue
                        ml = _RE_LANG.search(hdr)
                        lg = ml.group(1).decode("utf-8", errors="ignore").lower() if ml else "?"
                        if lang_flt == "non_py" and lg == "python":
                            continue
                        if lang_flt == "py" and lg != "python":
                            continue
                        if req_think and (b"<think>" not in ln):
                            continue
                        try:
                            obj = json.loads(ln)
                        except Exception:
                            continue
                        txt = obj.get("text", "")
                        if not txt or len(txt) < 128:
                            continue
                        has_thk = ("<think>" in txt)
                        if req_think and not has_thk:
                            continue
                        txt = strip_bos_eos(txt)
                        if norm_c:
                            rk_obj = obj.get("repo_key") or rk
                            txt = normalize_c_schema_text(txt, repo_key=rk_obj, target_sys_block=target_sys_block)
                        if res_v == 1:
                            n_res1 += 1
                        if has_thk:
                            n_think += 1
                        batch_texts.append(txt)
                        batch_meta.append((res_v, lg, rk, has_thk))
                        if len(batch_texts) >= batch_sz:
                            _flush_batch()
                            if sub_toks >= sub_target or (time.perf_counter() - t0) >= max_wall_s:
                                break
                _flush_batch()
        except Exception as e:
            print(f"[extra_pool {pool_name}] warn on {sub_name}: {e}", flush=True)

    tok_cat = np.concatenate(all_toks) if all_toks else np.zeros(0, dtype=np.uint32)
    cat_cat = np.concatenate(all_cats) if all_cats else np.zeros(0, dtype=np.uint8)
    offs_np = np.asarray(all_offs, dtype=np.int64) if all_offs else np.zeros((0, 2), dtype=np.int64)

    tok_cat.tofile(os.path.join(out_dir, f"ep_{pool_name}_toks.bin"))
    cat_cat.tofile(os.path.join(out_dir, f"ep_{pool_name}_cats.bin"))
    np.save(os.path.join(out_dir, f"ep_{pool_name}_offs.npy"), offs_np)

    dt = time.perf_counter() - t0
    stats = {
        "pool": pool_name,
        "docs": int(n_docs),
        "tokens": int(len(tok_cat)),
        "repos": int(len(repos_seen)),
        "res1_pct": round(100.0 * n_res1 / max(1, n_docs), 1),
        "think_pct": round(100.0 * n_think / max(1, n_docs), 1),
        "args_tok_pct": round(100.0 * n_args_toks / max(1, len(tok_cat)), 2),
        "top_langs": dict(lang_counts.most_common(5)),
        "wall_s": round(dt, 2),
    }
    return stats


def load_concat_pools(pool_names: list, shared_dir: str):
    """Load and concatenate one or more pre-built extra pools into contiguous arrays + offsets."""
    tok_parts, cat_parts, off_parts = [], [], []
    cur = 0
    for pn in pool_names:
        tp = os.path.join(shared_dir, f"ep_{pn}_toks.bin")
        cp = os.path.join(shared_dir, f"ep_{pn}_cats.bin")
        op = os.path.join(shared_dir, f"ep_{pn}_offs.npy")
        if not os.path.exists(tp):
            continue
        t = np.fromfile(tp, dtype=np.uint32)
        c = np.fromfile(cp, dtype=np.uint8)
        o = np.load(op)
        if len(t) == 0 or len(o) == 0:
            continue
        tok_parts.append(t)
        cat_parts.append(c)
        off_parts.append(o + cur)
        cur += len(t)
    if not tok_parts:
        return np.zeros(0, dtype=np.uint32), np.zeros(0, dtype=np.uint8), np.zeros((0, 2), dtype=np.int64)
    return np.concatenate(tok_parts), np.concatenate(cat_parts), np.concatenate(off_parts, axis=0)
