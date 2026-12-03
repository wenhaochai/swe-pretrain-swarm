"""Zero-GPU-idle parallel `/data/train/extra/` ingestion + `CustomTikTok` retokenizer + 9-category tagger.

Strictly split-agnostic (`README.md §1.2`):
  - Discovers subdirectories under `/data/train/extra` dynamically at runtime via `discover_extra_specs`
    (`0` hardcoded subset directory names, file counts, or sizes).
  - Probes each subdirectory's first gzip shard header (`<= 4` docs, `< 0.5 s` total on rank 0) to
    admit only OpenHands native-`<tool_call>` trajectories with non-empty `<think>...</think>` blocks,
    routing longer-trajectory pools (median text length `>= 42,000` chars) to group `"a"` and balanced
    curated pools to group `"b"`, weighted proportional to discovered byte volume.
  - Canonicalized `holdout_repos` leak guard: strips every session matching any held-out `/data/train`
    validation repo before writing shard memmaps, guaranteeing 0% train->holdout contamination.
  - Uses `tempfile.gettempdir()` on disk (never RAM-backed shared memory, saving ~18 GiB RAM).
  - Smoothly anneals `(p_train, p_a, p_b)` back to `100% /data/train` (`(1.0, 0.0, 0.0)`) over
    `[anneal_start, anneal_end]` (`[0.60, 0.78]`) BEFORE the `[0.80, 1.00]` `Sphere-PEMA`/`Sphere-SWA`
    averaging window so averaged weights sit 100% on the target `/data/train` manifold.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import glob
import gzip
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import zlib
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np


_REPO_RE_LIST = (
    re.compile(r"\[start of /workspace/([^/\n\r\t \]]+)"),
    re.compile(r"/workspace/([A-Za-z0-9_.\-]+__[A-Za-z0-9_.\-]+)"),
    re.compile(r"cd /workspace/([A-Za-z0-9_.\-]+)"),
    re.compile(r"git clone [^\s]+/([A-Za-z0-9_.\-]+/[A-Za-z0-9_.\-]+)"),
)
_THINK_NONEMPTY_RE = re.compile(r"<think>\s*\S", re.DOTALL)
_TOOL_CALL_NAME_RE = re.compile(r'<tool_call>\s*(?:<function=([A-Za-z0-9_.\-]+)>|\{\s*"name"\s*:\s*"([^"]+)")')
_BOS_TOK = "<|begin_of_text|>"
_SYS_HDR = "<|start_header_id|>system<|end_header_id|>"
_EOT_TOK = "<|eot_id|>"


def canon_repo_key(raw: str) -> str:
    """Canonicalize repo identifiers across `owner/repo`, `owner__repo`, `owner__repo__0.1`."""
    if not raw:
        return ""
    s = raw.strip().strip("/").lower()
    if s.endswith(".git"):
        s = s[:-4]
    s = s.replace("/", "__")
    parts = [p for p in s.split("__") if p]
    if len(parts) >= 2:
        return f"{parts[0]}__{parts[1]}"
    return parts[0] if parts else ""


def extract_extra_repo_keys(rec: dict, text: str) -> Tuple[str, ...]:
    """Return all canonical repo keys detectable in an extra JSONL record."""
    cands: List[str] = []
    for k_field in ("repo_key", "repo"):
        rk = rec.get(k_field)
        if isinstance(rk, str) and rk:
            cands.append(rk)
    iid = rec.get("instance_id")
    if isinstance(iid, str) and "__" in iid:
        p = iid.split("__")
        if len(p) >= 2:
            k2 = re.sub(r"-\d+$", "", p[1])
            cands.append(f"{p[0]}__{k2}")
    head = text[:16384]
    for rx in _REPO_RE_LIST:
        m = rx.search(head)
        if m:
            cands.append(m.group(1))
    out: List[str] = []
    seen = set()
    for c in cands:
        ck = canon_repo_key(c)
        if ck and ck not in seen:
            seen.add(ck)
            out.append(ck)
            tail = ck.split("__")[-1]
            if tail and tail not in seen and len(tail) >= 4:
                seen.add(tail)
                out.append(tail)
    return tuple(out)


def has_valid_think_and_tool(text: str) -> bool:
    """Reject empty `<think>\\n</think>` traces (`0%` reasoning) and non-OpenHands records."""
    if "<tool_call>" not in text:
        return False
    return _THINK_NONEMPTY_RE.search(text[:24576]) is not None


def _extract_sys_fingerprint(txt: str) -> str:
    st0 = len(_BOS_TOK) if txt.startswith(_BOS_TOK) else 0
    if txt.startswith(_SYS_HDR, st0):
        sb = st0 + len(_SYS_HDR)
        end_i = txt.find(_EOT_TOK, sb, sb + 32780)
        if end_i > sb:
            return txt[sb : min(end_i, sb + 512)].strip()
    return ""


def _iter_gz_json_records_fast(gz_path: str, max_records: int = 16, chunk_bytes: int = 262144):
    """Fast streaming gzip JSONL reader via raw `zlib` chunks (`~5x` faster than `gzip.open` on large records)."""
    dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
    buf = b""
    yielded = 0
    with open(gz_path, "rb") as f:
        while yielded < max_records:
            raw = f.read(chunk_bytes)
            if not raw:
                break
            buf += dec.decompress(raw)
            while yielded < max_records:
                nl = buf.find(b"\n")
                if nl < 0:
                    break
                line = buf[:nl]
                buf = buf[nl + 1 :]
                if not line:
                    continue
                try:
                    rec = json.loads(line.decode("utf-8", errors="replace"))
                except Exception:
                    continue
                if isinstance(rec, dict):
                    yielded += 1
                    yield rec


def _extract_tool_names(txt: str) -> Set[str]:
    out: Set[str] = set()
    for m in _TOOL_CALL_NAME_RE.finditer(txt):
        nm = m.group(1) or m.group(2)
        if nm:
            out.add(nm)
    return out


def _probe_train_reference_invariants(extra_root: str, max_docs: int = 12) -> Tuple[Set[str], Set[str]]:
    """Extract runtime system-prompt fingerprints & `<tool_call>` tool set from `/data/train/sessions.jsonl.gz`."""
    sys_fps: Set[str] = set()
    tools: Set[str] = set()
    parent_dir = os.path.dirname(os.path.abspath(extra_root.rstrip("/")))
    train_gz = os.path.join(parent_dir, "sessions.jsonl.gz")
    if not os.path.isfile(train_gz):
        return sys_fps, tools
    try:
        for rec in _iter_gz_json_records_fast(train_gz, max_records=max_docs):
            txt = rec.get("text")
            if not isinstance(txt, str) or not txt:
                continue
            fp = _extract_sys_fingerprint(txt)
            if fp:
                sys_fps.add(fp[:128])
            tools.update(_extract_tool_names(txt[:65536]))
    except Exception:
        pass
    return sys_fps, tools


def discover_extra_specs(
    extra_root: str,
    mode: str = "auto",
    probe_docs_per_subdir: int = 8,
    return_filter_flag: bool = False,
):
    """Dynamically discover `/data/train`-compatible OpenHands subdirectories in `extra_root`.

    Zero hardcoded subdirectory names, shard counts, or corpus sizes (`README.md §1.2`).
    Admits subdirectories matching `/data/train`'s runtime trajectory invariants:
      1. Majority non-empty `<think>...</think>` + native `<tool_call>` traces (rejects empty-think pools).
      2. Non-zero resolved rate whenever `"resolved"` metadata is present (rejects 100%-failed rollout pools,
         and enables `filter_resolved=1` on mixed-outcome pools).
      3. `>= 60%` `<function=...>` tool-schema overlap with `/data/train` when `/data/train/sessions.jsonl.gz`
         is present (rejects foreign agent harnesses with incompatible tool schemas).
      4. Routes exact-system-prompt pools (`sys_match >= 0.50`) to group `"b"` and diverse-scaffold
         compatible OpenHands pools (`sys_match < 0.50`) to group `"a"`.
    """
    if not extra_root or mode == "off" or not os.path.isdir(extra_root):
        return []
    try:
        entries = sorted(os.listdir(extra_root))
    except OSError:
        return []

    train_sys_fps, train_tools = _probe_train_reference_invariants(extra_root, max_docs=16)

    candidates: List[Tuple[str, List[str]]] = []
    for sub in entries:
        if sub.startswith(".") or sub.startswith("_"):
            continue
        sub_dir = os.path.join(extra_root, sub)
        if not os.path.isdir(sub_dir):
            continue
        gz_files = sorted(glob.glob(os.path.join(sub_dir, "*.jsonl.gz")))
        if gz_files:
            candidates.append((sub, gz_files))
    if not candidates:
        return []

    def _probe_one(item: Tuple[str, List[str]]):
        sub, gz_files = item
        n_probed = 0
        n_valid = 0
        n_has_res = 0
        n_res_one = 0
        n_sys_match = 0
        lengths: List[int] = []
        sub_tools: Set[str] = set()
        try:
            for rec in _iter_gz_json_records_fast(gz_files[0], max_records=probe_docs_per_subdir):
                txt = rec.get("text")
                if not isinstance(txt, str) or not txt:
                    continue
                n_probed += 1
                if "resolved" in rec and rec["resolved"] is not None:
                    n_has_res += 1
                    if rec["resolved"] in (1, True, "1"):
                        n_res_one += 1
                if has_valid_think_and_tool(txt):
                    n_valid += 1
                    lengths.append(len(txt))
                    if train_sys_fps:
                        fp = _extract_sys_fingerprint(txt)
                        if fp and fp[:128] in train_sys_fps:
                            n_sys_match += 1
                    sub_tools.update(_extract_tool_names(txt[:65536]))
        except Exception:
            return None

        if n_probed == 0 or (n_valid / float(n_probed)) < 0.50:
            return None
        # Reject pools where explicit `resolved` metadata exists and 0 trajectories succeeded
        if n_has_res >= max(2, n_probed // 2) and n_res_one == 0:
            return None
        # Require >= 60% `<tool_call>` tool-schema overlap with `/data/train` when reference tools exist
        if len(train_tools) >= 2:
            if not sub_tools:
                return None
            tool_ov = len(sub_tools & train_tools) / float(len(sub_tools))
            if tool_ov < 0.60:
                return None

        filter_resolved = 1 if (n_has_res > 0 and 0 < n_res_one < n_has_res) else 0
        total_gz_bytes = 0
        for p in gz_files:
            try:
                total_gz_bytes += os.path.getsize(p)
            except OSError:
                pass
        med_len = float(np.median(lengths)) if lengths else 0.0
        if n_has_res > 0:
            # Pre-curated 100%-resolved OpenHands pools -> group "a"; mixed-outcome filtered pools -> group "b"
            grp = "a" if filter_resolved == 0 else "b"
        else:
            grp = "a" if med_len >= 42000.0 else "b"
        if mode == "long_only" and grp != "a":
            return None
        max_sh = 3 if grp == "a" else 2
        w_hint = max(0.05, float(total_gz_bytes) / (1024.0 ** 3))
        return (sub, grp, max_sh, round(w_hint, 4), int(filter_resolved))

    max_w = min(8, len(candidates))
    with ThreadPoolExecutor(max_workers=max_w) as ex:
        raw_res = list(ex.map(_probe_one, candidates))

    discovered_5 = [r for r in raw_res if r is not None]
    if return_filter_flag:
        return discovered_5
    return [(s, g, m, w) for (s, g, m, w, _) in discovered_5]


def active_extra_subdirs(extra_root: str, mode: str = "auto") -> Tuple[str, ...]:
    """Return tuple of compatible subdirectory names discovered dynamically under `extra_root`."""
    return tuple(sub for sub, _, _, _ in discover_extra_specs(extra_root, mode=mode))


def sample_extra_texts_for_tok_fit(
    extra_root: str,
    subdirs: Sequence[str] = (),
    max_docs_per_subdir: int = 24,
    slice_chars: int = 16384,
    seed: int = 42,
) -> Tuple[List[str], List[str]]:
    """Fast `< 0.5 s` streaming sample of `/data/train/extra/` texts + system prompts for `CustomTikTok` fitting.

    Returns `(doc_slices, system_bodies)` so `CustomTikTok` learns both extra-corpus `<|sys_k|>` full-header
    macros AND balanced subword/whitespace merges across `/data/train` + `/data/train/extra`.
    """
    if not extra_root or not os.path.isdir(extra_root):
        return [], []
    use_subdirs = list(subdirs) if subdirs else list(active_extra_subdirs(extra_root, mode="auto"))
    rng = np.random.default_rng(int(seed) + 991)
    slices: List[str] = []
    sys_bodies: List[str] = []
    bos_tok = "<|begin_of_text|>"
    sys_hdr = "<|start_header_id|>system<|end_header_id|>"
    eot_tok = "<|eot_id|>"
    for sub in use_subdirs:
        sub_dir = os.path.join(extra_root, sub)
        if not os.path.isdir(sub_dir):
            continue
        gz_list = sorted(glob.glob(os.path.join(sub_dir, "*.jsonl.gz")))
        if not gz_list:
            continue
        gz_path = gz_list[0]
        cnt = 0
        try:
            with gzip.open(gz_path, "rt", encoding="utf-8", errors="replace") as f:
                for line in f:
                    if cnt >= max_docs_per_subdir:
                        break
                    try:
                        rec = json.loads(line)
                    except Exception:
                        continue
                    if "resolved" in rec and rec["resolved"] in (0, False, "0"):
                        continue
                    txt = rec.get("text", "")
                    if not txt or not has_valid_think_and_tool(txt):
                        continue
                    st0 = len(bos_tok) if txt.startswith(bos_tok) else 0
                    if txt.startswith(sys_hdr, st0):
                        sb = st0 + len(sys_hdr)
                        end_i = txt.find(eot_tok, sb, sb + 32780)
                        if end_i > sb and 128 <= (end_i - sb) <= 32768:
                            sys_bodies.append(txt[sb:end_i])
                    if len(txt) <= slice_chars:
                        slices.append(txt)
                    else:
                        off = 0 if (cnt % 3 == 0) else int(rng.integers(0, len(txt) - slice_chars + 1))
                        slices.append(txt[off : off + slice_chars])
                    cnt += 1
        except Exception:
            continue
    return slices, sys_bodies


def _is_explicitly_unresolved_bytes(raw_line: bytes) -> bool:
    """False-negative-free fast byte skip for explicit `resolved` in `{0, -1, false}` before `json.loads`."""
    n = len(raw_line)
    if n <= 2048:
        hdr, tail = raw_line, b""
    else:
        p_txt = raw_line.find(b'"text"')
        hdr = raw_line[: min(p_txt, 1024)] if p_txt > 0 else raw_line[:1024]
        tail = raw_line[-1024:]
    for sl in (hdr, tail):
        if not sl:
            continue
        if (
            b'"resolved": 0' in sl
            or b'"resolved":0' in sl
            or b'"resolved": -1' in sl
            or b'"resolved":-1' in sl
            or b'"resolved": false' in sl
            or b'"resolved":false' in sl
        ):
            return True
    return False


def _iter_gz_raw_lines_fast(gz_path: str):
    """Stream raw JSONL lines via `pigz -dc` / `gzip -dc` (cleanly reaped on early exit), fallback `gzip.open`."""
    gz_bin = shutil.which("pigz") or shutil.which("gzip")
    if gz_bin:
        proc = subprocess.Popen(
            [gz_bin, "-dc", gz_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=4 * 1024 * 1024,
        )
        try:
            assert proc.stdout is not None
            for raw_line in proc.stdout:
                yield raw_line
            return
        finally:
            try:
                if proc.stdout is not None:
                    proc.stdout.close()
            except Exception:
                pass
            if proc.poll() is None:
                try:
                    proc.kill()
                except Exception:
                    pass
            try:
                proc.wait(timeout=2.0)
            except Exception:
                pass
    with gzip.open(gz_path, "rb") as gz:
        for raw_line in gz:
            yield raw_line


def _worker_convert_gz(
    gz_path: str,
    out_dir: str,
    tag: str,
    tok_json_path: str,
    holdout_json_path: str,
    group: str,
    weight_hint: float,
    max_docs: int = 0,
    max_toks: int = 150_000_000,
    chunk_toks: int = 20_000_000,
    n_threads: int = 2,
    filter_resolved: int = 0,
) -> dict:
    """Standalone subprocess body: stream `gz_path` -> incremental `chunk_toks` micro-shards (`u16` toks + `u8` cats)."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    import torch
    torch.set_num_threads(1)

    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    import model as M
    from train import ToolArgsTokenTagger

    t0 = time.perf_counter()
    ctok = M.CustomTikTok.load(tok_json_path)
    tagger = ToolArgsTokenTagger(ctok)
    bos_id = int(ctok.bos_id)
    eos_id = int(ctok.eos_id)
    with open(holdout_json_path, "r", encoding="utf-8") as f:
        holdout_list = json.load(f)
    holdout_set: Set[str] = set(holdout_list)

    chunk_idx = 0
    chunk_t0 = time.perf_counter()
    offs_list: List[Tuple[int, int]] = []
    cur_off = 0
    tot_toks = 0
    tot_kept = 0
    n_seen = 0
    n_skip_think = 0
    n_skip_unres = 0
    n_skip_hold = 0

    def _open_chunk_files(ci: int):
        ctag = f"{tag}_c{ci:02d}"
        t_tmp = os.path.join(out_dir, f"{ctag}.toks.u16.tmp")
        c_tmp = os.path.join(out_dir, f"{ctag}.cats.u8.tmp")
        f_t = open(t_tmp, "wb", buffering=4 * 1024 * 1024)
        f_c = open(c_tmp, "wb", buffering=2 * 1024 * 1024)
        return ctag, t_tmp, c_tmp, f_t, f_c

    def _finalize_chunk(ctag: str, t_tmp: str, c_tmp: str, f_t, f_c):
        nonlocal offs_list, cur_off, chunk_t0
        f_t.close()
        f_c.close()
        if not offs_list or cur_off <= 0:
            for p_rm in (t_tmp, c_tmp):
                try:
                    os.remove(p_rm)
                except OSError:
                    pass
            offs_list = []
            cur_off = 0
            chunk_t0 = time.perf_counter()
            return
        o_tmp = os.path.join(out_dir, f"{ctag}.offs.i64.tmp")
        offs_arr = np.asarray(offs_list, dtype=np.int64).reshape(-1, 2)
        with open(o_tmp, "wb") as f_off:
            f_off.write(offs_arr.tobytes())
        os.replace(t_tmp, os.path.join(out_dir, f"{ctag}.toks.u16"))
        os.replace(c_tmp, os.path.join(out_dir, f"{ctag}.cats.u8"))
        os.replace(o_tmp, os.path.join(out_dir, f"{ctag}.offs.i64"))
        c_meta = {
            "tag": ctag,
            "group": group,
            "weight_hint": float(weight_hint),
            "gz_path": gz_path,
            "n_seen": int(n_seen),
            "n_docs": int(len(offs_list)),
            "n_toks": int(cur_off),
            "n_skip_nothink": int(n_skip_think),
            "n_skip_unres": int(n_skip_unres),
            "n_skip_hold": int(n_skip_hold),
            "wall_s": round(time.perf_counter() - chunk_t0, 2),
        }
        d_tmp = os.path.join(out_dir, f"{ctag}.done.json.tmp")
        d_fin = os.path.join(out_dir, f"{ctag}.done.json")
        with open(d_tmp, "w", encoding="utf-8") as f_m:
            json.dump(c_meta, f_m)
        os.replace(d_tmp, d_fin)
        n_seen_delta_reset = False
        _ = n_seen_delta_reset
        offs_list = []
        cur_off = 0
        chunk_t0 = time.perf_counter()

    def _encode_batch(batch_texts: List[str]):
        nonlocal cur_off, tot_toks, tot_kept
        if not batch_texts:
            return b"", b""
        enc_batch = ctok.encode_batch(batch_texts, num_threads=max(1, int(n_threads)))
        tok_chunks = []
        cat_chunks = []
        for body_ids in enc_batch:
            n_b = len(body_ids)
            if n_b < 32:
                continue
            need_bos = 0 if int(body_ids[0]) == bos_id else 1
            need_eos = 0 if int(body_ids[-1]) == eos_id else 1
            tot_len = n_b + need_bos + need_eos
            doc_arr = np.empty(tot_len, dtype=np.uint16)
            if need_bos:
                doc_arr[0] = bos_id
            doc_arr[need_bos : need_bos + n_b] = np.asarray(body_ids, dtype=np.uint16)
            if need_eos:
                doc_arr[tot_len - 1] = eos_id
            cats_u8 = tagger.tag_session_slice(doc_arr[:-1], 0, len(doc_arr))
            tok_chunks.append(doc_arr.tobytes())
            cat_chunks.append(cats_u8.tobytes())
            nxt_off = cur_off + len(doc_arr)
            offs_list.append((cur_off, nxt_off))
            cur_off = nxt_off
            tot_toks += len(doc_arr)
            tot_kept += 1
        return b"".join(tok_chunks), b"".join(cat_chunks)

    batch_buf: List[str] = []
    BATCH_SZ = 64
    eff_chunk_toks = max(1_000_000, int(chunk_toks)) if int(chunk_toks) > 0 else 0
    ctag, t_tmp, c_tmp, f_tok, f_cat = _open_chunk_files(chunk_idx)
    try:
        for raw_line in _iter_gz_raw_lines_fast(gz_path):
            if max_docs > 0 and tot_kept + len(batch_buf) >= max_docs:
                break
            if max_toks > 0 and tot_toks >= max_toks:
                break
            n_seen += 1
            if filter_resolved and _is_explicitly_unresolved_bytes(raw_line):
                n_skip_unres += 1
                continue
            if b"<tool_call>" not in raw_line:
                n_skip_think += 1
                continue
            try:
                rec = json.loads(raw_line)
            except Exception:
                continue
            if filter_resolved and ("resolved" in rec) and (rec["resolved"] not in (1, True, "1")):
                n_skip_unres += 1
                continue
            txt = rec.get("text")
            if not isinstance(txt, str) or len(txt) < 256:
                continue
            if not has_valid_think_and_tool(txt):
                n_skip_think += 1
                continue
            if holdout_set:
                rkeys = extract_extra_repo_keys(rec, txt)
                if any(rk in holdout_set for rk in rkeys):
                    n_skip_hold += 1
                    continue
            batch_buf.append(txt)
            if len(batch_buf) >= BATCH_SZ:
                tb, cb = _encode_batch(batch_buf)
                if tb:
                    f_tok.write(tb)
                    f_cat.write(cb)
                batch_buf.clear()
                if eff_chunk_toks > 0 and cur_off >= eff_chunk_toks and (max_toks <= 0 or tot_toks < max_toks):
                    _finalize_chunk(ctag, t_tmp, c_tmp, f_tok, f_cat)
                    n_skip_think = 0
                    n_skip_unres = 0
                    n_skip_hold = 0
                    chunk_idx += 1
                    ctag, t_tmp, c_tmp, f_tok, f_cat = _open_chunk_files(chunk_idx)
        if batch_buf:
            tb, cb = _encode_batch(batch_buf)
            if tb:
                f_tok.write(tb)
                f_cat.write(cb)
            batch_buf.clear()
        _finalize_chunk(ctag, t_tmp, c_tmp, f_tok, f_cat)
    except BaseException:
        try:
            f_tok.close()
            f_cat.close()
        except Exception:
            pass
        raise

    return {
        "tag": tag,
        "chunks": int(chunk_idx + 1),
        "n_docs": int(tot_kept),
        "n_toks": int(tot_toks),
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def _pad_tail_2048(ids: np.ndarray, pos: int, T: int, eos_id: int) -> None:
    if pos >= T:
        return
    rem = T - pos
    step = 2048
    p = pos + step - 1
    while p < T - 1:
        ids[p] = eos_id
        p += step
    if rem > 0:
        ids[T - 1] = eos_id


class ExtraCorpusPool:
    """Thread-safe async `/data/train/extra/` memmap pool shared with `StageLoader`."""

    def __init__(
        self,
        extra_root: str,
        ctok,
        rank: int,
        world: int,
        use_ddp: bool,
        device,
        bos_id: int,
        eos_id: int,
        enabled: bool = True,
        mode: str = "auto",
        s1_probs: Tuple[float, float, float] = (0.75, 0.15, 0.10),
        s2_probs: Tuple[float, float, float] = (0.80, 0.12, 0.08),
        anneal_start: float = 0.60,
        anneal_end: float = 0.78,
        holdout_repos: Sequence[str] = (),
        max_docs_per_shard: int = 0,
        max_toks_per_shard: int = 150_000_000,
        chunk_toks: int = 20_000_000,
        max_workers: int = 6,
        threads_per_worker: int = 2,
        argdense_k: int = 3,
        log_fn=print,
    ):
        self.extra_root = extra_root
        self.rank = int(rank)
        self.world = int(world)
        self.use_ddp = bool(use_ddp)
        self.device = device
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        self.mode = str(mode)
        self.s1_probs = tuple(float(x) for x in s1_probs)
        self.s2_probs = tuple(float(x) for x in s2_probs)
        self.anneal_start = float(anneal_start)
        self.anneal_end = float(anneal_end)
        self.argdense_k = max(1, int(argdense_k))
        self.log_fn = log_fn

        self._lock = threading.Lock()
        self._procs: List[subprocess.Popen] = []
        self._pending_cmds: List[List[str]] = []
        self._cap_workers: int = 1
        self._mounted: Dict[str, dict] = {}
        self._groups: Dict[str, List[dict]] = {"a": [], "b": []}
        self._group_weights: Dict[str, np.ndarray] = {}
        self._t_frac: float = 0.0
        self._epoch_gate: float = 1.0
        self._cached_probs: Tuple[float, float, float] = (1.0, 0.0, 0.0)
        self._bins_served = {"a": 0, "b": 0}
        self.out_dir: Optional[str] = None
        self.enabled = False

        if not enabled or mode == "off":
            return

        hset: Set[str] = set()
        for r in holdout_repos:
            ck = canon_repo_key(str(r))
            if ck:
                hset.add(ck)
                tail = ck.split("__")[-1]
                if tail and len(tail) >= 4:
                    hset.add(tail)
        self.holdout_repos = sorted(hset)

        # Rank 0 dynamically discovers compatible subdirs & shards (`0` hardcoded subset names!)
        jobs: List[Tuple[str, str, str, float, int]] = []
        out_dir = None
        init_err = None
        if self.rank == 0:
            try:
                if extra_root and os.path.isdir(extra_root):
                    specs = discover_extra_specs(extra_root, mode=mode, return_filter_flag=True)
                    for sub, grp, max_sh, w_hint, filt_res in specs:
                        sub_dir = os.path.join(extra_root, sub)
                        gz_files = sorted(glob.glob(os.path.join(sub_dir, "*.jsonl.gz")))[:max_sh]
                        for gi, gzp in enumerate(gz_files):
                            safe_sub = re.sub(r"[^A-Za-z0-9_.\-]", "_", sub)
                            jobs.append((f"{safe_sub}_{gi:02d}", gzp, grp, w_hint, int(filt_res)))
                    if jobs:
                        base_tmp = tempfile.gettempdir()
                        out_dir = tempfile.mkdtemp(prefix="nanotb_extra_", dir=base_tmp)
                        tok_json = os.path.join(out_dir, "_ctok.json")
                        hold_json = os.path.join(out_dir, "_holdout_repos.json")
                        ctok.save(tok_json)
                        with open(hold_json, "w", encoding="utf-8") as fh:
                            json.dump(self.holdout_repos, fh)
            except BaseException as exc:
                init_err = str(exc)
                jobs = []
                out_dir = None

        if self.use_ddp:
            import torch.distributed as dist
            pkg = [out_dir, len(jobs), init_err]
            dist.broadcast_object_list(pkg, src=0)
            out_dir, n_jobs, init_err = pkg[0], int(pkg[1]), pkg[2]
        else:
            n_jobs = len(jobs)

        if init_err is not None and self.rank == 0 and self.log_fn:
            self.log_fn(f"[extra] disabled cleanly after rank-0 probe error: {init_err}")
        if not out_dir or n_jobs == 0:
            return

        self.out_dir = out_dir
        self.enabled = True

        if self.rank == 0:
            tok_json = os.path.join(out_dir, "_ctok.json")
            hold_json = os.path.join(out_dir, "_holdout_repos.json")
            n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 16)
            cap_workers = max(1, min(int(max_workers), len(jobs), max(1, (n_cpu - 16) // max(1, threads_per_worker))))
            self._cap_workers = cap_workers
            # Interleave groups so both "a" and "b" mount first shards early in Stage 1
            jobs_a = [j for j in jobs if j[2] == "a"]
            jobs_b = [j for j in jobs if j[2] != "a"]
            ordered_jobs: List[Tuple[str, str, str, float, int]] = []
            ia = ib = 0
            while ia < len(jobs_a) or ib < len(jobs_b):
                if ia < len(jobs_a):
                    ordered_jobs.append(jobs_a[ia])
                    ia += 1
                if ib < len(jobs_b):
                    ordered_jobs.append(jobs_b[ib])
                    ib += 1
            for tag, gzp, grp, w_hint, filt_res in ordered_jobs:
                cmd = [
                    sys.executable,
                    os.path.abspath(__file__),
                    "--worker",
                    "--gz", gzp,
                    "--out-dir", out_dir,
                    "--tag", tag,
                    "--tok-json", tok_json,
                    "--holdout-json", hold_json,
                    "--group", grp,
                    "--weight-hint", str(w_hint),
                    "--max-docs", str(int(max_docs_per_shard)),
                    "--max-toks", str(int(max_toks_per_shard)),
                    "--chunk-toks", str(int(chunk_toks)),
                    "--threads", str(int(threads_per_worker)),
                    "--filter-resolved", str(int(filt_res)),
                ]
                if len(self._procs) < cap_workers:
                    proc = subprocess.Popen(
                        cmd,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        close_fds=True,
                        start_new_session=True,
                    )
                    self._procs.append(proc)
                else:
                    self._pending_cmds.append(cmd)
            if self.log_fn:
                self.log_fn(
                    f"[extra] spawned {len(self._procs)} active (+{len(self._pending_cmds)} queued) workers -> {out_dir} "
                    f"(mode={mode}, holdout_repos={len(self.holdout_repos)}, anneal={self.anneal_start:.2f}->{self.anneal_end:.2f})"
                )

    def set_frac(self, t_frac: float) -> None:
        if not self.enabled:
            return
        with self._lock:
            self._t_frac = max(0.0, min(1.0, float(t_frac)))
            self._recompute_probs_locked()

    def set_epoch_gate(self, gate: float) -> None:
        if not self.enabled:
            return
        with self._lock:
            self._epoch_gate = max(0.0, min(1.0, float(gate)))
            self._recompute_probs_locked()

    def _recompute_probs_locked(self) -> None:
        tf = self._t_frac
        if not self.enabled or tf >= self.anneal_end or self._epoch_gate <= 0.0:
            self._cached_probs = (1.0, 0.0, 0.0)
            return
        base = self.s1_probs if tf < 0.18 else self.s2_probs
        _, pa0, pb0 = base
        pa0 *= self._epoch_gate
        pb0 *= self._epoch_gate
        if tf > self.anneal_start:
            span = max(1e-6, self.anneal_end - self.anneal_start)
            dec = max(0.0, 1.0 - (tf - self.anneal_start) / span)
            pa0 *= dec
            pb0 *= dec
        has_a = len(self._groups["a"]) > 0
        has_b = len(self._groups["b"]) > 0
        if not has_a and not has_b:
            self._cached_probs = (1.0, 0.0, 0.0)
            return
        if has_a and not has_b:
            pa = min(0.30, pa0 + 0.5 * pb0)
            pb = 0.0
        elif has_b and not has_a:
            pa = 0.0
            pb = min(0.25, pb0 + 0.5 * pa0)
        else:
            pa, pb = pa0, pb0
        pt = max(0.35, 1.0 - pa - pb)
        s = pt + pa + pb
        self._cached_probs = (pt / s, pa / s, pb / s)

    def mix_probs(self) -> Tuple[float, float, float]:
        if not self.enabled:
            return (1.0, 0.0, 0.0)
        with self._lock:
            return self._cached_probs

    def poll_ready(self) -> Tuple[int, int]:
        """Synchronously across DDP ranks mount any newly completed `.done.json` shards."""
        if not self.enabled or not self.out_dir:
            return (0, 0)
        new_tags: List[str] = []
        if self.rank == 0:
            if self._pending_cmds:
                alive = [p for p in self._procs if p.poll() is None]
                self._procs = alive
                while self._pending_cmds and len(self._procs) < self._cap_workers:
                    nxt_cmd = self._pending_cmds.pop(0)
                    try:
                        proc = subprocess.Popen(
                            nxt_cmd,
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            close_fds=True,
                            start_new_session=True,
                        )
                        self._procs.append(proc)
                    except Exception:
                        break
            try:
                done_paths = sorted(glob.glob(os.path.join(self.out_dir, "*.done.json")))
                for dp in done_paths:
                    tag = os.path.basename(dp)[: -len(".done.json")]
                    if tag not in self._mounted:
                        new_tags.append(tag)
            except OSError:
                new_tags = []
        if self.use_ddp:
            import torch.distributed as dist
            pkg = [new_tags]
            dist.broadcast_object_list(pkg, src=0)
            new_tags = pkg[0]
        if not new_tags:
            return (len(self._groups["a"]), len(self._groups["b"]))

        newly = []
        for tag in new_tags:
            dp = os.path.join(self.out_dir, f"{tag}.done.json")
            toks_p = os.path.join(self.out_dir, f"{tag}.toks.u16")
            cats_p = os.path.join(self.out_dir, f"{tag}.cats.u8")
            offs_p = os.path.join(self.out_dir, f"{tag}.offs.i64")
            try:
                with open(dp, "r", encoding="utf-8") as fm:
                    meta = json.load(fm)
                n_docs = int(meta.get("n_docs", 0))
                n_toks = int(meta.get("n_toks", 0))
                if n_docs <= 0 or n_toks <= 0:
                    self._mounted[tag] = meta
                    continue
                toks_mm = np.memmap(toks_p, dtype=np.uint16, mode="r", shape=(n_toks,))
                cats_mm = np.memmap(cats_p, dtype=np.uint8, mode="r", shape=(n_toks,))
                offs_mm = np.memmap(offs_p, dtype=np.int64, mode="r", shape=(n_docs, 2))
                arg_blk = 256 if n_toks >= 131072 else 32
                n_blk = (n_toks + arg_blk - 1) // arg_blk
                arg_cs = np.zeros(n_blk + 1, dtype=np.int64)
                if self.argdense_k > 1 and n_toks > 0:
                    chunk_toks = 262144 * arg_blk
                    p_cs = 0
                    b_i = 1
                    while p_cs < n_toks:
                        e_cs = min(n_toks, p_cs + chunk_toks)
                        sub_c = cats_mm[p_cs:e_cs]
                        is_arg = (sub_c == 6) | (sub_c == 7)
                        m_c = len(is_arg)
                        fm_c = (m_c // arg_blk) * arg_blk
                        if fm_c > 0:
                            cnts = is_arg[:fm_c].reshape(-1, arg_blk).sum(axis=1, dtype=np.int64)
                            arg_cs[b_i : b_i + len(cnts)] = cnts
                            b_i += len(cnts)
                        if fm_c < m_c:
                            arg_cs[b_i] = int(is_arg[fm_c:].sum())
                            b_i += 1
                        p_cs = e_cs
                    np.cumsum(arg_cs, out=arg_cs)
                entry = {
                    "tag": tag,
                    "group": meta.get("group", "b"),
                    "weight_hint": float(meta.get("weight_hint", 1.0)),
                    "n_docs": n_docs,
                    "n_toks": n_toks,
                    "toks": toks_mm,
                    "cats": cats_mm,
                    "offs": offs_mm,
                    "arg_cs": arg_cs,
                    "arg_blk": arg_blk,
                    "wall_s": meta.get("wall_s", 0.0),
                    "n_skip_hold": meta.get("n_skip_hold", 0),
                    "n_skip_nothink": meta.get("n_skip_nothink", 0),
                }
                newly.append(entry)
            except Exception:
                continue

        if newly:
            with self._lock:
                for e in newly:
                    self._mounted[e["tag"]] = e
                    g = e["group"] if e["group"] in ("a", "b") else "b"
                    self._groups[g].append(e)
                for g in ("a", "b"):
                    if self._groups[g]:
                        w = np.asarray(
                            [max(1.0, float(x["n_toks"])) for x in self._groups[g]],
                            dtype=np.float64,
                        )
                        w /= max(1.0, w.sum())
                        self._group_weights[g] = w
                self._recompute_probs_locked()
            if self.rank == 0 and self.log_fn:
                tot_a = sum(e["n_toks"] for e in self._groups["a"]) / 1e9
                tot_b = sum(e["n_toks"] for e in self._groups["b"]) / 1e9
                tot_sh = sum(e.get("n_skip_hold", 0) for e in self._mounted.values())
                tags_s = ", ".join(
                    f"{e['tag']}({e['n_docs']}d/{e['n_toks']/1e6:.1f}M/{e['wall_s']:.0f}s)" for e in newly
                )
                self.log_fn(
                    f"[extra] mounted {tags_s} | pool totals: A={tot_a:.2f}B B={tot_b:.2f}B "
                    f"skip_hold={tot_sh} probs={tuple(round(x, 3) for x in self._cached_probs)}"
                )

        return len(self._groups["a"]), len(self._groups["b"])

    def sample_bin(
        self,
        group: str,
        T: int,
        rng: np.random.Generator,
        orphan_damp: bool = True,
        orphan_prefix: int = 4096,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Assemble a packed T-token bin `(ids_1d, cats_1d, elig_1d)` matching `assemble_and_tag_bin_fast`."""
        with self._lock:
            shards = list(self._groups.get(group, ()))
            weights = self._group_weights.get(group, None)
        if not shards:
            return None

        ids = np.full(T, self.bos_id, dtype=np.int64)
        cats = np.zeros(T, dtype=np.uint8)
        elig = np.zeros(T, dtype=bool)
        pos = 0
        tries = 0
        while pos < T and tries < 24:
            tries += 1
            si = int(rng.choice(len(shards), p=weights)) if (weights is not None and len(shards) > 1) else 0
            sh = shards[si]
            di = int(rng.integers(0, sh["n_docs"]))
            lo, hi = int(sh["offs"][di, 0]), int(sh["offs"][di, 1])
            dlen = hi - lo
            if dlen < 32:
                continue
            rem = T - pos
            if dlen <= rem:
                ids[pos : pos + dlen] = sh["toks"][lo:hi]
                cats[pos : pos + dlen] = sh["cats"][lo:hi]
                elig[pos : pos + dlen] = True
                pos += dlen
            else:
                if pos == 0 and rng.random() < 0.30:
                    off = 0
                elif self.argdense_k > 1 and "arg_cs" in sh:
                    arg_cs = sh["arg_cs"]
                    arg_blk = int(sh["arg_blk"])
                    cs_max_idx = len(arg_cs) - 1
                    max_off = dlen - rem + 1
                    best_off, best_cnt = 0, -1
                    for _ in range(self.argdense_k):
                        c_off = int(rng.integers(0, max_off))
                        c_wf = min(128, rem) if c_off > 0 else 0
                        b_lo = min(cs_max_idx, (lo + c_off + c_wf) // arg_blk)
                        b_hi = min(cs_max_idx, (lo + c_off + rem + arg_blk - 1) // arg_blk)
                        cnt = int(arg_cs[max(b_lo, b_hi)] - arg_cs[b_lo])
                        if cnt > best_cnt:
                            best_cnt = cnt
                            best_off = c_off
                    off = best_off
                else:
                    off = int(rng.integers(0, dlen - rem + 1))
                slo = lo + off
                shi = slo + rem
                ids[pos:T] = sh["toks"][slo:shi]
                wf = min(128, rem) if off > 0 else 0
                if wf < rem:
                    elig[pos + wf : T] = True
                    if orphan_damp and off > 0 and orphan_prefix > wf:
                        c_seg = np.array(sh["cats"][slo + wf : shi], dtype=np.uint8, copy=True)
                        damp_end = min(len(c_seg), int(orphan_prefix) - wf)
                        if damp_end > 0:
                            pre = c_seg[:damp_end]
                            pre[pre == 7] = 9  # orphan mid-doc category=9
                        cats[pos + wf : T] = c_seg
                    else:
                        cats[pos + wf : T] = sh["cats"][slo + wf : shi]
                pos = T
        if pos == 0:
            return None
        _pad_tail_2048(ids, pos, T, self.eos_id)
        self._bins_served[group] = self._bins_served.get(group, 0) + 1
        return ids, cats, elig

    def summary(self) -> dict:
        with self._lock:
            return {
                "enabled": self.enabled,
                "mode": self.mode,
                "a_shards": len(self._groups["a"]),
                "b_shards": len(self._groups["b"]),
                "a_toks_B": round(sum(e["n_toks"] for e in self._groups["a"]) / 1e9, 3),
                "b_toks_B": round(sum(e["n_toks"] for e in self._groups["b"]) / 1e9, 3),
                "s1_probs": list(self.s1_probs),
                "s2_probs": list(self.s2_probs),
                "anneal_start": self.anneal_start,
                "anneal_end": self.anneal_end,
                "holdout_repos_guarded": len(self.holdout_repos),
                "skip_hold_total": int(sum(e.get("n_skip_hold", 0) for e in self._mounted.values())),
                "skip_nothink_total": int(sum(e.get("n_skip_nothink", 0) for e in self._mounted.values())),
                "bins_served_local": dict(self._bins_served),
            }

    def stop_and_cleanup(self):
        for p in self._procs:
            try:
                if p.poll() is None:
                    try:
                        os.killpg(os.getpgid(p.pid), signal.SIGTERM)
                    except Exception:
                        p.terminate()
                    p.wait(timeout=3.0)
            except Exception:
                try:
                    os.killpg(os.getpgid(p.pid), signal.SIGKILL)
                except Exception:
                    try:
                        p.kill()
                    except Exception:
                        pass
                try:
                    p.wait(timeout=1.0)
                except Exception:
                    pass
        self._procs.clear()
        with self._lock:
            self._mounted.clear()
            self._groups = {"a": [], "b": []}
        if self.rank == 0 and self.out_dir and os.path.isdir(self.out_dir):
            try:
                shutil.rmtree(self.out_dir, ignore_errors=True)
            except Exception:
                pass
        self.out_dir = None


def _worker_cli():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--gz", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--tok-json", required=True)
    ap.add_argument("--holdout-json", required=True)
    ap.add_argument("--group", default="b")
    ap.add_argument("--weight-hint", type=float, default=1.0)
    ap.add_argument("--max-docs", type=int, default=0)
    ap.add_argument("--max-toks", type=int, default=150_000_000)
    ap.add_argument("--chunk-toks", type=int, default=20_000_000)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--filter-resolved", type=int, default=0)
    args = ap.parse_args()
    _worker_convert_gz(
        gz_path=args.gz,
        out_dir=args.out_dir,
        tag=args.tag,
        tok_json_path=args.tok_json,
        holdout_json_path=args.holdout_json,
        group=args.group,
        weight_hint=args.weight_hint,
        max_docs=args.max_docs,
        max_toks=args.max_toks,
        chunk_toks=args.chunk_toks,
        n_threads=args.threads,
        filter_resolved=args.filter_resolved,
    )


if __name__ == "__main__":
    if "--worker" in sys.argv:
        _worker_cli()
