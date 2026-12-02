"""Zero-Idle Async RNPM + 5-Rule OpenHandsNorm `/data/train/extra/` Streamer (`extra_streamer.py`).

Streams, repo-novelty-filters (RNPM), OpenHands-normalizes, tokenizes, and pretags curated
`<think>` trajectories from `/data/train/extra/` in lightweight background `spawn` CPU workers
(zero `torch`/`triton`/CUDA imports; 100% safe after CUDA/NCCL init).

Key innovations:
  1. **RNPM (Repo-Novelty Prioritized Mixing)**:
     Uses runtime `/data/train` `repo_key` counts (`train_repo_counts`) to tier incoming extra repos:
       - Tier-R0 (unseen in `/data/train`): high cap (fills coverage gaps, e.g. <private> new repos in `extra/a`).
       - Tier-R1 (rare in `/data/train`, <=20 sessions): medium cap (rescues under-represented repos in `b3/c8`).
       - Tier-R2 (saturated in `/data/train`, >20 sessions): tight cap (prevents mono-repo flooding).
     Strict `exclude_repos` check drops any held-out `val_res1` repo before tokenization.
  2. **5-Rule Runtime OpenHandsNorm (`extra/c8`, `c12`, `c11`)**:
     Uses the `/data/train` OpenHands system prompt extracted at runtime (Rule 3 compliant):
       (1) Replace `<|start_header_id|>system<|end_header_id|>...<|eot_id|>` with `/data/train` system block.
       (2) `<tool_call>\n{"name": "bash",` -> `<tool_call>\n{"name": "execute_bash",`
       (3) `<tool_call>\n{"name": "submit",` -> `<tool_call>\n{"name": "finish",`
       (4) `<tool_response>OBSERVATION:\n` -> `<tool_response>`
       (5) `/testbed` -> `/workspace/{repo_key_with_double_underscore}__1.0`
  3. **Zero-Torch Fast Workers**:
     Imports only stdlib + `numpy` + `tiktoken` + `atomic_tagger` (+ `pyarrow` if available) and uses
     `encode_batch(..., num_threads=2)` + `AtomicThinkMixin` with `canon_lut.npy` saved by rank 0.
"""
import base64
import json
import multiprocessing as mp
import os
import re
import sys
import time
import traceback

import numpy as np


_VER_SUFFIX_RE = re.compile(r"__\d+(?:\.\d+)*$")


def canon_repo_key(s: str) -> str:
    """Canonicalizes `/data/train` (`org/repo`, `org__repo__1.0`) and `extra/*` (`org_repo`) keys."""
    if not s:
        return ""
    s = _VER_SUFFIX_RE.sub("", str(s).strip().lower())
    return s.replace("/", "_").replace("__", "_")


_BOS_MARK = "<|begin_of_text|>"
_EOS_MARK = "<|end_of_text|>"
_SYS_HDR = "<|start_header_id|>system<|end_header_id|>"
_EOT_MARK = "<|eot_id|>"
_BASH_OLD = '<tool_call>\n{"name": "bash",'
_BASH_NEW = '<tool_call>\n{"name": "execute_bash",'
_SUBMIT_OLD = '<tool_call>\n{"name": "submit",'
_SUBMIT_NEW = '<tool_call>\n{"name": "finish",'
_OBS_OLD = "<tool_response>OBSERVATION:\n"
_OBS_NEW = "<tool_response>"


class _LiteTikTok:
    """Zero-torch lightweight CopyTikTok loader for `spawn` CPU worker subprocesses."""

    def __init__(self, tok_path: str):
        import tiktoken

        with open(tok_path, "r", encoding="utf-8") as f:
            d = json.load(f)
        mergeable_ranks = {}
        for idx, b64 in enumerate(d["tokens_b64"]):
            if b64 is not None:
                mergeable_ranks[base64.b64decode(b64)] = idx
        special_tokens = {k: int(v) for k, v in d["special_tokens"].items()}
        system_bodies = {str(k): int(v) for k, v in (d.get("system_bodies") or {}).items()}
        self.vocab_size = int(d["vocab_size"])
        self.bos_id = int(d["bos_id"])
        self.eos_id = int(d["eos_id"])
        self.mergeable_ranks = mergeable_ranks
        self.special_tokens = special_tokens
        self.system_bodies = system_bodies
        self._enc = tiktoken.Encoding(
            name="copy_tiktok_lite",
            pat_str=d["pat_str"],
            mergeable_ranks=mergeable_ranks,
            special_tokens=special_tokens,
        )
        pb = [b""] * self.vocab_size
        for b_seq, idx in mergeable_ranks.items():
            pb[idx] = b_seq
        for s, idx in special_tokens.items():
            pb[idx] = s.encode("utf-8")
        for body, idx in system_bodies.items():
            pb[idx] = body.encode("utf-8")
        self._header_ids = self._enc.encode(_SYS_HDR, allowed_special="all")
        self.pb = pb
        self.pb_lens = np.array([len(b) for b in pb], dtype=np.int32)

    def _split_system(self, text: str):
        bos = "<|begin_of_text|>"
        start = len(bos) if text.startswith(bos) else 0
        if self.system_bodies and text.startswith(_SYS_HDR, start):
            start_body = start + len(_SYS_HDR)
            end = text.find(_EOT_MARK, start_body, start_body + 32780)
            if end >= 0:
                idx = self.system_bodies.get(text[start_body:end])
                if idx is not None:
                    prefix = ([self.bos_id] if start else []) + self._header_ids + [idx]
                    return prefix, text[end:]
        return [], text

    def encode(self, text: str) -> list[int]:
        prefix, rest = self._split_system(text)
        return prefix + self._enc.encode(rest, allowed_special="all")

    def encode_batch(self, texts: list[str], num_threads: int = 2) -> list[list[int]]:
        if not texts:
            return []
        pref, rest = zip(*(self._split_system(text) for text in texts))
        tails = self._enc.encode_batch(list(rest), num_threads=max(1, int(num_threads)), allowed_special="all")
        return [p + t for p, t in zip(pref, tails)]

    def token_to_id(self, s: str):
        if s in self.special_tokens:
            return self.special_tokens[s]
        return self.mergeable_ranks.get(s.encode("utf-8"))


class _LiteBaseTagger:
    """Base fields required by `AtomicThinkMixin` without importing `torch` or `train.py`."""

    def __init__(self, tok: _LiteTikTok, canon_lut: np.ndarray):
        self.pb = tok.pb
        self.pb_lens = tok.pb_lens
        self.sh_id = tok.token_to_id("<|start_header_id|>")
        self.eh_id = tok.token_to_id("<|end_header_id|>")
        self.eot_id = tok.token_to_id("<|eot_id|>")
        self.asst_ids = tok.encode("assistant")
        self.user_ids = tok.encode("user")
        self.sys_ids = tok.encode("system")
        self.canon_lut = canon_lut
        self.enabled = (
            self.sh_id is not None
            and self.eh_id is not None
            and self.eot_id is not None
            and len(self.asst_ids) >= 1
        )

    @staticmethod
    def _match_role(ids, p: int, role_ids, eh_id: int) -> bool:
        rl = len(role_ids)
        if rl == 0 or p + 1 + rl >= len(ids):
            return False
        if ids[p + 1] != role_ids[0] or ids[p + 1 + rl] != eh_id:
            return False
        if rl > 1:
            for k in range(1, rl):
                if ids[p + 1 + k] != role_ids[k]:
                    return False
        return True


def _build_lite_tagger(tok: _LiteTikTok, canon_lut: np.ndarray):
    from atomic_tagger import AtomicThinkMixin

    class _LiteAtomicTagger(AtomicThinkMixin, _LiteBaseTagger):
        def __init__(self, t, clut):
            _LiteBaseTagger.__init__(self, t, clut)
            self.think_open = t.token_to_id("<think>")
            self.think_close = t.token_to_id("</think>")
            self.lf = t.token_to_id("\n")
            self.slow = np.array([not p or b"<" in p for p in t.pb], dtype=bool)

    return _LiteAtomicTagger(tok, canon_lut)


def apply_openhands_norm(txt: str, repo_key: str, oh_sys_block: str) -> str:
    """5-rule deterministic OpenHands schema normalization for `extra/c8`, `c12`, `c11`."""
    if oh_sys_block and txt.startswith(_SYS_HDR):
        eot_pos = txt.find(_EOT_MARK)
        if 0 < eot_pos < 16384:
            txt = oh_sys_block + txt[eot_pos + len(_EOT_MARK):]
    if _BASH_OLD in txt:
        txt = txt.replace(_BASH_OLD, _BASH_NEW)
    if _SUBMIT_OLD in txt:
        txt = txt.replace(_SUBMIT_OLD, _SUBMIT_NEW)
    if _OBS_OLD in txt:
        txt = txt.replace(_OBS_OLD, _OBS_NEW)
    if "/testbed" in txt:
        if repo_key:
            ws_dir = f"/workspace/{repo_key.replace('_', '__', 1)}__1.0"
        else:
            ws_dir = "/workspace/repo"
        txt = txt.replace("/testbed", ws_dir)
    return txt


def apply_extra_a_norm(txt: str, repo_key: str, oh_sys_block: str) -> str:
    """Deterministic schema normalization for `extra/a` (sr-23 #a41f302 fix).

    `extra/a` uses a 9,564-char `<SECURITY_RISK_ASSESSMENT>` system prompt and
    `/workspace/<short_repo>` paths instead of `/data/train`'s 8,109-char OpenHands
    system prompt and `/workspace/<org>__<short_repo>__1.0` paths (verified 200/200).
    """
    if oh_sys_block and txt.startswith(_SYS_HDR):
        eot_pos = txt.find(_EOT_MARK)
        if 0 < eot_pos < 16384:
            txt = oh_sys_block + txt[eot_pos + len(_EOT_MARK):]
    if repo_key and "_" in repo_key:
        org, short = repo_key.split("_", 1)
        if short:
            old_ws = f"/workspace/{short}"
            if old_ws in txt:
                new_ws = f"/workspace/{org}__{short}__1.0"
                txt = re.sub(
                    rf"/workspace/{re.escape(short)}(?=[/\s.,;:'\"`\)\]]|$)",
                    new_ws,
                    txt,
                )
    return txt


def mask_empty_finish_args_(
    arr: np.ndarray,
    c_arr: np.ndarray,
    pb: list[bytes],
    lbrace_mask: np.ndarray | None = None,
) -> int:
    """In-place zero-weight (`cat=1`) mask for empty `{"name": "finish", "arguments": {}}` spans.

    100% of `extra/a` sessions end with empty `finish{}` arguments, whereas 100% of
    `/data/train` `finish` calls have non-empty `{"message": "..."}` arguments.
    Handles both unmerged (`{`, `}`, `}`) and merged (`{}`, ` {}`, `{}}`) BPE tokens
    regardless of whether the tagger labeled a merged `{}}` token as `cat=5` or `cat=6`.
    """
    n = len(c_arr)
    if n < 8:
        return 0
    if lbrace_mask is None:
        lbrace_mask = np.array([b"{" in p for p in pb], dtype=bool)
    cand = np.nonzero(((c_arr == 5) | (c_arr == 6) | (c_arr == 7) | (c_arr == 9)) & lbrace_mask[arr])[0]
    if len(cand) == 0:
        return 0
    masked = 0
    for k_np in cand:
        k = int(k_np)
        if c_arr[k] == 1:
            continue
        look_end = min(n, k + 4)
        fwd = b"".join(pb[int(arr[j])] for j in range(k, look_end))
        if b"{}" not in fwd:
            continue
        p0 = max(0, k - 32)
        ctx = b"".join(pb[int(arr[j])] for j in range(p0, k))
        if b'"finish"' not in ctx or b'"arguments"' not in ctx:
            continue
        # Advance across the empty `{}` / `{}}` brace tokens only (never across `<` or newline text).
        e = k + 1
        while e < look_end:
            tok_b = pb[int(arr[e])]
            if tok_b and all(ch in (123, 125, 32, 9) for ch in tok_b):
                e += 1
            else:
                break
        c_arr[k:e] = 1
        masked += (e - k)
    return masked


def _open_gz_stream(path: str):
    """Fast streaming gzip reader (prefers `pyarrow.input_stream`, falls back to `gzip.open`)."""
    try:
        import pyarrow as pa
        return pa.input_stream(path), True
    except Exception:
        import gzip
        return gzip.open(path, "rb"), False


def _flush_shard(
    extra_dir: str,
    tier: str,
    worker_id: int,
    shard_idx: int,
    tok_parts: list,
    cat_parts: list,
    doc_lens: list,
) -> tuple[str, int, int]:
    """Atomically writes `.u16`, `.u8`, and `.offs.npy` (commit marker written LAST)."""
    stem = f"{tier}_{worker_id:02d}_{shard_idx:04d}"
    u16_tmp = os.path.join(extra_dir, f".{stem}.u16.tmp")
    u8_tmp = os.path.join(extra_dir, f".{stem}.u8.tmp")
    off_tmp = os.path.join(extra_dir, f".{stem}.offs.npy.tmp")
    u16_dst = os.path.join(extra_dir, f"{stem}.u16")
    u8_dst = os.path.join(extra_dir, f"{stem}.u8")
    off_dst = os.path.join(extra_dir, f"{stem}.offs.npy")

    toks_cat = np.concatenate(tok_parts)
    cats_cat = np.concatenate(cat_parts)
    lens_arr = np.asarray(doc_lens, dtype=np.int64)
    ends = np.cumsum(lens_arr, dtype=np.int64)
    starts = np.empty_like(ends)
    starts[0] = 0
    if len(ends) > 1:
        starts[1:] = ends[:-1]
    offs = np.stack([starts, ends], axis=1)

    with open(u16_tmp, "wb") as ft:
        ft.write(toks_cat.tobytes())
    with open(u8_tmp, "wb") as fc:
        fc.write(cats_cat.tobytes())
    with open(off_tmp, "wb") as fo:
        np.save(fo, offs)

    os.replace(u16_tmp, u16_dst)
    os.replace(u8_tmp, u8_dst)
    os.replace(off_tmp, off_dst)
    return stem, int(len(doc_lens)), int(len(toks_cat))


def _extra_worker_main(
    worker_id: int,
    tier: str,
    gz_specs: list[tuple[str, bool]],
    tok_path: str,
    canon_lut_path: str,
    oh_sys_path: str,
    extra_dir: str,
    exclude_repos: list[str],
    train_repo_counts: dict[str, int],
    rnpm_caps: tuple[int, int, int],
    require_resolved: bool,
    require_think: bool,
    shard_toks: int,
    max_toks: int,
    stop_event,
    here_dir: str,
):
    """Background `spawn` worker: stream-decompress, RNPM-filter, OpenHandsNorm, batch-tokenize, tag, flush."""
    try:
        if here_dir and here_dir not in sys.path:
            sys.path.insert(0, here_dir)
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

        ctok = _LiteTikTok(tok_path)
        canon_lut = np.load(canon_lut_path)
        tagger = _build_lite_tagger(ctok, canon_lut)
        oh_sys_block = ""
        if oh_sys_path and os.path.isfile(oh_sys_path):
            with open(oh_sys_path, "r", encoding="utf-8") as f:
                oh_sys_block = f.read()

        bos_id, eos_id = int(ctok.bos_id), int(ctok.eos_id)
        lbrace_mask = np.array([b"{" in p for p in ctok.pb], dtype=bool)
        excl = set(exclude_repos)
        cap_new, cap_rare, cap_sat = int(rnpm_caps[0]), int(rnpm_caps[1]), int(rnpm_caps[2])
        seen_repo: dict[str, int] = {}

        tok_parts: list[np.ndarray] = []
        cat_parts: list[np.ndarray] = []
        doc_lens: list[int] = []
        buf_toks = 0
        total_toks = 0
        shard_idx = 0
        pending_texts: list[str] = []

        def _process_pending():
            nonlocal buf_toks, total_toks, shard_idx
            if not pending_texts:
                return
            id_lists = ctok.encode_batch(pending_texts, num_threads=2)
            pending_texts.clear()
            for ids in id_lists:
                n_ids = len(ids)
                if n_ids < 16:
                    continue
                n_i = n_ids + 2
                arr = np.empty(n_i, dtype=np.uint16)
                arr[0] = bos_id
                arr[1:-1] = ids
                arr[-1] = eos_id
                c_arr = tagger.tag_session_slice(np.asarray(arr[:-1], dtype=np.int64), 0, n_i)
                mask_empty_finish_args_(arr, c_arr, ctok.pb, lbrace_mask)
                tok_parts.append(arr)
                cat_parts.append(c_arr)
                doc_lens.append(n_i)
                buf_toks += n_i
                total_toks += n_i
                if buf_toks >= shard_toks:
                    _flush_shard(extra_dir, tier, worker_id, shard_idx, tok_parts, cat_parts, doc_lens)
                    shard_idx += 1
                    tok_parts.clear()
                    cat_parts.clear()
                    doc_lens.clear()
                    buf_toks = 0

        def _accept_line(ln: bytes, norm_oh: bool):
            # 180-byte JSON header fast-filter: reject res=0 / held-out / over-cap Tier-R2 in ~1 us
            # before full json.loads on ~170 KB `"text"` body (defeats Python-sorted heads of b4/c12).
            p_txt = ln.find(b'"text":', 0, 512)
            rk_raw = ""
            rk_canon = ""
            if p_txt > 0:
                hdr_bytes = ln[:p_txt]
                if require_resolved and (
                    b'"resolved": 1' not in hdr_bytes
                    and b'"resolved":1' not in hdr_bytes
                    and b'"resolved": true' not in hdr_bytes
                    and b'"resolved":true' not in hdr_bytes
                ):
                    return
                try:
                    hdr = json.loads(hdr_bytes.rstrip(b", \t") + b"}")
                except Exception:
                    hdr = None
                if isinstance(hdr, dict):
                    if require_resolved and hdr.get("resolved") not in (1, True):
                        return
                    rk_raw = str(hdr.get("repo_key") or hdr.get("repo") or "")
                    rk_canon = canon_repo_key(rk_raw)
                    if rk_canon:
                        if rk_canon in excl:
                            return
                        tr_cnt = train_repo_counts.get(rk_canon, 0)
                        cap = cap_new if tr_cnt == 0 else (cap_rare if tr_cnt <= 20 else cap_sat)
                        if cap >= 0 and seen_repo.get(rk_canon, 0) >= cap:
                            return
            try:
                obj = json.loads(ln)
            except Exception:
                return
            if require_resolved and obj.get("resolved") not in (1, True):
                return
            if not rk_raw:
                rk_raw = str(obj.get("repo_key") or obj.get("repo") or "")
                rk_canon = canon_repo_key(rk_raw)
            if rk_canon:
                if rk_canon in excl:
                    return
                tr_cnt = train_repo_counts.get(rk_canon, 0)
                cap = cap_new if tr_cnt == 0 else (cap_rare if tr_cnt <= 20 else cap_sat)
                if cap >= 0:
                    cur = seen_repo.get(rk_canon, 0)
                    if cur >= cap:
                        return
            txt = obj.get("text")
            if not txt or len(txt) < 64:
                return
            if require_think and "<think>" not in txt:
                return
            if rk_canon:
                seen_repo[rk_canon] = seen_repo.get(rk_canon, 0) + 1
            if txt.startswith(_BOS_MARK):
                txt = txt[len(_BOS_MARK):]
            if txt.endswith(_EOS_MARK):
                txt = txt[:-len(_EOS_MARK)]
            if norm_oh:
                txt = apply_openhands_norm(txt, rk_raw or rk_canon, oh_sys_block)
            elif tier == "a":
                txt = apply_extra_a_norm(txt, rk_raw or rk_canon, oh_sys_block)
            pending_texts.append(txt)
            if len(pending_texts) >= 24:
                _process_pending()

        for gz_path, norm_oh in gz_specs:
            if stop_event.is_set() or (max_toks > 0 and total_toks >= max_toks):
                break
            if not os.path.isfile(gz_path):
                continue
            raw, _is_pa = _open_gz_stream(gz_path)
            try:
                buf = b""
                while not stop_event.is_set() and (max_toks <= 0 or total_toks < max_toks):
                    chunk = raw.read(1 << 20)
                    if not chunk:
                        break
                    buf += chunk
                    lines = buf.split(b"\n")
                    buf = lines[-1]
                    for ln in lines[:-1]:
                        if stop_event.is_set() or (max_toks > 0 and total_toks >= max_toks):
                            break
                        if ln:
                            _accept_line(ln, norm_oh)
                if buf and not stop_event.is_set() and (max_toks <= 0 or total_toks < max_toks):
                    _accept_line(buf, norm_oh)
                _process_pending()
            finally:
                try:
                    raw.close()
                except Exception:
                    pass

        if tok_parts and not stop_event.is_set():
            _flush_shard(extra_dir, tier, worker_id, shard_idx, tok_parts, cat_parts, doc_lens)
    except Exception:
        traceback.print_exc()


class AsyncExtraStreamer:
    """Rank-0 manager for background lightweight `spawn` `/data/train/extra/` shard workers."""

    def __init__(
        self,
        data_dir: str,
        tok_path: str,
        canon_lut: np.ndarray,
        oh_sys_block: str,
        extra_dir: str,
        exclude_repos: set[str],
        train_repo_counts: dict[str, int],
        shard_toks: int = 12_000_000,
        max_toks_scale: float = 1.0,
        enable_b: bool = True,
        enable_c: bool = True,
        max_workers: int = 4,
    ):
        self.extra_dir = extra_dir
        self.ctx = mp.get_context("spawn")
        self.stop_event = self.ctx.Event()
        self.procs: list = []
        self.seen_stems: set[str] = set()
        self.t_start = time.perf_counter()

        extra_root = os.path.join(data_dir, "train", "extra")
        if not os.path.isdir(extra_root):
            extra_root = os.path.join(data_dir, "extra")
        if not os.path.isdir(extra_root):
            return
        os.makedirs(extra_dir, exist_ok=True)

        canon_lut_path = os.path.join(extra_dir, "_canon_lut.npy")
        np.save(canon_lut_path, np.asarray(canon_lut, dtype=np.int64))
        oh_sys_path = os.path.join(extra_dir, "_oh_sys_prompt.txt")
        with open(oh_sys_path, "w", encoding="utf-8") as f:
            f.write(oh_sys_block or "")

        excl_list = sorted({canon_repo_key(r) for r in exclude_repos if r} - {""})
        tr_counts: dict[str, int] = {}
        for k, v in (train_repo_counts or {}).items():
            ck = canon_repo_key(k)
            if ck:
                tr_counts[ck] = tr_counts.get(ck, 0) + int(v)
        here_dir = os.path.dirname(os.path.abspath(__file__))
        sc = max(0.05, float(max_toks_scale))

        def _p(sub: str):
            p = os.path.join(extra_root, sub, "sessions.jsonl.gz")
            return p if os.path.isfile(p) else None

        # 4-worker RNPM + 5-Rule OpenHandsNorm layout:
        #   w0 (tier="a"):  extra/a (exact target agent/harness, <private> Tier-R0 brand-new repos)
        #   w1 (tier="b3"): extra/b3 (shuffled multilingual ~75% non-Python, exact prompt, 412 Tier-R1 rescued repos)
        #   w2 (tier="c"):  extra/c8 -> c12 -> c11 (multilingual + 5-Rule Runtime OpenHandsNorm)
        #   w3 (tier="b"):  extra/b4 -> b1 (OpenHands <think> res=1, tight Tier-R2 cap)
        specs = []
        pa = _p("a")
        if pa:
            specs.append(("a", [(pa, False)], (200, 80, 24), True, True, int(450_000_000 * sc)))
        if enable_b:
            p_b3 = _p("b3")
            if p_b3:
                specs.append(("b3", [(p_b3, False)], (150, 64, 12), True, True, int(350_000_000 * sc)))
            if enable_c:
                c_twins = [(p, True) for s in ("c8", "c12", "c11") if (p := _p(s))]
                if c_twins:
                    specs.append(("c", c_twins, (150, 64, 12), True, True, int(350_000_000 * sc)))
            b41 = [(p, False) for s in ("b4", "b1") if (p := _p(s))]
            if b41:
                specs.append(("b", b41, (120, 48, 8), True, True, int(300_000_000 * sc)))

        specs = specs[:max(1, int(max_workers))]
        for wid, (tier, gz_specs, rnpm_caps, req_res, req_thk, mtoks) in enumerate(specs):
            p = self.ctx.Process(
                target=_extra_worker_main,
                args=(
                    wid, tier, gz_specs, tok_path, canon_lut_path, oh_sys_path,
                    extra_dir, excl_list, tr_counts, rnpm_caps,
                    req_res, req_thk, int(shard_toks), int(mtoks),
                    self.stop_event, here_dir,
                ),
                daemon=True,
            )
            p.start()
            self.procs.append(p)

    def poll_new_shards(self) -> list[tuple[str, str]]:
        """Non-blocking scan for newly committed immutable shards (`*.offs.npy`)."""
        if not self.procs or not os.path.isdir(self.extra_dir):
            return []
        found = []
        try:
            for fn in sorted(os.listdir(self.extra_dir)):
                if not fn.endswith(".offs.npy") or fn.startswith(".") or fn.startswith("_"):
                    continue
                stem = fn[:-len(".offs.npy")]
                if stem in self.seen_stems:
                    continue
                u16_p = os.path.join(self.extra_dir, f"{stem}.u16")
                u8_p = os.path.join(self.extra_dir, f"{stem}.u8")
                if os.path.isfile(u16_p) and os.path.isfile(u8_p):
                    tier = stem.split("_", 1)[0]
                    self.seen_stems.add(stem)
                    found.append((tier, stem))
        except Exception:
            traceback.print_exc()
        return found

    def stop(self):
        self.stop_event.set()
        for p in self.procs:
            try:
                p.join(timeout=2.0)
                if p.is_alive():
                    p.terminate()
                    p.join(timeout=1.0)
            except Exception:
                pass
        self.procs.clear()


class MountedExtraShard:
    """Read-only memory-mapped immutable extra shard opened identically by every DDP rank."""

    def __init__(self, extra_dir: str, tier: str, stem: str):
        self.tier = tier
        self.stem = stem
        self.offs = np.load(os.path.join(extra_dir, f"{stem}.offs.npy"))
        self.n_docs = int(len(self.offs))
        self.n_toks = int(self.offs[-1, 1]) if self.n_docs > 0 else 0
        self.toks = np.memmap(os.path.join(extra_dir, f"{stem}.u16"), dtype=np.uint16, mode="r", shape=(self.n_toks,))
        self.cats = np.memmap(os.path.join(extra_dir, f"{stem}.u8"), dtype=np.uint8, mode="r", shape=(self.n_toks,))
        self.sess_hashes = (np.arange(self.n_docs, dtype=np.uint64) + np.uint64(1)) * np.uint64(0x9E3779B97F4A7C15)
        self.cursor = 0
        self.perm: np.ndarray | None = None
        self.epoch = 0

    def next_doc(self, rng: np.random.Generator) -> int:
        if self.perm is None or self.cursor >= self.n_docs:
            self.perm = rng.permutation(self.n_docs)
            self.cursor = 0
            self.epoch += 1
        d = int(self.perm[self.cursor])
        self.cursor += 1
        return d
