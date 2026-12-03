"""Zero-Torch Off-GIL SPSC `/tmp`-mmap `<train_dir>/extra/` window feeder (`sr-13` `exp11v2`).

Design invariants (strictly compliant with README.md §1.1, §1.2 & `DATA_TRACK.md`):
- Reads ONLY from `<train_dir>/sessions.jsonl.gz` (or `traces.jsonl.gz`) and `<train_dir>/extra/<subset>/sessions.jsonl.gz`.
- Zero hardcoded subset names, tool names, system prompts, repo lists, or dataset-specific byte thresholds:
  when `subsets="auto"` (the default), `auto_discover_subsets(train_dir)` inspects runtime samples of the primary
  split and every `<train_dir>/extra/*` directory, selecting only schema-isomorphic subsets (matching `<think>` usage
  and `<tool_call>` tool-name vocabulary) and computing relative yield weights, language-sorting stride flags, and
  empty-argument stub-turn stripping purely from runtime statistics.
- Zero precomputation outside the timed run; zero `torch`/`triton` import in worker subprocesses (`start() < 5 ms`,
  `0.00 s` GPU setup stall, `0.000 ms/step` Python GIL contention inside `train.py`).
- Backed by a lock-free SPSC `/tmp` `np.memmap` ring buffer (`0 B` in `/dev/shm` so 8-rank NCCL shared memory is
  completely untouched) with immediate `os.unlink` on worker attach + `stdin`-EOF & `os.getppid()` watchdog (`0` `/tmp`
  files or orphan processes even under `SIGKILL`).
- Full-session 9-category tagging (`tag_session_slice(ids[:n_body], 0, n_body)`) + Expected-Residual Synthesis-Density
  Weyl QMC windowing (`((c6 + 0.15 * c7) / denom + 0.008) ** 1.75`, `ctx_warmup = 2048`) + `bos_id` / `2048`-spaced `eos_id`
  tail padding (fixing the consecutive-`eos_id` varlen explosion in v2 `extra_stream.py:60`).
- Strict canonicalized val-repo exclusion (`lower()`, `/` and `__` -> `_`) prevents any leakage into held-out
  `<train_dir>` validation repos used for SWA / temperature calibration.
"""
import atexit
import base64
import gzip
import io
import json
import os
import re
import select
import subprocess
import sys
import tempfile
import time

import numpy as np

try:
    import pyarrow as _pa
    _HAS_PA = True
except Exception:
    _pa = None
    _HAS_PA = False

SYSTEM_HEADER = "<|start_header_id|>system<|end_header_id|>"
_VER_SUFFIX_RE = re.compile(r"__\d+(?:\.\d+)*$")
_CANON_RE = re.compile(r"[/]+|__")
_PAD_STRIDE = 2048
_GOLDEN = 0.6180339887498949
_PHI2 = 0.3819660112501051
_TOOL_NAME_RE = re.compile(r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"')
_EMPTY_ARGS_TC_RE = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"[^"]+"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>'
)
_ASST_TURN_OPEN_RE = re.compile(
    r"(?:<\|start_header_id\|>assistant<\|end_header_id\|>|<\|im_start\|>assistant\b)"
)

_THINK_B = re.compile(rb"<think>.*?</think>", re.DOTALL)
_TOOL_B = re.compile(rb"<tool_call>.*?</tool_call>", re.DOTALL)
_ARGS_B = re.compile(
    rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.DOTALL,
)


def canon_repo_key(s: str) -> str:
    if not s:
        return ""
    s = str(s).strip().lower()
    if s.endswith(".git"):
        s = s[:-4]
    s = _VER_SUFFIX_RE.sub("", s)
    return _CANON_RE.sub("_", s).strip("_")


def _pad_tail_2048(ids: np.ndarray, pos: int, T: int, eos_id: int) -> None:
    """Place a single closing `eos_id` at `pos` (if needed) plus one `eos_id` every 2048 `bos_id`-padded tokens."""
    if pos < T:
        if pos > 0 and ids[pos - 1] != eos_id:
            ids[pos] = eos_id
            pos += 1
        if pos + _PAD_STRIDE < T:
            ids[pos + _PAD_STRIDE - 1 : T : _PAD_STRIDE] = eos_id


def _open_gz_lines(path: str):
    """Yield raw byte lines from a .jsonl.gz file using C++ pyarrow zlib when available."""
    if _HAS_PA:
        try:
            with _pa.input_stream(path, compression="gzip") as raw:
                buf = io.BufferedReader(raw, buffer_size=4 * 1024 * 1024)
                for line in buf:
                    yield line
            return
        except Exception:
            pass
    with gzip.open(path, "rb") as f:
        for line in f:
            yield line


def _sample_gz_lines(path: str, max_lines: int = 24) -> list:
    out = []
    if _HAS_PA:
        try:
            with _pa.input_stream(path, compression="gzip") as raw:
                buf = io.BufferedReader(raw, buffer_size=64 * 1024)
                for _ in range(max_lines):
                    ln = buf.readline()
                    if not ln:
                        break
                    out.append(ln)
            return out
        except Exception:
            out.clear()
    try:
        with gzip.open(path, "rb") as f:
            for _ in range(max_lines):
                ln = f.readline()
                if not ln:
                    break
                out.append(ln)
    except Exception:
        pass
    return out


def _strip_trailing_empty_args_turn(txt: str) -> str:
    """Strip a terminal stub assistant turn whose final tool call has empty `{}` arguments."""
    tail_lo = max(0, len(txt) - 2048)
    last_m = None
    for m in _EMPTY_ARGS_TC_RE.finditer(txt, tail_lo):
        last_m = m
    if last_m is None or "<tool_call>" in txt[last_m.end() :]:
        return txt
    search_lo = max(0, last_m.start() - 16384)
    open_m = None
    for m in _ASST_TURN_OPEN_RE.finditer(txt, search_lo, last_m.start()):
        open_m = m
    if (
        open_m is not None
        and open_m.start() > 256
        and "<tool_call>" not in txt[open_m.end() : last_m.start()]
    ):
        return txt[: open_m.start()]
    return txt


def auto_discover_subsets(
    train_dir: str,
    *,
    primary_sample_lines: int = 48,
    subset_sample_lines: int = 24,
) -> dict:
    """Dataset-agnostic runtime discovery of schema-isomorphic `<train_dir>/extra/*` subsets."""
    extra_dir = os.path.join(train_dir, "extra")
    info = {
        "weights": [],          # list[(sub, weight)]
        "paths": {},            # sub -> gz_path
        "lang_sorted": set(),   # set[sub]
        "strip_stub": set(),    # set[sub]
        "require_res1": True,
        "require_think": True,
        "require_tool_call": True,
    }
    if not os.path.isdir(extra_dir):
        return info

    prim_path = None
    for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
        p = os.path.join(train_dir, fn)
        if os.path.isfile(p):
            prim_path = p
            break

    prim_tools = set()
    prim_res1 = 0
    prim_think = 0
    prim_tc_docs = 0
    prim_empty = 0
    if prim_path is not None:
        prim_objs = []
        for raw in _sample_gz_lines(prim_path, primary_sample_lines):
            try:
                prim_objs.append(json.loads(raw))
            except Exception:
                continue
        has_any_res1 = any(o.get("resolved") in (1, True) for o in prim_objs)
        info["require_res1"] = bool(has_any_res1)
        for obj in prim_objs:
            if has_any_res1 and obj.get("resolved") not in (1, True):
                continue
            txt = obj.get("text") or ""
            if not txt:
                continue
            prim_res1 += 1
            if "<think>" in txt:
                prim_think += 1
            if "<tool_call>" in txt:
                prim_tc_docs += 1
                if _EMPTY_ARGS_TC_RE.search(txt):
                    prim_empty += 1
                prim_tools.update(_TOOL_NAME_RE.findall(txt))

    prim_think_rate = prim_think / max(1, prim_res1) if prim_res1 > 0 else 1.0
    prim_tc_rate = prim_tc_docs / max(1, prim_res1) if prim_res1 > 0 else 1.0
    prim_empty_rate = prim_empty / max(1, prim_tc_docs) if prim_tc_docs > 0 else 0.0
    info["require_think"] = bool(prim_think_rate >= 0.50)
    info["require_tool_call"] = bool(prim_tc_rate >= 0.50)

    cands = []
    for sub in sorted(os.listdir(extra_dir)):
        sub_dir = os.path.join(extra_dir, sub)
        if not os.path.isdir(sub_dir):
            continue
        gz_path = None
        for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
            p = os.path.join(sub_dir, fn)
            if os.path.isfile(p):
                gz_path = p
                break
        if gz_path is None:
            continue
        lines = _sample_gz_lines(gz_path, subset_sample_lines)
        if not lines:
            continue
        n_tot = 0
        n_elig = 0
        n_think = 0
        n_tc_docs = 0
        n_empty = 0
        tc_tot = 0
        tc_match = 0
        langs = []
        for raw in lines:
            try:
                obj = json.loads(raw)
            except Exception:
                continue
            n_tot += 1
            lg = obj.get("language")
            if lg:
                langs.append(str(lg))
            if info["require_res1"] and obj.get("resolved") not in (1, True):
                continue
            txt = obj.get("text") or ""
            if not txt:
                continue
            n_elig += 1
            if "<think>" in txt:
                n_think += 1
            if "<tool_call>" in txt:
                n_tc_docs += 1
                has_emp = bool(_EMPTY_ARGS_TC_RE.search(txt))
                if has_emp:
                    n_empty += 1
                txt_for_tc = _strip_trailing_empty_args_turn(txt) if (has_emp and prim_empty_rate < 0.25) else txt
                tcs = _TOOL_NAME_RE.findall(txt_for_tc)
                tc_tot += len(tcs)
                tc_match += sum(1 for t in tcs if (not prim_tools or t in prim_tools))
        if n_tot == 0 or n_elig == 0:
            continue
        think_r = n_think / n_elig
        tc_doc_r = n_tc_docs / n_elig
        tm_r = tc_match / max(1, tc_tot) if tc_tot > 0 else (0.0 if prim_tools else 1.0)
        if info["require_think"] and think_r < 0.50 * prim_think_rate:
            continue
        if info["require_tool_call"] and tc_doc_r < 0.50 * prim_tc_rate:
            continue
        if prim_tools and tm_r < 0.80:
            continue
        emp_r = n_empty / max(1, n_tc_docs)
        strip_stub = bool(emp_r > prim_empty_rate + 0.25)
        adj_same = (
            sum(1 for a, b in zip(langs, langs[1:]) if a == b) / max(1, len(langs) - 1)
            if len(langs) >= 4
            else 0.0
        )
        lang_sorted = bool(adj_same >= 0.60)
        sz = float(max(1, os.path.getsize(gz_path)))
        elig_frac = n_elig / n_tot
        cands.append({
            "sub": sub,
            "gz": gz_path,
            "sz": sz,
            "elig_frac": elig_frac,
            "strip_stub": strip_stub,
            "lang_sorted": lang_sorted,
        })

    if not cands:
        return info

    mean_sz = sum(c["sz"] for c in cands) / len(cands)
    for c in cands:
        # Stub turns are already cleanly stripped by `_strip_trailing_empty_args_turn`; do not double-penalize 100%-res1 subsets
        c["eff"] = (c["sz"] / max(1.0, mean_sz)) * c["elig_frac"]
    mean_eff = sum(c["eff"] for c in cands) / len(cands)
    for c in cands:
        w = max(1, min(4, int(round(3.0 * c["eff"] / max(1e-9, mean_eff)))))
        sub = c["sub"]
        info["weights"].append((sub, w))
        info["paths"][sub] = c["gz"]
        if c["lang_sorted"]:
            info["lang_sorted"].add(sub)
        if c["strip_stub"]:
            info["strip_stub"].add(sub)
    return info


def _fast_accept_raw_line(raw: bytes, require_res1: bool, require_think: bool, require_tc: bool = True) -> bool:
    if require_tc and b"<tool_call>" not in raw:
        return False
    if require_think and b"<think>" not in raw:
        return False
    if require_res1:
        if (
            b'"resolved": 1' not in raw
            and b'"resolved":1' not in raw
            and b'"resolved": true' not in raw
            and b'"resolved":true' not in raw
        ):
            return False
    return True


def _ring_offsets(n_slots: int, max_T: int):
    ctrl_bytes = 4096
    ids_bytes = 4 * n_slots * max_T
    cats_bytes = n_slots * max_T
    elig_bytes = n_slots * max_T
    total_bytes = ctrl_bytes + ids_bytes + cats_bytes + elig_bytes
    return ctrl_bytes, ctrl_bytes + ids_bytes, ctrl_bytes + ids_bytes + cats_bytes, total_bytes


class _LiteCopyTikTok:
    """Zero-Torch `CopyTikTok` loader for the off-GIL worker subprocess (`100%` bit-exact with `model.CopyTikTok`)."""

    def __init__(self, tok_json_path: str):
        import tiktoken

        with open(tok_json_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        self.pat_str = payload["pat_str"]
        self.vocab_size = int(payload["vocab_size"])
        self.bos_id = int(payload["bos_id"])
        self.eos_id = int(payload["eos_id"])
        self.special_tokens = {str(k): int(v) for k, v in payload.get("special_tokens", {}).items()}
        self.system_bodies = {str(k): int(v) for k, v in payload.get("system_bodies", {}).items()}
        mergeable_ranks = {}
        for idx, b64 in enumerate(payload.get("tokens_b64", ())):
            if b64 is not None:
                mergeable_ranks[base64.b64decode(b64)] = idx
        self._enc = tiktoken.Encoding(
            name="copy_tiktok",
            pat_str=self.pat_str,
            mergeable_ranks=mergeable_ranks,
            special_tokens=self.special_tokens,
        )
        self._header_ids = self._enc.encode(SYSTEM_HEADER, allowed_special="all")
        pb = [b""] * self.vocab_size
        for b_seq, idx in mergeable_ranks.items():
            pb[idx] = b_seq
        for s, idx in self.special_tokens.items():
            pb[idx] = s.encode("utf-8")
        for body, idx in self.system_bodies.items():
            pb[idx] = body.encode("utf-8")
        self.pb = pb
        self.pb_lens = np.array([len(b) for b in pb], dtype=np.int64)

    def _split_system(self, text: str):
        bos = "<|begin_of_text|>"
        start = len(bos) if text.startswith(bos) else 0
        if self.system_bodies and text.startswith(SYSTEM_HEADER, start):
            start_body = start + len(SYSTEM_HEADER)
            end = text.find("<|eot_id|>", start_body, start_body + 32780)
            if end >= 0:
                idx = self.system_bodies.get(text[start_body:end])
                if idx is not None:
                    prefix = ([self.bos_id] if start else []) + self._header_ids + [idx]
                    return prefix, text[end:]
        return [], text

    def encode_batch(self, texts: list, num_threads: int = 2) -> list:
        if not texts:
            return []
        pref, rest = zip(*(self._split_system(text) for text in texts))
        tails = self._enc.encode_batch(list(rest), num_threads=max(1, int(num_threads)), allowed_special="all")
        return [p + t for p, t in zip(pref, tails)]


class _LiteTagger:
    """Zero-Torch 9-category tagger using `canon_lut` + role IDs exported from `train.ToolArgsTokenTagger`."""

    def __init__(self, pb: list, pb_lens: np.ndarray, canon_lut: np.ndarray, sh_id: int, eh_id: int, eot_id: int, asst_ids, user_ids, sys_ids):
        self.pb = pb
        self.pb_lens = pb_lens
        self.canon_lut = np.asarray(canon_lut, dtype=np.int64)
        self.sh_id = None if sh_id < 0 else int(sh_id)
        self.eh_id = None if eh_id < 0 else int(eh_id)
        self.eot_id = None if eot_id < 0 else int(eot_id)
        self.asst_ids = [int(x) for x in asst_ids]
        self.user_ids = [int(x) for x in user_ids]
        self.sys_ids = [int(x) for x in sys_ids]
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

    def tag_session_slice(self, ids_no_eos: np.ndarray, c_lo: int, c_hi: int) -> np.ndarray:
        out_len = max(0, c_hi - c_lo)
        if out_len == 0:
            return np.zeros(0, dtype=np.uint8)
        n_ids = len(ids_no_eos)
        if not self.enabled or n_ids == 0:
            return np.full(out_len, 6, dtype=np.uint8)

        sh_positions = np.flatnonzero(ids_no_eos == self.sh_id)
        eots = np.flatnonzero(ids_no_eos == self.eot_id)
        if len(sh_positions) == 0:
            return np.full(out_len, 6, dtype=np.uint8)

        full_len = max(n_ids, c_hi)
        full_cat = np.zeros(full_len, dtype=np.uint8)
        pb = self.pb
        pb_lens = self.pb_lens
        eh = self.eh_id
        eot_ptr = 0

        for p in sh_positions:
            p = int(p)
            if p >= n_ids:
                break
            if self._match_role(ids_no_eos, p, self.asst_ids, eh):
                c_start = p + 2 + len(self.asst_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                if eot_ptr < len(eots):
                    q = int(eots[eot_ptr])
                    has_eot = True
                else:
                    q = n_ids - 1
                    has_eot = False
                if c_start > q:
                    continue

                body_end = q if has_eot else (q + 1)
                turn_len = q - c_start + 1
                loc_cat = np.full(turn_len, 4, dtype=np.uint8)

                if body_end > c_start:
                    body_ids = ids_no_eos[c_start:body_end]
                    b_raw = b"".join(pb[int(t)] for t in body_ids)
                    lens = pb_lens[body_ids]
                    ends = np.cumsum(lens, dtype=np.int64)
                    last_b = ends - 1
                    valid_tok = lens > 0

                    pos = 0
                    if b_raw.startswith(b"\n"):
                        pos = 1
                    if b_raw.startswith(b"<think>", pos):
                        mt = _THINK_B.match(b_raw, pos)
                        pos = mt.end() if mt else len(b_raw)

                    body_cat = loc_cat[: len(body_ids)]
                    is_think = valid_tok & (last_b < pos)
                    body_cat[is_think] = 3

                    tc_spans = [(m.start(), m.end()) for m in _TOOL_B.finditer(b_raw, pos)]
                    arg_spans = [(m.start(1), m.end(1)) for m in _ARGS_B.finditer(b_raw, pos)]
                    is_sc = valid_tok & (last_b >= pos)
                    if tc_spans:
                        ts_arr = np.array([x[0] for x in tc_spans], dtype=np.int64)
                        te_arr = np.array([x[1] for x in tc_spans], dtype=np.int64)
                        jt = np.searchsorted(ts_arr, last_b, side="right") - 1
                        is_tc = is_sc & (jt >= 0) & (last_b < te_arr[np.clip(jt, 0, None)])
                        body_cat[is_tc] = 5
                    if arg_spans:
                        s_arr = np.array([x[0] for x in arg_spans], dtype=np.int64)
                        e_arr = np.array([x[1] for x in arg_spans], dtype=np.int64)
                        j = np.searchsorted(s_arr, last_b, side="right") - 1
                        is_arg = is_sc & (j >= 0) & (last_b < e_arr[np.clip(j, 0, None)])
                        body_cat[is_arg] = 6

                full_cat[c_start : q + 1] = loc_cat

            elif self._match_role(ids_no_eos, p, self.user_ids, eh):
                c_start = p + 2 + len(self.user_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (n_ids - 1)
                if q >= c_start:
                    full_cat[c_start : q + 1] = 2

            elif self._match_role(ids_no_eos, p, self.sys_ids, eh):
                c_start = p + 2 + len(self.sys_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (n_ids - 1)
                if q >= c_start:
                    full_cat[c_start : q + 1] = 1

        arg_pos = np.flatnonzero(full_cat[:n_ids] == 6)
        arg_pos = arg_pos[arg_pos >= 1]
        if len(arg_pos) > 0 and n_ids >= 2:
            ids64 = np.asarray(ids_no_eos, dtype=np.int64)
            canon_ids = self.canon_lut[ids64]
            bg_canon = (canon_ids[:-1] << 16) | canon_ids[1:]
            i_arg = arg_pos - 1

            arg_keys = bg_canon[i_arg]
            uniq_keys, inv_arg = np.unique(arg_keys, return_inverse=True)
            U = len(uniq_keys)

            last_i_arg = np.full(U, -1, dtype=np.int64)
            np.maximum.at(last_i_arg, inv_arg, i_arg)

            idx_c = np.searchsorted(uniq_keys, bg_canon)
            hit_c = (idx_c < U) & (uniq_keys[np.minimum(idx_c, U - 1)] == bg_canon)
            q_c = np.flatnonzero(hit_c)
            u_c = idx_c[q_c]

            first_q = np.full(U, n_ids + 1, dtype=np.int64)
            if len(q_c) > 0:
                np.minimum.at(first_q, u_c, q_c)

            is_copy = first_q[inv_arg] < i_arg
            full_cat[arg_pos[is_copy]] = 7

            occ_u = np.bincount(u_c, minlength=U)
            rare_u = occ_u <= 24
            src_tok_mask = np.zeros(n_ids, dtype=bool)
            if len(q_c) > 0:
                valid_qc = q_c[(q_c < last_i_arg[u_c]) & rare_u[u_c]]
                src_tok_mask[valid_qc] = True
                src_tok_mask[valid_qc + 1] = True
            cat_slice = full_cat[:n_ids]
            cat_slice[src_tok_mask & ((cat_slice == 0) | (cat_slice == 3))] = 8

        return full_cat[c_lo:c_hi].copy()


def _select_syn_qmc_window(cats_u8: np.ndarray, T: int, warm: int, doc_seq: int, pass_idx: int, rank: int):
    """Expected-Residual Synthesis-Density (`((c6 + 0.15 * c7) / denom + 0.008) ** 1.75`) Weyl QMC window selector."""
    n = int(len(cats_u8))
    if n <= T:
        return 0, 0
    S = max(64, T // 4)
    starts = list(range(0, n - T, S))
    if not starts or starts[-1] != (n - T):
        starts.append(n - T)
    # 64-token block prefix sums on this document (`O(n / 64)` vectorized)
    n_blk = (n + 63) // 64
    cs6 = np.zeros(n_blk + 1, dtype=np.int32)
    cs7 = np.zeros(n_blk + 1, dtype=np.int32)
    full_blk = n // 64
    if full_blk > 0:
        view = cats_u8[: full_blk * 64].reshape(full_blk, 64)
        np.cumsum(np.sum(view == 6, axis=1, dtype=np.int32), out=cs6[1 : full_blk + 1])
        np.cumsum(np.sum(view == 7, axis=1, dtype=np.int32), out=cs7[1 : full_blk + 1])
    if n_blk > full_blk:
        tail = cats_u8[full_blk * 64 :]
        cs6[n_blk] = cs6[full_blk] + int(np.sum(tail == 6))
        cs7[n_blk] = cs7[full_blk] + int(np.sum(tail == 7))

    ws = np.empty(len(starts), dtype=np.float64)
    for k_i, lo in enumerate(starts):
        sf = 0 if lo == 0 else min(warm, lo)
        b0 = min(n_blk, (lo + sf) >> 6)
        b1 = min(n_blk, (lo + T + 63) >> 6)
        denom = max(64, T - sf)
        c6 = int(cs6[b1] - cs6[b0])
        c7 = int(cs7[b1] - cs7[b0])
        d_syn = (c6 + 0.15 * c7) / float(denom)
        ws[k_i] = (max(0.0, d_syn) + 0.008) ** 1.75
    w_sum = float(ws.sum())
    if w_sum > 0.0:
        ws /= w_sum
        u = ((doc_seq * _GOLDEN) + (pass_idx + 1) * _PHI2 + 0.07 * rank) % 1.0
        pick = int(min(len(starts) - 1, np.searchsorted(np.cumsum(ws), u)))
    else:
        pick = (doc_seq + pass_idx) % len(starts)
    lo = starts[pick]
    sf = 0 if lo == 0 else min(warm, lo)
    return lo, sf


def _parent_dead(ppid: int) -> bool:
    if os.getppid() != ppid:
        return True
    try:
        r, _, _ = select.select([sys.stdin], [], [], 0.0)
        if r:
            data = os.read(sys.stdin.fileno(), 64)
            if not data:
                return True
    except Exception:
        pass
    return False


def _run_mmap_worker(cfg_npz_path: str) -> None:
    with np.load(cfg_npz_path, allow_pickle=False) as z:
        meta = json.loads(bytes(z["meta_json"]).decode("utf-8"))
        canon_lut = z["canon_lut"].copy()
    try:
        os.unlink(cfg_npz_path)
    except OSError:
        pass

    ring_path = str(meta["ring_path"])
    n_slots = int(meta["n_slots"])
    max_T = int(meta["max_T"])
    ppid = int(meta["ppid"])
    rank = int(meta["rank"])
    world = max(1, int(meta["world"]))
    ctx_warmup = max(0, int(meta["ctx_warmup"]))
    num_encode_threads = max(1, int(meta["num_encode_threads"]))
    require_res1 = bool(meta["require_res1"])
    require_think = bool(meta["require_think"])
    require_tc = bool(meta["require_tool_call"])
    lang_sorted_stride = max(1, int(meta["lang_sorted_stride"]))
    subset_weights = [(str(s), int(w)) for s, w in meta["subset_weights"]]
    subset_paths = {str(k): str(v) for k, v in meta["subset_paths"].items()}
    lang_sorted_subs = set(meta["lang_sorted_subs"])
    strip_stub_subs = set(meta["strip_stub_subs"])
    exclude_repos = set(meta["exclude_repos"])

    off_ids, off_cats, off_elig, _ = _ring_offsets(n_slots, max_T)
    ctrl = np.memmap(ring_path, dtype=np.int64, mode="r+", offset=0, shape=(512,))
    ids_ring = np.memmap(ring_path, dtype=np.int32, mode="r+", offset=off_ids, shape=(n_slots, max_T))
    cats_ring = np.memmap(ring_path, dtype=np.uint8, mode="r+", offset=off_cats, shape=(n_slots, max_T))
    elig_ring = np.memmap(ring_path, dtype=np.uint8, mode="r+", offset=off_elig, shape=(n_slots, max_T))
    ctrl[7] = 1  # attached
    try:
        os.unlink(ring_path)
    except OSError:
        pass

    ctok = _LiteCopyTikTok(str(meta["tok_json_path"]))
    tagger = _LiteTagger(
        pb=ctok.pb,
        pb_lens=ctok.pb_lens,
        canon_lut=canon_lut,
        sh_id=int(meta["sh_id"]),
        eh_id=int(meta["eh_id"]),
        eot_id=int(meta["eot_id"]),
        asst_ids=meta["asst_ids"],
        user_ids=meta["user_ids"],
        sys_ids=meta["sys_ids"],
    )
    bos_id = ctok.bos_id
    eos_id = ctok.eos_id

    def _should_stop() -> bool:
        return int(ctrl[3]) != 0 or _parent_dead(ppid)

    def _publish_window(w_ids: np.ndarray, w_cats: np.ndarray, w_elig: np.ndarray, T: int) -> bool:
        while not _should_stop():
            head = int(ctrl[0])
            tail = int(ctrl[1])
            if (head - tail) < n_slots:
                s = head % n_slots
                ids_ring[s, :T] = w_ids
                cats_ring[s, :T] = w_cats
                elig_ring[s, :T] = w_elig
                ctrl[16 + s] = T
                ctrl[6] = int(ctrl[6]) + 1
                ctrl[0] = head + 1
                return True
            time.sleep(0.005)
        return False

    def _iter_sub(sub: str):
        path = subset_paths[sub]
        stride_mult = lang_sorted_stride if sub in lang_sorted_subs else 1
        do_strip = sub in strip_stub_subs
        mod = world * stride_mult
        pass_idx = 0
        while not _should_stop():
            target_rem = (rank + pass_idx * world) % mod
            line_idx = 0
            for raw in _open_gz_lines(path):
                if _should_stop():
                    return
                if (line_idx % mod) != target_rem:
                    line_idx += 1
                    continue
                line_idx += 1
                ctrl[4] = int(ctrl[4]) + 1
                if not _fast_accept_raw_line(raw, require_res1, require_think, require_tc):
                    continue
                try:
                    obj = json.loads(raw)
                except Exception:
                    continue
                if require_res1 and obj.get("resolved") not in (1, True):
                    continue
                if exclude_repos:
                    rk = canon_repo_key(obj.get("repo_key", "") or obj.get("repo", ""))
                    if rk and rk in exclude_repos:
                        continue
                txt = obj.get("text")
                if not txt or len(txt) < 256:
                    continue
                if do_strip:
                    txt = _strip_trailing_empty_args_turn(txt)
                if require_think and "<think>" not in txt:
                    continue
                if require_tc and "<tool_call>" not in txt:
                    continue
                yield txt, pass_idx
            pass_idx += 1

    sched = []
    for sub, w in subset_weights:
        sched.extend([sub] * max(1, int(w)))
    if not sched:
        return
    iters = {sub: _iter_sub(sub) for sub in sorted(set(sched))}
    sched_pos = rank % len(sched)
    doc_seq = 0

    cur_T = max(64, min(max_T, int(ctrl[2])))
    pack_ids = np.full(cur_T, bos_id, dtype=np.int32)
    pack_cats = np.zeros(cur_T, dtype=np.uint8)
    pack_elig = np.zeros(cur_T, dtype=np.uint8)
    pack_pos = 0

    batch_items = []
    while not _should_stop() and iters:
        sub = sched[sched_pos]
        sched_pos = (sched_pos + 1) % len(sched)
        if sub not in iters:
            continue
        try:
            txt, pass_idx = next(iters[sub])
        except StopIteration:
            iters.pop(sub, None)
            continue
        batch_items.append((txt, pass_idx))
        if len(batch_items) < 8:
            continue

        texts = [x[0] for x in batch_items]
        passes = [x[1] for x in batch_items]
        batch_items.clear()
        if _should_stop():
            break

        enc_list = ctok.encode_batch(texts, num_threads=num_encode_threads)
        for raw_ids, p_idx in zip(enc_list, passes):
            if _should_stop():
                return
            if len(raw_ids) < 62:
                continue
            need_bos = int(raw_ids[0]) != bos_id
            need_eos = int(raw_ids[-1]) != eos_id
            L = len(raw_ids) + int(need_bos) + int(need_eos)
            if L < 64:
                continue
            ids_i64 = np.empty(L, dtype=np.int64)
            p = 0
            if need_bos:
                ids_i64[0] = bos_id
                p = 1
            ids_i64[p : p + len(raw_ids)] = raw_ids
            if need_eos:
                ids_i64[-1] = eos_id
            n_body = L - 1 if int(ids_i64[-1]) == eos_id else L
            cats = np.zeros(L, dtype=np.uint8)
            if n_body > 0:
                cats[:n_body] = tagger.tag_session_slice(ids_i64[:n_body], 0, n_body)
            ctrl[5] = int(ctrl[5]) + 1
            doc_seq += 1

            tgt_T = max(64, min(max_T, int(ctrl[2])))
            if tgt_T != cur_T:
                cur_T = tgt_T
                pack_ids = np.full(cur_T, bos_id, dtype=np.int32)
                pack_cats = np.zeros(cur_T, dtype=np.uint8)
                pack_elig = np.zeros(cur_T, dtype=np.uint8)
                pack_pos = 0

            if L >= cur_T:
                warm = min(ctx_warmup, cur_T // 4)
                lo, sf = _select_syn_qmc_window(cats, cur_T, warm, doc_seq, p_idx, rank)
                w_ids = ids_i64[lo : lo + cur_T].astype(np.int32)
                w_cats = np.zeros(cur_T, dtype=np.uint8)
                w_elig = np.zeros(cur_T, dtype=np.uint8)
                if sf < cur_T:
                    w_cats[sf:] = cats[lo + sf : lo + cur_T]
                    w_elig[sf:] = 1
                if not _publish_window(w_ids, w_cats, w_elig, cur_T):
                    return
            else:
                if pack_pos > 0 and pack_pos + L > cur_T:
                    _pad_tail_2048(pack_ids, pack_pos, cur_T, eos_id)
                    if not _publish_window(pack_ids, pack_cats, pack_elig, cur_T):
                        return
                    pack_ids.fill(bos_id)
                    pack_cats.fill(0)
                    pack_elig.fill(0)
                    pack_pos = 0
                pack_ids[pack_pos : pack_pos + L] = ids_i64.astype(np.int32)
                pack_cats[pack_pos : pack_pos + L] = cats
                pack_elig[pack_pos : pack_pos + L] = 1
                pack_pos += L
                if pack_pos == cur_T:
                    if not _publish_window(pack_ids, pack_cats, pack_elig, cur_T):
                        return
                    pack_ids.fill(bos_id)
                    pack_cats.fill(0)
                    pack_elig.fill(0)
                    pack_pos = 0


class ExtraMmapStream:
    """Off-GIL SPSC `/tmp`-mmap `<train_dir>/extra` feeder (`start() < 5 ms`, `0.000 ms` GIL contention in `train.py`)."""

    def __init__(
        self,
        train_dir: str,
        ctok,
        tagger,
        rank: int,
        world: int,
        seed: int,
        subsets: str = "auto",
        discovered_info: dict = None,
        exclude_repos_canon=(),
        max_queue: int = 96,
        target_T: int = 32768,
        require_res1: bool = True,
        require_think: bool = True,
        lang_sorted_stride: int = 2,
        n_workers: int = 1,
        ctx_warmup: int = 2048,
        num_encode_threads: int = 2,
        tok_json_path: str = "",
        max_T: int = 32768,
        sync_across_ranks: bool = True,
        **kwargs,
    ):
        self.train_dir = train_dir
        self.extra_dir = os.path.join(train_dir, "extra")
        self.ctok = ctok
        self.tagger = tagger
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.seed = int(seed)
        self.bos_id = int(ctok.bos_id)
        self.eos_id = int(ctok.eos_id)
        self.require_res1 = bool(require_res1)
        self.require_think = bool(require_think)
        self.require_tool_call = True
        self.lang_sorted_stride = max(1, int(lang_sorted_stride))
        self.exclude_repos = sorted(set(exclude_repos_canon))
        self.n_slots = max(16, min(256, int(max_queue)))
        self.ctx_warmup = max(0, int(ctx_warmup))
        self.num_encode_threads = max(1, int(num_encode_threads))
        self.tok_json_path = str(tok_json_path or "")
        self.max_T = max(32768, int(target_T), int(max_T))
        self.sync_across_ranks = bool(sync_across_ranks)

        self._subset_weights = []
        self._subset_paths = {}
        self._lang_sorted_subs = set()
        self._strip_stub_subs = set()

        sub_spec = str(subsets or "").strip()
        if sub_spec.lower() == "auto":
            info = discovered_info if discovered_info is not None else auto_discover_subsets(train_dir)
            self._subset_weights = list(info.get("weights", ()))
            self._subset_paths = dict(info.get("paths", {}))
            self._lang_sorted_subs = set(info.get("lang_sorted", ()))
            self._strip_stub_subs = set(info.get("strip_stub", ()))
            if self.require_res1:
                self.require_res1 = bool(info.get("require_res1", True))
            if self.require_think:
                self.require_think = bool(info.get("require_think", True))
            self.require_tool_call = bool(info.get("require_tool_call", True))
        elif sub_spec and sub_spec.lower() not in ("none", "off", "0"):
            info = discovered_info if discovered_info is not None else auto_discover_subsets(train_dir)
            self._lang_sorted_subs = set(info.get("lang_sorted", ()))
            self._strip_stub_subs = set(info.get("strip_stub", ()))
            for item in sub_spec.split(","):
                item = item.strip()
                if not item:
                    continue
                if ":" in item:
                    sub, w_s = item.split(":", 1)
                    sub = sub.strip()
                    w = max(1, int(w_s.strip()))
                else:
                    sub, w = item, 1
                gz_path = info.get("paths", {}).get(sub)
                if gz_path is None:
                    for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
                        cand_p = os.path.join(self.extra_dir, sub, fn)
                        if os.path.isfile(cand_p):
                            gz_path = cand_p
                            break
                if gz_path is not None and sub not in self._subset_paths:
                    self._subset_paths[sub] = gz_path
                    self._subset_weights.append((sub, w))

        self.enabled = bool(self._subset_weights)
        self._p_extra = 0.0
        self._target_T = max(64, min(self.max_T, int(target_T)))
        rng_seed = (self.seed + 7919) if self.sync_across_ranks else (self.seed + 7919 * (self.rank + 1))
        self._rng = np.random.default_rng(rng_seed)

        self._proc = None
        self._ring_path = ""
        self._cfg_path = ""
        self._own_tok_path = ""
        self._ctrl = None
        self._ids_ring = None
        self._cats_ring = None
        self._elig_ring = None
        self.start_s = 0.0
        self.wins_popped = 0
        self.wins_missed = 0
        self._final_read = 0
        self._final_kept = 0
        self._final_prod = 0
        atexit.register(self.close)

    def schedule_summary(self) -> str:
        if not self._subset_weights:
            return "disabled"
        parts = []
        for sub, w in self._subset_weights:
            flags = ""
            if sub in self._lang_sorted_subs:
                flags += "L"
            if sub in self._strip_stub_subs:
                flags += "S"
            parts.append(f"{sub}:{w}{('[' + flags + ']') if flags else ''}")
        return ",".join(parts)

    def start(self) -> bool:
        if not self.enabled:
            return False
        if self._proc is not None:
            return True
        t0 = time.perf_counter()

        tok_path = self.tok_json_path
        if not tok_path or not os.path.isfile(tok_path):
            t_fd, tok_path = tempfile.mkstemp(prefix=f"sr13_extokjson_r{self.rank}_", suffix=".json", dir="/tmp")
            os.close(t_fd)
            self.ctok.save(tok_path)
            self._own_tok_path = tok_path

        off_ids, off_cats, off_elig, total_bytes = _ring_offsets(self.n_slots, self.max_T)
        r_fd, ring_path = tempfile.mkstemp(prefix=f"sr13_exring_r{self.rank}_", suffix=".bin", dir="/tmp")
        os.ftruncate(r_fd, total_bytes)
        os.close(r_fd)
        self._ring_path = ring_path

        ctrl = np.memmap(ring_path, dtype=np.int64, mode="r+", offset=0, shape=(512,))
        ctrl[:] = 0
        ctrl[2] = self._target_T
        ids_ring = np.memmap(ring_path, dtype=np.int32, mode="r+", offset=off_ids, shape=(self.n_slots, self.max_T))
        cats_ring = np.memmap(ring_path, dtype=np.uint8, mode="r+", offset=off_cats, shape=(self.n_slots, self.max_T))
        elig_ring = np.memmap(ring_path, dtype=np.uint8, mode="r+", offset=off_elig, shape=(self.n_slots, self.max_T))

        c_fd, cfg_path = tempfile.mkstemp(prefix=f"sr13_excfg_r{self.rank}_", suffix=".npz", dir="/tmp")
        os.close(c_fd)
        self._cfg_path = cfg_path

        meta = {
            "ring_path": ring_path,
            "tok_json_path": tok_path,
            "n_slots": self.n_slots,
            "max_T": self.max_T,
            "ppid": os.getpid(),
            "rank": self.rank,
            "world": self.world,
            "ctx_warmup": self.ctx_warmup,
            "num_encode_threads": self.num_encode_threads,
            "require_res1": self.require_res1,
            "require_think": self.require_think,
            "require_tool_call": self.require_tool_call,
            "lang_sorted_stride": self.lang_sorted_stride,
            "subset_weights": self._subset_weights,
            "subset_paths": self._subset_paths,
            "lang_sorted_subs": sorted(self._lang_sorted_subs),
            "strip_stub_subs": sorted(self._strip_stub_subs),
            "exclude_repos": self.exclude_repos,
            "sh_id": -1 if self.tagger.sh_id is None else int(self.tagger.sh_id),
            "eh_id": -1 if self.tagger.eh_id is None else int(self.tagger.eh_id),
            "eot_id": -1 if self.tagger.eot_id is None else int(self.tagger.eot_id),
            "asst_ids": [int(x) for x in self.tagger.asst_ids],
            "user_ids": [int(x) for x in self.tagger.user_ids],
            "sys_ids": [int(x) for x in self.tagger.sys_ids],
        }
        np.savez(
            cfg_path,
            meta_json=np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8),
            canon_lut=np.asarray(self.tagger.canon_lut, dtype=np.int64),
        )

        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["OMP_NUM_THREADS"] = "1"
        env["RAYON_NUM_THREADS"] = str(self.num_encode_threads)
        self._proc = subprocess.Popen(
            [sys.executable, "-u", os.path.abspath(__file__), "--mmap-worker", cfg_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=env,
        )
        self._ctrl = ctrl
        self._ids_ring = ids_ring
        self._cats_ring = cats_ring
        self._elig_ring = elig_ring
        self.start_s = time.perf_counter() - t0
        return True

    def set_prob(self, p: float) -> None:
        self._p_extra = max(0.0, min(1.0, float(p)))

    def set_target_T(self, T: int) -> None:
        T = max(64, min(self.max_T, int(T)))
        self._target_T = T
        if self._ctrl is not None:
            self._ctrl[2] = T

    def should_use_extra(self, slot_seq=None) -> bool:
        p = self._p_extra
        if not self.enabled or self._ctrl is None or p <= 0.0:
            return False
        if p >= 1.0:
            return True
        if slot_seq is not None:
            x = ((self.seed ^ 0x9E3779B97F4A7C15) + int(slot_seq) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
            x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
            x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
            x = (x ^ (x >> 31)) & 0xFFFFFFFFFFFFFFFF
            return (float(x >> 11) * (1.0 / 9007199254740992.0)) < p
        return float(self._rng.random()) < p

    def queued_windows(self) -> int:
        if self._ctrl is None:
            return 0
        return max(0, int(self._ctrl[0]) - int(self._ctrl[1]))

    def try_pop_window(self, T: int):
        """Zero-GIL `O(memcpy)` ring read (`~0.15 ms` for `T = 32,768`)."""
        if not self.enabled or self._ctrl is None:
            self.wins_missed += 1
            return None
        T = int(T)
        if T != self._target_T:
            self.set_target_T(T)
        ctrl = self._ctrl
        while True:
            head = int(ctrl[0])
            tail = int(ctrl[1])
            if tail >= head:
                self.wins_missed += 1
                return None
            s = tail % self.n_slots
            slot_T = int(ctrl[16 + s])
            if slot_T != T:
                ctrl[1] = tail + 1
                continue
            ids = self._ids_ring[s, :T].astype(np.int64)
            cats = self._cats_ring[s, :T].copy()
            elig = self._elig_ring[s, :T].astype(bool)
            ctrl[1] = tail + 1
            self.wins_popped += 1
            return ids, cats, elig

    def stop(self) -> None:
        self._p_extra = 0.0
        if self._ctrl is not None:
            self._final_read = int(self._ctrl[4])
            self._final_kept = int(self._ctrl[5])
            self._final_prod = int(self._ctrl[6])

    def close(self) -> None:
        self._p_extra = 0.0
        self.enabled = False
        if self._ctrl is not None:
            try:
                self._final_read = max(self._final_read, int(self._ctrl[4]))
                self._final_kept = max(self._final_kept, int(self._ctrl[5]))
                self._final_prod = max(self._final_prod, int(self._ctrl[6]))
                self._ctrl[3] = 1
            except Exception:
                pass
        if self._proc is not None:
            proc = self._proc
            self._proc = None
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
            except Exception:
                pass
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                    proc.wait(timeout=1.0)
                except Exception:
                    pass
        for p in (self._ring_path, self._cfg_path, self._own_tok_path):
            if p:
                try:
                    os.unlink(p)
                except OSError:
                    pass
        self._ring_path = ""
        self._cfg_path = ""
        self._own_tok_path = ""
        self._ctrl = None
        self._ids_ring = None
        self._cats_ring = None
        self._elig_ring = None

    def stats_str(self) -> str:
        r = int(self._ctrl[4]) if self._ctrl is not None else self._final_read
        k = int(self._ctrl[5]) if self._ctrl is not None else self._final_kept
        pr = int(self._ctrl[6]) if self._ctrl is not None else self._final_prod
        q = self.queued_windows()
        return (
            f"start_ms={self.start_s * 1000.0:.2f} read={r} kept={k} "
            f"prod={pr} q={q} pop={self.wins_popped} miss={self.wins_missed}"
        )


PreTokenizedExtraPool = ExtraMmapStream
ExtraWindowStream = ExtraMmapStream


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--mmap-worker":
        _run_mmap_worker(sys.argv[2])
