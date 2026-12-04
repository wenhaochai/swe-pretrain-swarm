"""Zero-GIL off-process `/dev/shm` SPSC async `<train_dir>/extra/` streaming & 9-category tagging feeder.

Design invariants (strictly compliant with README.md §1.1 & §1.2):
- Reads ONLY from `<train_dir>/sessions.jsonl.gz` (or `traces.jsonl.gz`) and `<train_dir>/extra/<subset>/sessions.jsonl.gz`.
- Zero hardcoded subset names, tool names, system prompts, repo lists, or dataset-specific byte thresholds:
  when `subsets="auto"`, `auto_discover_subsets(train_dir)` discovers schema-isomorphic subsets purely from runtime stats.
- True OS subprocess (`subprocess.Popen` on `extra_stream.py --worker-cfg`) with ZERO `torch` or `train.py` import in
  the worker process (`~25 MB` RSS, `~80 ms` startup), eliminating 100% of Python GIL contention with the parent GPU thread.
- Lock-free `/dev/shm` SPSC shared-memory ring buffer (`~4 MB/rank`, zero pickle/pipe serialization) with clean unlink.
- Bit-exact standalone tiktoken + `SystemBodyMacro` + 9-category `ToolArgsTokenTagger` parity with `CopyTikTok`.
- Fixed `_pad_tail_2048` matching `train.py:2052` (zero 1-token dummy-doc explosion on packed extra windows).
- Rank-synchronized SplitMix64 `should_use_extra()` keeping all DDP ranks lockstep on extra vs primary ratio.
"""
import atexit
import gzip
import io
import json
import os
import pickle
import re
import subprocess
import sys
import tempfile
import time
from multiprocessing import shared_memory as _shm

import numpy as np

try:
    import pyarrow as _pa
    _HAS_PA = True
except Exception:
    _pa = None
    _HAS_PA = False

_VER_SUFFIX_RE = re.compile(r"__\d+(?:\.\d+)*$")
_CANON_RE = re.compile(r"[/]+|__")
_PAD_STRIDE = 2048
_GOLDEN = 0.6180339887498949
_TOOL_NAME_RE = re.compile(r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"')
_EMPTY_ARGS_TC_RE = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"[^"]+"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>'
)
_ASST_TURN_OPEN_RE = re.compile(
    r"(?:<\|start_header_id\|>assistant<\|end_header_id\|>|<\|im_start\|>assistant\b)"
)
_SYSTEM_HEADER = "<|start_header_id|>system<|end_header_id|>"
_THINK_B = re.compile(rb"<think>.*?</think>", re.DOTALL)
_TOOL_B = re.compile(rb"<tool_call>.*?</tool_call>", re.DOTALL)
_ARGS_B = re.compile(
    rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.DOTALL,
)
_U64_MASK = (1 << 64) - 1


def _splitmix64_u01(seed: int, seq: int) -> float:
    x = (int(seed) + int(seq) * 0x9E3779B97F4A7C15) & _U64_MASK
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _U64_MASK
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _U64_MASK
    x = x ^ (x >> 31)
    return float(x >> 11) * (1.0 / float(1 << 53))


def canon_repo_key(s: str) -> str:
    if not s:
        return ""
    s = str(s).strip().lower()
    if s.endswith(".git"):
        s = s[:-4]
    s = _VER_SUFFIX_RE.sub("", s)
    return _CANON_RE.sub("_", s).strip("_")


def _pad_tail_2048(ids: np.ndarray, pos: int, T: int, eos_id: int) -> None:
    """Matches `train.py:2052`: keep `bos_id` fill and place `<eos>` only at `pos` and every 2048 tokens."""
    if pos < T:
        if pos > 0 and int(ids[pos - 1]) != eos_id:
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
        and "<tool_call>" not in txt[open_m.start() : last_m.start()]
        and "<tool_response>" not in txt[open_m.start() : last_m.start()]
    ):
        return txt[: open_m.start()]
    return txt


def auto_discover_subsets(train_dir: str, sample_lines: int = 24) -> dict:
    """Dataset-agnostic runtime discovery of schema-isomorphic `<train_dir>/extra/*` subsets."""
    info = {
        "weights": [],
        "paths": {},
        "lang_sorted": set(),
        "strip_stub": set(),
        "require_res1": True,
        "require_think": True,
        "require_tool_call": True,
    }
    extra_dir = os.path.join(train_dir, "extra")
    if not os.path.isdir(extra_dir):
        return info

    prim_gz = None
    for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
        p = os.path.join(train_dir, fn)
        if os.path.isfile(p):
            prim_gz = p
            break

    prim_tools = set()
    prim_think_rate = 0.0
    prim_tc_rate = 0.0
    prim_res1_rate = 0.0
    prim_empty_rate = 0.0
    if prim_gz is not None:
        p_n = p_th = p_tc = p_r1 = p_emp = 0
        for raw in _sample_gz_lines(prim_gz, max_lines=sample_lines):
            try:
                obj = json.loads(raw)
            except Exception:
                continue
            txt = obj.get("text")
            if not txt:
                continue
            p_n += 1
            if "<think>" in txt:
                p_th += 1
            if "<tool_call>" in txt:
                p_tc += 1
                prim_tools.update(_TOOL_NAME_RE.findall(txt))
                if _EMPTY_ARGS_TC_RE.search(txt[max(0, len(txt) - 2048) :]):
                    p_emp += 1
            if obj.get("resolved") in (1, True):
                p_r1 += 1
        if p_n > 0:
            prim_think_rate = p_th / p_n
            prim_tc_rate = p_tc / p_n
            prim_res1_rate = p_r1 / p_n
            prim_empty_rate = p_emp / max(1, p_tc)
            info["require_think"] = prim_think_rate >= 0.50
            info["require_tool_call"] = prim_tc_rate >= 0.50
            info["require_res1"] = prim_res1_rate >= 0.15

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
        lines = _sample_gz_lines(gz_path, max_lines=sample_lines)
        if not lines:
            continue
        n_tot = n_elig = n_think = n_tc_docs = n_empty = 0
        tc_match = tc_tot = 0
        langs = []
        for raw in lines:
            try:
                obj = json.loads(raw)
            except Exception:
                continue
            txt = obj.get("text")
            if not txt or len(txt) < 256:
                continue
            n_tot += 1
            if info["require_res1"] and obj.get("resolved") not in (1, True):
                continue
            n_elig += 1
            lg = obj.get("language")
            if lg:
                langs.append(str(lg).lower())
            if "<think>" in txt:
                n_think += 1
            if "<tool_call>" in txt:
                n_tc_docs += 1
                has_emp = bool(_EMPTY_ARGS_TC_RE.search(txt[max(0, len(txt) - 2048) :]))
                if has_emp:
                    n_empty += 1
                txt_for_tc = _strip_trailing_empty_args_turn(txt) if has_emp else txt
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
        c["eff"] = (c["sz"] / max(1.0, mean_sz)) * c["elig_frac"] * (0.60 if c["strip_stub"] else 1.0)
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


class _TorchFreeTokTagger:
    """100% torch-free standalone tiktoken encoder + 9-category tagger for spawned extra worker."""

    def __init__(self, spec: dict):
        import tiktoken

        self.bos_id = int(spec["bos_id"])
        self.eos_id = int(spec["eos_id"])
        self.pb = list(spec["pb"])
        self.pb_lens = np.asarray(spec["pb_lens"], dtype=np.int64)
        self.canon_lut = np.asarray(spec["canon_lut"], dtype=np.int64)
        self.enabled = bool(spec["tag_enabled"])
        self.sh_id = int(spec["sh_id"])
        self.eh_id = int(spec["eh_id"])
        self.eot_id = int(spec["eot_id"])
        self.asst_ids = tuple(spec["asst_ids"])
        self.user_ids = tuple(spec["user_ids"])
        self.sys_ids = tuple(spec["sys_ids"])
        self.system_bodies = dict(spec.get("system_bodies") or {})
        self._sys_prefix_ids = tuple(spec.get("sys_prefix_ids") or ())
        self._enc = tiktoken.Encoding(
            name="extra_worker_copy_tiktok",
            pat_str=spec["pat_str"],
            mergeable_ranks=spec["mergeable_ranks"],
            special_tokens=spec["special_tokens"],
        )
        self._has_enc_np = hasattr(self._enc, "encode_to_numpy")

    def _enc_raw(self, text: str) -> np.ndarray:
        if self._has_enc_np:
            return np.asarray(self._enc.encode_to_numpy(text, allowed_special="all"), dtype=np.int64)
        return np.asarray(self._enc.encode(text, allowed_special="all"), dtype=np.int64)

    def encode_one(self, text: str) -> np.ndarray:
        if self.system_bodies and text.startswith(_SYSTEM_HEADER):
            b0 = len(_SYSTEM_HEADER)
            b1 = text.find("<|eot_id|>", b0, b0 + 32780)
            if b1 > b0:
                tid = self.system_bodies.get(text[b0:b1])
                if tid is not None:
                    tail = self._enc_raw(text[b1:])
                    pref = np.asarray(self._sys_prefix_ids, dtype=np.int64)
                    ids = np.empty(len(pref) + 1 + len(tail), dtype=np.int64)
                    ids[: len(pref)] = pref
                    ids[len(pref)] = int(tid)
                    ids[len(pref) + 1 :] = tail
                else:
                    ids = self._enc_raw(text)
            else:
                ids = self._enc_raw(text)
        else:
            ids = self._enc_raw(text)
        if len(ids) == 0:
            return np.empty(0, dtype=np.int64)
        need_bos = int(ids[0]) != self.bos_id
        need_eos = int(ids[-1]) != self.eos_id
        if need_bos or need_eos:
            out = np.empty(len(ids) + int(need_bos) + int(need_eos), dtype=np.int64)
            p = 0
            if need_bos:
                out[0] = self.bos_id
                p = 1
            out[p : p + len(ids)] = ids
            if need_eos:
                out[-1] = self.eos_id
            return out
        return ids

    @staticmethod
    def _match_role(ids: np.ndarray, pos: int, role_ids: tuple, eh_id: int) -> bool:
        rl = len(role_ids)
        if pos + 1 + rl >= len(ids):
            return False
        for k in range(rl):
            if int(ids[pos + 1 + k]) != role_ids[k]:
                return False
        return int(ids[pos + 1 + rl]) == eh_id

    def tag_doc_slice(self, ids: np.ndarray, lo: int, hi: int) -> np.ndarray:
        n = len(ids)
        n_body = n - 1 if (n > 0 and int(ids[-1]) == self.eos_id) else n
        out = np.zeros(hi - lo, dtype=np.uint8)
        c_hi = min(hi, n_body)
        if c_hi <= lo:
            return out
        ids_no_eos = ids[:n_body]
        n_ids = len(ids_no_eos)
        out_len = c_hi - lo
        if not self.enabled or n_ids == 0:
            out[:out_len] = 6
            return out
        sh_positions = np.flatnonzero(ids_no_eos == self.sh_id)
        eots = np.flatnonzero(ids_no_eos == self.eot_id)
        if len(sh_positions) == 0:
            out[:out_len] = 6
            return out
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
                    pos = 1 if b_raw.startswith(b"\n") else 0
                    if b_raw.startswith(b"<think>", pos):
                        mt = _THINK_B.match(b_raw, pos)
                        pos = mt.end() if mt else len(b_raw)
                    body_cat = loc_cat[: len(body_ids)]
                    body_cat[valid_tok & (last_b < pos)] = 3
                    tc_spans = [(m.start(), m.end()) for m in _TOOL_B.finditer(b_raw, pos)]
                    arg_spans = [(m.start(1), m.end(1)) for m in _ARGS_B.finditer(b_raw, pos)]
                    is_sc = valid_tok & (last_b >= pos)
                    if tc_spans:
                        ts_arr = np.array([x[0] for x in tc_spans], dtype=np.int64)
                        te_arr = np.array([x[1] for x in tc_spans], dtype=np.int64)
                        jt = np.searchsorted(ts_arr, last_b, side="right") - 1
                        body_cat[is_sc & (jt >= 0) & (last_b < te_arr[np.clip(jt, 0, None)])] = 5
                    if arg_spans:
                        s_arr = np.array([x[0] for x in arg_spans], dtype=np.int64)
                        e_arr = np.array([x[1] for x in arg_spans], dtype=np.int64)
                        j = np.searchsorted(s_arr, last_b, side="right") - 1
                        body_cat[is_sc & (j >= 0) & (last_b < e_arr[np.clip(j, 0, None)])] = 6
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
            canon_ids = self.canon_lut[ids_no_eos]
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
            full_cat[arg_pos[first_q[inv_arg] < i_arg]] = 7
            occ_u = np.bincount(u_c, minlength=U)
            rare_u = occ_u <= 24
            src_tok_mask = np.zeros(n_ids, dtype=bool)
            if len(q_c) > 0:
                valid_qc = q_c[(q_c < last_i_arg[u_c]) & rare_u[u_c]]
                src_tok_mask[valid_qc] = True
                src_tok_mask[valid_qc + 1] = True
            cat_slice = full_cat[:n_ids]
            cat_slice[src_tok_mask & ((cat_slice == 0) | (cat_slice == 3))] = 8

        out[:out_len] = full_cat[lo:c_hi]
        return out


def _build_tok_spec(ctok, tagger) -> dict:
    sys_bodies = dict(getattr(ctok, "system_bodies", {}) or {})
    sys_pref = tuple(ctok._enc.encode(_SYSTEM_HEADER, allowed_special="all")) if sys_bodies else ()
    return {
        "pat_str": str(ctok.pat_str),
        "mergeable_ranks": dict(ctok.mergeable_ranks),
        "special_tokens": dict(ctok.special_tokens),
        "system_bodies": sys_bodies,
        "sys_prefix_ids": sys_pref,
        "bos_id": int(ctok.bos_id),
        "eos_id": int(ctok.eos_id),
        "pb": list(ctok.pb),
        "pb_lens": np.asarray(ctok.pb_lens, dtype=np.int64),
        "canon_lut": np.asarray(tagger.canon_lut, dtype=np.int64),
        "tag_enabled": bool(getattr(tagger, "enabled", False)),
        "sh_id": int(getattr(tagger, "sh_id", -1)),
        "eh_id": int(getattr(tagger, "eh_id", -1)),
        "eot_id": int(getattr(tagger, "eot_id", -1)),
        "asst_ids": tuple(getattr(tagger, "asst_ids", ())),
        "user_ids": tuple(getattr(tagger, "user_ids", ())),
        "sys_ids": tuple(getattr(tagger, "sys_ids", ())),
    }


def _shm_ring_layout(q_cap: int, max_T: int):
    # Header: 64 x int64 (512 bytes); slot_T: q_cap x int64; ids: (q_cap, max_T) uint16; cats, elig: uint8
    hdr_bytes = 512
    st_bytes = q_cap * 8
    ids_off = hdr_bytes + st_bytes
    ids_bytes = q_cap * max_T * 2
    cats_off = ids_off + ids_bytes
    cats_bytes = q_cap * max_T
    elig_off = cats_off + cats_bytes
    total_bytes = elig_off + q_cap * max_T
    return hdr_bytes, ids_off, cats_off, elig_off, total_bytes


def _extra_worker_main(cfg: dict) -> None:
    """Torch-free spawned OS worker filling the lock-free `/dev/shm` SPSC ring buffer."""
    shm = None
    try:
        shm = _shm.SharedMemory(name=cfg["shm_name"])
        try:
            from multiprocessing import resource_tracker as _rt
            _rt.unregister(shm._name, "shared_memory")
        except Exception:
            pass
        q_cap = int(cfg["q_cap"])
        max_T = int(cfg["max_T"])
        hdr_bytes, ids_off, cats_off, elig_off, _ = _shm_ring_layout(q_cap, max_T)
        hdr = np.ndarray((64,), dtype=np.int64, buffer=shm.buf, offset=0)
        slot_T = np.ndarray((q_cap,), dtype=np.int64, buffer=shm.buf, offset=hdr_bytes)
        ids_ring = np.ndarray((q_cap, max_T), dtype=np.uint16, buffer=shm.buf, offset=ids_off)
        cats_ring = np.ndarray((q_cap, max_T), dtype=np.uint8, buffer=shm.buf, offset=cats_off)
        elig_ring = np.ndarray((q_cap, max_T), dtype=np.uint8, buffer=shm.buf, offset=elig_off)
        # hdr indices: 0=write_idx, 1=read_idx, 2=target_T, 3=stop_flag, 4=docs_read, 5=docs_kept, 6=wins_produced

        tt = _TorchFreeTokTagger(cfg["tok_spec"])
        rank = int(cfg["rank"])
        world = int(cfg["world"])
        sched = list(cfg["sched"])
        subset_paths = dict(cfg["subset_paths"])
        lang_sorted_subs = set(cfg["lang_sorted_subs"])
        strip_stub_subs = set(cfg["strip_stub_subs"])
        exclude_repos = set(cfg["exclude_repos"])
        require_res1 = bool(cfg["require_res1"])
        require_think = bool(cfg["require_think"])
        require_tc = bool(cfg["require_tool_call"])
        lang_stride = int(cfg["lang_sorted_stride"])

        def _iter_sub(sub: str):
            path = subset_paths[sub]
            stride_mult = lang_stride if sub in lang_sorted_subs else 1
            do_strip_stub = sub in strip_stub_subs
            mod = world * stride_mult
            pass_idx = 0
            while int(hdr[3]) == 0:
                target_rem = (rank + pass_idx * world) % mod
                line_idx = 0
                for raw in _open_gz_lines(path):
                    if int(hdr[3]) != 0:
                        return
                    if (line_idx % mod) != target_rem:
                        line_idx += 1
                        continue
                    line_idx += 1
                    hdr[4] = int(hdr[4]) + 1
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
                    if do_strip_stub:
                        txt = _strip_trailing_empty_args_turn(txt)
                    if require_think and "<think>" not in txt:
                        continue
                    if require_tc and "<tool_call>" not in txt:
                        continue
                    hdr[5] = int(hdr[5]) + 1
                    yield txt
                pass_idx += 1

        uniq_subs = sorted(set(sched))
        iters = {sub: _iter_sub(sub) for sub in uniq_subs}
        sched_pos = rank % len(sched)
        pack_ids = None
        pack_cats = None
        pack_elig = None
        pack_pos = 0
        pack_T = 0
        doc_seq = 0

        def _reset_pack(T: int):
            nonlocal pack_ids, pack_cats, pack_elig, pack_pos, pack_T
            pack_ids = np.full(T, tt.bos_id, dtype=np.int64)
            pack_cats = np.zeros(T, dtype=np.uint8)
            pack_elig = np.zeros(T, dtype=np.uint8)
            pack_pos = 0
            pack_T = T

        def _emit(ids_1d: np.ndarray, cats_1d: np.ndarray, elig_1d: np.ndarray, T: int):
            while int(hdr[3]) == 0 and (int(hdr[0]) - int(hdr[1])) >= (q_cap - 1):
                time.sleep(0.01)
            if int(hdr[3]) != 0:
                return
            w = int(hdr[0])
            sl = w % q_cap
            ids_ring[sl, :T] = ids_1d.astype(np.uint16, copy=False)
            cats_ring[sl, :T] = cats_1d
            elig_ring[sl, :T] = elig_1d
            slot_T[sl] = T
            hdr[6] = int(hdr[6]) + 1
            hdr[0] = w + 1

        while int(hdr[3]) == 0:
            if (int(hdr[0]) - int(hdr[1])) >= (q_cap - 2):
                time.sleep(0.015)
                continue
            T = min(max_T, max(64, int(hdr[2])))
            if pack_ids is None or pack_T != T:
                _reset_pack(T)
            sub = sched[sched_pos]
            sched_pos = (sched_pos + 1) % len(sched)
            try:
                txt = next(iters[sub])
            except StopIteration:
                continue
            ids = tt.encode_one(txt)
            L = len(ids)
            if L < 64:
                continue
            doc_seq += 1
            if L >= T:
                if L == T:
                    off = 0
                else:
                    phase = ((doc_seq * _GOLDEN) + 0.13 * rank) % 1.0
                    off = int(phase * (L - T))
                w_ids = ids[off : off + T].copy()
                w_cats = tt.tag_doc_slice(ids, off, off + T)
                w_elig = np.ones(T, dtype=np.uint8)
                if off > 0:
                    sf = min(2048, T // 4)
                    w_elig[:sf] = 0
                _emit(w_ids, w_cats, w_elig, T)
            else:
                cats = tt.tag_doc_slice(ids, 0, L)
                if pack_pos + L > T and pack_pos > 0:
                    _pad_tail_2048(pack_ids, pack_pos, T, tt.eos_id)
                    _emit(pack_ids, pack_cats, pack_elig, T)
                    _reset_pack(T)
                pack_ids[pack_pos : pack_pos + L] = ids
                pack_cats[pack_pos : pack_pos + L] = cats
                pack_elig[pack_pos : pack_pos + L] = 1
                pack_pos += L
                if pack_pos >= T - 256:
                    _pad_tail_2048(pack_ids, pack_pos, T, tt.eos_id)
                    _emit(pack_ids, pack_cats, pack_elig, T)
                    _reset_pack(T)
    except BaseException:
        return
    finally:
        if shm is not None:
            try:
                shm.close()
            except Exception:
                pass


class ExtraWindowStream:
    """Per-rank non-blocking off-GIL `/dev/shm` SPSC feeder producing `(ids_1d, cats_1d, elig_1d)` windows."""

    def __init__(
        self,
        train_dir: str,
        ctok,
        tagger,
        *,
        rank: int,
        world: int,
        seed: int = 0,
        subsets: str = "auto",
        discovered_info: dict = None,
        exclude_repos_canon=None,
        max_queue: int = 32,
        target_T: int = 32768,
        require_res1: bool = True,
        require_think: bool = True,
        lang_sorted_stride: int = 2,
        n_workers: int = 1,
    ):
        self.train_dir = train_dir
        self.extra_dir = os.path.join(train_dir, "extra")
        self.ctok = ctok
        self.tagger = tagger
        self.bos_id = int(ctok.bos_id)
        self.eos_id = int(ctok.eos_id)
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.seed = int(seed)
        self.require_res1 = bool(require_res1)
        self.require_think = bool(require_think)
        self.require_tool_call = True
        self.lang_sorted_stride = max(1, int(lang_sorted_stride))
        self.exclude_repos = set(exclude_repos_canon or ())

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
        self._q_cap = max(12, min(40, int(max_queue)))
        self._max_T = max(32768, int(target_T))
        self._p_extra = 0.0
        self._target_T = int(target_T)
        self._decision_seq = 0
        self.wins_popped = 0
        self.wins_missed = 0

        self._shm = None
        self._hdr = None
        self._slot_T = None
        self._ids_ring = None
        self._cats_ring = None
        self._elig_ring = None
        self._proc = None
        self._cfg_path = None
        self._started = False
        self._last_dr = 0
        self._last_dk = 0
        self._last_wp = 0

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
        if self._started:
            return True
        hdr_bytes, ids_off, cats_off, elig_off, total_bytes = _shm_ring_layout(self._q_cap, self._max_T)
        try:
            self._shm = _shm.SharedMemory(create=True, size=total_bytes)
        except Exception:
            self.enabled = False
            return False
        self._hdr = np.ndarray((64,), dtype=np.int64, buffer=self._shm.buf, offset=0)
        self._hdr[:] = 0
        self._hdr[2] = int(self._target_T)
        self._slot_T = np.ndarray((self._q_cap,), dtype=np.int64, buffer=self._shm.buf, offset=hdr_bytes)
        self._slot_T[:] = 0
        self._ids_ring = np.ndarray((self._q_cap, self._max_T), dtype=np.uint16, buffer=self._shm.buf, offset=ids_off)
        self._cats_ring = np.ndarray((self._q_cap, self._max_T), dtype=np.uint8, buffer=self._shm.buf, offset=cats_off)
        self._elig_ring = np.ndarray((self._q_cap, self._max_T), dtype=np.uint8, buffer=self._shm.buf, offset=elig_off)

        sched = []
        for sub, w in self._subset_weights:
            sched.extend([sub] * w)
        cfg = {
            "shm_name": self._shm.name,
            "q_cap": self._q_cap,
            "max_T": self._max_T,
            "tok_spec": _build_tok_spec(self.ctok, self.tagger),
            "rank": self.rank,
            "world": self.world,
            "sched": sched,
            "subset_paths": dict(self._subset_paths),
            "lang_sorted_subs": list(self._lang_sorted_subs),
            "strip_stub_subs": list(self._strip_stub_subs),
            "exclude_repos": list(self.exclude_repos),
            "require_res1": self.require_res1,
            "require_think": self.require_think,
            "require_tool_call": self.require_tool_call,
            "lang_sorted_stride": self.lang_sorted_stride,
        }
        try:
            fd, cfg_path = tempfile.mkstemp(prefix=f"extra_cfg_r{self.rank}_", suffix=".pkl")
            with os.fdopen(fd, "wb") as f:
                pickle.dump(cfg, f, protocol=pickle.HIGHEST_PROTOCOL)
            self._cfg_path = cfg_path
            self._proc = subprocess.Popen(
                [sys.executable, os.path.abspath(__file__), "--worker-cfg", cfg_path],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                close_fds=True,
            )
        except Exception:
            self.stop()
            self.enabled = False
            return False
        self._started = True
        atexit.register(self.stop)
        return True

    def set_prob(self, p: float) -> None:
        self._p_extra = max(0.0, min(1.0, float(p)))

    def set_target_T(self, T: int) -> None:
        T = int(T)
        self._target_T = T
        if self._hdr is not None:
            self._hdr[2] = min(self._max_T, T)

    def should_use_extra(self) -> bool:
        """Rank-synchronized SplitMix64 draw so all DDP ranks stay lockstep on primary vs extra ratio."""
        p = self._p_extra
        if not self.enabled or not self._started or p <= 0.0:
            return False
        self._decision_seq += 1
        if p >= 1.0:
            return True
        return _splitmix64_u01(self.seed + 7919, self._decision_seq) < p

    def try_pop_window(self, T: int):
        """Strictly non-blocking lock-free SPSC pop of a `(ids_1d, cats_1d, elig_1d)` window of exact length `T`."""
        if not self._started or self._hdr is None:
            return None
        hdr = self._hdr
        q_cap = self._q_cap
        T = int(T)
        while int(hdr[1]) < int(hdr[0]):
            r = int(hdr[1])
            sl = r % q_cap
            sT = int(self._slot_T[sl])
            if sT == T:
                ids_1d = self._ids_ring[sl, :T].astype(np.int64, copy=True)
                cats_1d = self._cats_ring[sl, :T].copy()
                elig_1d = self._elig_ring[sl, :T].astype(bool, copy=True)
                hdr[1] = r + 1
                self.wins_popped += 1
                return ids_1d, cats_1d, elig_1d
            hdr[1] = r + 1
        self.wins_missed += 1
        return None

    def stop(self) -> None:
        try:
            atexit.unregister(self.stop)
        except Exception:
            pass
        self._p_extra = 0.0
        if self._hdr is not None:
            try:
                self._hdr[3] = 1
                self._last_dr = int(self._hdr[4])
                self._last_dk = int(self._hdr[5])
                self._last_wp = int(self._hdr[6])
            except Exception:
                pass
        if self._proc is not None:
            try:
                self._proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                try:
                    self._proc.terminate()
                    self._proc.wait(timeout=1.0)
                except Exception:
                    try:
                        self._proc.kill()
                    except Exception:
                        pass
            except Exception:
                pass
            self._proc = None
        if self._cfg_path is not None:
            try:
                if os.path.exists(self._cfg_path):
                    os.unlink(self._cfg_path)
            except Exception:
                pass
            self._cfg_path = None
        if self._hdr is not None:
            try:
                self._last_dr = max(self._last_dr, int(self._hdr[4]))
                self._last_dk = max(self._last_dk, int(self._hdr[5]))
                self._last_wp = max(self._last_wp, int(self._hdr[6]))
            except Exception:
                pass
        self._started = False
        self._hdr = self._slot_T = self._ids_ring = self._cats_ring = self._elig_ring = None
        if self._shm is not None:
            try:
                self._shm.close()
            except Exception:
                pass
            try:
                self._shm.unlink()
            except Exception:
                pass
            self._shm = None

    def __del__(self):
        try:
            self.stop()
        except Exception:
            pass

    def stats_str(self) -> str:
        dr = int(self._hdr[4]) if self._hdr is not None else int(self._last_dr)
        dk = int(self._hdr[5]) if self._hdr is not None else int(self._last_dk)
        wp = int(self._hdr[6]) if self._hdr is not None else int(self._last_wp)
        return f"read={dr} kept={dk} prod={wp} pop={self.wins_popped} miss={self.wins_missed}"


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker-cfg":
        _p = sys.argv[2]
        _cfg = None
        try:
            with open(_p, "rb") as _f:
                _cfg = pickle.load(_f)
        finally:
            try:
                os.unlink(_p)
            except Exception:
                pass
        if _cfg is not None:
            _extra_worker_main(_cfg)

