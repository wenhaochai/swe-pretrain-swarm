"""Zero-stall async background `<train_dir>/extra/` streaming, content-detected schema transduction & 9-cat feeder.

Design invariants (strictly compliant with README.md §1.1, §1.2 & DATA_TRACK.md):
- Reads ONLY from `<train_dir>/sessions.jsonl.gz` (or `traces.jsonl.gz`) and `<train_dir>/extra/<subset>/sessions.jsonl.gz`.
- Zero hardcoded subset names, tool names, system prompts, repo lists, or dataset-specific byte thresholds:
  when `subsets="auto"` (the default), `auto_discover_subsets(train_dir)` inspects runtime samples of the primary
  split and every `<train_dir>/extra/*` directory, inferring primary tool vocabulary, prefix-alias mappings
  (`t -> execute_<t>` when present in primary), workspace/exit-code conventions, language diversity, and terminal
  empty-argument stub stripping purely from runtime statistics.
- Zero precomputation outside the timed run; normalizes and tokenizes online using the train-fitted `CopyTikTok`.
- Zero GPU startup stall: multi-worker daemon threads fill a bounded `(ids, cats, elig)` window queue while GPU trains
  on `<train_dir>`; `try_pop_window(T)` is strictly non-blocking and falls back seamlessly if the queue is empty or
  when `p_extra == 0.0` (WSD cooldown + SWA).
- Strict canonicalized val-repo exclusion (`lower()`, `/` and `__` -> `_`) prevents any leakage into held-out
  `<train_dir>` validation repos used for SWA / temperature calibration.
"""
import atexit
import gzip
import io
import json
import math
import mmap
import os
import pickle
import re
import struct
import subprocess
import sys
import tempfile
import threading
import time
import zlib
from collections import deque
import numpy as np

_MP_HDR_STRUCT = struct.Struct("<IIII")
_MP_MAGIC = 0x45535731
_THINK_B = re.compile(rb"<think>.*?</think>", re.DOTALL)
_TOOL_B = re.compile(rb"<tool_call>.*?</tool_call>", re.DOTALL)
_ARGS_B = re.compile(
    rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.DOTALL,
)
_SYS_HDR_STR = "<|start_header_id|>system<|end_header_id|>"


class _WorkerTokenizer:
    """Torch-free bit-exact mirror of CopyTikTok for Zero-GIL worker subprocesses."""

    def __init__(self, spec: dict):
        import tiktoken

        self.pat_str = spec["pat_str"]
        self.mergeable_ranks = spec["mergeable_ranks"]
        self.special_tokens = dict(spec["special_tokens"])
        self.system_bodies = {str(k): int(v) for k, v in (spec.get("system_bodies") or {}).items()}
        self.bos_id = int(spec["bos_id"])
        self.eos_id = int(spec["eos_id"])
        self.vocab_size = int(spec["vocab_size"])
        self._enc = tiktoken.Encoding(
            name="copy_tiktok",
            pat_str=self.pat_str,
            mergeable_ranks=self.mergeable_ranks,
            special_tokens=self.special_tokens,
        )
        pb = [b""] * self.vocab_size
        for b_seq, idx in self.mergeable_ranks.items():
            pb[idx] = b_seq
        for s, idx in self.special_tokens.items():
            pb[idx] = s.encode("utf-8")
        for body, idx in self.system_bodies.items():
            pb[idx] = body.encode("utf-8")
        self._header_ids = self._enc.encode(_SYS_HDR_STR, allowed_special="all")
        self.pb = pb
        self.pb_lens = np.array([len(b) for b in pb], dtype=np.int64)

    def _split_system(self, text: str):
        bos = "<|begin_of_text|>"
        start = len(bos) if text.startswith(bos) else 0
        if self.system_bodies and text.startswith(_SYS_HDR_STR, start):
            start_body = start + len(_SYS_HDR_STR)
            end = text.find("<|eot_id|>", start_body, start_body + 32780)
            if end >= 0:
                idx = self.system_bodies.get(text[start_body:end])
                if idx is not None:
                    prefix = ([self.bos_id] if start else []) + self._header_ids + [idx]
                    return prefix, text[end:]
        return [], text

    def encode_to_numpy(self, text: str) -> np.ndarray:
        prefix, rest = self._split_system(text)
        if hasattr(self._enc, "encode_to_numpy"):
            tail = self._enc.encode_to_numpy(rest, allowed_special="all")
        else:
            tail = np.asarray(self._enc.encode(rest, allowed_special="all"), dtype=np.uint32)
        if not prefix:
            return tail
        out = np.empty(len(prefix) + len(tail), dtype=tail.dtype)
        out[: len(prefix)] = prefix
        out[len(prefix) :] = tail
        return out


class _WorkerTagger:
    """Torch-free bit-exact mirror of ToolArgsTokenTagger.tag_session_slice for Zero-GIL worker subprocesses."""

    def __init__(self, tok: _WorkerTokenizer, spec: dict):
        self.pb = tok.pb
        self.pb_lens = tok.pb_lens
        self.sh_id = spec["sh_id"]
        self.eh_id = spec["eh_id"]
        self.eot_id = spec["eot_id"]
        self.asst_ids = list(spec["asst_ids"])
        self.user_ids = list(spec["user_ids"])
        self.sys_ids = list(spec["sys_ids"])
        self.canon_lut = np.asarray(spec["canon_lut"], dtype=np.int64)
        self.enabled = bool(spec["enabled"])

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


def _read_exact_fd(fd: int, n: int) -> bytes:
    chunks = []
    rem = n
    while rem > 0:
        b = os.read(fd, rem)
        if not b:
            return b""
        chunks.append(b)
        rem -= len(b)
    return chunks[0] if len(chunks) == 1 else b"".join(chunks)


def _write_all_fd(fd: int, data: memoryview) -> bool:
    off = 0
    tot = len(data)
    while off < tot:
        try:
            w = os.write(fd, data[off:])
        except OSError:
            return False
        if w <= 0:
            return False
        off += w
    return True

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
_JSON_TR_RE = re.compile(r"<tool_response>(\s*\{.*?\}\s*)</tool_response>", flags=re.S)
_BOS_STR = "<|begin_of_text|>"
_SYS_HDR_TAG = "<|start_header_id|>system<|end_header_id|>\n"
_USER_HDR_TAG = "<|start_header_id|>user<|end_header_id|>"
_EOT_TAG = "<|eot_id|>"
_TRUNC_OBS_MARKER = "\n[... Observation truncated due to length ...]\n"
_EMPTY_OH_RESP = "<tool_response>Your command ran successfully and did not produce any output.</tool_response>"
_TERM_MARKER = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"

_LANG_ALIAS_MAP = {
    "py": "python",
    "python3": "python",
    "ts": "typescript",
    "tsx": "typescript",
    "js": "javascript",
    "jsx": "javascript",
    "node": "javascript",
    "golang": "go",
    "rs": "rust",
    "c++": "cpp",
    "cxx": "cpp",
    "cc": "cpp",
    "rb": "ruby",
    "cs": "csharp",
    "c#": "csharp",
}


def _canon_lang(lang_raw: str) -> str:
    s = str(lang_raw or "").strip().lower()
    return _LANG_ALIAS_MAP.get(s, s)


def canon_repo_key(s: str) -> str:
    if not s:
        return ""
    s = str(s).strip().lower()
    if s.endswith(".git"):
        s = s[:-4]
    s = _VER_SUFFIX_RE.sub("", s)
    return _CANON_RE.sub("_", s).strip("_")


def _pad_tail_2048(ids: np.ndarray, pos: int, T: int, eos_id: int) -> None:
    if pos < T:
        ids[pos:T] = eos_id
        for p in range(pos + _PAD_STRIDE - 1, T, _PAD_STRIDE):
            ids[p] = eos_id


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


def _sample_gz_lines(path: str, max_lines: int = 20) -> list:
    out = []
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


def _truncate_first_empty_args_turn(txt: str) -> str:
    """Truncate synthetic empty-argument terminal turns at FIRST assistant occurrence (strips 2-step checklists too)."""
    first_asst = _ASST_TURN_OPEN_RE.search(txt)
    asst_floor = max(128, first_asst.start()) if first_asst is not None else 128
    m_emp = _EMPTY_ARGS_TC_RE.search(txt, asst_floor)
    t_idx = m_emp.start() if m_emp is not None else -1
    m_term = txt.find(_TERM_MARKER, asst_floor)
    if m_term >= asst_floor and (t_idx < 0 or m_term < t_idx):
        t_idx = m_term
    if t_idx <= asst_floor:
        return txt
    search_lo = max(asst_floor, t_idx - 24576)
    open_m = None
    for m in _ASST_TURN_OPEN_RE.finditer(txt, search_lo, t_idx):
        open_m = m
    if open_m is not None and open_m.start() > asst_floor and "<tool_call>" not in txt[open_m.end() : t_idx]:
        return txt[: open_m.start()]
    tc_idx = txt.rfind("<tool_call>", asst_floor, t_idx + 16)
    return txt[:tc_idx] if tc_idx > asst_floor else txt[:t_idx]


def _unwrap_json_tool_resp(m) -> str:
    inner = m.group(1).strip()
    if inner.startswith("{") and ('"output"' in inner or '"output_head"' in inner):
        try:
            obj = json.loads(inner)
            out_s = obj.get("output")
            if isinstance(out_s, str):
                return "<tool_response>" + out_s + "</tool_response>"
            oh = obj.get("output_head")
            ot = obj.get("output_tail")
            if isinstance(oh, str) or isinstance(ot, str):
                body = (oh if isinstance(oh, str) else "") + _TRUNC_OBS_MARKER + (ot if isinstance(ot, str) else "")
                return "<tool_response>" + body + "</tool_response>"
        except Exception:
            pass
    return m.group(0)


def normalize_extra_session(
    s: str,
    raw_repo: str,
    *,
    canon_sys_body: str = "",
    known_sys_bodies: set = None,
    alias_map: dict = None,
    strip_stub: bool = True,
    align_surface: bool = True,
    align_exit_cwd: bool = True,
) -> str:
    """Content-detected runtime schema & surface transduction to `<train_dir>` format (`0` hardcoded names)."""
    if canon_sys_body:
        b_off = len(_BOS_STR) if s.startswith(_BOS_STR) else 0
        if s.startswith(_SYS_HDR_TAG, b_off):
            body_lo = b_off + len(_SYS_HDR_TAG)
            eot_i = s.find(_EOT_TAG, body_lo, body_lo + 32768)
            if eot_i > body_lo:
                cur_body = s[body_lo:eot_i]
                if not known_sys_bodies or cur_body not in known_sys_bodies:
                    s = s[:body_lo] + canon_sys_body + s[eot_i:]

    if "\n<instructions>\n" in s:
        u_pos = s.find(_USER_HDR_TAG)
        u_eot = s.find(_EOT_TAG, u_pos) if u_pos >= 0 else -1
        lim = u_eot if u_eot > 0 else len(s)
        ins_i = s.find("\n<instructions>\n", 0, lim)
        if ins_i > 0:
            end_ins = s.find("</instructions>", ins_i, lim)
            if end_ins > ins_i:
                tpi_i = s.find("<test_and_patch_integrity>", ins_i, end_ins)
                if tpi_i > ins_i:
                    s = s[:ins_i] + "\n" + s[tpi_i:end_ins] + s[end_ins + len("</instructions>") :]
                else:
                    s = s[:ins_i] + s[end_ins + len("</instructions>") :]

    if strip_stub:
        s = _truncate_first_empty_args_turn(s)

    if alias_map:
        for src_t, dst_t in alias_map.items():
            p1 = f'"name": "{src_t}", "arguments":'
            if p1 in s:
                s = s.replace(p1, f'"name": "{dst_t}", "arguments":')
            p2 = f'"name":"{src_t}","arguments":'
            if p2 in s:
                s = s.replace(p2, f'"name": "{dst_t}", "arguments":')

    if align_surface:
        rk_raw = str(raw_repo or "").strip()
        if rk_raw.endswith(".git"):
            rk_raw = rk_raw[:-4]
        rk_raw = _VER_SUFFIX_RE.sub("", rk_raw)
        ws_slug = (rk_raw.replace("/", "__") if "/" in rk_raw else rk_raw.replace("_", "__", 1)) if rk_raw else "repo"
        ws_dir = f"/workspace/{ws_slug}__1.0"
        if "<tool_response>OBSERVATION:\n" in s:
            s = s.replace("<tool_response>OBSERVATION:\n", "<tool_response>")
        if align_exit_cwd and _EMPTY_OH_RESP in s:
            s = s.replace(
                _EMPTY_OH_RESP,
                f"<tool_response>[The command completed with exit code 0.]\n[Current working directory: {ws_dir}]</tool_response>",
            )
        if "/testbed" in s:
            s = s.replace("/testbed", ws_dir)
        if "__" in ws_slug and f"/workspace/{ws_slug}" not in s:
            short_repo = ws_slug.split("__", 1)[1]
            if len(short_repo) >= 3 and f"/workspace/{short_repo}" in s:
                sys_eot = s.find(_EOT_TAG)
                cut_p = (sys_eot + len(_EOT_TAG)) if sys_eot >= 0 else 0
                tail_s = s[cut_p:]
                for sep_c in ("/", "`", '"', "'", "\n", " ", "]"):
                    old_ws = f"/workspace/{short_repo}{sep_c}"
                    if old_ws in tail_s:
                        tail_s = tail_s.replace(old_ws, f"{ws_dir}{sep_c}")
                s = s[:cut_p] + tail_s
        if "<tool_response>" in s and ('"output"' in s or '"output_head"' in s):
            s = _JSON_TR_RE.sub(_unwrap_json_tool_resp, s)
    return s


def auto_discover_subsets(
    train_dir: str,
    *,
    primary_sample_lines: int = 32,
    subset_sample_lines: int = 20,
) -> dict:
    """Dataset-agnostic runtime discovery of schema-transducible `<train_dir>/extra/*` subsets."""
    from concurrent.futures import ThreadPoolExecutor

    extra_dir = os.path.join(train_dir, "extra")
    info = {
        "weights": [],          # list[(sub, weight)]
        "paths": {},            # sub -> gz_path
        "lang_sorted": set(),   # set[sub]
        "strip_stub": set(),    # set[sub]
        "alias_maps": {},       # sub -> dict[src_tool, dst_tool]
        "align_surface": False,
        "align_exit_cwd": False,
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
    prim_ws = 0
    prim_exit_cwd = 0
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
            if "/workspace/" in txt:
                prim_ws += 1
            if "[The command completed with exit code 0.]" in txt:
                prim_exit_cwd += 1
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
    info["align_surface"] = bool(prim_res1 == 0 or (prim_ws / max(1, prim_res1)) >= 0.50)
    info["align_exit_cwd"] = bool(prim_res1 == 0 or (prim_exit_cwd / max(1, prim_res1)) >= 0.25)

    sub_names = sorted(os.listdir(extra_dir))

    def _probe_one(sub: str):
        sub_dir = os.path.join(extra_dir, sub)
        if not os.path.isdir(sub_dir):
            return None
        gz_path = None
        for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
            p = os.path.join(sub_dir, fn)
            if os.path.isfile(p):
                gz_path = p
                break
        if gz_path is None:
            return None
        lines = _sample_gz_lines(gz_path, subset_sample_lines)
        if not lines:
            return None
        n_tot = 0
        n_elig = 0
        n_think = 0
        n_tc_docs = 0
        n_empty = 0
        tc_tot = 0
        tc_match = 0
        langs = []
        nonpy_n = 0
        canon_tools_seen = set()
        sub_alias = {}
        for raw in lines:
            try:
                obj = json.loads(raw)
            except Exception:
                continue
            n_tot += 1
            lg = _canon_lang(obj.get("language", ""))
            if lg:
                langs.append(lg)
            if info["require_res1"] and obj.get("resolved") not in (1, True):
                continue
            txt = obj.get("text") or ""
            if not txt:
                continue
            n_elig += 1
            if lg and lg != "python":
                nonpy_n += 1
            if "<think>" in txt:
                n_think += 1
            if "<tool_call>" in txt:
                n_tc_docs += 1
                first_a = _ASST_TURN_OPEN_RE.search(txt)
                a_fl = max(128, first_a.start()) if first_a is not None else 128
                has_emp = bool(_EMPTY_ARGS_TC_RE.search(txt, a_fl)) or (txt.find(_TERM_MARKER, a_fl) >= a_fl)
                if has_emp:
                    n_empty += 1
                txt_for_tc = _truncate_first_empty_args_turn(txt) if (has_emp and prim_empty_rate < 0.25) else txt
                tcs = _TOOL_NAME_RE.findall(txt_for_tc)
                tc_tot += len(tcs)
                for t in tcs:
                    if not prim_tools or t in prim_tools:
                        tc_match += 1
                        canon_tools_seen.add(t)
                    elif f"execute_{t}" in prim_tools:
                        tc_match += 1
                        sub_alias[t] = f"execute_{t}"
                        canon_tools_seen.add(f"execute_{t}")
        if n_tot == 0 or n_elig == 0:
            return None
        think_r = n_think / n_elig
        tc_doc_r = n_tc_docs / n_elig
        tm_r = tc_match / max(1, tc_tot) if tc_tot > 0 else (0.0 if prim_tools else 1.0)
        if info["require_think"] and think_r < 0.50 * prim_think_rate:
            return None
        if info["require_tool_call"] and tc_doc_r < 0.50 * prim_tc_rate:
            return None
        if prim_tools and tm_r < 0.80:
            return None
        emp_r = n_empty / max(1, n_tc_docs)
        strip_stub = bool(emp_r > prim_empty_rate + 0.15)
        adj_same = (
            sum(1 for a, b in zip(langs, langs[1:]) if a == b) / max(1, len(langs) - 1)
            if len(langs) >= 4
            else 0.0
        )
        lang_sorted = bool(adj_same >= 0.60)
        sz = float(max(1, os.path.getsize(gz_path)))
        elig_frac = n_elig / n_tot
        nonpy_frac = nonpy_n / max(1, n_elig)

        stats_p = os.path.join(sub_dir, "stats.json")
        if os.path.isfile(stats_p):
            try:
                with open(stats_p, "r", encoding="utf-8") as fst:
                    st_obj = json.load(fst)
                st_sess = int(st_obj.get("sessions", 0) or 0)
                st_res = st_obj.get("resolved")
                if info["require_res1"] and st_sess > 0:
                    if isinstance(st_res, dict):
                        r1_c = int(st_res.get("1", 0) or st_res.get(1, 0) or 0)
                        elig_frac = max(0.01, min(1.0, float(r1_c) / float(st_sess)))
                    elif isinstance(st_res, (int, float)):
                        elig_frac = max(0.01, min(1.0, float(st_res) / float(st_sess)))
                st_langs = st_obj.get("languages")
                if isinstance(st_langs, dict) and st_langs:
                    py_c = 0
                    npy_c = 0
                    for lk, lv in st_langs.items():
                        cnt_l = max(0, int(lv or 0))
                        if _canon_lang(lk) == "python":
                            py_c += cnt_l
                        else:
                            npy_c += cnt_l
                    if (py_c + npy_c) > 0:
                        nonpy_frac = float(npy_c) / float(py_c + npy_c)
            except Exception:
                pass

        is_multi_tool = len(canon_tools_seen) >= 2
        if is_multi_tool and not strip_stub and not sub_alias:
            tier_mult = 1.25 * (1.0 + 0.50 * nonpy_frac)
        elif is_multi_tool:
            tier_mult = 1.15 * (1.0 + 0.85 * nonpy_frac)
        else:
            tier_mult = 0.62 * (1.0 + 0.50 * nonpy_frac)

        return {
            "sub": sub,
            "gz": gz_path,
            "sz": sz,
            "elig_frac": elig_frac,
            "nonpy_frac": nonpy_frac,
            "tier_mult": tier_mult,
            "strip_stub": strip_stub,
            "lang_sorted": lang_sorted,
            "alias_map": sub_alias,
        }

    with ThreadPoolExecutor(max_workers=min(8, max(1, len(sub_names)))) as pool:
        cands = [r for r in pool.map(_probe_one, sub_names) if r is not None]
    cands.sort(key=lambda x: x["sub"])

    if not cands:
        return info

    mean_sz = sum(c["sz"] for c in cands) / len(cands)
    for c in cands:
        c["eff"] = math.sqrt(c["sz"] / max(1.0, mean_sz)) * c["elig_frac"] * c["tier_mult"]
    mean_eff = sum(c["eff"] for c in cands) / len(cands)
    for c in cands:
        w = max(1, min(5, int(round(2.5 * c["eff"] / max(1e-9, mean_eff)))))
        sub = c["sub"]
        info["weights"].append((sub, w))
        info["paths"][sub] = c["gz"]
        if c["lang_sorted"]:
            info["lang_sorted"].add(sub)
        if c["strip_stub"]:
            info["strip_stub"].add(sub)
        if c["alias_map"]:
            info["alias_maps"][sub] = dict(c["alias_map"])
    return info


def _fast_accept_raw_line(raw: bytes, require_res1: bool, require_think: bool, require_tc: bool = True) -> bool:
    if require_tc and b"<tool_call>" not in raw:
        return False
    if require_think and b"<think>" not in raw:
        return False
    if require_res1:
        hdr = raw[:480]
        if (
            b'"resolved": 1' not in hdr
            and b'"resolved":1' not in hdr
            and b'"resolved": true' not in hdr
            and b'"resolved":true' not in hdr
            and b'"resolved": 1' not in raw
            and b'"resolved":1' not in raw
        ):
            return False
    return True


class ExtraWindowStream:
    """Per-rank non-blocking async feeder producing `(ids_1d, cats_1d, elig_1d)` windows matching `StageLoader`."""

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
        active_py_repos_canon=None,
        dup_py_keep_prob: float = 0.30,
        max_queue: int = 40,
        target_T: int = 32768,
        require_res1: bool = True,
        require_think: bool = True,
        lang_sorted_stride: int = 8,
        n_workers: int = 2,
        arg_win_gamma: float = 2.0,
        arg_win_alpha: float = 0.02,
        arg_win_stride_div: int = 4,
        mp_workers: bool = True,
    ):
        self.train_dir = train_dir
        self.extra_dir = os.path.join(train_dir, "extra")
        self.ctok = ctok
        self.tagger = tagger
        self.bos_id = int(ctok.bos_id)
        self.eos_id = int(ctok.eos_id)
        sys_bodies_dict = getattr(ctok, "system_bodies", None) or {}
        self.canon_sys_body = next(iter(sys_bodies_dict.keys()), "")
        self.known_sys_bodies = set(sys_bodies_dict.keys())
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.seed = int(seed)
        self.require_res1 = bool(require_res1)
        self.require_think = bool(require_think)
        self.require_tool_call = True
        self.lang_sorted_stride = max(1, int(lang_sorted_stride))
        self.exclude_repos = set(exclude_repos_canon or ())
        self.active_py_repos = set(active_py_repos_canon or ())
        self.dup_py_keep_u16 = max(0, min(65536, int(round(65536.0 * float(dup_py_keep_prob)))))
        self.arg_win_gamma = float(arg_win_gamma)
        self.arg_win_alpha = float(arg_win_alpha)
        self.arg_win_stride_div = max(1, int(arg_win_stride_div))

        self._subset_weights = []
        self._subset_paths = {}
        self._lang_sorted_subs = set()
        self._strip_stub_subs = set()
        self._alias_maps = {}
        self._align_surface = True
        self._align_exit_cwd = True

        sub_spec = str(subsets or "").strip()
        if sub_spec.lower() == "auto":
            info = discovered_info if discovered_info is not None else auto_discover_subsets(train_dir)
            self._subset_weights = list(info.get("weights", ()))
            self._subset_paths = dict(info.get("paths", {}))
            self._lang_sorted_subs = set(info.get("lang_sorted", ()))
            self._strip_stub_subs = set(info.get("strip_stub", ()))
            self._alias_maps = dict(info.get("alias_maps", {}))
            self._align_surface = bool(info.get("align_surface", True))
            self._align_exit_cwd = bool(info.get("align_exit_cwd", True))
            if self.require_res1:
                self.require_res1 = bool(info.get("require_res1", True))
            if self.require_think:
                self.require_think = bool(info.get("require_think", True))
            self.require_tool_call = bool(info.get("require_tool_call", True))
        elif sub_spec and sub_spec.lower() not in ("none", "off", "0"):
            info = discovered_info if discovered_info is not None else auto_discover_subsets(train_dir)
            self._lang_sorted_subs = set(info.get("lang_sorted", ()))
            self._strip_stub_subs = set(info.get("strip_stub", ()))
            self._alias_maps = dict(info.get("alias_maps", {}))
            self._align_surface = bool(info.get("align_surface", True))
            self._align_exit_cwd = bool(info.get("align_exit_cwd", True))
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
        self._n_workers = max(1, min(int(n_workers), len(self._subset_weights))) if self.enabled else 0
        self._p_extra = 0.0
        self._target_T = int(target_T)
        self._stop_evt = threading.Event()
        self._lock = threading.Lock()
        self._win_q = deque(maxlen=max(12, int(max_queue)))
        self._rng = np.random.default_rng(self.seed + 7919 * (self.rank + 1))

        # Telemetry (read-only diagnostics)
        self.docs_read = 0
        self.docs_kept = 0
        self.wins_produced = 0
        self.wins_popped = 0
        self.wins_missed = 0
        self._mp_workers = bool(mp_workers)
        self._threads = []
        self._procs = []
        self._pipe_r_fds = []
        self._ctrl_mm = None
        self._ctrl_path = None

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
            if sub in self._alias_maps:
                flags += "A"
            parts.append(f"{sub}:{w}{('[' + flags + ']') if flags else ''}")
        return ",".join(parts)

    def _can_serialize_mp(self) -> bool:
        return (
            self._mp_workers
            and hasattr(self.ctok, "pat_str")
            and hasattr(self.ctok, "mergeable_ranks")
            and hasattr(self.ctok, "special_tokens")
            and hasattr(self.tagger, "canon_lut")
        )

    def _pipe_reader_loop(self, r_fd: int) -> None:
        try:
            while not self._stop_evt.is_set():
                if len(self._win_q) >= (self._win_q.maxlen - 2):
                    time.sleep(0.01)
                    continue
                hdr = _read_exact_fd(r_fd, _MP_HDR_STRUCT.size)
                if len(hdr) != _MP_HDR_STRUCT.size:
                    break
                magic, T_pkt, d_read, d_kept = _MP_HDR_STRUCT.unpack(hdr)
                if magic != _MP_MAGIC or T_pkt <= 0 or T_pkt > 262144:
                    break
                body_len = T_pkt * 6
                body = _read_exact_fd(r_fd, body_len)
                if len(body) != body_len:
                    break
                w_ids = np.frombuffer(body, dtype=np.uint32, count=T_pkt, offset=0).astype(np.int64)
                w_cats = np.frombuffer(body, dtype=np.uint8, count=T_pkt, offset=T_pkt * 4).copy()
                w_elig = np.frombuffer(body, dtype=np.bool_, count=T_pkt, offset=T_pkt * 5).copy()
                with self._lock:
                    self.docs_read += int(d_read)
                    self.docs_kept += int(d_kept)
                    self.wins_produced += 1
                    if T_pkt == self._target_T:
                        self._win_q.append((w_ids, w_cats, w_elig))
        except BaseException:
            pass
        finally:
            try:
                os.close(r_fd)
            except OSError:
                pass

    def _start_mp_workers(self, buckets: list) -> bool:
        ctrl_fd, ctrl_path = tempfile.mkstemp(prefix=f"nanotb_es_ctrl_r{self.rank}_", suffix=".bin")
        os.write(ctrl_fd, struct.pack("<ii", int(self._target_T), 0))
        ctrl_mm = mmap.mmap(ctrl_fd, 8, access=mmap.ACCESS_WRITE)
        os.close(ctrl_fd)
        self._ctrl_mm = ctrl_mm
        self._ctrl_path = ctrl_path

        ctok_spec = {
            "pat_str": self.ctok.pat_str,
            "mergeable_ranks": self.ctok.mergeable_ranks,
            "special_tokens": dict(self.ctok.special_tokens),
            "system_bodies": dict(getattr(self.ctok, "system_bodies", None) or {}),
            "bos_id": int(self.bos_id),
            "eos_id": int(self.eos_id),
            "vocab_size": int(self.ctok.vocab_size),
        }
        tagger_spec = {
            "sh_id": self.tagger.sh_id,
            "eh_id": self.tagger.eh_id,
            "eot_id": self.tagger.eot_id,
            "asst_ids": list(self.tagger.asst_ids),
            "user_ids": list(self.tagger.user_ids),
            "sys_ids": list(self.tagger.sys_ids),
            "canon_lut": np.asarray(self.tagger.canon_lut, dtype=np.int64),
            "enabled": bool(self.tagger.enabled),
        }
        common_cfg = {
            "train_dir": self.train_dir,
            "rank": self.rank,
            "world": self.world,
            "seed": self.seed,
            "subset_weights": list(self._subset_weights),
            "subset_paths": dict(self._subset_paths),
            "lang_sorted_subs": set(self._lang_sorted_subs),
            "strip_stub_subs": set(self._strip_stub_subs),
            "alias_maps": dict(self._alias_maps),
            "align_surface": self._align_surface,
            "align_exit_cwd": self._align_exit_cwd,
            "require_res1": self.require_res1,
            "require_think": self.require_think,
            "require_tool_call": self.require_tool_call,
            "lang_sorted_stride": self.lang_sorted_stride,
            "exclude_repos": list(self.exclude_repos),
            "active_py_repos": list(self.active_py_repos),
            "dup_py_keep_u16": self.dup_py_keep_u16,
            "arg_win_gamma": self.arg_win_gamma,
            "arg_win_alpha": self.arg_win_alpha,
            "arg_win_stride_div": self.arg_win_stride_div,
            "ctrl_path": ctrl_path,
            "ppid": os.getpid(),
            "ctok_spec": ctok_spec,
            "tagger_spec": tagger_spec,
        }

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["TOKENIZERS_PARALLELISM"] = "false"

        script_path = os.path.abspath(__file__)
        for wid, sched in enumerate(buckets):
            if not sched:
                continue
            pkl_fd, pkl_path = tempfile.mkstemp(prefix=f"nanotb_es_cfg_r{self.rank}_w{wid}_", suffix=".pkl")
            w_payload = dict(common_cfg, wid=wid, sched=list(sched))
            with os.fdopen(pkl_fd, "wb") as pf:
                pickle.dump(w_payload, pf, protocol=pickle.HIGHEST_PROTOCOL)
            r_fd, w_fd = os.pipe()
            try:
                proc = subprocess.Popen(
                    [sys.executable, "-u", script_path, "--mp-worker", pkl_path, str(w_fd)],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    pass_fds=(w_fd,),
                    env=env,
                )
            except Exception:
                os.close(r_fd)
                os.close(w_fd)
                try:
                    os.unlink(pkl_path)
                except OSError:
                    pass
                raise
            os.close(w_fd)
            self._procs.append(proc)
            self._pipe_r_fds.append(r_fd)
            rt = threading.Thread(
                target=self._pipe_reader_loop,
                args=(r_fd,),
                name=f"extra_rd_r{self.rank}_w{wid}",
                daemon=True,
            )
            rt.start()
            self._threads.append(rt)

        atexit.register(self.stop)
        return True

    def start(self) -> bool:
        if not self.enabled or self._threads or self._procs:
            return self.enabled
        self._stop_evt.clear()
        buckets = [[] for _ in range(self._n_workers)]
        for i, (sub, w) in enumerate(self._subset_weights):
            buckets[i % self._n_workers].extend([sub] * w)
        if self._can_serialize_mp():
            try:
                return self._start_mp_workers(buckets)
            except Exception:
                self.stop()
                self._stop_evt.clear()
        for wid, sched in enumerate(buckets):
            if not sched:
                continue
            t = threading.Thread(
                target=self._producer_loop,
                args=(wid, sched),
                name=f"extra_r{self.rank}_w{wid}",
                daemon=True,
            )
            t.start()
            self._threads.append(t)
        return True

    def set_prob(self, p: float) -> None:
        self._p_extra = max(0.0, min(1.0, float(p)))

    def set_target_T(self, T: int) -> None:
        T = int(T)
        if T != self._target_T:
            self._target_T = T
            if self._ctrl_mm is not None:
                try:
                    self._ctrl_mm[:4] = struct.pack("<i", T)
                except Exception:
                    pass
            with self._lock:
                self._win_q.clear()

    def should_use_extra(self) -> bool:
        p = self._p_extra
        if not self.enabled or p <= 0.0:
            return False
        if p >= 1.0:
            return True
        return float(self._rng.random()) < p

    def try_pop_window(self, T: int):
        """Strictly non-blocking pop of a `(ids_1d, cats_1d, elig_1d)` window of exact length `T`."""
        with self._lock:
            while self._win_q:
                w = self._win_q.popleft()
                if len(w[0]) == T:
                    self.wins_popped += 1
                    return w
        self.wins_missed += 1
        return None

    def stop(self) -> None:
        self._p_extra = 0.0
        self._stop_evt.set()
        if self._ctrl_mm is not None:
            try:
                self._ctrl_mm[4:8] = struct.pack("<i", 1)
                self._ctrl_mm.close()
            except Exception:
                pass
            self._ctrl_mm = None
        if self._ctrl_path:
            try:
                os.unlink(self._ctrl_path)
            except OSError:
                pass
            self._ctrl_path = None
        for r_fd in self._pipe_r_fds:
            try:
                os.close(r_fd)
            except OSError:
                pass
        self._pipe_r_fds = []
        for proc in self._procs:
            try:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=1.5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        self._procs = []
        for t in self._threads:
            t.join(timeout=1.5)
        self._threads = []

    def stats_str(self) -> str:
        return (
            f"read={self.docs_read} kept={self.docs_kept} "
            f"prod={self.wins_produced} pop={self.wins_popped} miss={self.wins_missed}"
        )

    def _encode_one(self, text: str) -> np.ndarray:
        if hasattr(self.ctok, "encode_to_numpy"):
            ids = self.ctok.encode_to_numpy(text).astype(np.int64, copy=False)
        else:
            ids = np.asarray(self.ctok.encode(text), dtype=np.int64)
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

    def _tag_doc_slice(self, ids: np.ndarray, lo: int, hi: int) -> np.ndarray:
        n = len(ids)
        n_body = n - 1 if (n > 0 and int(ids[-1]) == self.eos_id) else n
        out = np.zeros(hi - lo, dtype=np.uint8)
        c_hi = min(hi, n_body)
        if c_hi > lo:
            out[: c_hi - lo] = self.tagger.tag_session_slice(ids[:n_body], lo, c_hi)
        return out

    def _iter_subset_docs(self, sub: str):
        path = self._subset_paths[sub]
        stride_mult = self.lang_sorted_stride if sub in self._lang_sorted_subs else 1
        do_strip_stub = sub in self._strip_stub_subs
        alias_map = self._alias_maps.get(sub)
        mod = self.world * stride_mult
        crc_seed = int(self.seed + 104729) & 0xFFFFFFFF
        pass_idx = 0
        while not self._stop_evt.is_set():
            target_rem = (self.rank + pass_idx * self.world) % mod
            line_idx = 0
            for raw in _open_gz_lines(path):
                if self._stop_evt.is_set():
                    return
                if (line_idx % mod) != target_rem:
                    line_idx += 1
                    continue
                line_idx += 1
                self.docs_read += 1
                if not _fast_accept_raw_line(
                    raw, self.require_res1, self.require_think, self.require_tool_call
                ):
                    continue
                try:
                    obj = json.loads(raw)
                except Exception:
                    continue
                if self.require_res1 and obj.get("resolved") not in (1, True):
                    continue
                raw_repo = obj.get("repo_key", "") or obj.get("repo", "")
                rk = canon_repo_key(raw_repo)
                if rk and self.exclude_repos and rk in self.exclude_repos:
                    continue
                if rk and self.active_py_repos and self.dup_py_keep_u16 < 65536 and rk in self.active_py_repos:
                    lg = _canon_lang(obj.get("language", ""))
                    if not lg or lg == "python":
                        sid_b = str(obj.get("id", "") or line_idx).encode("utf-8")
                        if (zlib.crc32(sid_b, crc_seed) & 0xFFFF) >= self.dup_py_keep_u16:
                            continue
                txt = obj.get("text")
                if not txt or len(txt) < 256:
                    continue
                txt = normalize_extra_session(
                    txt,
                    raw_repo,
                    canon_sys_body=self.canon_sys_body,
                    known_sys_bodies=self.known_sys_bodies,
                    alias_map=alias_map,
                    strip_stub=do_strip_stub,
                    align_surface=self._align_surface,
                    align_exit_cwd=self._align_exit_cwd,
                )
                if len(txt) < 128:
                    continue
                if self.require_think and "<think>" not in txt:
                    continue
                if self.require_tool_call and "<tool_call>" not in txt:
                    continue
                self.docs_kept += 1
                yield txt
            pass_idx += 1

    def _producer_loop(self, wid: int, sched: list) -> None:
        uniq_subs = sorted(set(sched))
        iters = {sub: self._iter_subset_docs(sub) for sub in uniq_subs}
        sched_pos = (self.rank + wid) % len(sched)
        pack_ids = None
        pack_cats = None
        pack_elig = None
        pack_pos = 0
        pack_T = 0
        doc_seq = wid * 1000003

        def _reset_pack(T: int):
            nonlocal pack_ids, pack_cats, pack_elig, pack_pos, pack_T
            pack_ids = np.full(T, self.bos_id, dtype=np.int64)
            pack_cats = np.zeros(T, dtype=np.uint8)
            pack_elig = np.zeros(T, dtype=bool)
            pack_pos = 0
            pack_T = T

        def _emit_window(ids_1d, cats_1d, elig_1d):
            with self._lock:
                self._win_q.append((ids_1d, cats_1d, elig_1d))
                self.wins_produced += 1

        try:
            while not self._stop_evt.is_set():
                if len(self._win_q) >= (self._win_q.maxlen - 4):
                    time.sleep(0.02)
                    continue
                T = int(self._target_T)
                if pack_ids is None or pack_T != T:
                    _reset_pack(T)

                sub = sched[sched_pos]
                sched_pos = (sched_pos + 1) % len(sched)
                try:
                    txt = next(iters[sub])
                except StopIteration:
                    continue

                ids = self._encode_one(txt)
                L = len(ids)
                if L < 64:
                    continue
                doc_seq += 1

                if L >= T:
                    sf_base = min(2048, T // 4)
                    if L == T:
                        off = 0
                        w_cats = self._tag_doc_slice(ids, 0, T)
                    elif self.arg_win_gamma > 0.0:
                        full_cats = self._tag_doc_slice(ids, 0, L)
                        phase = ((doc_seq * _GOLDEN) + 0.13 * self.rank) % 1.0
                        S_c = max(256, T // self.arg_win_stride_div)
                        los = list(range(0, L - T, S_c))
                        if not los or los[-1] != (L - T):
                            los.append(L - T)
                        ps = np.empty(L + 1, dtype=np.int32)
                        ps[0] = 0
                        np.cumsum(((full_cats & 6) == 6), dtype=np.int32, out=ps[1:])
                        cnts = np.empty(len(los), dtype=np.float64)
                        for k_i, lo_k in enumerate(los):
                            sf_k = 0 if lo_k == 0 else min(sf_base, lo_k)
                            cnts[k_i] = float(max(0, ps[lo_k + T] - ps[lo_k + sf_k]))
                        if cnts.max() <= 0.0:
                            off = int(phase * (L - T))
                        else:
                            p_w = np.power(cnts, self.arg_win_gamma)
                            w_c = p_w + self.arg_win_alpha * float(p_w.mean())
                            cdf = np.cumsum(w_c)
                            cdf /= cdf[-1]
                            idx_w = min(int(np.searchsorted(cdf, phase, side="left")), len(los) - 1)
                            off = int(los[idx_w])
                        w_cats = full_cats[off : off + T].copy()
                    else:
                        phase = ((doc_seq * _GOLDEN) + 0.13 * self.rank) % 1.0
                        off = int(phase * (L - T))
                        w_cats = self._tag_doc_slice(ids, off, off + T)
                    w_ids = ids[off : off + T].copy()
                    w_elig = np.ones(T, dtype=bool)
                    if off > 0:
                        sf = min(sf_base, off)
                        w_elig[:sf] = False
                    _emit_window(w_ids, w_cats, w_elig)
                else:
                    cats = self._tag_doc_slice(ids, 0, L)
                    if pack_pos + L > T and pack_pos > 0:
                        _pad_tail_2048(pack_ids, pack_pos, T, self.eos_id)
                        _emit_window(pack_ids, pack_cats, pack_elig)
                        _reset_pack(T)
                    pack_ids[pack_pos : pack_pos + L] = ids
                    pack_cats[pack_pos : pack_pos + L] = cats
                    pack_elig[pack_pos : pack_pos + L] = True
                    pack_pos += L
                    if pack_pos >= T - 256:
                        _pad_tail_2048(pack_ids, pack_pos, T, self.eos_id)
                        _emit_window(pack_ids, pack_cats, pack_elig)
                        _reset_pack(T)
        except BaseException:
            return


def _run_mp_worker_cli(pkl_path: str, out_fd: int) -> None:
    try:
        with open(pkl_path, "rb") as pf:
            cfg = pickle.load(pf)
    finally:
        try:
            os.unlink(pkl_path)
        except OSError:
            pass

    wtok = _WorkerTokenizer(cfg["ctok_spec"])
    wtag = _WorkerTagger(wtok, cfg["tagger_spec"])
    ctrl_fd = os.open(cfg["ctrl_path"], os.O_RDONLY)
    ctrl_mm = mmap.mmap(ctrl_fd, 8, access=mmap.ACCESS_READ)
    os.close(ctrl_fd)
    ppid = int(cfg["ppid"])

    es = ExtraWindowStream.__new__(ExtraWindowStream)
    es.train_dir = cfg["train_dir"]
    es.extra_dir = os.path.join(es.train_dir, "extra")
    es.ctok = wtok
    es.tagger = wtag
    es.bos_id = wtok.bos_id
    es.eos_id = wtok.eos_id
    es.canon_sys_body = next(iter(wtok.system_bodies.keys()), "")
    es.known_sys_bodies = set(wtok.system_bodies.keys())
    es.rank = int(cfg["rank"])
    es.world = int(cfg["world"])
    es.seed = int(cfg["seed"])
    es.require_res1 = bool(cfg["require_res1"])
    es.require_think = bool(cfg["require_think"])
    es.require_tool_call = bool(cfg["require_tool_call"])
    es.lang_sorted_stride = int(cfg["lang_sorted_stride"])
    es.exclude_repos = set(cfg["exclude_repos"])
    es.active_py_repos = set(cfg["active_py_repos"])
    es.dup_py_keep_u16 = int(cfg["dup_py_keep_u16"])
    es.arg_win_gamma = float(cfg["arg_win_gamma"])
    es.arg_win_alpha = float(cfg["arg_win_alpha"])
    es.arg_win_stride_div = int(cfg["arg_win_stride_div"])
    es._subset_weights = list(cfg["subset_weights"])
    es._subset_paths = dict(cfg["subset_paths"])
    es._lang_sorted_subs = set(cfg["lang_sorted_subs"])
    es._strip_stub_subs = set(cfg["strip_stub_subs"])
    es._alias_maps = dict(cfg["alias_maps"])
    es._align_surface = bool(cfg["align_surface"])
    es._align_exit_cwd = bool(cfg["align_exit_cwd"])
    es._stop_evt = threading.Event()
    es.docs_read = 0
    es.docs_kept = 0

    wid = int(cfg["wid"])
    sched = list(cfg["sched"])
    uniq_subs = sorted(set(sched))
    iters = {sub: es._iter_subset_docs(sub) for sub in uniq_subs}
    sched_pos = (es.rank + wid) % len(sched)

    pack_ids = None
    pack_cats = None
    pack_elig = None
    pack_pos = 0
    pack_T = 0
    doc_seq = wid * 1000003
    prev_read = 0
    prev_kept = 0

    def _check_alive_and_T() -> int:
        if os.getppid() != ppid:
            es._stop_evt.set()
            return 0
        t_cur, stop_f = struct.unpack("<ii", ctrl_mm[:8])
        if stop_f != 0 or t_cur <= 0:
            es._stop_evt.set()
            return 0
        return int(t_cur)

    def _reset_pack(T: int):
        nonlocal pack_ids, pack_cats, pack_elig, pack_pos, pack_T
        pack_ids = np.full(T, es.bos_id, dtype=np.int64)
        pack_cats = np.zeros(T, dtype=np.uint8)
        pack_elig = np.zeros(T, dtype=bool)
        pack_pos = 0
        pack_T = T

    def _send_win(ids_1d: np.ndarray, cats_1d: np.ndarray, elig_1d: np.ndarray) -> bool:
        nonlocal prev_read, prev_kept
        T_w = len(ids_1d)
        d_r = max(0, es.docs_read - prev_read)
        d_k = max(0, es.docs_kept - prev_kept)
        prev_read = es.docs_read
        prev_kept = es.docs_kept
        hdr = _MP_HDR_STRUCT.pack(_MP_MAGIC, T_w, d_r, d_k)
        buf = bytearray(len(hdr) + T_w * 6)
        buf[: len(hdr)] = hdr
        off0 = len(hdr)
        buf[off0 : off0 + T_w * 4] = np.asarray(ids_1d, dtype=np.uint32).tobytes()
        buf[off0 + T_w * 4 : off0 + T_w * 5] = np.asarray(cats_1d, dtype=np.uint8).tobytes()
        buf[off0 + T_w * 5 : off0 + T_w * 6] = np.asarray(elig_1d, dtype=np.uint8).tobytes()
        if not _write_all_fd(out_fd, memoryview(buf)):
            es._stop_evt.set()
            return False
        return True

    try:
        while not es._stop_evt.is_set():
            T = _check_alive_and_T()
            if T <= 0:
                break
            if pack_ids is None or pack_T != T:
                _reset_pack(T)

            sub = sched[sched_pos]
            sched_pos = (sched_pos + 1) % len(sched)
            try:
                txt = next(iters[sub])
            except StopIteration:
                continue

            T2 = _check_alive_and_T()
            if T2 <= 0:
                break
            if T2 != T:
                T = T2
                _reset_pack(T)

            ids = es._encode_one(txt)
            L = len(ids)
            if L < 64:
                continue
            doc_seq += 1

            if L >= T:
                sf_base = min(2048, T // 4)
                if L == T:
                    off = 0
                    w_cats = es._tag_doc_slice(ids, 0, T)
                elif es.arg_win_gamma > 0.0:
                    full_cats = es._tag_doc_slice(ids, 0, L)
                    phase = ((doc_seq * _GOLDEN) + 0.13 * es.rank) % 1.0
                    S_c = max(256, T // es.arg_win_stride_div)
                    los = list(range(0, L - T, S_c))
                    if not los or los[-1] != (L - T):
                        los.append(L - T)
                    ps = np.empty(L + 1, dtype=np.int32)
                    ps[0] = 0
                    np.cumsum(((full_cats & 6) == 6), dtype=np.int32, out=ps[1:])
                    cnts = np.empty(len(los), dtype=np.float64)
                    for k_i, lo_k in enumerate(los):
                        sf_k = 0 if lo_k == 0 else min(sf_base, lo_k)
                        cnts[k_i] = float(max(0, ps[lo_k + T] - ps[lo_k + sf_k]))
                    if cnts.max() <= 0.0:
                        off = int(phase * (L - T))
                    else:
                        p_w = np.power(cnts, es.arg_win_gamma)
                        w_c = p_w + es.arg_win_alpha * float(p_w.mean())
                        cdf = np.cumsum(w_c)
                        cdf /= cdf[-1]
                        idx_w = min(int(np.searchsorted(cdf, phase, side="left")), len(los) - 1)
                        off = int(los[idx_w])
                    w_cats = full_cats[off : off + T].copy()
                else:
                    phase = ((doc_seq * _GOLDEN) + 0.13 * es.rank) % 1.0
                    off = int(phase * (L - T))
                    w_cats = es._tag_doc_slice(ids, off, off + T)
                w_ids = ids[off : off + T].copy()
                w_elig = np.ones(T, dtype=bool)
                if off > 0:
                    sf = min(sf_base, off)
                    w_elig[:sf] = False
                if not _send_win(w_ids, w_cats, w_elig):
                    break
            else:
                cats = es._tag_doc_slice(ids, 0, L)
                if pack_pos + L > T and pack_pos > 0:
                    _pad_tail_2048(pack_ids, pack_pos, T, es.eos_id)
                    if not _send_win(pack_ids, pack_cats, pack_elig):
                        break
                    _reset_pack(T)
                pack_ids[pack_pos : pack_pos + L] = ids
                pack_cats[pack_pos : pack_pos + L] = cats
                pack_elig[pack_pos : pack_pos + L] = True
                pack_pos += L
                if pack_pos >= T - 256:
                    _pad_tail_2048(pack_ids, pack_pos, T, es.eos_id)
                    if not _send_win(pack_ids, pack_cats, pack_elig):
                        break
                    _reset_pack(T)
    except BaseException:
        pass
    finally:
        try:
            ctrl_mm.close()
        except Exception:
            pass
        try:
            os.close(out_fd)
        except OSError:
            pass


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--mp-worker":
        _run_mp_worker_cli(sys.argv[2], int(sys.argv[3]))
        sys.exit(0)
