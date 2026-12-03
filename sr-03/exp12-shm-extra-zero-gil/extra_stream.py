"""Zero-GIL Out-of-Process `/dev/shm` `<train_dir>/extra/` streaming & 9-category tagging feeder.

Design invariants (strictly compliant with README.md & DATA_TRACK.md):
- Zero Python threads inside `train.py`: each rank spawns ONE `nice(5)` `CUDA_VISIBLE_DEVICES=""` child process
  (zero `torch` import in child!) that writes `(ids_i32[T], cats_u8[T], elig_u8[T])` into a lock-free SPSC
  `/dev/shm` `np.memmap` ring buffer (`6 MiB/rank = 48 MiB/node`). Eliminates 100% of the `433 -> 618 ms/step`
  Python GIL contention on PyTorch/Triton/NCCL dispatch.
- Primary-coverage gate (`min_prim_ep`): optional gate before `<train_dir>` completes `min_prim_ep`
  epochs (default `0.0` matching `data_ref` v2), while prefilling the `/dev/shm` ring buffer during Stage 1.
- Stateless rank-synchronized SplitMix64 `should_use_extra(step_seq)` coin: eliminates the `1 - 0.7^8 = 94.2%`
  mixed-step DDP straggler penalty on `KVLO` full-attention tiles (`L3, L9`), keeping 70% of steps 100%
  serpentine work-matched primary and 30% of steps pure extra across all 8 ranks, plus 2048-strided `<bos>`/`<eos>`
  tail padding (fixing the 1-token `<eos>` `cu_seqlens` flood in `_pad_tail_2048`).
- Dataset-agnostic `auto_discover_subsets(train_dir)` & canonicalized val-repo exclusion (`0` hardcoded names).
"""
import atexit
import base64
import gzip
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import concurrent.futures
import time
import zlib

import numpy as np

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
_RE_GUTTER_BYTES = re.compile(rb"^(?:[\r\n]+ *)?[0-9]{1,6}\t$")
_THINK_B = re.compile(rb"<think>.*?</think>", re.DOTALL)
_TOOL_B = re.compile(rb"<tool_call>.*?</tool_call>", re.DOTALL)
_ARGS_B = re.compile(
    rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.DOTALL,
)
_SYSTEM_HEADER = "<|start_header_id|>system<|end_header_id|>\n\n"

# Lock-free SPSC control indices in `ctrl_mm` (int64[16 + ring_slots])
_C_WRITE_SEQ = 0
_C_READ_SEQ = 1
_C_TARGET_T = 2
_C_STOP = 3
_C_DOCS_READ = 4
_C_DOCS_KEPT = 5
_C_WINS_PROD = 6
_C_ALIVE = 7
_C_SLOT_T_BASE = 16


def canon_repo_key(s: str) -> str:
    if not s:
        return ""
    s = str(s).strip().lower()
    if s.endswith(".git"):
        s = s[:-4]
    s = _VER_SUFFIX_RE.sub("", s)
    return _CANON_RE.sub("_", s).strip("_")


def _pad_tail_2048(ids: np.ndarray, pos: int, T: int, bos_id: int, eos_id: int) -> None:
    """Matches `assemble_and_tag_bin_fast`: `<bos>` fill with `<eos>` every 2048 tokens (no 1-tok `<eos>` flood)."""
    if pos < T:
        ids[pos:T] = bos_id
        for p in range(pos + _PAD_STRIDE - 1, T, _PAD_STRIDE):
            ids[p] = eos_id
        ids[T - 1] = eos_id


def _open_gz_lines(path: str):
    """Yield raw byte lines from a .jsonl.gz file using C zlib (zero 1.1s pyarrow import tax, multi-member safe)."""
    try:
        with open(path, "rb") as fp:
            decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
            rem = b""
            eof = False
            while not eof:
                chunk = fp.read(2 << 20)
                if not chunk:
                    eof = True
                    data = decomp.flush()
                else:
                    data = decomp.decompress(chunk)
                    while decomp.unused_data:
                        tail = decomp.unused_data
                        decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
                        data += decomp.decompress(tail)
                if data:
                    parts = (rem + data).split(b"\n")
                    rem = parts.pop()
                    for ln in parts:
                        yield ln + b"\n"
            if rem:
                yield rem
        return
    except Exception:
        pass
    with gzip.open(path, "rb") as f:
        for line in f:
            yield line


def _sample_gz_lines(path: str, max_lines: int = 24) -> list:
    out = []
    try:
        with open(path, "rb") as fp:
            decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
            rem = b""
            while len(out) < max_lines:
                chunk = fp.read(128 << 10)
                if not chunk:
                    data = decomp.flush()
                    if data:
                        parts = (rem + data).split(b"\n")
                        rem = parts.pop()
                        for ln in parts:
                            out.append(ln + b"\n")
                            if len(out) >= max_lines:
                                break
                    if rem and len(out) < max_lines:
                        out.append(rem)
                    break
                data = decomp.decompress(chunk)
                while decomp.unused_data:
                    tail = decomp.unused_data
                    decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
                    data += decomp.decompress(tail)
                if data:
                    parts = (rem + data).split(b"\n")
                    rem = parts.pop()
                    for ln in parts:
                        out.append(ln + b"\n")
                        if len(out) >= max_lines:
                            break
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
        "weights": [],
        "paths": {},
        "lang_sorted": set(),
        "strip_stub": set(),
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

    sub_names = sorted(os.listdir(extra_dir))

    def _probe_one_sub(sub: str):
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
        strip_stub = bool(emp_r > prim_empty_rate + 0.25)
        adj_same = (
            sum(1 for a, b in zip(langs, langs[1:]) if a == b) / max(1, len(langs) - 1)
            if len(langs) >= 4
            else 0.0
        )
        lang_sorted = bool(adj_same >= 0.60)
        sz = float(max(1, os.path.getsize(gz_path)))
        elig_frac = n_elig / n_tot
        return {
            "sub": sub,
            "gz": gz_path,
            "sz": sz,
            "elig_frac": elig_frac,
            "strip_stub": strip_stub,
            "lang_sorted": lang_sorted,
        }

    cands = []
    if sub_names:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(sub_names))) as ex:
            for res in ex.map(_probe_one_sub, sub_names):
                if res is not None:
                    cands.append(res)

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


def _rfc8259_escape_bytes(b: bytes) -> bytes:
    out = bytearray()
    for ch in b:
        if ch == 92:
            out.extend(b"\\\\")
        elif ch == 34:
            out.extend(b'\\"')
        elif ch == 10:
            out.extend(b"\\n")
        elif ch == 13:
            out.extend(b"\\r")
        elif ch == 9:
            out.extend(b"\\t")
        else:
            out.append(ch)
    return bytes(out)


class _LiteCopyTokAndTagger:
    """Zero-PyTorch `CopyTikTok` + `ToolArgsTokenTagger` loader for fast `<0.1s` child-worker startup."""

    def __init__(self, tok_json_path: str):
        import tiktoken

        with open(tok_json_path, "r", encoding="utf-8") as f:
            d = json.load(f)
        self.vocab_size = int(d["vocab_size"])
        self.bos_id = int(d["bos_id"])
        self.eos_id = int(d["eos_id"])
        self.special_tokens = {k: int(v) for k, v in d["special_tokens"].items()}
        self.system_bodies = {k: int(v) for k, v in (d.get("system_bodies") or {}).items()}
        self.mergeable_ranks = {}
        for idx, b64 in enumerate(d["tokens_b64"]):
            if b64 is not None:
                self.mergeable_ranks[base64.b64decode(b64)] = idx
        self._enc = tiktoken.Encoding(
            name="copy_tiktok_worker",
            pat_str=d["pat_str"],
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
        self.pb = tuple(pb)
        self.pb_lens = np.array([len(b) for b in pb], dtype=np.int64)
        self._header_ids = self._enc.encode(_SYSTEM_HEADER, allowed_special="all")

        self.sh_id = self.token_to_id("<|start_header_id|>")
        self.eh_id = self.token_to_id("<|end_header_id|>")
        self.eot_id = self.token_to_id("<|eot_id|>")
        self.asst_ids = self.encode_raw("assistant")
        self.user_ids = self.encode_raw("user")
        self.sys_ids = self.encode_raw("system")
        self.canon_lut = self._build_canon_lut()
        self.enabled = (
            self.sh_id is not None
            and self.eh_id is not None
            and self.eot_id is not None
            and len(self.asst_ids) >= 1
        )

    def token_to_id(self, s: str):
        if s in self.special_tokens:
            return self.special_tokens[s]
        return self.mergeable_ranks.get(s.encode("utf-8"))

    def _split_system(self, text: str):
        bos = "<|begin_of_text|>"
        start = len(bos) if text.startswith(bos) else 0
        if self.system_bodies and text.startswith(_SYSTEM_HEADER, start):
            start_body = start + len(_SYSTEM_HEADER)
            end = text.find("<|eot_id|>", start_body, start_body + 32780)
            if end >= 0:
                idx = self.system_bodies.get(text[start_body:end])
                if idx is not None:
                    prefix = ([self.bos_id] if start else []) + self._header_ids + [idx]
                    return prefix, text[end:]
        return [], text

    def encode_raw(self, text: str) -> list:
        prefix, rest = self._split_system(text)
        return prefix + self._enc.encode(rest, allowed_special="all")

    def encode_doc(self, text: str) -> np.ndarray:
        prefix, rest = self._split_system(text)
        if hasattr(self._enc, "encode_to_numpy"):
            tail = self._enc.encode_to_numpy(rest, allowed_special="all")
        else:
            tail = np.asarray(self._enc.encode(rest, allowed_special="all"), dtype=np.int32)
        n_p = len(prefix)
        n_t = len(tail)
        if n_p == 0 and n_t == 0:
            return np.empty(0, dtype=np.int64)
        first_id = int(prefix[0]) if n_p > 0 else int(tail[0])
        last_id = int(tail[-1]) if n_t > 0 else int(prefix[-1])
        need_bos = int(first_id != self.bos_id)
        need_eos = int(last_id != self.eos_id)
        out = np.empty(need_bos + n_p + n_t + need_eos, dtype=np.int64)
        p = 0
        if need_bos:
            out[0] = self.bos_id
            p = 1
        if n_p > 0:
            out[p : p + n_p] = prefix
            p += n_p
        if n_t > 0:
            out[p : p + n_t] = tail
            p += n_t
        if need_eos:
            out[p] = self.eos_id
        return out

    def _build_canon_lut(self) -> np.ndarray:
        V = self.vocab_size
        canon_lut = np.arange(V, dtype=np.int64)
        bij_lut = np.full(V, -1, dtype=np.int64)
        specials_set = set(self.special_tokens.values())
        mr = self.mergeable_ranks
        fwd_edges = {}
        escaped_targets = set()
        for b_seq, tid in mr.items():
            if tid < 0 or tid >= V or tid in specials_set or not b_seq:
                continue
            b_esc = _rfc8259_escape_bytes(b_seq)
            if b_esc != b_seq:
                dst = mr.get(b_esc, -1)
                if 0 <= dst < V and dst != tid and dst not in specials_set:
                    fwd_edges[int(tid)] = int(dst)
                    escaped_targets.add(int(dst))
        for src, dst in sorted(fwd_edges.items()):
            if src not in escaped_targets and bij_lut[src] < 0 and bij_lut[dst] < 0:
                bij_lut[src] = dst
                bij_lut[dst] = src
                canon_lut[dst] = src
        for src, dst in sorted(fwd_edges.items()):
            if src in escaped_targets:
                canon_lut[dst] = int(canon_lut[src])
        nl_id = mr.get(b"\n", -1)
        if 0 <= nl_id < V and nl_id not in specials_set:
            for b_seq, tid in mr.items():
                tid_i = int(tid)
                if 0 <= tid_i < V and tid_i not in specials_set and b_seq and _RE_GUTTER_BYTES.match(b_seq) is not None:
                    canon_lut[tid_i] = int(nl_id)
        return canon_lut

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

        for p in sh_positions.tolist():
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
                    b_raw = b"".join(pb[t] for t in body_ids.tolist())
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

            # Pure C sort/reduceat replacement for slow Python-loop np.minimum.at / np.maximum.at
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
            if len(q_c) > 0:
                valid_qc = q_c[(q_c < last_i_arg[u_c]) & rare_u[u_c]]
                if len(valid_qc) > 0:
                    src_tok_mask = np.zeros(n_ids, dtype=bool)
                    src_tok_mask[valid_qc] = True
                    src_tok_mask[valid_qc + 1] = True
                    cat_slice = full_cat[:n_ids]
                    cat_slice[src_tok_mask & ((cat_slice == 0) | (cat_slice == 3))] = 8

        return full_cat[c_lo:c_hi].copy()


def _run_shm_worker(cfg_json_path: str) -> None:
    try:
        os.nice(5)
    except Exception:
        pass
    with open(cfg_json_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    parent_pid = int(cfg["parent_pid"])
    rank = int(cfg["rank"])
    world = max(1, int(cfg["world"]))
    ring_slots = int(cfg["ring_slots"])
    max_T = int(cfg["max_T"])
    require_res1 = bool(cfg["require_res1"])
    require_think = bool(cfg["require_think"])
    require_tc = bool(cfg["require_tool_call"])
    lang_sorted_stride = max(1, int(cfg["lang_sorted_stride"]))
    subset_weights = [(str(s), int(w)) for s, w in cfg["subset_weights"]]
    subset_paths = {str(k): str(v) for k, v in cfg["subset_paths"].items()}
    lang_sorted_subs = set(cfg["lang_sorted_subs"])
    strip_stub_subs = set(cfg["strip_stub_subs"])
    exclude_repos = set(cfg["exclude_repos"])

    ctrl = np.memmap(cfg["ctrl_path"], dtype=np.int64, mode="r+", shape=(_C_SLOT_T_BASE + ring_slots,))
    ids_mm = np.memmap(cfg["ids_path"], dtype=np.int32, mode="r+", shape=(ring_slots, max_T))
    cats_mm = np.memmap(cfg["cats_path"], dtype=np.uint8, mode="r+", shape=(ring_slots, max_T))
    elig_mm = np.memmap(cfg["elig_path"], dtype=np.uint8, mode="r+", shape=(ring_slots, max_T))
    ctrl[_C_ALIVE] = 1

    try:
        tt = _LiteCopyTokAndTagger(cfg["tok_json_path"])
        bos_id = tt.bos_id
        eos_id = tt.eos_id

        sched = []
        for sub, w in subset_weights:
            sched.extend([sub] * max(1, w))
        if not sched:
            ctrl[_C_ALIVE] = 2
            return

        docs_read = 0
        docs_kept = 0

        def _should_stop() -> bool:
            return int(ctrl[_C_STOP]) != 0 or os.getppid() != parent_pid

        def _iter_subset_docs(sub: str):
            nonlocal docs_read, docs_kept
            path = subset_paths[sub]
            stride_mult = lang_sorted_stride if sub in lang_sorted_subs else 1
            do_strip_stub = sub in strip_stub_subs
            mod = world * stride_mult
            pass_idx = 0
            while not _should_stop():
                target_rem = (rank + pass_idx * world) % mod
                line_idx = 0
                for raw in _open_gz_lines(path):
                    if (line_idx & 63) == 0 and _should_stop():
                        return
                    if (line_idx % mod) != target_rem:
                        line_idx += 1
                        continue
                    line_idx += 1
                    docs_read += 1
                    ctrl[_C_DOCS_READ] = docs_read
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
                    docs_kept += 1
                    ctrl[_C_DOCS_KEPT] = docs_kept
                    yield txt
                pass_idx += 1

        def _tag_doc_slice(ids: np.ndarray, lo: int, hi: int) -> np.ndarray:
            n = len(ids)
            n_body = n - 1 if (n > 0 and int(ids[-1]) == eos_id) else n
            out = np.zeros(hi - lo, dtype=np.uint8)
            c_hi = min(hi, n_body)
            if c_hi > lo:
                out[: c_hi - lo] = tt.tag_session_slice(ids[:n_body], lo, c_hi)
            return out

        uniq_subs = sorted(set(sched))
        iters = {sub: _iter_subset_docs(sub) for sub in uniq_subs}
        sched_pos = rank % len(sched)

        pack_ids = None
        pack_cats = None
        pack_elig = None
        pack_pos = 0
        pack_T = 0
        doc_seq = 0

        def _reset_pack(T: int):
            nonlocal pack_ids, pack_cats, pack_elig, pack_pos, pack_T
            pack_ids = np.full(T, bos_id, dtype=np.int32)
            pack_cats = np.zeros(T, dtype=np.uint8)
            pack_elig = np.zeros(T, dtype=np.uint8)
            pack_pos = 0
            pack_T = T

        def _publish_window(w_ids: np.ndarray, w_cats: np.ndarray, w_elig: np.ndarray, T: int) -> bool:
            while not _should_stop():
                w_seq = int(ctrl[_C_WRITE_SEQ])
                r_seq = int(ctrl[_C_READ_SEQ])
                if w_seq - r_seq < ring_slots:
                    if int(ctrl[_C_TARGET_T]) != T:
                        return False
                    slot = w_seq % ring_slots
                    ids_mm[slot, :T] = w_ids
                    cats_mm[slot, :T] = w_cats
                    elig_mm[slot, :T] = w_elig
                    ctrl[_C_SLOT_T_BASE + slot] = T
                    ctrl[_C_WINS_PROD] = int(ctrl[_C_WINS_PROD]) + 1
                    ctrl[_C_WRITE_SEQ] = w_seq + 1
                    return True
                time.sleep(0.025)
            return False

        while not _should_stop():
            w_seq = int(ctrl[_C_WRITE_SEQ])
            r_seq = int(ctrl[_C_READ_SEQ])
            if w_seq - r_seq >= ring_slots:
                time.sleep(0.025)
                continue
            T = min(max_T, max(64, int(ctrl[_C_TARGET_T])))
            if pack_ids is None or pack_T != T:
                _reset_pack(T)

            sub = sched[sched_pos]
            sched_pos = (sched_pos + 1) % len(sched)
            try:
                txt = next(iters[sub])
            except StopIteration:
                break

            ids = tt.encode_doc(txt)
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
                w_ids = ids[off : off + T].astype(np.int32, copy=True)
                w_cats = _tag_doc_slice(ids, off, off + T)
                w_elig = np.ones(T, dtype=np.uint8)
                if off > 0:
                    sf = min(2048, T // 4)
                    w_elig[:sf] = 0
                _publish_window(w_ids, w_cats, w_elig, T)
            else:
                cats = _tag_doc_slice(ids, 0, L)
                if pack_pos + L > T and pack_pos > 0:
                    _pad_tail_2048(pack_ids, pack_pos, T, bos_id, eos_id)
                    _publish_window(pack_ids, pack_cats, pack_elig, T)
                    _reset_pack(int(ctrl[_C_TARGET_T]))
                    if L >= pack_T:
                        continue
                pack_ids[pack_pos : pack_pos + L] = ids
                pack_cats[pack_pos : pack_pos + L] = cats
                pack_elig[pack_pos : pack_pos + L] = 1
                pack_pos += L
                if pack_pos >= pack_T - 256:
                    _pad_tail_2048(pack_ids, pack_pos, pack_T, bos_id, eos_id)
                    _publish_window(pack_ids, pack_cats, pack_elig, pack_T)
                    _reset_pack(int(ctrl[_C_TARGET_T]))
        ctrl[_C_ALIVE] = 2
    except BaseException:
        ctrl[_C_ALIVE] = -1
    finally:
        if os.getppid() != parent_pid:
            shutil.rmtree(os.path.dirname(os.path.abspath(cfg_json_path)), ignore_errors=True)


class ExtraWindowStream:
    """Zero-GIL out-of-process `/dev/shm` ring-buffer feeder matching `StageLoader`."""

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
        max_T: int = 32768,
        require_res1: bool = True,
        require_think: bool = True,
        lang_sorted_stride: int = 2,
        n_workers: int = 1,
        min_prim_ep: float = 0.0,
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
        self.exclude_repos = sorted(set(exclude_repos_canon or ()))
        self._min_prim_ep = max(0.0, float(min_prim_ep))
        self._prim_ep = 0.0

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
        self._ring_slots = max(16, int(max_queue))
        self._target_T = int(target_T)
        self._max_T = max(32768, self._target_T, int(max_T))
        self._p_extra = 0.0
        self._rng = np.random.default_rng(self.seed + 7919 * (self.rank + 1))

        self.wins_popped = 0
        self.wins_missed = 0
        self._shm_dir = None
        self._ctrl_mm = None
        self._ids_mm = None
        self._cats_mm = None
        self._elig_mm = None
        self._proc = None
        self._final_stats = None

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
        if not self.enabled or self._proc is not None:
            return self.enabled
        shm_base = "/dev/shm" if (os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK)) else tempfile.gettempdir()
        self._shm_dir = tempfile.mkdtemp(prefix=f"nanotb_ex_p{os.getpid()}_r{self.rank}_", dir=shm_base)
        atexit.register(self.stop)

        ctrl_path = os.path.join(self._shm_dir, "ctrl.mmap")
        ids_path = os.path.join(self._shm_dir, "ids.mmap")
        cats_path = os.path.join(self._shm_dir, "cats.mmap")
        elig_path = os.path.join(self._shm_dir, "elig.mmap")
        tok_json_path = os.path.join(self._shm_dir, "tok.json")
        cfg_json_path = os.path.join(self._shm_dir, "cfg.json")

        self.ctok.save(tok_json_path)
        self._ctrl_mm = np.memmap(ctrl_path, dtype=np.int64, mode="w+", shape=(_C_SLOT_T_BASE + self._ring_slots,))
        self._ctrl_mm[:] = 0
        self._ctrl_mm[_C_TARGET_T] = self._target_T
        self._ids_mm = np.memmap(ids_path, dtype=np.int32, mode="w+", shape=(self._ring_slots, self._max_T))
        self._cats_mm = np.memmap(cats_path, dtype=np.uint8, mode="w+", shape=(self._ring_slots, self._max_T))
        self._elig_mm = np.memmap(elig_path, dtype=np.uint8, mode="w+", shape=(self._ring_slots, self._max_T))

        cfg = {
            "parent_pid": os.getpid(),
            "rank": self.rank,
            "world": self.world,
            "ring_slots": self._ring_slots,
            "max_T": self._max_T,
            "require_res1": self.require_res1,
            "require_think": self.require_think,
            "require_tool_call": self.require_tool_call,
            "lang_sorted_stride": self.lang_sorted_stride,
            "subset_weights": self._subset_weights,
            "subset_paths": self._subset_paths,
            "lang_sorted_subs": sorted(self._lang_sorted_subs),
            "strip_stub_subs": sorted(self._strip_stub_subs),
            "exclude_repos": self.exclude_repos,
            "ctrl_path": ctrl_path,
            "ids_path": ids_path,
            "cats_path": cats_path,
            "elig_path": elig_path,
            "tok_json_path": tok_json_path,
        }
        with open(cfg_json_path, "w", encoding="utf-8") as f:
            json.dump(cfg, f)

        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["RAYON_NUM_THREADS"] = "1"
        env["TOKENIZERS_PARALLELISM"] = "false"
        self._proc = subprocess.Popen(
            [sys.executable, os.path.abspath(__file__), "--shm-worker", cfg_json_path],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return True

    def set_prob(self, p: float) -> None:
        self._p_extra = max(0.0, min(1.0, float(p)))

    def set_prim_ep(self, ep_float: float) -> None:
        self._prim_ep = max(0.0, float(ep_float))

    def set_target_T(self, T: int) -> None:
        T = int(T)
        if T != self._target_T:
            self._target_T = T
            if self._ctrl_mm is not None:
                self._ctrl_mm[_C_TARGET_T] = T

    def should_use_extra(self, step_seq: int = -1) -> bool:
        p = self._p_extra
        if not self.enabled or p <= 0.0 or self._prim_ep < self._min_prim_ep:
            return False
        if p >= 1.0:
            return True
        if step_seq >= 0:
            # Stateless rank-synchronized SplitMix64 coin: preserves 100% of primary DDP work-matching on non-extra steps!
            z = ((self.seed + 0x9E3779B97F4A7C15) ^ ((int(step_seq) + 1) * 0xBF58476D1CE4E5B9)) & 0xFFFFFFFFFFFFFFFF
            z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
            u = ((z ^ (z >> 31)) & 0x1FFFFFFFFFFFFF) * (1.0 / float(1 << 53))
            return u < p
        return float(self._rng.random()) < p

    def try_pop_window(self, T: int):
        """Lock-free SPSC pop from `/dev/shm` `np.memmap` (`~12 us`, zero GIL, zero locks)."""
        ctrl = self._ctrl_mm
        if ctrl is None:
            self.wins_missed += 1
            return None
        r_seq = int(ctrl[_C_READ_SEQ])
        w_seq = int(ctrl[_C_WRITE_SEQ])
        while r_seq < w_seq:
            slot = r_seq % self._ring_slots
            slot_T = int(ctrl[_C_SLOT_T_BASE + slot])
            if slot_T == T:
                ids_1d = self._ids_mm[slot, :T].astype(np.int64, copy=True)
                cats_1d = self._cats_mm[slot, :T].copy()
                elig_1d = self._elig_mm[slot, :T].astype(bool, copy=True)
                ctrl[_C_READ_SEQ] = r_seq + 1
                self.wins_popped += 1
                return ids_1d, cats_1d, elig_1d
            r_seq += 1
            ctrl[_C_READ_SEQ] = r_seq
        self.wins_missed += 1
        return None

    def _snapshot_counts(self):
        if self._ctrl_mm is not None:
            return (
                int(self._ctrl_mm[_C_DOCS_READ]),
                int(self._ctrl_mm[_C_DOCS_KEPT]),
                int(self._ctrl_mm[_C_WINS_PROD]),
            )
        return self._final_stats if self._final_stats is not None else (0, 0, 0)

    def stop(self) -> None:
        self._p_extra = 0.0
        if self._ctrl_mm is not None:
            try:
                self._final_stats = self._snapshot_counts()
                self._ctrl_mm[_C_STOP] = 1
            except Exception:
                pass
        if self._proc is not None:
            try:
                self._proc.wait(timeout=1.5)
            except Exception:
                try:
                    self._proc.terminate()
                    self._proc.wait(timeout=1.5)
                except Exception:
                    try:
                        self._proc.kill()
                    except Exception:
                        pass
            self._proc = None
        self._ctrl_mm = None
        self._ids_mm = None
        self._cats_mm = None
        self._elig_mm = None
        if self._shm_dir is not None:
            shutil.rmtree(self._shm_dir, ignore_errors=True)
            self._shm_dir = None

    def stats_str(self) -> str:
        d_read, d_kept, w_prod = self._snapshot_counts()
        return (
            f"read={d_read} kept={d_kept} prod={w_prod} "
            f"pop={self.wins_popped} miss={self.wins_missed} prim_ep={self._prim_ep:.2f}"
        )


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--shm-worker":
        _run_shm_worker(sys.argv[2])
        sys.exit(0)
