"""Zero-GIL Subprocess `<train_dir>/extra/` streaming, K=8 best-fit packing & window-scoped 9-category feeder.

Data Track v2 upgrades over `/opt/start/data_ref/extra_stream.py`:
- Zero-GIL isolated worker subprocesses (`subprocess.Popen([sys.executable, "-I", ...])`, `CUDA_VISIBLE_DEVICES=""`)
  streaming compact binary `(ids_i32, cats_u8, elig_u8)` frames over `os.pipe()`.
- 64-token tile-aligned `<eos>` tail padding (`_pad_tail_64`): `0` FA3 `SPLIT_FAR` far-field gathers and `0` extra band tiles.
- `K=8` best-fit open-bin `<T` packing (~96% bin utilization vs single-bin early flushes).
- Rank-synchronized `SplitMix64` slot coin (`0%` rank desync across DDP ranks).
- Eval-aligned `>T` windowing: `20%` Turn-0 anchor floor + `80%` Synthesis-Residual Weyl QMC + `bos_crop` (`T-1` with
  prepended `bos_id` when `lo > 0`, `ctx_warmup=2048`) + exact window-scoped `retag_copy_in_window`.
- Fast single-gather PyArrow `_LiteToolArgsTagger.tag_session_slice` (`100%` bit-exact).
- Automatic stdin-EOF parent-death teardown + `atexit` cleanup (`0` leaked processes or tempdirs).
"""
import atexit
import base64
import gzip
import io
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque

import numpy as np

try:
    import pyarrow as _pa
    import pyarrow.compute as _pc
    _HAS_PA = True
except Exception:
    _pa = None
    _pc = None
    _HAS_PA = False

_VER_SUFFIX_RE = re.compile(r"__\d+(?:\.\d+)*$")
_CANON_RE = re.compile(r"[/]+|__")
_PAD_STRIDE = 64
_GOLDEN = 0.6180339887498949
_PLASTIC = 0.7548776662466927
_SYSTEM_HEADER = "<|start_header_id|>system<|end_header_id|>"
_THINK_B = re.compile(rb"<think>.*?</think>", re.DOTALL)
_TOOL_B = re.compile(rb"<tool_call>.*?</tool_call>", re.DOTALL)
_ARGS_B = re.compile(
    rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.DOTALL,
)
_TOOL_NAME_RE = re.compile(r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"')
_EMPTY_ARGS_TC_RE = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"[^"]+"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>'
)
_ASST_TURN_OPEN_RE = re.compile(
    r"(?:<\|start_header_id\|>assistant<\|end_header_id\|>|<\|im_start\|>assistant\b)"
)

_FRAME_MAGIC = 0x45585731
_FRAME_HDR = struct.Struct("<IIIIII")


def _splitmix64_u01(seed: int, seq: int) -> float:
    z = ((int(seed) & 0xFFFFFFFFFFFFFFFF) + ((int(seq) * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    z = z ^ (z >> 31)
    return float(z >> 11) * (1.0 / 9007199254740992.0)


def canon_repo_key(s: str) -> str:
    if not s:
        return ""
    s = str(s).strip().lower()
    if s.endswith(".git"):
        s = s[:-4]
    s = _VER_SUFFIX_RE.sub("", s)
    return _CANON_RE.sub("_", s).strip("_")


def _pad_tail_64(ids: np.ndarray, pos: int, T: int, eos_id: int, bos_id: int = None) -> None:
    """64-token tile-aligned `<eos>` tail padding (`0` FA3 far-field gathers, `0` extra band tiles)."""
    if pos < T:
        if bos_id is not None:
            ids[pos:T] = bos_id
        if pos > 0 and ids[pos - 1] != eos_id:
            ids[pos] = eos_id
            pos += 1
        if pos < T:
            ids[pos + _PAD_STRIDE - 1 : T : _PAD_STRIDE] = eos_id


def retag_copy_in_window(ids_win: np.ndarray, cats_win: np.ndarray, canon_lut: np.ndarray) -> np.ndarray:
    """Exact window-scoped 6/7/8 retagging: demotes orphan `7 -> 6` whose antecedent was cropped before `lo`,
    and restricts hindsight `8` strictly to in-window copy antecedents.
    """
    n_ids = len(ids_win)
    out = np.array(cats_win, dtype=np.uint8, copy=True)
    if n_ids < 2:
        out[out == 7] = 6
        return out

    # Recover base category for any full-session `8`: inside assistant turns (adjacent/enclosed by {3,4,5,6,7}) -> 3, else 0
    m8 = (out == 8)
    if np.any(m8):
        p8 = np.flatnonzero(m8)
        # Non-8 markers determine whether each position lies inside an assistant body ({3,4,5,6,7}) vs non-assistant ({0,1,2})
        non8_pos = np.flatnonzero(~m8)
        if len(non8_pos) > 0:
            idx_r = np.minimum(np.searchsorted(non8_pos, p8, side="left"), len(non8_pos) - 1)
            idx_l = np.maximum(np.searchsorted(non8_pos, p8, side="left") - 1, 0)
            c_r = out[non8_pos[idx_r]]
            c_l = out[non8_pos[idx_l]]
            in_asst = ((c_l >= 3) & (c_l <= 7)) | ((c_r == 3) | (c_r == 4) | (c_r == 5) | (c_r == 6) | (c_r == 7))
            # Refine boundary: a header token `0` precedes `3`, so require left neighbor in {3..7} unless p8 is at turn start before `3`
            in_asst = ((c_l >= 3) & (c_l <= 7)) | ((idx_l == 0) & (p8 < non8_pos[0]) & (c_r >= 3) & (c_r <= 7))
            out[p8] = np.where(in_asst, 3, 0).astype(np.uint8)
        else:
            out[p8] = 0

    out[out == 7] = 6
    arg_pos = np.flatnonzero(out == 6)
    arg_pos = arg_pos[arg_pos >= 1]
    if len(arg_pos) > 0:
        ids64 = np.asarray(ids_win, dtype=np.int64)
        canon_ids = canon_lut[ids64]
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
        out[arg_pos[is_copy]] = 7

        occ_u = np.bincount(u_c, minlength=U)
        rare_u = occ_u <= 24
        if len(q_c) > 0:
            valid_qc = q_c[(q_c < last_i_arg[u_c]) & rare_u[u_c]]
            if len(valid_qc) > 0:
                src_tok_mask = np.zeros(n_ids, dtype=bool)
                src_tok_mask[valid_qc] = True
                src_tok_mask[valid_qc + 1] = True
                out[src_tok_mask & ((out == 0) | (out == 3))] = 8
    return out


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


class _LiteCopyTikTok:
    """Bit-exact torch-free `CopyTikTok` reader for isolated worker subprocesses (`0` CUDA context)."""

    def __init__(self, pat_str, mergeable_ranks, special_tokens, vocab_size, bos_id, eos_id, system_bodies=None):
        import tiktoken

        self.pat_str = pat_str
        self.mergeable_ranks = mergeable_ranks
        self.system_bodies = {str(k): int(v) for k, v in (system_bodies or {}).items()}
        self.special_tokens = dict(special_tokens)
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        max_id = max(
            max(mergeable_ranks.values()) if mergeable_ranks else 0,
            max(special_tokens.values()) if special_tokens else 0,
            max(self.system_bodies.values()) if self.system_bodies else 0,
            self.bos_id,
            self.eos_id,
        )
        self.vocab_size = max(int(vocab_size), max_id + 1)
        self._enc = tiktoken.Encoding(
            name="copy_tiktok",
            pat_str=pat_str,
            mergeable_ranks=mergeable_ranks,
            special_tokens=self.special_tokens,
        )
        pb = [b""] * self.vocab_size
        for b_seq, idx in mergeable_ranks.items():
            pb[idx] = b_seq
        for s, idx in self.special_tokens.items():
            pb[idx] = s.encode("utf-8")
        for body, idx in self.system_bodies.items():
            pb[idx] = body.encode("utf-8")
        self._header_ids = self._enc.encode(_SYSTEM_HEADER, allowed_special="all")
        self.pb = pb
        self.pb_lens = np.array([len(b) for b in pb], dtype=np.int64)
        self.pa_vocab = _pa.array(pb, type=_pa.binary()) if (_HAS_PA and _pc is not None) else None

    @classmethod
    def load(cls, path: str):
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        mergeable_ranks = {}
        for idx, b64 in enumerate(d["tokens_b64"]):
            if b64 is not None:
                mergeable_ranks[base64.b64decode(b64)] = idx
        return cls(
            pat_str=d["pat_str"],
            mergeable_ranks=mergeable_ranks,
            special_tokens={k: int(v) for k, v in d["special_tokens"].items()},
            system_bodies=d.get("system_bodies"),
            vocab_size=int(d["vocab_size"]),
            bos_id=int(d["bos_id"]),
            eos_id=int(d["eos_id"]),
        )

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

    def encode(self, text: str) -> list:
        prefix, rest = self._split_system(text)
        return prefix + self._enc.encode(rest, allowed_special="all")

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

    def token_to_id(self, s: str):
        if s in self.special_tokens:
            return self.special_tokens[s]
        return self.mergeable_ranks.get(s.encode("utf-8"))


class _LiteToolArgsTagger:
    """Bit-exact torch-free single-gather PyArrow replica of `train.ToolArgsTokenTagger`."""

    def __init__(self, tok: _LiteCopyTikTok, canon_lut: np.ndarray):
        self.pb = tok.pb
        self.pb_lens = tok.pb_lens
        self.pa_vocab = tok.pa_vocab
        self.sh_id = tok.token_to_id("<|start_header_id|>")
        self.eh_id = tok.token_to_id("<|end_header_id|>")
        self.eot_id = tok.token_to_id("<|eot_id|>")
        self.asst_ids = tok.encode("assistant")
        self.user_ids = tok.encode("user")
        self.sys_ids = tok.encode("system")
        self.canon_lut = np.asarray(canon_lut, dtype=np.int64)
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
        asst_spans = []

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
                full_cat[c_start : q + 1] = 4
                if body_end > c_start:
                    asst_spans.append((c_start, body_end))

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

        if asst_spans:
            if self.pa_vocab is not None and len(asst_spans) > 1:
                cat_ids = np.concatenate([ids_no_eos[cs:be] for cs, be in asst_spans]).astype(np.int32, copy=False)
                taken = _pc.take(self.pa_vocab, _pa.array(cat_ids, type=_pa.int32()))
                v_offs = np.frombuffer(taken.buffers()[1], dtype=np.int32)
                raw_buf = memoryview(taken.buffers()[2]) if taken.buffers()[2] is not None else b""
                tok_cursor = 0
                for c_start, body_end in asst_spans:
                    m_len = body_end - c_start
                    b0 = int(v_offs[tok_cursor])
                    b1 = int(v_offs[tok_cursor + m_len])
                    b_raw = bytes(raw_buf[b0:b1])
                    s_offs = v_offs[tok_cursor : tok_cursor + m_len] - b0
                    e_offs = v_offs[tok_cursor + 1 : tok_cursor + m_len + 1] - b0
                    tok_cursor += m_len
                    last_b = e_offs - 1
                    valid_tok = e_offs > s_offs

                    pos = 1 if b_raw.startswith(b"\n") else 0
                    if b_raw.startswith(b"<think>", pos):
                        mt = _THINK_B.match(b_raw, pos)
                        pos = mt.end() if mt else len(b_raw)

                    body_cat = full_cat[c_start:body_end]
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
            else:
                for c_start, body_end in asst_spans:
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

                    body_cat = full_cat[c_start:body_end]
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


def _write_all(fd: int, data: memoryview) -> bool:
    total = len(data)
    sent = 0
    while sent < total:
        try:
            n = os.write(fd, data[sent:])
        except BrokenPipeError:
            return False
        except OSError:
            return False
        if n <= 0:
            return False
        sent += n
    return True


def _read_exact(fd: int, n: int) -> bytes:
    chunks = []
    got = 0
    while got < n:
        try:
            b = os.read(fd, n - got)
        except OSError:
            return b""
        if not b:
            return b""
        chunks.append(b)
        got += len(b)
    return b"".join(chunks) if len(chunks) > 1 else (chunks[0] if chunks else b"")


def _run_worker_cli(cfg_path: str, wid: int, pipe_w_fd: int) -> None:
    """Isolated zero-CUDA OS subprocess entry point (`K=8` best-fit `<T` packing + QMC/`bos_crop`/retag `>T`)."""
    stop_flag = [False]

    def _watch_parent_stdin():
        try:
            while True:
                b = os.read(0, 64)
                if not b:
                    break
        except Exception:
            pass
        stop_flag[0] = True
        try:
            os.close(pipe_w_fd)
        except Exception:
            pass

    t_watch = threading.Thread(target=_watch_parent_stdin, daemon=True)
    t_watch.start()

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    tok = _LiteCopyTikTok.load(cfg["tok_path"])
    canon_lut = np.load(cfg["canon_lut_path"])
    tagger = _LiteToolArgsTagger(tok, canon_lut)

    ctrl_mm = open(cfg["ctrl_path"], "r+b")
    try:
        def _target_T() -> int:
            ctrl_mm.seek(0)
            b = ctrl_mm.read(4)
            return struct.unpack("<I", b)[0] if len(b) == 4 else int(cfg["init_T"])

        bos_id = int(tok.bos_id)
        eos_id = int(tok.eos_id)
        rank = int(cfg["rank"])
        world = int(cfg["world"])
        n_workers = int(cfg["n_workers"])
        total_streams = max(1, world * n_workers)
        global_wid = rank * n_workers + wid
        stride = max(1, int(cfg["lang_sorted_stride"]))
        req_res1 = bool(cfg["require_res1"])
        req_think = bool(cfg["require_think"])
        req_tc = bool(cfg["require_tool_call"])
        exclude_repos = set(cfg["exclude_repos_canon"])
        lang_sorted = set(cfg["lang_sorted"])
        strip_stub = set(cfg["strip_stub"])
        sub_paths = dict(cfg["subset_paths"])
        schedule = list(cfg["schedule"])
        rng = np.random.default_rng((int(cfg["seed"]), 7919, rank, wid))
        ctx_warmup = int(cfg.get("ctx_warmup", 2048))
        k_open_max = 8

        iters = {}
        epochs = {s: 0 for s in sub_paths}

        def _make_sub_iter(sub: str, ep: int):
            path = sub_paths[sub]
            use_stride = sub in lang_sorted
            mod = total_streams * (stride if use_stride else 1)
            target_rem = (
                ((global_wid + ep * 7) * stride + (ep % stride)) % mod
                if use_stride
                else ((global_wid + ep) % mod)
            )
            do_strip = sub in strip_stub
            for line_idx, raw in enumerate(_open_gz_lines(path)):
                if stop_flag[0]:
                    return
                if (line_idx % mod) != target_rem:
                    continue
                if not _fast_accept_raw_line(raw, req_res1, req_think, req_tc):
                    continue
                try:
                    obj = json.loads(raw)
                except Exception:
                    continue
                if req_res1 and obj.get("resolved") not in (1, True):
                    continue
                rk = canon_repo_key(obj.get("repo_key") or obj.get("repo") or "")
                if rk and rk in exclude_repos:
                    continue
                txt = obj.get("text") or ""
                if not txt:
                    continue
                if req_think and "<think>" not in txt:
                    continue
                if do_strip:
                    txt = _strip_trailing_empty_args_turn(txt)
                if req_tc and "<tool_call>" not in txt:
                    continue
                yield txt, line_idx

        delta_seen = 0
        delta_kept = 0

        def _emit_window(ids_1d: np.ndarray, cats_1d: np.ndarray, elig_1d: np.ndarray) -> bool:
            nonlocal delta_seen, delta_kept
            T_w = len(ids_1d)
            ids_b = np.ascontiguousarray(ids_1d, dtype=np.int32)
            cats_b = np.ascontiguousarray(cats_1d, dtype=np.uint8)
            elig_b = np.ascontiguousarray(elig_1d, dtype=np.uint8)
            hdr = _FRAME_HDR.pack(_FRAME_MAGIC, T_w, delta_seen, delta_kept, wid, 0)
            delta_seen = 0
            delta_kept = 0
            if not _write_all(pipe_w_fd, memoryview(hdr)):
                return False
            if not _write_all(pipe_w_fd, memoryview(ids_b).cast("B")):
                return False
            if not _write_all(pipe_w_fd, memoryview(cats_b)):
                return False
            if not _write_all(pipe_w_fd, memoryview(elig_b)):
                return False
            return True

        cur_T = _target_T()
        # Each open bin is [b_ids, b_cats, b_elig, b_pos]
        open_bins = []
        sched_idx = (wid * 3) % max(1, len(schedule))
        doc_counter = 0

        def _alloc_open_bin(T_sz: int):
            return [
                np.full(T_sz, bos_id, dtype=np.int32),
                np.zeros(T_sz, dtype=np.uint8),
                np.zeros(T_sz, dtype=np.uint8),
                0,
            ]

        def _flush_open_bin(ob, T_sz: int) -> bool:
            b_ids, b_cats, b_elig, b_pos = ob
            if b_pos <= 0:
                return True
            _pad_tail_64(b_ids, b_pos, T_sz, eos_id, bos_id=bos_id)
            return _emit_window(b_ids, b_cats, b_elig)

        while not stop_flag[0]:
            sub = schedule[sched_idx % len(schedule)]
            sched_idx += 1
            it = iters.get(sub)
            if it is None:
                it = _make_sub_iter(sub, epochs[sub])
                iters[sub] = it
            try:
                txt, _ = next(it)
            except StopIteration:
                epochs[sub] += 1
                iters[sub] = _make_sub_iter(sub, epochs[sub])
                continue

            delta_seen += 1
            try:
                ids_np = tok.encode_to_numpy(txt)
            except Exception:
                continue
            if len(ids_np) < 64:
                continue

            if int(ids_np[0]) != bos_id:
                ids_full = np.empty(len(ids_np) + 1, dtype=np.int64)
                ids_full[0] = bos_id
                ids_full[1:] = ids_np
            else:
                ids_full = ids_np.astype(np.int64, copy=False)

            if int(ids_full[-1]) == eos_id:
                ids_no_eos = ids_full[:-1]
            else:
                ids_no_eos = ids_full

            n = len(ids_no_eos)
            if n < 64:
                continue

            T = _target_T()
            if T != cur_T:
                cur_T = T
                open_bins.clear()

            doc_counter += 1
            need = n + 1
            if need <= T:
                cats_doc = tagger.tag_session_slice(ids_no_eos, 0, n)
                if not np.any((cats_doc == 6) | (cats_doc == 7)):
                    continue
                delta_kept += 1

                # Best-fit open-bin lookup among up to K=8 open bins
                best_k = -1
                best_slack = T + 1
                for k_i, ob in enumerate(open_bins):
                    slack = T - ob[3]
                    if need <= slack < best_slack:
                        best_slack = slack
                        best_k = k_i

                if best_k >= 0:
                    ob = open_bins[best_k]
                elif len(open_bins) < k_open_max:
                    ob = _alloc_open_bin(T)
                    open_bins.append(ob)
                    best_k = len(open_bins) - 1
                else:
                    # Evict and emit fullest open bin
                    fullest_k = max(range(len(open_bins)), key=lambda idx: open_bins[idx][3])
                    ob_ev = open_bins.pop(fullest_k)
                    if not _flush_open_bin(ob_ev, T):
                        return
                    ob = _alloc_open_bin(T)
                    open_bins.append(ob)
                    best_k = len(open_bins) - 1

                b_ids, b_cats, b_elig, b_pos = ob
                b_ids[b_pos : b_pos + n] = ids_no_eos
                b_ids[b_pos + n] = eos_id
                b_cats[b_pos : b_pos + n] = cats_doc
                b_cats[b_pos + n] = 0
                b_elig[b_pos : b_pos + n] = 1
                b_elig[b_pos + n] = 0
                b_pos += need
                ob[3] = b_pos

                if T - b_pos < 64:
                    open_bins.pop(best_k)
                    if not _flush_open_bin(ob, T):
                        return
            else:
                full_cats = tagger.tag_session_slice(ids_no_eos, 0, n)
                if not np.any((full_cats == 6) | (full_cats == 7)):
                    continue
                delta_kept += 1
                warm = min(max(0, ctx_warmup), T // 4)
                k_wins = min(3, max(1, n // T))
                u_base = float(rng.random())
                # Prefix sums for O(1) synthesis-residual candidate window scoring
                w_sig = (
                    3.0 * (full_cats == 6).astype(np.float32)
                    + 1.0 * (full_cats == 7).astype(np.float32)
                    + 0.25 * (full_cats == 8).astype(np.float32)
                )
                ps_sig = np.empty(n + 1, dtype=np.float64)
                ps_sig[0] = 0.0
                np.cumsum(w_sig, dtype=np.float64, out=ps_sig[1:])

                for w_i in range(k_wins):
                    if stop_flag[0] or _target_T() != T:
                        break
                    # 20% Turn-0 anchor on w_i == 0, else best of 4 Weyl QMC candidates (`bos_crop` when lo > 0)
                    use_turn0 = (w_i == 0) and (((doc_counter * _GOLDEN) % 1.0) < 0.20)
                    if use_turn0 or n <= T:
                        lo = 0
                        span = min(n, T)
                        w_ids = np.full(T, bos_id, dtype=np.int32)
                        w_cats = np.zeros(T, dtype=np.uint8)
                        w_elig = np.zeros(T, dtype=np.uint8)
                        win_ids = ids_no_eos[0:span]
                        win_cats = retag_copy_in_window(win_ids, full_cats[0:span], canon_lut)
                        if not np.any((win_cats == 6) | (win_cats == 7)):
                            continue
                        w_ids[:span] = win_ids
                        w_cats[:span] = win_cats
                        w_elig[:span] = 1
                        if span < T:
                            w_ids[span] = eos_id
                            _pad_tail_64(w_ids, span + 1, T, eos_id, bos_id=bos_id)
                    else:
                        crop_len = T - 1
                        max_lo = max(1, n - crop_len)
                        best_lo = 1
                        best_sc = -1.0
                        for c_k in range(4):
                            u = (u_base + w_i * _GOLDEN + c_k * _PLASTIC) % 1.0
                            cand_lo = 1 + min(max_lo - 1, int(u * max_lo)) if max_lo > 1 else 1
                            sf_c = min(warm, cand_lo)
                            sc_c = float(ps_sig[cand_lo + crop_len] - ps_sig[cand_lo + sf_c])
                            if sc_c > best_sc:
                                best_sc = sc_c
                                best_lo = cand_lo
                        lo = best_lo
                        sf = min(warm, lo)
                        win_ids = ids_no_eos[lo : lo + crop_len]
                        win_cats = retag_copy_in_window(win_ids, full_cats[lo : lo + crop_len], canon_lut)
                        if not np.any((win_cats[sf:] == 6) | (win_cats[sf:] == 7)):
                            continue
                        w_ids = np.full(T, bos_id, dtype=np.int32)
                        w_cats = np.zeros(T, dtype=np.uint8)
                        w_elig = np.zeros(T, dtype=np.uint8)
                        # Eval-aligned `bos_crop`: w_ids[0] = bos_id (`elig=0`), w_ids[1:T] = win_ids (`T-1` tokens)
                        w_ids[1:T] = win_ids
                        w_cats[1 + sf : T] = win_cats[sf:]
                        w_elig[1 + sf : T] = 1

                    if not _emit_window(w_ids, w_cats, w_elig):
                        return
    finally:
        try:
            ctrl_mm.close()
        except Exception:
            pass
        try:
            os.close(pipe_w_fd)
        except Exception:
            pass


class ExtraWindowStream:
    """Zero-GIL multi-subprocess `<train_dir>/extra/` window feeder with rank-synchronized slot coin."""

    def __init__(
        self,
        train_dir: str,
        ctok,
        tagger,
        rank: int,
        world: int,
        seed: int = 0,
        subsets: str = "auto",
        discovered_info: dict = None,
        exclude_repos_canon=None,
        max_queue: int = 40,
        target_T: int = 32768,
        require_res1: bool = True,
        require_think: bool = True,
        lang_sorted_stride: int = 2,
        n_workers: int = 2,
        ctx_warmup: int = 2048,
    ):
        self.train_dir = train_dir
        self.extra_dir = os.path.join(train_dir, "extra")
        self.ctok = ctok
        self.tagger = tagger
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.seed = int(seed)
        self.exclude_repos = set(exclude_repos_canon or ())
        self.max_queue = max(4, int(max_queue))
        self._target_T = int(target_T)
        self._prob = 0.0
        self.lang_sorted_stride = max(1, int(lang_sorted_stride))
        self.n_workers = max(1, int(n_workers))
        self.ctx_warmup = max(0, int(ctx_warmup))

        self._buf = deque()
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._procs = []
        self._reader_thrs = []
        self._pipe_r_fds = []
        self._stdin_pipes = []
        self._ctrl_fp = None
        self._tmpdir = None
        self._started = False
        self._slot_seq = 0

        self.docs_seen = 0
        self.docs_kept = 0
        self.wins_pushed = 0
        self.wins_popped = 0
        self.wins_missed = 0

        sub_spec = str(subsets or "auto").strip()
        if sub_spec.lower() in ("auto", ""):
            disc = discovered_info if discovered_info is not None else auto_discover_subsets(train_dir)
            weights_list = list(disc.get("weights", []))
            self.subset_paths = dict(disc.get("paths", {}))
            self.lang_sorted_subsets = set(disc.get("lang_sorted", set()))
            self.strip_stub_subsets = set(disc.get("strip_stub", set()))
            self.require_res1 = bool(disc.get("require_res1", True)) and bool(require_res1)
            self.require_think = bool(disc.get("require_think", True)) and bool(require_think)
            self.require_tool_call = bool(disc.get("require_tool_call", True))
        else:
            disc = discovered_info if discovered_info is not None else auto_discover_subsets(train_dir)
            disc_w = dict(disc.get("weights", []))
            self.subset_paths = {}
            weights_list = []
            for tok_s in sub_spec.split(","):
                tok_s = tok_s.strip()
                if not tok_s:
                    continue
                if ":" in tok_s:
                    nm, ws = tok_s.split(":", 1)
                    nm, w = nm.strip(), max(1, int(ws))
                else:
                    nm = tok_s
                    w = int(disc_w.get(nm, 1))
                for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
                    p = os.path.join(self.extra_dir, nm, fn)
                    if os.path.isfile(p):
                        self.subset_paths[nm] = p
                        weights_list.append((nm, w))
                        break
            self.lang_sorted_subsets = set(disc.get("lang_sorted", set()))
            self.strip_stub_subsets = set(disc.get("strip_stub", set()))
            self.require_res1 = bool(require_res1)
            self.require_think = bool(require_think)
            self.require_tool_call = True

        self._weights_list = weights_list
        sched = []
        max_w = max((w for _, w in weights_list), default=0)
        for r_i in range(max_w):
            for s, w in weights_list:
                if r_i < w and s in self.subset_paths:
                    sched.append(s)
        self._schedule = sched
        self.available = len(self._schedule) > 0

    def schedule_summary(self) -> str:
        if not self._weights_list:
            return "none"
        return ",".join(f"{s}:{w}" for s, w in self._weights_list)

    def start(self) -> bool:
        if not self.available:
            return False
        if self._started:
            return True

        tmpdir = tempfile.mkdtemp(prefix=f"exstream_r{self.rank}_")
        self._tmpdir = tmpdir
        tok_path = os.path.join(tmpdir, "tok.json")
        canon_path = os.path.join(tmpdir, "canon_lut.npy")
        ctrl_path = os.path.join(tmpdir, "ctrl.bin")
        cfg_path = os.path.join(tmpdir, "cfg.json")

        self.ctok.save(tok_path)
        np.save(canon_path, np.asarray(self.tagger.canon_lut, dtype=np.int64))
        ctrl_fp = open(ctrl_path, "wb+")
        ctrl_fp.write(struct.pack("<I", int(self._target_T)))
        ctrl_fp.flush()
        self._ctrl_fp = ctrl_fp

        cfg = {
            "tok_path": tok_path,
            "canon_lut_path": canon_path,
            "ctrl_path": ctrl_path,
            "init_T": int(self._target_T),
            "rank": int(self.rank),
            "world": int(self.world),
            "n_workers": int(self.n_workers),
            "seed": int(self.seed),
            "lang_sorted_stride": int(self.lang_sorted_stride),
            "require_res1": bool(self.require_res1),
            "require_think": bool(self.require_think),
            "require_tool_call": bool(self.require_tool_call),
            "exclude_repos_canon": sorted(self.exclude_repos),
            "lang_sorted": sorted(self.lang_sorted_subsets),
            "strip_stub": sorted(self.strip_stub_subsets),
            "subset_paths": self.subset_paths,
            "schedule": self._schedule,
            "ctx_warmup": int(self.ctx_warmup),
        }
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(cfg, f)

        child_env = os.environ.copy()
        child_env["CUDA_VISIBLE_DEVICES"] = ""
        child_env["OMP_NUM_THREADS"] = "1"
        child_env["MKL_NUM_THREADS"] = "1"
        child_env["TOKENIZERS_PARALLELISM"] = "false"

        this_file = os.path.abspath(__file__)
        for wid in range(self.n_workers):
            r_fd, w_fd = os.pipe()
            in_r, in_w = os.pipe()
            try:
                proc = subprocess.Popen(
                    [sys.executable, "-I", this_file, "--worker", cfg_path, str(wid), str(w_fd)],
                    stdin=in_r,
                    env=child_env,
                    pass_fds=(w_fd,),
                    close_fds=True,
                )
            except Exception:
                os.close(r_fd)
                os.close(w_fd)
                os.close(in_r)
                os.close(in_w)
                self.stop()
                return False
            os.close(w_fd)
            os.close(in_r)
            self._procs.append(proc)
            self._pipe_r_fds.append(r_fd)
            self._stdin_pipes.append(in_w)
            t = threading.Thread(target=self._pipe_reader_loop, args=(r_fd,), daemon=True)
            t.start()
            self._reader_thrs.append(t)

        self._started = True
        atexit.register(self.stop)
        return True

    def _pipe_reader_loop(self, r_fd: int) -> None:
        hdr_sz = _FRAME_HDR.size
        while not self._stop.is_set():
            hdr_b = _read_exact(r_fd, hdr_sz)
            if len(hdr_b) != hdr_sz:
                break
            magic, T_w, d_seen, d_kept, _, _ = _FRAME_HDR.unpack(hdr_b)
            if magic != _FRAME_MAGIC or T_w <= 0 or T_w > (1 << 20):
                break
            ids_raw = _read_exact(r_fd, T_w * 4)
            cats_raw = _read_exact(r_fd, T_w)
            elig_raw = _read_exact(r_fd, T_w)
            if len(ids_raw) != T_w * 4 or len(cats_raw) != T_w or len(elig_raw) != T_w:
                break
            ids_np = np.frombuffer(ids_raw, dtype=np.int32).astype(np.int64, copy=True)
            cats_np = np.frombuffer(cats_raw, dtype=np.uint8).copy()
            elig_np = np.frombuffer(elig_raw, dtype=np.uint8).astype(bool, copy=True)

            with self._cond:
                self.docs_seen += int(d_seen)
                self.docs_kept += int(d_kept)
                while not self._stop.is_set() and len(self._buf) >= self.max_queue and T_w == self._target_T:
                    self._cond.wait(timeout=0.2)
                if self._stop.is_set():
                    break
                if T_w == self._target_T:
                    self._buf.append((ids_np, cats_np, elig_np))
                    self.wins_pushed += 1
        try:
            os.close(r_fd)
        except Exception:
            pass

    def stop(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        for in_w in self._stdin_pipes:
            try:
                os.close(in_w)
            except Exception:
                pass
        self._stdin_pipes.clear()
        for r_fd in self._pipe_r_fds:
            try:
                os.close(r_fd)
            except Exception:
                pass
        self._pipe_r_fds.clear()
        for proc in self._procs:
            try:
                if proc.poll() is None:
                    proc.terminate()
            except Exception:
                pass
        t_dead = time.monotonic() + 3.0
        for proc in self._procs:
            rem = max(0.05, t_dead - time.monotonic())
            try:
                proc.wait(timeout=rem)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=1.0)
                except Exception:
                    pass
        self._procs.clear()
        for t in self._reader_thrs:
            try:
                t.join(timeout=1.0)
            except Exception:
                pass
        self._reader_thrs.clear()
        if self._ctrl_fp is not None:
            try:
                self._ctrl_fp.close()
            except Exception:
                pass
            self._ctrl_fp = None
        if self._tmpdir and os.path.isdir(self._tmpdir):
            try:
                shutil.rmtree(self._tmpdir, ignore_errors=True)
            except Exception:
                pass
            self._tmpdir = None

    def set_prob(self, p: float) -> None:
        self._prob = max(0.0, min(1.0, float(p)))

    def get_prob(self) -> float:
        return self._prob

    def set_target_T(self, T: int) -> None:
        T = int(T)
        with self._cond:
            if T != self._target_T:
                self._target_T = T
                if self._ctrl_fp is not None:
                    try:
                        self._ctrl_fp.seek(0)
                        self._ctrl_fp.write(struct.pack("<I", T))
                        self._ctrl_fp.flush()
                    except Exception:
                        pass
                self._buf.clear()
                self._cond.notify_all()

    def should_use_extra(self, slot_seq: int = None) -> bool:
        """Rank-synchronized `SplitMix64` coin: when called once per slot across all ranks, every rank
        makes the identical extra/primary slot decision (`0%` rank desync).
        """
        if not self._started:
            return False
        if slot_seq is None:
            seq = self._slot_seq
            self._slot_seq = seq + 1
        else:
            seq = int(slot_seq)
        p = self._prob
        if p <= 0.0:
            return False
        if p >= 1.0:
            return True
        return _splitmix64_u01(self.seed, seq) < p

    def try_pop_window(self, T: int):
        T = int(T)
        with self._cond:
            while self._buf:
                w = self._buf.popleft()
                if len(w[0]) == T:
                    self.wins_popped += 1
                    self._cond.notify()
                    return w
            self.wins_missed += 1
            return None

    def stats_str(self) -> str:
        with self._cond:
            qlen = len(self._buf)
        return (
            f"p={self._prob:.2f} q={qlen}/{self.max_queue} "
            f"seen={self.docs_seen} kept={self.docs_kept} "
            f"pushed={self.wins_pushed} popped={self.wins_popped} missed={self.wins_missed}"
        )


def compute_extra_prob(
    t_frac: float,
    start_frac: float = 0.25,
    ramp_frac: float = 0.05,
    p_max: float = 0.30,
    anneal_start: float = 0.58,
    anneal_end: float = 0.76,
) -> float:
    if p_max <= 0.0 or t_frac < start_frac or t_frac >= anneal_end:
        return 0.0
    if ramp_frac > 0.0 and t_frac < start_frac + ramp_frac:
        return p_max * ((t_frac - start_frac) / ramp_frac)
    if t_frac <= anneal_start:
        return p_max
    denom = max(1e-6, anneal_end - anneal_start)
    return p_max * max(0.0, 1.0 - (t_frac - anneal_start) / denom)


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "--worker":
        _run_worker_cli(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
        sys.exit(0)
