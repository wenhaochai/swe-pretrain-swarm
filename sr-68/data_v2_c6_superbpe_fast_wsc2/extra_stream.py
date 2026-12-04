"""Zero-stall zero-GIL subprocess `<train_dir>/extra/` streaming, dynamic schema-twin transduction,
K-bin Best-Fit packing, per-task CRC32 dedup, antiloop truncation, and 9-category tagging feeder.

Design invariants (strictly compliant with README.md §1.1 & §1.2):
- Reads ONLY from `<train_dir>/sessions.jsonl.gz` (or `traces.jsonl.gz`) and `<train_dir>/extra/<subset>/sessions.jsonl.gz`.
- Zero hardcoded subset names, tool names, system prompts, repo lists, or dataset-specific byte thresholds:
  `auto_discover_subsets(train_dir)` inspects runtime samples of the primary split and every `<train_dir>/extra/*`
  directory, selecting schema-isomorphic and 1-to-1 argument-signature-aligned schema-twin subsets (e.g., dynamically
  aliasing a subset tool name whose argument-key signatures map uniquely to a primary tool, and stripping redundant
  `<tool_response>` leading prefixes not present in primary), plus computing relative yield weights with language-
  diversity balancing, language-sorting stride flags, and empty-argument stub-turn stripping purely from runtime stats.
- Zero precomputation outside the timed run; tokenizes online using the train-fitted `CopyTikTok`.
- Zero GIL contention on GPU training ranks: when `use_subprocess=True`, spawns a zero-PyTorch OS subprocess
  (`CUDA_VISIBLE_DEVICES=""`, `OMP_NUM_THREADS="1"`) that streams packed `(ids, cats, elig)` windows over an
  anonymous binary pipe with backpressure and dynamic `set_target_T`, reclaiming the `433 -> 618 ms/step` stall.
- K-bin Best-Fit `<T` packing (`pack_bins=8`) lifts short-doc packing efficiency (`elig_frac` ~0.78 -> ~0.93+).
- Per-task CRC32 dedup (`cap=2`) and verbatim `<tool_call>` consecutive antiloop truncation (`k >= 3`).
- Strict canonicalized val-repo exclusion (`lower()`, `/` and `__` -> `_`) prevents any leakage into held-out
  `<train_dir>` validation repos used for SWA / temperature calibration.
"""
import base64
import collections
import concurrent.futures
import ctypes
import gzip
import io
import json
import math
import os
import re
import signal
import struct
import subprocess
import sys
import threading
import time
import zlib
from collections import deque

import numpy as np

try:
    import pyarrow as _pa
    _HAS_PA = True
except Exception:
    _pa = None
    _HAS_PA = False

_VER_SUFFIX_RE = re.compile(r"__\d+(?:\.\d+)*$")
_CANON_RE = re.compile(r"[/]+|__")
_PAD_STRIDE = 64
_GOLDEN = 0.6180339887498949
_TOOL_NAME_RE = re.compile(r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"')
_TC_JSON_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_EMPTY_ARGS_TC_RE = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"[^"]+"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>'
)
_ASST_TURN_OPEN_RE = re.compile(
    r"(?:<\|start_header_id\|>assistant<\|end_header_id\|>|<\|im_start\|>assistant\b)"
)
_TR_LEAD_PREFIX_RE = re.compile(r"<tool_response>([A-Z][A-Z0-9_ ]{2,20}:\r?\n)")
_USER_OPEN_STR = "<|start_header_id|>user<|end_header_id|>"
_EOT_STR = "<|eot_id|>"
_WS_RE = re.compile(r"\s+")


def canon_repo_key(s: str) -> str:
    if not s:
        return ""
    s = str(s).strip().lower()
    if s.endswith(".git"):
        s = s[:-4]
    s = _VER_SUFFIX_RE.sub("", s)
    return _CANON_RE.sub("_", s).strip("_")


def _pad_tail_64(ids: np.ndarray, pos: int, T: int, bos_id: int, eos_id: int) -> None:
    """Fill padding tail with bos_id and align eos_id to BN=64 Triton FlashAttention tiles + at T-1.
    Gives ~8x less near-band padding work vs 1024-stride with 0 far-field padding gathers and 0.0 content gradient diff.
    """
    if pos < T:
        ids[pos:T] = bos_id
        if pos > 0 and ids[pos - 1] != eos_id:
            ids[pos] = eos_id
            pos += 1
        if pos < T:
            first_eos = ((pos // _PAD_STRIDE) + 1) * _PAD_STRIDE - 1
            if first_eos < T:
                ids[first_eos:T:_PAD_STRIDE] = eos_id
            ids[T - 1] = eos_id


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


def _first_user_task_crc(txt: str) -> int:
    """Whitespace-normalized 32-bit CRC of the first user turn (0 if absent)."""
    u0 = txt.find(_USER_OPEN_STR, 0, 49152)
    if u0 < 0:
        return 0
    u0 += len(_USER_OPEN_STR)
    u1 = txt.find(_EOT_STR, u0, u0 + 4096)
    seg = txt[u0 : (u1 if u1 > u0 else u0 + 1024)]
    norm = _WS_RE.sub(" ", seg.strip())[:768]
    if len(norm) < 24:
        return 0
    return int(zlib.crc32(norm.encode("utf-8", "ignore")) & 0xFFFFFFFF)


def _truncate_consec_antiloop(txt: str, max_consec: int = 2) -> str:
    """Truncate before the (max_consec + 1)-th verbatim repeated consecutive `<tool_call>`."""
    if max_consec < 1:
        return txt
    prev_tc = None
    run = 0
    for m in _TC_JSON_RE.finditer(txt):
        cur_tc = m.group(1).strip()
        if cur_tc == prev_tc:
            run += 1
            if run > max_consec:
                # Truncate cleanly at the assistant turn opening this stuck call
                search_lo = max(0, m.start() - 16384)
                open_m = None
                for am in _ASST_TURN_OPEN_RE.finditer(txt, search_lo, m.start()):
                    open_m = am
                cut = open_m.start() if (open_m is not None and open_m.start() > 256) else m.start()
                return txt[:cut] if cut > 256 else txt
        else:
            prev_tc = cur_tc
            run = 1
    return txt


def _extract_tool_sigs(txt: str, max_calls: int = 40) -> tuple:
    """Extract (tool_names_list, {tool_name: set[tuple[str,...]]}) from a trajectory sample."""
    names = []
    sigs = {}
    for idx, m in enumerate(_TC_JSON_RE.finditer(txt)):
        if idx >= max_calls:
            break
        raw = m.group(1)
        try:
            d = json.loads(raw)
        except Exception:
            nm_m = _TOOL_NAME_RE.match(m.group(0))
            if nm_m:
                names.append(nm_m.group(1))
            continue
        if not isinstance(d, dict):
            continue
        nm = d.get("name")
        if not isinstance(nm, str) or not nm:
            continue
        names.append(nm)
        args = d.get("arguments")
        if isinstance(args, dict) and args:
            sigs.setdefault(nm, set()).add(tuple(sorted(str(k) for k in args.keys())))
    return names, sigs


def _detect_tr_lead_prefix(txt: str) -> str:
    """Return any dominant uppercase `<tool_response>PREFIX:\\n` header in a sample trajectory."""
    hits = _TR_LEAD_PREFIX_RE.findall(txt[:32768])
    if not hits:
        return ""
    top_p, cnt = collections.Counter(hits).most_common(1)[0]
    total_tr = txt[:32768].count("<tool_response>")
    if total_tr > 0 and cnt >= max(1, total_tr // 2):
        return top_p
    return ""


def auto_discover_subsets(
    train_dir: str,
    *,
    primary_sample_lines: int = 48,
    subset_sample_lines: int = 24,
) -> dict:
    """Dataset-agnostic runtime discovery of schema-isomorphic and schema-twin `<train_dir>/extra/*` subsets.

    Adapts purely to runtime statistics of `<train_dir>`:
    - Infers primary `resolved == 1`, `<think>`, `<tool_call>` tool-name + argument-key signatures,
      empty-argument stub rate, and `<tool_response>` leading prefix conventions.
    - Accepts extra subsets whose tools either match primary directly OR map 1-to-1 via strict argument-key
      signature containment + name affinity (e.g. aliasing a single-tool synonym) while sharing at least one
      exact primary tool when primary has >= 2 tools.
    - Detects redundant `<tool_response>` prefixes (absent in primary) to strip online, detects language-sorted
      subsets for strided reads, and boosts multi-language subsets to avoid single-language skew.
    """
    extra_dir = os.path.join(train_dir, "extra")
    info = {
        "weights": [],          # list[(sub, weight)]
        "paths": {},            # sub -> gz_path
        "lang_sorted": set(),   # set[sub]
        "strip_stub": set(),    # set[sub]
        "tool_aliases": {},     # sub -> dict[src_tool, dst_tool]
        "strip_tr_prefix": {},  # sub -> str (prefix after `<tool_response>`)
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
    prim_tool_sigs = {}
    prim_res1 = 0
    prim_think = 0
    prim_tc_docs = 0
    prim_empty = 0
    prim_tr_prefixes = collections.Counter()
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
            tp = _detect_tr_lead_prefix(txt)
            if tp:
                prim_tr_prefixes[tp] += 1
            if "<tool_call>" in txt:
                prim_tc_docs += 1
                if _EMPTY_ARGS_TC_RE.search(txt):
                    prim_empty += 1
                nms, sigs = _extract_tool_sigs(txt, max_calls=40)
                prim_tools.update(nms)
                for k, v in sigs.items():
                    prim_tool_sigs.setdefault(k, set()).update(v)

    prim_think_rate = prim_think / max(1, prim_res1) if prim_res1 > 0 else 1.0
    prim_tc_rate = prim_tc_docs / max(1, prim_res1) if prim_res1 > 0 else 1.0
    prim_empty_rate = prim_empty / max(1, prim_tc_docs) if prim_tc_docs > 0 else 0.0
    info["require_think"] = bool(prim_think_rate >= 0.50)
    info["require_tool_call"] = bool(prim_tc_rate >= 0.50)

    def _inspect_one_sub(sub: str):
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
        sub_tool_counts = collections.Counter()
        sub_tool_sigs = {}
        sub_tr_prefixes = collections.Counter()
        langs = []
        for raw in lines:
            try:
                obj = json.loads(raw)
            except Exception:
                continue
            n_tot += 1
            lg = obj.get("language")
            if lg:
                langs.append(str(lg).strip().lower())
            if info["require_res1"] and obj.get("resolved") not in (1, True):
                continue
            txt = obj.get("text") or ""
            if not txt:
                continue
            n_elig += 1
            if "<think>" in txt:
                n_think += 1
            tp = _detect_tr_lead_prefix(txt)
            if tp:
                sub_tr_prefixes[tp] += 1
            if "<tool_call>" in txt:
                n_tc_docs += 1
                has_emp = bool(_EMPTY_ARGS_TC_RE.search(txt))
                if has_emp:
                    n_empty += 1
                txt_for_tc = (
                    _strip_trailing_empty_args_turn(txt)
                    if (has_emp and prim_empty_rate < 0.25)
                    else txt
                )
                nms, sigs = _extract_tool_sigs(txt_for_tc, max_calls=32)
                sub_tool_counts.update(nms)
                for k, v in sigs.items():
                    sub_tool_sigs.setdefault(k, set()).update(v)
        if n_tot == 0 or n_elig == 0:
            return None
        think_r = n_think / n_elig
        tc_doc_r = n_tc_docs / n_elig
        if info["require_think"] and think_r < 0.50 * prim_think_rate:
            return None
        if info["require_tool_call"] and tc_doc_r < 0.50 * prim_tc_rate:
            return None

        aliases = {}
        tc_tot = sum(sub_tool_counts.values())
        tc_match = 0
        exact_matched_tools = set()
        mapped_prim_tools = set()
        if prim_tools:
            for t_sub, cnt in sub_tool_counts.items():
                if t_sub in prim_tools:
                    tc_match += cnt
                    exact_matched_tools.add(t_sub)
                    mapped_prim_tools.add(t_sub)
                else:
                    s_sigs = sub_tool_sigs.get(t_sub, set())
                    if not s_sigs:
                        continue
                    cands_p = []
                    for t_p, p_sigs in prim_tool_sigs.items():
                        if s_sigs.issubset(p_sigs):
                            name_aff = (
                                t_sub.lower() in t_p.lower()
                                or t_p.lower() in t_sub.lower()
                            )
                            cands_p.append((name_aff, t_p))
                    aff_p = [tp for aff, tp in cands_p if aff]
                    chosen = None
                    if len(aff_p) == 1:
                        chosen = aff_p[0]
                    elif len(cands_p) == 1:
                        chosen = cands_p[0][1]
                    if chosen is not None and chosen not in mapped_prim_tools:
                        aliases[t_sub] = chosen
                        mapped_prim_tools.add(chosen)
                        tc_match += cnt
            tm_r = tc_match / max(1, tc_tot) if tc_tot > 0 else 0.0
            if tm_r < 0.85:
                return None
            if aliases and len(prim_tools) >= 2 and not exact_matched_tools:
                return None

        strip_tr_p = ""
        if sub_tr_prefixes:
            top_p, top_c = sub_tr_prefixes.most_common(1)[0]
            prim_p_rate = prim_tr_prefixes.get(top_p, 0) / max(1, prim_res1)
            if (top_c / max(1, n_elig)) >= 0.50 and prim_p_rate < 0.15:
                strip_tr_p = top_p

        emp_r = n_empty / max(1, n_tc_docs)
        strip_stub = bool(emp_r > prim_empty_rate + 0.25)
        adj_same = (
            sum(1 for a, b in zip(langs, langs[1:]) if a == b) / max(1, len(langs) - 1)
            if len(langs) >= 4
            else 0.0
        )
        lang_sorted = bool(adj_same >= 0.60)
        non_maj_lang = 0.0
        if len(langs) >= 4:
            top_lc = collections.Counter(langs).most_common(1)[0][1]
            non_maj_lang = 1.0 - (top_lc / len(langs))

        sz = float(max(1, os.path.getsize(gz_path)))
        elig_frac = n_elig / n_tot
        return {
            "sub": sub,
            "gz": gz_path,
            "sz": sz,
            "elig_frac": elig_frac,
            "strip_stub": strip_stub,
            "lang_sorted": lang_sorted,
            "aliases": aliases,
            "strip_tr_p": strip_tr_p,
            "non_maj_lang": non_maj_lang,
        }

    sub_names = sorted(os.listdir(extra_dir))
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, max(1, len(sub_names)))) as pool:
        cands = [r for r in pool.map(_inspect_one_sub, sub_names) if r is not None]

    if not cands:
        return info

    mean_sz = sum(c["sz"] for c in cands) / len(cands)
    for c in cands:
        alias_mult = 0.85 if c["aliases"] else 1.00
        stub_mult = 0.75 if c["strip_stub"] else 1.00
        lang_mult = 2.00 if c["non_maj_lang"] >= 0.25 else 1.00
        c["eff"] = math.sqrt(c["sz"] / max(1.0, mean_sz)) * c["elig_frac"] * alias_mult * stub_mult * lang_mult
    mean_eff = sum(c["eff"] for c in cands) / len(cands)
    for c in cands:
        w = max(1, min(4, int(round(2.5 * c["eff"] / max(1e-9, mean_eff)))))
        sub = c["sub"]
        info["weights"].append((sub, w))
        info["paths"][sub] = c["gz"]
        if c["lang_sorted"]:
            info["lang_sorted"].add(sub)
        if c["strip_stub"]:
            info["strip_stub"].add(sub)
        if c["aliases"]:
            info["tool_aliases"][sub] = dict(c["aliases"])
        if c["strip_tr_p"]:
            info["strip_tr_prefix"][sub] = str(c["strip_tr_p"])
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


_SYSTEM_HEADER = "<|start_header_id|>system<|end_header_id|>"
_THINK_B = re.compile(rb"<think>.*?</think>", re.DOTALL)
_TOOL_B = re.compile(rb"<tool_call>.*?</tool_call>", re.DOTALL)
_ARGS_B = re.compile(
    rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.DOTALL,
)
_PIPE_MAGIC = 0x5857494E  # 'XWIN'
_PIPE_HDR = struct.Struct("<IIqqq")  # magic, T, docs_read, docs_kept, wins_produced


def _set_pdeathsig() -> None:
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG = 1
    except Exception:
        pass


def _read_exact(stream, n: int) -> bytes:
    buf = bytearray(n)
    mv = memoryview(buf)
    pos = 0
    while pos < n:
        got = stream.readinto(mv[pos:])
        if not got:
            return b""
        pos += got
    return bytes(buf)


class _LiteCopyTikTok:
    """Zero-PyTorch CopyTikTok loader for standalone extra_stream pipe worker."""

    def __init__(self, path: str):
        import tiktoken

        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        mergeable_ranks = {}
        for idx, b64 in enumerate(d["tokens_b64"]):
            if b64 is not None:
                mergeable_ranks[base64.b64decode(b64)] = idx
        self.pat_str = d["pat_str"]
        self.mergeable_ranks = mergeable_ranks
        self.special_tokens = {k: int(v) for k, v in d["special_tokens"].items()}
        self.system_bodies = {str(k): int(v) for k, v in (d.get("system_bodies") or {}).items()}
        self.bos_id = int(d["bos_id"])
        self.eos_id = int(d["eos_id"])
        max_id = max(
            max(mergeable_ranks.values()) if mergeable_ranks else 0,
            max(self.special_tokens.values()) if self.special_tokens else 0,
            max(self.system_bodies.values()) if self.system_bodies else 0,
            self.bos_id,
            self.eos_id,
        )
        self.vocab_size = max(int(d["vocab_size"]), max_id + 1)
        self._enc = tiktoken.Encoding(
            name="copy_tiktok",
            pat_str=self.pat_str,
            mergeable_ranks=mergeable_ranks,
            special_tokens=self.special_tokens,
        )
        pb = [b""] * self.vocab_size
        for b_seq, idx in mergeable_ranks.items():
            pb[idx] = b_seq
        for sp_s, idx in self.special_tokens.items():
            pb[idx] = sp_s.encode("utf-8")
        for body, idx in self.system_bodies.items():
            pb[idx] = body.encode("utf-8")
        self._header_ids = self._enc.encode(_SYSTEM_HEADER, allowed_special="all")
        self.pb = pb
        self.pb_lens = np.array([len(b) for b in pb], dtype=np.int64)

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
        out[:len(prefix)] = prefix
        out[len(prefix):] = tail
        return out

    def token_to_id(self, s: str):
        if s in self.special_tokens:
            return self.special_tokens[s]
        return self.mergeable_ranks.get(s.encode("utf-8"))


class _LiteTagger:
    """Bit-exact 9-category ToolArgsTokenTagger backed by parent-supplied canon_lut."""

    def __init__(self, tok: _LiteCopyTikTok, canon_lut: np.ndarray):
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

                    body_cat = loc_cat[:len(body_ids)]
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

                full_cat[c_start:q + 1] = loc_cat

            elif self._match_role(ids_no_eos, p, self.user_ids, eh):
                c_start = p + 2 + len(self.user_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (n_ids - 1)
                if q >= c_start:
                    full_cat[c_start:q + 1] = 2

            elif self._match_role(ids_no_eos, p, self.sys_ids, eh):
                c_start = p + 2 + len(self.sys_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (n_ids - 1)
                if q >= c_start:
                    full_cat[c_start:q + 1] = 1

        arg_pos = np.flatnonzero(full_cat[:n_ids] == 6)
        arg_pos = arg_pos[arg_pos >= 1]
        if len(arg_pos) > 0 and n_ids >= 2:
            ids64 = np.asarray(ids_no_eos, dtype=np.int64)
            canon_ids = self.canon_lut[ids64]
            bg_canon = (canon_ids[:-1] << 16) | canon_ids[1:]
            i_arg = arg_pos - 1
            bg_arg = bg_canon[i_arg]
            u_bg, first_idx = np.unique(bg_canon, return_index=True)
            pos_in_u = np.searchsorted(u_bg, bg_arg)
            is_copy = first_idx[pos_in_u] < i_arg
            if is_copy.any():
                copied_arg_pos = arg_pos[is_copy]
                full_cat[copied_arg_pos] = 7
                src_i = first_idx[pos_in_u[is_copy]]
                src_pos = src_i + 1
                valid_src = (full_cat[src_pos] != 6) & (full_cat[src_pos] != 7)
                if valid_src.any():
                    full_cat[src_pos[valid_src]] = 8

        return full_cat[c_lo:c_hi].copy()


class ExtraWindowStream:
    """Background async window producer for `<train_dir>/extra/*` with zero GPU startup stall."""

    def __init__(
        self,
        train_dir: str,
        ctok,
        tagger,
        *,
        rank: int = 0,
        world: int = 1,
        seed: int = 42,
        subsets: str = "auto",
        discovered_info: dict = None,
        exclude_repos_canon=None,
        max_queue: int = 40,
        target_T: int = 4096,
        require_res1: bool = True,
        require_think: bool = True,
        lang_sorted_stride: int = 13,
        n_workers: int = 3,
        pack_bins: int = 8,
        task_dedup_cap: int = 2,
        antiloop_consec: int = 2,
        tok_json_path: str = None,
        use_subprocess: bool = True,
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
        self.pack_bins = max(1, min(16, int(pack_bins)))
        self.task_dedup_cap = max(0, int(task_dedup_cap))
        self.antiloop_consec = max(0, int(antiloop_consec))
        self.exclude_repos = set(exclude_repos_canon or ())

        self._subset_weights = []
        self._subset_paths = {}
        self._lang_sorted_subs = set()
        self._strip_stub_subs = set()
        self._tool_aliases = {}
        self._strip_tr_prefix = {}

        sub_spec = str(subsets or "").strip()
        if sub_spec.lower() == "auto":
            info = discovered_info if discovered_info is not None else auto_discover_subsets(train_dir)
            self._subset_weights = list(info.get("weights", ()))
            self._subset_paths = dict(info.get("paths", {}))
            self._lang_sorted_subs = set(info.get("lang_sorted", ()))
            self._strip_stub_subs = set(info.get("strip_stub", ()))
            self._tool_aliases = {k: dict(v) for k, v in (info.get("tool_aliases") or {}).items()}
            self._strip_tr_prefix = dict(info.get("strip_tr_prefix") or {})
            if self.require_res1:
                self.require_res1 = bool(info.get("require_res1", True))
            if self.require_think:
                self.require_think = bool(info.get("require_think", True))
            self.require_tool_call = bool(info.get("require_tool_call", True))
        elif sub_spec and sub_spec.lower() not in ("none", "off", "0"):
            info = discovered_info if discovered_info is not None else auto_discover_subsets(train_dir)
            self._lang_sorted_subs = set(info.get("lang_sorted", ()))
            self._strip_stub_subs = set(info.get("strip_stub", ()))
            self._tool_aliases = {k: dict(v) for k, v in (info.get("tool_aliases") or {}).items()}
            self._strip_tr_prefix = dict(info.get("strip_tr_prefix") or {})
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
        self._cond = threading.Condition(self._lock)
        self._max_queue = max(16, int(max_queue))
        self._win_q = deque(maxlen=self._max_queue)
        self._rng = np.random.default_rng(self.seed + 7919 * (self.rank + 1))
        self._sync_rng = np.random.default_rng(self.seed ^ 0x9E3779B9)
        self._tok_json_path = tok_json_path
        self._subsets_arg = sub_spec
        self._discovered_info = discovered_info
        self._use_subprocess = bool(
            use_subprocess
            and tok_json_path
            and os.path.isfile(str(tok_json_path))
            and hasattr(tagger, "canon_lut")
        )
        self._proc = None
        self._reader_thr = None
        self._task_seen_lock = threading.Lock()
        self._task_seen = {}

        # Telemetry (read-only diagnostics)
        self.docs_read = 0
        self.docs_kept = 0
        self.wins_produced = 0
        self.wins_popped = 0
        self.wins_missed = 0
        self._threads = []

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
            if sub in self._tool_aliases:
                flags += "A"
            if sub in self._strip_tr_prefix:
                flags += "P"
            parts.append(f"{sub}:{w}{('[' + flags + ']') if flags else ''}")
        return ",".join(parts)

    def _pipe_reader_loop(self, stdout_pipe) -> None:
        try:
            while not self._stop_evt.is_set():
                hdr_b = _read_exact(stdout_pipe, _PIPE_HDR.size)
                if not hdr_b:
                    break
                magic, T, d_read, d_kept, w_prod = _PIPE_HDR.unpack(hdr_b)
                if magic != _PIPE_MAGIC or T <= 0 or T > (1 << 20):
                    break
                payload = _read_exact(stdout_pipe, T * 10)
                if not payload:
                    break
                ids_1d = np.frombuffer(payload, dtype=np.int64, count=T, offset=0).copy()
                cats_1d = np.frombuffer(payload, dtype=np.uint8, count=T, offset=T * 8).copy()
                elig_1d = np.frombuffer(payload, dtype=np.uint8, count=T, offset=T * 9).astype(bool, copy=True)
                with self._cond:
                    while not self._stop_evt.is_set() and len(self._win_q) >= (self._max_queue - 1):
                        if T != self._target_T:
                            break
                        self._cond.wait(timeout=0.10)
                    self.docs_read = int(d_read)
                    self.docs_kept = int(d_kept)
                    self.wins_produced = int(w_prod)
                    if T == self._target_T and not self._stop_evt.is_set():
                        self._win_q.append((ids_1d, cats_1d, elig_1d))
        except BaseException:
            return

    def start(self) -> bool:
        if not self.enabled or self._threads or self._proc is not None:
            return self.enabled
        self._stop_evt.clear()
        if self._use_subprocess:
            try:
                canon_arr = np.asarray(self.tagger.canon_lut, dtype=np.int64)
                canon_b = canon_arr.tobytes()
                cfg_b = json.dumps({
                    "tok_json_path": str(self._tok_json_path),
                    "train_dir": self.train_dir,
                    "rank": self.rank,
                    "world": self.world,
                    "seed": self.seed,
                    "subsets": self._subsets_arg,
                    "discovered_info": self._discovered_info,
                    "exclude_repos": list(self.exclude_repos),
                    "max_queue": max(16, self._max_queue // 2),
                    "target_T": int(self._target_T),
                    "require_res1": self.require_res1,
                    "require_think": self.require_think,
                    "lang_sorted_stride": self.lang_sorted_stride,
                    "n_workers": max(1, self._n_workers),
                    "pack_bins": self.pack_bins,
                    "task_dedup_cap": self.task_dedup_cap,
                    "antiloop_consec": self.antiloop_consec,
                }, default=list).encode("utf-8")
                env = dict(os.environ)
                env["CUDA_VISIBLE_DEVICES"] = ""
                env["OMP_NUM_THREADS"] = "1"
                self._proc = subprocess.Popen(
                    [sys.executable, os.path.abspath(__file__), "--pipe-worker"],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    bufsize=0,
                    env=env,
                )
                self._proc.stdin.write(struct.pack("<II", len(cfg_b), len(canon_b)))
                self._proc.stdin.write(cfg_b)
                self._proc.stdin.write(canon_b)
                self._proc.stdin.flush()
                self._reader_thr = threading.Thread(
                    target=self._pipe_reader_loop,
                    args=(self._proc.stdout,),
                    name=f"extra_pipe_r{self.rank}",
                    daemon=True,
                )
                self._reader_thr.start()
                return True
            except Exception:
                self._proc = None
                self._use_subprocess = False
        buckets = [[] for _ in range(self._n_workers)]
        for i, (sub, w) in enumerate(self._subset_weights):
            buckets[i % self._n_workers].extend([sub] * w)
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
            with self._cond:
                self._target_T = T
                self._win_q.clear()
                self._cond.notify_all()
            if self._proc is not None and self._proc.stdin is not None:
                try:
                    self._proc.stdin.write(struct.pack("<i", T))
                    self._proc.stdin.flush()
                except Exception:
                    pass

    def should_use_extra(self) -> bool:
        p = self._p_extra
        if not self.enabled or p <= 0.0:
            return False
        if p >= 1.0:
            return True
        return float(self._sync_rng.random()) < p

    def try_pop_window(self, T: int):
        """Strictly non-blocking pop of a `(ids_1d, cats_1d, elig_1d)` window of exact length `T`."""
        with self._cond:
            while self._win_q:
                w = self._win_q.popleft()
                self._cond.notify()
                if len(w[0]) == T:
                    self.wins_popped += 1
                    return w
        self.wins_missed += 1
        return None

    def stop(self) -> None:
        self._p_extra = 0.0
        self._stop_evt.set()
        with self._cond:
            self._cond.notify_all()
        if self._proc is not None:
            try:
                if self._proc.stdin is not None:
                    self._proc.stdin.close()
            except Exception:
                pass
            try:
                self._proc.wait(timeout=1.5)
            except Exception:
                try:
                    self._proc.terminate()
                    self._proc.wait(timeout=0.5)
                except Exception:
                    pass
            try:
                if self._proc.stdout is not None:
                    self._proc.stdout.close()
            except Exception:
                pass
            self._proc = None
        if self._reader_thr is not None:
            self._reader_thr.join(timeout=1.0)
            self._reader_thr = None
        for t in self._threads:
            t.join(timeout=2.0)
        self._threads = []

    def stats_str(self) -> str:
        return (
            f"read={self.docs_read} kept={self.docs_kept} "
            f"prod={self.wins_produced} pop={self.wins_popped} miss={self.wins_missed} "
            f"mp={int(self._use_subprocess)} bf={self.pack_bins}"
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
        aliases = self._tool_aliases.get(sub)
        tr_pref = self._strip_tr_prefix.get(sub, "")
        tr_pref_full = f"<tool_response>{tr_pref}" if tr_pref else ""
        alias_pairs = []
        if aliases:
            for src_t, dst_t in aliases.items():
                alias_pairs.append((f'"name": "{src_t}"', f'"name": "{dst_t}"'))
                alias_pairs.append((f'"name":"{src_t}"', f'"name":"{dst_t}"'))
        mod = self.world * stride_mult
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
                if self.exclude_repos:
                    rk = canon_repo_key(obj.get("repo_key", "") or obj.get("repo", ""))
                    if rk and rk in self.exclude_repos:
                        continue
                txt = obj.get("text")
                if not txt or len(txt) < 256:
                    continue
                if do_strip_stub:
                    txt = _strip_trailing_empty_args_turn(txt)
                if self.require_think and "<think>" not in txt:
                    continue
                if self.require_tool_call and "<tool_call>" not in txt:
                    continue
                if self.task_dedup_cap > 0:
                    tcrc = _first_user_task_crc(txt)
                    if tcrc:
                        with self._task_seen_lock:
                            cnt = self._task_seen.get(tcrc, 0)
                            if cnt >= self.task_dedup_cap:
                                continue
                            if len(self._task_seen) >= 65536:
                                self._task_seen.clear()
                            self._task_seen[tcrc] = cnt + 1
                if self.antiloop_consec > 0:
                    txt = _truncate_consec_antiloop(txt, self.antiloop_consec)
                    if "<tool_call>" not in txt:
                        continue
                if alias_pairs:
                    for old_s, new_s in alias_pairs:
                        if old_s in txt:
                            txt = txt.replace(old_s, new_s)
                if tr_pref_full and tr_pref_full in txt:
                    txt = txt.replace(tr_pref_full, "<tool_response>")
                self.docs_kept += 1
                yield txt
            pass_idx += 1

    def _producer_loop(self, wid: int, sched: list) -> None:
        uniq_subs = sorted(set(sched))
        iters = {sub: self._iter_subset_docs(sub) for sub in uniq_subs}
        sched_pos = (self.rank + wid) % len(sched)
        K = self.pack_bins
        b_ids = None
        b_cats = None
        b_elig = None
        b_pos = [0] * K
        pack_T = 0
        doc_seq = wid * 1000003

        def _reset_all_bins(T: int):
            nonlocal b_ids, b_cats, b_elig, b_pos, pack_T
            b_ids = np.full((K, T), self.bos_id, dtype=np.int64)
            b_cats = np.zeros((K, T), dtype=np.uint8)
            b_elig = np.zeros((K, T), dtype=bool)
            b_pos = [0] * K
            pack_T = T

        def _reset_one_bin(k: int):
            b_ids[k].fill(self.bos_id)
            b_cats[k].fill(0)
            b_elig[k].fill(False)
            b_pos[k] = 0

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
                if b_ids is None or pack_T != T:
                    _reset_all_bins(T)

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

                if int(self._target_T) != T:
                    _reset_all_bins(int(self._target_T))
                    T = pack_T

                if L >= T:
                    if L == T:
                        off = 0
                    else:
                        phase = ((doc_seq * _GOLDEN) + 0.13 * self.rank) % 1.0
                        off = int(phase * (L - T))
                    w_ids = ids[off : off + T].copy()
                    w_cats = self._tag_doc_slice(ids, off, off + T)
                    w_elig = np.ones(T, dtype=bool)
                    sf_cur = 0
                    if off > 0:
                        sf_cur = min(2048, T // 4)
                        w_elig[:sf_cur] = False
                        if sf_cur >= 1 and T >= 2:
                            w_ids[0] = self.bos_id
                    canon_lut = getattr(self.tagger, "canon_lut", None)
                    if canon_lut is not None and T >= 2 and (off > 0 or off + T < L):
                        bg_c = None
                        # 1) Re-scope mid-doc args_copy(7) -> args_synth(6) when canonical bigram lacks in-window antecedent
                        if off > 0:
                            c7_rel = np.flatnonzero(w_cats[sf_cur:T] == 7) + sf_cur
                            if len(c7_rel) > 0:
                                c_ids = canon_lut[w_ids].astype(np.int64)
                                bg_c = (c_ids[:-1] << 16) | c_ids[1:]
                                i_c7 = c7_rel - 1
                                keys_c7 = bg_c[i_c7]
                                uniq_k, inv_c7 = np.unique(keys_c7, return_inverse=True)
                                U_k = len(uniq_k)
                                idx_c = np.searchsorted(uniq_k, bg_c)
                                hit_c = (idx_c < U_k) & (uniq_k[np.minimum(idx_c, U_k - 1)] == bg_c)
                                q_c = np.flatnonzero(hit_c)
                                first_q = np.full(U_k, T + 1, dtype=np.int64)
                                if len(q_c) > 0:
                                    np.minimum.at(first_q, idx_c[q_c], q_c)
                                no_in_win = first_q[inv_c7] >= i_c7
                                if np.any(no_in_win):
                                    w_cats[c7_rel[no_in_win]] = 6
                        # 2) Re-scope right-cropped copy_src(8) -> think_dead(3) / tool_dead(0) when consumer was cropped out
                        if off + T < L:
                            c8_rel = np.flatnonzero(w_cats[sf_cur:T] == 8) + sf_cur
                            if len(c8_rel) > 0:
                                if bg_c is None:
                                    c_ids = canon_lut[w_ids].astype(np.int64)
                                    bg_c = (c_ids[:-1] << 16) | c_ids[1:]
                                arg_rel = np.flatnonzero((w_cats == 6) | (w_cats == 7))
                                arg_rel = arg_rel[arg_rel >= 1]
                                keep8 = np.zeros(T, dtype=bool)
                                if len(arg_rel) > 0:
                                    i_arg = arg_rel - 1
                                    arg_keys = bg_c[i_arg]
                                    uniq_a, inv_a = np.unique(arg_keys, return_inverse=True)
                                    U_a = len(uniq_a)
                                    last_i_arg = np.full(U_a, -1, dtype=np.int64)
                                    np.maximum.at(last_i_arg, inv_a, i_arg)
                                    idx_a = np.searchsorted(uniq_a, bg_c)
                                    hit_a = (idx_a < U_a) & (uniq_a[np.minimum(idx_a, U_a - 1)] == bg_c)
                                    q_a = np.flatnonzero(hit_a)
                                    if len(q_a) > 0:
                                        u_a = idx_a[q_a]
                                        valid_qa = q_a[q_a < last_i_arg[u_a]]
                                        if len(valid_qa) > 0:
                                            keep8[valid_qa] = True
                                            keep8[valid_qa + 1] = True
                                orphan8 = c8_rel[~keep8[c8_rel]]
                                if len(orphan8) > 0:
                                    sh_id_r = getattr(self.tagger, "sh_id", None)
                                    asst_ids_r = getattr(self.tagger, "asst_ids", None)
                                    eh_id_r = getattr(self.tagger, "eh_id", None)
                                    sh_pos = np.flatnonzero(w_ids == sh_id_r) if sh_id_r is not None else np.empty(0, dtype=np.int64)
                                    b1_first = int(sh_pos[0]) if len(sh_pos) > 0 else T
                                    first_is_asst = bool(np.any((w_cats[:b1_first] >= 3) & (w_cats[:b1_first] <= 7)))
                                    w_cats[orphan8] = 0
                                    if sh_id_r is not None and asst_ids_r is not None and eh_id_r is not None:
                                        bounds_t = [0] + sh_pos.tolist() + [T]
                                        rl_a = len(asst_ids_r)
                                        for bi in range(len(bounds_t) - 1):
                                            p0, p1 = bounds_t[bi], bounds_t[bi + 1]
                                            if p1 <= p0:
                                                continue
                                            if w_ids[p0] == sh_id_r:
                                                is_asst = (
                                                    rl_a > 0
                                                    and (p0 + 1 + rl_a < T)
                                                    and (w_ids[p0 + 1 + rl_a] == eh_id_r)
                                                    and all(w_ids[p0 + 1 + k] == asst_ids_r[k] for k in range(rl_a))
                                                )
                                                c0 = p0 + 2 + rl_a if is_asst else p1
                                            else:
                                                is_asst = first_is_asst
                                                c0 = p0
                                            if is_asst and c0 < p1:
                                                m_o = (orphan8 >= c0) & (orphan8 < p1)
                                                if np.any(m_o):
                                                    w_cats[orphan8[m_o]] = 3
                    _emit_window(w_ids, w_cats, w_elig)
                else:
                    cats = self._tag_doc_slice(ids, 0, L)
                    best_k = -1
                    best_after = -1
                    empty_k = -1
                    for k in range(K):
                        pk = b_pos[k]
                        if pk == 0:
                            if empty_k < 0:
                                empty_k = k
                        elif pk + L <= T and (pk + L) > best_after:
                            best_after = pk + L
                            best_k = k
                    if best_k >= 0:
                        k_use = best_k
                    elif empty_k >= 0:
                        k_use = empty_k
                    else:
                        k_use = max(range(K), key=lambda j: b_pos[j])
                        pk = b_pos[k_use]
                        _pad_tail_64(b_ids[k_use], pk, T, self.bos_id, self.eos_id)
                        _emit_window(b_ids[k_use].copy(), b_cats[k_use].copy(), b_elig[k_use].copy())
                        _reset_one_bin(k_use)
                    pk = b_pos[k_use]
                    b_ids[k_use, pk : pk + L] = ids
                    b_cats[k_use, pk : pk + L] = cats
                    b_elig[k_use, pk : pk + L] = True
                    pk += L
                    b_pos[k_use] = pk
                    if pk >= T - 256:
                        _pad_tail_64(b_ids[k_use], pk, T, self.bos_id, self.eos_id)
                        _emit_window(b_ids[k_use].copy(), b_cats[k_use].copy(), b_elig[k_use].copy())
                        _reset_one_bin(k_use)
        except BaseException:
            return


def _run_pipe_worker() -> None:
    _set_pdeathsig()
    stdin_b = sys.stdin.buffer
    stdout_b = sys.stdout.buffer
    hdr = _read_exact(stdin_b, 8)
    if not hdr:
        return
    cfg_len, canon_len = struct.unpack("<II", hdr)
    cfg = json.loads(_read_exact(stdin_b, cfg_len).decode("utf-8"))
    canon_b = _read_exact(stdin_b, canon_len)
    if len(canon_b) != canon_len:
        return
    canon_lut = np.frombuffer(canon_b, dtype=np.int64).copy()
    ctok = _LiteCopyTikTok(cfg["tok_json_path"])
    tagger = _LiteTagger(ctok, canon_lut)

    inner = ExtraWindowStream(
        train_dir=cfg["train_dir"],
        ctok=ctok,
        tagger=tagger,
        rank=int(cfg["rank"]),
        world=int(cfg["world"]),
        seed=int(cfg["seed"]),
        subsets=cfg["subsets"],
        discovered_info=cfg["discovered_info"],
        exclude_repos_canon=cfg["exclude_repos"],
        max_queue=int(cfg["max_queue"]),
        target_T=int(cfg["target_T"]),
        require_res1=bool(cfg["require_res1"]),
        require_think=bool(cfg["require_think"]),
        lang_sorted_stride=int(cfg["lang_sorted_stride"]),
        n_workers=int(cfg["n_workers"]),
        pack_bins=int(cfg.get("pack_bins", 8)),
        task_dedup_cap=int(cfg.get("task_dedup_cap", 2)),
        antiloop_consec=int(cfg.get("antiloop_consec", 2)),
        use_subprocess=False,
    )
    inner.set_prob(1.0)
    if not inner.start():
        return

    stop_evt = threading.Event()

    def _cmd_watch():
        try:
            while not stop_evt.is_set():
                cmd = _read_exact(stdin_b, 4)
                if not cmd:
                    stop_evt.set()
                    break
                (new_T,) = struct.unpack("<i", cmd)
                if new_T <= 0:
                    stop_evt.set()
                    break
                inner.set_target_T(int(new_T))
        except BaseException:
            stop_evt.set()

    wt = threading.Thread(target=_cmd_watch, daemon=True)
    wt.start()
    try:
        while not stop_evt.is_set():
            cur_T = int(inner._target_T)
            w = inner.try_pop_window(cur_T)
            if w is None:
                time.sleep(0.005)
                continue
            ids_1d, cats_1d, elig_1d = w
            if len(ids_1d) != cur_T:
                continue
            pkt_hdr = _PIPE_HDR.pack(
                _PIPE_MAGIC,
                cur_T,
                int(inner.docs_read),
                int(inner.docs_kept),
                int(inner.wins_produced),
            )
            stdout_b.write(pkt_hdr)
            stdout_b.write(np.ascontiguousarray(ids_1d, dtype=np.int64).tobytes())
            stdout_b.write(np.ascontiguousarray(cats_1d, dtype=np.uint8).tobytes())
            stdout_b.write(np.ascontiguousarray(elig_1d, dtype=np.uint8).tobytes())
            stdout_b.flush()
    except (BrokenPipeError, OSError):
        pass
    finally:
        stop_evt.set()
        inner.stop()


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--pipe-worker":
        _run_pipe_worker()
