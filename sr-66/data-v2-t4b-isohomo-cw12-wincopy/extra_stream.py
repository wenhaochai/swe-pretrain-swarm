"""Off-critical-path subprocess-IPC `/data/train/extra/` streaming with dataset-agnostic runtime schema transduction.

Key properties:
  1. Zero-GIL torch-free subprocess workers (`--worker` entrypoint using only stdlib + numpy + tiktoken + pyarrow,
     with `CUDA_VISIBLE_DEVICES=""` and `OMP_NUM_THREADS=1`): gzip decompression, JSON parsing, transduction,
     BPE tokenization, and 9-category tagging run completely outside the training process GIL.
  2. Automatic kernel pipe backpressure over framed binary `stdout` pipes + live `stdin` control channel
     (`T <seq_len>` / `STOP`), staying in the parent's process group with `stop()` + `atexit` clean teardown.
  3. Dataset-agnostic runtime discovery (`auto_discover_subsets`): inspects primary `<train_dir>/sessions.jsonl.gz`
     tool names, unique argument-key signatures, `<tool_response>` ALL-CAPS header rate, and terminal empty-arg
     stub rate; selects both native subsets and multi-tool subsets whose non-primary tools uniquely alias a primary
     tool by exact argument-key signature (with zero hardcoded subset/tool/language/header names).
  4. Exact `_pad_tail_2048` varlen padding (preserving `bos_id` fill with one `eos_id` separator every 2,048 tokens)
     and optional CopySafe half-warmup `cat==6` unmasking on strided long-session windows.
"""
import atexit
import base64
import collections
from concurrent.futures import ThreadPoolExecutor
import gzip
import io
import json
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np

try:
    import pyarrow as _pa
    _HAS_PA = True
except Exception:
    _pa = None
    _HAS_PA = False

_CANON_REPO_RE = re.compile(r"[/]+|__")
_TC_BLOCK_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_TR_HDR_RE = re.compile(r"<tool_response>\n?([A-Z][A-Z0-9_]{2,20}:\n)")
_TR_ALL_RE = re.compile(r"<tool_response>")
_EMPTY_ARGS_TC_RE = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"[^"]+"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>',
    re.DOTALL,
)
_ASST_TURN_OPEN_RE = re.compile(r"<\|start_header_id\|>assistant<\|end_header_id\|>")
_THINK_B = re.compile(rb"<think>.*?</think>", re.DOTALL)
_TOOL_B = re.compile(rb"<tool_call>.*?</tool_call>", re.DOTALL)
_ARGS_B = re.compile(
    rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.DOTALL,
)
_RE_GUTTER_BYTES = re.compile(rb"^(?:[\r\n]+ *)?[0-9]{1,6}\t$")

_SYSTEM_HEADER = "<|start_header_id|>system<|end_header_id|>"
_PAD_STRIDE = 64
_FRAME_MAGIC = 0x58574E31  # "XWN1"
_HDR_STRUCT = struct.Struct("<IIQQ")  # magic, T, docs_read, docs_kept


def canon_repo_key(s: str) -> str:
    if not s:
        return ""
    return _CANON_REPO_RE.sub("_", str(s).strip().lower()).strip("_")


def _fast_accept_raw_line(raw: bytes, require_res1: bool, require_think: bool, require_tool_call: bool) -> bool:
    if require_res1:
        if (b'"resolved": 1' not in raw) and (b'"resolved":1' not in raw) and (b'"resolved": true' not in raw) and (b'"resolved":true' not in raw):
            return False
    if require_think and (b"<think>" not in raw):
        return False
    if require_tool_call and (b"<tool_call>" not in raw):
        return False
    return True


def _pad_tail_2048(ids: np.ndarray, pos: int, T: int, eos_id: int) -> None:
    """64-token tile-aligned <eos> tail padding: 0.0 gradient diff, 0 far-field padding gathers."""
    if pos < T:
        if pos > 0 and ids[pos - 1] != eos_id:
            ids[pos] = eos_id
            pos += 1
        if pos < T:
            first_end = ((pos // 64) + 1) * 64 - 1
            if first_end < T:
                ids[first_end:T:64] = eos_id
            ids[T - 1] = eos_id


def _open_gz_lines(path: str):
    """Yield raw line bytes from a `.jsonl.gz` file using pyarrow C++ zlib when available."""
    if _HAS_PA:
        try:
            with _pa.input_stream(path, compression="gzip") as raw:
                buf = io.BufferedReader(raw, buffer_size=4 * 1024 * 1024)
                while True:
                    ln = buf.readline()
                    if not ln:
                        break
                    yield ln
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


def _compile_transducer(tool_aliases: dict, tr_hdr_strip: str):
    alias_res = []
    for src_name, dst_name in sorted((tool_aliases or {}).items()):
        pat = re.compile(
            r'(<tool_call>\s*\{\s*"name"\s*:\s*")' + re.escape(src_name) + r'("\s*,\s*"arguments"\s*:)'
        )
        repl = r"\g<1>" + dst_name.replace("\\", "\\\\") + r"\g<2>"
        alias_res.append((pat, repl))
    hdr_re = None
    if tr_hdr_strip:
        hdr_re = re.compile(r"(<tool_response>\n?)" + re.escape(tr_hdr_strip))
    return alias_res, hdr_re


def _apply_transducer(txt: str, strip_stub: bool, alias_res: list, hdr_re) -> str:
    if strip_stub:
        txt = _strip_trailing_empty_args_turn(txt)
    for pat, repl in alias_res:
        txt = pat.sub(repl, txt)
    if hdr_re is not None:
        txt = hdr_re.sub(r"\1", txt)
    return txt


def _probe_schema_file(gz_path: str, max_kept: int, require_res1: bool) -> dict:
    tools = {}
    tool_key_sigs = {}
    tr_total = 0
    tr_hdrs = {}
    n_tot = n_res1 = n_think = n_tc = n_empty_tail = 0
    langs = {}
    max_scan = max_kept * 3 if require_res1 else max_kept
    for line in _open_gz_lines(gz_path):
        n_tot += 1
        if require_res1 and not _fast_accept_raw_line(line, True, False, False):
            if n_tot >= max_scan:
                break
            continue
        try:
            obj = json.loads(line)
        except Exception:
            if n_tot >= max_scan:
                break
            continue
        if not isinstance(obj, dict):
            if n_tot >= max_scan:
                break
            continue
        res = obj.get("resolved")
        is_r1 = res in (1, True)
        if is_r1:
            n_res1 += 1
        if require_res1 and not is_r1:
            if n_tot >= max_scan:
                break
            continue
        lang = str(obj.get("language", "") or "").strip().lower()
        if lang:
            langs[lang] = langs.get(lang, 0) + 1
        txt = obj.get("text") or ""
        if "<think>" in txt:
            n_think += 1
        if "<tool_call>" in txt:
            n_tc += 1
        t_clean = _strip_trailing_empty_args_turn(txt)
        if len(t_clean) < len(txt):
            n_empty_tail += 1
        for m in _TC_BLOCK_RE.finditer(t_clean):
            try:
                tc = json.loads(m.group(1))
            except Exception:
                continue
            if not isinstance(tc, dict):
                continue
            nm = str(tc.get("name") or "")
            args = tc.get("arguments")
            if not nm:
                continue
            tools[nm] = tools.get(nm, 0) + 1
            if isinstance(args, dict) and len(args) > 0:
                sig = tuple(sorted(str(k) for k in args.keys()))
                d = tool_key_sigs.setdefault(nm, {})
                d[sig] = d.get(sig, 0) + 1
        tr_total += len(_TR_ALL_RE.findall(t_clean))
        for m in _TR_HDR_RE.finditer(t_clean):
            h = m.group(1)
            tr_hdrs[h] = tr_hdrs.get(h, 0) + 1
        if (n_res1 if require_res1 else n_tot) >= max_kept:
            break
    denom = max(1, n_res1 if require_res1 else n_tot)
    top_hdr, top_hdr_cnt = ("", 0)
    if tr_hdrs:
        top_hdr, top_hdr_cnt = max(tr_hdrs.items(), key=lambda kv: kv[1])
    return {
        "n_tot": n_tot,
        "n_res1": n_res1,
        "denom": denom,
        "think_rate": n_think / float(denom),
        "tc_rate": n_tc / float(denom),
        "empty_rate": n_empty_tail / float(denom),
        "tools": tools,
        "tool_key_sigs": tool_key_sigs,
        "tr_total": tr_total,
        "top_hdr": top_hdr,
        "top_hdr_rate": top_hdr_cnt / float(max(1, tr_total)),
        "langs": langs,
    }


def auto_discover_subsets(
    train_dir: str,
    *,
    primary_sample_lines: int = 24,
    subset_sample_lines: int = 16,
    native_only: bool = True,
) -> dict:
    """Dataset-agnostic runtime discovery + schema transduction over `<train_dir>/extra/*`.

    Selects both native primary-schema subsets (`direct_match >= 0.80`) and multi-tool schema-transducible
    subsets (`direct_match >= 0.15` and `aliased_match >= 0.80`, where every aliased tool maps >=80% of its
    non-empty argument-key signatures uniquely to an absent primary tool). Also automatically detects and
    strips constant ALL-CAPS `<tool_response>` header lines absent from primary.
    """
    extra_dir = os.path.join(train_dir, "extra")
    if not os.path.isdir(extra_dir):
        return {
            "spec": "",
            "paths": {},
            "strip_stub": {},
            "tool_aliases": {},
            "strip_tr_prefix": {},
            "primary_tools": [],
            "kept": [],
            "rejected": [],
        }

    prim_gz = os.path.join(train_dir, "sessions.jsonl.gz")
    if os.path.isfile(prim_gz):
        prim = _probe_schema_file(prim_gz, max_kept=primary_sample_lines, require_res1=False)
    else:
        prim = {
            "n_tot": 0, "n_res1": 0, "denom": 1, "think_rate": 0.0, "tc_rate": 0.0,
            "empty_rate": 0.0, "tools": {}, "tool_key_sigs": {}, "tr_total": 0,
            "top_hdr": "", "top_hdr_rate": 0.0, "langs": {},
        }

    prim_tools = set(prim["tools"].keys())
    prim_think_rate = prim["think_rate"]
    prim_empty_rate = prim["empty_rate"]
    prim_tr_hdr_rate = prim["top_hdr_rate"]

    sig_to_prim = {}
    for nm, sig_counts in prim["tool_key_sigs"].items():
        for sig in sig_counts:
            sig_to_prim.setdefault(sig, set()).add(nm)
    unique_sig_to_prim = {sig: next(iter(nms)) for sig, nms in sig_to_prim.items() if len(nms) == 1}

    sub_entries = []
    for sub in sorted(os.listdir(extra_dir)):
        gz_path = os.path.join(extra_dir, sub, "sessions.jsonl.gz")
        if os.path.isfile(gz_path):
            sub_entries.append((sub, gz_path, os.path.getsize(gz_path)))

    probed = {}
    if sub_entries:
        with ThreadPoolExecutor(max_workers=min(8, len(sub_entries))) as ex:
            futs = {
                sub: ex.submit(_probe_schema_file, gz_path, subset_sample_lines, True)
                for sub, gz_path, _ in sub_entries
            }
            for sub, fut in futs.items():
                try:
                    probed[sub] = fut.result()
                except Exception:
                    probed[sub] = None

    kept = []
    rejected = []
    for sub, gz_path, sz in sub_entries:
        st = probed.get(sub)
        if not st or st["n_tot"] == 0:
            rejected.append((sub, "empty"))
            continue
        if st["n_res1"] == 0:
            rejected.append((sub, "no_res1"))
            continue
        if prim_think_rate >= 0.50 and st["think_rate"] < 0.70:
            rejected.append((sub, f"low_think({st['think_rate']:.2f})"))
            continue
        if st["tc_rate"] < 0.70:
            rejected.append((sub, f"low_tc({st['tc_rate']:.2f})"))
            continue

        tools = st["tools"]
        tot_tc = sum(tools.values())
        if prim_tools and tot_tc == 0:
            rejected.append((sub, "no_parsed_tc"))
            continue

        direct_tc = sum(c for n, c in tools.items() if n in prim_tools) if prim_tools else tot_tc
        direct_ratio = direct_tc / float(max(1, tot_tc))

        aliases = {}
        if prim_tools and direct_ratio < 0.80:
            for nm in sorted(tools.keys()):
                if nm in prim_tools:
                    continue
                sig_counts = st["tool_key_sigs"].get(nm, {})
                if not sig_counts:
                    continue
                tot_s = sum(sig_counts.values())
                matched_prim = {}
                for sig, sc in sig_counts.items():
                    pt = unique_sig_to_prim.get(sig)
                    if pt is not None:
                        matched_prim[pt] = matched_prim.get(pt, 0) + sc
                if matched_prim:
                    best_pt, best_sc = max(matched_prim.items(), key=lambda kv: kv[1])
                    if (best_sc / float(max(1, tot_s)) >= 0.80) and (best_pt not in tools):
                        aliases[nm] = best_pt

        aliased_tc = sum(c for n, c in tools.items() if (n in prim_tools) or (n in aliases)) if prim_tools else tot_tc
        aliased_ratio = aliased_tc / float(max(1, tot_tc))

        is_native = (not prim_tools) or (direct_ratio >= 0.80)
        is_transduced = (not native_only) and (not is_native) and (direct_ratio >= 0.15) and (aliased_ratio >= 0.80) and (len(aliases) > 0)
        if not (is_native or is_transduced):
            rejected.append((sub, f"tool_mismatch(dir={direct_ratio:.2f},al={aliased_ratio:.2f})"))
            continue

        strip_stub = (prim_empty_rate < 0.25) and (st["empty_rate"] >= 0.50)
        hdr_strip = st["top_hdr"] if (st["top_hdr_rate"] >= 0.70 and prim_tr_hdr_rate < 0.15) else ""
        n_langs = len(st["langs"])

        kept.append(
            {
                "sub": sub,
                "path": gz_path,
                "sz": max(1, int(sz)),
                "is_native": bool(is_native),
                "is_transduced": bool(is_transduced),
                "strip_stub": bool(strip_stub),
                "tool_aliases": aliases,
                "strip_tr_prefix": hdr_strip,
                "n_langs": int(n_langs),
                "direct_ratio": round(direct_ratio, 3),
                "aliased_ratio": round(aliased_ratio, 3),
                "res1_rate": round(st["n_res1"] / float(max(1, st["n_tot"])), 3),
            }
        )

    if not kept:
        return {
            "spec": "",
            "paths": {},
            "strip_stub": {},
            "tool_aliases": {},
            "strip_tr_prefix": {},
            "primary_tools": sorted(prim_tools),
            "kept": [],
            "rejected": rejected,
        }

    mean_sz = sum(c["sz"] for c in kept) / float(len(kept))
    for c in kept:
        sz_term = (c["sz"] / max(1.0, mean_sz)) ** 0.35
        if c["is_native"] and not c["strip_stub"]:
            purity = 1.00
        elif c["is_transduced"]:
            purity = 0.55
        else:
            purity = 0.45
        div_bonus = 1.25 if c["n_langs"] >= 3 else 1.00
        c["eff"] = sz_term * purity * div_bonus

    max_eff = max(c["eff"] for c in kept)
    for c in kept:
        w = int(round(4.0 * c["eff"] / max(1e-9, max_eff)))
        c["weight"] = max(1, min(4, w))

    spec = ",".join(f"{c['sub']}:{c['weight']}" for c in kept)
    return {
        "spec": spec,
        "paths": {c["sub"]: c["path"] for c in kept},
        "strip_stub": {c["sub"]: c["strip_stub"] for c in kept},
        "tool_aliases": {c["sub"]: c["tool_aliases"] for c in kept},
        "strip_tr_prefix": {c["sub"]: c["strip_tr_prefix"] for c in kept},
        "primary_tools": sorted(prim_tools),
        "kept": kept,
        "rejected": rejected,
    }


def parse_subset_spec(spec: str):
    out = []
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            name, w = part.split(":", 1)
            out.append((name.strip(), max(1, int(w))))
        else:
            out.append((part, 1))
    return out


# ==============================================================================
# Torch-Free Bit-Exact CopyTikTok + 9-Category ToolArgsTokenTagger (Worker Side)
# ==============================================================================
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


class _LiteCopyTikTok:
    """Torch-free exact mirror of `model.CopyTikTok` for worker subprocesses."""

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


def _lite_build_canon_lut(tok: _LiteCopyTikTok) -> np.ndarray:
    vocab_size = tok.vocab_size
    bij_lut = np.full(vocab_size, -1, dtype=np.int64)
    canon_lut = np.arange(vocab_size, dtype=np.int64)
    specials_set = set(tok.special_tokens.values())
    mr = tok.mergeable_ranks

    fwd_edges = {}
    escaped_targets = set()
    for b_seq, tid in mr.items():
        if tid < 0 or tid >= vocab_size or tid in specials_set or not b_seq:
            continue
        b_esc = _rfc8259_escape_bytes(b_seq)
        if b_esc != b_seq:
            dst = mr.get(b_esc, -1)
            if 0 <= dst < vocab_size and dst != tid and dst not in specials_set:
                fwd_edges[int(tid)] = int(dst)
                escaped_targets.add(int(dst))

    for src, dst in sorted(fwd_edges.items()):
        if src not in escaped_targets:
            if bij_lut[src] < 0 and bij_lut[dst] < 0:
                bij_lut[src] = dst
                bij_lut[dst] = src
                canon_lut[dst] = src

    for src, dst in sorted(fwd_edges.items()):
        if src in escaped_targets:
            canon_lut[dst] = int(canon_lut[src])

    nl_id = mr.get(b"\n", -1)
    for b_seq, tid in mr.items():
        tid_i = int(tid)
        if tid_i < 0 or tid_i >= vocab_size or tid_i in specials_set or not b_seq:
            continue
        if _RE_GUTTER_BYTES.match(b_seq) is not None:
            if 0 <= nl_id < vocab_size and nl_id not in specials_set:
                canon_lut[tid_i] = int(nl_id)

    return canon_lut


class _LiteToolArgsTagger:
    """Bit-exact torch-free mirror of `train.ToolArgsTokenTagger`."""

    def __init__(self, tok: _LiteCopyTikTok):
        self.pb = tok.pb
        self.pb_lens = tok.pb_lens
        self.sh_id = tok.token_to_id("<|start_header_id|>")
        self.eh_id = tok.token_to_id("<|end_header_id|>")
        self.eot_id = tok.token_to_id("<|eot_id|>")
        self.asst_ids = tok.encode("assistant")
        self.user_ids = tok.encode("user")
        self.sys_ids = tok.encode("system")
        self.canon_lut = _lite_build_canon_lut(tok)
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
        pb_get = self.pb.__getitem__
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
                    b_raw = b"".join(map(pb_get, body_ids.tolist()))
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
            ids64 = np.asarray(ids_no_eos, dtype=np.int64)
            canon_ids = self.canon_lut[ids64]
            bg_canon = (canon_ids[:-1] << 16) | canon_ids[1:]
            i_arg = arg_pos - 1

            arg_keys = bg_canon[i_arg]
            uniq_keys, inv_arg = np.unique(arg_keys, return_inverse=True)
            U = len(uniq_keys)

            last_i_arg = np.full(U, -1, dtype=np.int64)
            np.maximum.at(last_i_arg, inv_arg, i_arg)

            pres2 = np.zeros(65536, dtype=np.uint8)
            uk_u64 = uniq_keys.view(np.uint64)
            pres2[((uk_u64 * np.uint64(0x9E3779B9)) >> np.uint64(16)) & np.uint64(0xFFFF)] = 1
            bg_u64 = bg_canon.view(np.uint64)
            cand_q = np.flatnonzero(pres2[((bg_u64 * np.uint64(0x9E3779B9)) >> np.uint64(16)) & np.uint64(0xFFFF)])
            if len(cand_q) > 0:
                bg_cand = bg_canon[cand_q]
                idx_cand = np.searchsorted(uniq_keys, bg_cand)
                hit_cand = (idx_cand < U) & (uniq_keys[np.minimum(idx_cand, U - 1)] == bg_cand)
                q_c = cand_q[hit_cand]
                u_c = idx_cand[hit_cand]
            else:
                q_c = np.zeros(0, dtype=np.int64)
                u_c = np.zeros(0, dtype=np.int64)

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


# ==============================================================================
# Subprocess Worker Main (Torch-Free, Framed Binary Pipe IPC, K=8 Best-Fit)
# ==============================================================================
_WEYL_PHI = 0.6180339887498948482


def _promote_window_false_copies_np(seg_ids: np.ndarray, sub_cats: np.ndarray, sf: int, canon_lut: np.ndarray):
    """For shifted >T windows (sf > 0), promotes cat-7 args_copy whose canonical 2-gram
    only appeared before window start back to cat-6 args_synth (bit-exact)."""
    if sf <= 0 or len(seg_ids) < 2 or canon_lut is None:
        return
    copy_rel = np.flatnonzero(sub_cats == 7)
    if len(copy_rel) == 0:
        return
    copy_abs = sf + copy_rel
    i_arg = copy_abs - 1
    canon_ids = canon_lut[seg_ids]
    bg_canon = (canon_ids[:-1].astype(np.int64) << 16) | canon_ids[1:].astype(np.int64)
    arg_keys = bg_canon[i_arg]
    uniq_keys, inv_arg = np.unique(arg_keys, return_inverse=True)
    U = len(uniq_keys)
    idx_c = np.searchsorted(uniq_keys, bg_canon)
    hit_c = (idx_c < U) & (uniq_keys[np.minimum(idx_c, U - 1)] == bg_canon)
    q_c = np.flatnonzero(hit_c)
    first_q = np.full(U, len(seg_ids) + 1, dtype=np.int64)
    if len(q_c) > 0:
        np.minimum.at(first_q, idx_c[q_c], q_c)
    false_copy = first_q[inv_arg] >= i_arg
    if np.any(false_copy):
        sub_cats[copy_rel[false_copy]] = 6


def _demote_window_orphan_sources_np(seg_ids: np.ndarray, w_cats: np.ndarray, sf: int, canon_lut: np.ndarray):
    """Demotes cat-8 copy_src tokens inside a cropped >T window whose canonical 2-gram has no future
    cat-6/7 target inside [sf:T), eliminating orphan w_copy_src=0.50 gradients on truncated windows."""
    n = len(seg_ids)
    if n < 3 or canon_lut is None:
        return
    c8 = np.flatnonzero(w_cats == 8)
    if len(c8) == 0:
        return
    arg_rel = np.flatnonzero((w_cats[sf:] == 6) | (w_cats[sf:] == 7))
    if len(arg_rel) == 0:
        w_cats[c8] = 0
        return
    arg_abs = sf + arg_rel
    arg_i = arg_abs[arg_abs >= 1] - 1
    if len(arg_i) == 0:
        w_cats[c8] = 0
        return
    can = canon_lut[seg_ids]
    bg_arg = (can[arg_i].astype(np.int64) << 16) | can[arg_i + 1].astype(np.int64)
    u_arg, inv_a = np.unique(bg_arg, return_inverse=True)
    U = len(u_arg)
    last_ia = np.full(U, -1, dtype=np.int64)
    np.maximum.at(last_ia, inv_a, arg_i)

    q_cand = np.unique(np.concatenate([c8[c8 < n - 1], np.maximum(0, c8 - 1)]))
    q_cand = q_cand[q_cand < n - 1]
    bg_q = (can[q_cand].astype(np.int64) << 16) | can[q_cand + 1].astype(np.int64)
    idx_q = np.searchsorted(u_arg, bg_q)
    hit_q = (idx_q < U) & (u_arg[np.minimum(idx_q, U - 1)] == bg_q)
    valid_q = q_cand[hit_q & (q_cand < last_ia[np.minimum(idx_q, U - 1)])]
    if len(valid_q) == 0:
        w_cats[c8] = 0
        return
    keep = np.zeros(n, dtype=bool)
    keep[valid_q] = True
    keep[valid_q + 1] = True
    w_cats[c8[~keep[c8]]] = 0


def _build_windows_from_doc(
    ids_body: np.ndarray,
    cats_body: np.ndarray,
    T: int,
    bos_id: int,
    eos_id: int,
    ctx_warmup: int,
    copysafe_hw: bool,
    rng: np.random.Generator,
    pack_state: dict,
    pack_k: int = 8,
    arg_win_gamma: float = 0.0,
    arg_win_alpha: float = 0.02,
    arg_win_stride_div: int = 4,
    win_copy_fix: bool = False,
    win_src_demote: bool = False,
    canon_lut: np.ndarray = None,
    eval_iso_bos: bool = False,
) -> list:
    """Pack short docs (<=T) via K-bin Best-Fit (eos-isolated) or emit 1 window for long docs (>T)."""
    L = len(ids_body) + 1  # +1 for trailing <eos>
    out = []
    if L <= T:
        if pack_state.get("T") != T:
            pack_state["T"] = T
            pack_state["bins"] = []  # list of [ids, cats, elig, pos]
        bins = pack_state["bins"]
        # Best-Fit: pick open bin with smallest leftover >= L
        best_i = -1
        best_rem = T + 1
        for bi, b in enumerate(bins):
            rem = T - b[3]
            if rem >= L and rem < best_rem:
                best_rem = rem
                best_i = bi
        if best_i < 0:
            if len(bins) >= max(1, int(pack_k)):
                # Emit fullest open bin to make room
                full_i = max(range(len(bins)), key=lambda i: bins[i][3])
                fb = bins.pop(full_i)
                _pad_tail_2048(fb[0], fb[3], T, eos_id)
                out.append((fb[0], fb[1], fb[2]))
            bins.append([
                np.full(T, bos_id, dtype=np.uint16),
                np.zeros(T, dtype=np.uint8),
                np.zeros(T, dtype=np.uint8),
                0,
            ])
            best_i = len(bins) - 1
        b = bins[best_i]
        pos = b[3]
        n_body = len(ids_body)
        b[0][pos : pos + n_body] = ids_body
        b[1][pos : pos + n_body] = cats_body
        b[2][pos : pos + n_body] = 1
        b[0][pos + n_body] = eos_id
        b[1][pos + n_body] = 0
        b[2][pos + n_body] = 1
        pos += L
        b[3] = pos
        if pos >= T - 128:
            bins.pop(best_i)
            _pad_tail_2048(b[0], pos, T, eos_id)
            out.append((b[0], b[1], b[2]))
    else:
        warm = min(max(0, int(ctx_warmup)), max(1, T // 12))
        gam_f = float(arg_win_gamma)
        if gam_f > 0.0:
            S_qmc = max(64, T // max(1, int(arg_win_stride_div)))
            los = list(range(0, L - T, S_qmc))
            if not los or los[-1] != (L - T):
                los.append(L - T)
            if len(los) == 1:
                lo = los[0]
            else:
                arg_ps = np.zeros(len(cats_body) + 2, dtype=np.int64)
                np.cumsum(((cats_body & 6) == 6).astype(np.int64), out=arg_ps[1 : len(cats_body) + 1])
                arg_ps[-1] = arg_ps[-2]
                cnts = np.empty(len(los), dtype=np.float64)
                for k_i, lo_k in enumerate(los):
                    sf_k = 0 if lo_k == 0 else min(warm, lo_k)
                    cnts[k_i] = float(arg_ps[lo_k + T] - arg_ps[lo_k + sf_k])
                if cnts.max() <= 0.0:
                    lo = los[int(rng.integers(0, len(los)))]
                else:
                    pw = np.power(cnts, gam_f)
                    wc = pw + float(arg_win_alpha) * float(pw.mean())
                    cdf = np.cumsum(wc)
                    cdf /= cdf[-1]
                    u = float(rng.random())
                    lo = los[min(int(np.searchsorted(cdf, u, side="left")), len(los) - 1)]
        else:
            S = max(1, T // 2)
            n_win = (L - T + S - 1) // S + 1
            cands = []
            pos_cands = []
            n_cb = len(cats_body)
            for w_i in range(n_win):
                if w_i == 0:
                    lo_k = 0
                elif w_i == n_win - 1:
                    lo_k = L - T
                else:
                    lo_k = w_i * S
                sf_k = 0 if lo_k == 0 else min(warm, lo_k)
                cands.append(lo_k)
                hi_cb = min(n_cb, lo_k + T)
                if lo_k + sf_k < hi_cb and np.any((cats_body[lo_k + sf_k : hi_cb] & 6) == 6):
                    pos_cands.append(lo_k)
            pool_c = pos_cands if pos_cands else cands
            lo = pool_c[int(rng.integers(0, len(pool_c)))]
        hi = lo + T
        w_ids = np.empty(T, dtype=np.uint16)
        w_cats = np.empty(T, dtype=np.uint8)
        w_elig = np.ones(T, dtype=np.uint8)
        if hi == L:
            w_ids[:-1] = ids_body[lo : lo + T - 1]
            w_cats[:-1] = cats_body[lo : lo + T - 1]
            w_ids[-1] = eos_id
            w_cats[-1] = 0
        else:
            w_ids[:] = ids_body[lo:hi]
            w_cats[:] = cats_body[lo:hi]
        sf = 0 if lo == 0 else min(warm, lo)
        if sf > 0:
            if eval_iso_bos and sf >= 1 and T >= 2:
                w_ids[0] = bos_id
            if win_copy_fix and canon_lut is not None:
                sub_c = w_cats[sf:].copy()
                _promote_window_false_copies_np(w_ids, sub_c, sf, canon_lut)
                w_cats[sf:] = sub_c
            w_elig[:sf] = 0
            if copysafe_hw and sf >= 2:
                hw = sf // 2
                w_elig[hw:sf] = (w_cats[hw:sf] == 6).astype(np.uint8)
        if win_src_demote and canon_lut is not None and (lo > 0 or hi < L):
            _demote_window_orphan_sources_np(w_ids, w_cats, sf, canon_lut)
        out.append((w_ids, w_cats, w_elig))
    return out


def _run_worker_main(cfg_path: str) -> int:
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    ctok = _LiteCopyTikTok.load(cfg["tok_path"])
    tagger = _LiteToolArgsTagger(ctok)
    bos_id = int(ctok.bos_id)
    eos_id = int(ctok.eos_id)
    ctx_warmup = int(cfg["ctx_warmup"])
    copysafe_hw = bool(cfg.get("copysafe_hw", False))
    pack_k = max(1, int(cfg.get("pack_k", 8)))
    arg_win_gamma = float(cfg.get("arg_win_gamma", 0.0))
    arg_win_alpha = float(cfg.get("arg_win_alpha", 0.02))
    arg_win_stride_div = int(cfg.get("arg_win_stride_div", 4))
    win_copy_fix = bool(cfg.get("win_copy_fix", False))
    win_src_demote = bool(cfg.get("win_src_demote", False))
    eval_iso_bos = bool(cfg.get("eval_iso_bos", False))
    require_res1 = bool(cfg["require_res1"])
    require_think = bool(cfg["require_think"])
    require_tool_call = bool(cfg["require_tool_call"])
    exclude_repos = set(cfg.get("exclude_repos", []))
    stride_mod = max(1, int(cfg["stride_mod"]))
    worker_slot = int(cfg["worker_slot"]) % stride_mod
    ring = list(cfg["ring"])
    sub_paths = dict(cfg["sub_paths"])
    strip_stub_map = dict(cfg.get("strip_stub_map", {}))
    tool_aliases_map = dict(cfg.get("tool_aliases_map", {}))
    strip_tr_map = dict(cfg.get("strip_tr_map", {}))
    transducers = {
        sub: _compile_transducer(tool_aliases_map.get(sub), strip_tr_map.get(sub, ""))
        for sub in sub_paths
    }
    rng = np.random.default_rng(int(cfg["seed"]))

    state_lock = threading.Lock()
    state = {"T": int(cfg["target_T"]), "stop": False}

    def _stdin_ctrl():
        try:
            for raw_cmd in sys.stdin:
                cmd = raw_cmd.strip()
                if not cmd:
                    continue
                if cmd == "STOP":
                    with state_lock:
                        state["stop"] = True
                    return
                if cmd.startswith("T "):
                    try:
                        nt = int(cmd[2:].strip())
                        if nt > 0:
                            with state_lock:
                                state["T"] = nt
                    except Exception:
                        pass
        except Exception:
            pass
        finally:
            with state_lock:
                state["stop"] = True

    ctrl_thr = threading.Thread(target=_stdin_ctrl, daemon=True)
    ctrl_thr.start()

    out_buf = sys.stdout.buffer
    pack_state = {"T": 0, "bins": []}
    sub_iters = {}
    sub_line_idx = {}
    rr_idx = int(cfg.get("rr_start", 0)) % max(1, len(ring))
    docs_read = 0
    docs_kept = 0

    def _next_raw(sub: str):
        nonlocal docs_read
        path = sub_paths[sub]
        it = sub_iters.get(sub)
        idx = sub_line_idx.get(sub, 0)
        for _ in range(2):
            if it is None:
                it = _open_gz_lines(path)
                sub_iters[sub] = it
                idx = 0
            for raw in it:
                cur_i = idx
                idx += 1
                with state_lock:
                    if state["stop"]:
                        return None
                if (cur_i % stride_mod) != worker_slot:
                    continue
                docs_read += 1
                if not _fast_accept_raw_line(raw, require_res1, require_think, require_tool_call):
                    continue
                sub_line_idx[sub] = idx
                return raw
            sub_iters[sub] = None
            it = None
            sub_line_idx[sub] = 0
        return None

    try:
        while True:
            with state_lock:
                if state["stop"]:
                    break
                T = state["T"]
            if not ring:
                break
            sub = ring[rr_idx]
            rr_idx = (rr_idx + 1) % len(ring)

            raw = _next_raw(sub)
            if raw is None:
                with state_lock:
                    if state["stop"]:
                        break
                time.sleep(0.01)
                continue

            try:
                obj = json.loads(raw)
            except Exception:
                continue
            if not isinstance(obj, dict):
                continue
            if require_res1 and obj.get("resolved") not in (1, True):
                continue
            if exclude_repos:
                rk = canon_repo_key(obj.get("repo_key", "") or obj.get("repo", ""))
                if rk and rk in exclude_repos:
                    continue
            txt = obj.get("text")
            if not isinstance(txt, str) or len(txt) < 256:
                continue

            alias_res, hdr_re = transducers[sub]
            txt = _apply_transducer(txt, bool(strip_stub_map.get(sub, False)), alias_res, hdr_re)
            if require_think and "<think>" not in txt:
                continue
            if require_tool_call and "<tool_call>" not in txt:
                continue

            raw_ids = ctok.encode_to_numpy(txt)
            if len(raw_ids) < 64:
                continue
            if int(raw_ids[0]) != bos_id:
                ids_body = np.empty(len(raw_ids) + 1, dtype=np.uint16)
                ids_body[0] = bos_id
                ids_body[1:] = raw_ids.astype(np.uint16, copy=False)
            else:
                ids_body = raw_ids.astype(np.uint16, copy=False)

            cats_body = tagger.tag_session_slice(ids_body, 0, len(ids_body))
            docs_kept += 1

            with state_lock:
                if state["stop"]:
                    break
                T = state["T"]

            wins = _build_windows_from_doc(
                ids_body, cats_body, T, bos_id, eos_id, ctx_warmup, copysafe_hw, rng, pack_state,
                pack_k=pack_k, arg_win_gamma=arg_win_gamma, arg_win_alpha=arg_win_alpha,
                arg_win_stride_div=arg_win_stride_div, win_copy_fix=win_copy_fix,
                win_src_demote=win_src_demote, canon_lut=tagger.canon_lut, eval_iso_bos=eval_iso_bos,
            )
            for w_ids, w_cats, w_elig in wins:
                hdr = _HDR_STRUCT.pack(_FRAME_MAGIC, T, docs_read, docs_kept)
                out_buf.write(hdr)
                out_buf.write(w_ids.tobytes())
                out_buf.write(w_cats.tobytes())
                out_buf.write(w_elig.tobytes())
                out_buf.flush()
    except (BrokenPipeError, KeyboardInterrupt):
        pass
    finally:
        try:
            out_buf.flush()
        except Exception:
            pass
    return 0


# ==============================================================================
# Parent-Side Zero-GIL Subprocess Pipe Stream Controller
# ==============================================================================
def _read_exact(stream, n: int):
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        chunk = stream.read(n - got)
        if not chunk:
            return None
        c_len = len(chunk)
        mv[got : got + c_len] = chunk
        got += c_len
    return bytes(buf)


class ExtraWindowStream:
    """Zero-GIL subprocess-IPC background `/data/train/extra/` feeder.

    Spawns `n_workers` torch-free child processes per rank (`CUDA_VISIBLE_DEVICES=""`,
    `OMP_NUM_THREADS=1`, same process group). Each worker streams framed binary `(ids, cats, elig)`
    windows over its `stdout` pipe with automatic kernel backpressure. Main-thread `try_pop_window`
    is O(1) non-blocking and never stalls training.
    """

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
        exclude_repos_canon=None,
        max_queue: int = 24,
        target_T: int = 32768,
        ctx_warmup: int = 2730,
        copysafe_hw: bool = False,
        require_res1: bool = True,
        require_think: bool = True,
        require_tool_call: bool = True,
        lang_sorted_stride: int = 2,
        n_workers: int = 2,
        tok_path: str = None,
        pack_k: int = 8,
        arg_win_gamma: float = 0.0,
        arg_win_alpha: float = 0.02,
        arg_win_stride_div: int = 4,
        win_copy_fix: bool = True,
        win_src_demote: bool = False,
        eval_iso_bos: bool = False,
    ):
        self.train_dir = str(train_dir)
        self.extra_dir = os.path.join(self.train_dir, "extra")
        self.ctok = ctok
        self.tagger = tagger
        self.bos_id = int(ctok.bos_id)
        self.eos_id = int(ctok.eos_id)
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.seed = int(seed)
        self.exclude_repos = set(exclude_repos_canon or ())
        self.max_queue = max(8, int(max_queue))
        self._target_T = int(target_T)
        self.ctx_warmup = int(ctx_warmup)
        self.copysafe_hw = bool(copysafe_hw)
        self.pack_k = max(1, int(pack_k))
        self.arg_win_gamma = float(arg_win_gamma)
        self.arg_win_alpha = float(arg_win_alpha)
        self.arg_win_stride_div = max(1, int(arg_win_stride_div))
        self.win_copy_fix = bool(win_copy_fix)
        self.win_src_demote = bool(win_src_demote)
        self.eval_iso_bos = bool(eval_iso_bos)
        self.require_res1 = bool(require_res1)
        self.require_think = bool(require_think)
        self.require_tool_call = bool(require_tool_call)
        self.lang_sorted_stride = max(1, int(lang_sorted_stride))
        self.n_workers = max(1, int(n_workers))
        self._tok_path = tok_path
        self._owns_tok_tmp = False
        self._tmp_files = []

        self._p_extra = 0.0
        self._rng_gate = np.random.default_rng((self.seed, self.rank, 918273))

        self._strip_stub_map = {}
        self._tool_aliases_map = {}
        self._strip_tr_map = {}
        self._disc_info = discovered_info
        spec_str = str(subsets or "").strip()
        if spec_str.lower() == "auto":
            info = discovered_info if discovered_info is not None else auto_discover_subsets(self.train_dir)
            self._disc_info = info
            spec_str = info.get("spec", "")
            self._strip_stub_map = dict(info.get("strip_stub", {}))
            self._tool_aliases_map = dict(info.get("tool_aliases", {}))
            self._strip_tr_map = dict(info.get("strip_tr_prefix", {}))
        elif discovered_info is not None:
            self._strip_stub_map = dict(discovered_info.get("strip_stub", {}))
            self._tool_aliases_map = dict(discovered_info.get("tool_aliases", {}))
            self._strip_tr_map = dict(discovered_info.get("strip_tr_prefix", {}))

        self.schedule = []
        self._sub_paths = {}
        for sub, w in parse_subset_spec(spec_str):
            p = os.path.join(self.extra_dir, sub, "sessions.jsonl.gz")
            if os.path.isfile(p):
                self.schedule.append((sub, w))
                self._sub_paths[sub] = p
        self._ring = []
        for sub, w in self.schedule:
            for _ in range(w):
                self._ring.append(sub)

        self._q = collections.deque()
        self._lock = threading.Lock()
        self._not_full = threading.Condition(self._lock)
        self._stop_ev = threading.Event()
        self._procs = []
        self._readers = []
        self._started = False
        self._stopped = False

        self.n_windows_pushed = 0
        self.n_windows_popped = 0
        self.n_empty_misses = 0
        self._worker_docs_read = [0] * self.n_workers
        self._worker_docs_kept = [0] * self.n_workers

    def schedule_summary(self) -> str:
        parts = []
        for s, w in self.schedule:
            flags = []
            al = self._tool_aliases_map.get(s)
            if al:
                flags.append("al")
            if self._strip_tr_map.get(s):
                flags.append("hdr")
            if self._strip_stub_map.get(s):
                flags.append("stub")
            tag = f"[{'+'.join(flags)}]" if flags else ""
            parts.append(f"{s}:{w}{tag}")
        return ",".join(parts)

    @property
    def n_docs_read(self) -> int:
        return sum(self._worker_docs_read)

    @property
    def n_docs_kept(self) -> int:
        return sum(self._worker_docs_kept)

    def available(self) -> bool:
        return len(self._ring) > 0

    def set_prob(self, p: float) -> None:
        self._p_extra = max(0.0, min(1.0, float(p)))

    def set_target_T(self, new_T: int) -> None:
        nt = int(new_T)
        with self._lock:
            if nt == self._target_T:
                return
            self._target_T = nt
            self._q.clear()
            self._not_full.notify_all()
        msg = f"T {nt}\n".encode("ascii")
        for proc in self._procs:
            try:
                if proc.poll() is None and proc.stdin is not None:
                    proc.stdin.write(msg)
                    proc.stdin.flush()
            except Exception:
                pass

    def should_use_extra(self, slot_seq=None) -> bool:
        p = self._p_extra
        if p <= 0.0 or not self._started or self._stopped:
            return False
        if p >= 1.0:
            return True
        if slot_seq is not None:
            # Stateless SplitMix64 keyed on global slot_seq keeps all DDP ranks 100% locked
            # regardless of RING_DEPTH=4 prefetch jitter around set_prob(p>0).
            x = ((self.seed ^ 0x9E3779B97F4A7C15) + int(slot_seq) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
            x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
            x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
            x = (x ^ (x >> 31)) & 0xFFFFFFFFFFFFFFFF
            return (float(x >> 11) * (1.0 / 9007199254740992.0)) < p
        return float(self._rng_gate.random()) < p

    def try_pop_window(self, T: int):
        with self._lock:
            while self._q:
                wT, w_ids, w_cats, w_elig = self._q.popleft()
                self._not_full.notify()
                if wT == T:
                    self.n_windows_popped += 1
                    return (w_ids, w_cats, w_elig)
            self.n_empty_misses += 1
            return None

    def stats_str(self) -> str:
        with self._lock:
            qlen = len(self._q)
            pushed = self.n_windows_pushed
            popped = self.n_windows_popped
            misses = self.n_empty_misses
            d_read = self.n_docs_read
            d_kept = self.n_docs_kept
        return (
            f"extra_ipc_stats(pushed={pushed}, popped={popped}, miss={misses}, "
            f"q={qlen}, docs_read={d_read}, docs_kept={d_kept}, subs={self.schedule_summary()})"
        )

    def _ensure_tok_path(self) -> str:
        if self._tok_path and os.path.isfile(self._tok_path):
            return self._tok_path
        fd, tmp_p = tempfile.mkstemp(prefix=f"ctok_r{self.rank}_", suffix=".json")
        os.close(fd)
        self.ctok.save(tmp_p)
        self._tok_path = tmp_p
        self._owns_tok_tmp = True
        self._tmp_files.append(tmp_p)
        return tmp_p

    def _reader_loop(self, wid: int, proc: subprocess.Popen) -> None:
        stdout = proc.stdout
        hdr_size = _HDR_STRUCT.size
        try:
            while not self._stop_ev.is_set():
                hdr_bytes = _read_exact(stdout, hdr_size)
                if hdr_bytes is None:
                    break
                magic, wT, d_read, d_kept = _HDR_STRUCT.unpack(hdr_bytes)
                if magic != _FRAME_MAGIC or wT <= 0 or wT > 262144:
                    break
                payload_n = 4 * wT  # 2*wT (uint16 ids) + wT (uint8 cats) + wT (uint8 elig)
                payload = _read_exact(stdout, payload_n)
                if payload is None:
                    break
                self._worker_docs_read[wid] = int(d_read)
                self._worker_docs_kept[wid] = int(d_kept)

                with self._lock:
                    cur_T = self._target_T
                if wT != cur_T:
                    continue

                mv = memoryview(payload)
                w_ids = np.frombuffer(mv[: 2 * wT], dtype=np.uint16).astype(np.int64)
                w_cats = np.frombuffer(mv[2 * wT : 3 * wT], dtype=np.uint8).copy()
                w_elig = np.frombuffer(mv[3 * wT : 4 * wT], dtype=np.uint8).astype(bool)

                with self._not_full:
                    while len(self._q) >= self.max_queue and not self._stop_ev.is_set():
                        self._not_full.wait(timeout=0.2)
                    if self._stop_ev.is_set():
                        break
                    if wT != self._target_T:
                        continue
                    self._q.append((wT, w_ids, w_cats, w_elig))
                    self.n_windows_pushed += 1
        except Exception:
            pass

    def start(self) -> bool:
        if self._started or not self.available():
            return False
        tok_path = self._ensure_tok_path()
        self._started = True
        self._stopped = False
        self._stop_ev.clear()

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["NUMEXPR_NUM_THREADS"] = "1"
        env["RAYON_NUM_THREADS"] = "1"
        env["TOKENIZERS_PARALLELISM"] = "false"

        stride_mod = max(1, self.world * self.n_workers * self.lang_sorted_stride)
        script_path = os.path.abspath(__file__)

        for wid in range(self.n_workers):
            worker_slot = (self.rank * self.n_workers + wid) * self.lang_sorted_stride
            cfg = {
                "tok_path": tok_path,
                "target_T": self._target_T,
                "ctx_warmup": self.ctx_warmup,
                "copysafe_hw": self.copysafe_hw,
                "pack_k": self.pack_k,
                "arg_win_gamma": self.arg_win_gamma,
                "arg_win_alpha": self.arg_win_alpha,
                "arg_win_stride_div": self.arg_win_stride_div,
                "win_copy_fix": self.win_copy_fix,
                "win_src_demote": self.win_src_demote,
                "eval_iso_bos": self.eval_iso_bos,
                "require_res1": self.require_res1,
                "require_think": self.require_think,
                "require_tool_call": self.require_tool_call,
                "exclude_repos": sorted(self.exclude_repos),
                "stride_mod": stride_mod,
                "worker_slot": worker_slot,
                "ring": self._ring,
                "sub_paths": self._sub_paths,
                "strip_stub_map": self._strip_stub_map,
                "tool_aliases_map": self._tool_aliases_map,
                "strip_tr_map": self._strip_tr_map,
                "rr_start": (self.rank * self.n_workers + wid) % max(1, len(self._ring)),
                "seed": int(self.seed + 10007 * self.rank + 997 * wid),
            }
            fd, cfg_p = tempfile.mkstemp(prefix=f"xstream_r{self.rank}_w{wid}_", suffix=".json")
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(cfg, f, separators=(",", ":"))
            self._tmp_files.append(cfg_p)

            proc = subprocess.Popen(
                [sys.executable, "-I", "-u", script_path, "--worker", cfg_p],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=0,
                env=env,
            )
            self._procs.append(proc)
            thr = threading.Thread(
                target=self._reader_loop,
                args=(wid, proc),
                name=f"extra_ipc_r{self.rank}_w{wid}",
                daemon=True,
            )
            thr.start()
            self._readers.append(thr)

        atexit.register(self.stop)
        return True

    def stop(self) -> None:
        if self._stopped:
            return
        self._stopped = True
        self._p_extra = 0.0
        self._stop_ev.set()
        with self._not_full:
            self._q.clear()
            self._not_full.notify_all()
        for proc in self._procs:
            try:
                if proc.stdin is not None and not proc.stdin.closed:
                    try:
                        proc.stdin.write(b"STOP\n")
                        proc.stdin.flush()
                    except Exception:
                        pass
                    try:
                        proc.stdin.close()
                    except Exception:
                        pass
            except Exception:
                pass
            try:
                if proc.stdout is not None and not proc.stdout.closed:
                    proc.stdout.close()
            except Exception:
                pass
        deadline = time.perf_counter() + 1.5
        for proc in self._procs:
            rem = max(0.0, deadline - time.perf_counter())
            try:
                proc.wait(timeout=rem)
            except Exception:
                try:
                    proc.terminate()
                except Exception:
                    pass
        for proc in self._procs:
            if proc.poll() is None:
                try:
                    proc.wait(timeout=0.5)
                except Exception:
                    try:
                        proc.kill()
                        proc.wait(timeout=0.5)
                    except Exception:
                        pass
        for thr in self._readers:
            try:
                thr.join(timeout=0.5)
            except Exception:
                pass
        self._procs.clear()
        self._readers.clear()
        for p in self._tmp_files:
            try:
                if os.path.isfile(p):
                    os.remove(p)
            except Exception:
                pass
        self._tmp_files.clear()


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--worker":
        sys.exit(_run_worker_main(sys.argv[2]))
