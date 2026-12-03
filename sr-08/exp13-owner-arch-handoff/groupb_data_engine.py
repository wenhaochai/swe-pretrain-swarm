"""Group-B Unified Data Engine (`groupb_data_engine.py`) — 100% Pure-Static & §1.2-Compliant.

Prepared for both current trunks (`MHGAU`, `Inkling 2 Mini`) and the upcoming frozen reference
trunk (`/opt/start/inkling_ref/`), supporting BOTH:
  - `CopyTikTok` (`V <= 65,535`, `np.uint16`, `SystemBodyMacro`)
  - Stock `tokenizers.Tokenizer` (`V = 128,256` Marin/Llama-3 in `inkling_2_mini`, `np.uint32`)

Key Group-B capabilities:
  1. Zero-hardcoding `< 2 s` runtime target + 20-subset discovery (`profile_target_corpus`,
     `discover_extra_subsets_ddp`) — ZERO hardcoded subset names, repo lists, or heldout reads.
  2. Complete deterministic harness normalization (`normalize_extra_session`):
     - `native_oh`: system-prompt swap (`SysBodyMacro` hit), `/workspace/<org>__<repo>__1.0`
       canonicalization, and `ExtraANorm` empty-`{}` `finish` argument masking (`cat = 0` -> `0.0x` loss).
     - `bash_json_twin` (`OpenHandsBashNorm`): system swap, `"bash" -> "execute_bash"`,
       `/testbed -> /workspace/<org>__<repo>__1.0`, terminal `COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`
       turn stripping, AND full JSON `<tool_response>` unwrapping covering BOTH `{"output": ...}`
       AND truncated `{"output_head": ..., "output_tail": ..., "elided_chars": ...}` (`42.5%` of
       long bash responses) using the target corpus's runtime-discovered truncation marker.
     - `oh_norm_twin` (`OpenHandsNorm`): `OBSERVATION:` prefix stripping + tool/workspace/system alignment.
  3. Exact zero-allocation `/data/train` header scanner (`scan_train_metadata_exact`), `0`-arg dead
     session filter, leak-free `canon_repo` + prompt-hash validation holdout, `TM-SARS` `(lang, resolved)`
     stratification, and `Res1-Target-Cooldown` schedule (`[0.60, 0.80]` -> pure `res=1`-enriched target).
  4. `RNPM` Repo-Novelty Priority (`100%` of `R0` new repos + `100%` of `R1` rescued `res0`-only
     multilingual repos to EOF, `CRC32` EOF-uniform `R2` cap + duplicate-prompt filter), sparse
     `_pad_tail_2048` FA3-safe EOS padding, `ctx_warmup` + `orphan_damp` on mid-session crops,
     20-category `ExtraRoleGate`, and `CtxFloor(0.35)` context-only smooth loss floor.
"""
from __future__ import annotations

import collections
import concurrent.futures
from dataclasses import dataclass
import glob
import gzip
import hashlib
import json
import math
import os
import re
import shutil
import threading
import time
import zlib
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

SYS_HDR = "<|start_header_id|>system<|end_header_id|>\n"
USER_HDR = "<|start_header_id|>user<|end_header_id|>\n"
ASST_HDR = "<|start_header_id|>assistant<|end_header_id|>\n"
EOT = "<|eot_id|>"

_THINK_B = re.compile(rb"<think>.*?</think>", re.DOTALL)
_TOOL_B = re.compile(rb"<tool_call>.*?</tool_call>", re.DOTALL)
_ARGS_B = re.compile(
    rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.DOTALL,
)
_TOOL_CALL_STR_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_TOOL_RESP_STR_RE = re.compile(r"<tool_response>(.*?)</tool_response>", re.DOTALL)
_TRUNC_MARKER_RE = re.compile(r"(\[\.\.\.[^\n\]]*truncated[^\n\]]*\.\.\.\])")
_SUBMIT_SENTINEL = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
_EMPTY_TERM_CALL_RE = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"(?:finish|submit)"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>',
    re.DOTALL,
)
_INSTR_BLOCK_RE = re.compile(r"\n*<instructions>.*?</instructions>\n*", re.DOTALL)

_RESOLVED_1_RE = re.compile(rb'"resolved"\s*:\s*(?:1|true)\b')
_RESOLVED_ANY_RE = re.compile(rb'"resolved"\s*:\s*(1|0|true|false|null)\b')
_REPO_BYTES_RE = re.compile(rb'"repo"\s*:\s*"([^"]{1,160})"')
_REPO_KEY_BYTES_RE = re.compile(rb'"repo_key"\s*:\s*"([^"]{1,160})"')
_INST_BYTES_RE = re.compile(rb'"instance_id"\s*:\s*"([^"]{1,160})"')
_LANG_BYTES_RE = re.compile(rb'"language"\s*:\s*"([^"]{1,40})"')
_USER_HDR_B = USER_HDR.encode("utf-8")
_EOT_B = EOT.encode("utf-8")
_WS_REPO_BYTES_RE = re.compile(
    rb'(?:testbed|workspace)/([A-Za-z0-9_.-]+__[A-Za-z0-9_.-]+)(?:[/\s"\'`.,:;)\]>])'
)


def canon_repo(raw: str) -> str:
    """Canonicalizes `org/repo`, `org__repo__1.0`, `org_repo` -> normalized alphanumeric key."""
    if not raw:
        return ""
    s = raw.strip().lower()
    if s.startswith("path:"):
        s = s[5:]
    # Strip trailing `__<ver>` (e.g., `org__repo__0.1` -> `org__repo`)
    parts = s.split("__")
    if len(parts) >= 3 and any(ch.isdigit() for ch in parts[-1]):
        s = "__".join(parts[:2])
    elif len(parts) == 2 and "/" in parts[0]:
        s = parts[0]
    s = s.replace("__", "/").replace("_", "/").replace("-", "")
    segs = [p for p in s.split("/") if p]
    if len(segs) >= 2:
        return "".join(ch for ch in (segs[0] + segs[1]) if ch.isalnum())
    return "".join(ch for ch in s if ch.isalnum())


def workspace_slug_from_meta(repo: str, repo_key: str) -> str:
    """Builds `<org>__<repo>__1.0` matching `/data/train` OpenHands workspace paths."""
    r = (repo or "").strip().strip("/")
    if "/" in r:
        org, name = r.split("/", 1)
        name = name.split("/")[0]
        if org and name:
            return f"{org}__{name}__1.0"
    rk = (repo_key or "").strip()
    if "__" in rk:
        ps = [p for p in rk.split("__") if p]
        if len(ps) >= 3:
            return "__".join(ps[:3])
        if len(ps) == 2:
            return f"{ps[0]}__{ps[1]}__1.0"
    if "_" in rk:
        org, name = rk.split("_", 1)
        if org and name:
            return f"{org}__{name}__1.0"
    fallback = (r or rk or "project").replace("/", "__")
    return f"{fallback}__1.0"


def prompt_hash64_bytes(raw_line_or_text: bytes) -> int:
    """Extracts a fast 63-bit hash of the first user issue prompt (for R2 duplicate-issue filtering)."""
    i = raw_line_or_text.find(_USER_HDR_B)
    if i < 0:
        # JSON-escaped `\n\n` inside raw JSONL line
        i = raw_line_or_text.find(b"<|start_header_id|>user<|end_header_id|>")
        if i < 0:
            return 0
        s = i + 40
    else:
        s = i + len(_USER_HDR_B)
    e = raw_line_or_text.find(_EOT_B, s, s + 16384)
    span = raw_line_or_text[s : (e if e > s else s + 2048)].strip()
    if len(span) < 24:
        return 0
    # Normalize whitespace runs so trivial trailing newline differences still match
    norm = b" ".join(span[:4096].split())
    h = int.from_bytes(hashlib.blake2b(norm, digest_size=8).digest(), "little", signed=False) & 0x7FFFFFFFFFFFFFFF
    return h if h != 0 else 1


def _pad_tail_2048(
    ids: np.ndarray,
    cats: np.ndarray,
    cats_in: np.ndarray,
    elig: np.ndarray,
    pos: int,
    T: int,
    eos_id: int,
    pad_cat: int = 4,
) -> None:
    """FA3-safe sparse tail padding: places EOS at `pos` and every `2048` tokens instead of every position."""
    if pos >= T:
        return
    ids[pos:T] = 0
    ids[pos] = eos_id
    if pos + 2048 < T:
        ids[pos + 2048 : T : 2048] = eos_id
    cats[pos:T] = pad_cat
    cats_in[pos:T] = pad_cat
    elig[pos:T] = False


def _open_gz_lines(path: str, chunk_bytes: int = 4 * 1048576):
    """Streams raw JSONL byte lines via C++ `pyarrow.input_stream` (~3x faster than Python `gzip`)."""
    try:
        import pyarrow as pa
        try:
            s_ctx = pa.input_stream(path, compression="gzip", buffer_size=8 * 1048576)
        except TypeError:
            s_ctx = pa.input_stream(path, compression="gzip")
        with s_ctx as stream:
            buf = b""
            while True:
                chunk = stream.read(chunk_bytes)
                if not chunk:
                    if buf:
                        yield buf
                    break
                buf += chunk
                parts = buf.split(b"\n")
                buf = parts[-1]
                for ln in parts[:-1]:
                    if ln:
                        yield ln
        return
    except Exception:
        pass

    with gzip.open(path, "rb") as gf:
        for ln in gf:
            ln = ln.rstrip(b"\r\n")
            if ln:
                yield ln


def _gpt2_unicode_to_bytes() -> Dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


class UniversalTokenizerAdapter:
    """Uniform fast batch-encoding + byte-piece lookup across `CopyTikTok` (32K) and HF `Tokenizer` (128K)."""

    def __init__(self, tok_or_path, bos_id: Optional[int] = None, eos_id: Optional[int] = None):
        if isinstance(tok_or_path, str):
            from tokenizers import Tokenizer
            raw_tok = Tokenizer.from_file(tok_or_path)
            self._init_from_hf_tokenizer(raw_tok, tok_path=tok_or_path, bos_id=bos_id, eos_id=eos_id)
        elif hasattr(tok_or_path, "pb") and hasattr(tok_or_path, "pb_lens") and hasattr(tok_or_path, "encode_batch"):
            # Native `CopyTikTok` instance
            self.backend = tok_or_path
            self.is_copy_tiktok = True
            self.vocab_size = int(tok_or_path.vocab_size)
            self.bos_id = int(tok_or_path.bos_id if bos_id is None else bos_id)
            self.eos_id = int(tok_or_path.eos_id if eos_id is None else eos_id)
            self.pb: List[bytes] = list(tok_or_path.pb)
            self.pb_lens: np.ndarray = np.asarray(tok_or_path.pb_lens, dtype=np.int32)
            self.tok_dtype = np.uint16 if self.vocab_size <= 65535 else np.uint32
        else:
            self._init_from_hf_tokenizer(tok_or_path, tok_path=None, bos_id=bos_id, eos_id=eos_id)

    def _init_from_hf_tokenizer(self, hf_tok, tok_path: Optional[str], bos_id: Optional[int], eos_id: Optional[int]):
        self.backend = hf_tok
        self.is_copy_tiktok = False
        vocab = hf_tok.get_vocab(with_added_tokens=True)
        max_id = max(vocab.values()) if vocab else 0
        self.vocab_size = max(int(hf_tok.get_vocab_size()), max_id + 1)
        self.tok_dtype = np.uint16 if self.vocab_size <= 65535 else np.uint32

        u2b = _gpt2_unicode_to_bytes()
        added_ids: Set[int] = set()
        if tok_path and os.path.isfile(tok_path):
            try:
                with open(tok_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                for t in meta.get("added_tokens", []):
                    added_ids.add(int(t["id"]))
            except Exception:
                pass
        else:
            try:
                meta = json.loads(hf_tok.to_str())
                for t in meta.get("added_tokens", []):
                    added_ids.add(int(t["id"]))
            except Exception:
                pass

        pb = [b""] * self.vocab_size
        for piece, idx in vocab.items():
            i = int(idx)
            if i < 0 or i >= self.vocab_size:
                continue
            if i in added_ids:
                pb[i] = piece.encode("utf-8")
            else:
                try:
                    pb[i] = bytes(u2b[c] for c in piece)
                except KeyError:
                    pb[i] = piece.encode("utf-8")
        self.pb = pb
        self.pb_lens = np.array([len(b) for b in pb], dtype=np.int32)

        b_id = hf_tok.token_to_id("<|begin_of_text|>")
        e_id = hf_tok.token_to_id("<|end_of_text|>")
        self.bos_id = int(bos_id if bos_id is not None else (b_id if b_id is not None else 128000))
        self.eos_id = int(eos_id if eos_id is not None else (e_id if e_id is not None else 128001))

    def token_to_id(self, tok_str: str) -> Optional[int]:
        return self.backend.token_to_id(tok_str)

    def encode(self, text: str) -> List[int]:
        if self.is_copy_tiktok:
            return list(self.backend.encode(text))
        return list(self.backend.encode(text, add_special_tokens=False).ids)

    def encode_batch(self, texts: Sequence[str], num_threads: int = 2) -> List[List[int]]:
        if self.is_copy_tiktok:
            return self.backend.encode_batch(list(texts), num_threads=num_threads)
        if hasattr(self.backend, "encode_batch_fast"):
            encs = self.backend.encode_batch_fast(list(texts), add_special_tokens=False)
        else:
            encs = self.backend.encode_batch(list(texts), add_special_tokens=False)
        return [e.ids for e in encs]

    def decode(self, ids: Sequence[int]) -> str:
        pb = self.pb
        n_v = len(pb)
        raw = b"".join(pb[int(t)] for t in ids if 0 <= int(t) < n_v)
        return raw.decode("utf-8", errors="replace")


_GUTTER_BYTES_RE = re.compile(rb"^([\r\n]+) *\d{1,6}\t$")


def build_universal_canon_lut(adapter: UniversalTokenizerAdapter) -> np.ndarray:
    """Maps JSON single/double-escaped tokens -> raw AND `cat -n` gutters (`\\n    43\\t`) -> `\\n`."""
    V = adapter.vocab_size
    pb = adapter.pb
    b2id: Dict[bytes, int] = {}
    for tid, b in enumerate(pb):
        if b and b not in b2id:
            b2id[b] = tid

    def unescape_once(b: bytes) -> bytes:
        if b"\\" not in b:
            return b
        out = bytearray()
        i, n = 0, len(b)
        while i < n:
            if b[i] == 92 and i + 1 < n:
                nx = b[i + 1]
                if nx == ord("n"):
                    out.append(10); i += 2; continue
                if nx == ord("t"):
                    out.append(9); i += 2; continue
                if nx == ord("r"):
                    out.append(13); i += 2; continue
                if nx in (34, 39, 92, 47):
                    out.append(nx); i += 2; continue
            out.append(b[i])
            i += 1
        return bytes(out)

    canon = np.arange(V, dtype=np.int64)
    for tid, b in enumerate(pb):
        if not b:
            continue
        mg = _GUTTER_BYTES_RE.match(b)
        if mg:
            nl_id = b2id.get(mg.group(1))
            if nl_id is not None:
                canon[tid] = nl_id
            continue
        u1 = unescape_once(b)
        u2 = unescape_once(u1)
        target = b2id.get(u2, b2id.get(u1))
        if target is not None:
            canon[tid] = target
    return canon


class UniversalToolArgsTagger:
    """Collision-free 9-category role + prequential/hindsight copy tagger for ANY vocab (`<= 16.7M`).

    Categories (`0..8`, shifted `+10` -> `10..18` when `ExtraRoleGate` is active on `extra/`):
      0: `tool_dead` / masked empty `{}` arguments (`0.0x` loss when `extra` `cat = 10`)
      1: `sys`        (system header/prompt)
      2: `user`       (user issue prompt)
      3: `think_dead` (`<think>` monologue never copied into later `<tool_args>`)
      4: `reply`      (assistant prose / `<|eot_id|>` boundary)
      5: `tc_shell`   (`<tool_call>` JSON envelope outside `"arguments"`)
      6: `args_synth` (novel `<tool_args>` token whose canonical 2-gram was NOT seen earlier)
      7: `args_copy`  (copied `<tool_args>` token whose canonical 2-gram WAS seen earlier)
      8: `copy_src`   (`<tool_response>` or `<think>` token matched by a strictly later `<tool_args>` 2-gram)
    """

    def __init__(self, adapter: UniversalTokenizerAdapter):
        self.adapter = adapter
        self.pb = adapter.pb
        self.pb_lens = adapter.pb_lens
        self.sh_id = adapter.token_to_id("<|start_header_id|>")
        self.eh_id = adapter.token_to_id("<|end_header_id|>")
        self.eot_id = adapter.token_to_id("<|eot_id|>")
        self.asst_ids = adapter.encode("assistant")
        self.user_ids = adapter.encode("user")
        self.sys_ids = adapter.encode("system")
        if adapter.is_copy_tiktok and hasattr(adapter.backend, "vocab_size"):
            # Reuse native canon_lut if available, else build universal
            self.canon_lut = build_universal_canon_lut(adapter)
        else:
            self.canon_lut = build_universal_canon_lut(adapter)
        self.enabled = (
            self.sh_id is not None
            and self.eh_id is not None
            and self.eot_id is not None
            and len(self.asst_ids) >= 1
        )

    @staticmethod
    def _match_role(ids: np.ndarray, p: int, role_ids: Sequence[int], eh_id: int) -> bool:
        rl = len(role_ids)
        if rl == 0 or p + 1 + rl >= len(ids):
            return False
        if ids[p + 1] != role_ids[0] or ids[p + 1 + rl] != eh_id:
            return False
        for k in range(1, rl):
            if ids[p + 1 + k] != role_ids[k]:
                return False
        return True

    def tag_session_slice(
        self, ids_no_eos: np.ndarray, c_lo: int = 0, c_hi: Optional[int] = None, demote_empty_args: bool = True
    ) -> np.ndarray:
        n_ids = len(ids_no_eos)
        if c_hi is None:
            c_hi = n_ids
        out_len = max(0, c_hi - c_lo)
        if out_len == 0:
            return np.zeros(0, dtype=np.uint8)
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

        for p_raw in sh_positions:
            p = int(p_raw)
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
                    arg_spans = []
                    empty_arg_spans = []
                    for m in _ARGS_B.finditer(b_raw, pos):
                        inner = m.group(1)[1:-1].strip()
                        if inner or not demote_empty_args:
                            arg_spans.append((m.start(1), m.end(1)))
                        else:
                            # Assign cat=0 (`0.0x` weight in extra cat=10 and non-scored in eval) to empty `{}` args!
                            empty_arg_spans.append((m.start(1), m.end(1)))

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
                    if empty_arg_spans:
                        es_arr = np.array([x[0] for x in empty_arg_spans], dtype=np.int64)
                        ee_arr = np.array([x[1] for x in empty_arg_spans], dtype=np.int64)
                        je = np.searchsorted(es_arr, last_b, side="right") - 1
                        is_empty = is_sc & (je >= 0) & (last_b < ee_arr[np.clip(je, 0, None)])
                        body_cat[is_empty] = 0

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

        # 24-bit shift in int64: collision-free for BOTH 32,768 (`CopyTikTok`) and 128,256 (`Marin/Llama-3`)!
        # Scope antecedent search strictly to `[c_lo, c_hi)` so `pos > 0` slices never tag out-of-window copies as `cat=7`.
        w_lo = max(0, int(c_lo))
        w_hi = min(n_ids, int(c_hi))
        arg_pos = np.flatnonzero(full_cat[w_lo:w_hi] == 6) + w_lo
        arg_pos = arg_pos[arg_pos >= (w_lo + 1)]
        if len(arg_pos) > 0 and (w_hi - w_lo) >= 2:
            ids64 = np.asarray(ids_no_eos[w_lo:w_hi], dtype=np.int64)
            canon_ids = self.canon_lut[ids64]
            bg_canon = (canon_ids[:-1] << 24) | canon_ids[1:]
            i_arg = (arg_pos - w_lo) - 1

            arg_keys = bg_canon[i_arg]
            uniq_keys, inv_arg = np.unique(arg_keys, return_inverse=True)
            U = len(uniq_keys)

            last_i_arg = np.full(U, -1, dtype=np.int64)
            np.maximum.at(last_i_arg, inv_arg, i_arg)

            idx_c = np.searchsorted(uniq_keys, bg_canon)
            hit_c = (idx_c < U) & (uniq_keys[np.minimum(idx_c, U - 1)] == bg_canon)
            q_c = np.flatnonzero(hit_c)
            u_c = idx_c[q_c]

            first_q = np.full(U, (w_hi - w_lo) + 1, dtype=np.int64)
            if len(q_c) > 0:
                np.minimum.at(first_q, u_c, q_c)

            is_copy = first_q[inv_arg] < i_arg
            full_cat[arg_pos[is_copy]] = 7

            occ_u = np.bincount(u_c, minlength=U)
            rare_u = occ_u <= 24
            src_tok_mask = np.zeros(w_hi - w_lo, dtype=bool)
            if len(q_c) > 0:
                valid_qc = q_c[(q_c < last_i_arg[u_c]) & rare_u[u_c]]
                src_tok_mask[valid_qc] = True
                src_tok_mask[valid_qc + 1] = True
            cat_slice = full_cat[w_lo:w_hi]
            cat_slice[src_tok_mask & ((cat_slice == 0) | (cat_slice == 3))] = 8

        return full_cat[c_lo:c_hi].copy()


@dataclass
class TargetProfile:
    sys_prompt: str
    tool_names: Set[str]
    bash_tool: str
    edit_tool: str
    finish_tool: str
    finish_has_args: bool
    uses_workspace_ver: bool
    has_think: bool
    tool_resp_is_json: bool
    truncation_marker: str
    cmd_4g_probs: Dict[str, float]


@dataclass
class SubsetInfo:
    name: str
    path: str
    family: str  # "native_oh" | "bash_json_twin" | "oh_norm_twin" | "rejected"
    src_bash_tool: str
    src_submit_tool: str
    has_testbed: bool
    has_empty_finish_args: bool
    json_resp_rate: float
    trunc_json_resp_rate: float
    obs_prefix_rate: float
    think_rate: float
    cmd_4g_kl: float
    res1_rate: float
    weight: float
    reason: str


def _update_cmd_4grams(cmd: str, counts: collections.Counter, limit: int = 256) -> None:
    s = " ".join(cmd.strip().split())[:limit]
    if len(s) < 4:
        return
    for i in range(len(s) - 3):
        counts[s[i : i + 4]] += 1


def _kl_4gram(target_probs: Dict[str, float], src_counts: collections.Counter, top_k: int = 512) -> float:
    tot = sum(src_counts.values())
    if tot < 64 or not target_probs:
        return 9.99
    q = {k: v / tot for k, v in src_counts.most_common(top_k)}
    vocab = set(target_probs.keys()) | set(q.keys())
    eps = 1e-6
    kl_pq = 0.0
    kl_qp = 0.0
    for g in vocab:
        p_i = target_probs.get(g, eps)
        q_i = q.get(g, eps)
        kl_pq += p_i * math.log(p_i / q_i)
        kl_qp += q_i * math.log(q_i / p_i)
    return 0.5 * (kl_pq + kl_qp)


def profile_target_corpus(train_dir: str, sample_docs: int = 64) -> TargetProfile:
    """Profiles `/data/train/sessions.jsonl.gz` in `< 0.5 s` with zero hardcoded schema assumptions."""
    sess_path = os.path.join(train_dir, "sessions.jsonl.gz")
    sys_counts: collections.Counter = collections.Counter()
    tool_counts: collections.Counter = collections.Counter()
    bash_candidates: collections.Counter = collections.Counter()
    edit_candidates: collections.Counter = collections.Counter()
    finish_candidates: collections.Counter = collections.Counter()
    finish_nonempty = 0
    finish_total = 0
    ws_ver_hits = 0
    think_hits = 0
    resp_json_hits = 0
    resp_total = 0
    trunc_counts: collections.Counter = collections.Counter()
    cmd_4g: collections.Counter = collections.Counter()
    n_seen = 0

    if os.path.isfile(sess_path):
        for raw in _open_gz_lines(sess_path):
            try:
                rec = json.loads(raw)
            except Exception:
                continue
            if rec.get("resolved") not in (1, True, None):
                continue
            text = rec.get("text") or ""
            if not text:
                continue
            n_seen += 1
            s_idx = text.find(SYS_HDR)
            if s_idx >= 0:
                b_start = s_idx + len(SYS_HDR)
                b_end = text.find(EOT, b_start, b_start + 32768)
                if b_end > b_start:
                    sys_counts[text[b_start:b_end]] += 1
            if "<think>" in text:
                think_hits += 1
            if re.search(r"/workspace/[A-Za-z0-9_.-]+__[A-Za-z0-9_.-]+__\d", text):
                ws_ver_hits += 1
            for mt in _TRUNC_MARKER_RE.finditer(text):
                trunc_counts[mt.group(1)] += 1
            for m in _TOOL_CALL_STR_RE.finditer(text):
                try:
                    tc = json.loads(m.group(1))
                except Exception:
                    continue
                tname = str(tc.get("name") or "")
                targs = tc.get("arguments")
                if not tname or not isinstance(targs, dict):
                    continue
                tool_counts[tname] += 1
                if "path" in targs and any(k in targs for k in ("command", "old_str", "file_text", "view_range")):
                    edit_candidates[tname] += 1
                elif "command" in targs and isinstance(targs.get("command"), str):
                    bash_candidates[tname] += 1
                    _update_cmd_4grams(targs["command"], cmd_4g)
                elif "message" in targs or tname in ("finish", "submit"):
                    finish_candidates[tname] += 1
                    finish_total += 1
                    if len(targs) > 0:
                        finish_nonempty += 1
            for m in _TOOL_RESP_STR_RE.finditer(text):
                body = m.group(1).lstrip()
                if body:
                    resp_total += 1
                    if body.startswith("{") and '"output"' in body[:240]:
                        resp_json_hits += 1
            if n_seen >= sample_docs:
                break

    sys_prompt = sys_counts.most_common(1)[0][0] if sys_counts else ""
    bash_tool = bash_candidates.most_common(1)[0][0] if bash_candidates else "execute_bash"
    edit_tool = edit_candidates.most_common(1)[0][0] if edit_candidates else "str_replace_editor"
    finish_tool = finish_candidates.most_common(1)[0][0] if finish_candidates else "finish"
    trunc_marker = (
        trunc_counts.most_common(1)[0][0]
        if trunc_counts
        else "[... Observation truncated due to length ...]"
    )
    tot_4g = max(1, sum(cmd_4g.values()))
    cmd_probs = {k: v / tot_4g for k, v in cmd_4g.most_common(512)}
    return TargetProfile(
        sys_prompt=sys_prompt,
        tool_names=set(tool_counts.keys()) or {bash_tool, edit_tool, finish_tool},
        bash_tool=bash_tool,
        edit_tool=edit_tool,
        finish_tool=finish_tool,
        finish_has_args=(finish_nonempty >= max(1, int(0.5 * finish_total))),
        uses_workspace_ver=(ws_ver_hits >= max(1, n_seen // 4)),
        has_think=(think_hits >= max(1, n_seen // 2)),
        tool_resp_is_json=(resp_json_hits >= max(1, resp_total // 2)),
        truncation_marker=trunc_marker,
        cmd_4g_probs=cmd_probs,
    )


def _probe_one_subset(args_tuple) -> SubsetInfo:
    name, path, prof, probe_res1, max_scan = args_tuple
    n_scanned = 0
    n_res1 = 0
    n_think = 0
    n_testbed = 0
    n_resp = 0
    n_resp_json = 0
    n_resp_trunc_json = 0
    n_resp_obs = 0
    n_finish = 0
    n_finish_empty = 0
    tool_counts: collections.Counter = collections.Counter()
    bash_counts: collections.Counter = collections.Counter()
    edit_counts: collections.Counter = collections.Counter()
    read_counts: collections.Counter = collections.Counter()
    split_edit_counts: collections.Counter = collections.Counter()
    submit_counts: collections.Counter = collections.Counter()
    cmd_4g: collections.Counter = collections.Counter()

    try:
        for raw in _open_gz_lines(path, chunk_bytes=1048576):
            n_scanned += 1
            if n_scanned > max_scan and n_res1 >= 4:
                break
            if n_scanned > max_scan * 4:
                break
            hdr_probe = raw if len(raw) <= 1024 else (raw[:512] + raw[-512:])
            if not _RESOLVED_1_RE.search(hdr_probe):
                continue
            try:
                rec = json.loads(raw)
            except Exception:
                continue
            if rec.get("resolved") not in (1, True):
                continue
            text = rec.get("text") or ""
            if not text:
                continue
            n_res1 += 1
            if "<think>" in text:
                n_think += 1
            if "/testbed" in text:
                n_testbed += 1
            for m in _TOOL_CALL_STR_RE.finditer(text):
                try:
                    tc = json.loads(m.group(1))
                except Exception:
                    continue
                tname = str(tc.get("name") or "")
                targs = tc.get("arguments")
                if not tname or not isinstance(targs, dict):
                    continue
                tool_counts[tname] += 1
                if "path" in targs and any(k in targs for k in ("command", "old_str", "file_text", "view_range", "new_str")):
                    edit_counts[tname] += 1
                elif ("file_path" in targs or "filePath" in targs) and any(
                    k in targs for k in ("old_string", "oldString", "new_string", "newString", "content")
                ):
                    split_edit_counts[tname] += 1
                elif ("file_path" in targs or "filePath" in targs) and "command" not in targs:
                    read_counts[tname] += 1
                elif "command" in targs and isinstance(targs.get("command"), str) and "path" not in targs:
                    bash_counts[tname] += 1
                    _update_cmd_4grams(targs["command"], cmd_4g)
                elif tname in ("submit", "finish") or ("message" in targs and len(targs) <= 2):
                    submit_counts[tname] += 1
                    n_finish += 1
                    if len(targs) == 0:
                        n_finish_empty += 1
            for m in _TOOL_RESP_STR_RE.finditer(text):
                body = m.group(1).lstrip()
                if not body:
                    continue
                n_resp += 1
                if body.startswith("{") and ('"output"' in body[:240] or '"output_head"' in body[:240]):
                    n_resp_json += 1
                    if '"output_head"' in body[:240]:
                        n_resp_trunc_json += 1
                elif body.startswith("OBSERVATION:"):
                    n_resp_obs += 1
            if prof.has_think and n_res1 >= 6 and n_think == 0:
                return SubsetInfo(
                    name, path, "rejected", "", "", bool(n_testbed), False,
                    0.0, 0.0, 0.0, 0.0, 9.99, n_res1 / max(1, n_scanned), 0.0, "low_think(0.00)"
                )
            if n_res1 >= probe_res1:
                break
    except Exception as exc:
        return SubsetInfo(name, path, "rejected", "", "", False, False, 0.0, 0.0, 0.0, 0.0, 9.99, 0.0, 0.0, f"err:{exc}")

    if n_res1 < 4:
        return SubsetInfo(
            name, path, "rejected", "", "", False, False, 0.0, 0.0, 0.0, 0.0, 9.99,
            n_res1 / max(1, n_scanned), 0.0, f"no_res1({n_res1}/{n_scanned})"
        )

    think_rate = n_think / float(n_res1)
    if prof.has_think and think_rate < 0.50:
        return SubsetInfo(
            name, path, "rejected", "", "", bool(n_testbed), False, 0.0, 0.0, 0.0, think_rate, 9.99,
            n_res1 / max(1, n_scanned), 0.0, f"low_think({think_rate:.2f})"
        )

    tot_calls = max(1, sum(tool_counts.values()))
    bash_share = sum(bash_counts.values()) / float(tot_calls)
    edit_share = sum(edit_counts.values()) / float(tot_calls)
    read_share = sum(read_counts.values()) / float(tot_calls)
    split_edit_share = sum(split_edit_counts.values()) / float(tot_calls)
    submit_share = sum(submit_counts.values()) / float(tot_calls)
    native_match = sum(v for k, v in tool_counts.items() if k in prof.tool_names) / float(tot_calls)
    compat_share = bash_share + edit_share + submit_share
    split_share = bash_share + read_share + split_edit_share + submit_share

    src_bash = bash_counts.most_common(1)[0][0] if bash_counts else ""
    src_submit = submit_counts.most_common(1)[0][0] if submit_counts else ""
    json_resp_rate = n_resp_json / float(max(1, n_resp))
    trunc_json_rate = n_resp_trunc_json / float(max(1, n_resp))
    obs_prefix_rate = n_resp_obs / float(max(1, n_resp))
    cmd_kl = _kl_4gram(prof.cmd_4g_probs, cmd_4g) if cmd_4g else 9.99
    res1_rate = n_res1 / float(max(1, n_scanned))
    has_testbed = (n_testbed / float(n_res1)) >= 0.30
    has_empty_finish = (n_finish > 0) and ((n_finish_empty / float(n_finish)) >= 0.30)

    family = "rejected"
    if native_match >= 0.80 and json_resp_rate < 0.50 and obs_prefix_rate < 0.50:
        family = "native_oh"
        reason = "native_extra_a_norm" if has_empty_finish else "native_schema"
    elif bash_share >= 0.85 and json_resp_rate >= 0.50:
        family = "bash_json_twin"
        reason = f"bash_json(kl={cmd_kl:.2f},trunc={trunc_json_rate:.2f})"
    elif compat_share >= 0.85 and json_resp_rate < 0.50 and obs_prefix_rate >= 0.30:
        family = "oh_norm_twin"
        reason = f"oh_norm(kl={cmd_kl:.2f})"
    elif (
        prof.edit_tool
        and bash_counts
        and (read_counts or split_edit_counts)
        and split_share >= 0.70
        and json_resp_rate < 0.50
        and obs_prefix_rate < 0.50
    ):
        family = "split_editor_twin"
        reason = f"split_editor(share={split_share:.2f},kl={cmd_kl:.2f})"
    else:
        reason = f"schema_mismatch(nat={native_match:.2f},compat={compat_share:.2f},split={split_share:.2f},kl={cmd_kl:.2f})"

    weight = 0.0
    if family != "rejected":
        weight = float(math.exp(-0.45 * min(cmd_kl, 4.0)))
        if family == "native_oh":
            weight *= 1.15
        elif family == "bash_json_twin":
            weight *= 1.08
        elif family == "split_editor_twin":
            weight *= 0.96
        else:
            weight *= 0.92

    return SubsetInfo(
        name=name,
        path=path,
        family=family,
        src_bash_tool=src_bash,
        src_submit_tool=src_submit,
        has_testbed=has_testbed,
        has_empty_finish_args=has_empty_finish,
        json_resp_rate=float(json_resp_rate),
        trunc_json_resp_rate=float(trunc_json_rate),
        obs_prefix_rate=float(obs_prefix_rate),
        think_rate=float(think_rate),
        cmd_4g_kl=float(cmd_kl),
        res1_rate=float(res1_rate),
        weight=weight,
        reason=reason,
    )


def discover_extra_subsets_ddp(
    extra_root: str,
    prof: TargetProfile,
    rank: int = 0,
    world: int = 1,
    dist_mod=None,
    families: str = "all",
    probe_res1: int = 16,
    max_scan: int = 120,
    return_all: bool = False,
) -> List[SubsetInfo]:
    """Collective-safe parallel discovery of `<extra_root>/*/sessions.jsonl.gz` (`~1.2 s` on 8 ranks)."""
    if not extra_root or not os.path.isdir(extra_root) or families == "none":
        return []
    paths = sorted(glob.glob(os.path.join(extra_root, "*", "sessions.jsonl.gz")))
    if not paths:
        return []

    w = max(1, int(world))
    my_tasks = [
        (os.path.basename(os.path.dirname(p)), p, prof, int(probe_res1), int(max_scan))
        for i, p in enumerate(paths)
        if (i % w) == int(rank)
    ]
    local_infos: List[SubsetInfo] = []
    try:
        if w == 1 and len(my_tasks) > 1:
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(my_tasks))) as ex:
                local_infos = list(ex.map(_probe_one_subset, my_tasks))
        else:
            local_infos = [_probe_one_subset(t) for t in my_tasks]
    except Exception:
        local_infos = []

    if dist_mod is not None and dist_mod.is_available() and dist_mod.is_initialized() and w > 1:
        gathered = [None for _ in range(w)]
        dist_mod.all_gather_object(gathered, local_infos)
        infos = [x for sub in gathered for x in (sub or [])]
    else:
        infos = local_infos

    if return_all:
        return sorted(infos, key=lambda s: s.name)

    allowed = {
        "native": {"native_oh"},
        "native+bash": {"native_oh", "bash_json_twin"},
        "bash_only": {"bash_json_twin"},
        "all": {"native_oh", "bash_json_twin", "oh_norm_twin"},
        "all13": {"native_oh", "bash_json_twin", "oh_norm_twin", "split_editor_twin"},
    }.get(families, {"native_oh", "bash_json_twin", "oh_norm_twin"})

    kept = [s for s in infos if s.family in allowed and s.weight > 0.0]
    kept.sort(key=lambda s: (-s.weight, s.cmd_4g_kl, s.name))
    return kept


def _make_json_tool_response_unwrapper(trunc_marker: str):
    """Unwraps BOTH `{"output": ...}` AND truncated `{"output_head": ..., "output_tail": ...}` JSON blocks!"""
    def _unwrap(match: re.Match) -> str:
        body = match.group(1)
        s = body.lstrip()
        if s.startswith("{"):
            try:
                obj = json.loads(s)
                if isinstance(obj, dict):
                    out = obj.get("output")
                    if isinstance(out, str):
                        return f"<tool_response>{out}</tool_response>"
                    head = obj.get("output_head")
                    tail = obj.get("output_tail")
                    if isinstance(head, str) or isinstance(tail, str):
                        h_s = head if isinstance(head, str) else ""
                        t_s = tail if isinstance(tail, str) else ""
                        if h_s and t_s:
                            sep_l = "" if h_s.endswith("\n") else "\n"
                            sep_r = "" if t_s.startswith("\n") else "\n"
                            return f"<tool_response>{h_s}{sep_l}{trunc_marker}{sep_r}{t_s}</tool_response>"
                        return f"<tool_response>{h_s or t_s}</tool_response>"
            except Exception:
                pass
        return match.group(0)
    return _unwrap


def _strip_obs_tool_response(match: re.Match) -> str:
    body = match.group(1)
    if body.startswith("OBSERVATION:\n"):
        return f"<tool_response>{body[13:]}</tool_response>"
    if body.startswith("\nOBSERVATION:\n"):
        return f"<tool_response>{body[14:]}</tool_response>"
    return match.group(0)


def _strip_terminal_submit_turn(text: str) -> str:
    first_asst = text.find(ASST_HDR)
    if first_asst < 0:
        return text
    idx = text.rfind(_SUBMIT_SENTINEL)
    if idx < first_asst:
        return text
    asst_start = text.rfind(ASST_HDR, first_asst, idx)
    if asst_start < first_asst:
        return text
    return text[:asst_start]


def _strip_tail_empty_terminal_turn(text: str) -> str:
    """Truncates ONLY trailing empty-args `finish{}` / `submit{}` assistant turn(s) with no subsequent `<tool_call>`.

    Preserves mid-trajectory post-submit review-and-fix loops (`c8..c12`, `-0.01630 BPB` 3/3 seeds per `sr-37`/`sr-38`),
    while `UniversalToolArgsTagger` masks any remaining mid-trajectory empty `{}` args to `cat = 0` (`w = 0.0`).
    """
    first_asst = text.find(ASST_HDR)
    if first_asst < 0:
        return text
    while True:
        last_m = None
        for m in _EMPTY_TERM_CALL_RE.finditer(text, first_asst):
            last_m = m
        if last_m is None or "<tool_call>" in text[last_m.end():]:
            break
        asst_start = text.rfind(ASST_HDR, first_asst, last_m.start())
        if asst_start <= first_asst:
            break
        text = text[:asst_start]
    return text


def _strip_user_sentinel_instructions(text: str) -> str:
    """Excises off-policy `<instructions>...</instructions>` harness boilerplate containing the bash submit sentinel."""
    u = text.find(USER_HDR)
    if u < 0:
        return text
    u_end = text.find(EOT, u)
    if u_end <= u:
        return text
    u_body = text[u:u_end]
    if "<instructions>" not in u_body or _SUBMIT_SENTINEL not in u_body:
        return text

    def _drop_if_sentinel(m: re.Match) -> str:
        return "\n" if _SUBMIT_SENTINEL in m.group(0) else m.group(0)

    cleaned = _INSTR_BLOCK_RE.sub(_drop_if_sentinel, u_body)
    return text[:u] + cleaned + text[u_end:]


_XML_VIEW_RESP_RE = re.compile(
    r"^\s*<path>([^<\n]+)</path>\s*<type>file</type>\s*<content>\n?(.*?)\n?</content>",
    re.S,
)
_COLON_LINE_RE = re.compile(r"(?m)^(\d{1,6}): ?")
_TAB_LINE_RE = re.compile(r"(?m)^(\d{1,6})\t")


def _make_split_editor_call_transducer(prof: TargetProfile):
    """Generic schema transducer mapping split Bash/Read/Edit/Write calls -> target `prof.bash_tool`/`prof.edit_tool`."""
    bash_nm = prof.bash_tool or "execute_bash"
    edit_nm = prof.edit_tool or "str_replace_editor"

    def _sub(match: re.Match) -> str:
        raw = match.group(1)
        try:
            tc = json.loads(raw)
        except Exception:
            return match.group(0)
        if not isinstance(tc, dict):
            return match.group(0)
        targs = tc.get("arguments")
        if not isinstance(targs, dict):
            return match.group(0)

        p_val = targs.get("file_path") if "file_path" in targs else targs.get("filePath")
        if isinstance(p_val, str) and p_val:
            old_val = targs.get("old_string") if "old_string" in targs else targs.get("oldString")
            new_val = targs.get("new_string") if "new_string" in targs else targs.get("newString")
            if isinstance(old_val, str) and isinstance(new_val, str):
                out_tc = {
                    "name": edit_nm,
                    "arguments": {
                        "command": "str_replace",
                        "path": p_val,
                        "old_str": old_val,
                        "new_str": new_val,
                    },
                }
                return f"<tool_call>\n{json.dumps(out_tc, ensure_ascii=False)}\n</tool_call>"
            content_val = targs.get("content")
            if isinstance(content_val, str):
                out_tc = {
                    "name": edit_nm,
                    "arguments": {
                        "command": "create",
                        "path": p_val,
                        "file_text": content_val,
                    },
                }
                return f"<tool_call>\n{json.dumps(out_tc, ensure_ascii=False)}\n</tool_call>"
            if "command" not in targs:
                v_args: Dict[str, Any] = {"command": "view", "path": p_val}
                off = targs.get("offset")
                lim = targs.get("limit")
                if isinstance(off, int) or isinstance(lim, int):
                    s_ln = max(1, int(off)) if isinstance(off, int) else 1
                    e_ln = (s_ln + int(lim) - 1) if (isinstance(lim, int) and int(lim) > 0) else -1
                    v_args["view_range"] = [s_ln, e_ln]
                out_tc = {"name": edit_nm, "arguments": v_args}
                return f"<tool_call>\n{json.dumps(out_tc, ensure_ascii=False)}\n</tool_call>"
            return match.group(0)

        cmd_val = targs.get("command")
        if isinstance(cmd_val, str) and "path" not in targs:
            out_tc = {"name": bash_nm, "arguments": {"command": cmd_val}}
            return f"<tool_call>\n{json.dumps(out_tc, ensure_ascii=False)}\n</tool_call>"
        return match.group(0)

    return _sub


def _transduce_split_editor_resp(match: re.Match) -> str:
    """Aligns split-editor file-view responses (`1\\t...` or `<path>...<content>1: ...`) to 6-wide `cat -n` gutters."""
    body = match.group(1)
    mx = _XML_VIEW_RESP_RE.match(body)
    if mx is not None:
        fpath = mx.group(1).strip()
        inner = mx.group(2)
        if _COLON_LINE_RE.match(inner):
            inner = _COLON_LINE_RE.sub(lambda m: f"{int(m.group(1)):6d}\t", inner)
        return f"<tool_response>Here's the result of running `cat -n` on {fpath}:\n{inner}</tool_response>"
    if _TAB_LINE_RE.match(body):
        aligned = _TAB_LINE_RE.sub(lambda m: f"{int(m.group(1)):6d}\t", body)
        return f"<tool_response>{aligned}</tool_response>"
    return match.group(0)


def extract_user_prompt_crc32(text: str) -> int:
    """Fast O(1) CRC32 of the first user prompt (0 if absent), for duplicate-task capping."""
    u0 = text.find(USER_HDR)
    if u0 < 0:
        return 0
    s = u0 + len(USER_HDR)
    e = text.find(EOT, s, s + 8192)
    if e <= s:
        e = min(len(text), s + 2048)
    chunk = text[s:e].strip()
    if len(chunk) < 16:
        return 0
    return (zlib.crc32(chunk[:2048].encode("utf-8", "ignore")) & 0xFFFFFFFF) or 1


def truncate_repetitive_tool_loop(text: str, max_repeats: int = 3) -> str:
    """Truncate Period-1 [A,A,A] or Period-2 [A,B,A,B,A,B] verbatim `<tool_call>` loops cleanly at turn boundary."""
    if max_repeats <= 1 or "<tool_call>" not in text:
        return text
    calls = []
    pos = 0
    while True:
        s = text.find("<tool_call>", pos)
        if s < 0:
            break
        e = text.find("</tool_call>", s + 11)
        if e < 0:
            break
        body = text[s + 11 : e].strip()
        h = zlib.crc32(body.encode("utf-8", "ignore")) & 0xFFFFFFFF
        calls.append((s, h))
        pos = e + 12
    n = len(calls)
    if n < max_repeats:
        return text
    cut_pos = -1
    p1_run = 1
    for i in range(1, n):
        if calls[i][1] == calls[i - 1][1]:
            p1_run += 1
            if p1_run >= max_repeats:
                cut_pos = calls[i][0]
                break
        else:
            p1_run = 1
    if cut_pos < 0 and n >= 2 * max_repeats:
        # Period-2 [A, B, A, B, A, B] with A != B
        p2_run = 1
        for i in range(3, n, 1):
            if calls[i][1] == calls[i - 2][1] and calls[i - 1][1] == calls[i - 3][1] and calls[i][1] != calls[i - 1][1]:
                p2_run += 1
                if p2_run >= 2 * max_repeats - 2:
                    cut_pos = calls[i - 1][0]
                    break
            else:
                p2_run = 1
    if cut_pos < 0:
        return text
    turn_s = text.rfind(ASST_HDR, 0, cut_pos)
    if turn_s > 0:
        return text[:turn_s]
    return text


def normalize_extra_session(
    text: str,
    repo: str,
    repo_key: str,
    info: SubsetInfo,
    prof: TargetProfile,
) -> str:
    """Deterministic `ExtraANorm` + `OpenHandsBashNorm` + `OpenHandsNorm` aligning extra sessions to `/data/train`."""
    if not text:
        return text

    # 1. Swap system prompt -> target system prompt (`SysBodyMacro` 1-token hit + header alignment)
    sys_swapped = False
    if prof.sys_prompt:
        s = text.find(SYS_HDR)
        if s >= 0:
            body_s = s + len(SYS_HDR)
            body_e = text.find(EOT, body_s, body_s + 32768)
            if body_e > body_s and text[body_s:body_e] != prof.sys_prompt:
                text = text[:body_s] + prof.sys_prompt + text[body_e:]
                sys_swapped = True

    # 2. Native OpenHands (`b4, b3, b1, a`): rewrite `/workspace/<repo>` -> `/workspace/<org>__<repo>__1.0` when needed
    if info.family == "native_oh":
        if (sys_swapped or info.has_empty_finish_args) and prof.uses_workspace_ver and "/workspace/" in text:
            ws_slug = workspace_slug_from_meta(repo, repo_key)
            short_repo = (
                repo.rsplit("/", 1)[-1]
                if "/" in repo
                else (repo_key.rsplit("__", 1)[-1] if "__" in repo_key else repo_key.rsplit("_", 1)[-1])
            )
            if short_repo and ws_slug and short_repo != ws_slug:
                old_ws = f"/workspace/{short_repo}"
                new_ws = f"/workspace/{ws_slug}"
                if old_ws in text and new_ws not in text:
                    for suf in ("/", '"', "'", " ", "\n", "\\", ")", ":", ";"):
                        text = text.replace(old_ws + suf, new_ws + suf)
        if prof.finish_has_args:
            text = _strip_tail_empty_terminal_turn(text)
        return text

    # 3. Align tool names (`"bash" -> "execute_bash"`, `"submit" -> "finish"`)
    if info.src_bash_tool and info.src_bash_tool != prof.bash_tool:
        text = text.replace(f'{{"name": "{info.src_bash_tool}", ', f'{{"name": "{prof.bash_tool}", ')
        text = text.replace(f'{{"name":"{info.src_bash_tool}",', f'{{"name":"{prof.bash_tool}",')
    if info.src_submit_tool and info.src_submit_tool != prof.finish_tool and info.src_submit_tool != info.src_bash_tool:
        text = text.replace(f'{{"name": "{info.src_submit_tool}", ', f'{{"name": "{prof.finish_tool}", ')
        text = text.replace(f'{{"name":"{info.src_submit_tool}",', f'{{"name":"{prof.finish_tool}",')

    # 4. Align `/testbed` -> `/workspace/<org>__<repo>__1.0`
    if info.has_testbed and prof.uses_workspace_ver and "/testbed" in text:
        ws = f"/workspace/{workspace_slug_from_meta(repo, repo_key)}"
        text = text.replace("/testbed", ws)

    # 4b. Generic split-editor transduction (`Bash/Read/Edit/Write` -> `prof.bash_tool` / `prof.edit_tool` + `cat -n`)
    if info.family == "split_editor_twin":
        text = _TOOL_CALL_STR_RE.sub(_make_split_editor_call_transducer(prof), text)
        text = _TOOL_RESP_STR_RE.sub(_transduce_split_editor_resp, text)
        if prof.finish_has_args:
            text = _strip_tail_empty_terminal_turn(text)
        return text

    # 5. Unwrap JSON `{"output": ...}` + `{"output_head": ..., "output_tail": ...}` OR `OBSERVATION:\n`
    if info.json_resp_rate >= 0.50 and not prof.tool_resp_is_json:
        text = _TOOL_RESP_STR_RE.sub(_make_json_tool_response_unwrapper(prof.truncation_marker), text)
    elif info.obs_prefix_rate >= 0.30:
        text = _TOOL_RESP_STR_RE.sub(_strip_obs_tool_response, text)

    # 6. Strip synthetic terminal `COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` turn + user-turn sentinel `<instructions>`
    if _SUBMIT_SENTINEL in text:
        text = _strip_terminal_submit_turn(text)
        text = _strip_user_sentinel_instructions(text)

    # 7. Strip ONLY a trailing empty-args `finish{}` / `submit{}` turn (preserves post-submit review loops)
    if prof.finish_has_args:
        text = _strip_tail_empty_terminal_turn(text)

    return text


@dataclass
class TrainCorpusMeta:
    n_docs: int
    resolved: np.ndarray        # int8 [N]: 1, 0, or -1
    repo_canon: List[str]       # len N canonical repo strings
    languages: List[str]        # len N lowercase language strings
    prompt_hashes: np.ndarray   # int64 [N] user-prompt hashes (`0` if unavailable)
    all_repos_canon: Set[str]
    res1_repos_canon: Set[str]
    res0_only_repos_canon: Set[str]
    hold_repos_canon: Set[str]
    hold_doc_indices: List[int]
    hold_prompt_hashes: Set[int]


def scan_train_metadata_exact(
    train_dir: str,
    n_expected: int = 0,
    holdout_docs: int = 24,
    seed: int = 0,
    timeout_s: float = 120.0,
) -> TrainCorpusMeta:
    """Zero-allocation byte-header scanner over `sessions.jsonl.gz` (`48,035/48,035` exact parity)."""
    t0 = time.perf_counter()
    sess_path = os.path.join(train_dir, "sessions.jsonl.gz")
    resolved_list: List[int] = []
    repo_canon_list: List[str] = []
    lang_list: List[str] = []
    phash_list: List[int] = []

    def _emit_hdr(hb: bytes):
        mr = _RESOLVED_ANY_RE.search(hb[:640])
        if mr:
            v = mr.group(1)
            rv = 1 if v in (b"1", b"true") else (0 if v in (b"0", b"false") else -1)
        else:
            rv = -1
        mp = _REPO_KEY_BYTES_RE.search(hb[:640]) or _REPO_BYTES_RE.search(hb[:640])
        rp = canon_repo(mp.group(1).decode("utf-8", "ignore")) if mp else ""
        ml = _LANG_BYTES_RE.search(hb[:640])
        lg = ml.group(1).decode("ascii", "ignore").strip().lower() if ml else "unk"
        ph = prompt_hash64_bytes(hb)
        resolved_list.append(rv)
        repo_canon_list.append(rp)
        lang_list.append(lg)
        phash_list.append(ph)

    if os.path.isfile(sess_path):
        HDR_CAP = 12288  # captures metadata + system prompt + user prompt header for `prompt_hash64_bytes`
        in_hdr = True
        hdr_buf = bytearray()
        try:
            import pyarrow as pa
            try:
                s_ctx = pa.input_stream(sess_path, compression="gzip", buffer_size=16 * 1048576)
            except TypeError:
                s_ctx = pa.input_stream(sess_path, compression="gzip")
            with s_ctx as stream:
                while True:
                    if time.perf_counter() - t0 > timeout_s:
                        break
                    chunk = stream.read(8 * 1048576)
                    if not chunk:
                        break
                    pos = 0
                    clen = len(chunk)
                    while pos < clen:
                        nl = chunk.find(b"\n", pos)
                        if in_hdr:
                            end = nl if nl >= 0 else clen
                            take = min(end - pos, HDR_CAP - len(hdr_buf))
                            if take > 0:
                                hdr_buf.extend(chunk[pos : pos + take])
                            if nl >= 0:
                                if hdr_buf:
                                    _emit_hdr(bytes(hdr_buf))
                                    hdr_buf.clear()
                                pos = nl + 1
                            else:
                                if len(hdr_buf) >= HDR_CAP:
                                    _emit_hdr(bytes(hdr_buf))
                                    hdr_buf.clear()
                                    in_hdr = False
                                break
                        else:
                            if nl >= 0:
                                in_hdr = True
                                pos = nl + 1
                            else:
                                break
            if hdr_buf:
                _emit_hdr(bytes(hdr_buf))
        except Exception:
            pass

    if n_expected > 0 and len(resolved_list) != n_expected:
        # Pad or trim safely so length matches `offsets.npy`
        if len(resolved_list) < n_expected:
            pad_n = n_expected - len(resolved_list)
            resolved_list.extend([-1] * pad_n)
            repo_canon_list.extend([""] * pad_n)
            lang_list.extend(["unk"] * pad_n)
            phash_list.extend([0] * pad_n)
        else:
            resolved_list = resolved_list[:n_expected]
            repo_canon_list = repo_canon_list[:n_expected]
            lang_list = lang_list[:n_expected]
            phash_list = phash_list[:n_expected]

    n_docs = len(resolved_list)
    res_arr = np.asarray(resolved_list, dtype=np.int8)
    ph_arr = np.asarray(phash_list, dtype=np.int64)

    all_repos = {r for r in repo_canon_list if r}
    res1_repos = {r for r, rv in zip(repo_canon_list, resolved_list) if r and rv == 1}
    res0_only_repos = all_repos - res1_repos

    # Select repo-disjoint `resolved == 1` validation holdout mirroring `heldout/dev successful only`
    rng = np.random.default_rng(int(seed) + 202601)
    repo_to_res1_docs: Dict[str, List[int]] = collections.defaultdict(list)
    for idx, (r, rv) in enumerate(zip(repo_canon_list, resolved_list)):
        if r and rv == 1:
            repo_to_res1_docs[r].append(idx)
    cand_repos = sorted(r for r, ds in repo_to_res1_docs.items() if 1 <= len(ds) <= 8)
    rng.shuffle(cand_repos)
    hold_repos: Set[str] = set()
    hold_docs: List[int] = []
    for r in cand_repos:
        if len(hold_docs) >= holdout_docs:
            break
        hold_repos.add(r)
        hold_docs.append(repo_to_res1_docs[r][0])
    hold_phashes = {int(ph_arr[i]) for i in hold_docs if int(ph_arr[i]) != 0}

    return TrainCorpusMeta(
        n_docs=n_docs,
        resolved=res_arr,
        repo_canon=repo_canon_list,
        languages=lang_list,
        prompt_hashes=ph_arr,
        all_repos_canon=all_repos,
        res1_repos_canon=res1_repos,
        res0_only_repos_canon=res0_only_repos,
        hold_repos_canon=hold_repos,
        hold_doc_indices=sorted(hold_docs),
        hold_prompt_hashes=hold_phashes,
    )


def compute_tmsars_doc_weights(
    meta: TrainCorpusMeta,
    doc_tok_lens: np.ndarray,
    zero_arg_mask: Optional[np.ndarray] = None,
    res0_rel: float = 0.16,
    repo_alpha: float = 0.50,
    dup_rel: float = 0.22,
    lang_temp: float = 0.35,
) -> np.ndarray:
    """Computes `TM-SARS` `(lang, resolved)` + repo-breadth + `0`-arg filtered document sampling weights."""
    N = meta.n_docs
    if N == 0:
        return np.zeros(0, dtype=np.float64)

    w = np.ones(N, dtype=np.float64)
    # 1. Exclude validation holdout repos & `0`-arg dead sessions
    if meta.hold_repos_canon:
        for i, r in enumerate(meta.repo_canon):
            if r and r in meta.hold_repos_canon:
                w[i] = 0.0
    for i in meta.hold_doc_indices:
        if 0 <= i < N:
            w[i] = 0.0
    if zero_arg_mask is not None and len(zero_arg_mask) == N:
        w[np.asarray(zero_arg_mask, dtype=bool)] = 0.0

    # 2. Outcome weighting (`resolved == 0` downweighted to `res0_rel`)
    w[meta.resolved == 0] *= float(res0_rel)

    # 3. `TM-SARS` multilingual `resolved == 1` rescue:
    #    In `/data/train`, non-Python `res=1` sessions are underrepresented (`rust` 85 vs 2359 `res=0`,
    #    `java` 59 vs 1182). Boost scarce `res=1` languages gently (`(target_share / res1_share)^lang_temp`).
    lang_tot: collections.Counter = collections.Counter()
    lang_res1: collections.Counter = collections.Counter()
    for i in range(N):
        if w[i] <= 0.0:
            continue
        lg = meta.languages[i] or "unk"
        lang_tot[lg] += 1
        if meta.resolved[i] == 1:
            lang_res1[lg] += 1
    tot_all = max(1, sum(lang_tot.values()))
    tot_r1 = max(1, sum(lang_res1.values()))
    lang_res1_boost: Dict[str, float] = {}
    for lg, c_all in lang_tot.items():
        p_all = c_all / float(tot_all)
        p_r1 = max(1e-5, lang_res1.get(lg, 0) / float(tot_r1))
        boost = (p_all / p_r1) ** float(lang_temp)
        lang_res1_boost[lg] = float(min(2.4, max(0.85, boost)))
    for i in range(N):
        if w[i] > 0.0 and meta.resolved[i] == 1:
            w[i] *= lang_res1_boost.get(meta.languages[i] or "unk", 1.0)

    # 4. Sublinear repo-breadth equalization (`count(repo)^(-repo_alpha)`)
    repo_counts: collections.Counter = collections.Counter(
        r for i, r in enumerate(meta.repo_canon) if r and w[i] > 0.0
    )
    for i, r in enumerate(meta.repo_canon):
        if w[i] > 0.0 and r and repo_counts[r] > 1:
            w[i] *= float(repo_counts[r]) ** (-float(repo_alpha))

    # 5. Duplicate user-prompt downweighting
    ph_counts: collections.Counter = collections.Counter(
        int(ph) for i, ph in enumerate(meta.prompt_hashes) if int(ph) != 0 and w[i] > 0.0
    )
    for i, ph in enumerate(meta.prompt_hashes):
        ph_i = int(ph)
        if w[i] > 0.0 and ph_i != 0 and ph_counts[ph_i] > 1:
            w[i] *= float(dup_rel) + (1.0 - float(dup_rel)) / float(ph_counts[ph_i])

    # 6. Mild length sublinearity (`> 48K` giant thrash traces don't monopolize token budget)
    lens = np.maximum(64.0, np.asarray(doc_tok_lens[:N], dtype=np.float64))
    w *= np.minimum(1.0, (49152.0 / lens) ** 0.25)

    s = w.sum()
    return (w / s) if s > 0.0 else (np.ones(N, dtype=np.float64) / max(1, N))


def compute_curriculum_schedule(
    frac: float,
    p_extra_start: float = 0.24,
    p_extra_end_plateau: float = 0.16,
    ramp_in_end: float = 0.04,
    anneal_start: float = 0.58,
    anneal_end: float = 0.76,
    res0_base: float = 0.16,
    res0_cooldown: float = 0.04,
) -> Tuple[float, float]:
    """Returns `(p_extra, cur_res0_rel)` implementing `Res1-Target-Cooldown` over `[anneal_start, anneal_end]`.

    - `[0.00, anneal_start]`: `p_extra` glides from `p_extra_start -> p_extra_end_plateau`; `res0_rel = res0_base`.
    - `[anneal_start, anneal_end]`: `p_extra -> 0.00` (cosine) AND `res0_rel -> res0_cooldown` (`0.04`).
    - `[anneal_end, 1.00]`: `0%` extra + `96%+` `resolved == 1`-enriched `/data/train` for post-extra SWA/PEMA!
    """
    f = float(min(1.0, max(0.0, frac)))
    if p_extra_start <= 0.0 or f >= anneal_end:
        p_ex = 0.0
    elif f < ramp_in_end and ramp_in_end > 0.0:
        p_ex = p_extra_start * (f / ramp_in_end)
    elif f <= anneal_start:
        u0 = (f - ramp_in_end) / max(1e-6, anneal_start - ramp_in_end)
        p_ex = p_extra_start + (p_extra_end_plateau - p_extra_start) * min(1.0, max(0.0, u0))
    else:
        u = (f - anneal_start) / max(1e-6, anneal_end - anneal_start)
        p_ex = 0.5 * p_extra_end_plateau * (1.0 + math.cos(math.pi * min(1.0, max(0.0, u))))

    if f <= anneal_start:
        cur_res0 = res0_base
    elif f >= anneal_end:
        cur_res0 = res0_cooldown
    else:
        u = (f - anneal_start) / max(1e-6, anneal_end - anneal_start)
        cur_res0 = res0_base + (res0_cooldown - res0_base) * (0.5 * (1.0 - math.cos(math.pi * u)))
    return float(p_ex), float(cur_res0)


def build_20cat_weight_lut(
    frac: float,
    w_args_synth: float = 1.24,
    w_args_copy: float = 0.96,
    w_copy_src: float = 0.42,
    w_tc_shell: float = 0.36,
    w_reply: float = 0.28,
    w_think: float = 0.20,
    w_user: float = 0.28,
    w_sys: float = 0.04,
    w_tool: float = 0.11,
    anneal_start: float = 0.68,
    anneal_min: float = 0.15,
    extra_ctx_scale: float = 0.35,
) -> np.ndarray:
    """20-category loss weight LUT (`0..9` primary `/data/train`, `10..19` `ExtraRoleGate` `/data/train/extra/`).

    Notice `lut[10] = 0.0`: empty `{}` `finish` arguments in `extra/a` (tagged `0 -> +10 = 10`) get exact `0.0` loss!
    """
    if frac <= anneal_start:
        ctx_mult = 1.0
    else:
        u = min(1.0, max(0.0, (frac - anneal_start) / max(1e-6, 1.0 - anneal_start)))
        ctx_mult = anneal_min + 0.5 * (1.0 - anneal_min) * (1.0 + math.cos(math.pi * u))

    lut = np.zeros(24, dtype=np.float32)
    # Primary `/data/train` categories (`0..8`)
    lut[0] = w_tool * ctx_mult
    lut[1] = w_sys * ctx_mult
    lut[2] = w_user * ctx_mult
    lut[3] = w_think * ctx_mult
    lut[4] = w_reply * ctx_mult
    lut[5] = w_tc_shell * ctx_mult
    lut[6] = w_args_synth
    lut[7] = w_args_copy
    lut[8] = w_copy_src * max(ctx_mult, 0.50)
    lut[9] = w_args_synth

    # `ExtraRoleGate` (`10..19`): `10` = `0.0` (masked empty `{}` / dead stdout), off-policy `<think>`/`<reply>` damped,
    # while normalized `<tool_args>` (`16, 17`) & `copy_src` (`18`) retain full transfer weight!
    es = float(extra_ctx_scale) * ctx_mult
    lut[10] = 0.0
    lut[11] = w_sys * es * 0.5
    lut[12] = w_user * es
    lut[13] = w_think * es * 0.5
    lut[14] = w_reply * es * 0.5
    lut[15] = w_tc_shell * es
    lut[16] = w_args_synth
    lut[17] = w_args_copy
    lut[18] = w_copy_src * max(ctx_mult, 0.50)
    lut[19] = w_args_synth
    return lut


def is_ctx_floor_category_mask(cats_target: np.ndarray) -> np.ndarray:
    """Boolean mask of tokens eligible for `CtxFloor(tau_ctx=0.35)`: strictly primary context `(0..5, 8)`.

    NEVER applies loss floor to `<tool_args>` (`6, 7, 9`) or `extra/` (`10..19`) so Bayes calibration on
    scored `<tool_args>` stays 100% unbiased while context gradient collapse (`mem_gap`) is prevented!
    """
    c = np.asarray(cats_target)
    return ((c <= 5) | (c == 8))


@dataclass
class _SlabHandle:
    slab_id: str
    subset: str
    family: str
    weight: float
    n_docs: int
    n_toks: int
    r01_frac: float
    toks: np.ndarray
    cats: np.ndarray
    offs: np.ndarray


class ExtraRepoNoveltyStreamer:
    """Collective-Safe Background `/data/train/extra/*` Streamer with `RNPM` + FA3-Safe Packing.

    Upgrades over prior streamers:
      1. Supports BOTH `uint16` (`CopyTikTok` 32K) AND `uint32` (`Marin/Llama-3` 128K `Inkling 2 Mini`)!
      2. Unwraps BOTH `{"output": ...}` AND `{"output_head": ..., "output_tail": ...}` (`42.5%` of `c5`)!
      3. Masks empty `{}` `finish` args in `extra/a` to `cat = 0 -> 10` (`0.0x` loss weight)!
      4. `RNPM` Repo-Novelty Priority: accepts `100%` of `R0` (new unseen repos) + `100%` of `R1` (rescued
         `res0`-only multilingual repos) across the FULL file to EOF, while thinning `R2` (`already_res1`)
         uniformly via `zlib.crc32` (`r2_keep_prob = 0.22`) AND deduplicating `R2` user-issue prompt hashes!
      5. Uses sparse `_pad_tail_2048` EOS tail padding + `ctx_warmup` & `orphan_damp` on cropped windows!
    """

    def __init__(
        self,
        subsets: Sequence[SubsetInfo],
        prof: TargetProfile,
        adapter: UniversalTokenizerAdapter,
        tagger: UniversalToolArgsTagger,
        hold_repos_canon: Set[str],
        hold_prompt_hashes: Set[int],
        train_all_repos_canon: Set[str],
        train_res0_only_canon: Set[str],
        slab_dir: str,
        rank: int = 0,
        world: int = 1,
        seed: int = 0,
        slab_target_toks: int = 2_500_000,
        max_total_toks: int = 480_000_000,
        r2_keep_prob: float = 0.22,
        encode_batch_size: int = 16,
        role_gate: bool = True,
        ctx_warmup: int = 128,
        orphan_damp: bool = True,
        orphan_prefix: int = 4096,
        antiloop_k: int = 3,
        prompt_cap: int = 2,
    ):
        self.subsets = list(subsets)
        self.prof = prof
        self.adapter = adapter
        self.tagger = tagger
        self.hold_repos_canon = set(hold_repos_canon)
        self.hold_prompt_hashes = set(hold_prompt_hashes)
        self.train_all_repos_canon = set(train_all_repos_canon)
        self.train_res0_only_canon = set(train_res0_only_canon)
        self.slab_dir = str(slab_dir)
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.seed = int(seed)
        self.role_gate = bool(role_gate)
        self.demote_empty_args = bool(prof.finish_has_args)
        self.slab_target_toks = int(max(32768, slab_target_toks))
        self.max_rank_toks = int(max(131072, max_total_toks // self.world))
        self.r2_thresh = int(round(min(1.0, max(0.0, float(r2_keep_prob))) * 0xFFFFFFFF))
        self.encode_batch_size = max(1, int(encode_batch_size))
        self.ctx_warmup = max(0, int(ctx_warmup))
        self.orphan_damp = bool(orphan_damp)
        self.orphan_prefix = max(0, int(orphan_prefix))
        self.antiloop_k = int(antiloop_k)
        self.prompt_cap = int(prompt_cap)

        self.bos_id = int(adapter.bos_id)
        self.eos_id = int(adapter.eos_id)
        self.tok_dtype = adapter.tok_dtype

        self._stop_evt = threading.Event()
        self._thr: Optional[threading.Thread] = None
        self._slabs: List[_SlabHandle] = []
        self._slab_ids: Set[str] = set()
        self._slab_lock = threading.RLock()
        self._slab_weights = np.zeros(0, dtype=np.float64)
        self._seen_r2_prompts: Set[int] = set()
        self._sys_prompt_counts: Dict[int, int] = {}

        self.total_local_docs = 0
        self.total_local_toks = 0
        self.total_local_r0 = 0
        self.total_local_r1 = 0
        self.total_local_r2 = 0
        self.total_local_holdout_blocked = 0
        self.total_local_dup_blocked = 0
        self._assign_subsets()

    def _assign_subsets(self):
        self._assigned: List[Tuple[SubsetInfo, int, int]] = []
        n = len(self.subsets)
        if n == 0:
            return
        if n >= self.world:
            for i, info in enumerate(self.subsets):
                if i % self.world == self.rank:
                    self._assigned.append((info, 1, 0))
        else:
            info = self.subsets[self.rank % n]
            group_ranks = [r for r in range(self.world) if (r % n) == (self.rank % n)]
            self._assigned.append((info, len(group_ranks), group_ranks.index(self.rank)))

    def start(self):
        if not self._assigned or self._thr is not None:
            return
        os.makedirs(self.slab_dir, exist_ok=True)
        self._thr = threading.Thread(target=self._worker_loop, name=f"gb_extra_r{self.rank}", daemon=True)
        self._thr.start()

    def stop(self):
        self._stop_evt.set()
        if self._thr is not None:
            self._thr.join(timeout=3.0)
            self._thr = None

    def cleanup(self):
        self.stop()
        if self.rank == 0 and self.slab_dir and os.path.isdir(self.slab_dir):
            shutil.rmtree(self.slab_dir, ignore_errors=True)

    def _write_slab(
        self,
        seq_id: int,
        info: SubsetInfo,
        tok_chunks: List[np.ndarray],
        cat_chunks: List[np.ndarray],
        n_r01: int,
    ):
        if not tok_chunks:
            return
        offs = np.empty((len(tok_chunks), 2), dtype=np.int64)
        cur = 0
        for i, arr in enumerate(tok_chunks):
            L = len(arr)
            offs[i, 0] = cur
            offs[i, 1] = cur + L
            cur += L
        toks_all = np.concatenate(tok_chunks)
        cats_all = np.concatenate(cat_chunks)
        slab_id = f"r{self.rank:02d}_{seq_id:04d}_{info.name}"
        base = os.path.join(self.slab_dir, slab_id)
        np.save(base + ".tok.npy", toks_all)
        np.save(base + ".cat.npy", cats_all)
        np.save(base + ".off.npy", offs)
        meta = {
            "slab_id": slab_id,
            "subset": info.name,
            "family": info.family,
            "weight": float(info.weight),
            "n_docs": int(len(tok_chunks)),
            "n_toks": int(cur),
            "r01_frac": float(n_r01 / max(1, len(tok_chunks))),
        }
        tmp_meta = base + ".meta.tmp"
        fin_meta = base + ".meta.json"
        with open(tmp_meta, "w", encoding="utf-8") as f:
            json.dump(meta, f)
        os.replace(tmp_meta, fin_meta)

    def _flush_batch(
        self,
        pending: List[Tuple[str, int]],
        tok_chunks: List[np.ndarray],
        cat_chunks: List[np.ndarray],
    ) -> Tuple[int, int, int]:
        if not pending:
            return 0, 0, 0
        texts = [t for t, _ in pending]
        tiers = [ti for _, ti in pending]
        encoded = self.adapter.encode_batch(texts, num_threads=2)
        added_toks = 0
        added_docs = 0
        added_r01 = 0
        bos_id = self.bos_id
        eos_id = self.eos_id
        tok_dtype = self.tok_dtype

        for ids, tier in zip(encoded, tiers):
            if not ids:
                continue
            if ids[0] == bos_id:
                ids = ids[1:]
            if ids and ids[-1] == eos_id:
                ids = ids[:-1]
            if len(ids) < 64:
                continue
            arr = np.asarray(ids, dtype=tok_dtype)
            cats = self.tagger.tag_session_slice(arr, 0, len(arr), demote_empty_args=self.demote_empty_args)
            # Require at least one genuine `<tool_args>` token (`cat in (6, 7)`)
            if not np.any((cats == 6) | (cats == 7)):
                continue
            arr_eos = np.empty(len(arr) + 1, dtype=tok_dtype)
            arr_eos[:-1] = arr
            arr_eos[-1] = eos_id
            cat_eos = np.empty(len(arr) + 1, dtype=np.uint8)
            cat_eos[:-1] = cats
            cat_eos[-1] = 4
            if self.role_gate:
                cat_eos = (cat_eos + 10).astype(np.uint8)
            tok_chunks.append(arr_eos)
            cat_chunks.append(cat_eos)
            added_toks += len(arr_eos)
            added_docs += 1
            if tier in (0, 1):
                added_r01 += 1
        pending.clear()
        return added_toks, added_docs, added_r01

    def _worker_loop(self):
        try:
            try:
                os.nice(10)
            except Exception:
                pass
            seq_id = 0
            crc_salt = (self.seed * 2654435761 + self.rank * 40503) & 0xFFFFFFFF
            gens = [[info, mod, rem, iter(_open_gz_lines(info.path)), 0, False] for info, mod, rem in self._assigned]

            while not self._stop_evt.is_set() and self.total_local_toks < self.max_rank_toks:
                any_alive = False
                for g in gens:
                    if self._stop_evt.is_set() or self.total_local_toks >= self.max_rank_toks:
                        break
                    info, mod, rem, it, lidx, done = g
                    if done:
                        continue
                    any_alive = True
                    tok_chunks: List[np.ndarray] = []
                    cat_chunks: List[np.ndarray] = []
                    pending: List[Tuple[str, int]] = []
                    slab_toks = 0
                    slab_r01 = 0

                    while slab_toks < self.slab_target_toks and not self._stop_evt.is_set():
                        try:
                            raw = next(it)
                        except StopIteration:
                            g[5] = True
                            break
                        cur_idx = lidx
                        lidx += 1
                        if mod > 1 and (cur_idx % mod) != rem:
                            continue

                        # Fast byte-level pre-filter BEFORE `json.loads`
                        hdr = raw if len(raw) <= 1280 else (raw[:640] + raw[-640:])
                        if not _RESOLVED_1_RE.search(hdr):
                            continue
                        m_rk = _REPO_KEY_BYTES_RE.search(hdr)
                        m_rp = _REPO_BYTES_RE.search(hdr)
                        raw_r = (m_rk.group(1) if m_rk else (m_rp.group(1) if m_rp else b"")).decode("utf-8", "ignore")
                        cr = canon_repo(raw_r)
                        if cr and cr in self.hold_repos_canon:
                            self.total_local_holdout_blocked += 1
                            continue

                        # `RNPM` Repo-Novelty Tiering (`R0`: brand new, `R1`: rescued `res0`-only, `R2`: `already_res1`)
                        if cr and cr not in self.train_all_repos_canon:
                            tier = 0
                        elif cr and cr in self.train_res0_only_canon:
                            tier = 1
                        else:
                            tier = 2
                            # EOF-uniform deterministic CRC32 thinning on R2 (`already_res1`) BEFORE JSON decode!
                            h_crc = zlib.crc32(raw[:256], crc_salt) & 0xFFFFFFFF
                            if h_crc > self.r2_thresh:
                                continue

                        ph = prompt_hash64_bytes(raw[:16384])
                        if ph != 0 and ph in self.hold_prompt_hashes:
                            self.total_local_holdout_blocked += 1
                            continue
                        if tier == 2 and ph != 0:
                            if ph in self._seen_r2_prompts:
                                self.total_local_dup_blocked += 1
                                continue
                            if len(self._seen_r2_prompts) < 250_000:
                                self._seen_r2_prompts.add(ph)

                        try:
                            rec = json.loads(raw)
                        except Exception:
                            continue
                        if rec.get("resolved") not in (1, True):
                            continue
                        rp_exact = rec.get("repo") or ""
                        rk_exact = rec.get("repo_key") or ""
                        c1 = canon_repo(rp_exact)
                        c2 = canon_repo(rk_exact)
                        if (c1 and c1 in self.hold_repos_canon) or (c2 and c2 in self.hold_repos_canon):
                            self.total_local_holdout_blocked += 1
                            continue
                        text = rec.get("text") or ""
                        if not text:
                            continue
                        if self.prof.has_think and "<think>" not in text:
                            continue

                        norm_text = normalize_extra_session(text, rp_exact, rk_exact, info, self.prof)
                        if self.antiloop_k > 0:
                            norm_text = truncate_repetitive_tool_loop(norm_text, max_repeats=self.antiloop_k)
                        if self.prompt_cap > 0 and norm_text.startswith("<|start_header_id|>system<|end_header_id|>"):
                            eot_pos = norm_text.find("<|eot_id|>")
                            if 0 < eot_pos < 32768:
                                sys_end = eot_pos + len("<|eot_id|>")
                                while sys_end < len(norm_text) and norm_text[sys_end] in ("\r", "\n"):
                                    sys_end += 1
                                sp_h = zlib.crc32(norm_text[:eot_pos].encode("utf-8", "ignore")) & 0xFFFFFFFF
                                cnt_sp = self._sys_prompt_counts.get(sp_h, 0) + 1
                                if len(self._sys_prompt_counts) < 65536 or sp_h in self._sys_prompt_counts:
                                    self._sys_prompt_counts[sp_h] = cnt_sp
                                if cnt_sp > self.prompt_cap:
                                    norm_text = norm_text[sys_end:]
                        if "<tool_call>" not in norm_text:
                            continue

                        if tier == 0:
                            self.total_local_r0 += 1
                        elif tier == 1:
                            self.total_local_r1 += 1
                        else:
                            self.total_local_r2 += 1
                        pending.append((norm_text, tier))
                        if len(pending) >= self.encode_batch_size:
                            at, ad, ar = self._flush_batch(pending, tok_chunks, cat_chunks)
                            slab_toks += at
                            slab_r01 += ar
                            self.total_local_toks += at
                            self.total_local_docs += ad
                            if self.total_local_toks >= self.max_rank_toks:
                                break

                    g[4] = lidx
                    if pending and not self._stop_evt.is_set():
                        at, ad, ar = self._flush_batch(pending, tok_chunks, cat_chunks)
                        slab_toks += at
                        slab_r01 += ar
                        self.total_local_toks += at
                        self.total_local_docs += ad
                    if tok_chunks:
                        self._write_slab(seq_id, info, tok_chunks, cat_chunks, slab_r01)
                        seq_id += 1
                if not any_alive:
                    break
        except BaseException:
            return

    def sync_slabs(self, dist_mod=None) -> int:
        """Collective-safe slab catalog sync (`try/except`-guarded rank-0 `broadcast_object_list`)."""
        new_metas: List[dict] = []
        if self.rank == 0:
            try:
                if os.path.isdir(self.slab_dir):
                    for fn in sorted(os.listdir(self.slab_dir)):
                        if not fn.endswith(".meta.json"):
                            continue
                        sid = fn[:-10]
                        if sid in self._slab_ids:
                            continue
                        with open(os.path.join(self.slab_dir, fn), "r", encoding="utf-8") as f:
                            new_metas.append(json.load(f))
            except Exception:
                new_metas = []

        if dist_mod is not None and dist_mod.is_available() and dist_mod.is_initialized():
            box = [new_metas]
            dist_mod.broadcast_object_list(box, src=0)
            new_metas = box[0]

        if new_metas:
            loaded = []
            for m in new_metas:
                sid = m["slab_id"]
                if sid in self._slab_ids:
                    continue
                base = os.path.join(self.slab_dir, sid)
                try:
                    toks = np.load(base + ".tok.npy", mmap_mode="r")
                    cats = np.load(base + ".cat.npy", mmap_mode="r")
                    offs = np.load(base + ".off.npy", mmap_mode="r")
                    # Up to +65% priority boost for high-novelty R0/R1 slabs
                    eff_w = float(m["weight"]) * (1.0 + 0.65 * float(m.get("r01_frac", 0.0)))
                    loaded.append(
                        _SlabHandle(
                            slab_id=sid,
                            subset=m["subset"],
                            family=m["family"],
                            weight=max(1e-4, eff_w),
                            n_docs=int(m["n_docs"]),
                            n_toks=int(m["n_toks"]),
                            r01_frac=float(m.get("r01_frac", 0.0)),
                            toks=toks,
                            cats=cats,
                            offs=offs,
                        )
                    )
                except Exception:
                    continue
            if loaded:
                with self._slab_lock:
                    for h in loaded:
                        if h.slab_id not in self._slab_ids:
                            self._slab_ids.add(h.slab_id)
                            self._slabs.append(h)
                    ws = np.array([h.weight for h in self._slabs], dtype=np.float64)
                    self._slab_weights = ws / max(1e-12, ws.sum())
        with self._slab_lock:
            return len(self._slabs)

    def stats_summary(self) -> Dict[str, int]:
        with self._slab_lock:
            return {
                "n_slabs": len(self._slabs),
                "n_docs": sum(h.n_docs for h in self._slabs),
                "n_toks": sum(h.n_toks for h in self._slabs),
                "local_r0": int(self.total_local_r0),
                "local_r1": int(self.total_local_r1),
                "local_r2": int(self.total_local_r2),
                "holdout_blocked": int(self.total_local_holdout_blocked),
                "dup_blocked": int(self.total_local_dup_blocked),
            }

    def sample_packed_bin(
        self, T: int, rng: np.random.Generator
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """Assembles a `T`-token packed bin `(ids, cats, elig, cats_in, abs_blk, orphan_mask)` with sparse EOS tail."""
        with self._slab_lock:
            n_slabs = len(self._slabs)
            if n_slabs == 0:
                return None
            slabs = list(self._slabs)
            probs = self._slab_weights.copy()

        pad_cat = 14 if self.role_gate else 4
        ids = np.zeros(T, dtype=np.int64)
        cats = np.full(T, pad_cat, dtype=np.uint8)
        elig = np.zeros(T, dtype=bool)
        cats_in = np.full(T, pad_cat, dtype=np.uint8)
        abs_blk = np.full(T, -1, dtype=np.int32)
        orphan_mask = np.zeros(T, dtype=bool)

        pos = 0
        bos_id = self.bos_id
        eos_id = self.eos_id
        attempts = 0
        while pos < T - 32 and attempts < 32:
            attempts += 1
            h = slabs[int(rng.choice(n_slabs, p=probs))]
            if h.n_docs <= 0:
                continue
            di = int(rng.integers(0, h.n_docs))
            lo = int(h.offs[di, 0])
            hi = int(h.offs[di, 1])
            dlen = hi - lo
            if dlen <= 8:
                continue
            rem = T - pos
            if rem <= 2:
                break
            if dlen > (rem - 1) and pos == 0:
                max_off = max(0, dlen - rem)
                off = int(rng.integers(0, max_off + 1)) if max_off > 0 and rng.random() < 0.35 else 0
            else:
                off = 0
            if off == 0:
                ids[pos] = bos_id
                cats[pos] = 10 if self.role_gate else 0
                cats_in[pos] = 10 if self.role_gate else 0
                elig[pos] = False
                abs_blk[pos] = 0
                pos += 1
                rem -= 1
            take = min(dlen - off, rem)
            if take <= 2:
                break
            s_lo = lo + off
            s_hi = s_lo + take
            ids[pos : pos + take] = h.toks[s_lo:s_hi]
            c_slice = np.asarray(h.cats[s_lo:s_hi], dtype=np.uint8)
            cats[pos : pos + take] = c_slice
            cats_in[pos : pos + take] = c_slice
            elig[pos : pos + take] = True
            # Ungrounded mid-session crop (`off > 0`): enforce `ctx_warmup` + `orphan_damp` without prepending `bos_id`!
            if off > 0:
                w_skip = min(take, self.ctx_warmup)
                if w_skip > 0:
                    elig[pos : pos + w_skip] = False
                if self.orphan_damp and self.orphan_prefix > 0:
                    o_end = min(take, self.orphan_prefix)
                    orphan_mask[pos : pos + o_end] = True
            abs_blk[pos : pos + take] = np.arange(off + 1, off + 1 + take, dtype=np.int32) // 1024
            if (off + take) < dlen and ids[pos + take - 1] != eos_id:
                ids[pos + take - 1] = eos_id
                cats[pos + take - 1] = pad_cat
                elig[pos + take - 1] = False
            pos += take

        _pad_tail_2048(ids, cats, cats_in, elig, pos, T, eos_id, pad_cat=pad_cat)
        return ids, cats, elig, cats_in, abs_blk, orphan_mask
