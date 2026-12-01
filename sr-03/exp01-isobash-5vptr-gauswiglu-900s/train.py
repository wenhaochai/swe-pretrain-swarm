"""sr-03/exp01: 168.3M Hybrid CopyGAU+SwiGLU + StrictIsoBashBPE + Layer-0 CopyLookahead +
Stacked FiveViewSessionPointer + GPU Triton NP-FixedShare Residual (<= 900s Speedrun Stage 1).

Builds on `sr-45/scaled-pointer-stack@336b80fc` and `0e708f9825de`, citing literature issues:
  - #1d7ba8f (Herbster & Warmuth 1998 Fixed-Share; Mohri et al. 2002 FST; Shazeer 2020 SwiGLU;
              Hua et al. 2022 GAU; Krause et al. 2018 Dynamic Evaluation; Cleary & Witten 1984 PPM)
  - #75def30 (Wolpert 1992 Stacked Generalization; Jacobs et al. 1991 Adaptive Mixtures of Experts)
  - #9434f1c (Merity et al. 2016 Pointer Sentinel; Gu et al. 2016 CopyNet)
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import glob
import gzip
import hashlib
import json
import math
import os
import queue
import re
import shutil
import tempfile
import threading
import time
import zlib

import numpy as np
import torch
import torch.nn.functional as F
import torch.distributed as dist

import model as M
from np_fixedshare import (
    STRICT_ISO_BASH_BPE_PAT,
    build_four_view_transducer_tables,
    np_fixedshare_mix_logits,
)
from optim_zero1 import ShardedSplitMuonH


@torch.no_grad()
def build_head_fisher_precond(row_nu: torch.Tensor, cum_b2_head: float, prior_alpha: float = 4.0) -> torch.Tensor:
    bc2 = max(1e-6, 1.0 - float(cum_b2_head))
    row_v = row_nu.detach().float() / bc2
    pos = row_v[row_v > 0]
    if pos.numel() >= 16 and prior_alpha > 0.0:
        med_v = max(float(pos.median().item()), 1e-30)
        rel = (row_v / med_v).clamp(min=0.0, max=256.0)
        phi_prior = torch.rsqrt(1.0 + float(prior_alpha) * rel)
    else:
        phi_prior = torch.ones_like(row_v)
    return phi_prior.contiguous()


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seed_offset", type=int, default=0)
    ap.add_argument("--lr_mult", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--short_window", type=int, default=2048)
    ap.add_argument("--window_pattern", type=str, default="SSSL")
    ap.add_argument("--window_schedule", type=str, default="1024,2048,4096,-1,2048,-1")
    ap.add_argument("--rope_theta", type=float, default=500000.0)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--hidden", type=int, default=768)
    ap.add_argument("--d_ff", type=int, default=1536)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--kv_heads", type=int, default=16)
    ap.add_argument("--gate_groups", type=int, default=2)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--rope_dim", type=int, default=32)
    ap.add_argument("--unet_skips", type=int, default=1)
    ap.add_argument("--global_shift_nope", type=int, default=1)
    ap.add_argument("--bos_align", type=int, default=1)
    ap.add_argument("--use_copy_lookahead", type=int, default=1)
    ap.add_argument("--diag_beta_low", type=float, default=0.05)
    ap.add_argument("--diag_beta_high", type=float, default=0.80)
    ap.add_argument("--use_ctw_isocopy", type=int, default=1)
    ap.add_argument("--use_holo", type=int, default=1)
    ap.add_argument("--use_lexmix_v", type=int, default=1)
    ap.add_argument("--use_ssmax", type=int, default=0)
    ap.add_argument("--use_ptr_sink", type=int, default=0)
    ap.add_argument("--use_recency", type=int, default=1)
    ap.add_argument("--use_lexsym_init", type=int, default=1)
    ap.add_argument("--s_iso_init", type=float, default=0.25)
    ap.add_argument("--ctw0_diag_init", type=float, default=0.5)
    ap.add_argument("--ctw0_bias_init", type=float, default=-2.0)
    ap.add_argument("--holo_gammas", type=str, default="0.35,0.65,0.82")
    ap.add_argument("--atom_init", type=float, default=0.25)
    # 3-Stage Critical-Batch + Progressive Context + Wall-Clock WSD
    ap.add_argument("--prog_3stage", type=int, default=1)
    ap.add_argument("--stage1_end", type=float, default=0.14)
    ap.add_argument("--stage2_end", type=float, default=0.56)
    ap.add_argument("--warmup_steps", type=int, default=30)
    ap.add_argument("--wsd_decay", type=float, default=0.76)
    ap.add_argument("--min_lr_frac", type=float, default=0.015)
    ap.add_argument("--mom_cooldown", type=int, default=1)
    ap.add_argument("--crit_batch_exp", type=float, default=0.35)
    ap.add_argument("--sde_ramp_steps", type=int, default=32)
    ap.add_argument("--horizon_b2", type=int, default=1)
    # Within-Repo PPS + Golden-Ratio Antithetic 1-Win Rotating FFD
    ap.add_argument("--stratify_shards", type=int, default=16)
    ap.add_argument("--one_win_per_sess", type=int, default=1)
    ap.add_argument("--ctx_warmup", type=int, default=4096)
    ap.add_argument("--work_match_block", type=int, default=64)
    ap.add_argument("--tier_a_frac", type=float, default=0.75)
    ap.add_argument("--repo_alpha", type=float, default=0.50)
    ap.add_argument("--res0_rel", type=float, default=0.16)
    ap.add_argument("--dup_rel", type=float, default=0.22)
    ap.add_argument("--meta_timeout_s", type=float, default=35.0)
    # StrictIsoBashBPE Tokenizer + Fused Parallel Retok+Pretag
    ap.add_argument("--fit_custom_tok", type=int, default=1)
    ap.add_argument("--tok_vocab", type=int, default=32768)
    ap.add_argument("--tok_fit_docs", type=int, default=2000)
    ap.add_argument("--tok_fit_max_mb", type=float, default=32.0)
    ap.add_argument("--retok_max_s", type=float, default=120.0)
    # Stacked FiveViewSessionPointer + GPU Triton NP-FixedShare + Optional 3TS DynEval
    ap.add_argument("--enable_pointer", type=int, default=1)
    ap.add_argument("--pointer_iters", type=int, default=144)
    ap.add_argument("--pointer_holdout_docs", type=int, default=32)
    ap.add_argument("--force_pointer", type=int, default=0)
    ap.add_argument("--enable_fixedshare", type=int, default=1)
    ap.add_argument("--enable_dyn_eval", type=int, default=0)
    ap.add_argument("--dyn_holdout_docs", type=int, default=16)
    ap.add_argument("--dyn_chunk", type=int, default=128)
    ap.add_argument("--fisher_prior_alpha", type=float, default=0.22)
    # Optional MTP (disabled by default per 03:10 UTC controlled study)
    ap.add_argument("--mtp2_weight", type=float, default=0.0)
    ap.add_argument("--mtp3_weight", type=float, default=0.0)
    ap.add_argument("--mtp_decay_end", type=float, default=0.92)
    ap.add_argument("--mtp_samples", type=int, default=2048)
    # Optimizer & Wall-Clock Pacing
    ap.add_argument("--lr_muon", type=float, default=0.024)
    ap.add_argument("--lr_adam", type=float, default=0.008)
    ap.add_argument("--lr_head", type=float, default=0.005)
    ap.add_argument("--lr_embed", type=float, default=0.06)
    ap.add_argument("--lr_scalar", type=float, default=0.03)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--ns_steps", type=int, default=5)
    ap.add_argument("--ce_chunk", type=int, default=8192)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--target_train_wall_s", type=float, default=740.0)
    ap.add_argument("--log_every", type=int, default=40)
    return ap.parse_args()


# ==============================================================================
# 1. Corpus Discovery + Async Metadata Scanner + O(1) Byte-Exact SourceDecoder
# ==============================================================================

def find_data(root: str):
    """Resolves judge layout (`--data /data` -> `/data/train/tokens.bin` uint32 + `/data/tokenizer/tokenizer.json`)
    as well as direct split directories (`--data /data/train`) or `.tok.bin` smoke fixtures.
    Never accesses `/data/dev`.
    """
    split_dir = os.path.join(root, "train") if os.path.isdir(os.path.join(root, "train")) else root
    tok_bin = os.path.join(split_dir, "tokens.bin")
    off_npy = os.path.join(split_dir, "offsets.npy")
    if os.path.isfile(tok_bin) and os.path.isfile(off_npy):
        tok_path = M.resolve_tokenizer_path(os.path.join(root, "tokenizer.json"), root)
        if not os.path.isfile(tok_path):
            parent = os.path.dirname(os.path.abspath(split_dir))
            tok_path = M.resolve_tokenizer_path(os.path.join(parent, "tokenizer.json"), parent)
        if not os.path.isfile(tok_path):
            raise FileNotFoundError(f"no tokenizer.json found for {root}")
        raw_offs = np.load(off_npy)
        if raw_offs.ndim == 1:
            offs = np.stack([raw_offs[:-1], raw_offs[1:]], axis=1).astype(np.int64, copy=False)
        else:
            offs = raw_offs.astype(np.int64, copy=False)
        src_toks = np.memmap(tok_bin, dtype=np.uint32, mode="r")
        return split_dir, src_toks, offs, tok_path

    cands = sorted(glob.glob(os.path.join(split_dir, "**", "*.tok.bin"), recursive=True))
    if not cands:
        raise FileNotFoundError(f"no tokens.bin or .tok.bin under {split_dir}")
    bin_path = max(cands, key=os.path.getsize)
    idx = np.load(bin_path[:-8] + ".idx.npy")
    offs = np.stack([idx[:-1], idx[1:]], axis=1).astype(np.int64, copy=False)
    meta_p = bin_path[:-8] + ".meta.json"
    meta = json.load(open(meta_p)) if os.path.isfile(meta_p) else {}
    tok_cands = sorted(glob.glob(os.path.join(root, "**", "tokenizer.json"), recursive=True))
    tok_path = tok_cands[0] if tok_cands else M.resolve_tokenizer_path(
        os.path.join(root, "tokenizer.json"), meta.get("tokenizer", "")
    )
    src_toks = np.memmap(bin_path, dtype=np.uint16, mode="r")
    return split_dir, src_toks, offs, tok_path


def find_sessions_gz(split_dir: str):
    for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
        p = os.path.join(split_dir, fn)
        if os.path.isfile(p):
            return p
    return None


def _stable_repo_id(repo_str: str) -> int:
    if not repo_str:
        return 0
    return int.from_bytes(hashlib.blake2b(repo_str.encode("utf-8", "ignore"), digest_size=8).digest(), "little") & 0x7FFFFFFFFFFFFFFF


_RE_REPO = re.compile(rb'"(?:repo_key|repo)"\s*:\s*"([^"]*)"')
_RE_RES_BOOL = re.compile(rb'"(?:resolved|success)"\s*:\s*(true|false)')
_RE_RES_NUM = re.compile(rb'"(?:resolved|success)"\s*:\s*([01])(?:\.0+)?\s*[,}]')


def _iter_gz_chunks(file_path: str):
    try:
        import pyarrow as pa
        with pa.input_stream(file_path, compression="gzip") as s:
            while True:
                buf = s.read(4 * 1024 * 1024)
                if not buf:
                    break
                yield buf
        return
    except Exception:
        pass
    with open(file_path, "rb") as fp:
        dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
        while True:
            buf = fp.read(4 * 1024 * 1024)
            if not buf:
                tail = dec.flush()
                if tail:
                    yield tail
                break
            while buf:
                out = dec.decompress(buf)
                if out:
                    yield out
                if dec.eof:
                    rem = dec.unused_data
                    dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
                    buf = rem
                else:
                    buf = b""


class AsyncMetadataScanner:
    def __init__(self, gz_path, n_expected: int, timeout_s: float = 35.0):
        self.gz_path = gz_path
        self.n_expected = int(n_expected)
        self.timeout_s = float(timeout_s)
        self.result = None
        self._thr = None
        if gz_path is not None and os.path.isfile(gz_path):
            self._thr = threading.Thread(target=self._run, daemon=True)
            self._thr.start()

    def _run(self):
        t0 = time.perf_counter()
        n = self.n_expected
        repo_ids = np.zeros(n, dtype=np.int64)
        resolved = np.full(n, -1, dtype=np.int8)
        n_read = 0
        has_res_col = False
        rem_head = bytearray()
        in_long_line = False
        tail_ring = b""
        try:
            for chunk in _iter_gz_chunks(self.gz_path):
                if n_read >= n:
                    break
                if (time.perf_counter() - t0) > self.timeout_s:
                    return
                pos = 0
                c_len = len(chunk)
                while pos < c_len and n_read < n:
                    nl = chunk.find(b"\n", pos)
                    if nl < 0:
                        seg = chunk[pos:]
                        if not in_long_line:
                            need = 768 - len(rem_head)
                            if need > 0:
                                rem_head.extend(seg[:need])
                            if len(rem_head) >= 768:
                                in_long_line = True
                        tail_ring = (tail_ring + seg)[-512:]
                        break
                    seg = chunk[pos:nl]
                    if not in_long_line and len(rem_head) < 768:
                        rem_head.extend(seg[: 768 - len(rem_head)])
                    head = bytes(rem_head)
                    tail = (tail_ring + seg)[-512:]
                    mr = _RE_REPO.search(head) or _RE_REPO.search(tail)
                    if mr:
                        repo_ids[n_read] = _stable_repo_id(mr.group(1).decode("utf-8", "ignore"))
                    else:
                        repo_ids[n_read] = n_read + 1
                    mb = _RE_RES_BOOL.search(head) or _RE_RES_BOOL.search(tail)
                    if mb:
                        resolved[n_read] = 1 if mb.group(1) == b"true" else 0
                        has_res_col = True
                    else:
                        mn = _RE_RES_NUM.search(head) or _RE_RES_NUM.search(tail)
                        if mn:
                            resolved[n_read] = 1 if mn.group(1) == b"1" else 0
                            has_res_col = True
                    n_read += 1
                    rem_head.clear()
                    in_long_line = False
                    tail_ring = b""
                    pos = nl + 1
        except Exception:
            return
        if n_read == n:
            for i in range(n):
                if repo_ids[i] == 0:
                    repo_ids[i] = i + 1
            self.result = {
                "repo_ids": repo_ids,
                "resolved": resolved,
                "has_resolved": has_res_col,
                "scan_s": round(time.perf_counter() - t0, 2),
            }

    def get(self, wait_s: float = 6.0):
        if self._thr is not None:
            self._thr.join(timeout=max(0.0, float(wait_s)))
        return self.result


def _bytes_to_unicode():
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


class SourceDecoder:
    """Zero-FFI ~1.2 GB/s byte-exact decoder for `tokens.bin` (`uint32` or `uint16`) + `tokenizer.json`."""

    def __init__(self, tok_path: str, src_toks: np.ndarray, offs: np.ndarray):
        u2b = _bytes_to_unicode()
        with open(tok_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        vocab = raw.get("model", {}).get("vocab", {})
        added = sorted(raw.get("added_tokens", []), key=lambda x: int(x["id"]))
        spec_b = {int(t["id"]): t["content"].encode("utf-8") for t in added}
        spec_s = {t["content"]: int(t["id"]) for t in added}
        max_id = max(
            max((int(v) for v in vocab.values()), default=0),
            max(spec_b.keys(), default=0),
        )
        pb = [b""] * (max_id + 1)
        for k, i in vocab.items():
            try:
                pb[int(i)] = bytes(u2b[c] for c in k)
            except KeyError:
                pb[int(i)] = k.encode("utf-8")
        for i, b in spec_b.items():
            pb[i] = b
        self.pb = pb
        self.src_toks = src_toks
        self.offs = offs
        self.bos_id = int(spec_s.get("<|begin_of_text|>", M.BOS_ID))
        self.eos_id = int(spec_s.get("<|end_of_text|>", M.EOS_ID))
        self.eot_id = spec_s.get("<|eot_id|>", None)
        self.specials = [t["content"] for t in added]

    def decode_slice(self, slo: int, shi: int, strip_bos_eos: bool = True) -> str:
        if shi <= slo:
            return ""
        lo, hi = int(slo), int(shi)
        if strip_bos_eos:
            if hi > lo and int(self.src_toks[lo]) == self.bos_id:
                lo += 1
            if hi > lo and int(self.src_toks[hi - 1]) == self.eos_id:
                hi -= 1
        if hi <= lo:
            return ""
        raw_b = b"".join(map(self.pb.__getitem__, self.src_toks[lo:hi].tolist()))
        return raw_b.decode("utf-8", errors="replace")

    def decode_doc(self, doc_idx: int) -> str:
        return self.decode_slice(int(self.offs[doc_idx, 0]), int(self.offs[doc_idx, 1]), strip_bos_eos=True)

    def decode_docs_batch(self, doc_indices) -> list:
        return [self.decode_doc(int(i)) for i in doc_indices]


# ==============================================================================
# 2. StrictIsoBashBPE Fitting + Fused Single-Pass Parallel Retok+Pretag
# ==============================================================================

CAT_OTHER_CTX = 0
CAT_TOOL_RESP = 1
CAT_THINK_SYNTH = 2
CAT_THINK_COPY = 3
CAT_REPLY = 4
CAT_CALL_WRAP = 5
CAT_ARGS_COPY = 6
CAT_ARGS_SYNTH = 7
N_CATS = 8

_ASST_OPEN = "<|start_header_id|>assistant<|end_header_id|>"
_EOT_STR = "<|eot_id|>"
_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"
_TC_OPEN = "<tool_call>"
_TC_CLOSE = "</tool_call>"
_TR_OPEN = "<tool_response>"
_TR_CLOSE = "</tool_response>"
_ARGS_RE = re.compile(r'"(?:arguments|parameters)"\s*:\s*')


def _json_value_end(text: str, pos: int) -> int:
    n = len(text)
    while pos < n and text[pos] in " \t\r\n":
        pos += 1
    if pos >= n:
        return pos
    ch0 = text[pos]
    if ch0 not in "{[\"":
        end = pos
        while end < n and text[end] not in ",}\n]":
            end += 1
        return end
    if ch0 == '"':
        i = pos + 1
        esc = False
        while i < n:
            c = text[i]
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                return i + 1
            i += 1
        return n
    depth = 0
    in_str = False
    esc = False
    for i in range(pos, n):
        c = text[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        else:
            if c == '"':
                in_str = True
            elif c in "{[":
                depth += 1
            elif c in "}]":
                depth -= 1
                if depth == 0:
                    return i + 1
    return n


def _extract_session_char_spans(text: str):
    n = len(text)
    tr_spans = []
    pos = 0
    while True:
        s = text.find(_TR_OPEN, pos)
        if s < 0:
            break
        e = text.find(_TR_CLOSE, s + len(_TR_OPEN))
        if e < 0:
            tr_spans.append((s, n))
            break
        e_end = e + len(_TR_CLOSE)
        tr_spans.append((s, e_end))
        pos = e_end

    think_spans = []
    reply_spans = []
    wrap_spans = []
    args_spans = []

    pos = 0
    while True:
        a = text.find(_ASST_OPEN, pos)
        if a < 0:
            break
        body_lo = a + len(_ASST_OPEN)
        eot = text.find(_EOT_STR, body_lo)
        body_hi = eot if eot >= 0 else n
        turn_end = (eot + len(_EOT_STR)) if eot >= 0 else n

        cur = body_lo
        while cur < body_hi:
            th_s = text.find(_THINK_OPEN, cur, body_hi)
            tc_s = text.find(_TC_OPEN, cur, body_hi)
            if th_s >= 0 and (tc_s < 0 or th_s < tc_s):
                if th_s > cur:
                    reply_spans.append((cur, th_s))
                th_e = text.find(_THINK_CLOSE, th_s + len(_THINK_OPEN), body_hi)
                th_end = (th_e + len(_THINK_CLOSE)) if th_e >= 0 else body_hi
                think_spans.append((th_s, th_end))
                cur = th_end
            elif tc_s >= 0:
                if tc_s > cur:
                    reply_spans.append((cur, tc_s))
                tc_e = text.find(_TC_CLOSE, tc_s + len(_TC_OPEN), body_hi)
                tc_end = (tc_e + len(_TC_CLOSE)) if tc_e >= 0 else body_hi
                sub_cur = tc_s
                for m in _ARGS_RE.finditer(text, tc_s, tc_end):
                    val_lo = m.end()
                    while val_lo < tc_end and text[val_lo] in " \t\r\n":
                        val_lo += 1
                    val_hi = min(tc_end, _json_value_end(text, val_lo))
                    if val_lo > sub_cur:
                        wrap_spans.append((sub_cur, val_lo))
                    if val_hi > val_lo:
                        args_spans.append((val_lo, val_hi))
                    sub_cur = max(sub_cur, val_hi)
                if sub_cur < tc_end:
                    wrap_spans.append((sub_cur, tc_end))
                cur = tc_end
            else:
                reply_spans.append((cur, body_hi))
                break
        if eot >= 0:
            reply_spans.append((body_hi, turn_end))
        pos = turn_end

    return tr_spans, think_spans, reply_spans, wrap_spans, args_spans


class ToolArgsTokenTagger:
    """Strictly causal O(L) Session Tagger using 4-View Isomorphic Canonical 2-grams."""

    def __init__(self, tok: M.CopyTikTok):
        self.tok = tok
        self.bos_id = tok.bos_id
        self.eos_id = tok.eos_id
        canon_lut_np, _, _, _, _, _ = build_four_view_transducer_tables(tok, tok.vocab_size)
        self.canon_lut = canon_lut_np.astype(np.int64, copy=False)

    def tag_session_slice(self, text: str, tok_ids: np.ndarray) -> np.ndarray:
        L = len(tok_ids)
        cats = np.zeros(L, dtype=np.uint8)
        if L == 0 or not text:
            return cats

        has_bos = (self.bos_id is not None) and (int(tok_ids[0]) == self.bos_id)
        has_eos = (self.eos_id is not None) and (L > (1 if has_bos else 0)) and (int(tok_ids[-1]) == self.eos_id)
        b_lo = 1 if has_bos else 0
        b_hi = (L - 1) if has_eos else L
        body_L = b_hi - b_lo
        if body_L <= 0:
            return cats

        body_ids = tok_ids[b_lo:b_hi]
        t_starts, t_ends = self.tok.offsets_arrays_from_ids(body_ids)

        tr_sp, th_sp, rp_sp, wr_sp, ar_sp = _extract_session_char_spans(text)
        body_cats = np.zeros(body_L, dtype=np.uint8)

        def _paint(spans, val: int):
            for c_lo, c_hi in spans:
                if c_hi <= c_lo:
                    continue
                i0 = int(np.searchsorted(t_ends, c_lo, side="right"))
                i1 = int(np.searchsorted(t_starts, c_hi, side="left"))
                if i1 > i0:
                    body_cats[i0:i1] = val

        _paint(tr_sp, CAT_TOOL_RESP)
        _paint(rp_sp, CAT_REPLY)
        _paint(th_sp, CAT_THINK_SYNTH)
        _paint(wr_sp, CAT_CALL_WRAP)
        _paint(ar_sp, CAT_ARGS_SYNTH)

        if body_L >= 2 and (th_sp or ar_sp):
            canon_ids = self.canon_lut[body_ids]
            bg = (canon_ids[:-1] << 17) | canon_ids[1:]
            _, first_idx = np.unique(bg, return_index=True)
            seen_prev = np.ones(body_L, dtype=bool)
            seen_prev[0] = False
            seen_prev[first_idx + 1] = False
            th_copy = (body_cats == CAT_THINK_SYNTH) & seen_prev
            body_cats[th_copy] = CAT_THINK_COPY
            ar_copy = (body_cats == CAT_ARGS_SYNTH) & seen_prev
            body_cats[ar_copy] = CAT_ARGS_COPY

        cats[b_lo:b_hi] = body_cats
        if has_eos:
            cats[b_hi] = CAT_REPLY
        return cats


def _pick_retok_dir(est_tokens: int, fallback_parent: str) -> str:
    need = int(est_tokens * 4.5) + (2 << 30)
    for base in ("/dev/shm", tempfile.gettempdir(), fallback_parent):
        if not base:
            continue
        try:
            os.makedirs(base, exist_ok=True)
            if shutil.disk_usage(base).free >= need:
                return tempfile.mkdtemp(prefix="sr03_retok_", dir=base)
        except OSError:
            continue
    os.makedirs(fallback_parent, exist_ok=True)
    return tempfile.mkdtemp(prefix="sr03_retok_", dir=fallback_parent)


def fit_copy_tokenizer(
    src_dec: SourceDecoder,
    n_docs: int,
    vocab_size: int,
    fit_docs: int,
    max_mb: float,
    seed: int,
    exclude_docs: set[int] | None = None,
    slice_toks: int = 4096,
) -> M.CopyTikTok:
    from tokenizers import Regex, Tokenizer, models, pre_tokenizers, decoders, trainers

    specials = [
        "<|begin_of_text|>", "<|end_of_text|>",
        "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>",
        "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
        "<think>", "</think>",
    ]
    spec_set = set(specials)
    for sp in src_dec.specials:
        if sp not in spec_set and len(sp) >= 3:
            specials.append(sp)
            spec_set.add(sp)
            if len(specials) >= 64:
                break

    rng = np.random.default_rng(seed + 1337)
    excl = exclude_docs or set()
    pool = np.asarray([i for i in range(n_docs) if i not in excl], dtype=np.int64)
    if len(pool) == 0:
        pool = np.arange(n_docs, dtype=np.int64)
    k = min(len(pool), max(16, int(fit_docs)))
    pick = rng.choice(pool, size=k, replace=False)
    max_bytes = int(max_mb * 1024 * 1024)
    sl_toks = max(512, int(slice_toks))
    texts = []
    tot_b = 0
    for j, doc_i in enumerate(pick):
        slo, shi = int(src_dec.offs[int(doc_i), 0]), int(src_dec.offs[int(doc_i), 1])
        L = shi - slo
        if L <= 2:
            continue
        if L <= sl_toks:
            a, b = slo, shi
        elif j % 20 == 0:
            a, b = slo, slo + sl_toks
        else:
            off_r = int(rng.integers(max(1, L - sl_toks + 1)))
            a, b = slo + off_r, min(shi, slo + off_r + sl_toks)
        txt = src_dec.decode_slice(a, b, strip_bos_eos=True)
        if not txt:
            continue
        texts.append(txt)
        tot_b += len(txt)
        if tot_b >= max_bytes:
            break

    chunks = []
    for s in texts:
        sc = s
        for st in specials:
            if st in sc:
                sc = sc.replace(st, "\n")
        for j0 in range(0, len(sc), 4096):
            chunks.append(sc[j0 : j0 + 4096])

    n_bpe = max(256, int(vocab_size) - len(specials))
    bpe_tok = Tokenizer(models.BPE())
    bpe_tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(pattern=Regex(STRICT_ISO_BASH_BPE_PAT), behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    bpe_tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=n_bpe,
        min_frequency=2,
        special_tokens=[],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    bpe_tok.train_from_iterator(chunks, trainer=trainer)

    u2b = _bytes_to_unicode()
    rt = json.loads(bpe_tok.to_str())
    mergeable_ranks = {bytes([b]): b for b in range(256)}
    nxt = 256
    for m in rt["model"]["merges"]:
        if nxt >= n_bpe:
            break
        a, b = m if isinstance(m, (list, tuple)) else m.split(" ")
        ab = bytes(u2b[c] for c in a) + bytes(u2b[c] for c in b)
        if ab not in mergeable_ranks:
            mergeable_ranks[ab] = nxt
            nxt += 1

    special_map = {}
    for s in specials:
        special_map[s] = nxt
        nxt += 1

    eff_vocab = min(max(int(vocab_size), nxt), 65535)
    if nxt < int(vocab_size):
        eff_vocab = min(int(vocab_size), ((nxt + 127) // 128) * 128)

    ctok = M.CopyTikTok(
        pat_str=STRICT_ISO_BASH_BPE_PAT,
        mergeable_ranks=mergeable_ranks,
        special_tokens=special_map,
        vocab_size=eff_vocab,
        bos_id=special_map["<|begin_of_text|>"],
        eos_id=special_map["<|end_of_text|>"],
    )
    for s in texts[: min(4, len(texts))]:
        ids_chk = ctok.encode(s)
        assert ctok.decode(ids_chk) == s, "CopyTikTok roundtrip verification failed!"
        offs_chk = ctok.token_offsets(s)
        assert len(offs_chk) == len(ids_chk), "CopyTikTok token_offsets length mismatch!"
        if offs_chk:
            assert offs_chk[0][0] == 0 and offs_chk[-1][1] == len(s), "CopyTikTok token_offsets boundary mismatch!"
    return ctok


def retok_and_pretag_parallel(
    ctok: M.CopyTikTok,
    tagger: ToolArgsTokenTagger,
    src_dec: SourceDecoder,
    n_docs: int,
    tmp_dir: str,
    rank: int,
    world: int,
    use_ddp: bool,
    max_s: float = 48.0,
):
    """Fused single-pass O(1)-seek 8-rank parallel retokenization + causal category pre-tagging (`merged.u16` + `merged_cats.u8`)."""
    t0 = time.perf_counter()
    bos_id = ctok.bos_id
    eos_id = ctok.eos_id
    d_lo = (n_docs * rank) // world
    d_hi = (n_docs * (rank + 1)) // world
    part_bin = os.path.join(tmp_dir, f"part_{rank:02d}.u16")
    part_cat = os.path.join(tmp_dir, f"part_cat_{rank:02d}.u8")
    part_len = os.path.join(tmp_dir, f"part_{rank:02d}.len.npy")
    part_ok = os.path.join(tmp_dir, f"part_{rank:02d}.ok")

    lens = np.zeros(d_hi - d_lo, dtype=np.int64)
    aborted = False
    BATCH_DOCS = 64

    try:
        with open(part_bin, "wb", buffering=8 * 1024 * 1024) as fb, \
             open(part_cat, "wb", buffering=4 * 1024 * 1024) as fc, \
             ThreadPoolExecutor(max_workers=4) as tag_pool:

            for rel0 in range(0, d_hi - d_lo, BATCH_DOCS):
                if rel0 > 0 and (time.perf_counter() - t0) > max_s:
                    aborted = True
                    break
                rel1 = min(d_hi - d_lo, rel0 + BATCH_DOCS)
                b_texts = src_dec.decode_docs_batch(range(d_lo + rel0, d_lo + rel1))
                enc_list = ctok.encode_batch(b_texts, num_threads=8)
                ids_list = []
                for ids in enc_list:
                    n_tok = len(ids) + 2
                    arr = np.empty(n_tok, dtype=np.uint16)
                    arr[0] = bos_id
                    if ids:
                        arr[1:-1] = ids
                    arr[-1] = eos_id
                    ids_list.append(arr)
                cats_list = list(tag_pool.map(tagger.tag_session_slice, b_texts, ids_list))
                for j, (arr, cats_arr) in enumerate(zip(ids_list, cats_list)):
                    lens[rel0 + j] = len(arr)
                    fb.write(arr.tobytes())
                    fc.write(cats_arr.tobytes())
    except Exception:
        aborted = True

    if not aborted:
        np.save(part_len, lens)
        with open(part_ok, "w") as f:
            f.write("1")

    if use_ddp:
        ok_t = torch.tensor([0 if aborted else 1], dtype=torch.int32, device="cuda")
        dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
        all_ok = int(ok_t.item()) == 1
    else:
        all_ok = not aborted

    if not all_ok:
        return None

    merged_bin = os.path.join(tmp_dir, "merged.u16")
    merged_cat = os.path.join(tmp_dir, "merged_cats.u8")
    merged_idx = os.path.join(tmp_dir, "merged.idx.npy")
    if rank == 0:
        all_lens = []
        with open(merged_bin, "wb", buffering=16 * 1024 * 1024) as out_b, \
             open(merged_cat, "wb", buffering=8 * 1024 * 1024) as out_c:
            for r in range(world):
                all_lens.append(np.load(os.path.join(tmp_dir, f"part_{r:02d}.len.npy")))
                p_b = os.path.join(tmp_dir, f"part_{r:02d}.u16")
                p_c = os.path.join(tmp_dir, f"part_cat_{r:02d}.u8")
                with open(p_b, "rb") as inp_b:
                    shutil.copyfileobj(inp_b, out_b, length=16 * 1024 * 1024)
                with open(p_c, "rb") as inp_c:
                    shutil.copyfileobj(inp_c, out_c, length=8 * 1024 * 1024)
                try:
                    os.remove(p_b)
                    os.remove(p_c)
                except OSError:
                    pass
        full_lens = np.concatenate(all_lens)
        idx = np.zeros(len(full_lens) + 1, dtype=np.int64)
        np.cumsum(full_lens, out=idx[1:])
        np.save(merged_idx, idx)

    if use_ddp:
        dist.barrier()

    toks = np.memmap(merged_bin, dtype=np.uint16, mode="r")
    cats = np.memmap(merged_cat, dtype=np.uint8, mode="r")
    idx = np.load(merged_idx)
    offs = np.stack([idx[:-1], idx[1:]], axis=1)
    return toks, cats, offs, round(time.perf_counter() - t0, 2)


# ==============================================================================
# 3. Corpus Selection + Holdout Reservation + BOS-Aligned StageLoader
# ==============================================================================

def _compute_session_fingerprints(toks: np.ndarray, offs: np.ndarray):
    n = len(offs)
    h1 = np.zeros(n, dtype=np.uint64)
    h2 = np.zeros(n, dtype=np.uint64)
    sess_hashes = np.zeros(n, dtype=np.uint64)
    for i in range(n):
        lo, hi = int(offs[i, 0]), int(offs[i, 1])
        L = hi - lo
        if L <= 0:
            continue
        p1_hi = min(hi, lo + min(512, max(64, L // 4)))
        c1 = zlib.crc32(toks[lo:p1_hi].tobytes()) & 0xFFFFFFFF
        m_lo = lo + L // 3
        m_hi = min(hi, m_lo + 512)
        c2 = zlib.crc32(toks[m_lo:m_hi].tobytes()) & 0xFFFFFFFF
        h1[i] = c1
        h2[i] = (c1 << 32) | c2
        sess_hashes[i] = np.uint64(((int(c1) * 0x9E3779B97F4A7C15) ^ int(c2) ^ (i * 2654435761)) & 0xFFFFFFFFFFFFFFFF)
    return h1, h2, sess_hashes


def compute_selection_plan(
    toks: np.ndarray,
    cats_mmap: np.ndarray,
    offs: np.ndarray,
    meta_res,
    tier_a_frac: float,
    repo_alpha: float,
    res0_rel: float,
    dup_rel: float,
    stratify_shards: int,
):
    n = len(offs)
    lens = (offs[:, 1] - offs[:, 0]).astype(np.float64)
    h1, h2, sess_hashes = _compute_session_fingerprints(toks, offs)

    args_Synth = np.zeros(n, dtype=np.float64)
    args_Copy = np.zeros(n, dtype=np.float64)
    call_Wrap = np.zeros(n, dtype=np.float64)
    think_Synth = np.zeros(n, dtype=np.float64)
    tool_Resp = np.zeros(n, dtype=np.float64)
    for i in range(n):
        lo, hi = int(offs[i, 0]), int(offs[i, 1])
        if hi <= lo:
            continue
        bc = np.bincount(cats_mmap[lo:hi], minlength=N_CATS)
        tool_Resp[i] = bc[CAT_TOOL_RESP]
        think_Synth[i] = bc[CAT_THINK_SYNTH]
        call_Wrap[i] = bc[CAT_CALL_WRAP]
        args_Copy[i] = bc[CAT_ARGS_COPY]
        args_Synth[i] = bc[CAT_ARGS_SYNTH]

    safe_L = np.maximum(64.0, lens)
    scored_toks = args_Synth + args_Copy
    info_num = 2.6 * args_Synth + 1.0 * args_Copy + 0.35 * call_Wrap + 0.12 * think_Synth
    dens = (info_num + 8.0) / (safe_L + 256.0)
    tr_frac = tool_Resp / safe_L
    wall_pen = np.clip(1.0 - 0.55 * np.maximum(0.0, tr_frac - 0.72) / 0.28, 0.55, 1.0)
    len_bonus = np.clip(np.sqrt(safe_L / 2048.0), 0.35, 1.15)
    q = dens * wall_pen * len_bonus
    q = np.where(scored_toks < 2.0, q * 0.12, q)

    order_q = np.argsort(-q, kind="mergesort")
    seen_h2 = {}
    seen_h1 = {}
    dup_mult = np.ones(n, dtype=np.float64)
    n_exact_dup = 0
    for idx in order_q:
        k2 = int(h2[idx])
        k1 = int(h1[idx])
        c2 = seen_h2.get(k2, 0)
        seen_h2[k2] = c2 + 1
        if c2 > 0:
            dup_mult[idx] = dup_rel / float(c2)
            n_exact_dup += 1
        else:
            c1 = seen_h1.get(k1, 0)
            seen_h1[k1] = c1 + 1
            if c1 >= 2:
                dup_mult[idx] = max(dup_rel, 1.0 / math.sqrt(float(c1)))

    if meta_res is not None:
        repo_ids = meta_res["repo_ids"]
        resolved = meta_res["resolved"]
        has_res = bool(meta_res["has_resolved"])
    else:
        repo_ids = (h1 + 1).astype(np.int64)
        resolved = np.full(n, -1, dtype=np.int8)
        has_res = False

    res_mult = np.ones(n, dtype=np.float64)
    if has_res:
        n_pos = int((resolved == 1).sum())
        n_neg = int((resolved == 0).sum())
        if n_pos >= max(32, int(0.05 * n)) and n_neg >= max(32, int(0.05 * n)):
            res_mult = np.where(resolved == 0, float(res0_rel), 1.0)

    u_repos, inv_repo, repo_counts = np.unique(repo_ids, return_inverse=True, return_counts=True)
    within_rank = np.zeros(n, dtype=np.int32)
    buckets = [[] for _ in range(len(u_repos))]
    for idx in order_q:
        r_b = int(inv_repo[idx])
        within_rank[idx] = len(buckets[r_b])
        buckets[r_b].append(int(idx))

    rank_decay = 1.0 / np.power(1.0 + within_rank.astype(np.float64), float(repo_alpha))
    repo_damp = 1.0 / np.power(np.maximum(1.0, repo_counts[inv_repo].astype(np.float64)), 0.15)
    raw_w = q * dup_mult * res_mult * rank_decay * repo_damp
    pos_mask = lens >= 16
    mean_w = float(raw_w[pos_mask].mean()) if pos_mask.any() else 1.0
    norm_w = raw_w / max(1e-12, mean_w)
    sel_prob = np.clip(norm_w, 0.04, 1.0)
    sel_prob = np.where(pos_mask, sel_prob, 0.0)

    tier_cut = float(np.quantile(q[pos_mask], max(0.0, 1.0 - float(tier_a_frac)))) if pos_mask.any() else 0.0
    tier_a = pos_mask & (q >= tier_cut) & (dup_mult >= 0.99) & (res_mult >= 0.99)
    if int(tier_a.sum()) < max(16, int(0.15 * n)):
        tier_a = pos_mask & (q >= tier_cut)

    eff_shards = max(1, min(int(stratify_shards), max(1, n // 32)))
    shard_of = np.zeros(n, dtype=np.int32)
    repo_order = np.argsort(-repo_counts, kind="mergesort")
    cur_sh = 0
    for r_b in repo_order:
        for doc_i in buckets[int(r_b)]:
            shard_of[doc_i] = cur_sh
            cur_sh = (cur_sh + 1) % eff_shards

    stats = {
        "n_docs": int(n),
        "unique_repos": int(len(u_repos)),
        "has_resolved": bool(has_res),
        "exact_dups": int(n_exact_dup),
        "mean_keep_prob": round(float(sel_prob.mean()), 4),
        "tier_a_docs": int(tier_a.sum()),
        "eff_shards": int(eff_shards),
    }
    return sel_prob, tier_a, shard_of, eff_shards, sess_hashes, repo_ids, repo_counts[inv_repo], q, stats


PHI_INV = 0.6180339887498949


class GoldenEpochResampler:
    def __init__(self, sel_prob: np.ndarray, sess_hashes: np.ndarray, seed: int):
        self.sel_prob = np.asarray(sel_prob, dtype=np.float64)
        h_mix = sess_hashes ^ np.uint64((int(seed) * 0x9E3779B97F4A7C15 + 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF)
        self.u0 = ((h_mix >> np.uint64(11)).astype(np.float64)) * (1.0 / float(1 << 53))

    def sample_mask(self, epoch: int) -> np.ndarray:
        frac = (self.u0 + float(epoch) * PHI_INV) % 1.0
        return frac < self.sel_prob


def select_unseen_repo_holdout(
    offs: np.ndarray,
    cats_mmap: np.ndarray,
    repo_counts_per_doc: np.ndarray,
    q: np.ndarray,
    n_ptr_holdout: int,
    n_cal_holdout: int,
    seed: int,
):
    """Reserves disjoint singleton-repo sessions from `/data/train` for leak-free 2-level stacking:
      - `ptr_holdout_docs`: held-out validation sessions for `FiveViewSessionPointer`
      - `cal_holdout_docs`: disjoint held-out calibration sessions for stacked `NP-FixedShare` / `DynEval`
    Never reads `/data/dev`.
    """
    n_docs = len(offs)
    n_tot = max(0, int(n_ptr_holdout) + int(n_cal_holdout))
    if n_docs <= 8 or n_tot == 0:
        return [], []
    n_tot = min(n_tot, max(2, n_docs // 5))
    lens = offs[:, 1] - offs[:, 0]

    has_args = np.zeros(n_docs, dtype=bool)
    for i in range(n_docs):
        lo, hi = int(offs[i, 0]), int(offs[i, 1])
        if hi - lo >= 64:
            sl = cats_mmap[lo:hi]
            if np.any((sl == CAT_ARGS_COPY) | (sl == CAT_ARGS_SYNTH)):
                has_args[i] = True

    cand = np.flatnonzero((repo_counts_per_doc == 1) & has_args & (lens >= 512))
    if len(cand) < n_tot:
        cand = np.flatnonzero(has_args & (lens >= 256))
    if len(cand) < n_tot:
        cand = np.flatnonzero(lens >= 32)
    if len(cand) == 0:
        cand = np.arange(n_docs, dtype=np.int64)

    rng = np.random.default_rng((int(seed), 77713))
    cand_shuf = rng.permutation(cand)
    chosen = [int(x) for x in cand_shuf[: min(len(cand_shuf), n_tot)]]
    n_cal_eff = min(int(n_cal_holdout), max(1, len(chosen) // 3)) if int(n_cal_holdout) > 0 else 0
    cal_docs = sorted(chosen[:n_cal_eff])
    ptr_docs = sorted(chosen[n_cal_eff:])
    return ptr_docs, cal_docs


def build_eval_aligned_bins(
    offs: np.ndarray,
    T: int,
    sess_indices: np.ndarray,
    one_win_per_sess: bool = True,
    sess_hashes: np.ndarray = None,
    ctx_warmup: int = 4096,
    epoch: int = 0,
):
    T = int(T)
    S = max(1, T // 2)
    W_ctx = min(max(0, int(ctx_warmup)), S)
    bins = []
    short_segs = []

    for s_raw in sess_indices:
        s = int(s_raw)
        slo, shi = int(offs[s, 0]), int(offs[s, 1])
        L = shi - slo
        if L <= 1:
            continue
        if L <= T:
            short_segs.append((s, slo, shi, 0))
            continue

        max_off = L - T
        cand = []
        lo = 0
        while True:
            hi = min(L, lo + T)
            sf = 0 if lo == 0 else max(0, (lo + S) - hi + S)
            if lo > 0:
                sf = min(hi - lo - 1, max(W_ctx, S - (T - (hi - lo)) if (hi - lo) == T else W_ctx))
                sf = min(hi - lo - 1, W_ctx if W_ctx > 0 else S)
            cand.append((s, slo + lo, slo + hi, int(sf)))
            if hi >= L:
                break
            lo += S
            if lo > max_off:
                lo = max_off

        if one_win_per_sess and len(cand) > 1:
            h_val = int(sess_hashes[s]) if sess_hashes is not None else (s * 2654435761)
            pick = (h_val + int(epoch)) % len(cand)
            chosen = [cand[pick]]
        else:
            chosen = cand

        for seg in chosen:
            seg_L = seg[2] - seg[1]
            if seg_L == T:
                bins.append([seg])
            else:
                short_segs.append(seg)

    if short_segs:
        short_segs.sort(key=lambda x: -(x[2] - x[1]))
        open_bins = []
        open_rem = []
        for seg in short_segs:
            seg_L = seg[2] - seg[1]
            placed = False
            for b_i in range(len(open_bins)):
                if open_rem[b_i] >= seg_L:
                    open_bins[b_i].append(seg)
                    open_rem[b_i] -= seg_L
                    placed = True
                    break
            if not placed:
                open_bins.append([seg])
                open_rem.append(T - seg_L)
        bins.extend(open_bins)

    return bins


def compute_bin_costs(bins, T: int, layer_windows=None) -> np.ndarray:
    n = len(bins)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    T_f = float(max(1, T))
    costs = np.empty(n, dtype=np.float64)
    for i, b in enumerate(bins):
        area = 0.0
        used = 0
        for _, a_lo, a_hi, _ in b:
            L = a_hi - a_lo
            used += L
            area += float(L) * float(L)
        rem = T - used
        if rem > 0:
            n_full = rem // 2048
            r_last = rem % 2048
            area += float(n_full * 2048 * 2048 + r_last * r_last)
        costs[i] = area / (T_f * T_f)
    return costs


def pack_epoch_sharded_bins(
    offs: np.ndarray,
    T: int,
    shard_of: np.ndarray,
    eff_shards: int,
    resampler: GoldenEpochResampler,
    sess_hashes: np.ndarray,
    one_win_per_sess: bool,
    ctx_warmup: int,
    epoch: int,
    layer_windows=None,
):
    keep_mask = resampler.sample_mask(epoch) if resampler is not None else np.ones(len(offs), dtype=bool)
    all_bins = []
    shard_bounds = [0]
    if eff_shards <= 1:
        s_idx = np.flatnonzero(keep_mask)
        if len(s_idx) > 0:
            all_bins = build_eval_aligned_bins(
                offs, T, s_idx, one_win_per_sess=one_win_per_sess,
                sess_hashes=sess_hashes, ctx_warmup=ctx_warmup, epoch=epoch,
            )
        shard_bounds = [0, len(all_bins)]
    else:
        for sh in range(eff_shards):
            s_idx = np.flatnonzero((shard_of == sh) & keep_mask)
            if len(s_idx) > 0:
                all_bins.extend(
                    build_eval_aligned_bins(
                        offs, T, s_idx, one_win_per_sess=one_win_per_sess,
                        sess_hashes=sess_hashes, ctx_warmup=ctx_warmup, epoch=epoch,
                    )
                )
            shard_bounds.append(len(all_bins))
    if not all_bins:
        all_bins = [[(0, 0, min(T, int(offs[-1, 1]) if len(offs) else T), 0)]]
        shard_bounds = [0, 1]
    return all_bins, shard_bounds, compute_bin_costs(all_bins, T, layer_windows=layer_windows)


def build_serpentine_workmatched_perm(
    shard_bounds, bin_costs: np.ndarray, B: int, bl: int, work_match_block: int, seed: int, epoch: int
) -> np.ndarray:
    n_bins = int(shard_bounds[-1]) if shard_bounds else 0
    if n_bins == 0:
        return np.zeros(0, dtype=np.int64)
    B = max(1, int(B))
    bl = max(1, int(bl))
    rng = np.random.default_rng((seed, 99991, epoch))
    if n_bins < B:
        reps = (B + n_bins - 1) // n_bins
        return rng.permutation(np.tile(np.arange(n_bins, dtype=np.int64), reps)[:B])

    parts = []
    for lo_s, hi_s in zip(shard_bounds[:-1], shard_bounds[1:]):
        if hi_s > lo_s:
            parts.append(lo_s + rng.permutation(hi_s - lo_s).astype(np.int64))
    perm = np.concatenate(parts) if parts else rng.permutation(n_bins).astype(np.int64)
    pad_need = (B - (len(perm) % B)) % B
    if pad_need > 0:
        perm = np.concatenate([perm, rng.integers(0, n_bins, size=pad_need, dtype=np.int64)])

    blk_target = max(2 * B, int(work_match_block) * bl)
    blk_sz = (blk_target // B) * B
    if B > 1 and len(perm) >= 2 * B and blk_sz >= 2 * B:
        n_full = (len(perm) // blk_sz) * blk_sz
        for off_b in range(0, n_full, blk_sz):
            chunk = perm[off_b : off_b + blk_sz]
            jitter = rng.uniform(0.0, 0.008, size=len(chunk))
            sc = chunk[np.argsort(bin_costs[chunk] + jitter, kind="mergesort")]
            if bl > 1:
                n_bun = blk_sz // bl
                cols = []
                for c_i in range(bl):
                    sl = sc[c_i * n_bun : (c_i + 1) * n_bun]
                    cols.append(sl if (c_i % 2 == 0) else sl[::-1])
                bun = np.stack(cols, axis=1)
            else:
                bun = sc[:, None]
            bun_cost = bin_costs[bun].sum(axis=1)
            bun_ord = np.argsort(bun_cost, kind="mergesort")
            bun_sorted = bun[bun_ord]
            n_steps_blk = len(bun_sorted) // (B // bl)
            w_eff = B // bl
            step_perm = rng.permutation(n_steps_blk)
            bun_grouped = bun_sorted.reshape(n_steps_blk, w_eff, bl)[step_perm]
            perm[off_b : off_b + blk_sz] = bun_grouped.reshape(-1)
    return perm


def assemble_and_tag_bin_fast(
    toks: np.ndarray,
    cats_mmap: np.ndarray,
    bin_segs,
    T: int,
    bos_id: int,
    eos_id: int,
    bos_align: bool = True,
):
    """Zero-regex O(T) bin assembler with exact `nanotb/bpb.py` `bos_align` continuation prepending."""
    ids = np.full(T, eos_id, dtype=np.int64)
    cats = np.zeros(T, dtype=np.uint8)
    elig_tgt = np.zeros(T, dtype=bool)
    pos = 0
    for s_idx, a_lo, a_hi, sf in bin_segs:
        L = min(a_hi - a_lo, T - pos)
        if L <= 0:
            break
        if bos_align and bos_id is not None and bos_id >= 0 and L >= 2 and int(toks[a_lo]) != int(bos_id):
            ids[pos] = int(bos_id)
            ids[pos + 1 : pos + L] = toks[a_lo : a_lo + L - 1]
            sf_c = max(1, min(int(sf), L))
            if sf_c < L:
                elig_tgt[pos + sf_c : pos + L] = True
                cats[pos + sf_c : pos + L] = cats_mmap[a_lo + sf_c - 1 : a_lo + L - 1]
        else:
            ids[pos : pos + L] = toks[a_lo : a_lo + L]
            sf_c = max(1, min(int(sf), L))
            if sf_c < L:
                elig_tgt[pos + sf_c : pos + L] = True
                cats[pos + sf_c : pos + L] = cats_mmap[a_lo + sf_c : a_lo + L]
        pos += L
        if pos >= T:
            break

    rem = T - pos
    while rem > 0:
        step = min(2048, rem)
        if bos_id is not None and bos_id >= 0 and step >= 2:
            ids[pos] = bos_id
        pos += step
        rem -= step

    return ids, cats, elig_tgt


def build_dense_targets(
    ids_2d: np.ndarray,
    cats_2d: np.ndarray,
    elig_tgt_2d: np.ndarray,
    eos_id: int,
    bos_id: int | None = None,
):
    tgt0_2d = np.roll(ids_2d, -1, axis=1)
    cat_tgt = np.roll(cats_2d, -1, axis=1)
    elig_pred = np.roll(elig_tgt_2d, -1, axis=1)
    boundary = (ids_2d == eos_id) | (tgt0_2d == eos_id) | (~elig_pred)
    if bos_id is not None and int(bos_id) >= 0:
        boundary |= tgt0_2d == int(bos_id)
    boundary[:, -1] = True
    valid = ~boundary
    return tgt0_2d.reshape(-1), cat_tgt.reshape(-1), valid.reshape(-1)


class StageLoader:
    RING_DEPTH = 4

    def __init__(
        self,
        toks: np.ndarray,
        cats_mmap: np.ndarray,
        T: int,
        B: int,
        rank: int,
        world: int,
        data_seed: int,
        bos_id: int,
        eos_id: int,
        bos_align: bool,
        work_match_block: int,
        epoch_cache: dict,
        pack_fn,
        start_ep: int = 0,
        start_frac: float = 0.0,
        autostart: bool = True,
    ):
        self.toks, self.cats_mmap = toks, cats_mmap
        self.T, self.B = int(T), int(B)
        self.world = int(world)
        self.bl = max(1, self.B // self.world)
        self.N_loc = self.bl * self.T
        self.lo = rank * self.bl
        self.data_seed = int(data_seed)
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        self.bos_align = bool(bos_align)
        self.eff_bos_id = self.bos_id if self.bos_align else None
        self.work_match_block = int(work_match_block)
        self.epoch_cache = epoch_cache
        self.pack_fn = pack_fn

        self._cur_ep = -1
        self._load_epoch(int(start_ep))
        n_ep_steps = max(1, len(self._perm) // self.B)
        self.ep_step = min(n_ep_steps - 1, max(0, int(round(float(start_frac) * n_ep_steps))))
        self._init_ep = self._cur_ep
        self._init_ep_step = self.ep_step

        self._pin = torch.cuda.is_available()
        self._slots = []
        for _ in range(self.RING_DEPTH):
            self._slots.append({
                "ids": torch.empty(self.N_loc, dtype=torch.long, pin_memory=self._pin),
                "cu": torch.empty(self.N_loc + 1, dtype=torch.int32, pin_memory=self._pin),
                "pos": torch.empty(self.N_loc, dtype=torch.long, pin_memory=self._pin),
                "dk": torch.empty(self.N_loc, dtype=torch.bool, pin_memory=self._pin),
                "tgt": torch.empty(self.N_loc, dtype=torch.long, pin_memory=self._pin),
                "cat": torch.empty(self.N_loc, dtype=torch.uint8, pin_memory=self._pin),
                "val": torch.empty(self.N_loc, dtype=torch.bool, pin_memory=self._pin),
                "evt": torch.cuda.Event() if self._pin else None,
            })

        self.free_q = queue.Queue(maxsize=self.RING_DEPTH)
        for s_i in range(self.RING_DEPTH):
            self.free_q.put(s_i)
        self.q = queue.Queue(maxsize=self.RING_DEPTH)
        self._in_flight_slot = None
        self._stop_evt = threading.Event()
        self._started = False
        self._thr = None
        if autostart:
            self.start()

    def _load_epoch(self, ep: int):
        if ep == self._cur_ep:
            return
        key = (self.T, ep)
        if key in self.epoch_cache:
            bins, shard_bounds, bin_costs = self.epoch_cache[key]
        else:
            bins, shard_bounds, bin_costs = self.pack_fn(self.T, ep)
            self.epoch_cache[key] = (bins, shard_bounds, bin_costs)
        self.bins = bins
        self.shard_bounds = shard_bounds
        self.bin_costs = bin_costs
        self._perm = build_serpentine_workmatched_perm(
            shard_bounds, bin_costs, self.B, self.bl, self.work_match_block, self.data_seed, ep
        )
        self._cur_ep = ep

    def start(self):
        if not self._started:
            self._started = True
            self._thr = threading.Thread(target=self._worker, daemon=True)
            self._thr.start()

    def _worker(self):
        ids_2d = np.empty((self.bl, self.T), dtype=np.int64)
        cats_2d = np.empty((self.bl, self.T), dtype=np.uint8)
        elig_2d = np.empty((self.bl, self.T), dtype=bool)
        while not self._stop_evt.is_set():
            try:
                slot_idx = self.free_q.get(timeout=0.05)
            except queue.Empty:
                continue
            slot = self._slots[slot_idx]
            if slot["evt"] is not None:
                slot["evt"].synchronize()

            n_ep_steps = max(1, len(self._perm) // self.B)
            if self.ep_step >= n_ep_steps:
                self._load_epoch(self._cur_ep + 1)
                self.ep_step = 0
            base = self.ep_step * self.B + self.lo
            b_idxs = self._perm[base : base + self.bl]
            self.ep_step += 1

            for r_i, b_idx in enumerate(b_idxs):
                ids_r, cats_r, elig_r = assemble_and_tag_bin_fast(
                    self.toks, self.cats_mmap, self.bins[int(b_idx)],
                    self.T, self.bos_id, self.eos_id, bos_align=self.bos_align,
                )
                ids_2d[r_i] = ids_r
                cats_2d[r_i] = cats_r
                elig_2d[r_i] = elig_r

            cu_np, max_len, pos_np, dk_np = M.doc_boundaries_and_pos_np(
                ids_2d, eos_id=self.eos_id, bos_id=self.eff_bos_id
            )
            tgt_np, cat_np, val_np = build_dense_targets(
                ids_2d, cats_2d, elig_2d, self.eos_id, bos_id=self.eff_bos_id
            )
            cu_len = len(cu_np)

            slot["ids"].numpy()[:] = ids_2d.reshape(-1)
            slot["cu"].numpy()[:cu_len] = cu_np
            slot["pos"].numpy()[:] = pos_np
            slot["dk"].numpy()[:] = dk_np
            slot["tgt"].numpy()[:] = tgt_np
            slot["cat"].numpy()[:] = cat_np
            slot["val"].numpy()[:] = val_np

            while not self._stop_evt.is_set():
                try:
                    self.q.put((slot_idx, cu_len, max_len), timeout=0.05)
                    break
                except queue.Full:
                    continue

    def next_batch(self, device: torch.device):
        if self._in_flight_slot is not None:
            prev_idx = self._in_flight_slot
            prev_slot = self._slots[prev_idx]
            if prev_slot["evt"] is not None:
                prev_slot["evt"].record(torch.cuda.current_stream(device))
            self.free_q.put(prev_idx)
            self._in_flight_slot = None

        slot_idx, cu_len, max_len = self.q.get()
        self._in_flight_slot = slot_idx
        s = self._slots[slot_idx]
        nb = self._pin and (device.type == "cuda")
        ids_g = s["ids"].to(device, non_blocking=nb)
        cu_g = s["cu"][:cu_len].to(device, non_blocking=nb)
        pos_g = s["pos"].to(device, non_blocking=nb)
        dk_g = s["dk"].to(device, non_blocking=nb)
        tgt_g = s["tgt"].to(device, non_blocking=nb)
        cat_g = s["cat"].to(device, non_blocking=nb)
        val_g = s["val"].to(device, non_blocking=nb)
        return ids_g, cu_g, max_len, pos_g, dk_g, tgt_g, cat_g, val_g

    def cursor_state(self, consumed_steps: int):
        ep = int(self._init_ep)
        rem = int(self._init_ep_step) + int(consumed_steps)
        while True:
            key = (self.T, ep)
            if key in self.epoch_cache:
                bins, _, _ = self.epoch_cache[key]
            else:
                bins, sb, bc = self.pack_fn(self.T, ep)
                self.epoch_cache[key] = (bins, sb, bc)
            n_ep_steps = max(1, (len(bins) + self.B - 1) // self.B)
            if rem < n_ep_steps:
                return ep, float(rem) / float(n_ep_steps)
            rem -= n_ep_steps
            ep += 1

    def stop(self):
        self._stop_evt.set()
        if self._in_flight_slot is not None:
            prev_idx = self._in_flight_slot
            prev_slot = self._slots[prev_idx]
            if prev_slot["evt"] is not None and torch.cuda.is_available():
                prev_slot["evt"].record()
            try:
                self.free_q.put_nowait(prev_idx)
            except queue.Full:
                pass
            self._in_flight_slot = None
        if self._thr is not None:
            self._thr.join(timeout=1.5)


# ==============================================================================
# 4. Role-Weighted WSD Schedule + Stacked NP-FixedShare / DynEval Calibration
# ==============================================================================

def get_cat_weights(t_frac: float) -> np.ndarray:
    alpha = min(1.0, max(0.0, (float(t_frac) - 0.15) / 0.65))
    w = np.zeros(N_CATS, dtype=np.float32)
    w[CAT_OTHER_CTX] = 0.08 * (1.0 - alpha) + 0.05 * alpha
    w[CAT_TOOL_RESP] = 0.07 * (1.0 - alpha) + 0.04 * alpha
    w[CAT_THINK_SYNTH] = 0.48 * (1.0 - alpha) + 0.42 * alpha
    w[CAT_THINK_COPY] = 0.22 * (1.0 - alpha) + 0.16 * alpha
    w[CAT_REPLY] = 0.35 * (1.0 - alpha) + 0.28 * alpha
    w[CAT_CALL_WRAP] = 1.35
    w[CAT_ARGS_COPY] = 1.15 * (1.0 - alpha) + 0.90 * alpha
    w[CAT_ARGS_SYNTH] = 2.65 * (1.0 - alpha) + 3.05 * alpha
    return w


def clock_wsd_schedule(step: int, t_frac: float, warmup_steps: int, decay_start: float, min_lr_frac: float) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    if t_frac <= decay_start:
        return 1.0
    prog = min(1.0, max(0.0, (t_frac - decay_start) / max(1e-6, 1.0 - decay_start)))
    return float(min_lr_frac) + 0.5 * (1.0 - float(min_lr_frac)) * (1.0 + math.cos(math.pi * prog))


def verify_wrapper_causality(runner: M._M, sample_ids: list[int], device: torch.device) -> float:
    if len(sample_ids) < 32:
        return 0.0
    n = min(len(sample_ids), 256, int(runner.context))
    split = n // 2
    V = int(runner.model.c["vocab"])
    full = torch.tensor([sample_ids[:n]], dtype=torch.long, device=device)
    pert = full.clone()
    pert[:, split:] = (pert[:, split:] + 7) % max(16, V - 16)
    with torch.no_grad():
        a = runner.logits(full)[:, :split].float()
        b = runner.logits(pert)[:, :split].float()
    return float((a - b).abs().max().item())


def calibrate_stacked_postproc(
    model: M.MHGAU,
    ctok: M.CopyTikTok,
    head_fisher: torch.Tensor,
    holdout_texts: list[str],
    context_len: int,
    dyn_chunk: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    pointer=None,
    enable_fixedshare: bool = True,
    enable_dyn_eval: bool = False,
):
    """Calibrates GPU Triton `NP-FixedShare` (and optional `3TS DynEval`) stacked on top of
    `FiveViewSessionPointer` using exact `nanotb.bpb.plan` windows on unseen-repo `/data/train` sessions.
    """
    t0 = time.perf_counter()
    ptr_on = pointer is not None
    base_cfg = {
        "enabled": False,
        "pointer_enabled": bool(ptr_on),
        "head_mode": "sph_multits",
        "lr_head": 0.0,
        "eta_ultra": 0.0,
        "eta_fast": 0.0,
        "eta_slow": 0.0,
        "chunk": int(dyn_chunk),
        "fs_enabled": False,
        "fs_prior_tool": 0.0,
        "fs_prior_ctx": 0.0,
    }
    if not holdout_texts or (not enable_fixedshare and not enable_dyn_eval):
        return base_cfg, {"calibrated": False, "reason": "disabled_or_no_holdout"}

    from nanotb.bpb import plan as bpb_plan, window_len as bpb_window_len

    runner0 = M._M(
        model, ctok, device, context_len, dyn_cfg=base_cfg, head_fisher=head_fisher, pointer=pointer
    )
    L_win = bpb_window_len(runner0)
    V = int(model.c["vocab"])
    Wh0 = model.lm_head.weight.detach().float()

    my_texts = holdout_texts[rank::world]
    win_cache = []
    sample_ids_for_check = None

    for txt in my_texts:
        if not txt or len(txt) < 128:
            continue
        ids_list = ctok.encode(txt)
        n_tok = len(ids_list)
        if n_tok < 32:
            continue
        if sample_ids_for_check is None and n_tok >= 64:
            sample_ids_for_check = ([int(runner0.bos_id)] + ids_list[:255]) if runner0.bos_id is not None else ids_list[:256]

        t_starts, t_ends = ctok.offsets_arrays_from_ids(np.asarray(ids_list, dtype=np.int64))
        _, _, _, _, ar_sp = _extract_session_char_spans(txt)
        if not ar_sp:
            continue
        is_arg = np.zeros(n_tok, dtype=bool)
        for c_lo, c_hi in ar_sp:
            i0 = int(np.searchsorted(t_ends, c_lo, side="right"))
            i1 = int(np.searchsorted(t_starts, c_hi, side="left"))
            if i1 > i0:
                is_arg[i0:i1] = True
        if not is_arg.any():
            continue

        wins = list(bpb_plan(n_tok, L_win, runner0.bos_id, int(ids_list[0])))
        # Cap at 2 windows per calibration doc so calibration finishes in ~2.5s
        for lo, hi, s_lo, prepend in wins[-2:]:
            seg_args = is_arg[s_lo:hi]
            if not seg_args.any():
                continue
            win_ids = ([int(runner0.bos_id)] + ids_list[lo:hi]) if prepend else ids_list[lo:hi]
            T_w = len(win_ids)
            if T_w < 8:
                continue
            ids_2d = torch.tensor([win_ids], dtype=torch.long, device=device)
            ids_1d = ids_2d[0]
            with torch.no_grad():
                cu, _, pos_ids, dk = M.doc_boundaries_and_pos(
                    ids_2d, eos_id=runner0.eos_id, bos_id=runner0.bos_id
                )
                cos = runner0._rope[0].index_select(0, pos_ids)
                sin = runner0._rope[1].index_select(0, pos_ids)
                lp = torch.log1p(pos_ids.float() * (1.0 / 16.0))
                sl = (~dk) | (ids_1d == runner0.eot_id) if runner0.eot_id >= 0 else (~dk)
                h_st = model.hidden(ids_1d, cos, sin, dk, cu, max(1, T_w), log_pos=lp, sink_local=sl)
                W_dt = Wh0.to(h_st.dtype)
                logits_trunk = torch.empty((T_w, V), dtype=torch.float32, device=device)
                for i0 in range(0, T_w, 4096):
                    logits_trunk[i0 : i0 + 4096] = (h_st[i0 : i0 + 4096] @ W_dt.t()).float()
                logits_ptr = logits_trunk.clone()
                if ptr_on:
                    runner0._apply_pointer_1d(ids_1d, h_st, logits_ptr)

            w_np, reset_np = M.compute_causal_role_and_reset(win_ids, runner0._role_tbl, w_think_ident=0.12)
            off = 1 if prepend else 0
            q_rel = np.flatnonzero(seg_args)
            # In nanotb/bpb.py: target at corpus index `k` (`s_lo <= k < hi`) is predicted by
            # window logit index `(k - lo) + off - 1` (`>= 0` whenever `k > lo` or `prepend == True`)!
            k_corp = s_lo + q_rel
            q_win = (k_corp - lo) + off - 1
            valid_q = q_win >= 0
            if not valid_q.any():
                continue
            q_win_t = torch.from_numpy(q_win[valid_q].astype(np.int64)).to(device)
            tgt_ids_np = np.asarray([ids_list[int(k)] for k in k_corp[valid_q]], dtype=np.int64)
            tgt_t = torch.from_numpy(tgt_ids_np).to(device)
            n_bytes = float(ctok.pb_lens[tgt_ids_np].sum())
            if n_bytes < 8.0:
                continue

            def _win_nll(lgt_2d: torch.Tensor) -> float:
                rows = lgt_2d.index_select(0, q_win_t)
                lse = torch.logsumexp(rows, dim=-1)
                z_y = rows.gather(1, tgt_t[:, None])[:, 0]
                return float((lse - z_y).double().sum().item())

            nll_trunk = _win_nll(logits_trunk)
            nll_ptr = _win_nll(logits_ptr)
            win_cache.append({
                "ids_1d": ids_1d,
                "dk": dk,
                "w_np": w_np,
                "logits_base": logits_ptr,
                "q_win_t": q_win_t,
                "tgt_t": tgt_t,
                "n_bytes": n_bytes,
                "nll_trunk": nll_trunk,
                "nll_ptr": nll_ptr,
            })

    agg0 = torch.zeros(4, dtype=torch.float64, device=device)
    for wc in win_cache:
        agg0[0] += wc["nll_trunk"]
        agg0[1] += wc["nll_ptr"]
        agg0[2] += wc["n_bytes"]
        agg0[3] += 1.0
    if use_ddp:
        dist.all_reduce(agg0)

    tot_trunk_nll, tot_ptr_nll, tot_bytes, tot_wins = [float(x) for x in agg0.tolist()]
    if tot_bytes < 64.0 or tot_wins < 1.0:
        return base_cfg, {"calibrated": False, "reason": "insufficient_arg_bytes"}

    ln2_b = tot_bytes * math.log(2.0)
    trunk_bpb = tot_trunk_nll / ln2_b
    ptr_bpb = tot_ptr_nll / ln2_b

    best_cfg = dict(base_cfg)
    best_bpb = ptr_bpb
    fs_candidates = []
    if enable_fixedshare:
        fs_candidates = [
            {"fs_prior_tool": 0.015, "fs_prior_ctx": 0.006, "fs_eta": 0.70, "fs_alpha": 0.08, "fs_kappa_glob": 5.0, "fs_kappa_loc": 3.0},
            {"fs_prior_tool": 0.030, "fs_prior_ctx": 0.012, "fs_eta": 0.75, "fs_alpha": 0.07, "fs_kappa_glob": 4.0, "fs_kappa_loc": 2.5},
            {"fs_prior_tool": 0.055, "fs_prior_ctx": 0.020, "fs_eta": 0.80, "fs_alpha": 0.06, "fs_kappa_glob": 3.5, "fs_kappa_loc": 2.0},
            {"fs_prior_tool": 0.085, "fs_prior_ctx": 0.030, "fs_eta": 0.85, "fs_alpha": 0.05, "fs_kappa_glob": 3.0, "fs_kappa_loc": 1.8},
        ]

    best_fs_gain = 0.0
    best_fs_winrate = 0.0
    for cand in fs_candidates:
        c_cfg = dict(base_cfg)
        c_cfg.update(cand)
        c_cfg["fs_enabled"] = True
        c_agg = torch.zeros(2, dtype=torch.float64, device=device)
        for wc in win_cache:
            with torch.no_grad():
                lgt_mix = np_fixedshare_mix_logits(
                    wc["logits_base"], wc["ids_1d"], wc["dk"], wc["w_np"],
                    runner0._canon_lut, runner0._any_to_json1, runner0._any_to_bash2, c_cfg,
                )
                rows = lgt_mix.index_select(0, wc["q_win_t"])
                nll_c = float((torch.logsumexp(rows, dim=-1) - rows.gather(1, wc["tgt_t"][:, None])[:, 0]).double().sum().item())
            c_agg[0] += nll_c
            if nll_c + 1e-6 < wc["nll_ptr"]:
                c_agg[1] += 1.0
        if use_ddp:
            dist.all_reduce(c_agg)
        c_bpb = float(c_agg[0].item()) / ln2_b
        c_wr = float(c_agg[1].item()) / max(1.0, tot_wins)
        gain = ptr_bpb - c_bpb
        if gain >= 0.00010 and c_wr >= 0.50 and c_bpb < best_bpb:
            best_bpb = c_bpb
            best_fs_gain = gain
            best_fs_winrate = c_wr
            best_cfg = c_cfg

    # Verify strict causality on rank-local sample before accepting stacked config
    runner_test = M._M(
        model, ctok, device, context_len, dyn_cfg=best_cfg, head_fisher=head_fisher, pointer=pointer
    )
    local_diff = verify_wrapper_causality(runner_test, sample_ids_for_check or [], device)
    diff_t = torch.tensor([local_diff], dtype=torch.float64, device=device)
    if use_ddp:
        dist.all_reduce(diff_t, op=dist.ReduceOp.MAX)
    max_causal_diff = float(diff_t.item())
    if max_causal_diff > 1e-4:
        best_cfg = dict(base_cfg)
        best_bpb = ptr_bpb
        best_fs_gain = 0.0

    info = {
        "calibrated": True,
        "windows": int(tot_wins),
        "arg_bytes": int(tot_bytes),
        "trunk_bpb": round(trunk_bpb, 6),
        "pointer_bpb": round(ptr_bpb, 6),
        "pointer_gain_bpb": round(trunk_bpb - ptr_bpb, 6),
        "stacked_bpb": round(best_bpb, 6),
        "fs_enabled": bool(best_cfg.get("fs_enabled", False)),
        "fs_gain_bpb": round(best_fs_gain, 6),
        "fs_win_rate": round(best_fs_winrate, 4),
        "causal_max_diff": max_causal_diff,
        "cal_s": round(time.perf_counter() - t0, 2),
    }
    if rank == 0:
        print(f"[stacked holdout cal] {info}", flush=True)
    return best_cfg, info


# ==============================================================================
# 5. Main Pretraining + Two-Level Stacking Pipeline
# ==============================================================================

def _cleanup_retok_dir(tmp_dir, rank: int):
    if tmp_dir and rank == 0 and os.path.isdir(tmp_dir):
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _run_main():
    t_wall0 = time.perf_counter()
    args = parse_args()

    use_ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if use_ddp:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world = int(os.environ["WORLD_SIZE"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group("nccl", device_id=torch.device("cuda", local_rank))
        device = torch.device("cuda", local_rank)
    else:
        rank = 0
        local_rank = 0
        world = 1
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    eff_seed = int(args.seed) + int(args.seed_offset)
    torch.manual_seed(eff_seed)
    np.random.seed(eff_seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(eff_seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    retok_tmp_dir = None
    loader = None
    _run_ok = False

    try:
        split_dir, src_toks, src_offs, tok_src_path = find_data(args.data)
        gz_path = find_sessions_gz(split_dir)
        n_docs = len(src_offs)

        meta_scanner = AsyncMetadataScanner(gz_path, n_docs, timeout_s=args.meta_timeout_s) if rank == 0 else None
        src_dec = SourceDecoder(tok_src_path, src_toks, src_offs)

        # Allocate shared retok_tmp_dir first (used for rank-0 -> all-ranks tokenizer & plan broadcast too)
        if rank == 0:
            os.makedirs(args.out, exist_ok=True)
            retok_tmp_dir = _pick_retok_dir(len(src_toks), args.out)
            dir_bytes = retok_tmp_dir.encode("utf-8")
        else:
            dir_bytes = b""
        if use_ddp:
            dsz = torch.tensor([len(dir_bytes)], dtype=torch.int64, device=device)
            dist.broadcast(dsz, src=0)
            dbuf = torch.empty(int(dsz.item()), dtype=torch.uint8, device=device)
            if rank == 0:
                dbuf.copy_(torch.frombuffer(bytearray(dir_bytes), dtype=torch.uint8).to(device))
            dist.broadcast(dbuf, src=0)
            if rank != 0:
                retok_tmp_dir = bytes(dbuf.cpu().numpy()).decode("utf-8")

        # Fit 4-View Isomorphic `StrictIsoBashBPE` on rank 0 and broadcast via shared custom_tok.json
        t_tok0 = time.perf_counter()
        tok_share_path = os.path.join(retok_tmp_dir, "custom_tok_init.json")
        if rank == 0:
            ctok = fit_copy_tokenizer(
                src_dec, n_docs,
                vocab_size=args.tok_vocab,
                fit_docs=args.tok_fit_docs if bool(args.fit_custom_tok) else 64,
                max_mb=args.tok_fit_max_mb if bool(args.fit_custom_tok) else 2.0,
                seed=eff_seed,
            )
            ctok.save(tok_share_path)
        if use_ddp:
            dist.barrier()
        if rank != 0:
            ctok = M.CopyTikTok.load(tok_share_path)
        if rank == 0:
            print(
                f"[tok] StrictIsoBashBPE V={ctok.vocab_size} bos={ctok.bos_id} eos={ctok.eos_id} "
                f"fit_s={time.perf_counter()-t_tok0:.2f}s",
                flush=True,
            )

        tagger = ToolArgsTokenTagger(ctok)

        retok_out = retok_and_pretag_parallel(
            ctok, tagger, src_dec, n_docs, retok_tmp_dir,
            rank, world, use_ddp, max_s=args.retok_max_s,
        )
        if retok_out is None:
            raise RuntimeError("retok_and_pretag_parallel exceeded timeout or failed")
        toks, cats_mmap, offs, retok_s = retok_out
        if rank == 0:
            print(
                f"[retok+pretag] docs={len(offs)} tokens={int(offs[-1, 1])/1e6:.2f}M dt={retok_s:.2f}s",
                flush=True,
            )

        # Compute selection plan & leak-free unseen-repo holdout split on rank 0, broadcast to all ranks
        if rank == 0:
            meta_res = meta_scanner.get(wait_s=6.0) if meta_scanner is not None else None
            sel_prob, tier_a, shard_of, eff_shards, sess_hashes, _, repo_cnt_doc, q_scores, sel_stats = compute_selection_plan(
                toks, cats_mmap, offs, meta_res,
                tier_a_frac=args.tier_a_frac,
                repo_alpha=args.repo_alpha,
                res0_rel=args.res0_rel,
                dup_rel=args.dup_rel,
                stratify_shards=args.stratify_shards,
            )
            ptr_holdout, cal_holdout = select_unseen_repo_holdout(
                offs, cats_mmap, repo_cnt_doc, q_scores,
                n_ptr_holdout=args.pointer_holdout_docs if bool(args.enable_pointer) else 0,
                n_cal_holdout=args.dyn_holdout_docs if (bool(args.enable_fixedshare) or bool(args.enable_dyn_eval)) else 0,
                seed=eff_seed,
            )
            all_holdout = set(ptr_holdout) | set(cal_holdout)
            for h_doc in all_holdout:
                if 0 <= h_doc < len(sel_prob):
                    sel_prob[h_doc] = 0.0
                    tier_a[h_doc] = False
            sel_stats["ptr_holdout_docs"] = len(ptr_holdout)
            sel_stats["cal_holdout_docs"] = len(cal_holdout)
            plan_blob = json.dumps({
                "eff_shards": int(eff_shards),
                "ptr_holdout": ptr_holdout,
                "cal_holdout": cal_holdout,
                "sel_stats": sel_stats,
            }).encode("utf-8")
            np.save(os.path.join(retok_tmp_dir, "sel_prob.npy"), sel_prob)
            np.save(os.path.join(retok_tmp_dir, "tier_a.npy"), tier_a)
            np.save(os.path.join(retok_tmp_dir, "shard_of.npy"), shard_of)
            np.save(os.path.join(retok_tmp_dir, "sess_hashes.npy"), sess_hashes)
        else:
            plan_blob = b""

        if use_ddp:
            psz = torch.tensor([len(plan_blob)], dtype=torch.int64, device=device)
            dist.broadcast(psz, src=0)
            pbuf = torch.empty(int(psz.item()), dtype=torch.uint8, device=device)
            if rank == 0:
                pbuf.copy_(torch.frombuffer(bytearray(plan_blob), dtype=torch.uint8).to(device))
            dist.broadcast(pbuf, src=0)
            if rank != 0:
                info_p = json.loads(bytes(pbuf.cpu().numpy()).decode("utf-8"))
                eff_shards = int(info_p["eff_shards"])
                ptr_holdout = [int(x) for x in info_p["ptr_holdout"]]
                cal_holdout = [int(x) for x in info_p["cal_holdout"]]
                sel_stats = info_p["sel_stats"]
                sel_prob = np.load(os.path.join(retok_tmp_dir, "sel_prob.npy"))
                tier_a = np.load(os.path.join(retok_tmp_dir, "tier_a.npy"))
                shard_of = np.load(os.path.join(retok_tmp_dir, "shard_of.npy"))
                sess_hashes = np.load(os.path.join(retok_tmp_dir, "sess_hashes.npy"))

        all_holdout = set(ptr_holdout) | set(cal_holdout)
        holdout_texts = (
            ["<|begin_of_text|>" + t for t in src_dec.decode_docs_batch(cal_holdout)]
            if cal_holdout
            else []
        )

        # Build Hybrid CopyGAU + SwiGLU Model
        eot_tok_id = ctok.token_to_id("<|eot_id|>")
        holo_g = [float(x) for x in args.holo_gammas.split(",") if x.strip()]
        win_sched = [int(x) for x in args.window_schedule.split(",") if x.strip()] if args.window_schedule else None

        mcfg = {
            "vocab": int(ctok.vocab_size),
            "bos_id": int(ctok.bos_id),
            "eos_id": int(ctok.eos_id),
            "eot_id": int(eot_tok_id) if eot_tok_id is not None else -1,
            "bos_align": bool(args.bos_align),
            "use_copy_lookahead": bool(args.use_copy_lookahead),
            "layers": int(args.layers),
            "hidden": int(args.hidden),
            "d_ff": int(args.d_ff),
            "heads": int(args.heads),
            "kv_heads": int(args.kv_heads),
            "gate_groups": int(args.gate_groups),
            "head_dim": int(args.head_dim),
            "rope_dim": int(args.rope_dim),
            "seq_len": int(args.seq_len),
            "short_window": int(args.short_window),
            "window_pattern": str(args.window_pattern),
            "window_schedule": win_sched,
            "rope_theta": float(args.rope_theta),
            "eps": 1e-6,
            "unet_skips": bool(args.unet_skips),
            "global_shift_nope": bool(args.global_shift_nope),
            "diag_beta_low": float(args.diag_beta_low),
            "diag_beta_high": float(args.diag_beta_high),
            "use_ctw_isocopy": bool(args.use_ctw_isocopy),
            "use_holo": bool(args.use_holo),
            "use_lexmix_v": bool(args.use_lexmix_v),
            "use_ssmax": bool(args.use_ssmax),
            "use_ptr_sink": bool(args.use_ptr_sink),
            "use_recency": bool(args.use_recency),
            "s_iso_init": float(args.s_iso_init),
            "ctw0_diag_init": float(args.ctw0_diag_init),
            "ctw0_bias_init": float(args.ctw0_bias_init),
            "holo_gammas": holo_g,
            "atom_init": float(args.atom_init),
        }

        torch.manual_seed(eff_seed + 101)
        model = M.MHGAU(mcfg).to(device)
        phi_train_arr, _, _, conj_stats = M.build_transducer_conjugate_tables(ctok, ctok.vocab_size)
        model.set_transducer_tables(ctok)

        if use_ddp:
            for p in model.parameters():
                dist.broadcast(p.data, src=0)

        n_params = sum(p.numel() for p in model.parameters())
        if rank == 0:
            print(
                f"[model] Hybrid CopyGAU+SwiGLU params={n_params/1e6:.2f}M D={args.hidden} d_ff={args.d_ff} "
                f"L={args.layers} H={args.heads} bos_align={bool(args.bos_align)} "
                f"copy_la={bool(args.use_copy_lookahead)} conj={conj_stats}",
                flush=True,
            )

        if device.type == "cuda":
            from optim_zero1 import compile_optim_helpers
            compile_optim_helpers()
        opt = ShardedSplitMuonH(
            model,
            rank=rank,
            world=world,
            horizon_b2=bool(args.horizon_b2),
        )
        if device.type == "cuda":
            opt.warmup_compiled_helpers()

        # 3-Stage Progressive Context Curriculum
        T_final = int(args.seq_len)
        B_final = max(world, (int(args.batch) // world) * world)
        if bool(args.prog_3stage) and T_final >= 16384 and args.max_steps == 0:
            T_s1 = max(2048, T_final // 4)
            B_s1 = max(world, B_final * 2)
            T_s2 = max(4096, T_final // 2)
            B_s2 = B_final
            stages = [
                (T_s1, B_s1, float(args.stage1_end)),
                (T_s2, B_s2, float(args.stage2_end)),
                (T_final, B_final, 1.01),
            ]
        else:
            stages = [(T_final, B_final, 1.01)]

        max_local_toks = max((t_s * (b_s // world)) for t_s, b_s, _ in stages)
        import cuda_kernels as CK
        ce_chunk_eff = min(int(args.ce_chunk), max(64, max_local_toks))
        ce_ws = CK.DenseBF16CEWorkspace(
            chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=int(args.hidden), device=device, world=world
        )
        smem_ok = (
            CK.get_dense_bf16_ce_kernel(ctok.vocab_size) is not None
            if device.type == "cuda"
            else False
        )
        args_stats_out = [
            torch.zeros((), dtype=torch.float32, device=device),
            torch.zeros((), dtype=torch.float32, device=device),
        ]
        head_works = []
        phi_lut_gpu = torch.from_numpy(phi_train_arr).to(device=device, dtype=torch.long)
        conj_cat_lut = torch.tensor(
            [True, False, True, True, False, False, True, True, True],
            dtype=torch.bool, device=device,
        )
        has_conj_vocab = bool(np.any(phi_train_arr >= 0))
        base_scale = (512.0 / float(args.hidden)) ** 0.5 * float(args.lr_mult)
        peak_lr = float(args.lr_muon) * base_scale
        peak_adam_lr = float(args.lr_adam) * base_scale
        use_direct_leaf = (
            (device.type == "cuda" or (M.TK._TRITON_CPU and M.TK._HAS_TRITON))
            and int(args.head_dim) == 64
            and int(args.rope_dim) in (0, 32)
            and int(args.gate_groups) in (1, 2)
        )

        resampler_full = GoldenEpochResampler(sel_prob, sess_hashes, eff_seed)
        tier_a_prob = np.where(tier_a, 1.0, 0.0)
        resampler_tiera = GoldenEpochResampler(tier_a_prob, sess_hashes, eff_seed + 77)
        epoch_cache = {}
        in_cooldown_tier_a = [False]

        def pack_fn(T_cur: int, ep: int):
            rs = resampler_tiera if in_cooldown_tier_a[0] else resampler_full
            return pack_epoch_sharded_bins(
                offs, T_cur, shard_of, eff_shards, rs, sess_hashes,
                one_win_per_sess=bool(args.one_win_per_sess),
                ctx_warmup=args.ctx_warmup,
                epoch=ep,
            )

        cur_stage_idx = 0
        cur_T, cur_B, cur_end_frac = stages[0]
        base_bt = float(T_final * B_final)
        cur_batch_mult = float(cur_T * cur_B) / base_bt

        rope_cache = {}

        def _get_rope(T_req: int):
            if T_req not in rope_cache:
                rope_cache[T_req] = M.rope_tables(T_req, int(args.rope_dim), float(args.rope_theta), device)
            return rope_cache[T_req]

        loader = StageLoader(
            toks, cats_mmap, cur_T, cur_B, rank, world, eff_seed + 1000,
            ctok.bos_id, ctok.eos_id, bool(args.bos_align), args.work_match_block,
            epoch_cache, pack_fn, start_ep=0, start_frac=0.0,
        )

        # Wall-clock pacing measured directly from `t_wall0` so setup drift never overflows target_train_wall_s!
        setup_elapsed_s = float(time.perf_counter() - t_wall0)
        ctrl_t = torch.tensor([setup_elapsed_s], dtype=torch.float64, device=device)
        if use_ddp:
            dist.broadcast(ctrl_t, src=0)
        t_setup_s = float(ctrl_t.item())
        loop_budget_s = max(12.0, float(args.target_train_wall_s) - t_setup_s)
        t_loop0 = time.perf_counter()

        if rank == 0:
            print(
                f"[start] setup={t_setup_s:.2f}s loop_budget={loop_budget_s:.2f}s "
                f"target_wall={args.target_train_wall_s:.1f}s stages={stages} smem_ce={smem_ok}",
                flush=True,
            )

        model.train()
        step = 0
        stage_steps = 0
        stage_start_s = 0.0
        elapsed_s = 0.0
        total_tokens = 0
        stage_log = []
        eot_id = int(mcfg["eot_id"])
        cat_w_lut_gpu = torch.zeros(N_CATS, dtype=torch.float32, device=device)

        while True:
            if args.max_steps > 0 and step >= args.max_steps:
                break

            # Broadcast wall clock every 4 steps (every step near end) with zero per-step CPU-GPU sync
            if step % 4 == 0 or (loop_budget_s - elapsed_s) < 12.0:
                if rank == 0:
                    ctrl_t[0] = float(time.perf_counter() - t_loop0)
                if use_ddp:
                    dist.broadcast(ctrl_t, src=0)
                elapsed_s = float(ctrl_t.item())
                if args.max_steps == 0 and elapsed_s >= loop_budget_s:
                    break

            t_frac = (
                float(step) / float(max(1, args.max_steps))
                if args.max_steps > 0
                else min(1.0, max(0.0, elapsed_s / loop_budget_s))
            )
            if t_frac >= 0.82 and not in_cooldown_tier_a[0]:
                in_cooldown_tier_a[0] = True

            # Stage transition check
            if cur_stage_idx + 1 < len(stages) and t_frac >= cur_end_frac:
                ep_next, frac_next = loader.cursor_state(stage_steps)
                stg_dt = max(1e-6, elapsed_s - stage_start_s)
                stage_log.append({
                    "stage": cur_stage_idx + 1,
                    "T": cur_T,
                    "B": cur_B,
                    "steps": stage_steps,
                    "end_s": round(elapsed_s, 2),
                    "step_s": round(stg_dt / max(1, stage_steps), 5),
                    "tokens_per_s": int(round((stage_steps * cur_B * cur_T) / stg_dt)),
                })
                loader.stop()
                cur_stage_idx += 1
                cur_T, cur_B, cur_end_frac = stages[cur_stage_idx]
                cur_batch_mult = float(cur_T * cur_B) / base_bt
                stage_steps = 0
                stage_start_s = elapsed_s
                loader = StageLoader(
                    toks, cats_mmap, cur_T, cur_B, rank, world, eff_seed + 1000,
                    ctok.bos_id, ctok.eos_id, bool(args.bos_align), args.work_match_block,
                    epoch_cache, pack_fn, start_ep=ep_next, start_frac=frac_next,
                )
                if rank == 0:
                    print(
                        f"[stage-> {cur_stage_idx+1}] t={elapsed_s:.2f}s step={step} -> T={cur_T} B={cur_B} "
                        f"(ep={ep_next}, frac={frac_next:.3f})",
                        flush=True,
                    )

            lr_mult_step = clock_wsd_schedule(
                step, t_frac, args.warmup_steps, args.wsd_decay, args.min_lr_frac
            )
            sde_scale = math.pow(max(0.25, cur_batch_mult), float(args.crit_batch_exp))
            if stage_steps < args.sde_ramp_steps:
                ramp = float(stage_steps + 1) / float(max(1, args.sde_ramp_steps))
                sde_scale = 1.0 + (sde_scale - 1.0) * ramp
            eff_lr = lr_mult_step * sde_scale
            lr_cur = peak_lr * eff_lr
            adam_lr_cur = peak_adam_lr * eff_lr
            mom_cd_cur = 0.0
            if bool(args.mom_cooldown) and t_frac > args.wsd_decay:
                mom_cd_cur = min(1.0, (t_frac - args.wsd_decay) / max(1e-6, 1.0 - args.wsd_decay))

            ids_g, cu_g, max_len, pos_g, dk_g, tgt_g, cat_g, val_g = loader.next_batch(device)
            cos_all, sin_all = _get_rope(cur_T)
            cos = cos_all.index_select(0, pos_g)
            sin = sin_all.index_select(0, pos_g)
            lp_g = torch.log1p(pos_g.float() * (1.0 / 16.0))
            sl_g = (~dk_g) | (ids_g == eot_id) if eot_id >= 0 else (~dk_g)

            cat_w_np = get_cat_weights(t_frac)
            cat_w_lut_gpu.copy_(torch.from_numpy(cat_w_np))
            vf = val_g.to(torch.float32)
            cat_idx = cat_g.long()
            tok_w = cat_w_lut_gpu.index_select(0, cat_idx) * vf
            a_mask = ((cat_g == CAT_ARGS_SYNTH) | (cat_g == CAT_ARGS_COPY)).to(torch.float32) * vf
            safe_tgt = torch.where(val_g, tgt_g, 0)

            # Stage 1/2 HomoConj-CE schedule (`raw <-> json1`, `bash2 -> json1`, `cat-n -> json1`) annealed to 0 before Stage 3
            if has_conj_vocab and t_frac < float(args.stage2_end):
                if t_frac <= float(args.stage1_end):
                    stg12_scale = 1.0
                else:
                    stg12_scale = 1.0 - (t_frac - float(args.stage1_end)) / max(1e-6, float(args.stage2_end) - float(args.stage1_end))
                beta_conj_cur = 0.035 * stg12_scale
                raw_phi = phi_lut_gpu.index_select(0, safe_tgt)
                conj_tgt = torch.where(conj_cat_lut.index_select(0, cat_idx) & val_g, raw_phi, -1)
            else:
                beta_conj_cur = 0.0
                conj_tgt = None

            w_stats = tok_w.sum().unsqueeze(0)
            w_work = (
                dist.all_reduce(w_stats, op=dist.ReduceOp.AVG, async_op=True)
                if (use_ddp and world > 1)
                else None
            )

            opt.zero_grads()
            head_works.clear()
            if use_direct_leaf:
                h_out = model.hidden(
                    ids_g, cos, sin, dk_g, cu_g, max(1, max_len),
                    log_pos=lp_g, sink_local=sl_g,
                    bf16_layer_views=opt.bf16_layer_views,
                    w_ve_all_leaf=opt.w_ve_all_leaf,
                )
            else:
                h_out = model.hidden(
                    ids_g, cos, sin, dk_g, cu_g, max(1, max_len),
                    log_pos=lp_g, sink_local=sl_g,
                )

            loss = CK.FusedDenseBF16CE.apply(
                h_out, opt.head_act, safe_tgt, tok_w, a_mask,
                w_stats[0], w_work, 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
                conj_tgt, beta_conj_cur, True,
            )

            loss.backward()
            opt.step(
                lr_cur, adam_lr_cur, ce_ws.gW_fp32_pad, head_works,
                mom_cd_frac=mom_cd_cur, batch_mult=cur_batch_mult,
            )
            if not use_direct_leaf:
                opt.sync_fp32_to_model()
                opt.head_act_pad[:opt.head_vocab].copy_(opt.head.detach().to(opt.act_dtype))

            step += 1
            stage_steps += 1
            total_tokens += cur_T * cur_B

            if rank == 0 and (step == 1 or step % int(args.log_every) == 0):
                dt_now = max(1e-6, time.perf_counter() - t_loop0)
                print(
                    f"[step {step:5d}] loss={float(loss.detach().item()):.4f} lr_m={eff_lr:.3f} "
                    f"T={cur_T} B={cur_B} tok={total_tokens/1e9:.3f}B "
                    f"tok/s={total_tokens/dt_now/1e6:.2f}M wall={time.perf_counter()-t_wall0:.1f}s",
                    flush=True,
                )

        if stage_steps > 0:
            stg_dt = max(1e-6, elapsed_s - stage_start_s)
            stage_log.append({
                "stage": cur_stage_idx + 1,
                "T": cur_T,
                "B": cur_B,
                "steps": stage_steps,
                "end_s": round(elapsed_s, 2),
                "step_s": round(stg_dt / max(1, stage_steps), 5),
                "tokens_per_s": int(round((stage_steps * cur_B * cur_T) / stg_dt)),
            })

        loader.stop()
        loader = None
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_train_done = float(time.perf_counter() - t_loop0)
        del ce_ws
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # Sync exact final FP32 master weights to model and build Fisher preconditioner
        model.eval()
        row_nu_final = opt.sync_fp32_to_model()
        head_fisher = build_head_fisher_precond(
            row_nu_final, opt.cum_b2_head, prior_alpha=args.fisher_prior_alpha
        )

        # Level-1 Stacking: Fit 5-View Isomorphic SessionPointer on 8 GPUs
        ptr_mod = None
        ptr_info = {"enabled": False}
        if bool(args.enable_pointer):
            from fit_pointer import fit_five_view_pointer
            ptr_mod, ptr_info = fit_five_view_pointer(
                model, ctok, toks, cats_mmap, offs,
                rank=rank, world=world, seed=eff_seed,
                holdout_docs=set(ptr_holdout), out_dir=args.out,
                n_train_iters=int(args.pointer_iters),
                force_enable=bool(args.force_pointer),
            )

        # Level-2 Stacking: Calibrate GPU Triton NP-FixedShare on top of FiveViewSessionPointer
        dyn_cfg, stack_info = calibrate_stacked_postproc(
            model, ctok, head_fisher, holdout_texts, T_final, args.dyn_chunk,
            device, rank, world, use_ddp,
            pointer=ptr_mod,
            enable_fixedshare=bool(args.enable_fixedshare),
            enable_dyn_eval=bool(args.enable_dyn_eval),
        )

        if rank == 0:
            os.makedirs(args.out, exist_ok=True)
            ctok.save(os.path.join(args.out, "custom_tok.json"))
            torch.save(model.state_dict(), os.path.join(args.out, "model.pt"))
            torch.save(head_fisher.cpu(), os.path.join(args.out, "head_fisher.pt"))
            mean_step_s = t_train_done / max(1, step)
            overall_tok_s = total_tokens / max(1e-6, t_train_done)
            wall_final = time.perf_counter() - t_wall0
            cfg_out = {
                "model": mcfg,
                "tokenizer_path": tok_src_path,
                "dyn_eval": dyn_cfg,
                "train_summary": {
                    "steps": step,
                    "total_tokens": int(total_tokens),
                    "clock_s": round(t_train_done, 3),
                    "setup_s": round(t_setup_s, 3),
                    "mean_step_s": round(mean_step_s, 5),
                    "tokens_per_s": int(round(overall_tok_s)),
                    "wall_s": round(wall_final, 2),
                    "stages": stage_log,
                    "smem_ce": bool(smem_ok),
                    "triton_trunk": bool(M.TK._HAS_TRITON),
                    "conj_stats": conj_stats,
                    "selection": sel_stats,
                    "pointer_holdout": ptr_info,
                    "stacked_holdout": stack_info,
                },
            }
            with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                json.dump(cfg_out, f, indent=2)
            print(
                f"[done] steps={step} toks={total_tokens/1e9:.3f}B loop={t_train_done:.2f}s "
                f"tok/s={overall_tok_s/1e6:.2f}M wall={wall_final:.2f}s "
                f"ptr={ptr_info} stack={stack_info}",
                flush=True,
            )
        _run_ok = True
    finally:
        if loader is not None:
            loader.stop()
        if _run_ok and use_ddp and dist.is_initialized():
            try:
                dist.barrier()
            except Exception:
                pass
        _cleanup_retok_dir(retok_tmp_dir, rank)
        if use_ddp and dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception:
                pass


def main():
    _run_main()


if __name__ == "__main__":
    main()

