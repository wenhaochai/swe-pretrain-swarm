"""Unlooped Inkling 2 Mini (18L x 1024D, 1-pass, DCT-II Fourier-FA3, BoundFull[3,9,15], Smear+MSAR12, DualSurface).

Group B (`sr-18/exp08`):
  - Unlooped 1-pass (`loop_num_passes=1`) Inkling 2 Mini (`L=18, D=1024, I=3072, H=16, KV=4, hd=64`):
      * All-18-layer Orthonormal DCT-II Split-Band FlashAttention-3 (`inkling_attn_fourier`, `near=64, freqs=32`),
        sharing `doc_start._split_band_pack` across all 18 layers (`projected_rel_proj` on CPU fallback).
      * Boundary-aligned 5:1 `sliding-1024 : full-32K` (`swa_period=6, full_attn_offset=3` -> `Full@[L3, L9, L15]`)
        aligned with `n_layers_per_attn_res_block=3` (`6` summary boundaries -> `KP=8` throughout) and boundary-reset
        `BlockAttnRes` (`ar_reset_boundary=True`, 3-query fused `inkling_attnres`).
      * `SublayerScale(2.0, 0.5)` (`post_attn_scale=2.0, post_mlp_scale=0.5`) and `DenseVE-b3` (`x0` value residual +
        zero-init `tanh` gate at `[L0, L3, L6, L9, L12, L15]`).
      * `<eos>`-isolated `SmearGate` (`use_smear=True`) and `KP=8`-preserving In-Slot Boundary `MSAR-12`
        (`use_msar=True, msar_lags=(1, 4, 12)`).
  - Compile-away 4-channel subword `DualSurface` (`InSurface` + `SurfHead`) + `RowEq-AdamH(0.15)` folded in-place
    before `torch.save` for `0.000 s` scoring overhead and `0.0` bitwise logit diff.
  - Sqrt-Repo-Balanced `<tool_args>` `lse=0` Readout Prior (`head_bias`) + post-tournament `1/tau*` & 6-step exact
    convex-Newton post-logit `id_inv_tau[ids[t]]` calibration, evaluated via exact FP32 chunked `torch.mm` logits.
  - Pure static `CustomTikTok` (`V=32,768`) with post-BPE `system_bodies` prefix macros (stateless across calls and windows).

Spec 8.2 interface: load(out_dir, device) -> M with tokenize / detokenize / token_offsets / bos_id / context / logits.
"""
from __future__ import annotations

import base64
import contextlib
import json
import math
import os
import re
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import inkling_attn_fourier as IAFO
import inkling_attnres as IAR
import inkling_attnres_v2 as IAR2
import inkling_sconv as ISC
import inkling_split_band_attn as ISBA
import inkling_static_sconv as ISS
import lexical as LEX

_HAS_TRITON = (
    bool(ISS._HAS_TRITON)
    and bool(getattr(IAFO, "_HAS_TRITON", True))
    and bool(getattr(ISBA, "_HAS_TRITON", True))
)

BOS_ID, EOS_ID = 128000, 128001
SYSTEM_HEADER = "<|start_header_id|>system<|end_header_id|>"

# Lossless BPE pre-tokenization regex (`cat -n` gutter absorption + RFC-8259 JSON escape isolation)
ISO_HOMO_BPE_PAT = (
    r'[\r\n]+ *\p{N}{1,6}\t|'
    r'(?:\\\\[nrt])+[\t ]*|(?:\\[nrt])+[\t ]*|'
    r' ?(?:\\\\["\'\\])+[^\s\\\p{L}\p{N}"]*| ?(?:\\["\'\\])+[^\s\\\p{L}\p{N}"]*|\\u[0-9a-fA-F]{4}|'
    r'(?:\'s|\'t|\'re|\'ve|\'m|\'ll|\'d)|'
    r'[^\r\n\t"\p{L}\p{N}\\]?\p{L}+|\p{N}{1,3}|'
    r' ?[^\s\\\p{L}\p{N}]+|\\+|[\r\n]+[\t ]*|\t+| +|\s+'
)

DEFAULT_TOKENIZER_PATHS = (
    "/data/tokenizer/tokenizer.json",
    "/task/tokenizer/tokenizer.json",
)

CONFIG = dict(
    arch="inkling_2_mini",
    vocab=32768,
    bos_id=32757,
    eos_id=32758,
    eot_id=-1,
    hidden=1024,
    inter=3072,
    layers=18,
    heads=16,
    kv_heads=4,
    head_dim=64,
    sliding_window_size=1024,
    swa_period=6,
    full_attn_offset=3,            # Full-32K at [L3, L9, L15], aligned to 3-layer BlockAttnRes boundaries
    d_rel=16,
    rel_extent=1024,
    fourier_rel_near=64,           # Exact near band [0..63] + 32 orthonormal DCT-II modes on [64..1023]
    fourier_rel_freqs=32,
    log_scaling_n_floor=8192,
    log_scaling_alpha=0.1,
    qk_l2_clip_threshold=16.0,     # 2 * sqrt(head_dim=64)
    rel_l2_clip_threshold=8.0,     # 2 * sqrt(d_rel=16)
    sconv_kernel_size=4,
    sconv_init_std=0.02,
    canon_q=False,
    indep_head=False,
    sublayer_scale=True,
    attn_scale_init=2.0,
    mlp_scale_init=0.5,
    dense_ve_mode="b3",
    n_layers_per_attn_res_block=3,
    ar_reset_boundary=True,
    pack_proj=False,
    use_smear=True,
    smear_max=0.20,
    smear_bias_init=-2.0,
    use_msar=True,
    msar_lags=(1, 4, 12),
    use_attnres_v2=True,
    use_id_inv_tau=False,
    id_inv_tau_mode="post_logit",
    mlp_gate_softcap=4.0,
    mlp_up_softcap=25.0,
    loop_start=18,
    loop_end=18,
    loop_num_passes=1,
    loop_gate_rank=32,
    eps=1e-6,
    seq_len=32768,
    checkpoint_loop=False,
    emb_drop=0.0,
)


# ==============================================================================
# Custom Lossless BPE Tokenizer (CustomTikTok) & Transducer / Role Tables
# ==============================================================================
class CustomTikTok:
    """Lossless byte-level BPE tokenizer backed by tiktoken with O(N) bit-exact UTF-8 character offsets."""

    def __init__(
        self,
        pat_str: str,
        mergeable_ranks: dict,
        special_tokens: dict,
        vocab_size: int,
        bos_id: int,
        eos_id: int,
        system_bodies=None,
    ):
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
            name="custom_tiktok",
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
        self._header_ids = self._enc.encode(SYSTEM_HEADER, allowed_special="all")
        self.pb = pb
        self.pb_lens = np.array([len(b) for b in pb], dtype=np.int32)
        char_len = [-1] * self.vocab_size
        for idx, b in enumerate(pb):
            try:
                char_len[idx] = len(b.decode("utf-8"))
            except UnicodeDecodeError:
                char_len[idx] = -1
        self.char_len = char_len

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

    def encode(self, text: str) -> list:
        prefix, rest = self._split_system(text)
        return prefix + self._enc.encode(rest, allowed_special="all")

    def encode_batch(self, texts: list, num_threads: int = 4) -> list:
        if not texts:
            return []
        pref, rest = zip(*(self._split_system(text) for text in texts))
        tails = self._enc.encode_batch(list(rest), num_threads=max(1, int(num_threads)), allowed_special="all")
        return [p + t for p, t in zip(pref, tails)]

    def decode(self, ids) -> str:
        pb = self.pb
        return b"".join(pb[int(i)] for i in ids).decode("utf-8", errors="replace")

    def token_to_id(self, s: str):
        if s in self.special_tokens:
            return self.special_tokens[s]
        b = s.encode("utf-8")
        return self.mergeable_ranks.get(b)

    def token_offsets(self, text: str) -> list:
        ids = self.encode(text)
        n = len(ids)
        if n == 0:
            return []
        clen = self.char_len
        pb = self.pb
        out = [None] * n
        pos = 0
        buf = b""
        read = 0
        for i, tid in enumerate(ids):
            if not buf:
                cl = clen[tid]
                if cl >= 0:
                    end = pos + cl
                    out[i] = (pos, end)
                    pos = end
                    read = i + 1
                    continue
            buf += pb[tid]
            try:
                s = buf.decode("utf-8")
            except UnicodeDecodeError:
                continue
            end = pos + len(s)
            for j in range(read, i + 1):
                out[j] = (pos, end)
            pos = end
            buf = b""
            read = i + 1
        if read < n:
            for j in range(read, n):
                out[j] = (pos, pos)
        return out

    def save(self, path: str):
        n_merge = (max(self.mergeable_ranks.values()) + 1) if self.mergeable_ranks else 0
        ordered = [None] * n_merge
        for b_seq, idx in self.mergeable_ranks.items():
            ordered[idx] = base64.b64encode(b_seq).decode("ascii")
        payload = {
            "type": "custom_tiktok",
            "system_bodies": self.system_bodies,
            "pat_str": self.pat_str,
            "vocab_size": self.vocab_size,
            "bos_id": self.bos_id,
            "eos_id": self.eos_id,
            "special_tokens": self.special_tokens,
            "tokens_b64": ordered,
        }
        tmp = path + f".tmp.{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, separators=(",", ":"))
        os.replace(tmp, path)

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


_RE_GUTTER_BYTES = re.compile(rb"^(?:[\r\n]+ *)?[0-9]{1,6}\t$")


def rfc8259_escape_bytes(b: bytes) -> bytes:
    """Exact RFC-8259 (`json.dumps`) byte-level string escaping homomorphism (`\\`, `\"`, `\n`, `\r`, `\t`)."""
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


def build_transducer_conjugate_tables(tok, vocab_size: int):
    """Constructs escape-conjugate and canonical surface tables over `CustomTikTok`."""
    phi_train = np.full(vocab_size, -1, dtype=np.int64)
    bij_lut = np.full(vocab_size, -1, dtype=np.int64)
    canon_lut = np.arange(vocab_size, dtype=np.int64)
    stats = {"n_bij_pairs": 0, "n_sec_escape": 0, "n_gutter_trans": 0}
    if not isinstance(tok, CustomTikTok):
        return phi_train, bij_lut, canon_lut, stats

    specials_set = set(tok.special_tokens.values()) | set(tok.system_bodies.values())
    mr = tok.mergeable_ranks

    fwd_edges = {}
    escaped_targets = set()
    for b_seq, tid in mr.items():
        if tid < 0 or tid >= vocab_size or tid in specials_set or not b_seq:
            continue
        b_esc = rfc8259_escape_bytes(b_seq)
        if b_esc != b_seq:
            dst = mr.get(b_esc, -1)
            if 0 <= dst < vocab_size and dst != tid and dst not in specials_set:
                fwd_edges[int(tid)] = int(dst)
                escaped_targets.add(int(dst))

    n_bij = 0
    for src, dst in sorted(fwd_edges.items()):
        if src not in escaped_targets:
            if bij_lut[src] < 0 and bij_lut[dst] < 0:
                bij_lut[src] = dst
                bij_lut[dst] = src
                phi_train[src] = dst
                phi_train[dst] = src
                canon_lut[dst] = src
                n_bij += 1

    n_sec = 0
    for src, dst in sorted(fwd_edges.items()):
        if src in escaped_targets:
            if phi_train[dst] < 0 and dst != src:
                phi_train[dst] = src
                n_sec += 1
            canon_lut[dst] = int(canon_lut[src])

    nl_id = mr.get(b"\n", -1)
    esc_nl_id = mr.get(b"\\n", -1)
    n_gut = 0
    for b_seq, tid in mr.items():
        tid_i = int(tid)
        if tid_i < 0 or tid_i >= vocab_size or tid_i in specials_set or not b_seq:
            continue
        if _RE_GUTTER_BYTES.match(b_seq) is not None:
            if 0 <= nl_id < vocab_size and nl_id not in specials_set:
                canon_lut[tid_i] = int(nl_id)
            if phi_train[tid_i] < 0 and 0 <= esc_nl_id < vocab_size and esc_nl_id not in specials_set and tid_i != esc_nl_id:
                phi_train[tid_i] = int(esc_nl_id)
                n_gut += 1

    stats["n_bij_pairs"] = n_bij
    stats["n_sec_escape"] = n_sec
    stats["n_gutter_trans"] = n_gut
    return phi_train, bij_lut, canon_lut, stats


def build_rfc8259_conjugate_table(tok, vocab_size: int):
    phi_train, bij_lut, _, _ = build_transducer_conjugate_tables(tok, vocab_size)
    src_list = [i for i in range(vocab_size) if bij_lut[i] > i]
    dst_list = [int(bij_lut[i]) for i in src_list]
    return phi_train, src_list, dst_list


def resolve_tokenizer_path(*extra_candidates) -> str:
    candidates = list(extra_candidates)
    env_tok = os.environ.get("NANOTB_TOKENIZER")
    if env_tok:
        candidates.append(env_tok)
    candidates.extend(DEFAULT_TOKENIZER_PATHS)
    for p in candidates:
        if not p:
            continue
        if os.path.isdir(p):
            p = os.path.join(p, "tokenizer.json")
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(f"Could not find tokenizer.json in candidates: {candidates}")


# ==============================================================================
# Norms, Activations & Document Indexing (Inkling 2 Mini)
# ==============================================================================
def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), weight=w.float(), eps=eps).to(x.dtype)


def rms_norm_f32(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), weight=w.float(), eps=eps)


def unweighted_rms_norm_f32(x: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), eps=eps)


def l2_clip(x: torch.Tensor, threshold: float) -> torch.Tensor:
    xf = x.float()
    norm = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
    return (xf * (threshold / (norm + 1e-6)).clamp(max=1.0)).to(x.dtype)


def scaled_l2_clip(x: torch.Tensor, scale: torch.Tensor, threshold: float) -> torch.Tensor:
    xf = x.float() * scale.float()
    norm = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
    return (xf * (threshold / (norm + 1e-6)).clamp(max=1.0)).to(x.dtype)


def softcap(x: torch.Tensor, cap: float) -> torch.Tensor:
    return torch.tanh(x / cap) * cap


def doc_boundaries(ids_2d: torch.Tensor, eos_id: int = EOS_ID):
    """ids [B, T] -> cu_seqlens int32 over flattened B*T tokens (new doc at window start and after eos_id)."""
    B, T = ids_2d.shape
    N = B * T
    if N == 0:
        return torch.zeros(1, dtype=torch.int32, device=ids_2d.device), 0
    starts = torch.zeros(B, T, dtype=torch.bool, device=ids_2d.device)
    starts[:, 0] = True
    if T > 1:
        starts[:, 1:] = ids_2d[:, :-1] == int(eos_id)
    pos = torch.nonzero(starts.reshape(-1)).reshape(-1).to(torch.int32)
    cu = torch.cat([pos, torch.tensor([N], dtype=torch.int32, device=ids_2d.device)])
    max_len = int((cu[1:] - cu[:-1]).max())
    return cu, max_len


def doc_boundaries_and_pos_np(ids_2d: np.ndarray, eos_id: int = EOS_ID):
    """Zero-GIL pure-NumPy causal document boundary builder bit-identical to `doc_boundaries`."""
    B, T = ids_2d.shape
    N = B * T
    if N == 0:
        return (
            np.zeros(1, dtype=np.int32),
            0,
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=bool),
        )
    starts = np.zeros((B, T), dtype=bool)
    starts[:, 0] = True
    if T > 1:
        starts[:, 1:] = ids_2d[:, :-1] == int(eos_id)
    s_flat = starts.reshape(-1)
    pos_starts = np.flatnonzero(s_flat)
    cu = np.empty(len(pos_starts) + 1, dtype=np.int32)
    cu[:-1] = pos_starts
    cu[-1] = N
    max_len = int((cu[1:] - cu[:-1]).max())
    seg_id = np.cumsum(s_flat, dtype=np.int64) - 1
    pos_ids = np.arange(N, dtype=np.int64) - pos_starts[seg_id]
    doc_keep = ~s_flat
    return cu, max_len, pos_ids, doc_keep


def build_doc_meta(cu_seqlens: torch.Tensor, n_tokens: int, n_floor: int, alpha: float):
    """Precompute per-token document bounds, log-position scale, and 3-lag same-document masks without host sync."""
    device = cu_seqlens.device
    idx = torch.arange(n_tokens, device=device, dtype=torch.int32)
    seg = torch.searchsorted(cu_seqlens[1:], idx, right=True)
    doc_start = cu_seqlens[seg].contiguous()
    doc_end = cu_seqlens[seg + 1].contiguous()
    doc_pos = idx - doc_start
    log_scale = 1.0 + alpha * torch.log(((doc_pos + 1).float() / float(n_floor)).clamp(min=1.0))
    same1 = (seg[1:] == seg[:-1]).float().unsqueeze(-1) if n_tokens > 1 else idx.new_zeros((0, 1), dtype=torch.float32)
    same2 = (seg[2:] == seg[:-2]).float().unsqueeze(-1) if n_tokens > 2 else idx.new_zeros((0, 1), dtype=torch.float32)
    same3 = (seg[3:] == seg[:-3]).float().unsqueeze(-1) if n_tokens > 3 else idx.new_zeros((0, 1), dtype=torch.float32)
    return doc_start, doc_end, log_scale, same1, same2, same3


def effective_session_start(doc_start: torch.Tensor, ids: torch.Tensor, bos_id: int) -> torch.Tensor:
    """Causal per-token session start `max(doc_start, latest_bos_pos)` preventing `<bos>`/`<eos>` cross-bleed."""
    N = ids.shape[0]
    if bos_id < 0 or N == 0:
        return doc_start
    n_idx = torch.arange(N, device=ids.device, dtype=torch.int32)
    bos_pos = torch.where(ids == bos_id, n_idx, torch.zeros_like(n_idx))
    return torch.maximum(doc_start, torch.cummax(bos_pos, dim=0).values)


# ==============================================================================
# Group-D Exact-Equivalence Causal Short Convolutions & Attention Primitives
# ==============================================================================
static_sconv = ISS.static_sconv
dynamic_sconv = ISC.dynamic_sconv


def inkling_attn_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_states: torch.Tensor,
    rel_proj_w: torch.Tensor,
    sinks: torch.Tensor,
    cu_seqlens: torch.Tensor,
    is_sliding: bool,
    window: int,
    rel_ext: int,
) -> torch.Tensor:
    """Exact differentiable FP32 PyTorch reference matching `modeling_inkling2_loop.eager_attention_forward`."""
    assert not (
        q.is_cuda and _HAS_TRITON and os.environ.get("NANOTB_ALLOW_CUDA_REF") != "1"
    ), "Refusing O(N^2) eager attention on CUDA when Triton kernels are available."
    N, H, hd = q.shape
    if N == 0:
        return q.new_empty((0, H, hd))
    KV = k.shape[1]
    rep = H // KV
    scale = hd ** -0.5
    rel_logits_all = F.linear(rel_states.float(), rel_proj_w.float())
    idx = torch.arange(N, device=q.device, dtype=torch.int32)
    seg = torch.searchsorted(cu_seqlens[1:], idx, right=True)
    doc_start = cu_seqlens[seg]
    qs = q.float()
    ks = k.float().repeat_interleave(rep, dim=1)
    vs = v.float().repeat_interleave(rep, dim=1)
    scores = torch.einsum("qhd,khd->hqk", qs, ks) * scale
    dist = idx[:, None] - idx[None, :]
    rl = rel_logits_all.permute(1, 0, 2)
    gather_idx = dist.clamp(0, rel_ext - 1).unsqueeze(0).expand(H, N, N)
    pos_bias = rl.gather(-1, gather_idx).masked_fill((dist < 0) | (dist >= rel_ext), 0.0)
    scores = scores + pos_bias
    invalid = (dist < 0) | (idx[None, :] < doc_start[:, None])
    if is_sliding:
        invalid = invalid | (dist >= window)
    scores = scores.masked_fill(invalid.unsqueeze(0), float("-inf"))
    s_col = sinks.float().transpose(0, 1).unsqueeze(-1)
    probs = F.softmax(torch.cat([scores, s_col], dim=-1), dim=-1)[..., :-1]
    return torch.einsum("hqk,khd->qhd", probs, vs).to(q.dtype)


# ==============================================================================
# Block Attention Residuals, Optional Cross-Pass Gates & Inkling2Mini Trunk
# ==============================================================================
_BLOCK_AR = IAR.block_attn_res


def message_attn_res_all(prev_normed_blocks: list, prev_hidden: torch.Tensor, queries: torch.Tensor, eps: float):
    p_norm = unweighted_rms_norm_f32(prev_hidden, eps)
    states = [*prev_normed_blocks, p_norm]
    D = p_norm.shape[-1]
    L_loop, Q_num, _ = queries.shape
    qf = queries.float().reshape(L_loop * Q_num, D) * (D ** -0.5)
    scores = torch.stack([F.linear(s.float(), qf) for s in states], dim=-1)
    probs = F.softmax(scores, dim=-1)
    out = probs[:, :, 0:1] * states[0].float().unsqueeze(1)
    for k in range(1, len(states)):
        out = out + probs[:, :, k:k + 1] * states[k].float().unsqueeze(1)
    return out.to(torch.bfloat16).permute(1, 0, 2).reshape(L_loop, Q_num, -1, D)


def _msg_gate_fn(
    h: torch.Tensor,
    m: torch.Tensor,
    w_down: torch.Tensor,
    w_forget: torch.Tensor,
    w_msg: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    hf, mf = h.float(), m.float()
    nh = F.rms_norm(hf, (hf.shape[-1],), eps=eps).to(torch.bfloat16)
    nm = F.rms_norm(mf, (mf.shape[-1],), eps=eps).to(torch.bfloat16)
    g = F.linear(torch.cat([nh, nm], dim=-1), w_down.to(torch.bfloat16)).float()
    fg = torch.tanh(F.linear(g, w_forget.float()))
    mg = torch.tanh(F.linear(g, w_msg.float()))
    return (1.0 - fg) * hf + mg * mf


def _smear_fn(
    h: torch.Tensor,
    smear_proj: torch.Tensor,
    smear_bias: torch.Tensor,
    eff_start: torch.Tensor,
    ids: torch.Tensor,
    eos_id: int,
    smear_max: float,
    eps: float,
) -> torch.Tensor:
    N = h.shape[0]
    if N == 0:
        return h
    n_idx = torch.arange(N, device=h.device, dtype=torch.int32)
    prev_idx = (n_idx - 1).clamp_min(0).long()
    valid = (n_idx - 1) >= eff_start
    if eos_id >= 0:
        valid = valid & (ids.index_select(0, prev_idx) != eos_id)
    g_sm = smear_max * torch.sigmoid(
        F.linear(h, smear_proj[0].to(h.dtype)).float() + smear_bias.float()
    )
    g_sm = torch.where(valid.unsqueeze(-1), g_sm, torch.zeros_like(g_sm))
    h_prev = h.index_select(0, prev_idx).float()
    return unweighted_rms_norm_f32((1.0 - g_sm) * h.float() + g_sm * h_prev, eps).to(h.dtype)


def _msar_bound_fn(
    normed_br: torch.Tensor,
    msar_w: torch.Tensor,
    eff_start: torch.Tensor,
    lags: tuple,
    eps: float,
) -> torch.Tensor:
    """In-slot causal multi-scale residual summary (`KP=8` preserved, zero step-0 identity)."""
    N = normed_br.shape[0]
    if N == 0 or len(lags) == 0:
        return normed_br
    n_idx = torch.arange(N, device=normed_br.device, dtype=torch.int32)
    x_f = normed_br.float()
    w_f = msar_w.squeeze(1).float()
    acc = x_f
    z_f = torch.zeros_like(x_f)
    for ti, lag in enumerate(lags):
        pk = (n_idx - int(lag)).clamp_min(0).long()
        vk = ((n_idx - int(lag)) >= eff_start).unsqueeze(-1)
        acc = acc + torch.where(vk, x_f.index_select(0, pk), z_f) * w_f[ti]
    return unweighted_rms_norm_f32(acc, eps).to(normed_br.dtype)


_MSG_GATE = _msg_gate_fn
_SMEAR = _smear_fn
_MSAR_BOUND = _msar_bound_fn


class MessageGate(nn.Module):
    def __init__(self, hidden: int, gate_rank: int, eps: float):
        super().__init__()
        self.eps = eps
        self.down_proj = nn.Linear(2 * hidden, gate_rank, bias=False)
        self.forget_gate_proj = nn.Linear(gate_rank, hidden, bias=False)
        self.message_gate_proj = nn.Linear(gate_rank, hidden, bias=False)

    def forward(self, h: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        return _MSG_GATE(
            h, m, self.down_proj.weight, self.forget_gate_proj.weight, self.message_gate_proj.weight, self.eps
        )


class _GateUp(torch.autograd.Function):
    """Forward-only packed gate/up GEMM (`sr-54@832291c1`, zero module-registry touch)."""

    @staticmethod
    def forward(ctx, h: torch.Tensor, wg: torch.Tensor, wu: torch.Tensor):
        ctx.save_for_backward(h, wg, wu)
        wgu = torch.cat((wg, wu), dim=0)
        return F.linear(h, wgu).chunk(2, dim=-1)

    @staticmethod
    def backward(ctx, dgate: torch.Tensor, dup: torch.Tensor):
        h, wg, wu = ctx.saved_tensors
        dg = dgate.to(h.dtype)
        du = dup.to(h.dtype)
        dh = dg @ wg + du @ wu
        dwg = dg.t() @ h
        dwu = du.t() @ h
        return dh, dwg, dwu


def _sliding_attn_pre(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    wq: torch.Tensor,
    q_sconv_w: torch.Tensor | None,
    q_scale: torch.Tensor,
    wk: torch.Tensor,
    k_sconv_w: torch.Tensor,
    wv: torch.Tensor,
    v_sconv_w: torch.Tensor,
    wsink: torch.Tensor,
    wrel: torch.Tensor,
    rel_scale: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    H: int,
    KV: int,
    hd: int,
    d_rel: int,
    qk_clip: float,
    rel_clip: float,
    eps: float,
    ve_add: torch.Tensor | None = None,
    pack_proj: bool = True,
    eval_wqkv: torch.Tensor | None = None,
    eval_wkv_sconv: torch.Tensor | None = None,
):
    N = q_in.shape[0]
    w_dt = q_in.dtype if not q_in.is_cuda else torch.bfloat16
    if pack_proj and q_sconv_w is None and q_in is k_in and q_in is v_in:
        q_dim = H * hd
        kv_dim = KV * hd
        rel_dim = H * d_rel
        if eval_wqkv is not None and not torch.is_grad_enabled():
            w_cat = eval_wqkv.to(w_dt)
        else:
            w_cat = torch.cat(
                (wq.to(w_dt), wk.to(w_dt), wv.to(w_dt), wsink.to(w_dt), wrel.to(w_dt)), dim=0
            )
        q_raw_2d, kv_raw, sink_raw, rel_raw = F.linear(q_in, w_cat).split(
            (q_dim, 2 * kv_dim, H, rel_dim), dim=-1
        )
        q = scaled_l2_clip(q_raw_2d.view(N, H, hd), q_scale.view(H, hd), qk_clip)
        wkv_sc = (
            eval_wkv_sconv
            if (eval_wkv_sconv is not None and not torch.is_grad_enabled())
            else torch.cat((k_sconv_w, v_sconv_w), dim=-1)
        )
        kv_conv = static_sconv(kv_raw.contiguous(), wkv_sc, same1, same2, same3)
        k_conv, v_conv = kv_conv.split(kv_dim, dim=-1)
        k = l2_clip(k_conv.view(N, KV, hd), qk_clip)
        v_conv_3d = v_conv.view(N, KV, hd)
        if ve_add is not None:
            v_conv_3d = v_conv_3d.float() + ve_add
        v = unweighted_rms_norm_f32(v_conv_3d, eps).to(q_in.dtype)
        sinks = sink_raw.float().contiguous()
        rel_states = scaled_l2_clip(rel_raw.view(N, H, d_rel), rel_scale.view(H, d_rel), rel_clip)
        return q, k, v, rel_states, sinks

    q_raw_2d = F.linear(q_in, wq.to(w_dt))
    if q_sconv_w is not None:
        q_raw_2d = static_sconv(q_raw_2d, q_sconv_w, same1, same2, same3)
    q = scaled_l2_clip(q_raw_2d.view(N, H, hd), q_scale.view(H, hd), qk_clip)

    k_raw = F.linear(k_in, wk.to(w_dt))
    k_conv = static_sconv(k_raw, k_sconv_w, same1, same2, same3).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(w_dt))
    v_conv = static_sconv(v_raw, v_sconv_w, same1, same2, same3).view(N, KV, hd)
    if ve_add is not None:
        v_conv = v_conv.float() + ve_add
    v = unweighted_rms_norm_f32(v_conv, eps).to(q_in.dtype)

    sinks = F.linear(q_in, wsink.to(w_dt)).float()
    rel_raw = F.linear(q_in, wrel.to(w_dt)).view(N, H, d_rel)
    rel_states = scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip)
    return q, k, v, rel_states, sinks


def _full_attn_pre(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    wq: torch.Tensor,
    q_sconv_w: torch.Tensor | None,
    q_scale: torch.Tensor,
    wk: torch.Tensor,
    k_static_w: torch.Tensor,
    k_wproj: torch.Tensor,
    wv: torch.Tensor,
    v_static_w: torch.Tensor,
    v_wproj: torch.Tensor,
    wsink: torch.Tensor,
    wrel: torch.Tensor,
    rel_scale: torch.Tensor,
    log_scale: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    H: int,
    KV: int,
    hd: int,
    d_rel: int,
    qk_clip: float,
    rel_clip: float,
    eps: float,
    ve_add: torch.Tensor | None = None,
    pack_proj: bool = True,
    eval_wqsr: torch.Tensor | None = None,
):
    N = q_in.shape[0]
    w_dt = q_in.dtype if not q_in.is_cuda else torch.bfloat16
    ls = log_scale[:, None, None]
    if pack_proj and q_sconv_w is None:
        q_dim = H * hd
        rel_dim = H * d_rel
        if eval_wqsr is not None and not torch.is_grad_enabled():
            w_qsr = eval_wqsr.to(w_dt)
        else:
            w_qsr = torch.cat((wq.to(w_dt), wsink.to(w_dt), wrel.to(w_dt)), dim=0)
        q_raw_2d, sink_raw, rel_raw_2d = F.linear(q_in, w_qsr).split((q_dim, H, rel_dim), dim=-1)
        q = (scaled_l2_clip(q_raw_2d.view(N, H, hd), q_scale.view(H, hd), qk_clip).float() * ls).to(q_in.dtype)
        sinks = sink_raw.float().contiguous()
        rel_states = (
            scaled_l2_clip(rel_raw_2d.view(N, H, d_rel), rel_scale.view(H, d_rel), rel_clip).float() * ls
        ).to(q_in.dtype)
    else:
        q_raw_2d = F.linear(q_in, wq.to(w_dt))
        if q_sconv_w is not None:
            q_raw_2d = static_sconv(q_raw_2d, q_sconv_w, same1, same2, same3)
        q = (scaled_l2_clip(q_raw_2d.view(N, H, hd), q_scale.view(H, hd), qk_clip).float() * ls).to(q_in.dtype)
        sinks = F.linear(q_in, wsink.to(w_dt)).float()
        rel_raw = F.linear(q_in, wrel.to(w_dt)).view(N, H, d_rel)
        rel_states = (scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip).float() * ls).to(q_in.dtype)

    k_raw = F.linear(k_in, wk.to(w_dt))
    k_conv = dynamic_sconv(k_raw, k_in, k_static_w, k_wproj, same1, same2, same3, KV).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(w_dt))
    v_conv = dynamic_sconv(v_raw, v_in, v_static_w, v_wproj, same1, same2, same3, KV).view(N, KV, hd)
    if ve_add is not None:
        v_conv = v_conv.float() + ve_add
    v = unweighted_rms_norm_f32(v_conv, eps).to(q_in.dtype)

    return q, k, v, rel_states, sinks


def _attn_out_and_sconv(
    attn_out: torch.Tensor,
    q_in: torch.Tensor,
    wo_gate: torch.Tensor,
    wo: torch.Tensor,
    pa_sconv_w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    pa_scale: torch.Tensor | None = None,
):
    N = q_in.shape[0]
    w_dt = q_in.dtype if not q_in.is_cuda else torch.bfloat16
    gate = torch.sigmoid(F.linear(q_in, wo_gate.to(w_dt)).float())
    gated = (attn_out.reshape(N, -1).float() * gate).to(q_in.dtype)
    proj = F.linear(gated, wo.to(w_dt))
    res = static_sconv(proj, pa_sconv_w, same1, same2, same3).float()
    return res * pa_scale.float() if pa_scale is not None else res


def _mlp_and_sconv(
    mlp_in_f32: torch.Tensor,
    ln_w: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    wd: torch.Tensor,
    pm_sconv_w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    eps: float,
    eval_wgu: torch.Tensor | None = None,
    pm_scale: torch.Tensor | None = None,
):
    w_dt = torch.bfloat16 if mlp_in_f32.is_cuda else mlp_in_f32.dtype
    h = rms_norm_f32(mlp_in_f32, ln_w, eps).to(w_dt)
    if eval_wgu is not None and not torch.is_grad_enabled():
        gate, up = F.linear(h, eval_wgu.to(h.dtype)).chunk(2, dim=-1)
    else:
        gate, up = _GateUp.apply(h, wg.to(h.dtype), wu.to(h.dtype))
    gate, up = gate.float(), up.float()
    act = (softcap(gate, gate_cap) * torch.sigmoid(gate) * softcap(up, up_cap)).to(h.dtype)
    out = F.linear(act, wd.to(h.dtype))
    res = static_sconv(out, pm_sconv_w, same1, same2, same3).float()
    return res * pm_scale.float() if pm_scale is not None else res


def _mlp_normed_and_sconv(
    h: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    wd: torch.Tensor,
    pm_sconv_w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    eval_wgu: torch.Tensor | None = None,
    pm_scale: torch.Tensor | None = None,
):
    if eval_wgu is not None and not torch.is_grad_enabled():
        gate, up = F.linear(h, eval_wgu.to(h.dtype)).chunk(2, dim=-1)
    else:
        gate, up = _GateUp.apply(h, wg.to(h.dtype), wu.to(h.dtype))
    gate, up = gate.float(), up.float()
    act = (softcap(gate, gate_cap) * torch.sigmoid(gate) * softcap(up, up_cap)).to(h.dtype)
    out = F.linear(act, wd.to(h.dtype))
    res = static_sconv(out, pm_sconv_w, same1, same2, same3).float()
    return res * pm_scale.float() if pm_scale is not None else res


_SLIDE_PRE = _sliding_attn_pre
_FULL_PRE = _full_attn_pre
_ATTN_POST = _attn_out_and_sconv
_MLP_POST = _mlp_and_sconv
_MLP_POST_NORMED = _mlp_normed_and_sconv


def compile_blocks(**kw):
    """Compile the fixed-shape dense projection/norm/short-conv/gate stages; Triton attention runs directly."""
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MLP_POST_NORMED, _MSG_GATE, _SMEAR, _MSAR_BOUND
    _SLIDE_PRE = torch.compile(_sliding_attn_pre, **kw)
    _FULL_PRE = torch.compile(_full_attn_pre, **kw)
    _ATTN_POST = torch.compile(_attn_out_and_sconv, **kw)
    _MLP_POST = torch.compile(_mlp_and_sconv, **kw)
    _MLP_POST_NORMED = torch.compile(_mlp_normed_and_sconv, **kw)
    _MSG_GATE = torch.compile(_msg_gate_fn, **kw)
    _SMEAR = torch.compile(_smear_fn, **kw)
    _MSAR_BOUND = torch.compile(_msar_bound_fn, **kw)


@contextlib.contextmanager
def uncompiled_blocks():
    """Temporarily restore eager block helpers during inference/calibration (`0` Inductor eval/shape recompiles)."""
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MLP_POST_NORMED, _MSG_GATE, _SMEAR, _MSAR_BOUND
    saved = (_SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MLP_POST_NORMED, _MSG_GATE, _SMEAR, _MSAR_BOUND)
    _SLIDE_PRE = _sliding_attn_pre
    _FULL_PRE = _full_attn_pre
    _ATTN_POST = _attn_out_and_sconv
    _MLP_POST = _mlp_and_sconv
    _MLP_POST_NORMED = _mlp_normed_and_sconv
    _MSG_GATE = _msg_gate_fn
    _SMEAR = _smear_fn
    _MSAR_BOUND = _msar_bound_fn
    try:
        yield
    finally:
        _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MLP_POST_NORMED, _MSG_GATE, _SMEAR, _MSAR_BOUND = saved


class Block(nn.Module):
    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        D, H, KV, hd, I = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"], c["inter"]
        d_rel, rel_ext, sconv = c["d_rel"], c["rel_extent"], c["sconv_kernel_size"]
        self.layer_idx = layer_idx
        swa_period = max(1, int(c.get("swa_period", 6)))
        raw_full_off = int(c.get("full_attn_offset", 3))
        full_off = (swa_period - 1) if raw_full_off < 0 else (raw_full_off % swa_period)
        self.is_sliding = ((layer_idx % swa_period) != full_off)
        has_loop = (int(c.get("loop_num_passes", 1)) > 1) and (int(c["loop_end"]) > int(c["loop_start"]))
        self.is_loop_layer = has_loop and (int(c["loop_start"]) <= layer_idx < int(c["loop_end"]))
        self.is_block_boundary = (layer_idx % int(c["n_layers_per_attn_res_block"]) == 0)
        self.ar_reset_boundary = bool(c.get("ar_reset_boundary", False))
        self.H, self.KV, self.hd, self.d_rel = H, KV, hd, d_rel
        self.window = c["sliding_window_size"]
        self.rel_ext = rel_ext
        self.fourier_rel_near = int(c.get("fourier_rel_near", 64))
        self.fourier_rel_freqs = int(c.get("fourier_rel_freqs", 32))
        self.qk_clip = c["qk_l2_clip_threshold"]
        self.rel_clip = c["rel_l2_clip_threshold"]
        self.gate_cap = c["mlp_gate_softcap"]
        self.up_cap = c["mlp_up_softcap"]
        self.eps = c["eps"]
        self.use_canon_q = bool(c.get("canon_q", False))
        self.pack_proj = bool(c.get("pack_proj", True))
        self.use_ar2 = bool(c.get("use_attnres_v2", True)) and (IAR2 is not None)
        self._eval_wgu = None
        self._eval_wqkv = None
        self._eval_wkv_sconv = None
        self._eval_wqsr = None

        if layer_idx > 0:
            if self.is_sliding:
                self.attn_res_query = nn.Parameter(torch.zeros(D))
            else:
                self.attn_res_query = nn.Parameter(torch.zeros(3, 1, D))
        else:
            self.register_parameter("attn_res_query", None)
        self.mlp_res_query = nn.Parameter(torch.zeros(D))

        self.use_msar = bool(c.get("use_msar", False)) and self.is_block_boundary
        self.msar_lags = tuple(int(x) for x in c.get("msar_lags", (1, 4, 12)))
        if self.use_msar and len(self.msar_lags) > 0:
            # 3D `(len(lags), 1, D)` routes to AdamH (`wd=0`) and preserves exact `KP=8` BlockAttnRes slot count.
            self.msar_w = nn.Parameter(torch.zeros(len(self.msar_lags), 1, D))
        else:
            self.register_parameter("msar_w", None)

        if self.is_sliding:
            self.input_layernorm = nn.Parameter(torch.ones(D))
        else:
            self.q_input_layernorm = nn.Parameter(torch.ones(D))
            self.k_input_layernorm = nn.Parameter(torch.ones(D))
            self.v_input_layernorm = nn.Parameter(torch.ones(D))
        self.post_attention_layernorm = nn.Parameter(torch.ones(D))

        self.q_proj = nn.Linear(D, H * hd, bias=False)
        if self.use_canon_q:
            self.q_sconv = nn.Parameter(torch.zeros(sconv, 1, H * hd))
        else:
            self.register_parameter("q_sconv", None)
        self.q_scale = nn.Parameter(torch.ones(H * hd))
        self.k_proj = nn.Linear(D, KV * hd, bias=False)
        self.v_proj = nn.Linear(D, KV * hd, bias=False)
        if self.is_sliding:
            self.k_sconv = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
            self.v_sconv = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
        else:
            self.k_sconv_static = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
            self.k_sconv_proj = nn.Linear(D, KV * sconv, bias=False)
            self.v_sconv_static = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
            self.v_sconv_proj = nn.Linear(D, KV * sconv, bias=False)
        self.o_gate_proj = nn.Linear(D, H * hd, bias=False)
        self.o_proj = nn.Linear(H * hd, D, bias=False)
        self.sink_proj = nn.Linear(D, H, bias=False)
        self.rel_linear = nn.Linear(D, H * d_rel, bias=False)
        self.rel_scale = nn.Parameter(torch.ones(H * d_rel))
        self.rel_proj = nn.Linear(d_rel, rel_ext, bias=False)

        self.post_attn_sconv = nn.Parameter(torch.zeros(sconv, 1, D))
        self.post_mlp_sconv = nn.Parameter(torch.zeros(sconv, 1, D))
        self.use_sublayer_scale = bool(c.get("sublayer_scale", True))
        if self.use_sublayer_scale:
            self.post_attn_scale = nn.Parameter(torch.full((D,), float(c.get("attn_scale_init", 2.0))))
            self.post_mlp_scale = nn.Parameter(torch.full((D,), float(c.get("mlp_scale_init", 0.5))))
        else:
            self.register_parameter("post_attn_scale", None)
            self.register_parameter("post_mlp_scale", None)

        self.gate_proj = nn.Linear(D, I, bias=False)
        self.up_proj = nn.Linear(D, I, bias=False)
        self.down_proj = nn.Linear(I, D, bias=False)

        dense_ve_mode = str(c.get("dense_ve_mode", "b3"))
        if dense_ve_mode in ("b3", "block3"):
            self.has_dense_ve = (layer_idx % 3 == 0) or (not self.is_sliding)
        elif dense_ve_mode == "all":
            self.has_dense_ve = True
        elif dense_ve_mode == "full":
            self.has_dense_ve = not self.is_sliding
        else:
            self.has_dense_ve = False
        if self.has_dense_ve:
            self.ve_proj = nn.Linear(D, KV * hd, bias=False)
            self.ve_gate_bias = nn.Parameter(torch.zeros(KV))
        else:
            self.ve_proj = None
            self.register_parameter("ve_gate_bias", None)

        if self.is_loop_layer:
            self.q_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.k_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.v_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.mlp_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)

    def _compute_ve_add(self, ve_tok: torch.Tensor | None):
        if not self.has_dense_ve or ve_tok is None:
            return None
        w_dt = torch.bfloat16 if ve_tok.is_cuda else ve_tok.dtype
        ve = F.linear(ve_tok, self.ve_proj.weight.to(w_dt)).view(-1, self.KV, self.hd).float()
        g = torch.tanh(self.ve_gate_bias.float()).view(1, self.KV, 1)
        return ve * g

    def _pre(self, hidden_states: torch.Tensor, normed_blocks: list, messages, meta, ve_tok: torch.Tensor | None = None):
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, _ = meta
        dtype = hidden_states.dtype
        ve_add = self._compute_ve_add(ve_tok)
        if self.is_sliding:
            if messages is None and self.use_ar2:
                q_in = k_in = v_in = IAR2.block_attn_res_rms_norm(
                    normed_blocks, hidden_states, self.attn_res_query, self.input_layernorm, self.eps, dtype
                )
            else:
                h_in = hidden_states if self.attn_res_query is None else _BLOCK_AR(
                    normed_blocks, hidden_states, self.attn_res_query, self.eps
                )
                if messages is None:
                    q_in = k_in = v_in = rms_norm_f32(h_in, self.input_layernorm, self.eps).to(dtype)
                else:
                    qm, km, vm, mm = messages
                    q_in = rms_norm_f32(self.q_msg_gate(h_in, qm), self.input_layernorm, self.eps).to(dtype)
                    k_in = rms_norm_f32(self.k_msg_gate(h_in, km), self.input_layernorm, self.eps).to(dtype)
                    v_in = rms_norm_f32(self.v_msg_gate(h_in, vm), self.input_layernorm, self.eps).to(dtype)
            q, k, v, rel_states, sinks = _SLIDE_PRE(
                q_in, k_in, v_in,
                self.q_proj.weight, self.q_sconv, self.q_scale,
                self.k_proj.weight, self.k_sconv,
                self.v_proj.weight, self.v_sconv,
                self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                same1, same2, same3,
                self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
                ve_add, self.pack_proj, self._eval_wqkv, self._eval_wkv_sconv,
            )
        else:
            if messages is None and self.use_ar2:
                q_in, k_in, v_in = IAR2.block_attn_res_rms_norm_3way(
                    normed_blocks, hidden_states, self.attn_res_query,
                    self.q_input_layernorm, self.k_input_layernorm, self.v_input_layernorm,
                    self.eps, dtype,
                )
            else:
                if self.attn_res_query is None:
                    qh = kh = vh = hidden_states
                else:
                    qh, kh, vh = _BLOCK_AR(normed_blocks, hidden_states, self.attn_res_query, self.eps)
                if messages is not None:
                    qm, km, vm, mm = messages
                    qh = self.q_msg_gate(qh, qm)
                    kh = self.k_msg_gate(kh, km)
                    vh = self.v_msg_gate(vh, vm)
                q_in = rms_norm_f32(qh, self.q_input_layernorm, self.eps).to(dtype)
                k_in = rms_norm_f32(kh, self.k_input_layernorm, self.eps).to(dtype)
                v_in = rms_norm_f32(vh, self.v_input_layernorm, self.eps).to(dtype)
            q, k, v, rel_states, sinks = _FULL_PRE(
                q_in, k_in, v_in,
                self.q_proj.weight, self.q_sconv, self.q_scale,
                self.k_proj.weight, self.k_sconv_static, self.k_sconv_proj.weight,
                self.v_proj.weight, self.v_sconv_static, self.v_sconv_proj.weight,
                self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                log_scale, same1, same2, same3,
                self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
                ve_add, self.pack_proj, self._eval_wqsr,
            )
        return q, k, v, rel_states, sinks, q_in

    def _attn(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, rel_states: torch.Tensor, sinks: torch.Tensor, meta):
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, _ = meta
        if _HAS_TRITON and q.is_cuda:
            if self.fourier_rel_near > 0:
                return IAFO.inkling_attn_fourier(
                    q, k, v, rel_states, self.rel_proj.weight, sinks,
                    doc_start, doc_end, self.is_sliding, self.window, self.rel_ext,
                    self.fourier_rel_near, self.fourier_rel_freqs,
                )
            return ISBA.inkling_split_band_attn(
                q, k, v, rel_states, self.rel_proj.weight, sinks,
                doc_start, doc_end, self.is_sliding, self.window, self.rel_ext,
            )
        w_rel = (
            IAFO.projected_rel_proj(self.rel_proj.weight, self.fourier_rel_near, self.fourier_rel_freqs)
            if self.fourier_rel_near > 0
            else self.rel_proj.weight
        )
        return inkling_attn_ref(
            q, k, v, rel_states, w_rel, sinks,
            cu_seqlens, self.is_sliding, self.window, self.rel_ext,
        )

    def _post(
        self,
        attn_out: torch.Tensor,
        q_in: torch.Tensor,
        hidden_states: torch.Tensor,
        normed_blocks: list,
        messages,
        meta,
    ):
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, eff_start = meta
        dtype = hidden_states.dtype
        block_residual = hidden_states
        pa_sc = self.post_attn_scale if self.use_sublayer_scale else None
        pm_sc = self.post_mlp_scale if self.use_sublayer_scale else None
        a_f32 = _ATTN_POST(
            attn_out, q_in, self.o_gate_proj.weight, self.o_proj.weight,
            self.post_attn_sconv, same1, same2, same3, pa_sc,
        )
        if self.is_block_boundary:
            normed_br = (
                IAR2.unweighted_rms_norm_bf16(block_residual, self.eps, dtype)
                if self.use_ar2
                else unweighted_rms_norm_f32(block_residual, self.eps).to(dtype)
            )
            if self.msar_w is not None:
                normed_br = _MSAR_BOUND(normed_br, self.msar_w, eff_start, self.msar_lags, self.eps)
            mlp_blocks = [*normed_blocks, normed_br]
            residual = a_f32 if self.ar_reset_boundary else (block_residual.float() + a_f32)
        else:
            normed_br = None
            mlp_blocks = normed_blocks
            residual = block_residual.float() + a_f32

        if messages is None and self.use_ar2:
            mlp_dt = torch.bfloat16 if residual.is_cuda else dtype
            h_mlp = IAR2.block_attn_res_rms_norm(
                mlp_blocks, residual, self.mlp_res_query, self.post_attention_layernorm, self.eps, mlp_dt
            )
            m_f32 = _MLP_POST_NORMED(
                h_mlp,
                self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
                self.post_mlp_sconv, same1, same2, same3, self.gate_cap, self.up_cap,
                self._eval_wgu, pm_sc,
            )
        else:
            m_in = _BLOCK_AR(mlp_blocks, residual, self.mlp_res_query, self.eps)
            if messages is not None:
                m_in = self.mlp_msg_gate(m_in, messages[3])
            m_f32 = _MLP_POST(
                m_in, self.post_attention_layernorm,
                self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
                self.post_mlp_sconv, same1, same2, same3, self.gate_cap, self.up_cap, self.eps,
                self._eval_wgu, pm_sc,
            )
        return (residual + m_f32).to(dtype), normed_br

    def forward_split_ckpt(
        self,
        hidden_states: torch.Tensor,
        normed_blocks: list,
        messages,
        meta,
        ve_tok: torch.Tensor | None = None,
    ):
        """Split checkpointing: checkpoint `_pre` and `_post`, never replay `_attn`."""
        q, k, v, rel_states, sinks, q_in = grad_ckpt(
            self._pre, hidden_states, normed_blocks, messages, meta, ve_tok, use_reentrant=False
        )
        attn_out = self._attn(q, k, v, rel_states, sinks, meta)
        return grad_ckpt(
            self._post, attn_out, q_in, hidden_states, normed_blocks, messages, meta, use_reentrant=False
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        normed_blocks: list,
        messages,
        meta,
        ve_tok: torch.Tensor | None = None,
    ):
        q, k, v, rel_states, sinks, q_in = self._pre(hidden_states, normed_blocks, messages, meta, ve_tok=ve_tok)
        attn_out = self._attn(q, k, v, rel_states, sinks, meta)
        return self._post(attn_out, q_in, hidden_states, normed_blocks, messages, meta)


class Inkling2Mini(nn.Module):
    def __init__(self, c=CONFIG):
        super().__init__()
        self.c = dict(CONFIG)
        self.c.update(c)
        L = int(self.c["layers"])
        blk_sz = int(self.c["n_layers_per_attn_res_block"])
        n_passes = int(self.c["loop_num_passes"])
        assert n_passes >= 1 and L > 0 and L % blk_sz == 0
        self.has_loop = (n_passes > 1) and (int(self.c["loop_end"]) > int(self.c["loop_start"]))
        if self.has_loop:
            assert self.c["loop_start"] > 0 and self.c["loop_start"] % blk_sz == 0
            assert self.c["loop_end"] % blk_sz == 0

        D = int(self.c["hidden"])
        self.embed = nn.Embedding(self.c["vocab"], D)
        self.embed_norm = nn.Parameter(torch.ones(D))
        self.use_smear = bool(self.c.get("use_smear", False))
        self.smear_max = float(self.c.get("smear_max", 0.20))
        self.smear_bias_init = float(self.c.get("smear_bias_init", -2.0))
        if self.use_smear:
            # 3D `(1, 1, D)` routes to AdamH (`wd=0`) rather than 2D Muon.
            self.smear_proj = nn.Parameter(torch.zeros(1, 1, D))
            self.smear_bias = nn.Parameter(torch.full((1,), self.smear_bias_init))
        else:
            self.register_parameter("smear_proj", None)
            self.register_parameter("smear_bias", None)

        self.layers = nn.ModuleList([Block(self.c, i) for i in range(L)])
        if self.has_loop:
            num_loop = int(self.c["loop_end"]) - int(self.c["loop_start"])
            self.message_queries = nn.Parameter(torch.zeros(num_loop, 4, D))
        else:
            self.register_parameter("message_queries", None)
        self.final_input_query = nn.Parameter(torch.zeros(D))
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, self.c["vocab"], bias=False)
        self.register_buffer("head_bias", torch.zeros(self.c["vocab"], dtype=torch.float32))
        if bool(self.c.get("use_id_inv_tau", False)):
            self.register_buffer("id_inv_tau", torch.ones(self.c["vocab"], dtype=torch.float32), persistent=True)
        else:
            self.register_buffer("id_inv_tau", None, persistent=False)
        self.id_inv_tau_mode = str(self.c.get("id_inv_tau_mode", "post_logit"))
        self.use_ar2 = bool(self.c.get("use_attnres_v2", True)) and (IAR2 is not None)
        self.emb_drop_p = float(self.c.get("emb_drop", 0.0))
        self.embed_surface_rows = None
        self.head_surface_rows = None

    def set_dropout(self, emb_p: float = 0.0):
        self.emb_drop_p = max(0.0, float(emb_p))

    def effective_head_weight(self) -> torch.Tensor:
        if self.head_surface_rows is not None:
            return LEX.compose_vocab(self.lm_head.weight, self.head_surface_rows)
        return self.lm_head.weight

    @torch.no_grad()
    def init_weights(self, seed: int):
        dev = self.embed.weight.device
        g = torch.Generator(device="cpu").manual_seed(int(seed))

        def tn(shape):
            t = torch.empty(shape, dtype=torch.float32)
            nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g)
            return t.to(dev)

        D = self.c["hidden"]
        sconv_std = self.c.get("sconv_init_std", 0.02)
        canon_q_id_w0 = math.sqrt(5.0) - 1.0
        z_emb = tn(self.embed.weight.shape)
        self.embed.weight.copy_(z_emb / D)
        if bool(self.c.get("indep_head", False)):
            g_h = torch.Generator(device="cpu").manual_seed(int(seed) + 1000003)
            t_h = torch.empty(self.lm_head.weight.shape, dtype=torch.float32)
            nn.init.trunc_normal_(t_h, 0.0, 1.0, -3.0, 3.0, generator=g_h)
            self.lm_head.weight.copy_(t_h.to(dev) / math.sqrt(D))
        else:
            self.lm_head.weight.copy_(z_emb / math.sqrt(D))

        self.embed_norm.fill_(1.0)
        if self.smear_proj is not None:
            self.smear_proj.zero_()
            self.smear_bias.fill_(self.smear_bias_init)
        self.norm.fill_(1.0)
        self.final_input_query.zero_()
        self.head_bias.zero_()
        if self.id_inv_tau is not None:
            self.id_inv_tau.fill_(1.0)
        if self.message_queries is not None:
            self.message_queries.zero_()

        for blk in self.layers:
            for m in blk.modules():
                if isinstance(m, nn.Linear):
                    m.weight.copy_(tn(m.weight.shape) / math.sqrt(m.weight.shape[1]))
            if blk.attn_res_query is not None:
                blk.attn_res_query.zero_()
            blk.mlp_res_query.zero_()
            if blk.msar_w is not None:
                blk.msar_w.zero_()
            if blk.q_sconv is not None:
                blk.q_sconv.zero_()
                blk.q_sconv[0, 0, :].fill_(canon_q_id_w0)
            if blk.is_sliding:
                blk.input_layernorm.fill_(1.0)
                blk.k_sconv.copy_(tn(blk.k_sconv.shape) * sconv_std)
                blk.v_sconv.copy_(tn(blk.v_sconv.shape) * sconv_std)
            else:
                blk.q_input_layernorm.fill_(1.0)
                blk.k_input_layernorm.fill_(1.0)
                blk.v_input_layernorm.fill_(1.0)
                blk.k_sconv_static.zero_()
                blk.v_sconv_static.zero_()
            blk.post_attention_layernorm.fill_(1.0)
            blk.q_scale.fill_(1.0)
            blk.rel_scale.fill_(1.0)
            blk.post_attn_sconv.copy_(tn(blk.post_attn_sconv.shape) * sconv_std)
            blk.post_mlp_sconv.copy_(tn(blk.post_mlp_sconv.shape) * sconv_std)
            if blk.use_sublayer_scale:
                blk.post_attn_scale.fill_(float(self.c.get("attn_scale_init", 2.0)))
                blk.post_mlp_scale.fill_(float(self.c.get("mlp_scale_init", 0.5)))
            if blk.has_dense_ve:
                blk.ve_proj.weight.mul_(0.5)
                blk.ve_gate_bias.zero_()

    reset_parameters = init_weights

    def param_counts(self):
        total = sum(p.numel() for p in self.parameters())
        emb = self.embed.weight.numel()
        head = self.lm_head.weight.numel()
        non_emb = total - emb - head
        if self.has_loop:
            loop_s, loop_e, n_passes = self.c["loop_start"], self.c["loop_end"], self.c["loop_num_passes"]
            loop_layer_params = sum(p.numel() for blk in self.layers[loop_s:loop_e] for p in blk.parameters())
            msg_gate_params = sum(
                p.numel()
                for blk in self.layers[loop_s:loop_e]
                for g in (blk.q_msg_gate, blk.k_msg_gate, blk.v_msg_gate, blk.mlp_msg_gate)
                for p in g.parameters()
            )
            mq_n = self.message_queries.numel() if self.message_queries is not None else 0
            logical_non_emb = (non_emb - msg_gate_params - mq_n) + max(0, n_passes - 1) * (loop_layer_params + mq_n)
        else:
            logical_non_emb = non_emb
        return dict(
            total_params=total,
            embed_params=emb,
            lm_head_params=head,
            embed_plus_head_params=emb + head,
            non_embed_params=non_emb,
            active_non_embed_params=non_emb,
            logical_non_embed_activations=logical_non_emb,
        )

    def hidden(self, ids: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int = 0, num_passes=None):
        """ids [N] (flattened windows) -> final-normed hidden states [N, D] in bf16 (CUDA) or fp32 (CPU)."""
        N = ids.numel()
        eps = self.c["eps"]
        act_dt = torch.bfloat16 if ids.is_cuda else torch.float32
        if N == 0:
            return torch.empty((0, int(self.c["hidden"])), dtype=act_dt, device=ids.device)
        doc_start, doc_end, log_scale, same1, same2, same3 = build_doc_meta(
            cu_seqlens, N, self.c["log_scaling_n_floor"], self.c["log_scaling_alpha"]
        )
        # Attach per-forward step-metadata cache so all 18 layers share `(kv_lo, mid_pack, far_pack, cq, sq, ke)`.
        if _HAS_TRITON and ids.is_cuda:
            doc_start._split_band_pack = {}
        need_eff = self.use_smear or any(blk.msar_w is not None for blk in self.layers)
        eff_start = (
            effective_session_start(doc_start, ids, int(self.c.get("bos_id", -1)))
            if need_eff
            else doc_start
        )
        meta = (doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, eff_start)

        if self.embed_surface_rows is not None:
            x_emb = F.embedding(ids, LEX.compose_vocab(self.embed.weight, self.embed_surface_rows))
        else:
            x_emb = self.embed(ids)
        if self.training and self.emb_drop_p > 0.0:
            x_emb = F.dropout(x_emb, p=self.emb_drop_p, training=True)
        x0 = (
            IAR2.rms_norm_bf16(x_emb, self.embed_norm, eps, act_dt)
            if self.use_ar2
            else rms_norm(x_emb, self.embed_norm, eps).to(act_dt)
        )
        if self.smear_proj is not None:
            x0 = _SMEAR(
                x0,
                self.smear_proj,
                self.smear_bias,
                eff_start,
                ids,
                int(self.c.get("eos_id", EOS_ID)),
                self.smear_max,
                eps,
            )
        hidden_states = x0
        normed_blocks: list = []
        use_ckpt = torch.is_grad_enabled() and bool(self.c.get("checkpoint_loop", False))

        if not self.has_loop:
            L = len(self.layers)
            ckpt_lo = L // 4
            ckpt_hi = L - (L // 4)
            for li, blk in enumerate(self.layers):
                ve_t = x0 if blk.has_dense_ve else None
                if use_ckpt and (ckpt_lo <= li < ckpt_hi):
                    new_h, nbr = blk.forward_split_ckpt(hidden_states, normed_blocks, None, meta, ve_tok=ve_t)
                else:
                    new_h, nbr = blk(hidden_states, normed_blocks, None, meta, ve_tok=ve_t)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h
        else:
            n_passes = self.c["loop_num_passes"] if num_passes is None else int(num_passes)
            loop_start, loop_end = self.c["loop_start"], self.c["loop_end"]
            for blk in self.layers[:loop_start]:
                ve_t = x0 if blk.has_dense_ve else None
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta, ve_tok=ve_t)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

            pre_loop_hidden = hidden_states
            pre_loop_blocks = list(normed_blocks)
            num_pre_loop_blocks = len(pre_loop_blocks)
            for blk in self.layers[loop_start:loop_end]:
                ve_t = x0 if blk.has_dense_ve else None
                if use_ckpt:
                    new_h, nbr = blk.forward_split_ckpt(hidden_states, normed_blocks, None, meta, ve_tok=ve_t)
                else:
                    new_h, nbr = blk(hidden_states, normed_blocks, None, meta, ve_tok=ve_t)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

            for _ in range(1, n_passes):
                prev_blocks = normed_blocks[num_pre_loop_blocks + 1:]
                prev_hidden = hidden_states
                hidden_states = pre_loop_hidden
                normed_blocks = list(pre_loop_blocks)
                all_msgs = message_attn_res_all(prev_blocks, prev_hidden, self.message_queries, eps)
                for li, blk in enumerate(self.layers[loop_start:loop_end]):
                    ve_t = x0 if blk.has_dense_ve else None
                    msgs_i = all_msgs[li].unbind(0)
                    if use_ckpt:
                        new_h, nbr = blk.forward_split_ckpt(hidden_states, normed_blocks, msgs_i, meta, ve_tok=ve_t)
                    else:
                        new_h, nbr = blk(hidden_states, normed_blocks, msgs_i, meta, ve_tok=ve_t)
                    if nbr is not None:
                        normed_blocks = [*normed_blocks, nbr]
                    hidden_states = new_h

            for blk in self.layers[loop_end:]:
                ve_t = x0 if blk.has_dense_ve else None
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta, ve_tok=ve_t)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

        out_dt = torch.bfloat16 if hidden_states.is_cuda else torch.float32
        if self.use_ar2:
            return IAR2.block_attn_res_rms_norm(normed_blocks, hidden_states, self.final_input_query, self.norm, eps, out_dt)
        final_h = _BLOCK_AR(normed_blocks, hidden_states, self.final_input_query, eps)
        return rms_norm_f32(final_h, self.norm, eps).to(out_dt)


# ==============================================================================
# Spec 8.2 Inference Wrapper & Meta-Device Checkpoint Loader
# ==============================================================================
class _M:
    """Spec 8.2 pure static causal LM wrapper (zero cross-window or cross-session state)."""

    def __init__(self, model: Inkling2Mini, tok, device: torch.device, context: int, num_passes=None):
        self.model = model
        self.tok = tok
        self.device = torch.device(device)
        self.bos_id = None
        self.eos_id = int(model.c.get("eos_id", EOS_ID))
        self.context = int(context)
        self.num_passes = num_passes
        self._is_custom = isinstance(tok, CustomTikTok)
        w = model.effective_head_weight().detach()
        self._head_bf16_t = w.to(torch.bfloat16).t() if self.device.type == "cuda" else None
        self._head_f32_t = None if self.device.type == "cuda" else w.float().t()
        self._bias_f32 = model.head_bias.detach().float()
        self._mm_fp32_out: bool | None = None

    def eval(self):
        self.model.eval()
        return self

    def tokenize(self, text: str):
        if self._is_custom:
            return self.tok.encode(text)
        return self.tok.encode(text, add_special_tokens=False).ids

    def token_offsets(self, text: str):
        if self._is_custom:
            return self.tok.token_offsets(text)
        return self.tok.encode(text, add_special_tokens=False).offsets

    def detokenize(self, ids):
        if self._is_custom:
            return self.tok.decode(ids)
        return self.tok.decode([int(i) for i in ids], skip_special_tokens=False)

    @torch.no_grad()
    def logits(self, ids: torch.Tensor):
        ids = ids.to(self.device, dtype=torch.long)
        B, T = ids.shape
        assert T <= self.context
        N = B * T
        V = int(self.model.c["vocab"])
        if N == 0:
            return torch.empty((B, T, V), dtype=torch.float32, device=self.device)
        cu, mx = doc_boundaries(ids, eos_id=self.eos_id)
        flat_ids = ids.reshape(-1)
        h = self.model.hidden(flat_ids, cu, mx, num_passes=self.num_passes)
        id_tau = self.model.id_inv_tau
        id_tau_mode = self.model.id_inv_tau_mode
        if id_tau is not None and id_tau.numel() > 0 and id_tau_mode == "pre_head":
            h = h * id_tau.index_select(0, flat_ids).to(h.dtype).unsqueeze(-1)
        W_t = self._head_bf16_t if (self._head_bf16_t is not None and h.dtype == torch.bfloat16) else (
            self._head_f32_t if self._head_f32_t is not None else self.model.effective_head_weight().to(h.dtype).t()
        )
        out = torch.empty((N, V), dtype=torch.float32, device=self.device)
        if self._mm_fp32_out is None:
            if h.is_cuda and h.dtype == torch.bfloat16 and W_t.dtype == torch.bfloat16:
                try:
                    torch.mm(h[:1], W_t, out=out[:1], out_dtype=torch.float32)
                    self._mm_fp32_out = True
                except TypeError:
                    self._mm_fp32_out = False
            else:
                self._mm_fp32_out = False
        bias_f = self._bias_f32
        post_tau = (
            id_tau.index_select(0, flat_ids).float().unsqueeze(-1)
            if (id_tau is not None and id_tau.numel() > 0 and id_tau_mode == "post_logit")
            else None
        )
        for i in range(0, N, 4096):
            j = min(N, i + 4096)
            if self._mm_fp32_out:
                torch.mm(h[i:j], W_t, out=out[i:j], out_dtype=torch.float32)
            else:
                out[i:j] = (h[i:j] @ W_t).float()
            out[i:j].add_(bias_f)
            if post_tau is not None:
                out[i:j].mul_(post_tau[i:j])
        return out.view(B, T, V)


_BF16_PRECAST_SUFFIXES = (
    ".q_proj.weight",
    ".k_proj.weight",
    ".v_proj.weight",
    ".k_sconv_proj.weight",
    ".v_sconv_proj.weight",
    ".sink_proj.weight",
    ".rel_linear.weight",
    ".o_gate_proj.weight",
    ".o_proj.weight",
    ".gate_proj.weight",
    ".up_proj.weight",
    ".down_proj.weight",
    ".ve_proj.weight",
)


def load(out_dir: str, device, num_passes=None):
    dev = torch.device(device)
    precast_bf16 = dev.type == "cuda"
    with open(os.path.join(out_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    custom_path = os.path.join(out_dir, "custom_tok.json")
    if os.path.isfile(custom_path):
        tok = CustomTikTok.load(custom_path)
    else:
        from tokenizers import Tokenizer
        tok_path = resolve_tokenizer_path(os.path.join(out_dir, "tokenizer.json"), cfg.get("tokenizer_path", ""))
        tok = Tokenizer.from_file(tok_path)

    with torch.device("meta"):
        model = Inkling2Mini(cfg["model"])
    sd = torch.load(os.path.join(out_dir, "model.pt"), map_location=dev, weights_only=True)
    for k, v in list(sd.items()):
        if torch.is_tensor(v):
            if v.is_floating_point():
                tgt_dt = torch.bfloat16 if (precast_bf16 and k.endswith(_BF16_PRECAST_SUFFIXES)) else torch.float32
                if v.device != dev or v.dtype != tgt_dt or not v.is_contiguous():
                    sd[k] = v.to(device=dev, dtype=tgt_dt).contiguous()
            elif v.device != dev or not v.is_contiguous():
                sd[k] = v.to(device=dev).contiguous()
    model.load_state_dict(sd, strict=True, assign=True)
    eval_dt = torch.bfloat16 if precast_bf16 else torch.float32
    with torch.no_grad():
        for blk in model.layers:
            blk._eval_wgu = torch.cat(
                (blk.gate_proj.weight.to(eval_dt), blk.up_proj.weight.to(eval_dt)), dim=0
            ).contiguous()
            if blk.pack_proj and blk.q_sconv is None:
                if blk.is_sliding:
                    blk._eval_wqkv = torch.cat(
                        (
                            blk.q_proj.weight.to(eval_dt),
                            blk.k_proj.weight.to(eval_dt),
                            blk.v_proj.weight.to(eval_dt),
                            blk.sink_proj.weight.to(eval_dt),
                            blk.rel_linear.weight.to(eval_dt),
                        ),
                        dim=0,
                    ).contiguous()
                    blk._eval_wkv_sconv = torch.cat((blk.k_sconv, blk.v_sconv), dim=-1).contiguous()
                else:
                    blk._eval_wqsr = torch.cat(
                        (
                            blk.q_proj.weight.to(eval_dt),
                            blk.sink_proj.weight.to(eval_dt),
                            blk.rel_linear.weight.to(eval_dt),
                        ),
                        dim=0,
                    ).contiguous()
    model.eval()
    return _M(model, tok, dev, int(cfg["model"]["seq_len"]), num_passes=num_passes)
