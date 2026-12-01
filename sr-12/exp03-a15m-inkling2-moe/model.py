"""Native Inkling-2-MoE Pure Trunk (`sr-12/exp03-a15m-inkling2-moe`, Group A).

Architecture (`Thinking Machines Lab 2026` Inkling 2 Mini + `Csordas et al. 2024` MoEUT + `DeepSeek-V3 2024`):
  - Weight-shared looped `Prelude (0..2) -> Looped Core (3..8, x3 passes) -> Coda (9..11)` (`24` logical visits).
  - `5:1` causal Sliding-Window (`W=1024`) : Full (`32,768`) GQA (`H=12, KV=4, hd=64`) with per-document `<eos>` isolation,
    4-tap static (sliding) & input-projected dynamic (full) K/V short convolutions, post-attn & post-MLP short convolutions,
    input-conditioned `RelativePositionBias` (`d_rel=16, rel_extent=1024`, no RoPE), per-token attention sinks, and sigmoid O-gate.
  - `BlockAttnRes` (`n_layers_per_attn_res_block=3`) + cross-pass `MessageGate` (`loop_gate_rank=24`).
  - Pass-Indexed Shared + Top-K Sigmoid-Routed Softcapped-SwiGLU MoE (`gate_cap=4.0, up_cap=25.0`, `moe_experts=8, K=2`,
    `I_shared=1024, I_exp=512 -> I_active=2048` matched 1.0x active FLOPs to dense `I=2048`, `2.5x` stored FFN capacity).
  - Rule-1 compliant pure static causal LM trunk (`ptr_enable=0, dyn_eval=0, test_time_adaptation=False`).
  - Reuses validated Group D kernels: `sr-53/inkling-score-head@9a2ec7c3`, `sr-54/inkling-docmeta@6f05c06`,
    `sr-56/inkling-linear-docmeta@181f88f6`.
"""
import base64
import json
import math
import os
import re

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False

BOS_ID, EOS_ID = 128000, 128001

ISO_HOMO_COPY_BPE_PAT = (
    r'[\r\n]+ *\p{N}{1,6}\t|'
    r'(?:\\\\[nrt])+[\t ]*|(?:\\[nrt])+[\t ]*|'
    r' ?(?:\\\\["\'\\])+[^\s\\\p{L}\p{N}"]*| ?(?:\\["\'\\])+[^\s\\\p{L}\p{N}"]*|\\u[0-9a-fA-F]{4}|'
    r'(?:\'s|\'t|\'re|\'ve|\'m|\'ll|\'d)|'
    r'[^\r\n\t"\p{L}\p{N}\\]?\p{L}+|\p{N}{1,3}|'
    r' ?[^\s\\\p{L}\p{N}]+|\\+|[\r\n]+[\t ]*|\t+| +|\s+'
)
HOMO_COPY_BPE_PAT = ISO_HOMO_COPY_BPE_PAT
COPY_BPE_PAT = ISO_HOMO_COPY_BPE_PAT

DEFAULT_TOKENIZER_PATHS = (
    "/data/tokenizer/tokenizer.json",
    "/task/tokenizer/tokenizer.json",
)

CONFIG = dict(
    arch="inkling_2_moe",
    vocab=32768,
    bos_id=32757,
    eos_id=32758,
    eot_id=-1,
    hidden=768,
    inter=2048,
    layers=12,
    heads=12,
    kv_heads=4,
    head_dim=64,
    loop_start=3,
    loop_end=9,
    loop_num_passes=3,
    loop_gate_rank=24,
    n_layers_per_attn_res_block=3,
    sliding_window_size=1024,
    sconv_kernel_size=4,
    sconv_init_std=0.02,
    d_rel=16,
    rel_extent=1024,
    qk_l2_clip_threshold=10.0,
    rel_l2_clip_threshold=10.0,
    mlp_gate_softcap=4.0,
    mlp_up_softcap=25.0,
    log_scaling_alpha=0.1,
    log_scaling_n_floor=8192,
    checkpoint_loop=False,
    moe_experts=8,
    moe_top_k=2,
    moe_shared_inter=1024,
    moe_expert_inter=512,
    moe_router_scale=1.5,
    moe_router_cap=6.0,
    eps=1e-6,
    seq_len=32768,
)


# -------------------------------------------------------------------------------------- Lossless IsoHomoCopyTikTok BPE
class CopyTikTok:
    """Lossless byte-level BPE tokenizer backed by tiktoken with O(N) bit-exact UTF-8 character offsets."""

    def __init__(
        self,
        pat_str: str,
        mergeable_ranks: dict,
        special_tokens: dict,
        vocab_size: int,
        bos_id: int,
        eos_id: int,
    ):
        import tiktoken

        self.pat_str = pat_str
        self.mergeable_ranks = mergeable_ranks
        self.special_tokens = dict(special_tokens)
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        max_id = max(
            max(mergeable_ranks.values()) if mergeable_ranks else 0,
            max(special_tokens.values()) if special_tokens else 0,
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
        self.pb = pb
        self.pb_lens = np.array([len(b) for b in pb], dtype=np.int32)
        char_len = [-1] * self.vocab_size
        for idx, b in enumerate(pb):
            try:
                char_len[idx] = len(b.decode("utf-8"))
            except UnicodeDecodeError:
                char_len[idx] = -1
        self.char_len = char_len

    def encode(self, text: str) -> list:
        return self._enc.encode(text, allowed_special="all")

    def encode_batch(self, texts: list, num_threads: int = 4) -> list:
        return self._enc.encode_batch(texts, num_threads=max(1, int(num_threads)), allowed_special="all")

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
            "type": "copy_tiktok",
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
            vocab_size=int(d["vocab_size"]),
            bos_id=int(d["bos_id"]),
            eos_id=int(d["eos_id"]),
        )


_RE_GUTTER_BYTES = re.compile(rb"^(?:[\r\n]+ *)?[0-9]{1,6}\t$")


def rfc8259_escape_bytes(b: bytes) -> bytes:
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
    phi_train = np.full(vocab_size, -1, dtype=np.int64)
    bij_lut = np.full(vocab_size, -1, dtype=np.int64)
    canon_lut = np.arange(vocab_size, dtype=np.int64)
    stats = {"n_bij_pairs": 0, "n_sec_escape": 0, "n_gutter_trans": 0}
    if not isinstance(tok, CopyTikTok):
        return phi_train, bij_lut, canon_lut, stats

    specials_set = set(tok.special_tokens.values())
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


# ------------------------------------------------------------------------------------------- Document Boundaries & Meta
def doc_boundaries(ids_2d: torch.Tensor, eos_id: int = EOS_ID):
    """ids [B, T] -> (cu_seqlens int32, max_seqlen). Strictly causal: position t checks ids[:, t-1] == eos_id."""
    B, T = ids_2d.shape
    if B * T == 0:
        return torch.zeros(1, dtype=torch.int32, device=ids_2d.device), 0
    starts = torch.zeros(B, T, dtype=torch.bool, device=ids_2d.device)
    starts[:, 0] = True
    if T > 1:
        starts[:, 1:] = ids_2d[:, :-1] == int(eos_id)
    pos = torch.nonzero(starts.reshape(-1)).reshape(-1).to(torch.int32)
    cu = torch.cat([pos, torch.tensor([B * T], dtype=torch.int32, device=ids_2d.device)])
    return cu, int((cu[1:] - cu[:-1]).max())


def doc_boundaries_and_pos(ids_2d: torch.Tensor, eos_id: int = EOS_ID):
    B, T = ids_2d.shape
    N = B * T
    dev = ids_2d.device
    if N == 0:
        return (
            torch.zeros(1, dtype=torch.int32, device=dev),
            0,
            torch.zeros(0, dtype=torch.long, device=dev),
            torch.zeros(0, dtype=torch.bool, device=dev),
        )
    starts = torch.zeros(B, T, dtype=torch.bool, device=dev)
    starts[:, 0] = True
    if T > 1:
        starts[:, 1:] = ids_2d[:, :-1] == int(eos_id)
    s_flat = starts.reshape(-1)
    pos_starts = torch.nonzero(s_flat).reshape(-1)
    cu = torch.cat([pos_starts.to(torch.int32), torch.tensor([N], dtype=torch.int32, device=dev)])
    max_len = int((cu[1:] - cu[:-1]).max())
    seg_id = torch.cumsum(s_flat.to(torch.long), dim=0) - 1
    pos_ids = torch.arange(N, dtype=torch.long, device=dev) - pos_starts[seg_id]
    doc_keep = ~s_flat
    return cu, max_len, pos_ids, doc_keep


def doc_boundaries_and_pos_np(ids_2d: np.ndarray, eos_id: int = EOS_ID):
    """Zero-GIL pure-NumPy causal document boundary builder."""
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


def build_doc_meta(cu_seqlens: torch.Tensor, n_tokens: int, n_floor: int = 8192, alpha: float = 0.1):
    """Group D zero-sync document bounds & lag masks (`sr-54/inkling-docmeta@6f05c06` + `sr-56/inkling-linear-docmeta@181f88f6`)."""
    dev = cu_seqlens.device
    if n_tokens == 0:
        z = torch.zeros(0, dtype=torch.int32, device=dev)
        zf = torch.zeros(0, dtype=torch.float32, device=dev)
        zm = torch.zeros(0, 1, dtype=torch.float32, device=dev)
        return z, z, zf, zm, zm, zm
    idx = torch.arange(n_tokens, device=dev, dtype=torch.int32)
    if cu_seqlens.numel() == 2:
        doc_start = torch.zeros_like(idx)
        doc_end = torch.full_like(idx, n_tokens)
        pos = idx
    else:
        lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).long()
        seg = torch.repeat_interleave(lengths, output_size=n_tokens)
        doc_start = cu_seqlens[seg].contiguous()
        doc_end = cu_seqlens[seg + 1].contiguous()
        pos = idx - doc_start
    log_scale = 1.0 + alpha * torch.log(((pos + 1).float() / float(n_floor)).clamp(min=1.0))
    same1 = (pos[1:] >= 1).float().unsqueeze(-1)
    same2 = (pos[2:] >= 2).float().unsqueeze(-1)
    same3 = (pos[3:] >= 3).float().unsqueeze(-1)
    return doc_start, doc_end, log_scale, same1, same2, same3


# ---------------------------------------------------------------------------------------------- Norms, Clips, Softcaps
def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return (F.rms_norm(x.float(), (x.shape[-1],), eps=eps) * w.float()).to(x.dtype)


def rms_norm_f32(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), eps=eps) * w.float()


def unweighted_rms_norm_f32(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), eps=eps)


def softcap(x: torch.Tensor, cap: float) -> torch.Tensor:
    return torch.tanh(x / cap) * cap


def l2_clip(x: torch.Tensor, thresh: float) -> torch.Tensor:
    xf = x.float()
    norm = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
    scale = (thresh / norm.clamp(min=1e-12)).clamp(max=1.0)
    return (xf * scale).to(x.dtype)


def scaled_l2_clip(x: torch.Tensor, scale_w: torch.Tensor, thresh: float) -> torch.Tensor:
    xf = x.float()
    norm = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
    clip = (thresh / norm.clamp(min=1e-12)).clamp(max=1.0)
    return (xf * clip * scale_w.float()).to(x.dtype)


# --------------------------------------------------------------------------------- Short Causal Convolutions (4-tap)
def static_sconv(
    x: torch.Tensor,
    w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
) -> torch.Tensor:
    xf = x.float()
    wf = w.float().squeeze(1)   # [4, C] -> tap 0=lag-3, tap 1=lag-2, tap 2=lag-1, tap 3=lag-0
    y = xf * wf[3]
    N = xf.shape[0]
    if N > 1:
        y[1:] = y[1:] + (xf[:-1] * wf[2]) * same1
    if N > 2:
        y[2:] = y[2:] + (xf[:-2] * wf[1]) * same2
    if N > 3:
        y[3:] = y[3:] + (xf[:-3] * wf[0]) * same3
    return y.to(x.dtype)


def dynamic_sconv(
    proj: torch.Tensor,
    normed_in: torch.Tensor,
    w_static: torch.Tensor,
    w_proj: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    num_heads: int,
) -> torch.Tensor:
    N, C = proj.shape
    hd = C // num_heads
    pf = proj.float().view(N, num_heads, hd)
    dyn = F.linear(normed_in, w_proj.to(normed_in.dtype)).float().view(N, num_heads, 4, 1)
    ws = w_static.float().squeeze(1).view(1, 4, num_heads, hd).permute(0, 2, 1, 3)   # [1, H, 4, hd]
    tw = ws + dyn                                                                     # [N, H, 4, hd]
    y = pf * tw[:, :, 3, :]
    if N > 1:
        y[1:] = y[1:] + (pf[:-1] * tw[1:, :, 2, :]) * same1.unsqueeze(-1)
    if N > 2:
        y[2:] = y[2:] + (pf[:-2] * tw[2:, :, 1, :]) * same2.unsqueeze(-1)
    if N > 3:
        y[3:] = y[3:] + (pf[:-3] * tw[3:, :, 0, :]) * same3.unsqueeze(-1)
    return y.reshape(N, C).to(proj.dtype)


# --------------------------------------------------- Triton Causal Attention + Relative Lag Bias + Attention Sinks
if _HAS_TRITON:
    @triton.jit
    def _inkling_attn_fwd_kernel(
        Q_ptr, K_ptr, V_ptr, REL_ptr, SINKS_ptr,
        DOC_START_ptr,
        OUT_ptr, LSE_ptr,
        stride_qn, stride_qh,
        stride_kn, stride_kh,
        stride_rn, stride_rh,
        stride_sn,
        N,
        sm_scale,
        H: tl.constexpr,
        GQA_GROUPS: tl.constexpr,
        HD: tl.constexpr,
        REL_EXTENT: tl.constexpr,
        WINDOW: tl.constexpr,
        IS_SLIDING: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_h = tl.program_id(1)
        kv_h = pid_h // GQA_GROUPS

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HD)
        mask_m = offs_m < N

        ds_m = tl.load(DOC_START_ptr + offs_m, mask=mask_m, other=N)
        if IS_SLIDING:
            row_min = tl.where(mask_m, tl.maximum(ds_m, offs_m - (WINDOW - 1)), N)
            kv_start_tok = tl.min(row_min, axis=0)
        else:
            kv_start_tok = tl.min(ds_m, axis=0)
        kv_end_tok = tl.minimum(N, (pid_m + 1) * BLOCK_M)
        n_block_start = (kv_start_tok // BLOCK_N) * BLOCK_N

        q_ptrs = Q_ptr + offs_m[:, None].to(tl.int64) * stride_qn + pid_h * stride_qh + offs_d[None, :]
        q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)

        sink_ptrs = SINKS_ptr + offs_m.to(tl.int64) * stride_sn + pid_h
        m_i = tl.load(sink_ptrs, mask=mask_m, other=0.0).to(tl.float32)
        l_i = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HD], dtype=tl.float32)

        q_min_idx = pid_m * BLOCK_M
        for start_n in range(n_block_start, kv_end_tok, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < kv_end_tok

            k_ptrs = K_ptr + offs_n[:, None].to(tl.int64) * stride_kn + kv_h * stride_kh + offs_d[None, :]
            v_ptrs = V_ptr + offs_n[:, None].to(tl.int64) * stride_kn + kv_h * stride_kh + offs_d[None, :]
            k = tl.load(k_ptrs, mask=mask_n[:, None], other=0.0)
            v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0)

            qk = tl.dot(q, tl.trans(k)) * sm_scale
            dist = offs_m[:, None] - offs_n[None, :]
            valid = mask_m[:, None] & mask_n[None, :] & (offs_n[None, :] >= ds_m[:, None]) & (dist >= 0)
            if IS_SLIDING:
                valid = valid & (dist < WINDOW)

            if start_n + BLOCK_N > q_min_idx - REL_EXTENT + 1:
                in_rel = valid & (dist < REL_EXTENT)
                d_clamp = tl.minimum(tl.maximum(dist, 0), REL_EXTENT - 1)
                r_ptrs = REL_ptr + offs_m[:, None].to(tl.int64) * stride_rn + pid_h * stride_rh + d_clamp
                rel_b = tl.load(r_ptrs, mask=in_rel, other=0.0).to(tl.float32)
                qk = qk + rel_b

            qk = tl.where(valid, qk, -1.0e30)
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            alpha = tl.exp(m_i - m_ij)
            p = tl.where(valid, tl.exp(qk - m_ij[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_ij

        out = acc / l_i[:, None]
        lse = m_i + tl.log(l_i)

        out_ptrs = OUT_ptr + offs_m[:, None].to(tl.int64) * stride_qn + pid_h * stride_qh + offs_d[None, :]
        lse_ptrs = LSE_ptr + offs_m.to(tl.int64) * stride_sn + pid_h
        tl.store(out_ptrs, out.to(q.dtype), mask=mask_m[:, None])
        tl.store(lse_ptrs, lse, mask=mask_m)

    @triton.jit
    def _inkling_attn_bwd_dq_drel_kernel(
        Q_ptr, K_ptr, V_ptr, REL_ptr, DO_ptr, LSE_ptr, DELTA_ptr,
        DOC_START_ptr,
        DQ_ptr, DREL_ptr,
        stride_qn, stride_qh,
        stride_kn, stride_kh,
        stride_rn, stride_rh,
        stride_sn,
        N,
        sm_scale,
        GQA_GROUPS: tl.constexpr,
        HD: tl.constexpr,
        REL_EXTENT: tl.constexpr,
        WINDOW: tl.constexpr,
        IS_SLIDING: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_h = tl.program_id(1)
        kv_h = pid_h // GQA_GROUPS

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HD)
        mask_m = offs_m < N

        ds_m = tl.load(DOC_START_ptr + offs_m, mask=mask_m, other=N)
        if IS_SLIDING:
            row_min = tl.where(mask_m, tl.maximum(ds_m, offs_m - (WINDOW - 1)), N)
            kv_start_tok = tl.min(row_min, axis=0)
        else:
            kv_start_tok = tl.min(ds_m, axis=0)
        kv_end_tok = tl.minimum(N, (pid_m + 1) * BLOCK_M)
        n_block_start = (kv_start_tok // BLOCK_N) * BLOCK_N

        q_ptrs = Q_ptr + offs_m[:, None].to(tl.int64) * stride_qn + pid_h * stride_qh + offs_d[None, :]
        do_ptrs = DO_ptr + offs_m[:, None].to(tl.int64) * stride_qn + pid_h * stride_qh + offs_d[None, :]
        q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)
        do = tl.load(do_ptrs, mask=mask_m[:, None], other=0.0)

        lse_m = tl.load(LSE_ptr + offs_m.to(tl.int64) * stride_sn + pid_h, mask=mask_m, other=0.0)
        delta_m = tl.load(DELTA_ptr + offs_m.to(tl.int64) * stride_sn + pid_h, mask=mask_m, other=0.0)
        dq_acc = tl.zeros([BLOCK_M, HD], dtype=tl.float32)

        q_min_idx = pid_m * BLOCK_M
        for start_n in range(n_block_start, kv_end_tok, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < kv_end_tok

            k_ptrs = K_ptr + offs_n[:, None].to(tl.int64) * stride_kn + kv_h * stride_kh + offs_d[None, :]
            v_ptrs = V_ptr + offs_n[:, None].to(tl.int64) * stride_kn + kv_h * stride_kh + offs_d[None, :]
            k = tl.load(k_ptrs, mask=mask_n[:, None], other=0.0)
            v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0)

            qk = tl.dot(q, tl.trans(k)) * sm_scale
            dist = offs_m[:, None] - offs_n[None, :]
            valid = mask_m[:, None] & mask_n[None, :] & (offs_n[None, :] >= ds_m[:, None]) & (dist >= 0)
            if IS_SLIDING:
                valid = valid & (dist < WINDOW)

            has_rel = start_n + BLOCK_N > q_min_idx - REL_EXTENT + 1
            if has_rel:
                in_rel = valid & (dist < REL_EXTENT)
                d_clamp = tl.minimum(tl.maximum(dist, 0), REL_EXTENT - 1)
                r_ptrs = REL_ptr + offs_m[:, None].to(tl.int64) * stride_rn + pid_h * stride_rh + d_clamp
                rel_b = tl.load(r_ptrs, mask=in_rel, other=0.0).to(tl.float32)
                qk = qk + rel_b

            p = tl.where(valid, tl.exp(qk - lse_m[:, None]), 0.0)
            dp = tl.dot(do, tl.trans(v))
            ds = p * (dp - delta_m[:, None])

            if has_rel:
                in_rel = valid & (dist < REL_EXTENT)
                d_clamp = tl.minimum(tl.maximum(dist, 0), REL_EXTENT - 1)
                dr_ptrs = DREL_ptr + offs_m[:, None].to(tl.int64) * stride_rn + pid_h * stride_rh + d_clamp
                tl.store(dr_ptrs, ds, mask=in_rel)

            dq_acc += tl.dot(ds.to(k.dtype), k)

        dq_ptrs = DQ_ptr + offs_m[:, None].to(tl.int64) * stride_qn + pid_h * stride_qh + offs_d[None, :]
        tl.store(dq_ptrs, (dq_acc * sm_scale).to(q.dtype), mask=mask_m[:, None])

    @triton.jit
    def _inkling_attn_bwd_dkv_kernel(
        Q_ptr, K_ptr, V_ptr, REL_ptr, DO_ptr, LSE_ptr, DELTA_ptr,
        DOC_END_ptr,
        DK_ptr, DV_ptr,
        stride_qn, stride_qh,
        stride_kn, stride_kh,
        stride_rn, stride_rh,
        stride_sn,
        N,
        sm_scale,
        GQA_GROUPS: tl.constexpr,
        HD: tl.constexpr,
        REL_EXTENT: tl.constexpr,
        WINDOW: tl.constexpr,
        IS_SLIDING: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_kv = tl.program_id(1)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, HD)
        mask_n = offs_n < N

        de_n = tl.load(DOC_END_ptr + offs_n, mask=mask_n, other=0)
        if IS_SLIDING:
            row_max = tl.where(mask_n, tl.minimum(de_n, offs_n + WINDOW), 0)
            q_end_tok = tl.max(row_max, axis=0)
        else:
            q_end_tok = tl.max(de_n, axis=0)
        q_end_tok = tl.minimum(N, q_end_tok)
        m_block_start = pid_n * BLOCK_N

        k_ptrs = K_ptr + offs_n[:, None].to(tl.int64) * stride_kn + pid_kv * stride_kh + offs_d[None, :]
        v_ptrs = V_ptr + offs_n[:, None].to(tl.int64) * stride_kn + pid_kv * stride_kh + offs_d[None, :]
        k = tl.load(k_ptrs, mask=mask_n[:, None], other=0.0)
        v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0)

        dk_acc = tl.zeros([BLOCK_N, HD], dtype=tl.float32)
        dv_acc = tl.zeros([BLOCK_N, HD], dtype=tl.float32)

        k_max_idx = (pid_n + 1) * BLOCK_N - 1
        for start_m in range(m_block_start, q_end_tok, BLOCK_M):
            offs_m = start_m + tl.arange(0, BLOCK_M)
            mask_m = offs_m < q_end_tok
            dist = offs_m[:, None] - offs_n[None, :]
            valid = mask_m[:, None] & mask_n[None, :] & (offs_m[:, None] < de_n[None, :]) & (dist >= 0)
            if IS_SLIDING:
                valid = valid & (dist < WINDOW)
            has_rel = start_m < k_max_idx + REL_EXTENT

            for g in tl.static_range(0, GQA_GROUPS):
                h = pid_kv * GQA_GROUPS + g
                q_ptrs = Q_ptr + offs_m[:, None].to(tl.int64) * stride_qn + h * stride_qh + offs_d[None, :]
                do_ptrs = DO_ptr + offs_m[:, None].to(tl.int64) * stride_qn + h * stride_qh + offs_d[None, :]
                q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)
                do = tl.load(do_ptrs, mask=mask_m[:, None], other=0.0)
                lse_m = tl.load(LSE_ptr + offs_m.to(tl.int64) * stride_sn + h, mask=mask_m, other=0.0)
                delta_m = tl.load(DELTA_ptr + offs_m.to(tl.int64) * stride_sn + h, mask=mask_m, other=0.0)

                qk = tl.dot(q, tl.trans(k)) * sm_scale
                if has_rel:
                    in_rel = valid & (dist < REL_EXTENT)
                    d_clamp = tl.minimum(tl.maximum(dist, 0), REL_EXTENT - 1)
                    r_ptrs = REL_ptr + offs_m[:, None].to(tl.int64) * stride_rn + h * stride_rh + d_clamp
                    rel_b = tl.load(r_ptrs, mask=in_rel, other=0.0).to(tl.float32)
                    qk = qk + rel_b

                p = tl.where(valid, tl.exp(qk - lse_m[:, None]), 0.0)
                dp = tl.dot(do, tl.trans(v))
                ds = p * (dp - delta_m[:, None])

                dv_acc += tl.dot(tl.trans(p.to(do.dtype)), do)
                dk_acc += tl.dot(tl.trans(ds.to(q.dtype)), q)

        dk_ptrs = DK_ptr + offs_n[:, None].to(tl.int64) * stride_kn + pid_kv * stride_kh + offs_d[None, :]
        dv_ptrs = DV_ptr + offs_n[:, None].to(tl.int64) * stride_kn + pid_kv * stride_kh + offs_d[None, :]
        tl.store(dk_ptrs, (dk_acc * sm_scale).to(k.dtype), mask=mask_n[:, None])
        tl.store(dv_ptrs, dv_acc.to(v.dtype), mask=mask_n[:, None])

    @triton.jit
    def _moe_grouped_mm_eval_kernel(
        X_ptr, W_ptr, Y_ptr, STARTS_ptr, COUNTS_ptr,
        stride_xm, stride_xk,
        stride_we, stride_wn, stride_wk,
        stride_ym, stride_yn,
        N_OUT: tl.constexpr,
        K_IN: tl.constexpr,
        E: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Prefix-invariant fixed-tile grouped GEMM for `eval()` (`Y[m, n] = sum_k X[m, k] * W[e, n, k]`).
        Each expert starts its tiles at `m_start_e + 0, m_start_e + BLOCK_M, ...` with fixed `BLOCK_K`,
        making prefix token outputs bitwise invariant (`0.0` diff) to suffix token counts!
        """
        pid_tile = tl.program_id(0)
        pid_n = tl.program_id(1)

        cum_tiles = 0
        e_sel = -1
        m_start_e = 0
        c_sel = 0
        tile_in_e = 0
        for e in tl.static_range(0, E):
            c_e = tl.load(COUNTS_ptr + e)
            nt_e = (c_e + BLOCK_M - 1) // BLOCK_M
            hit = (e_sel < 0) & (pid_tile < cum_tiles + nt_e)
            if hit:
                e_sel = e
                m_start_e = tl.load(STARTS_ptr + e)
                c_sel = c_e
                tile_in_e = pid_tile - cum_tiles
            cum_tiles += nt_e

        if e_sel < 0:
            return

        offs_m_loc = tile_in_e * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m_loc < c_sel
        offs_m_glob = m_start_e + offs_m_loc

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N_OUT

        acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        w_base = W_ptr + e_sel.to(tl.int64) * stride_we
        for k0 in range(0, K_IN, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            mask_k = offs_k < K_IN
            x_ptrs = X_ptr + offs_m_glob[:, None].to(tl.int64) * stride_xm + offs_k[None, :] * stride_xk
            w_ptrs = w_base + offs_n[None, :].to(tl.int64) * stride_wn + offs_k[:, None].to(tl.int64) * stride_wk
            x_tile = tl.load(x_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
            w_tile = tl.load(w_ptrs, mask=mask_k[:, None] & mask_n[None, :], other=0.0)
            acc += tl.dot(x_tile, w_tile)

        y_ptrs = Y_ptr + offs_m_glob[:, None].to(tl.int64) * stride_ym + offs_n[None, :].to(tl.int64) * stride_yn
        tl.store(y_ptrs, acc.to(X_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


class _InklingTritonAttn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding: bool, window: int, rel_ext: int):
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        sinks_f = sinks.float().contiguous()
        rel_logits = F.linear(rel_states.to(q.dtype), rel_proj_w.to(q.dtype)).contiguous()

        N, H, HD = q.shape
        KV = k.shape[1]
        gqa_groups = H // KV
        sm_scale = HD ** -0.5

        out = torch.empty_like(q)
        lse = torch.empty((N, H), dtype=torch.float32, device=q.device)
        BLOCK_M, BLOCK_N = 64, 64
        grid = (triton.cdiv(N, BLOCK_M), H)
        _inkling_attn_fwd_kernel[grid](
            q, k, v, rel_logits, sinks_f,
            doc_start,
            out, lse,
            q.stride(0), q.stride(1),
            k.stride(0), k.stride(1),
            rel_logits.stride(0), rel_logits.stride(1),
            sinks_f.stride(0),
            N,
            sm_scale,
            H=H, GQA_GROUPS=gqa_groups, HD=HD,
            REL_EXTENT=rel_ext, WINDOW=window, IS_SLIDING=is_sliding,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            num_warps=4, num_stages=2,
        )
        del rel_logits
        ctx.save_for_backward(q, k, v, rel_states, rel_proj_w, sinks_f, out, lse, doc_start, doc_end)
        ctx.is_sliding = is_sliding
        ctx.window = window
        ctx.rel_ext = rel_ext
        return out

    @staticmethod
    def backward(ctx, dout):
        q, k, v, rel_states, rel_proj_w, sinks_f, out, lse, doc_start, doc_end = ctx.saved_tensors
        N, H, HD = q.shape
        KV = k.shape[1]
        gqa_groups = H // KV
        sm_scale = HD ** -0.5
        do = dout.to(q.dtype).contiguous()

        delta = (do.float() * out.float()).sum(dim=-1).contiguous()
        dsinks = (-torch.exp(sinks_f - lse) * delta).to(sinks_f.dtype)

        rel_logits = F.linear(rel_states.to(q.dtype), rel_proj_w.to(q.dtype)).contiguous()
        d_rel_logits = torch.zeros((N, H, ctx.rel_ext), dtype=torch.float32, device=q.device)
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)

        BLOCK_M, BLOCK_N = 64, 64
        _inkling_attn_bwd_dq_drel_kernel[(triton.cdiv(N, BLOCK_M), H)](
            q, k, v, rel_logits, do, lse, delta,
            doc_start,
            dq, d_rel_logits,
            q.stride(0), q.stride(1),
            k.stride(0), k.stride(1),
            rel_logits.stride(0), rel_logits.stride(1),
            lse.stride(0),
            N,
            sm_scale,
            GQA_GROUPS=gqa_groups, HD=HD,
            REL_EXTENT=ctx.rel_ext, WINDOW=ctx.window, IS_SLIDING=ctx.is_sliding,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            num_warps=4, num_stages=2,
        )
        _inkling_attn_bwd_dkv_kernel[(triton.cdiv(N, BLOCK_N), KV)](
            q, k, v, rel_logits, do, lse, delta,
            doc_end,
            dk, dv,
            q.stride(0), q.stride(1),
            k.stride(0), k.stride(1),
            rel_logits.stride(0), rel_logits.stride(1),
            lse.stride(0),
            N,
            sm_scale,
            GQA_GROUPS=gqa_groups, HD=HD,
            REL_EXTENT=ctx.rel_ext, WINDOW=ctx.window, IS_SLIDING=ctx.is_sliding,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            num_warps=4, num_stages=2,
        )
        del rel_logits
        d_rel_bf16 = d_rel_logits.to(q.dtype)
        d_rel_states = torch.matmul(d_rel_bf16, rel_proj_w.to(q.dtype)).to(rel_states.dtype)
        d_rel_proj_w = torch.mm(
            d_rel_bf16.reshape(N * H, ctx.rel_ext).t(),
            rel_states.to(q.dtype).reshape(N * H, rel_states.shape[-1]),
        ).to(rel_proj_w.dtype)
        del d_rel_logits, d_rel_bf16
        return dq, dk, dv, d_rel_states, d_rel_proj_w, dsinks, None, None, None, None, None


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


# --------------------------------------------------------------------------- Grouped GEMM Helpers (SM90 Train & Eval)
class _EnsureContig(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x if x.is_contiguous() else x.contiguous()

    @staticmethod
    def backward(ctx, g):
        return g if g.is_contiguous() else g.contiguous()


def grouped_mm_bf16(x_sorted: torch.Tensor, w_oi: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    """Differentiable Hopper SM90 / CPU `F.grouped_mm` (`x_sorted [M, K_in]`, `w_oi [E, N_out, K_in]`, `offs [E] int32`)."""
    if x_sorted.shape[0] == 0:
        return x_sorted.new_empty((0, w_oi.shape[1]))
    return _EnsureContig.apply(
        F.grouped_mm(_EnsureContig.apply(x_sorted), w_oi.transpose(-2, -1), offs=offs)
    )


def fixed_tile_grouped_mm_cpu_eval(x_sorted: torch.Tensor, w_oi: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    """Prefix-invariant fixed 64-row tile grouped GEMM for CPU `eval()` (`causal_max_diff == 0.0`)."""
    M_tot, K_in = x_sorted.shape
    E, N_out, _ = w_oi.shape
    if M_tot == 0:
        return x_sorted.new_empty((0, N_out))
    y = torch.empty((M_tot, N_out), dtype=x_sorted.dtype, device=x_sorted.device)
    prev = 0
    offs_list = offs.tolist()
    for e in range(E):
        end = offs_list[e]
        cnt = end - prev
        if cnt > 0:
            w_e = w_oi[e]
            for t0 in range(0, cnt, 64):
                t1 = min(cnt, t0 + 64)
                chunk = x_sorted[prev + t0 : prev + t1]
                if chunk.shape[0] < 64:
                    pad = torch.zeros((64 - chunk.shape[0], K_in), dtype=chunk.dtype, device=chunk.device)
                    out64 = F.linear(torch.cat([chunk, pad], dim=0), w_e)
                    y[prev + t0 : prev + t1] = out64[: chunk.shape[0]]
                else:
                    y[prev + t0 : prev + t1] = F.linear(chunk, w_e)
        prev = end
    return y


def triton_grouped_mm_eval(
    x_sorted: torch.Tensor,
    w_oi: torch.Tensor,
    starts: torch.Tensor,
    counts: torch.Tensor,
) -> torch.Tensor:
    """Prefix-invariant fixed-tile Triton grouped GEMM for CUDA `eval()` (`causal_max_diff == 0.0`)."""
    M, K_in = x_sorted.shape
    E, N_out, _ = w_oi.shape
    if M == 0:
        return x_sorted.new_empty((0, N_out))
    x_c = x_sorted.contiguous()
    w_c = w_oi.contiguous()
    y = torch.empty((M, N_out), dtype=x_c.dtype, device=x_c.device)
    BLOCK_M, BLOCK_N, BLOCK_K = 64, 64, 64
    max_tiles = (M // BLOCK_M) + E
    grid = (max_tiles, triton.cdiv(N_out, BLOCK_N))
    _moe_grouped_mm_eval_kernel[grid](
        x_c, w_c, y, starts, counts,
        x_c.stride(0), x_c.stride(1),
        w_c.stride(0), w_c.stride(1), w_c.stride(2),
        y.stride(0), y.stride(1),
        N_OUT=N_out, K_IN=K_in, E=E,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        num_warps=4, num_stages=3,
    )
    return y


# ---------------------------------------------------------------------------- Block AttnRes & Cross-Pass Message Gate
def _block_attn_res_impl(normed_blocks: list[torch.Tensor], partial: torch.Tensor, query: torch.Tensor, eps: float):
    p_norm = unweighted_rms_norm_f32(partial, eps)
    D = p_norm.shape[-1]
    scale = D ** -0.5
    states = [*normed_blocks, p_norm]
    if query.ndim == 1:
        qf = query.float() * scale
        scores = torch.stack([(s.float() * qf).sum(dim=-1) for s in states], dim=-1)
        probs = F.softmax(scores, dim=-1)
        out = probs[:, 0:1] * states[0].float()
        for k in range(1, len(states)):
            out = out + probs[:, k:k + 1] * states[k].float()
        return out
    q2 = query.squeeze(1).float() * scale
    scores = torch.stack([F.linear(s.float(), q2) for s in states], dim=-1)
    probs = F.softmax(scores, dim=-1)
    out = probs[:, :, 0:1] * states[0].float().unsqueeze(1)
    for k in range(1, len(states)):
        out = out + probs[:, :, k:k + 1] * states[k].float().unsqueeze(1)
    return out.unbind(1)


def message_attn_res_all(prev_normed_blocks: list[torch.Tensor], prev_hidden: torch.Tensor, queries: torch.Tensor, eps: float):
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
    fg = torch.tanh(F.linear(g.to(torch.bfloat16), w_forget.to(torch.bfloat16)).float())
    mg = torch.tanh(F.linear(g.to(torch.bfloat16), w_msg.to(torch.bfloat16)).float())
    return (1.0 - fg) * hf + mg * mf


_BLOCK_AR = _block_attn_res_impl
_MSG_GATE = _msg_gate_fn


class MessageGate(nn.Module):
    def __init__(self, hidden: int, gate_rank: int, eps: float):
        super().__init__()
        self.eps = eps
        self.down_proj = nn.Linear(2 * hidden, gate_rank, bias=False, dtype=torch.bfloat16)
        self.forget_gate_proj = nn.Linear(gate_rank, hidden, bias=False, dtype=torch.bfloat16)
        self.message_gate_proj = nn.Linear(gate_rank, hidden, bias=False, dtype=torch.bfloat16)

    def forward(self, h: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        return _MSG_GATE(
            h, m, self.down_proj.weight, self.forget_gate_proj.weight, self.message_gate_proj.weight, self.eps
        )


# ------------------------------------------------------------------------------------------ Block pre/post & Decoder
def _sliding_attn_pre(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    wq: torch.Tensor,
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
):
    N = q_in.shape[0]
    q_raw = F.linear(q_in, wq.to(q_in.dtype)).view(N, H, hd)
    q = scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip)

    k_raw = F.linear(k_in, wk.to(k_in.dtype))
    k_conv = static_sconv(k_raw, k_sconv_w, same1, same2, same3).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(v_in.dtype))
    v_conv = static_sconv(v_raw, v_sconv_w, same1, same2, same3).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(q_in.dtype)

    sinks = F.linear(q_in, wsink.to(q_in.dtype)).float()
    rel_raw = F.linear(q_in, wrel.to(q_in.dtype)).view(N, H, d_rel)
    rel_states = scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip)
    return q, k, v, rel_states, sinks


def _full_attn_pre(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    wq: torch.Tensor,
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
):
    N = q_in.shape[0]
    ls = log_scale[:, None, None]
    q_raw = F.linear(q_in, wq.to(q_in.dtype)).view(N, H, hd)
    q = (scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip).float() * ls).to(q_in.dtype)

    k_raw = F.linear(k_in, wk.to(k_in.dtype))
    k_conv = dynamic_sconv(k_raw, k_in, k_static_w, k_wproj, same1, same2, same3, KV).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(v_in.dtype))
    v_conv = dynamic_sconv(v_raw, v_in, v_static_w, v_wproj, same1, same2, same3, KV).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(q_in.dtype)

    sinks = F.linear(q_in, wsink.to(q_in.dtype)).float()
    rel_raw = F.linear(q_in, wrel.to(q_in.dtype)).view(N, H, d_rel)
    rel_states = (scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip).float() * ls).to(q_in.dtype)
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
):
    N = q_in.shape[0]
    gate = torch.sigmoid(F.linear(q_in, wo_gate.to(q_in.dtype)).float())
    gated = (attn_out.reshape(N, -1).float() * gate).to(q_in.dtype)
    proj = F.linear(gated, wo.to(q_in.dtype))
    return static_sconv(proj, pa_sconv_w, same1, same2, same3).float()


def _dense_mlp_and_sconv(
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
):
    h = rms_norm_f32(mlp_in_f32, ln_w, eps).to(torch.bfloat16)
    gate = F.linear(h, wg.to(torch.bfloat16)).float()
    up = F.linear(h, wu.to(torch.bfloat16)).float()
    act = (softcap(gate, gate_cap) * torch.sigmoid(gate) * softcap(up, up_cap)).to(torch.bfloat16)
    out = F.linear(act, wd.to(torch.bfloat16))
    return static_sconv(out, pm_sconv_w, same1, same2, same3).float()


def _shared_branch_fn(
    h_bf16: torch.Tensor,
    wg_sh: torch.Tensor,
    wu_sh: torch.Tensor,
    wd_sh: torch.Tensor,
    gate_cap: float,
    up_cap: float,
) -> torch.Tensor:
    gate = F.linear(h_bf16, wg_sh.to(h_bf16.dtype)).float()
    up = F.linear(h_bf16, wu_sh.to(h_bf16.dtype)).float()
    act = (softcap(gate, gate_cap) * torch.sigmoid(gate) * softcap(up, up_cap)).to(h_bf16.dtype)
    return F.linear(act, wd_sh.to(h_bf16.dtype))


def _swiglu_softcap_act(gu_sorted: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
    gate_e, up_e = gu_sorted.chunk(2, dim=-1)
    gf, uf = gate_e.float(), up_e.float()
    return (softcap(gf, gate_cap) * torch.sigmoid(gf) * softcap(uf, up_cap)).to(gu_sorted.dtype)


_SLIDE_PRE = _sliding_attn_pre
_FULL_PRE = _full_attn_pre
_ATTN_POST = _attn_out_and_sconv
_DENSE_MLP_POST = _dense_mlp_and_sconv
_SHARED_BRANCH = _shared_branch_fn
_SWIGLU_ACT = _swiglu_softcap_act


def compile_blocks(**kw):
    """Compile fixed-shape projection, norm, short-conv, and Softcapped-SwiGLU stages."""
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _DENSE_MLP_POST, _MSG_GATE, _SHARED_BRANCH, _SWIGLU_ACT
    _SLIDE_PRE = torch.compile(_sliding_attn_pre, **kw)
    _FULL_PRE = torch.compile(_full_attn_pre, **kw)
    _ATTN_POST = torch.compile(_attn_out_and_sconv, **kw)
    _DENSE_MLP_POST = torch.compile(_dense_mlp_and_sconv, **kw)
    _MSG_GATE = torch.compile(_msg_gate_fn, **kw)
    _SHARED_BRANCH = torch.compile(_shared_branch_fn, **kw)
    _SWIGLU_ACT = torch.compile(_swiglu_softcap_act, **kw)


def uncompile_blocks():
    """Restore eager Python functions (zero Dynamo recompiles for variable-depth/tail-length post-train eval)."""
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _DENSE_MLP_POST, _MSG_GATE, _SHARED_BRANCH, _SWIGLU_ACT
    _SLIDE_PRE = _sliding_attn_pre
    _FULL_PRE = _full_attn_pre
    _ATTN_POST = _attn_out_and_sconv
    _DENSE_MLP_POST = _dense_mlp_and_sconv
    _MSG_GATE = _msg_gate_fn
    _SHARED_BRANCH = _shared_branch_fn
    _SWIGLU_ACT = _swiglu_softcap_act


class Block(nn.Module):
    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        D, H, KV, hd, I = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"], c["inter"]
        d_rel, rel_ext, sconv = c["d_rel"], c["rel_extent"], c["sconv_kernel_size"]
        self.layer_idx = layer_idx
        self.is_sliding = ((layer_idx + 1) % 6 != 0)
        self.is_loop_layer = (c["loop_start"] <= layer_idx < c["loop_end"])
        self.is_block_boundary = (layer_idx % c["n_layers_per_attn_res_block"] == 0)
        self.H, self.KV, self.hd, self.d_rel = H, KV, hd, d_rel
        self.D = D
        self.window = c["sliding_window_size"]
        self.rel_ext = rel_ext
        self.qk_clip = c["qk_l2_clip_threshold"]
        self.rel_clip = c["rel_l2_clip_threshold"]
        self.gate_cap = c["mlp_gate_softcap"]
        self.up_cap = c["mlp_up_softcap"]
        self.eps = c["eps"]

        # Block Attention Residual queries (1-D or 3-D FP32 -> AdamW)
        if layer_idx > 0:
            if self.is_sliding:
                self.attn_res_query = nn.Parameter(torch.zeros(D, dtype=torch.float32))
            else:
                self.attn_res_query = nn.Parameter(torch.zeros(3, 1, D, dtype=torch.float32))
        else:
            self.register_parameter("attn_res_query", None)
        self.mlp_res_query = nn.Parameter(torch.zeros(D, dtype=torch.float32))

        # Pre-attention & pre-MLP RMSNorm weights (1-D FP32 -> AdamW)
        if self.is_sliding:
            self.input_layernorm = nn.Parameter(torch.ones(D, dtype=torch.float32))
        else:
            self.q_input_layernorm = nn.Parameter(torch.ones(D, dtype=torch.float32))
            self.k_input_layernorm = nn.Parameter(torch.ones(D, dtype=torch.float32))
            self.v_input_layernorm = nn.Parameter(torch.ones(D, dtype=torch.float32))
        self.post_attention_layernorm = nn.Parameter(torch.ones(D, dtype=torch.float32))

        # Attention projections (2-D BF16 -> ZeRO-1 PE-NorMuonH) & 4-tap causal convolutions (3-D FP32 -> AdamW)
        self.q_proj = nn.Linear(D, H * hd, bias=False, dtype=torch.bfloat16)
        self.q_scale = nn.Parameter(torch.ones(H * hd, dtype=torch.float32))
        self.k_proj = nn.Linear(D, KV * hd, bias=False, dtype=torch.bfloat16)
        self.v_proj = nn.Linear(D, KV * hd, bias=False, dtype=torch.bfloat16)
        if self.is_sliding:
            self.k_sconv = nn.Parameter(torch.zeros(sconv, 1, KV * hd, dtype=torch.float32))
            self.v_sconv = nn.Parameter(torch.zeros(sconv, 1, KV * hd, dtype=torch.float32))
        else:
            self.k_sconv_static = nn.Parameter(torch.zeros(sconv, 1, KV * hd, dtype=torch.float32))
            self.k_sconv_proj = nn.Linear(D, KV * sconv, bias=False, dtype=torch.bfloat16)
            self.v_sconv_static = nn.Parameter(torch.zeros(sconv, 1, KV * hd, dtype=torch.float32))
            self.v_sconv_proj = nn.Linear(D, KV * sconv, bias=False, dtype=torch.bfloat16)
        self.o_gate_proj = nn.Linear(D, H * hd, bias=False, dtype=torch.bfloat16)
        self.o_proj = nn.Linear(H * hd, D, bias=False, dtype=torch.bfloat16)
        self.sink_proj = nn.Linear(D, H, bias=False, dtype=torch.bfloat16)
        self.rel_linear = nn.Linear(D, H * d_rel, bias=False, dtype=torch.bfloat16)
        self.rel_scale = nn.Parameter(torch.ones(H * d_rel, dtype=torch.float32))
        self.rel_proj = nn.Linear(d_rel, rel_ext, bias=False, dtype=torch.bfloat16)

        self.post_attn_sconv = nn.Parameter(torch.zeros(sconv, 1, D, dtype=torch.float32))
        self.post_mlp_sconv = nn.Parameter(torch.zeros(sconv, 1, D, dtype=torch.float32))

        # FFN: Dense Softcapped-SwiGLU (`moe_experts == 0`) OR Pass-Indexed Shared + Top-K Softcapped-SwiGLU MoE
        self.moe_experts = int(c.get("moe_experts", 0))
        self.moe_top_k = int(c.get("moe_top_k", 2))
        self.moe_shared_inter = int(c.get("moe_shared_inter", 0))
        self.moe_expert_inter = int(c.get("moe_expert_inter", 512))
        self.router_scale = float(c.get("moe_router_scale", 1.5))
        self.router_cap = float(c.get("moe_router_cap", 6.0))
        self.num_visits = int(c["loop_num_passes"]) if self.is_loop_layer else 1

        if self.moe_experts > 0:
            E = self.moe_experts
            I_sh = self.moe_shared_inter
            I_exp = self.moe_expert_inter
            if I_sh > 0:
                self.shared_gate = nn.Linear(D, I_sh, bias=False, dtype=torch.bfloat16)
                self.shared_up = nn.Linear(D, I_sh, bias=False, dtype=torch.bfloat16)
                self.shared_down = nn.Linear(I_sh, D, bias=False, dtype=torch.bfloat16)
            else:
                self.shared_gate = self.shared_up = self.shared_down = None
            # Separate `w_gate_exp` & `w_up_exp` for PolarExpress orthogonality; concatenated in forward for 1 `grouped_mm`
            self.w_gate_exp = nn.Parameter(torch.empty(E, I_exp, D, dtype=torch.bfloat16))
            self.w_up_exp = nn.Parameter(torch.empty(E, I_exp, D, dtype=torch.bfloat16))
            self.w_down_exp = nn.Parameter(torch.empty(E, D, I_exp, dtype=torch.bfloat16))
            self.router_w = nn.Parameter(torch.empty(self.num_visits, E, D, dtype=torch.float32))
            self.register_buffer("router_bias", torch.zeros(self.num_visits, E, dtype=torch.float32), persistent=True)
        else:
            self.gate_proj = nn.Linear(D, I, bias=False, dtype=torch.bfloat16)
            self.up_proj = nn.Linear(D, I, bias=False, dtype=torch.bfloat16)
            self.down_proj = nn.Linear(I, D, bias=False, dtype=torch.bfloat16)

        if self.is_loop_layer:
            self.q_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.k_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.v_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.mlp_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)

    def _moe_mlp_and_sconv(
        self,
        mlp_in_f32: torch.Tensor,
        same1: torch.Tensor,
        same2: torch.Tensor,
        same3: torch.Tensor,
        pass_idx: int,
        moe_counts_list: list | None,
    ) -> torch.Tensor:
        N, D = mlp_in_f32.shape
        E = self.moe_experts
        K = self.moe_top_k
        p_idx = min(int(pass_idx), self.num_visits - 1)

        h_bf16 = rms_norm_f32(mlp_in_f32, self.post_attention_layernorm, self.eps).to(torch.bfloat16)

        # Collapse-proof unit-RMS pass-indexed sigmoid router
        h_unit = unweighted_rms_norm_f32(mlp_in_f32, self.eps)
        rw = F.normalize(self.router_w[p_idx].float(), dim=-1, eps=1e-6)
        r_logits = softcap(F.linear(h_unit, rw) * self.router_scale, self.router_cap)
        scores = torch.sigmoid(r_logits)

        with torch.no_grad():
            sel_scores = scores.detach() + self.router_bias[p_idx]
            _, top_idx = torch.topk(sel_scores, k=K, dim=-1, largest=True, sorted=True)   # [N, K]
            flat_exp = top_idx.reshape(-1)                                                # [M = N * K]
            counts = torch.bincount(flat_exp, minlength=E).to(torch.int32)                # [E]
            offs = counts.cumsum(0).to(torch.int32)                                       # [E]
            perm = torch.argsort(flat_exp, stable=True)                                   # [M], deterministic token order
            M_tot = flat_exp.numel()
            inv_perm = torch.empty_like(perm)
            inv_perm[perm] = torch.arange(M_tot, device=perm.device, dtype=perm.dtype)
            if moe_counts_list is not None:
                moe_counts_list.append((self, p_idx, counts))

        top_w = scores.gather(1, top_idx)
        top_w = top_w / (top_w.sum(dim=-1, keepdim=True) + 1e-6)                          # [N, K], FP32

        x_sorted = h_bf16.index_select(0, perm // K)                                      # [M, D]
        w_gu_exp = torch.cat([self.w_gate_exp, self.w_up_exp], dim=1)                     # [E, 2*I_exp, D]

        use_eval_triton = (not self.training) and _HAS_TRITON and x_sorted.is_cuda
        if use_eval_triton:
            starts = F.pad(offs[:-1], (1, 0), value=0)
            gu_sorted = triton_grouped_mm_eval(x_sorted, w_gu_exp, starts, counts)
            act_sorted = _SWIGLU_ACT(gu_sorted, self.gate_cap, self.up_cap)
            y_sorted = triton_grouped_mm_eval(act_sorted, self.w_down_exp, starts, counts)
        elif not self.training:
            gu_sorted = fixed_tile_grouped_mm_cpu_eval(x_sorted, w_gu_exp, offs)
            act_sorted = _SWIGLU_ACT(gu_sorted, self.gate_cap, self.up_cap)
            y_sorted = fixed_tile_grouped_mm_cpu_eval(act_sorted, self.w_down_exp, offs)
        else:
            gu_sorted = grouped_mm_bf16(x_sorted, w_gu_exp, offs)
            act_sorted = _SWIGLU_ACT(gu_sorted, self.gate_cap, self.up_cap)
            y_sorted = grouped_mm_bf16(act_sorted, self.w_down_exp, offs)

        # Deterministic gather + weighted sum (zero `atomicAdd` non-determinism!)
        y_routed = (y_sorted.index_select(0, inv_perm).view(N, K, D).float() * top_w.unsqueeze(-1)).sum(dim=1)

        if self.shared_gate is not None:
            y_sh = _SHARED_BRANCH(
                h_bf16, self.shared_gate.weight, self.shared_up.weight, self.shared_down.weight,
                self.gate_cap, self.up_cap,
            )
            out_bf16 = (y_sh.float() + y_routed).to(torch.bfloat16)
        else:
            out_bf16 = y_routed.to(torch.bfloat16)

        return static_sconv(out_bf16, self.post_mlp_sconv, same1, same2, same3).float()

    def forward(
        self,
        hidden_states: torch.Tensor,
        normed_blocks: list[torch.Tensor],
        messages,
        meta,
        pass_idx: int = 0,
        moe_counts_list: list | None = None,
    ):
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens = meta
        dtype = hidden_states.dtype
        block_residual = hidden_states

        if self.is_sliding:
            h_in = hidden_states if self.attn_res_query is None else _BLOCK_AR(
                normed_blocks, hidden_states, self.attn_res_query, self.eps
            )
            if messages is None:
                q_in = k_in = v_in = rms_norm_f32(h_in, self.input_layernorm, self.eps).to(dtype)
            else:
                qm, km, vm, _ = messages
                q_in = rms_norm_f32(self.q_msg_gate(h_in, qm), self.input_layernorm, self.eps).to(dtype)
                k_in = rms_norm_f32(self.k_msg_gate(h_in, km), self.input_layernorm, self.eps).to(dtype)
                v_in = rms_norm_f32(self.v_msg_gate(h_in, vm), self.input_layernorm, self.eps).to(dtype)
            q, k, v, rel_states, sinks = _SLIDE_PRE(
                q_in, k_in, v_in,
                self.q_proj.weight, self.q_scale,
                self.k_proj.weight, self.k_sconv,
                self.v_proj.weight, self.v_sconv,
                self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                same1, same2, same3,
                self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
            )
        else:
            if self.attn_res_query is None:
                qh = kh = vh = hidden_states
            else:
                qh, kh, vh = _BLOCK_AR(normed_blocks, hidden_states, self.attn_res_query, self.eps)
            if messages is not None:
                qm, km, vm, _ = messages
                qh = self.q_msg_gate(qh, qm)
                kh = self.k_msg_gate(kh, km)
                vh = self.v_msg_gate(vh, vm)
            q_in = rms_norm_f32(qh, self.q_input_layernorm, self.eps).to(dtype)
            k_in = rms_norm_f32(kh, self.k_input_layernorm, self.eps).to(dtype)
            v_in = rms_norm_f32(vh, self.v_input_layernorm, self.eps).to(dtype)
            q, k, v, rel_states, sinks = _FULL_PRE(
                q_in, k_in, v_in,
                self.q_proj.weight, self.q_scale,
                self.k_proj.weight, self.k_sconv_static, self.k_sconv_proj.weight,
                self.v_proj.weight, self.v_sconv_static, self.v_sconv_proj.weight,
                self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                log_scale, same1, same2, same3,
                self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
            )

        if _HAS_TRITON and q.is_cuda:
            attn_out = _InklingTritonAttn.apply(
                q, k, v, rel_states, self.rel_proj.weight, sinks,
                doc_start, doc_end, self.is_sliding, self.window, self.rel_ext,
            )
        else:
            attn_out = inkling_attn_ref(
                q, k, v, rel_states, self.rel_proj.weight, sinks,
                cu_seqlens, self.is_sliding, self.window, self.rel_ext,
            )

        a_f32 = _ATTN_POST(
            attn_out, q_in, self.o_gate_proj.weight, self.o_proj.weight,
            self.post_attn_sconv, same1, same2, same3,
        )
        if self.is_block_boundary:
            normed_br = unweighted_rms_norm_f32(block_residual, self.eps).to(dtype)
            mlp_blocks = [*normed_blocks, normed_br]
            residual = a_f32
        else:
            normed_br = None
            mlp_blocks = normed_blocks
            residual = block_residual.float() + a_f32

        m_in = _BLOCK_AR(mlp_blocks, residual, self.mlp_res_query, self.eps)
        if messages is not None:
            m_in = self.mlp_msg_gate(m_in, messages[3])

        if self.moe_experts > 0:
            m_f32 = self._moe_mlp_and_sconv(m_in, same1, same2, same3, pass_idx, moe_counts_list)
        else:
            m_f32 = _DENSE_MLP_POST(
                m_in, self.post_attention_layernorm,
                self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
                self.post_mlp_sconv, same1, same2, same3, self.gate_cap, self.up_cap, self.eps,
            )
        return (residual + m_f32).to(dtype), normed_br


class Inkling2MoE(nn.Module):
    def __init__(self, c=CONFIG):
        super().__init__()
        self.c = dict(c)
        assert self.c["loop_start"] > 0 and self.c["loop_start"] % self.c["n_layers_per_attn_res_block"] == 0
        assert self.c["loop_end"] % self.c["n_layers_per_attn_res_block"] == 0
        assert self.c["loop_num_passes"] >= 1
        D = self.c["hidden"]
        num_loop = self.c["loop_end"] - self.c["loop_start"]
        self.embed = nn.Embedding(self.c["vocab"], D, dtype=torch.float32)
        self.embed_norm = nn.Parameter(torch.ones(D, dtype=torch.float32))
        self.layers = nn.ModuleList([Block(self.c, i) for i in range(self.c["layers"])])
        self.message_queries = nn.Parameter(torch.zeros(num_loop, 4, D, dtype=torch.float32))
        self.final_input_query = nn.Parameter(torch.zeros(D, dtype=torch.float32))
        self.norm = nn.Parameter(torch.ones(D, dtype=torch.float32))
        self.lm_head = nn.Linear(D, self.c["vocab"], bias=False, dtype=torch.bfloat16)
        self._last_moe_counts = None

    @torch.no_grad()
    def init_weights(self, seed: int):
        dev = self.embed.weight.device
        g = torch.Generator(device=dev).manual_seed(int(seed))

        def tn(shape):
            t = torch.empty(shape, device=dev, dtype=torch.float32)
            return nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g)

        D = self.c["hidden"]
        sconv_std = float(self.c.get("sconv_init_std", 0.02))
        z = tn(self.embed.weight.shape)
        self.embed.weight.copy_(z / D)
        self.lm_head.weight.copy_((z / math.sqrt(D)).to(self.lm_head.weight.dtype))

        self.embed_norm.fill_(1.0)
        self.norm.fill_(1.0)
        self.final_input_query.zero_()
        self.message_queries.zero_()

        for blk in self.layers:
            for m in blk.modules():
                if isinstance(m, nn.Linear):
                    m.weight.copy_((tn(m.weight.shape) / math.sqrt(m.weight.shape[1])).to(m.weight.dtype))
            if blk.moe_experts > 0:
                K = blk.moe_top_k
                I_sh = blk.moe_shared_inter
                I_exp = blk.moe_expert_inter
                if blk.shared_down is not None:
                    sh_std = math.sqrt(0.5 / float(I_sh))
                    exp_std = math.sqrt(0.5 * float(K) / float(I_exp))
                    blk.shared_down.weight.copy_((tn(blk.shared_down.weight.shape) * sh_std).to(blk.shared_down.weight.dtype))
                else:
                    exp_std = math.sqrt(float(K) / float(I_exp))
                blk.w_gate_exp.copy_((tn(blk.w_gate_exp.shape) / math.sqrt(float(D))).to(blk.w_gate_exp.dtype))
                blk.w_up_exp.copy_((tn(blk.w_up_exp.shape) / math.sqrt(float(D))).to(blk.w_up_exp.dtype))
                blk.w_down_exp.copy_((tn(blk.w_down_exp.shape) * exp_std).to(blk.w_down_exp.dtype))
                rw_init = tn(blk.router_w.shape)
                blk.router_w.copy_(F.normalize(rw_init, dim=-1, eps=1e-6))
                blk.router_bias.zero_()
            if blk.attn_res_query is not None:
                blk.attn_res_query.zero_()
            blk.mlp_res_query.zero_()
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

    def reset_parameters(self, seed: int):
        self.init_weights(seed)

    @torch.no_grad()
    def update_router_biases(
        self,
        gamma: float = 0.002,
        max_bias: float = 0.5,
        use_ddp: bool = False,
        return_stats: bool = False,
    ):
        """Aux-loss-free per-visit router bias update (`DeepSeek-V3`, `Wang et al. 2024` arXiv:2408.15664).
        Uses ONE batched `[V_tot, E]` `all_reduce` across all 24 visits, zero host-device syncs on non-log
        steps, and freezes bias updates when `gamma <= 0`.
        """
        recs = self._last_moe_counts
        self._last_moe_counts = None
        if not recs:
            return 1.0, 1.0
        stacked = torch.stack([r[2] for r in recs], dim=0).to(torch.float32)   # [V_tot, E]
        if use_ddp and torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
            torch.distributed.all_reduce(stacked, op=torch.distributed.ReduceOp.SUM)
        if gamma > 0.0:
            avg_all = stacked.mean(dim=-1, keepdim=True)                       # [V_tot, 1]
            valid = (avg_all > 0.0).to(stacked.dtype)
            steps_all = (float(gamma) * torch.sign(avg_all - stacked) * valid).to(recs[0][0].router_bias.dtype)
            for idx_r, (blk, p_idx, _) in enumerate(recs):
                b = blk.router_bias[p_idx]
                b.add_(steps_all[idx_r]).clamp_(-float(max_bias), float(max_bias))
                b.sub_(b.mean())
        if return_stats:
            mean_c = stacked.mean(dim=-1, keepdim=True).clamp(min=1.0)
            rel_load = stacked / mean_c
            return float(rel_load.max().item()), float(rel_load.min().item())
        return 1.0, 1.0

    def param_counts(self):
        total = sum(p.numel() for p in self.parameters())
        emb = self.embed.weight.numel()
        head = self.lm_head.weight.numel()
        non_emb = total - emb - head
        loop_s, loop_e, n_passes = self.c["loop_start"], self.c["loop_end"], self.c["loop_num_passes"]
        D = self.c["hidden"]
        if int(self.c.get("moe_experts", 0)) > 0:
            E = int(self.c["moe_experts"])
            K = int(self.c["moe_top_k"])
            I_exp = int(self.c["moe_expert_inter"])
            inactive_per_layer = max(0, E - K) * 3 * D * I_exp
        else:
            inactive_per_layer = 0
        active_non_emb = non_emb - len(self.layers) * inactive_per_layer
        loop_layer_params = sum(p.numel() for blk in self.layers[loop_s:loop_e] for p in blk.parameters())
        msg_gate_params = sum(
            p.numel()
            for blk in self.layers[loop_s:loop_e]
            for g in (blk.q_msg_gate, blk.k_msg_gate, blk.v_msg_gate, blk.mlp_msg_gate)
            for p in g.parameters()
        )
        logical_stored = (
            (non_emb - msg_gate_params - self.message_queries.numel())
            + max(0, n_passes - 1) * (loop_layer_params + self.message_queries.numel())
        )
        total_visits = loop_s + n_passes * (loop_e - loop_s) + (len(self.layers) - loop_e)
        logical_active = logical_stored - total_visits * inactive_per_layer
        return dict(
            total_params=total,
            embed_params=emb,
            lm_head_params=head,
            non_embed_params=non_emb,
            active_non_embed_params=active_non_emb,
            logical_stored_non_embed=logical_stored,
            logical_active_non_embed=logical_active,
        )

    def hidden(
        self,
        ids: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int = 0,
        num_passes: int | None = None,
        collect_moe_counts: bool = False,
    ) -> torch.Tensor:
        """ids [N] (flattened windows) -> final-normed hidden states [N, D] in bf16."""
        n_passes = self.c["loop_num_passes"] if num_passes is None else int(num_passes)
        eps = self.c["eps"]
        doc_start, doc_end, log_scale, same1, same2, same3 = build_doc_meta(
            cu_seqlens, ids.numel(), self.c["log_scaling_n_floor"], self.c["log_scaling_alpha"]
        )
        meta = (doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens)
        moe_counts_list = [] if (collect_moe_counts and self.training and int(self.c.get("moe_experts", 0)) > 0) else None

        hidden_states = rms_norm(self.embed(ids), self.embed_norm, eps).to(torch.bfloat16)
        normed_blocks: list[torch.Tensor] = []

        loop_start, loop_end = self.c["loop_start"], self.c["loop_end"]

        # Prelude layers (pass_idx = 0)
        for blk in self.layers[:loop_start]:
            new_h, nbr = blk(hidden_states, normed_blocks, None, meta, 0, moe_counts_list)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        pre_loop_hidden = hidden_states
        pre_loop_blocks = list(normed_blocks)
        num_pre_loop_blocks = len(pre_loop_blocks)
        use_ckpt = torch.is_grad_enabled() and bool(self.c.get("checkpoint_loop", False))

        # Pass 0 over looped core layers
        for blk in self.layers[loop_start:loop_end]:
            if use_ckpt:
                new_h, nbr = grad_ckpt(blk, hidden_states, normed_blocks, None, meta, 0, None, use_reentrant=False)
            else:
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta, 0, moe_counts_list)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        # Passes 1..n_passes-1 restart from prelude output and receive cross-pass MessageGate signals
        for p_idx in range(1, n_passes):
            prev_blocks = normed_blocks[num_pre_loop_blocks + 1:]
            prev_hidden = hidden_states
            hidden_states = pre_loop_hidden
            normed_blocks = list(pre_loop_blocks)
            all_msgs = message_attn_res_all(prev_blocks, prev_hidden, self.message_queries, eps)
            for li, blk in enumerate(self.layers[loop_start:loop_end]):
                msgs_i = all_msgs[li].unbind(0)
                if use_ckpt:
                    new_h, nbr = grad_ckpt(blk, hidden_states, normed_blocks, msgs_i, meta, p_idx, None, use_reentrant=False)
                else:
                    new_h, nbr = blk(hidden_states, normed_blocks, msgs_i, meta, p_idx, moe_counts_list)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

        # Coda layers (pass_idx = 0)
        for blk in self.layers[loop_end:]:
            new_h, nbr = blk(hidden_states, normed_blocks, None, meta, 0, moe_counts_list)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        if moe_counts_list is not None:
            self._last_moe_counts = moe_counts_list
        final_h = _BLOCK_AR(normed_blocks, hidden_states, self.final_input_query, eps)
        return rms_norm_f32(final_h, self.norm, eps).to(torch.bfloat16)


Inkling2Mini = Inkling2MoE


# ------------------------------------------------------------------------------------------- Spec 8.2 Scoring Interface
class _M:
    """Stateless strictly-causal Spec 8.2 model object (`sr-53/inkling-score-head@9a2ec7c3` BF16 logits on CUDA)."""

    def __init__(self, model: Inkling2MoE, tok, device: torch.device, context: int, num_passes: int | None = None):
        self.model = model
        self.tok = tok
        self.device = torch.device(device)
        self.bos_id = None
        self.context = int(context)
        self.num_passes = num_passes
        self.eos_id = int(model.c.get("eos_id", EOS_ID))
        self.test_time_adaptation = False
        self._is_copy_tok = isinstance(tok, CopyTikTok)
        self._W_head = model.lm_head.weight.detach().to(device=self.device, dtype=torch.bfloat16).contiguous()

    def eval(self):
        self.model.eval()
        return self

    def tokenize(self, text: str):
        if self._is_copy_tok:
            return self.tok.encode(text)
        return self.tok.encode(text, add_special_tokens=False).ids

    def detokenize(self, ids):
        if self._is_copy_tok:
            return self.tok.decode(ids)
        return self.tok.decode([int(i) for i in ids], skip_special_tokens=False)

    def token_offsets(self, text: str):
        if self._is_copy_tok:
            return self.tok.token_offsets(text)
        return self.tok.encode(text, add_special_tokens=False).offsets

    @torch.no_grad()
    def logits(self, ids: torch.Tensor):
        ids = ids.to(self.device, dtype=torch.long)
        B, T = ids.shape
        assert T <= self.context
        if B * T == 0:
            return torch.empty((B, T, self._W_head.shape[0]), dtype=torch.bfloat16, device=self.device)
        cu, mx = doc_boundaries(ids, eos_id=self.eos_id)
        h = self.model.hidden(ids.reshape(-1), cu, mx, num_passes=self.num_passes, collect_moe_counts=False)
        if self.device.type == "cuda":
            return F.linear(h, self._W_head).view(B, T, -1)
        out = torch.empty((B * T, self._W_head.shape[0]), dtype=torch.float32, device=self.device)
        w_f32 = self._W_head.float()
        for i in range(0, B * T, 4096):
            out[i:i + 4096] = h[i:i + 4096].float() @ w_f32.t()
        return out.view(B, T, -1)


def load(out_dir: str, device):
    """Required 2-arg Spec 8.2 loader (`load(out_dir, device)`)."""
    dev = torch.device(device)
    with open(os.path.join(out_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    mcfg = dict(CONFIG, **cfg["model"])
    eval_passes = mcfg.get("eval_num_passes", None)

    custom_tok_path = os.path.join(out_dir, "custom_tok.json")
    if os.path.isfile(custom_tok_path):
        tok = CopyTikTok.load(custom_tok_path)
    else:
        from tokenizers import Tokenizer
        tok_path = cfg.get("tokenizer_path") or resolve_tokenizer_path(os.path.join(out_dir, "tokenizer.json"))
        tok = Tokenizer.from_file(tok_path)

    model = Inkling2MoE(mcfg).to(dev)
    sd = torch.load(os.path.join(out_dir, "model.pt"), map_location=dev, weights_only=True)
    model.load_state_dict(sd)
    model.eval()
    return _M(model, tok, dev, mcfg["seq_len"], num_passes=eval_passes)
