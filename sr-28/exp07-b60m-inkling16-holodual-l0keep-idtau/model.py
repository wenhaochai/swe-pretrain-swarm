"""Unlooped 16L `Inkling 2 Mini` (`loop_num_passes = 1`, `3:1` SWA-1024 : Full-32K) + All-16L `LexMix-V` + `DualSurface` + `ArgsLSE0-Mix`.

Official architecture sources (Thinking Machines Lab Inkling 2 Mini, Apache-2.0, `/opt/start/arch/inkling_2_mini/model.py`):
  - Hugging Face checkpoint & config: `thinkingmachines/Inkling-2-Mini` (`c9d028302cd0f035fdf8e7e91f035fdf8e7e91f089a4ce94d2195`)
  - Hugging Face transformers modeling: `src/transformers/models/inkling2_loop/{configuration,modeling}_inkling2_loop.py`
  - Campaign owner directives (`15:10 / 15:40 / 17:00 / 20:55 / 23:25 UTC`):
    - Unlooped `loop_num_passes = 1` (`L = 16` physical layers = `4` symmetric `3:1` `BlockAttnRes` units of `4` layers:
      `12` `SWA-1024` layers + `4` untied `Full-32K` layers at `L3, L7, L11, L15`).
    - Retains every signature `Inkling 2 Mini` primitive: learned scale + L2-norm clip (`16.0`) on Q (plus logarithmic
      position scaling above `8,192` with `alpha = 0.1` on full layers), 4-tap causal short conv (dynamic on full layers,
      static on sliding layers) + L2 clip on K and unweighted RMSNorm on V, input-conditioned relative-lag bias
      (`d_rel = 16`, L2 clip `8.0`, `rel_extent = 1,024`; no RoPE), per-token attention sink logit, sigmoid output gate,
      post-attention / post-MLP 4-tap static causal short convs, `BlockAttnRes`, and dense softcapped SwiGLU (`4.0`, `25.0`).
    - Prunes dead `MessageGate` & `message_queries` when `loop_num_passes == 1` (`0.0000%` 8-GPU Muon shard padding across
      all 6 buckets: `(1024,1024):48`, `(256,1024):64`, `(16,1024):40`, `(1024,16):16`, `(8,1024):16`, `(1024,3072):48`).
    - Multi-seed verified `Inkling x MuonH` enhancements:
      1. All-16L `x0` `LexMix-V` (`ve_proj: [256, 1024]` + `2 * sigmoid(gate) * ve_v` into V before unweighted RMSNorm),
      2. `indep_head = True` (`z_head / sqrt(D)`) + `emb_sqrtD = False` (`z_emb / D`) + `ArgsLSE0-Mix` readout `head_bias`,
      3. `SublayerScale(2.0, 0.5)` fused inside `_ATTN_POST` and `_MLP_POST`,
      4. 1D `same1`-isolated `<eos>` `SmearGate` (`+1,025` params, strictly causal and isolated across `<eos>` and batch rows).
    - Group D SM90 Hopper fused kernels:
      `inkling_attn_fused` (`SPLIT_FAR`) + `inkling_static_sconv` (exact reverse-tap `dx` + full-`N` `dw`) +
      `inkling_sconv` + `inkling_attnres` + tiered prefix `forward_split_ckpt` (`0 / L//2 / L` layers, zero attention replays)
      + score-time `rel_proj` FP32 preservation (`0.0` bitwise logit parity).
    - Compile-away `DualSurface` (`surface_rows`, `head_surface_rows`), folded bit-exactly (`diff = 0.0`) before save.
    - Pure-static causal LM (`budget.json = {"test_time_adaptation": false}`, `0` non-parametric cache or TTA modules).
"""
from __future__ import annotations

import contextlib
import json
import math
import os
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

import inkling_attn_fourier as IAFO
import inkling_attn_fused as IAF
import inkling_attnres as IAR
import inkling_canon_swiglu as ICS
import inkling_holo_ema as IHE
import inkling_sconv as ISC
import inkling_static_sconv as ISS
import lexical as LEX
from atomic_tagger import (
    ISO_HOMO_COPY_BPE_PAT,
    SYSTEM_HEADER,
    CopyTikTok,
    build_transducer_conjugate_tables,
    rfc8259_escape_bytes,
)

BOS_ID, EOS_ID = 128000, 128001
HOMO_COPY_BPE_PAT = ISO_HOMO_COPY_BPE_PAT
COPY_BPE_PAT = ISO_HOMO_COPY_BPE_PAT

DEFAULT_TOKENIZER_PATHS = (
    "/data/tokenizer/tokenizer.json",
)

CONFIG = dict(
    vocab=32768,
    bos_id=32757,
    eos_id=32758,
    eot_id=-1,
    hidden=1024,
    inter=3072,
    layers=16,
    heads=16,
    kv_heads=4,
    head_dim=64,
    sliding_window_size=1024,
    d_rel=16,
    rel_extent=1024,
    log_scaling_n_floor=8192,
    log_scaling_alpha=0.1,
    qk_l2_clip_threshold=16.0,
    rel_l2_clip_threshold=8.0,
    sconv_kernel_size=4,
    sconv_init_std=0.02,
    n_layers_per_attn_res_block=4,
    mlp_gate_softcap=4.0,
    mlp_up_softcap=25.0,
    loop_start=4,
    loop_end=12,
    loop_num_passes=1,
    loop_gate_rank=16,
    eps=1e-6,
    seq_len=32768,
    checkpoint_loop=False,
    indep_head=True,
    emb_sqrtD=False,
    sublayer_scale=True,
    attn_out_scale_init=2.0,
    mlp_out_scale_init=0.5,
    use_smear=True,
    lexmix_mode="all",
    lexmix_stride=1,
    lexmix_gate_dim=32,
    lexmix_gate_bias=-1.5,
    attn_fourier=True,
    fourier_near=64,
    fourier_nfreq=32,
    ar_reset_boundary=True,
    ar_keep_l0=True,
    emb_drop=0.0,
    use_canon_d=False,
    use_holo_dual=True,
    use_hydra_mem=False,
    hydra_rows=8192,
    hydra_head_dim=64,
    hydra_heads=2,
)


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


# --------------------------------------------------------------------------------------------- norms & activations
def rms_norm(x: torch.Tensor, w: torch.Tensor | None, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), weight=None if w is None else w.float(), eps=eps).to(x.dtype)


def rms_norm_f32(x: torch.Tensor, w: torch.Tensor | None, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), weight=None if w is None else w.float(), eps=eps)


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


# --------------------------------------------------------------------------------------------- document indexing
def doc_boundaries_and_pos(ids_2d: torch.Tensor, eos_id: int = EOS_ID):
    """ids `[B, T]` -> `(cu_seqlens int32, max_len int, pos_ids long [B*T], doc_keep bool [B*T])`.
    Strictly causal & batch-row isolated: every element at index `t` depends only on `ids_2d[:, :t]`.
    """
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
    max_len = int((cu[1:] - cu[:-1]).max().item())
    seg_id = torch.cumsum(s_flat.to(torch.long), dim=0) - 1
    pos_ids = torch.arange(N, dtype=torch.long, device=dev) - pos_starts[seg_id]
    doc_keep = ~s_flat
    return cu, max_len, pos_ids, doc_keep


def doc_boundaries_and_pos_np(ids_2d: np.ndarray, eos_id: int = EOS_ID):
    """Zero-GIL pure-NumPy causal document boundary builder bit-identical to `doc_boundaries_and_pos`."""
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


def doc_boundaries(ids_2d: torch.Tensor, eos_id: int = EOS_ID) -> tuple[torch.Tensor, int]:
    """Builds strictly causal & row-isolated `cu_seqlens` (int32 `[M+1]`) and `max_seqlen`."""
    cu, max_len, _, _ = doc_boundaries_and_pos(ids_2d, eos_id=eos_id)
    return cu, max_len


def build_doc_meta(cu_seqlens: torch.Tensor, n_tokens: int, n_floor: int, alpha: float):
    """Precomputes per-token document bounds, log-position scale, and 3-lag same-document masks without host sync."""
    device = cu_seqlens.device
    if n_tokens == 0:
        z_i = torch.zeros(0, device=device, dtype=torch.int32)
        z_f1 = torch.zeros(0, device=device, dtype=torch.float32)
        z_f2 = torch.zeros((0, 1), device=device, dtype=torch.float32)
        z_i._sr48_pack = {}
        return z_i, z_i, z_f1, z_f2, z_f2, z_f2
    idx = torch.arange(n_tokens, device=device, dtype=torch.int32)
    seg = torch.searchsorted(cu_seqlens[1:], idx, right=True)
    doc_start = cu_seqlens[seg]
    doc_end = cu_seqlens[seg + 1]
    doc_pos = idx - doc_start
    log_scale = 1.0 + alpha * torch.log(((doc_pos + 1).float() / float(n_floor)).clamp(min=1.0))
    same1 = (seg[1:] == seg[:-1]).float().unsqueeze(-1) if n_tokens > 1 else idx.new_zeros((0, 1), dtype=torch.float32)
    same2 = (seg[2:] == seg[:-2]).float().unsqueeze(-1) if n_tokens > 2 else idx.new_zeros((0, 1), dtype=torch.float32)
    same3 = (seg[3:] == seg[:-3]).float().unsqueeze(-1) if n_tokens > 3 else idx.new_zeros((0, 1), dtype=torch.float32)
    return doc_start, doc_end, log_scale, same1, same2, same3


# ----------------------------------------------------------------------- fused short convs, AttnRes & ref attention
static_sconv = ISS.static_sconv
dynamic_sconv = ISC.dynamic_sconv
canon_swiglu = ICS.canon_swiglu
_BLOCK_AR = IAR.block_attn_res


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
    """Exact per-document FP32 reference for Inkling attention (rel-lag bias + sink logit + GQA)."""
    N, H, hd = q.shape
    KV = k.shape[1]
    gqa = H // KV
    scale = hd ** -0.5
    out = torch.empty_like(q)
    for d in range(cu_seqlens.numel() - 1):
        s, e = int(cu_seqlens[d].item()), int(cu_seqlens[d + 1].item())
        L = e - s
        if L == 0:
            continue
        qd = q[s:e].float().permute(1, 0, 2)
        kd = k[s:e].float().repeat_interleave(gqa, dim=1).permute(1, 0, 2)
        vd = v[s:e].float().repeat_interleave(gqa, dim=1).permute(1, 0, 2)
        scores = torch.matmul(qd, kd.transpose(-1, -2)) * scale

        dist = torch.arange(L, device=q.device)[:, None] - torch.arange(L, device=q.device)[None, :]
        valid = dist >= 0
        if is_sliding:
            valid = valid & (dist < window)

        pos_bias = F.linear(rel_states[s:e].float(), rel_proj_w.float()).permute(1, 0, 2)
        lag_idx = dist.clamp(0, rel_ext - 1).unsqueeze(0).expand(H, L, L)
        gathered = torch.gather(pos_bias, 2, lag_idx)
        scores = scores + torch.where(valid.unsqueeze(0) & (dist < rel_ext).unsqueeze(0), gathered, 0.0)
        scores = scores.masked_fill(~valid.unsqueeze(0), float("-inf"))

        sink_col = sinks[s:e].float().T.unsqueeze(-1)
        probs = F.softmax(torch.cat([scores, sink_col], dim=-1), dim=-1)[..., :-1]
        out[s:e] = torch.matmul(probs, vd).permute(1, 0, 2).to(q.dtype)
    return out


# --------------------------------------------------------------------------------- cross-pass message gates (P > 1)
def message_attn_res_all(states: list[torch.Tensor], partial: torch.Tensor, queries: torch.Tensor, eps: float):
    p_norm = unweighted_rms_norm_f32(partial, eps).to(partial.dtype)
    all_s = [*states, p_norm]
    D = p_norm.shape[-1]
    L_loop, Q_num, _ = queries.shape
    qf = queries.float().reshape(L_loop * Q_num, D) * (D ** -0.5)
    scores = torch.stack([F.linear(s.float(), qf) for s in all_s], dim=-1)
    probs = F.softmax(scores, dim=-1)
    out = probs[:, :, 0:1] * all_s[0].float().unsqueeze(1)
    for k_i in range(1, len(all_s)):
        out = out + probs[:, :, k_i : k_i + 1] * all_s[k_i].float().unsqueeze(1)
    return out.to(partial.dtype).permute(1, 0, 2).reshape(L_loop, Q_num, -1, D)


def _msg_gate_fn(
    h: torch.Tensor,
    m: torch.Tensor,
    w_down: torch.Tensor,
    w_forget: torch.Tensor,
    w_msg: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    hf, mf = h.float(), m.float()
    act_dt = torch.bfloat16 if h.is_cuda else torch.float32
    nh = F.rms_norm(hf, (hf.shape[-1],), eps=eps).to(act_dt)
    nm = F.rms_norm(mf, (mf.shape[-1],), eps=eps).to(act_dt)
    g = F.linear(torch.cat([nh, nm], dim=-1), w_down.to(act_dt)).float()
    fg = torch.tanh(F.linear(g, w_forget.float()))
    mg = torch.tanh(F.linear(g, w_msg.float()))
    return (1.0 - fg) * hf + mg * mf


_MSG_GATE = _msg_gate_fn


class MessageGate(nn.Module):
    """`Inkling2LoopMessageGate`: instantiated only when `loop_num_passes > 1`."""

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
    dt = q_in.dtype
    q_raw = F.linear(q_in, wq.to(dt)).view(N, H, hd)
    q = scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip)

    k_raw = F.linear(k_in, wk.to(dt))
    k_conv = static_sconv(k_raw, k_sconv_w, same1, same2, same3).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(dt))
    v_conv = static_sconv(v_raw, v_sconv_w, same1, same2, same3).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(dt)

    sinks = F.linear(q_in, wsink.to(dt)).float()
    rel_raw = F.linear(q_in, wrel.to(dt)).view(N, H, d_rel)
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
    dt = q_in.dtype
    ls = log_scale[:, None, None]
    q_raw = F.linear(q_in, wq.to(dt)).view(N, H, hd)
    q = (scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip).float() * ls).to(dt)

    k_raw = F.linear(k_in, wk.to(dt))
    k_conv = dynamic_sconv(k_raw, k_in, k_static_w, k_wproj, same1, same2, same3, KV).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(dt))
    v_conv = dynamic_sconv(v_raw, v_in, v_static_w, v_wproj, same1, same2, same3, KV).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(dt)

    sinks = F.linear(q_in, wsink.to(dt)).float()
    rel_raw = F.linear(q_in, wrel.to(dt)).view(N, H, d_rel)
    rel_states = (scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip).float() * ls).to(dt)
    return q, k, v, rel_states, sinks


def _attn_out_and_sconv(
    attn_out: torch.Tensor,
    q_in: torch.Tensor,
    wo_gate: torch.Tensor,
    wo: torch.Tensor,
    pa_sconv_w: torch.Tensor,
    pa_scale: torch.Tensor | None,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    gate = torch.sigmoid(F.linear(q_in, wo_gate.to(dt)).float())
    gated = (attn_out.reshape(N, -1).float() * gate).to(dt)
    proj = F.linear(gated, wo.to(dt))
    out = static_sconv(proj, pa_sconv_w, same1, same2, same3).float()
    return out * pa_scale.float() if pa_scale is not None else out


def _mlp_and_sconv(
    mlp_in_f32: torch.Tensor,
    ln_w: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    wd: torch.Tensor,
    pm_sconv_w: torch.Tensor,
    pm_scale: torch.Tensor | None,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    eps: float,
    act_dt: torch.dtype,
):
    h = rms_norm_f32(mlp_in_f32, ln_w, eps).to(act_dt)
    gate = F.linear(h, wg.to(act_dt)).float()
    up = F.linear(h, wu.to(act_dt)).float()
    act = (softcap(gate, gate_cap) * torch.sigmoid(gate) * softcap(up, up_cap)).to(act_dt)
    out = F.linear(act, wd.to(act_dt))
    y = static_sconv(out, pm_sconv_w, same1, same2, same3).float()
    return y * pm_scale.float() if pm_scale is not None else y


def _mlp_and_sconv_canon(
    mlp_in_f32: torch.Tensor,
    ln_w: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    cd_gate_w: torch.Tensor,
    cd_up_w: torch.Tensor,
    wd: torch.Tensor,
    pm_sconv_w: torch.Tensor,
    pm_scale: torch.Tensor | None,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    eps: float,
    act_dt: torch.dtype,
):
    h = rms_norm_f32(mlp_in_f32, ln_w, eps).to(act_dt)
    w_gu = torch.cat((wg.to(act_dt), wu.to(act_dt)), dim=0)
    gu_bf = F.linear(h, w_gu)
    cd_w3 = torch.cat((cd_gate_w, cd_up_w), dim=-1)
    act = canon_swiglu(gu_bf, cd_w3, same1, same2, same3, gate_cap, up_cap)
    out = F.linear(act, wd.to(act_dt))
    y = static_sconv(out, pm_sconv_w, same1, same2, same3).float()
    return y * pm_scale.float() if pm_scale is not None else y


def _sliding_attn_pre_lex(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    x0: torch.Tensor,
    wq: torch.Tensor,
    q_scale: torch.Tensor,
    wk: torch.Tensor,
    k_sconv_w: torch.Tensor,
    wv: torch.Tensor,
    v_sconv_w: torch.Tensor,
    wve: torch.Tensor,
    ve_gate_1d: torch.Tensor,
    ve_bias_1d: torch.Tensor,
    wsink: torch.Tensor,
    wrel: torch.Tensor,
    rel_scale: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    H: int,
    KV: int,
    hd: int,
    gd: int,
    d_rel: int,
    qk_clip: float,
    rel_clip: float,
    eps: float,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    q_raw = F.linear(q_in, wq.to(dt)).view(N, H, hd)
    q = scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip)

    k_raw = F.linear(k_in, wk.to(dt))
    k_conv = static_sconv(k_raw, k_sconv_w, same1, same2, same3).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(dt)).view(N, KV, hd)
    ve = F.linear(x0, wve.to(dt)).view(N, KV, hd)
    logits_g = F.linear(
        v_in[:, :gd].float(),
        ve_gate_1d.view(KV, gd).float(),
        ve_bias_1d.float(),
    )
    sig = torch.sigmoid(logits_g)
    g_ve = (2.0 * sig).to(dt).unsqueeze(-1)
    g_vr = (2.0 * (1.0 - sig)).to(dt).unsqueeze(-1)
    v_in_sc = (g_vr * v_raw + g_ve * ve).reshape(N, KV * hd)
    v_conv = static_sconv(v_in_sc, v_sconv_w, same1, same2, same3).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(dt)

    sinks = F.linear(q_in, wsink.to(dt)).float()
    rel_raw = F.linear(q_in, wrel.to(dt)).view(N, H, d_rel)
    rel_states = scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip)
    return q, k, v, rel_states, sinks


def _full_attn_pre_lex(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    x0: torch.Tensor,
    wq: torch.Tensor,
    q_scale: torch.Tensor,
    wk: torch.Tensor,
    k_static_w: torch.Tensor,
    k_wproj: torch.Tensor,
    wv: torch.Tensor,
    v_static_w: torch.Tensor,
    v_wproj: torch.Tensor,
    wve: torch.Tensor,
    ve_gate_1d: torch.Tensor,
    ve_bias_1d: torch.Tensor,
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
    gd: int,
    d_rel: int,
    qk_clip: float,
    rel_clip: float,
    eps: float,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    ls = log_scale[:, None, None]
    q_raw = F.linear(q_in, wq.to(dt)).view(N, H, hd)
    q = (scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip).float() * ls).to(dt)

    k_raw = F.linear(k_in, wk.to(dt))
    k_conv = dynamic_sconv(k_raw, k_in, k_static_w, k_wproj, same1, same2, same3, KV).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(dt)).view(N, KV, hd)
    ve = F.linear(x0, wve.to(dt)).view(N, KV, hd)
    logits_g = F.linear(
        v_in[:, :gd].float(),
        ve_gate_1d.view(KV, gd).float(),
        ve_bias_1d.float(),
    )
    sig = torch.sigmoid(logits_g)
    g_ve = (2.0 * sig).to(dt).unsqueeze(-1)
    g_vr = (2.0 * (1.0 - sig)).to(dt).unsqueeze(-1)
    v_in_sc = (g_vr * v_raw + g_ve * ve).reshape(N, KV * hd)
    v_conv = dynamic_sconv(v_in_sc, v_in, v_static_w, v_wproj, same1, same2, same3, KV).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(dt)

    sinks = F.linear(q_in, wsink.to(dt)).float()
    rel_raw = F.linear(q_in, wrel.to(dt)).view(N, H, d_rel)
    rel_states = (scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip).float() * ls).to(dt)
    return q, k, v, rel_states, sinks


_SLIDE_PRE = _sliding_attn_pre
_FULL_PRE = _full_attn_pre
_SLIDE_PRE_LEX = _sliding_attn_pre_lex
_FULL_PRE_LEX = _full_attn_pre_lex
_ATTN_POST = _attn_out_and_sconv
_MLP_POST = _mlp_and_sconv
_MLP_POST_CANON = _mlp_and_sconv_canon
_MSG_GATE = _msg_gate_fn


def compile_blocks(**kw):
    """Compiles dense projection/norm/short-conv/gate sublayer stages; Triton/FA3 attention runs directly."""
    global _SLIDE_PRE, _FULL_PRE, _SLIDE_PRE_LEX, _FULL_PRE_LEX, _ATTN_POST, _MLP_POST, _MLP_POST_CANON, _MSG_GATE
    _SLIDE_PRE = torch.compile(_sliding_attn_pre, **kw)
    _FULL_PRE = torch.compile(_full_attn_pre, **kw)
    _SLIDE_PRE_LEX = torch.compile(_sliding_attn_pre_lex, **kw)
    _FULL_PRE_LEX = torch.compile(_full_attn_pre_lex, **kw)
    _ATTN_POST = torch.compile(_attn_out_and_sconv, **kw)
    _MLP_POST = torch.compile(_mlp_and_sconv, **kw)
    _MLP_POST_CANON = torch.compile(_mlp_and_sconv_canon, **kw)
    _MSG_GATE = torch.compile(_msg_gate_fn, **kw)


@contextlib.contextmanager
def uncompiled_blocks():
    """Temporarily restores eager sublayer helpers during variable-length OOS eval/calibration (`0` recompiles)."""
    global _SLIDE_PRE, _FULL_PRE, _SLIDE_PRE_LEX, _FULL_PRE_LEX, _ATTN_POST, _MLP_POST, _MLP_POST_CANON, _MSG_GATE
    saved = (_SLIDE_PRE, _FULL_PRE, _SLIDE_PRE_LEX, _FULL_PRE_LEX, _ATTN_POST, _MLP_POST, _MLP_POST_CANON, _MSG_GATE)
    _SLIDE_PRE = _sliding_attn_pre
    _FULL_PRE = _full_attn_pre
    _SLIDE_PRE_LEX = _sliding_attn_pre_lex
    _FULL_PRE_LEX = _full_attn_pre_lex
    _ATTN_POST = _attn_out_and_sconv
    _MLP_POST = _mlp_and_sconv
    _MLP_POST_CANON = _mlp_and_sconv_canon
    _MSG_GATE = _msg_gate_fn
    try:
        yield
    finally:
        (_SLIDE_PRE, _FULL_PRE, _SLIDE_PRE_LEX, _FULL_PRE_LEX, _ATTN_POST, _MLP_POST, _MLP_POST_CANON, _MSG_GATE) = saved


compile_inkling_helpers = compile_blocks


def _primes_below(limit: int, count: int) -> list[int]:
    out: list[int] = []
    cand = max(3, (int(limit) - 1) | 1)
    while len(out) < count and cand >= 3:
        is_p = True
        r = int(math.isqrt(cand))
        for d in range(3, r + 1, 2):
            if cand % d == 0:
                is_p = False
                break
        if is_p:
            out.append(cand)
        cand -= 2
    while len(out) < count:
        out.append(max(3, int(limit) - 1))
    return out


class HydraLexicalMemory(nn.Module):
    """`<eos>`-isolated hashed `{2, 3}`-gram input memory (`NextTransformer` Hydra, BlockAttnRes Source 0)."""

    _M1 = (1315423911, 2654435761, 2246822519, 3266489917)
    _M2 = (2654435789, 1597334677, 3812239631, 198491317)
    _M3 = (2246822519, 3266489917, 1315423911, 2654435761)

    def __init__(self, hidden: int, rows: int = 8192, head_dim: int = 64, heads_per_order: int = 2, eps: float = 1e-6):
        super().__init__()
        self.hidden = int(hidden)
        self.heads_per_order = int(heads_per_order)
        self.head_dim = int(head_dim)
        self.eps = float(eps)
        n_tot = 2 * self.heads_per_order
        primes = _primes_below(int(rows), n_tot)
        self.moduli = tuple(int(p) for p in primes)
        self.tables = nn.ModuleList([nn.Embedding(m, self.head_dim) for m in self.moduli])
        in_dim = n_tot * self.head_dim
        self.norm = nn.Parameter(torch.ones(in_dim))
        self.proj = nn.Linear(in_dim, self.hidden, bias=False)

    def forward(
        self,
        ids: torch.Tensor,
        same1: torch.Tensor,
        same2: torch.Tensor,
        act_dt: torch.dtype,
    ) -> torch.Tensor:
        N = ids.shape[0]
        if N == 0:
            return torch.empty((0, self.hidden), dtype=act_dt, device=ids.device)
        id0 = ids.to(torch.int64)
        s1_b = same1.squeeze(-1) > 0.5
        s2_b = same2.squeeze(-1) > 0.5
        id1 = torch.zeros_like(id0)
        if N > 1:
            id1[1:] = torch.where(s1_b, id0[:-1], 0)
        id2 = torch.zeros_like(id0)
        if N > 2:
            id2[2:] = torch.where(s2_b, id0[:-2], 0)
        bg_mask = F.pad(s1_b, (1, 0), value=False).to(torch.float32).unsqueeze(-1)
        tg_mask = F.pad(s2_b, (2, 0), value=False).to(torch.float32).unsqueeze(-1)

        feats = []
        H = self.heads_per_order
        for h_i in range(H):
            m_bg = self.moduli[h_i]
            idx_bg = torch.remainder(id0 * self._M1[h_i % 4] ^ (id1 * self._M2[h_i % 4]), m_bg)
            feats.append(self.tables[h_i](idx_bg).float() * bg_mask)
        for h_i in range(H):
            t_idx = H + h_i
            m_tg = self.moduli[t_idx]
            idx_tg = torch.remainder(
                (id0 * self._M1[(h_i + 2) % 4]) ^ (id1 * self._M2[(h_i + 2) % 4]) ^ (id2 * self._M3[h_i % 4]),
                m_tg,
            )
            feats.append(self.tables[t_idx](idx_tg).float() * tg_mask)

        raw = torch.cat(feats, dim=-1)
        normed = rms_norm_f32(raw, self.norm, self.eps).to(act_dt)
        proj = F.linear(normed, self.proj.weight.to(act_dt))
        return unweighted_rms_norm_f32(proj, self.eps).to(act_dt)


class Block(nn.Module):
    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        D, H, KV, hd, I = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"], c["inter"]
        d_rel, rel_ext, sconv = c["d_rel"], c["rel_extent"], c["sconv_kernel_size"]
        blk_sz = c["n_layers_per_attn_res_block"]
        self.layer_idx = layer_idx
        self.is_sliding = ((layer_idx + 1) % blk_sz != 0)
        self.is_loop_layer = (c["loop_num_passes"] > 1) and (c["loop_start"] <= layer_idx < c["loop_end"])
        self.is_block_boundary = (layer_idx % blk_sz == 0)
        self.H, self.KV, self.hd, self.d_rel = H, KV, hd, d_rel
        self.window = c["sliding_window_size"]
        self.rel_ext = rel_ext
        self.qk_clip = c["qk_l2_clip_threshold"]
        self.rel_clip = c["rel_l2_clip_threshold"]
        self.gate_cap = c["mlp_gate_softcap"]
        self.up_cap = c["mlp_up_softcap"]
        self.eps = c["eps"]
        self.attn_fourier = bool(c.get("attn_fourier", False))
        self.fourier_near = int(c.get("fourier_near", 64))
        self.fourier_nfreq = int(c.get("fourier_nfreq", 32))
        self.ar_reset_boundary = bool(c.get("ar_reset_boundary", True))
        self.ar_keep_l0 = bool(c.get("ar_keep_l0", False))

        # Block Attention Residual queries (1-D or 3-D -> AdamW updates them from 0.0)
        if layer_idx > 0:
            if self.is_sliding:
                self.attn_res_query = nn.Parameter(torch.zeros(D))
            else:
                self.attn_res_query = nn.Parameter(torch.zeros(3, 1, D))
        else:
            self.register_parameter("attn_res_query", None)
        self.mlp_res_query = nn.Parameter(torch.zeros(D))

        # Pre-attention & pre-MLP RMSNorm weights
        if self.is_sliding:
            self.input_layernorm = nn.Parameter(torch.ones(D))
        else:
            self.q_input_layernorm = nn.Parameter(torch.ones(D))
            self.k_input_layernorm = nn.Parameter(torch.ones(D))
            self.v_input_layernorm = nn.Parameter(torch.ones(D))
        self.post_attention_layernorm = nn.Parameter(torch.ones(D))

        # Attention projections & short causal convolutions (conv filter taps are 3-D -> AdamW)
        self.q_proj = nn.Linear(D, H * hd, bias=False)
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

        # Post-sublayer short causal convolutions & SublayerScale(2.0, 0.5) (3-D / 1-D -> AdamW)
        self.post_attn_sconv = nn.Parameter(torch.zeros(sconv, 1, D))
        self.post_mlp_sconv = nn.Parameter(torch.zeros(sconv, 1, D))
        if c.get("sublayer_scale", True):
            self.post_attn_scale = nn.Parameter(torch.full((D,), float(c.get("attn_out_scale_init", 2.0))))
            self.post_mlp_scale = nn.Parameter(torch.full((D,), float(c.get("mlp_out_scale_init", 0.5))))
        else:
            self.register_parameter("post_attn_scale", None)
            self.register_parameter("post_mlp_scale", None)

        # Dense Softcapped SwiGLU FFN (+ optional Pre-SwiGLU Canon-D 4-tap depthwise residual conv)
        self.gate_proj = nn.Linear(D, I, bias=False)
        self.up_proj = nn.Linear(D, I, bias=False)
        self.down_proj = nn.Linear(I, D, bias=False)
        self.use_canon_d = bool(c.get("use_canon_d", False))
        if self.use_canon_d:
            self.canon_d_gate = nn.Parameter(torch.zeros(sconv, 1, I))
            self.canon_d_up = nn.Parameter(torch.zeros(sconv, 1, I))
        else:
            self.register_parameter("canon_d_gate", None)
            self.register_parameter("canon_d_up", None)

        # All-layer `x0` `LexMix-V` (`nanotb/365` + `be4a7893`: `-0.06485` BPB vs No-VE, `-0.00532` vs boundary-only):
        # On `16L x 1024D`, `lexmix_mode="all", lexmix_stride=1` gives 16 `ve_proj` matrices = exact 2/rank (`0%` Muon pad).
        lex_mode = str(c.get("lexmix_mode", "all"))
        lex_stride = max(1, int(c.get("lexmix_stride", 1)))
        if lex_mode in ("all", "every", "dense", "boundary8"):
            self.has_lexmix = ((layer_idx + 1) % lex_stride == 0)
        elif lex_mode == "full":
            self.has_lexmix = (not self.is_sliding)
        elif lex_mode == "sliding":
            self.has_lexmix = self.is_sliding
        else:
            self.has_lexmix = False
        self.lexmix_gd = min(int(c.get("lexmix_gate_dim", 32)), D)
        self.lexmix_gate_bias = float(c.get("lexmix_gate_bias", -1.5))
        if self.has_lexmix:
            self.ve_proj = nn.Linear(D, KV * hd, bias=False)
            self.ve_gate_1d = nn.Parameter(torch.zeros(KV * self.lexmix_gd))
            self.ve_bias_1d = nn.Parameter(torch.full((KV,), self.lexmix_gate_bias))
        else:
            self.ve_proj = None
            self.register_parameter("ve_gate_1d", None)
            self.register_parameter("ve_bias_1d", None)

        # Optional Zero-Pad 8-Matrix `HoloDual` (`4` `<eos>`-isolated EMA horizons x `2` decoupled `[inj, src0]` `(D, D)` MuonH mats = `1/rank`)
        self.use_holo_dual = bool(c.get("use_holo_dual", False)) and (layer_idx == 0)
        if self.use_holo_dual:
            self.holo_projs = nn.ModuleList([nn.Linear(D, D, bias=False) for _ in range(8)])
            self.holo_gate = nn.Parameter(torch.zeros(D))
        else:
            self.holo_projs = None
            self.register_parameter("holo_gate", None)

        # Cross-pass message gates instantiated only when `loop_num_passes > 1`
        if self.is_loop_layer:
            self.q_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.k_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.v_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.mlp_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)

    def _pre(
        self,
        hidden_states: torch.Tensor,
        normed_blocks: list[torch.Tensor],
        messages,
        meta,
        x0: torch.Tensor | None = None,
    ):
        _, _, log_scale, same1, same2, same3, _ = meta
        dtype = hidden_states.dtype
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
            if self.has_lexmix and x0 is not None:
                q, k, v, rel_states, sinks = _SLIDE_PRE_LEX(
                    q_in, k_in, v_in, x0,
                    self.q_proj.weight, self.q_scale,
                    self.k_proj.weight, self.k_sconv,
                    self.v_proj.weight, self.v_sconv,
                    self.ve_proj.weight, self.ve_gate_1d, self.ve_bias_1d,
                    self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                    same1, same2, same3,
                    self.H, self.KV, self.hd, self.lexmix_gd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
                )
            else:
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
            if self.has_lexmix and x0 is not None:
                q, k, v, rel_states, sinks = _FULL_PRE_LEX(
                    q_in, k_in, v_in, x0,
                    self.q_proj.weight, self.q_scale,
                    self.k_proj.weight, self.k_sconv_static, self.k_sconv_proj.weight,
                    self.v_proj.weight, self.v_sconv_static, self.v_sconv_proj.weight,
                    self.ve_proj.weight, self.ve_gate_1d, self.ve_bias_1d,
                    self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                    log_scale, same1, same2, same3,
                    self.H, self.KV, self.hd, self.lexmix_gd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
                )
            else:
                q, k, v, rel_states, sinks = _FULL_PRE(
                    q_in, k_in, v_in,
                    self.q_proj.weight, self.q_scale,
                    self.k_proj.weight, self.k_sconv_static, self.k_sconv_proj.weight,
                    self.v_proj.weight, self.v_sconv_static, self.v_sconv_proj.weight,
                    self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                    log_scale, same1, same2, same3,
                    self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
                )
        return q, k, v, rel_states, sinks, q_in

    def _attn(self, q, k, v, rel_states, sinks, meta):
        doc_start, doc_end, _, _, _, _, cu_seqlens = meta
        if (q.is_cuda or os.environ.get("TRITON_INTERPRET") == "1") and getattr(IAF, "_HAS_TRITON", False):
            if self.attn_fourier:
                return IAFO.inkling_attn_fourier(
                    q, k, v, rel_states, self.rel_proj.weight, sinks,
                    doc_start, doc_end, self.is_sliding, self.window, self.rel_ext,
                    near=self.fourier_near, nfreq=self.fourier_nfreq,
                )
            return IAF.inkling_attn_fused(
                q, k, v, rel_states, self.rel_proj.weight, sinks,
                doc_start, doc_end, self.is_sliding, self.window, self.rel_ext,
            )
        rel_w = (
            IAFO.projected_rel_proj(
                self.rel_proj.weight, self.rel_ext, self.window, self.is_sliding,
                near=self.fourier_near, nfreq=self.fourier_nfreq,
            )
            if self.attn_fourier
            else self.rel_proj.weight
        )
        return inkling_attn_ref(
            q, k, v, rel_states, rel_w, sinks,
            cu_seqlens, self.is_sliding, self.window, self.rel_ext,
        )

    def _post(
        self,
        attn_out: torch.Tensor,
        q_in: torch.Tensor,
        block_residual: torch.Tensor,
        normed_blocks: list[torch.Tensor],
        mlp_msg: torch.Tensor | None,
        meta,
    ):
        _, _, _, same1, same2, same3, _ = meta
        dtype = block_residual.dtype
        a_f32 = _ATTN_POST(
            attn_out, q_in, self.o_gate_proj.weight, self.o_proj.weight,
            self.post_attn_sconv, self.post_attn_scale, same1, same2, same3,
        )
        if self.is_block_boundary:
            normed_br = unweighted_rms_norm_f32(block_residual, self.eps).to(dtype)
            mlp_blocks = [*normed_blocks, normed_br]
            do_reset = self.ar_reset_boundary and not (self.ar_keep_l0 and self.layer_idx == 0)
            residual = a_f32 if do_reset else (block_residual.float() + a_f32)
        else:
            normed_br = None
            mlp_blocks = normed_blocks
            residual = block_residual.float() + a_f32

        m_in = _BLOCK_AR(mlp_blocks, residual, self.mlp_res_query, self.eps)
        if mlp_msg is not None:
            m_in = self.mlp_msg_gate(m_in, mlp_msg)
        if self.use_canon_d:
            m_f32 = _MLP_POST_CANON(
                m_in, self.post_attention_layernorm,
                self.gate_proj.weight, self.up_proj.weight,
                self.canon_d_gate, self.canon_d_up,
                self.down_proj.weight,
                self.post_mlp_sconv, self.post_mlp_scale, same1, same2, same3,
                self.gate_cap, self.up_cap, self.eps, dtype,
            )
        else:
            m_f32 = _MLP_POST(
                m_in, self.post_attention_layernorm,
                self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
                self.post_mlp_sconv, self.post_mlp_scale, same1, same2, same3,
                self.gate_cap, self.up_cap, self.eps, dtype,
            )
        return (residual + m_f32).to(dtype), normed_br

    def forward(
        self,
        hidden_states: torch.Tensor,
        normed_blocks: list[torch.Tensor],
        messages,
        meta,
        x0: torch.Tensor | None = None,
    ):
        q, k, v, rel_states, sinks, q_in = self._pre(hidden_states, normed_blocks, messages, meta, x0=x0)
        attn_out = self._attn(q, k, v, rel_states, sinks, meta)
        mlp_msg = None if messages is None else messages[3]
        return self._post(attn_out, q_in, hidden_states, normed_blocks, mlp_msg, meta)

    def forward_split_ckpt(
        self,
        hidden_states: torch.Tensor,
        normed_blocks: list[torch.Tensor],
        messages,
        meta,
        x0: torch.Tensor | None = None,
    ):
        """Split-block checkpoint (`sr-71/d-inkling-ckpt`): checkpoints `_pre` and `_post` while running
        `IAF.inkling_attn_fused` uncheckpointed once per layer (0 attention replays)."""
        n_nb = len(normed_blocks)
        has_msg = messages is not None
        msg_tup = () if not has_msg else tuple(messages)

        if self.has_lexmix and x0 is not None:
            def _pre_lex_fn(h_s, x0_s, *rest):
                nb_in = list(rest[:n_nb])
                m_in = None if not has_msg else rest[n_nb : n_nb + 4]
                return self._pre(h_s, nb_in, m_in, meta, x0=x0_s)

            q, k, v, rel_states, sinks, q_in = grad_ckpt(
                _pre_lex_fn, hidden_states, x0, *normed_blocks, *msg_tup, use_reentrant=False
            )
        else:
            def _pre_fn(h_s, *rest):
                nb_in = list(rest[:n_nb])
                m_in = None if not has_msg else rest[n_nb : n_nb + 4]
                return self._pre(h_s, nb_in, m_in, meta, x0=None)

            q, k, v, rel_states, sinks, q_in = grad_ckpt(
                _pre_fn, hidden_states, *normed_blocks, *msg_tup, use_reentrant=False
            )
        attn_out = self._attn(q, k, v, rel_states, sinks, meta)

        mlp_msg_tup = () if not has_msg else (messages[3],)

        if self.is_block_boundary:
            def _post_b_fn(a_o, qi, br, *rest):
                nb_in = list(rest[:n_nb])
                mm = None if not has_msg else rest[n_nb]
                return self._post(a_o, qi, br, nb_in, mm, meta)

            return grad_ckpt(
                _post_b_fn, attn_out, q_in, hidden_states, *normed_blocks, *mlp_msg_tup, use_reentrant=False
            )

        def _post_nb_fn(a_o, qi, br, *rest):
            nb_in = list(rest[:n_nb])
            mm = None if not has_msg else rest[n_nb]
            out_h, _ = self._post(a_o, qi, br, nb_in, mm, meta)
            return out_h

        out_h = grad_ckpt(
            _post_nb_fn, attn_out, q_in, hidden_states, *normed_blocks, *mlp_msg_tup, use_reentrant=False
        )
        return out_h, None


class Inkling2Mini(nn.Module):
    def __init__(self, c=CONFIG, init_weights: bool = False):
        super().__init__()
        self.c = dict(CONFIG)
        if c is not None:
            self.c.update(c)
        blk_sz = self.c["n_layers_per_attn_res_block"]
        assert self.c["loop_num_passes"] >= 1
        if self.c["loop_num_passes"] > 1:
            assert self.c["loop_start"] > 0 and self.c["loop_start"] % blk_sz == 0
            assert self.c["loop_end"] % blk_sz == 0
        D = self.c["hidden"]
        self.embed = nn.Embedding(self.c["vocab"], D)
        self.embed_norm = nn.Parameter(torch.ones(D))
        if self.c.get("use_smear", True):
            self.smear_weight = nn.Parameter(torch.zeros(D))
            self.smear_bias = nn.Parameter(torch.full((1,), -2.0))
        else:
            self.register_parameter("smear_weight", None)
            self.register_parameter("smear_bias", None)
        if self.c.get("use_hydra_mem", False):
            self.hydra_mem = HydraLexicalMemory(
                hidden=D,
                rows=int(self.c.get("hydra_rows", 8192)),
                head_dim=int(self.c.get("hydra_head_dim", 64)),
                heads_per_order=int(self.c.get("hydra_heads", 2)),
                eps=float(self.c["eps"]),
            )
        else:
            self.hydra_mem = None
        self.layers = nn.ModuleList([Block(self.c, i) for i in range(self.c["layers"])])
        if self.c["loop_num_passes"] > 1:
            num_loop = self.c["loop_end"] - self.c["loop_start"]
            self.message_queries = nn.Parameter(torch.zeros(num_loop, 4, D))
        else:
            self.register_parameter("message_queries", None)
        self.final_input_query = nn.Parameter(torch.zeros(D))
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, self.c["vocab"], bias=False)
        self.register_buffer("head_bias", torch.zeros(self.c["vocab"], dtype=torch.float32))
        self.register_buffer("id_inv_tau", torch.ones(self.c["vocab"], dtype=torch.float32))
        self.register_buffer("has_id_inv_tau", torch.zeros((), dtype=torch.int32))
        self._use_id_inv_tau = False
        self.register_buffer("surface_rows", torch.empty(0, dtype=torch.long), persistent=False)
        self.register_buffer("head_surface_rows", torch.empty(0, dtype=torch.long), persistent=False)
        self._ws_dirty = True
        if init_weights:
            self.init_weights(0)

    @torch.no_grad()
    def init_weights(self, seed: int = 0):
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        dev = self.embed.weight.device

        def tn(shape, dtype=torch.float32):
            t = torch.empty(shape, dtype=torch.float32)
            nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g)
            return t.to(device=dev, dtype=dtype)

        D = self.c["hidden"]
        sconv_std = float(self.c.get("sconv_init_std", 0.02))
        z = tn(self.embed.weight.shape, dtype=torch.float32)
        emb_div = math.sqrt(D) if self.c.get("emb_sqrtD", False) else float(D)
        self.embed.weight.copy_((z / emb_div).to(self.embed.weight.dtype))
        if self.c.get("indep_head", True):
            z_head = tn(self.lm_head.weight.shape, dtype=torch.float32)
            self.lm_head.weight.copy_((z_head / math.sqrt(D)).to(self.lm_head.weight.dtype))
        else:
            self.lm_head.weight.copy_((z / math.sqrt(D)).to(self.lm_head.weight.dtype))

        self.embed_norm.fill_(1.0)
        self.norm.fill_(1.0)
        if self.head_bias is not None:
            self.head_bias.zero_()
        if self.id_inv_tau is not None:
            self.id_inv_tau.fill_(1.0)
        if self.has_id_inv_tau is not None:
            self.has_id_inv_tau.zero_()
        self._use_id_inv_tau = False
        self.final_input_query.zero_()
        if self.message_queries is not None:
            self.message_queries.zero_()
        if self.smear_weight is not None:
            self.smear_weight.zero_()
            self.smear_bias.fill_(-2.0)
        if self.hydra_mem is not None:
            g_hy = torch.Generator(device="cpu").manual_seed(int(seed) + 55555)
            for tbl in self.hydra_mem.tables:
                t_hy = torch.empty(tbl.weight.shape, dtype=torch.float32)
                nn.init.trunc_normal_(t_hy, 0.0, 1.0, -3.0, 3.0, generator=g_hy)
                tbl.weight.copy_((t_hy / math.sqrt(D)).to(device=dev, dtype=tbl.weight.dtype))
            self.hydra_mem.norm.fill_(1.0)
            t_hp = torch.empty(self.hydra_mem.proj.weight.shape, dtype=torch.float32)
            nn.init.trunc_normal_(t_hp, 0.0, 1.0, -3.0, 3.0, generator=g_hy)
            self.hydra_mem.proj.weight.copy_(
                (t_hp / math.sqrt(self.hydra_mem.proj.weight.shape[1])).to(
                    device=dev, dtype=self.hydra_mem.proj.weight.dtype
                )
            )

        g_ve = torch.Generator(device="cpu").manual_seed(int(seed) + 77777)
        for blk in self.layers:
            holo_set = set(blk.holo_projs) if blk.holo_projs is not None else set()
            for m in blk.modules():
                if isinstance(m, nn.Linear) and (m is not blk.ve_proj) and (m not in holo_set):
                    m.weight.copy_(
                        (tn(m.weight.shape) / math.sqrt(m.weight.shape[1])).to(m.weight.dtype)
                    )
            if blk.holo_projs is not None:
                blk.holo_gate.zero_()
                for hk, hm in enumerate(blk.holo_projs):
                    g_h = torch.Generator(device="cpu").manual_seed(int(seed) + 9091 + hk)
                    t_h = torch.empty(hm.weight.shape, dtype=torch.float32)
                    nn.init.trunc_normal_(t_h, 0.0, 1.0, -3.0, 3.0, generator=g_h)
                    hm.weight.copy_(
                        (t_h / math.sqrt(4.0 * hm.weight.shape[1])).to(device=dev, dtype=hm.weight.dtype)
                    )
            if blk.ve_proj is not None:
                t_ve = torch.empty(blk.ve_proj.weight.shape, dtype=torch.float32)
                nn.init.trunc_normal_(t_ve, 0.0, 1.0, -3.0, 3.0, generator=g_ve)
                blk.ve_proj.weight.copy_(
                    (t_ve / math.sqrt(blk.ve_proj.weight.shape[1])).to(device=dev, dtype=blk.ve_proj.weight.dtype)
                )
                blk.ve_gate_1d.zero_()
                blk.ve_bias_1d.fill_(float(self.c.get("lexmix_gate_bias", -1.5)))
            if blk.attn_res_query is not None:
                blk.attn_res_query.zero_()
            blk.mlp_res_query.zero_()
            if blk.is_sliding:
                blk.input_layernorm.fill_(1.0)
                blk.k_sconv.copy_((tn(blk.k_sconv.shape) * sconv_std).to(blk.k_sconv.dtype))
                blk.v_sconv.copy_((tn(blk.v_sconv.shape) * sconv_std).to(blk.v_sconv.dtype))
            else:
                blk.q_input_layernorm.fill_(1.0)
                blk.k_input_layernorm.fill_(1.0)
                blk.v_input_layernorm.fill_(1.0)
                blk.k_sconv_static.zero_()
                blk.v_sconv_static.zero_()
            blk.post_attention_layernorm.fill_(1.0)
            blk.q_scale.fill_(1.0)
            blk.rel_scale.fill_(1.0)
            blk.post_attn_sconv.copy_((tn(blk.post_attn_sconv.shape) * sconv_std).to(blk.post_attn_sconv.dtype))
            blk.post_mlp_sconv.copy_((tn(blk.post_mlp_sconv.shape) * sconv_std).to(blk.post_mlp_sconv.dtype))
            if blk.canon_d_gate is not None:
                blk.canon_d_gate.zero_()
                blk.canon_d_up.zero_()
            if blk.post_attn_scale is not None:
                blk.post_attn_scale.fill_(float(self.c.get("attn_out_scale_init", 2.0)))
                blk.post_mlp_scale.fill_(float(self.c.get("mlp_out_scale_init", 0.5)))
        self._ws_dirty = True

    reset_parameters = init_weights

    @torch.no_grad()
    def fold_lexical_reparam_(self):
        if self.surface_rows is not None and self.surface_rows.numel() > 0:
            LEX.fold_surface_rows_(self.embed.weight.data, self.surface_rows)
            self.surface_rows = torch.empty(0, dtype=torch.long, device=self.embed.weight.device)
        if self.head_surface_rows is not None and self.head_surface_rows.numel() > 0:
            LEX.fold_surface_rows_(self.lm_head.weight.data, self.head_surface_rows)
            self.head_surface_rows = torch.empty(0, dtype=torch.long, device=self.lm_head.weight.device)
        self._ws_dirty = True

    def param_counts(self):
        total = sum(p.numel() for p in self.parameters())
        emb = self.embed.weight.numel()
        head = self.lm_head.weight.numel()
        non_emb = total - emb - head
        return dict(
            total_params=total,
            embed_params=emb,
            lm_head_params=head,
            embed_plus_head_params=emb + head,
            non_embed_params=non_emb,
        )

    def hidden(
        self, ids: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int = 0, num_passes: int | None = None
    ) -> torch.Tensor:
        """`ids [N]` (flattened windows) -> final-normed hidden states `[N, D]` (`bf16` on CUDA, `fp32` on CPU)."""
        c = self.c
        n_passes = c["loop_num_passes"] if num_passes is None else int(num_passes)
        eps = c["eps"]
        act_dt = (
            torch.bfloat16
            if (ids.is_cuda or os.environ.get("NANOTB_CPU_BF16_TEST") == "1")
            else torch.float32
        )
        if ids.numel() == 0:
            return torch.empty((0, c["hidden"]), dtype=act_dt, device=ids.device)

        doc_start, doc_end, log_scale, same1, same2, same3 = build_doc_meta(
            cu_seqlens, ids.numel(), c["log_scaling_n_floor"], c["log_scaling_alpha"]
        )
        meta = (doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens)

        if self.surface_rows is not None and self.surface_rows.numel() > 0:
            x_emb = LEX.embed(ids, self.embed.weight, self.surface_rows)
        else:
            x_emb = self.embed(ids)

        emb_drop = float(c.get("emb_drop", 0.0))
        if self.training and emb_drop > 0.0:
            keep = 1.0 - emb_drop
            mask = torch.empty((ids.shape[0], 1), device=ids.device, dtype=torch.float32).bernoulli_(keep)
            x_emb = x_emb.float() * (mask / keep)

        x0 = rms_norm(x_emb, self.embed_norm, eps).to(act_dt)
        hidden_states = x0
        if self.smear_weight is not None:
            hf = hidden_states.float()
            has_prev = F.pad(same1, (0, 0, 1, 0))
            prev_h = F.pad(hf[:-1] * same1, (0, 0, 1, 0)) if hf.shape[0] > 1 else torch.zeros_like(hf)
            g_sm = (
                0.20
                * torch.sigmoid(
                    F.linear(hidden_states, self.smear_weight.unsqueeze(0).to(hidden_states.dtype)).float()
                    + self.smear_bias.float()
                )
                * has_prev
            )
            hidden_states = ((1.0 - g_sm) * hf + g_sm * prev_h).to(act_dt)

        normed_blocks: list[torch.Tensor] = (
            [self.hydra_mem(ids, same1, same2, act_dt)] if self.hydra_mem is not None else []
        )
        b0 = self.layers[0]
        if b0.holo_projs is not None:
            hb = IHE.holo_ema_bank(hidden_states, doc_start, doc_end, cu_seqlens)
            in_dt = hb.dtype
            w_inj = torch.cat(
                [b0.holo_projs[k].weight if b0.holo_projs[k].weight.dtype == in_dt else b0.holo_projs[k].weight.to(in_dt) for k in range(4)],
                dim=1,
            )
            w_src = torch.cat(
                [b0.holo_projs[4 + k].weight if b0.holo_projs[4 + k].weight.dtype == in_dt else b0.holo_projs[4 + k].weight.to(in_dt) for k in range(4)],
                dim=1,
            )
            hp_both = F.linear(hb, torch.cat((w_inj, w_src), dim=0)).float()
            hp_inj, hp_src = hp_both.split(c["hidden"], dim=-1)
            hidden_states = (hidden_states.float() + b0.holo_gate.float() * hp_inj).to(act_dt)
            normed_blocks.append(unweighted_rms_norm_f32(hp_src, eps).to(act_dt))
        use_ckpt = bool(self.training and torch.is_grad_enabled() and c.get("checkpoint_loop", True))
        ckpt_n_raw = c.get("ckpt_n_layers", None)
        ckpt_n = (
            (len(self.layers) if use_ckpt else 0)
            if ckpt_n_raw is None
            else (int(ckpt_n_raw) if (self.training and torch.is_grad_enabled()) else 0)
        )

        if n_passes <= 1:
            for li, blk in enumerate(self.layers):
                if li < ckpt_n:
                    new_h, nbr = blk.forward_split_ckpt(hidden_states, normed_blocks, None, meta, x0=x0)
                else:
                    new_h, nbr = blk(hidden_states, normed_blocks, None, meta, x0=x0)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h
        else:
            loop_start, loop_end = c["loop_start"], c["loop_end"]
            for blk in self.layers[:loop_start]:
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta, x0=x0)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

            pre_loop_hidden = hidden_states
            pre_loop_blocks = list(normed_blocks)
            num_pre_loop_blocks = len(pre_loop_blocks)

            for blk in self.layers[loop_start:loop_end]:
                if use_ckpt:
                    new_h, nbr = blk.forward_split_ckpt(hidden_states, normed_blocks, None, meta, x0=x0)
                else:
                    new_h, nbr = blk(hidden_states, normed_blocks, None, meta, x0=x0)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

            for _ in range(1, n_passes):
                prev_blocks = normed_blocks[num_pre_loop_blocks + 1 :]
                prev_hidden = hidden_states
                hidden_states = pre_loop_hidden
                normed_blocks = list(pre_loop_blocks)
                all_msgs = message_attn_res_all(prev_blocks, prev_hidden, self.message_queries, eps)
                for li, blk in enumerate(self.layers[loop_start:loop_end]):
                    msgs_i = all_msgs[li].unbind(0)
                    if use_ckpt:
                        new_h, nbr = blk.forward_split_ckpt(hidden_states, normed_blocks, msgs_i, meta, x0=x0)
                    else:
                        new_h, nbr = blk(hidden_states, normed_blocks, msgs_i, meta, x0=x0)
                    if nbr is not None:
                        normed_blocks = [*normed_blocks, nbr]
                    hidden_states = new_h

            for blk in self.layers[loop_end:]:
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta, x0=x0)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

        final_h = _BLOCK_AR(normed_blocks, hidden_states, self.final_input_query, eps)
        out_h = rms_norm_f32(final_h, self.norm, eps)
        if self._use_id_inv_tau:
            out_h = out_h * self.id_inv_tau.index_select(0, ids).unsqueeze(-1)
        return out_h.to(act_dt)

    def forward(
        self, ids: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int = 0, num_passes: int | None = None
    ) -> torch.Tensor:
        h = self.hidden(ids, cu_seqlens, max_seqlen, num_passes=num_passes)
        W = self.lm_head.weight
        if self.head_surface_rows is not None and self.head_surface_rows.numel() > 0:
            W = LEX.compose_vocab(W, self.head_surface_rows)
        b = None if self.lm_head.bias is None else self.lm_head.bias.to(h.dtype)
        logits = F.linear(h, W.to(h.dtype), b).float()
        if self.head_bias is not None:
            logits = logits + self.head_bias.float()
        return logits


MHGAU = Inkling2Mini


class _M:
    """Stateless pure-static causal scorer wrapper (`Rule 1`: zero external cache or TTA)."""

    def __init__(self, model: Inkling2Mini, tok, device: torch.device, context: int, num_passes: int | None = None):
        self.model, self.tok, self.device = model, tok, device
        self.bos_id = None
        self.eos_id = int(model.c.get("eos_id", EOS_ID))
        self.context = int(context)
        self.num_passes = num_passes
        self._is_custom = isinstance(tok, CopyTikTok)
        self._w_t_cache = None
        self._mm_fp32_out = None

    def eval(self):
        self.model.eval()
        return self

    def _get_head_t(self, dtype: torch.dtype) -> torch.Tensor:
        W = self.model.lm_head.weight
        if self.model.head_surface_rows is not None and self.model.head_surface_rows.numel() > 0:
            W = LEX.compose_vocab(W, self.model.head_surface_rows)
            return W.to(dtype).t().contiguous()
        if self._w_t_cache is None or self._w_t_cache.dtype != dtype or self._w_t_cache.device != W.device:
            self._w_t_cache = W.detach().to(dtype).t().contiguous()
        return self._w_t_cache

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
    def logits(self, ids: torch.Tensor) -> torch.Tensor:
        ids = ids.to(self.device, dtype=torch.long)
        B, T = ids.shape
        assert T <= self.context
        if B * T == 0:
            return torch.empty((B, T, int(self.model.c["vocab"])), dtype=torch.float32, device=self.device)
        cu, mx = doc_boundaries(ids, eos_id=self.eos_id)
        h = self.model.hidden(ids.reshape(-1), cu, mx, num_passes=self.num_passes)
        W_t = self._get_head_t(h.dtype)
        out = torch.empty((B * T, W_t.shape[1]), dtype=torch.float32, device=self.device)
        if self._mm_fp32_out is None:
            if h.is_cuda and h.dtype == torch.bfloat16:
                try:
                    torch.mm(h[:1], W_t, out=out[:1], out_dtype=torch.float32)
                    self._mm_fp32_out = True
                except Exception:
                    self._mm_fp32_out = False
            else:
                self._mm_fp32_out = False
        hb = self.model.head_bias
        hb_f32 = hb.detach().float().unsqueeze(0) if hb is not None else None
        for i in range(0, B * T, 4096):
            j = min(B * T, i + 4096)
            if self._mm_fp32_out:
                torch.mm(h[i:j], W_t, out=out[i:j], out_dtype=torch.float32)
            else:
                out[i:j] = (h[i:j] @ W_t).float()
            if hb_f32 is not None:
                out[i:j].add_(hb_f32)
        return out.view(B, T, -1)


def load(out_dir: str, device, num_passes: int | None = None):
    with open(os.path.join(out_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    dev_obj = torch.device(device)
    with torch.device("meta"):
        model = Inkling2Mini(cfg["model"], init_weights=False)
    sd = torch.load(os.path.join(out_dir, "model.pt"), map_location=dev_obj, weights_only=True)
    if "head_bias" not in sd:
        sd["head_bias"] = torch.zeros(int(cfg["model"]["vocab"]), dtype=torch.float32, device=dev_obj)
    if "id_inv_tau" not in sd:
        sd["id_inv_tau"] = torch.ones(int(cfg["model"]["vocab"]), dtype=torch.float32, device=dev_obj)
    if "has_id_inv_tau" not in sd:
        sd["has_id_inv_tau"] = torch.zeros((), dtype=torch.int32, device=dev_obj)
    model.load_state_dict(sd, strict=True, assign=True)
    model._use_id_inv_tau = bool(int(model.has_id_inv_tau.item()) != 0)
    if dev_obj.type == "cuda":
        for blk in model.layers:
            for m in blk.modules():
                if isinstance(m, nn.Linear) and (m is not blk.rel_proj):
                    m.weight.data = m.weight.data.to(torch.bfloat16)
        if model.hydra_mem is not None:
            model.hydra_mem.proj.weight.data = model.hydra_mem.proj.weight.data.to(torch.bfloat16)
    model._ws_dirty = True
    model.eval()
    custom_path = os.path.join(out_dir, "custom_tok.json")
    if os.path.isfile(custom_path):
        tok = CopyTikTok.load(custom_path)
    else:
        from tokenizers import Tokenizer
        tok_path = resolve_tokenizer_path(os.path.join(out_dir, "tokenizer.json"), cfg.get("tokenizer_path", ""))
        tok = Tokenizer.from_file(tok_path)
    return _M(model, tok, dev_obj, cfg["model"]["seq_len"], num_passes=num_passes)
