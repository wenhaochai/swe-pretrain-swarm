"""Scaled Inkling 2 Mini (D=1024, 12 physical -> 24 logical visits) + <eos>-Isolated Anchor Smear + BoundaryLexMixV + DualSurface.

Combines:
  1. Faithful full-width D=1024 Inkling 2 Mini trunk (`/opt/start/arch/inkling_2_mini/`, `nanotb/293`) with intact
     1024-tap input-conditioned `RelLag` bias, 5:1 `SWA-1024 : Full-32K` attention schedule, `<eos>`-isolated 4-tap
     `k/v/post_attn/post_mlp` short convolutions, `BlockAttnRes`, and cross-pass `MessageGate`s.
  2. Group D's 4 H100-verified exact-equivalence kernels (`inkling_attn_fused`, `inkling_attnres`, `inkling_sconv`,
     `split_checkpoint_block` cutting loop attention forwards 42 -> 24).
  3. `<eos>`-Isolated `BlockAttnRes` Anchor Bigram `Smear` (`use_smear=True`, `+1,025` 1D scalars: `-0.04172` BPB #1
     across 10 arms x 2 seeds in `sr-11/exp06`, beating sparse `[V, D]` VE without memorization tables).
  4. Boundary-Aligned Pass-Untied `x0` `LexMix-V` (`lexmix_mode="boundary8"`, `8` dense `[256, 1024]` NorMuonH
     projections on block-exit visits, `52/52` unseen-repo wins in `sr-46`).
  5. `DualSurface` (`InSurface` + `SurfHead`) zero-inference-cost byte-surface BPE subspace (`fold_surface_rows()`
     folds bit-exactly into `embed.weight` and `lm_head.weight` before saving).
"""
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

try:
    import triton
    import triton.language as tl
    import inkling_split_band_attn as _ISBA
    import inkling_attn_fused as _IAF
    import inkling_attn_fourier as _IAFOUR
    import inkling_attnres as _IAR
    _HAS_TRITON = True
except ImportError:
    _ISBA = None
    _IAF = None
    _IAFOUR = None
    _IAR = None
    _HAS_TRITON = False

import inkling_sconv as _ISC
import inkling_static_sconv as _ISS


INKLING_CONFIG = dict(
    arch="inkling2_mini",
    vocab=32768,
    bos_id=32757,
    eos_id=32758,
    eot_id=-1,
    hidden=1024,
    inter=3072,
    layers=12,
    heads=16,
    kv_heads=4,
    head_dim=64,
    sliding_window_size=1024,
    d_rel=16,
    rel_extent=1024,
    log_scaling_n_floor=8192,
    log_scaling_alpha=0.1,
    qk_l2_clip_threshold=16.0,     # 2 * sqrt(head_dim=64)
    rel_l2_clip_threshold=8.0,     # 2 * sqrt(d_rel=16)
    sconv_kernel_size=4,
    sconv_init_std=0.02,
    n_layers_per_attn_res_block=3,
    mlp_gate_softcap=4.0,
    mlp_up_softcap=25.0,
    loop_start=3,
    loop_end=9,
    loop_num_passes=3,
    loop_gate_rank=32,
    eps=1e-6,
    seq_len=32768,
    checkpoint_loop=True,
    split_checkpoint_loop=True,
    ckpt_above_nloc=0,
    lexmix_mode="boundary8",
    lexmix_gate_dim=32,
    lexmix_gate_bias=-1.5,
    use_smear=True,
    indep_head=True,
    sublayer_scale=True,
    attn_out_scale_init=2.0,
    mlp_out_scale_init=0.5,
    emb_drop=0.0,
    use_fourier_fa3=False,
    fourier_near=64,
    fourier_nfreq=32,
    full_attn_offset=5,
    ar_reset_boundary=True,
)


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


def build_doc_meta(cu_seqlens: torch.Tensor, n_tokens: int, n_floor: int, alpha: float):
    """Precompute per-token document bounds, log-position scale, and 3-lag same-document masks without host sync."""
    device = cu_seqlens.device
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


static_sconv = _ISS.static_sconv
unit_static_sconv = _ISS.unit_static_sconv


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


def _block_attn_res_impl(normed_blocks: list, partial: torch.Tensor, query: torch.Tensor, eps: float):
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
        out.add_(probs[:, :, k:k + 1] * states[k].float().unsqueeze(1))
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


_BLOCK_AR = _IAR.block_attn_res if _IAR is not None else _block_attn_res_impl
_MSG_GATE = _msg_gate_fn
dynamic_sconv = _ISC.dynamic_sconv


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
    q_sconv_w: torch.Tensor = None,
):
    N = q_in.shape[0]
    q_lin = F.linear(q_in, wq.to(torch.bfloat16))
    if q_sconv_w is not None:
        q_lin = unit_static_sconv(q_lin, q_sconv_w, same1, same2, same3)
    q_raw = q_lin.view(N, H, hd)
    q = scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip)

    k_raw = F.linear(k_in, wk.to(torch.bfloat16))
    k_conv = static_sconv(k_raw, k_sconv_w, same1, same2, same3).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(torch.bfloat16))
    v_conv = static_sconv(v_raw, v_sconv_w, same1, same2, same3).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(q_in.dtype)

    sinks = F.linear(q_in, wsink.to(torch.bfloat16)).float()
    rel_raw = F.linear(q_in, wrel.to(torch.bfloat16)).view(N, H, d_rel)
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
    q_sconv_w: torch.Tensor = None,
):
    N = q_in.shape[0]
    ls = log_scale[:, None, None]
    q_lin = F.linear(q_in, wq.to(torch.bfloat16))
    if q_sconv_w is not None:
        q_lin = unit_static_sconv(q_lin, q_sconv_w, same1, same2, same3)
    q_raw = q_lin.view(N, H, hd)
    q = (scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip).float() * ls).to(q_in.dtype)

    k_raw = F.linear(k_in, wk.to(torch.bfloat16))
    k_conv = dynamic_sconv(k_raw, k_in, k_static_w, k_wproj, same1, same2, same3, KV).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(torch.bfloat16))
    v_conv = dynamic_sconv(v_raw, v_in, v_static_w, v_wproj, same1, same2, same3, KV).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(q_in.dtype)

    sinks = F.linear(q_in, wsink.to(torch.bfloat16)).float()
    rel_raw = F.linear(q_in, wrel.to(torch.bfloat16)).view(N, H, d_rel)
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
    pa_scale: torch.Tensor = None,
):
    N = q_in.shape[0]
    gate = torch.sigmoid(F.linear(q_in, wo_gate.to(torch.bfloat16)).float())
    gated = (attn_out.reshape(N, -1).float() * gate).to(q_in.dtype)
    proj = F.linear(gated, wo.to(torch.bfloat16))
    out = static_sconv(proj, pa_sconv_w, same1, same2, same3).float()
    return out * pa_scale.float() if pa_scale is not None else out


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
    pm_scale: torch.Tensor = None,
    canon_d_gate: torch.Tensor = None,
    canon_d_up: torch.Tensor = None,
):
    h = rms_norm_f32(mlp_in_f32, ln_w, eps).to(torch.bfloat16)
    gate_b = F.linear(h, wg.to(torch.bfloat16))
    up_b = F.linear(h, wu.to(torch.bfloat16))
    if canon_d_gate is not None:
        gate_b = unit_static_sconv(gate_b, canon_d_gate, same1, same2, same3)
        up_b = unit_static_sconv(up_b, canon_d_up, same1, same2, same3)
    gate = gate_b.float()
    up = up_b.float()
    act = (softcap(gate, gate_cap) * torch.sigmoid(gate) * softcap(up, up_cap)).to(torch.bfloat16)
    out = F.linear(act, wd.to(torch.bfloat16))
    res = static_sconv(out, pm_sconv_w, same1, same2, same3).float()
    return res * pm_scale.float() if pm_scale is not None else res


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
    q_sconv_w: torch.Tensor = None,
):
    N = q_in.shape[0]
    q_lin = F.linear(q_in, wq.to(torch.bfloat16))
    if q_sconv_w is not None:
        q_lin = unit_static_sconv(q_lin, q_sconv_w, same1, same2, same3)
    q_raw = q_lin.view(N, H, hd)
    q = scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip)

    k_raw = F.linear(k_in, wk.to(torch.bfloat16))
    k_conv = static_sconv(k_raw, k_sconv_w, same1, same2, same3).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(torch.bfloat16)).view(N, KV, hd)
    ve = F.linear(x0, wve.to(torch.bfloat16)).view(N, KV, hd)
    logits_g = F.linear(
        v_in[:, :gd].float(),
        ve_gate_1d.view(KV, gd).float(),
        ve_bias_1d.float(),
    )
    sig = torch.sigmoid(logits_g)
    g_ve = (2.0 * sig).to(q_in.dtype).unsqueeze(-1)
    g_vr = (2.0 * (1.0 - sig)).to(q_in.dtype).unsqueeze(-1)
    v_in_sc = (g_vr * v_raw + g_ve * ve).reshape(N, KV * hd)
    v_conv = static_sconv(v_in_sc, v_sconv_w, same1, same2, same3).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(q_in.dtype)

    sinks = F.linear(q_in, wsink.to(torch.bfloat16)).float()
    rel_raw = F.linear(q_in, wrel.to(torch.bfloat16)).view(N, H, d_rel)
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
    q_sconv_w: torch.Tensor = None,
):
    N = q_in.shape[0]
    ls = log_scale[:, None, None]
    q_lin = F.linear(q_in, wq.to(torch.bfloat16))
    if q_sconv_w is not None:
        q_lin = unit_static_sconv(q_lin, q_sconv_w, same1, same2, same3)
    q_raw = q_lin.view(N, H, hd)
    q = (scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip).float() * ls).to(q_in.dtype)

    k_raw = F.linear(k_in, wk.to(torch.bfloat16))
    k_conv = dynamic_sconv(k_raw, k_in, k_static_w, k_wproj, same1, same2, same3, KV).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(torch.bfloat16)).view(N, KV, hd)
    ve = F.linear(x0, wve.to(torch.bfloat16)).view(N, KV, hd)
    logits_g = F.linear(
        v_in[:, :gd].float(),
        ve_gate_1d.view(KV, gd).float(),
        ve_bias_1d.float(),
    )
    sig = torch.sigmoid(logits_g)
    g_ve = (2.0 * sig).to(q_in.dtype).unsqueeze(-1)
    g_vr = (2.0 * (1.0 - sig)).to(q_in.dtype).unsqueeze(-1)
    v_in_sc = (g_vr * v_raw + g_ve * ve).reshape(N, KV * hd)
    v_conv = dynamic_sconv(v_in_sc, v_in, v_static_w, v_wproj, same1, same2, same3, KV).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(q_in.dtype)

    sinks = F.linear(q_in, wsink.to(torch.bfloat16)).float()
    rel_raw = F.linear(q_in, wrel.to(torch.bfloat16)).view(N, H, d_rel)
    rel_states = (scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip).float() * ls).to(q_in.dtype)
    return q, k, v, rel_states, sinks


_SLIDE_PRE = _sliding_attn_pre
_FULL_PRE = _full_attn_pre
_SLIDE_PRE_LEX = _sliding_attn_pre_lex
_FULL_PRE_LEX = _full_attn_pre_lex
_ATTN_POST = _attn_out_and_sconv
_MLP_POST = _mlp_and_sconv
_IS_COMPILED = False


def _train_compiled(fn, **kw):
    c_fn = torch.compile(fn, **kw)

    def _wrap(*args):
        return c_fn(*args) if torch.is_grad_enabled() else fn(*args)

    return _wrap


def compile_blocks(**kw):
    """Compile the fixed-shape dense projection/norm/short-conv/gate stages; Triton attention runs directly."""
    global _SLIDE_PRE, _FULL_PRE, _SLIDE_PRE_LEX, _FULL_PRE_LEX, _ATTN_POST, _MLP_POST, _MSG_GATE, dynamic_sconv, static_sconv, unit_static_sconv, _IS_COMPILED
    if _IS_COMPILED:
        return
    try:
        torch._dynamo.config.cache_size_limit = max(int(torch._dynamo.config.cache_size_limit), 32)
    except Exception:
        pass
    dynamic_sconv = _ISC.dynamic_sconv
    static_sconv = _ISS.static_sconv
    unit_static_sconv = _ISS.unit_static_sconv
    _SLIDE_PRE = _train_compiled(_sliding_attn_pre, **kw)
    _FULL_PRE = _train_compiled(_full_attn_pre, **kw)
    _SLIDE_PRE_LEX = _train_compiled(_sliding_attn_pre_lex, **kw)
    _FULL_PRE_LEX = _train_compiled(_full_attn_pre_lex, **kw)
    _ATTN_POST = _train_compiled(_attn_out_and_sconv, **kw)
    _MLP_POST = _train_compiled(_mlp_and_sconv, **kw)
    _MSG_GATE = _train_compiled(_msg_gate_fn, **kw)
    _IS_COMPILED = True


class Block(nn.Module):
    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        D, H, KV, hd, I = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"], c["inter"]
        d_rel, rel_ext, sconv = c["d_rel"], c["rel_extent"], c["sconv_kernel_size"]
        self.layer_idx = layer_idx
        self.full_attn_offset = int(c.get("full_attn_offset", 5)) % 6
        self.is_sliding = ((layer_idx % 6) != self.full_attn_offset)
        self.is_loop_layer = (c["loop_num_passes"] > 1) and (c["loop_start"] <= layer_idx < c["loop_end"])
        self.is_block_boundary = (layer_idx % c["n_layers_per_attn_res_block"] == 0)
        self.ar_reset_boundary = bool(c.get("ar_reset_boundary", True))
        self.use_sublayer_scale = bool(c.get("sublayer_scale", True))
        self.use_q_sconv = bool(c.get("use_q_sconv", False))
        self.use_canon_d = bool(c.get("use_canon_d", False))
        self.use_xsa_full = bool(c.get("use_xsa_full", False))
        self.use_fourier_fa3 = bool(c.get("use_fourier_fa3", False))
        self.fourier_near = int(c.get("fourier_near", 64))
        self.fourier_nfreq = int(c.get("fourier_nfreq", 32))
        self.H, self.KV, self.hd, self.d_rel = H, KV, hd, d_rel
        self.window = c["sliding_window_size"]
        self.rel_ext = rel_ext
        self.qk_clip = c["qk_l2_clip_threshold"]
        self.rel_clip = c["rel_l2_clip_threshold"]
        self.gate_cap = c["mlp_gate_softcap"]
        self.up_cap = c["mlp_up_softcap"]
        self.eps = c["eps"]

        if layer_idx > 0:
            if self.is_sliding:
                self.attn_res_query = nn.Parameter(torch.zeros(D))
            else:
                self.attn_res_query = nn.Parameter(torch.zeros(3, 1, D))
        else:
            self.register_parameter("attn_res_query", None)
        self.mlp_res_query = nn.Parameter(torch.zeros(D))

        if self.is_sliding:
            self.input_layernorm = nn.Parameter(torch.ones(D))
        else:
            self.q_input_layernorm = nn.Parameter(torch.ones(D))
            self.k_input_layernorm = nn.Parameter(torch.ones(D))
            self.v_input_layernorm = nn.Parameter(torch.ones(D))
        self.post_attention_layernorm = nn.Parameter(torch.ones(D))

        self.q_proj = nn.Linear(D, H * hd, bias=False)
        self.q_scale = nn.Parameter(torch.ones(H * hd))
        if self.use_q_sconv:
            self.q_sconv = nn.Parameter(torch.zeros(sconv, 1, H * hd))
        else:
            self.register_parameter("q_sconv", None)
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
        if self.use_sublayer_scale:
            self.post_attn_scale = nn.Parameter(torch.ones(D))
            self.post_mlp_scale = nn.Parameter(torch.ones(D))
        else:
            self.register_parameter("post_attn_scale", None)
            self.register_parameter("post_mlp_scale", None)

        self.gate_proj = nn.Linear(D, I, bias=False)
        self.up_proj = nn.Linear(D, I, bias=False)
        self.down_proj = nn.Linear(I, D, bias=False)
        if self.use_canon_d:
            self.canon_d_gate = nn.Parameter(torch.zeros(sconv, 1, I))
            self.canon_d_up = nn.Parameter(torch.zeros(sconv, 1, I))
        else:
            self.register_parameter("canon_d_gate", None)
            self.register_parameter("canon_d_up", None)

        if self.is_loop_layer:
            self.q_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.k_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.v_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.mlp_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        normed_blocks: list,
        messages,
        meta,
        x0: torch.Tensor = None,
        wve: torch.Tensor = None,
        ve_gate_1d: torch.Tensor = None,
        ve_bias_1d: torch.Tensor = None,
        gd: int = 32,
    ):
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, bounds_fl = meta
        if messages is None:
            qm = km = vm = mm = None
        else:
            qm, km, vm, mm = messages
        q_in, q, k, v, rel_states, sinks = _block_pre(
            self, hidden_states, normed_blocks, qm, km, vm, log_scale, same1, same2, same3,
            x0, wve, ve_gate_1d, ve_bias_1d, gd,
        )
        attn_out = _block_attn(
            self, q, k, v, rel_states, sinks, doc_start, doc_end, cu_seqlens, bounds_sl, bounds_fl
        )
        return _block_post(self, attn_out, q_in, hidden_states, normed_blocks, mm, same1, same2, same3)


def _block_pre(
    blk: Block,
    hidden_states: torch.Tensor,
    normed_blocks: list,
    qm,
    km,
    vm,
    log_scale,
    same1,
    same2,
    same3,
    x0=None,
    wve=None,
    ve_gate_1d=None,
    ve_bias_1d=None,
    gd: int = 32,
):
    dtype = hidden_states.dtype
    if blk.is_sliding:
        h_in = hidden_states if blk.attn_res_query is None else _BLOCK_AR(
            normed_blocks, hidden_states, blk.attn_res_query, blk.eps
        )
        if qm is None:
            q_in = k_in = v_in = rms_norm_f32(h_in, blk.input_layernorm, blk.eps).to(dtype)
        else:
            q_in = rms_norm_f32(blk.q_msg_gate(h_in, qm), blk.input_layernorm, blk.eps).to(dtype)
            k_in = rms_norm_f32(blk.k_msg_gate(h_in, km), blk.input_layernorm, blk.eps).to(dtype)
            v_in = rms_norm_f32(blk.v_msg_gate(h_in, vm), blk.input_layernorm, blk.eps).to(dtype)
        if wve is None:
            q, k, v, rel_states, sinks = _SLIDE_PRE(
                q_in, k_in, v_in,
                blk.q_proj.weight, blk.q_scale,
                blk.k_proj.weight, blk.k_sconv,
                blk.v_proj.weight, blk.v_sconv,
                blk.sink_proj.weight, blk.rel_linear.weight, blk.rel_scale,
                same1, same2, same3,
                blk.H, blk.KV, blk.hd, blk.d_rel, blk.qk_clip, blk.rel_clip, blk.eps,
                blk.q_sconv,
            )
        else:
            q, k, v, rel_states, sinks = _SLIDE_PRE_LEX(
                q_in, k_in, v_in, x0,
                blk.q_proj.weight, blk.q_scale,
                blk.k_proj.weight, blk.k_sconv,
                blk.v_proj.weight, blk.v_sconv,
                wve, ve_gate_1d, ve_bias_1d,
                blk.sink_proj.weight, blk.rel_linear.weight, blk.rel_scale,
                same1, same2, same3,
                blk.H, blk.KV, blk.hd, gd, blk.d_rel, blk.qk_clip, blk.rel_clip, blk.eps,
                blk.q_sconv,
            )
    else:
        if blk.attn_res_query is None:
            qh = kh = vh = hidden_states
        else:
            qh, kh, vh = _BLOCK_AR(normed_blocks, hidden_states, blk.attn_res_query, blk.eps)
        if qm is not None:
            qh = blk.q_msg_gate(qh, qm)
            kh = blk.k_msg_gate(kh, km)
            vh = blk.v_msg_gate(vh, vm)
        q_in = rms_norm_f32(qh, blk.q_input_layernorm, blk.eps).to(dtype)
        k_in = rms_norm_f32(kh, blk.k_input_layernorm, blk.eps).to(dtype)
        v_in = rms_norm_f32(vh, blk.v_input_layernorm, blk.eps).to(dtype)
        if wve is None:
            q, k, v, rel_states, sinks = _FULL_PRE(
                q_in, k_in, v_in,
                blk.q_proj.weight, blk.q_scale,
                blk.k_proj.weight, blk.k_sconv_static, blk.k_sconv_proj.weight,
                blk.v_proj.weight, blk.v_sconv_static, blk.v_sconv_proj.weight,
                blk.sink_proj.weight, blk.rel_linear.weight, blk.rel_scale,
                log_scale, same1, same2, same3,
                blk.H, blk.KV, blk.hd, blk.d_rel, blk.qk_clip, blk.rel_clip, blk.eps,
                blk.q_sconv,
            )
        else:
            q, k, v, rel_states, sinks = _FULL_PRE_LEX(
                q_in, k_in, v_in, x0,
                blk.q_proj.weight, blk.q_scale,
                blk.k_proj.weight, blk.k_sconv_static, blk.k_sconv_proj.weight,
                blk.v_proj.weight, blk.v_sconv_static, blk.v_sconv_proj.weight,
                wve, ve_gate_1d, ve_bias_1d,
                blk.sink_proj.weight, blk.rel_linear.weight, blk.rel_scale,
                log_scale, same1, same2, same3,
                blk.H, blk.KV, blk.hd, gd, blk.d_rel, blk.qk_clip, blk.rel_clip, blk.eps,
                blk.q_sconv,
            )
    return q_in, q, k, v, rel_states, sinks


_DCT_BASIS_CACHE = {}


def _projected_rel_proj(P: torch.Tensor, rel_ext: int, window: int, is_sliding: bool, near: int = 64, nfreq: int = 32) -> torch.Tensor:
    """Pure-PyTorch exact match to `inkling_attn_fourier.projected_rel_proj` for CPU/reference parity."""
    L = (min(window, rel_ext) if is_sliding else rel_ext) - near
    if L <= 0:
        return P
    F_ = min(nfreq, L)
    key = (L, F_, str(P.device))
    if key not in _DCT_BASIS_CACHE:
        w = (math.pi / float(L)) * torch.arange(F_, dtype=torch.float64, device=P.device)
        l = torch.arange(L, dtype=torch.float64, device=P.device) + 0.5
        B = torch.cos(l[:, None] * w[None, :])
        Bp = torch.linalg.pinv(B)
        _DCT_BASIS_CACHE[key] = (B.float(), Bp.float())
    B, Bp = _DCT_BASIS_CACHE[key]
    Pm = B @ (Bp @ P[near : near + L].float())
    return torch.cat([P[:near].float(), Pm, P[near + L :].float()], dim=0).to(P.dtype)


def _block_attn(blk: Block, q, k, v, rel_states, sinks, doc_start, doc_end, cu_seqlens, bounds_sl, bounds_fl):
    if blk.use_fourier_fa3:
        if _HAS_TRITON and _IAFOUR is not None and q.is_cuda:
            _IAFOUR.FourierCfg.NEAR = blk.fourier_near
            _IAFOUR.FourierCfg.NFREQ = blk.fourier_nfreq
            out = _IAFOUR.inkling_attn_fourier(
                q, k, v, rel_states, blk.rel_proj.weight, sinks,
                doc_start, doc_end, blk.is_sliding, blk.window, blk.rel_ext,
            )
        else:
            P_eff = _projected_rel_proj(
                blk.rel_proj.weight, blk.rel_ext, blk.window, blk.is_sliding,
                near=blk.fourier_near, nfreq=blk.fourier_nfreq,
            )
            out = inkling_attn_ref(
                q, k, v, rel_states, P_eff, sinks,
                cu_seqlens, blk.is_sliding, blk.window, blk.rel_ext,
            )
    elif _HAS_TRITON and _ISBA is not None and (q.is_cuda or os.environ.get("TRITON_INTERPRET") == "1"):
        out = _ISBA.inkling_split_band_attn(
            q, k, v, rel_states, blk.rel_proj.weight, sinks,
            doc_start, doc_end, blk.is_sliding, blk.window, blk.rel_ext,
        )
    elif _HAS_TRITON and _IAF is not None and q.is_cuda:
        out = _IAF.inkling_attn_fused(
            q, k, v, rel_states, blk.rel_proj.weight, sinks,
            doc_start, doc_end, blk.is_sliding, blk.window, blk.rel_ext,
        )
    else:
        out = inkling_attn_ref(
            q, k, v, rel_states, blk.rel_proj.weight, sinks,
            cu_seqlens, blk.is_sliding, blk.window, blk.rel_ext,
        )
    if blk.use_xsa_full and (not blk.is_sliding):
        # Exclusive Self-Attention (arXiv:2603.09078): v is unweighted_rms_norm_f32 -> ||v||_2^2 == hd
        v_rep = v.repeat_interleave(blk.H // blk.KV, dim=1).float()
        ao_f = out.float()
        dot = (ao_f * v_rep).sum(dim=-1, keepdim=True) / float(blk.hd)
        out = (ao_f - dot * v_rep).to(out.dtype)
    return out


def _block_post(blk: Block, attn_out, q_in, block_residual, normed_blocks: list, mm, same1, same2, same3):
    dtype = block_residual.dtype
    a_f32 = _ATTN_POST(
        attn_out, q_in, blk.o_gate_proj.weight, blk.o_proj.weight,
        blk.post_attn_sconv, same1, same2, same3, blk.post_attn_scale,
    )
    if blk.is_block_boundary:
        normed_br = unweighted_rms_norm_f32(block_residual, blk.eps).to(dtype)
        mlp_blocks = [*normed_blocks, normed_br]
        residual = a_f32 if blk.ar_reset_boundary else (block_residual.float() + a_f32)
    else:
        normed_br = None
        mlp_blocks = normed_blocks
        residual = block_residual.float() + a_f32

    m_in = _BLOCK_AR(mlp_blocks, residual, blk.mlp_res_query, blk.eps)
    if mm is not None:
        m_in = blk.mlp_msg_gate(m_in, mm)
    m_f32 = _MLP_POST(
        m_in, blk.post_attention_layernorm,
        blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight,
        blk.post_mlp_sconv, same1, same2, same3, blk.gate_cap, blk.up_cap, blk.eps,
        blk.post_mlp_scale, blk.canon_d_gate, blk.canon_d_up,
    )
    return (residual + m_f32).to(dtype), normed_br


def split_checkpoint_block(
    blk: Block,
    hidden_states: torch.Tensor,
    normed_blocks: list,
    messages,
    meta,
    x0=None,
    wve=None,
    ve_gate_1d=None,
    ve_bias_1d=None,
    gd: int = 32,
):
    """Split loop checkpointing (`sr-71/d-inkling-ckpt`, `nanotb/311`): checkpoints `_block_pre` and `_block_post`
    while keeping `_block_attn`'s saved tensors, cutting attention fwds/step 42 -> 24 with 0.0 bitwise diff.
    """
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, bounds_fl = meta
    if messages is None:
        qm = km = vm = mm = None
    else:
        qm, km, vm, mm = messages
    q_in, q, k, v, rel_states, sinks = grad_ckpt(
        _block_pre, blk, hidden_states, normed_blocks, qm, km, vm, log_scale, same1, same2, same3,
        x0, wve, ve_gate_1d, ve_bias_1d, gd,
        use_reentrant=False,
    )
    attn_out = _block_attn(
        blk, q, k, v, rel_states, sinks, doc_start, doc_end, cu_seqlens, bounds_sl, bounds_fl
    )
    return grad_ckpt(
        _block_post, blk, attn_out, q_in, hidden_states, normed_blocks, mm, same1, same2, same3,
        use_reentrant=False,
    )


class Inkling2Mini(nn.Module):
    def __init__(self, c=INKLING_CONFIG, init_weights: bool = True):
        super().__init__()
        self.c = dict(INKLING_CONFIG)
        if "d_rel" in c and "rel_l2_clip_threshold" not in c:
            self.c["rel_l2_clip_threshold"] = 2.0 * math.sqrt(float(c["d_rel"]))
        if "head_dim" in c and "qk_l2_clip_threshold" not in c:
            self.c["qk_l2_clip_threshold"] = 2.0 * math.sqrt(float(c["head_dim"]))
        if "mlp_dim" in c and "inter" not in c:
            self.c["inter"] = int(c["mlp_dim"])
        self.c.update(c)
        self.c["arch"] = "inkling2_mini"
        assert self.c["loop_num_passes"] >= 1
        assert 0 <= self.c["loop_start"] <= self.c["loop_end"] <= self.c["layers"]
        if self.c["loop_num_passes"] > 1:
            assert self.c["loop_start"] > 0 and self.c["loop_start"] % self.c["n_layers_per_attn_res_block"] == 0
            assert self.c["loop_end"] > self.c["loop_start"]
            assert self.c["loop_end"] % self.c["n_layers_per_attn_res_block"] == 0
        D = self.c["hidden"]
        KV, hd = self.c["kv_heads"], self.c["head_dim"]
        EKV = KV * hd
        L = self.c["layers"]
        ls, le, np_ = self.c["loop_start"], self.c["loop_end"], self.c["loop_num_passes"]
        bsz = self.c["n_layers_per_attn_res_block"]
        num_loop = le - ls

        self.embed = nn.Embedding(self.c["vocab"], D)
        self.embed_norm = nn.Parameter(torch.ones(D))
        self.use_smear = bool(self.c.get("use_smear", True))
        if self.use_smear:
            # 1D parameter shape [D] + [1] so ShardedInklingMuonH routes both cleanly into non_2d Adam (wd=0.0)
            self.smear_proj = nn.Parameter(torch.zeros(D))
            self.smear_bias = nn.Parameter(torch.tensor([-2.0]))
        else:
            self.register_parameter("smear_proj", None)
            self.register_parameter("smear_bias", None)

        self.layers = nn.ModuleList([Block(self.c, i) for i in range(L)])
        if np_ > 1 and num_loop > 0:
            self.message_queries = nn.Parameter(torch.zeros(num_loop, 4, D))
        else:
            self.register_parameter("message_queries", None)
        self.final_input_query = nn.Parameter(torch.zeros(D))
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, self.c["vocab"], bias=False)
        self.emb_drop_p = float(self.c.get("emb_drop", 0.0))
        self.register_buffer("surface_rows", None, persistent=False)
        self.register_buffer("head_surface_rows", None, persistent=False)
        self.use_head_bias = bool(self.c.get("use_head_bias", False))
        if self.use_head_bias:
            self.register_buffer("head_bias", torch.zeros(self.c["vocab"], dtype=torch.float32), persistent=True)
        else:
            self.register_buffer("head_bias", None, persistent=False)

        # Optional Canonical-Surface Hydra {2,3}-gram depth-source memory for BlockAttnRes
        self.use_hydra = bool(self.c.get("use_hydra", False))
        if self.use_hydra:
            self.hydra_R = int(self.c.get("hydra_R", 4093))
            self.hydra_d = int(self.c.get("hydra_d", 32))
            self.hydra_emb = nn.ModuleList([nn.Embedding(self.hydra_R, self.hydra_d) for _ in range(4)])
            self.hydra_proj = nn.Linear(4 * self.hydra_d, D, bias=False)
            self.register_buffer("hydra_canon_lut", torch.arange(self.c["vocab"], dtype=torch.int32), persistent=True)
        else:
            self.hydra_emb = None
            self.hydra_proj = None
            self.register_buffer("hydra_canon_lut", None, persistent=False)
        self._ws_dirty = True
        self._compile_disabled = False

        self.lexmix_mode = str(self.c.get("lexmix_mode", "boundary8"))
        self.lexmix_gd = min(int(self.c.get("lexmix_gate_dim", 32)), D)
        self.lexmix_gate_bias = float(self.c.get("lexmix_gate_bias", -1.5))
        self.pre_ve_map = [-1] * ls
        self.core_ve_map = [[-1] * num_loop for _ in range(np_)]
        self.post_ve_map = [-1] * (L - le)
        nxt = 0
        if self.lexmix_mode == "boundary8":
            for l in range(ls):
                if (l + 1) % bsz == 0:
                    self.pre_ve_map[l] = nxt
                    nxt += 1
            for p in range(np_):
                for li in range(num_loop):
                    if (ls + li + 1) % bsz == 0:
                        self.core_ve_map[p][li] = nxt
                        nxt += 1
            for li in range(L - le):
                if (le + li + 1) % bsz == 0:
                    self.post_ve_map[li] = nxt
                    nxt += 1
        elif self.lexmix_mode == "tied4":
            for l in range(ls):
                if (l + 1) % bsz == 0:
                    self.pre_ve_map[l] = nxt
                    nxt += 1
            for li in range(num_loop):
                if (ls + li + 1) % bsz == 0:
                    for p in range(np_):
                        self.core_ve_map[p][li] = nxt
                    nxt += 1
            for li in range(L - le):
                if (le + li + 1) % bsz == 0:
                    self.post_ve_map[li] = nxt
                    nxt += 1
        elif self.lexmix_mode == "full4":
            _fa_off = int(self.c.get("full_attn_offset", 5)) % 6
            for l in range(ls):
                if (l % 6) == _fa_off:
                    self.pre_ve_map[l] = nxt
                    nxt += 1
            for p in range(np_):
                for li in range(num_loop):
                    if ((ls + li) % 6) == _fa_off:
                        self.core_ve_map[p][li] = nxt
                        nxt += 1
            for li in range(L - le):
                if ((le + li) % 6) == _fa_off:
                    self.post_ve_map[li] = nxt
                    nxt += 1
        elif self.lexmix_mode not in ("none", "", "off", "0"):
            raise ValueError(f"Unknown lexmix_mode: {self.lexmix_mode!r}")

        self.num_ve = nxt
        if nxt > 0:
            self.ve_projs = nn.ModuleList([nn.Linear(D, EKV, bias=False) for _ in range(nxt)])
            self.ve_gates_1d = nn.ParameterList([nn.Parameter(torch.zeros(KV * self.lexmix_gd)) for _ in range(nxt)])
            self.ve_biases_1d = nn.ParameterList(
                [nn.Parameter(torch.full((KV,), self.lexmix_gate_bias)) for _ in range(nxt)]
            )
        else:
            self.ve_projs = None
            self.ve_gates_1d = None
            self.ve_biases_1d = None

        if init_weights and self.embed.weight.device.type != "meta":
            self.init_weights(1337)

    def mark_weights_dirty(self):
        self._ws_dirty = True

    def disable_compile(self):
        self._compile_disabled = True

    def set_dropout(self, emb_p: float = 0.0):
        self.emb_drop_p = max(0.0, float(emb_p))

    def embed_tokens(self, ids: torch.Tensor) -> torch.Tensor:
        rows = getattr(self, "surface_rows", None)
        if rows is None or rows.numel() == 0:
            return self.embed(ids)
        import lexical as LEX
        return LEX.embed(ids, self.embed.weight, rows)

    def get_lm_head_weight(self) -> torch.Tensor:
        rows = getattr(self, "head_surface_rows", None)
        if rows is None or rows.numel() == 0:
            return self.lm_head.weight
        import lexical as LEX
        return LEX.compose_vocab(self.lm_head.weight, rows)

    @torch.no_grad()
    def fold_surface_rows(self):
        import lexical as LEX
        if getattr(self, "surface_rows", None) is not None and self.surface_rows.numel() > 0:
            LEX.fold_surface_rows_(self.embed.weight.data, self.surface_rows)
            self.surface_rows = None
        if getattr(self, "head_surface_rows", None) is not None and self.head_surface_rows.numel() > 0:
            LEX.fold_surface_rows_(self.lm_head.weight.data, self.head_surface_rows)
            self.head_surface_rows = None

    @torch.no_grad()
    def init_weights(self, seed: int = 1337):
        dev = self.embed.weight.device
        g = torch.Generator(device="cpu").manual_seed(int(seed))

        def tn(shape):
            t = torch.empty(shape, dtype=torch.float32)
            nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g)
            return t.to(dev)

        D = self.c["hidden"]
        sconv_std = self.c.get("sconv_init_std", 0.02)
        a_scale_init = float(self.c.get("attn_out_scale_init", 2.0))
        m_scale_init = float(self.c.get("mlp_out_scale_init", 0.5))
        z = tn(self.embed.weight.shape)
        self.embed.weight.copy_(z / D)
        if bool(self.c.get("indep_head", True)):
            z_head = tn(self.lm_head.weight.shape)
            self.lm_head.weight.copy_(z_head / math.sqrt(D))
        else:
            self.lm_head.weight.copy_(z / math.sqrt(D))

        self.embed_norm.fill_(1.0)
        if self.use_smear:
            self.smear_proj.zero_()
            self.smear_bias.fill_(-2.0)
        self.norm.fill_(1.0)
        self.final_input_query.zero_()
        if self.message_queries is not None:
            self.message_queries.zero_()

        down_r_scale = float(self.c.get("mlp_down_radius_scale", 1.0))
        for blk in self.layers:
            for m in blk.modules():
                if isinstance(m, nn.Linear):
                    m.weight.copy_(tn(m.weight.shape) / math.sqrt(m.weight.shape[1]))
            if down_r_scale != 1.0:
                blk.down_proj.weight.mul_(down_r_scale)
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
            if blk.post_attn_scale is not None:
                blk.post_attn_scale.fill_(a_scale_init)
            if blk.post_mlp_scale is not None:
                blk.post_mlp_scale.fill_(m_scale_init)

        if self.ve_projs is not None:
            g2 = torch.Generator(device="cpu").manual_seed(int(seed) + 77777)
            for lin in self.ve_projs:
                t = torch.empty(lin.weight.shape, dtype=torch.float32)
                nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g2)
                lin.weight.copy_(t.to(dev) / math.sqrt(lin.weight.shape[1]))
            for gp in self.ve_gates_1d:
                gp.zero_()
            for bp in self.ve_biases_1d:
                bp.fill_(self.lexmix_gate_bias)
        if self.use_hydra:
            g3 = torch.Generator(device="cpu").manual_seed(int(seed) + 99991)
            for emb in self.hydra_emb:
                t = torch.empty(emb.weight.shape, dtype=torch.float32)
                nn.init.trunc_normal_(t, 0.0, 0.02, -0.06, 0.06, generator=g3)
                emb.weight.copy_(t.to(dev))
            self.hydra_proj.weight.zero_()
        for blk in self.layers:
            if blk.q_sconv is not None:
                blk.q_sconv.zero_()
            if blk.canon_d_gate is not None:
                blk.canon_d_gate.zero_()
                blk.canon_d_up.zero_()
        self._ws_dirty = True

    def reset_parameters(self, seed: int = 1337):
        return self.init_weights(seed=seed)

    def param_counts(self):
        total = sum(p.numel() for p in self.parameters())
        emb = self.embed.weight.numel()
        head = self.lm_head.weight.numel()
        non_emb = total - emb - head
        loop_s, loop_e, n_passes = self.c["loop_start"], self.c["loop_end"], self.c["loop_num_passes"]
        loop_layer_params = sum(p.numel() for blk in self.layers[loop_s:loop_e] for p in blk.parameters())
        mq_numel = self.message_queries.numel() if self.message_queries is not None else 0
        msg_gate_params = sum(
            p.numel()
            for blk in self.layers[loop_s:loop_e]
            if getattr(blk, "is_loop_layer", False)
            for g in (blk.q_msg_gate, blk.k_msg_gate, blk.v_msg_gate, blk.mlp_msg_gate)
            for p in g.parameters()
        )
        logical_non_emb = (
            (non_emb - msg_gate_params - mq_numel)
            + max(0, n_passes - 1) * (loop_layer_params + mq_numel)
        )
        return dict(
            total_params=total,
            embed_params=emb,
            lm_head_params=head,
            embed_plus_head_params=emb + head,
            non_embed_params=non_emb,
            active_non_embed_params=non_emb,
            logical_non_embed_activations=logical_non_emb,
            num_lexmix_visits=int(self.num_ve),
            use_smear=bool(self.use_smear),
        )

    def _ve_args(self, ve_idx: int, x0: torch.Tensor):
        if ve_idx < 0 or self.ve_projs is None:
            return None, None, None, None, self.lexmix_gd
        return (
            x0,
            self.ve_projs[ve_idx].weight,
            self.ve_gates_1d[ve_idx],
            self.ve_biases_1d[ve_idx],
            self.lexmix_gd,
        )

    def hidden(
        self,
        ids: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int = 0,
        num_passes=None,
        neftune_eta: float = 0.0,
    ):
        """ids [N] (flattened windows) -> final-normed hidden states [N, D] in bf16 (cuda) or fp32 (cpu)."""
        ids_flat = ids.reshape(-1)
        n_passes = self.c["loop_num_passes"] if num_passes is None else int(num_passes)
        eps = self.c["eps"]
        n_toks = ids_flat.numel()
        doc_start, doc_end, log_scale, same1, same2, same3 = build_doc_meta(
            cu_seqlens, n_toks, self.c["log_scaling_n_floor"], self.c["log_scaling_alpha"]
        )
        doc_start._sr48_pack = {}
        bounds_sl = None
        bounds_fl = None
        meta = (doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, bounds_fl)

        x_emb = self.embed_tokens(ids_flat)
        if self.training and neftune_eta > 0.0:
            rms = x_emb.detach().float().pow(2).mean().add(1e-6).sqrt()
            x_emb = x_emb + (torch.rand_like(x_emb) * 2.0 - 1.0) * (float(neftune_eta) * rms).to(x_emb.dtype)
        if self.training and self.emb_drop_p > 0.0:
            x_emb = F.dropout(x_emb, p=self.emb_drop_p, training=True)
        hidden_states = rms_norm(x_emb, self.embed_norm, eps).to(torch.bfloat16)
        if self.use_smear and n_toks > 1:
            g_sm = 0.20 * torch.sigmoid(
                F.linear(hidden_states, self.smear_proj.unsqueeze(0).to(hidden_states.dtype)).float()
                + self.smear_bias.float()
            )
            prev_h = F.pad((hidden_states[:-1].float() * same1), (0, 0, 1, 0))
            hidden_states = ((1.0 - g_sm) * hidden_states.float() + g_sm * prev_h).to(hidden_states.dtype)
        x0 = hidden_states
        normed_blocks: list = []
        if self.use_hydra:
            normed_blocks.append(self._compute_hydra_source(ids_flat, same1, same2, hidden_states.dtype, eps))

        loop_start, loop_end = self.c["loop_start"], self.c["loop_end"]

        for li, blk in enumerate(self.layers[:loop_start]):
            x0_a, wve, g1d, b1d, gd = self._ve_args(self.pre_ve_map[li], x0)
            new_h, nbr = blk(hidden_states, normed_blocks, None, meta, x0_a, wve, g1d, b1d, gd)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        pre_loop_hidden = hidden_states
        pre_loop_blocks = list(normed_blocks)
        num_pre_loop_blocks = len(pre_loop_blocks)
        ckpt_above = int(self.c.get("ckpt_above_nloc", 0))
        use_ckpt = (
            torch.is_grad_enabled()
            and bool(self.c.get("checkpoint_loop", True))
            and (ckpt_above <= 0 or n_toks > ckpt_above)
        )
        use_split_ckpt = use_ckpt and bool(self.c.get("split_checkpoint_loop", True))

        p0_map = self.core_ve_map[0] if len(self.core_ve_map) > 0 else None
        for li, blk in enumerate(self.layers[loop_start:loop_end]):
            ve_idx = p0_map[li] if p0_map is not None else -1
            x0_a, wve, g1d, b1d, gd = self._ve_args(ve_idx, x0)
            if use_split_ckpt:
                new_h, nbr = split_checkpoint_block(
                    blk, hidden_states, normed_blocks, None, meta, x0_a, wve, g1d, b1d, gd
                )
            elif use_ckpt:
                new_h, nbr = grad_ckpt(
                    blk, hidden_states, normed_blocks, None, meta, x0_a, wve, g1d, b1d, gd,
                    use_reentrant=False,
                )
            else:
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta, x0_a, wve, g1d, b1d, gd)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        for p_idx in range(1, n_passes):
            prev_blocks = normed_blocks[num_pre_loop_blocks + 1:]
            prev_hidden = hidden_states
            hidden_states = pre_loop_hidden
            normed_blocks = list(pre_loop_blocks)
            all_msgs = message_attn_res_all(prev_blocks, prev_hidden, self.message_queries, eps)
            pmap = self.core_ve_map[min(p_idx, len(self.core_ve_map) - 1)] if len(self.core_ve_map) > 0 else None
            for li, blk in enumerate(self.layers[loop_start:loop_end]):
                msgs_i = all_msgs[li].unbind(0)
                ve_idx = pmap[li] if pmap is not None else -1
                x0_a, wve, g1d, b1d, gd = self._ve_args(ve_idx, x0)
                if use_split_ckpt:
                    new_h, nbr = split_checkpoint_block(
                        blk, hidden_states, normed_blocks, msgs_i, meta, x0_a, wve, g1d, b1d, gd
                    )
                elif use_ckpt:
                    new_h, nbr = grad_ckpt(
                        blk, hidden_states, normed_blocks, msgs_i, meta, x0_a, wve, g1d, b1d, gd,
                        use_reentrant=False,
                    )
                else:
                    new_h, nbr = blk(hidden_states, normed_blocks, msgs_i, meta, x0_a, wve, g1d, b1d, gd)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

        for li, blk in enumerate(self.layers[loop_end:]):
            x0_a, wve, g1d, b1d, gd = self._ve_args(self.post_ve_map[li], x0)
            new_h, nbr = blk(hidden_states, normed_blocks, None, meta, x0_a, wve, g1d, b1d, gd)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        final_h = _BLOCK_AR(normed_blocks, hidden_states, self.final_input_query, eps)
        out_dt = (
            torch.bfloat16
            if (hidden_states.is_cuda or os.environ.get("NANOTB_CPU_BF16_TEST", "0") == "1")
            else torch.float32
        )
        return rms_norm_f32(final_h, self.norm, eps).to(out_dt)

    def _compute_hydra_source(
        self,
        ids_flat: torch.Tensor,
        same1: torch.Tensor,
        same2: torch.Tensor,
        out_dtype: torch.dtype,
        eps: float,
    ) -> torch.Tensor:
        c0 = self.hydra_canon_lut[ids_flat].to(torch.int64) if self.hydra_canon_lut is not None else ids_flat.to(torch.int64)
        n = c0.numel()
        c1 = torch.zeros_like(c0)
        c2 = torch.zeros_like(c0)
        if n > 1:
            c1[1:] = c0[:-1] * same1.squeeze(-1).to(torch.int64)
        if n > 2:
            c2[2:] = c0[:-2] * same2.squeeze(-1).to(torch.int64)
        R = self.hydra_R
        h2a = ((c0 * 1000003) ^ (c1 * 9176 + 17)) % R
        h2b = ((c0 * 7919) ^ (c1 * 104729 + 31)) % R
        h3a = ((c0 * 1000003) ^ (c1 * 9176) ^ (c2 * 15485863 + 53)) % R
        h3b = ((c0 * 7919) ^ (c1 * 104729) ^ (c2 * 32452843 + 97)) % R
        cat = torch.cat(
            [self.hydra_emb[0](h2a), self.hydra_emb[1](h2b), self.hydra_emb[2](h3a), self.hydra_emb[3](h3b)],
            dim=-1,
        )
        cat_n = unweighted_rms_norm_f32(cat, eps).to(self.hydra_proj.weight.dtype)
        return self.hydra_proj(cat_n).to(out_dtype)

    def forward(self, ids: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int = 0):
        h = self.hidden(ids, cu_seqlens, max_seqlen)
        W = self.get_lm_head_weight().to(h.dtype)
        logits = F.linear(h, W).float()
        if self.head_bias is not None:
            logits = logits + self.head_bias.float()
        return logits
