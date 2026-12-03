"""6-Kernel SM90 Faithful Inkling 2 Mini Trunk (Looped & Unlooped) + SmearGate + DualSurface (`sr-64/exp09`).

Combines `/opt/start/arch/inkling_2_mini/model.py` (Thinking Machines Lab `Inkling-2-Mini`, Apache-2.0) with:
  1. `inkling_static_sconv.patch` (`sr-54/d-inkling-static-sconv@227490d8`): zero-spill SM90 Triton 4-tap `static_sconv`
     (`88` fwd + `88` bwd calls/step, `STACK: 0`, zero `F.pad` allocations).
  2. `inkling_dyn_sconv.patch` (`sr-56/d-inkling-msggate-dynsconv@05cb943c`): single-kernel SM90 Triton 4-tap `dynamic_sconv`
     with zero `[4, N, C]` HBM temporaries.
  3. `inkling_msg_gate.patch` + `patch_ckpt` (`sr-56/d-inkling-msggate-dynsconv@05cb943c`): fused SM90 Triton `MessageGate`
     + shared-`h_in` QKV GEMM + post-gate `RMSNorm` (`0` `[N, 2D]` `torch.cat` allocs, `0` skinny FP32 SGEMMs).
  4. `inkling_attnres.block_attn_res` (`sr-71/d-inkling-attnres@e3821f79`): fused Triton `BlockAttnRes` + in-place
     `message_attn_res_all` (`1.156x` step, `1.37x` score, `-27%` peak HBM).
  5. `inkling_split_band_attn.patch` (`sr-48/inkling2-block-full32k@9fa2cb79`, built on `sr-72/d-inkling-attn@e5a7bec9`):
     algebraic Split-Band RelLag-1024 Triton + Hopper FlashAttention far-band (`3.4x` 1-doc `Full-32K`).
  6. `inkling_ckpt.patch` (`sr-71/d-inkling-ckpt@75067854`): split-attention loop checkpointing (`42 -> 24` attn fwds/step).
  7. Unlooped `loop_num_passes == 1` dead-parameter pruning (`0` dead `MessageGate`/`message_queries` params, `NONE_GRADS==[]`),
     `<eos>`- & `cu_seqlens`-isolated `BlockAttnRes` Anchor Bigram `Smear` (`#07fe188`, `-0.04172` BPB `2/2` seeds),
     independent `lm_head` init (`#33e57c7`), and compile-away `DualSurface` (`lexical.py`, `0.000s` eval overhead).
"""
import contextlib
import math
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _orig_grad_ckpt

import lexical as LEX

try:
    import triton  # noqa: F401
    import triton.language as tl  # noqa: F401
    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False

grad_ckpt = _orig_grad_ckpt

BOS_ID, EOS_ID = 128000, 128001

CONFIG = dict(
    arch="inkling2",
    vocab=32768,
    bos_id=BOS_ID,
    eos_id=EOS_ID,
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
    checkpoint_loop=True,
    sublayer_scale=True,
    attn_out_scale_init=2.0,
    mlp_out_scale_init=0.5,
    full_attn_every=6,
    use_k_rmsnorm=False,
    use_canon_d=True,
    use_canon_q=False,
    use_canon_qd=False,
    q_canon_only=False,
    use_boundary_msar=False,
    use_x0_mlp=False,
    use_hydra_mem=False,
    hydra_fixed=False,
    use_hydra_out_gate=False,
    use_hydra_out=False,
    hydra_out_rows=16384,
    hydra_out_dim=64,
    hydra_out_4gram=True,
    hydra_out_crt_k=4,
    hydra_out_gate_init=0.25,
    use_id_inv_tau=False,
    use_readout_cal2=False,
    id_inv_tau_big_buckets=16381,
    hydra_ngram_rows=4096,
    hydra_ngram_dim=160,
    unloop_ckpt_layers=28,
    unloop_ckpt_ld=28000,
    quiet_msg_gate=True,
    use_smear=True,
    indep_head_init=True,
    emb_drop=0.0,
    eps=1e-6,
    seq_len=32768,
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


def doc_boundaries(ids_2d: torch.Tensor, eos_id: int = EOS_ID):
    """ids [B, T] (CPU or GPU) -> cu_seqlens int32 over flattened B*T tokens (new doc at window start and after eos_id)."""
    B, T = ids_2d.shape
    if B * T == 0:
        return torch.zeros((1,), dtype=torch.int32, device=ids_2d.device), 0
    starts = torch.zeros(B, T, dtype=torch.bool, device=ids_2d.device)
    starts[:, 0] = True
    if T > 1 and eos_id is not None and int(eos_id) >= 0:
        starts[:, 1:] = ids_2d[:, :-1] == int(eos_id)
    pos = torch.nonzero(starts.flatten()).flatten().to(torch.int32)
    cu = torch.cat([pos, torch.tensor([B * T], dtype=torch.int32, device=ids_2d.device)])
    max_len = int((cu[1:] - cu[:-1]).max().item())
    return cu, max_len


def _orig_build_doc_meta(cu_seqlens: torch.Tensor, n_tokens: int, n_floor: int, alpha: float):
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


build_doc_meta = _orig_build_doc_meta


def static_sconv(x: torch.Tensor, w3: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor):
    """4-tap causal depthwise conv + scaled residual `(conv(x) + x) / sqrt(5)`, isolated at document boundaries."""
    xf = x.float()
    wf = w3.squeeze(1).float()
    y = xf * wf[0]
    if xf.shape[0] > 1:
        y = y + F.pad(xf[:-1] * same1, (0, 0, 1, 0)) * wf[1]
    if xf.shape[0] > 2:
        y = y + F.pad(xf[:-2] * same2, (0, 0, 2, 0)) * wf[2]
    if xf.shape[0] > 3:
        y = y + F.pad(xf[:-3] * same3, (0, 0, 3, 0)) * wf[3]
    return ((y + xf) * (1.0 / math.sqrt(5.0))).to(x.dtype)


def _orig_dynamic_sconv(
    x: torch.Tensor,
    dyn_in: torch.Tensor,
    static_w3: torch.Tensor,
    w_proj: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    num_heads: int,
):
    """4-tap dynamic causal short conv `(dyn_conv(x, dyn_in) + x) / sqrt(9)` for full-attention K/V, isolated per doc."""
    N, C = x.shape
    hd = C // num_heads
    xf = x.float()
    dyn_w = F.linear(dyn_in.to(torch.bfloat16), w_proj.to(torch.bfloat16)).float().view(N, num_heads, 1, 4)
    st_w = static_w3.squeeze(1).float().T.view(1, num_heads, hd, 4)
    w = (st_w + dyn_w).permute(3, 0, 1, 2).reshape(4, N, C)
    y = xf * w[0]
    if N > 1:
        y = y + F.pad(xf[:-1] * same1, (0, 0, 1, 0)) * w[1]
    if N > 2:
        y = y + F.pad(xf[:-2] * same2, (0, 0, 2, 0)) * w[2]
    if N > 3:
        y = y + F.pad(xf[:-3] * same3, (0, 0, 3, 0)) * w[3]
    return ((y + xf) * (1.0 / 3.0)).to(x.dtype)


dynamic_sconv = _orig_dynamic_sconv
_InklingTritonAttn = None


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
    """`Inkling2LoopMessageAttentionResidual` with in-place accumulation (`sr-71/d-inkling-attnres`)."""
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


_BLOCK_AR = _block_attn_res_impl
_MSG_GATE = _msg_gate_fn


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
    q_sconv_w: torch.Tensor | None = None,
):
    N = q_in.shape[0]
    q_clip_abs = abs(qk_clip)
    q_raw = F.linear(q_in, wq.to(torch.bfloat16))
    if q_sconv_w is not None:
        q_raw = static_sconv(q_raw, q_sconv_w, same1, same2, same3)
        q_scale_eff = q_scale.view(H, hd) * math.sqrt(5.0)
    else:
        q_scale_eff = q_scale.view(H, hd)
    q = scaled_l2_clip(q_raw.view(N, H, hd), q_scale_eff, q_clip_abs)

    k_raw = F.linear(k_in, wk.to(torch.bfloat16))
    k_conv = static_sconv(k_raw, k_sconv_w, same1, same2, same3).view(N, KV, hd)
    k = unweighted_rms_norm_f32(k_conv, eps).to(q_in.dtype) if qk_clip < 0.0 else l2_clip(k_conv, q_clip_abs)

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
    q_sconv_w: torch.Tensor | None = None,
):
    N = q_in.shape[0]
    ls = log_scale[:, None, None]
    q_clip_abs = abs(qk_clip)
    q_raw = F.linear(q_in, wq.to(torch.bfloat16))
    if q_sconv_w is not None:
        q_raw = static_sconv(q_raw, q_sconv_w, same1, same2, same3)
        q_scale_eff = q_scale.view(H, hd) * math.sqrt(5.0)
    else:
        q_scale_eff = q_scale.view(H, hd)
    q = (scaled_l2_clip(q_raw.view(N, H, hd), q_scale_eff, q_clip_abs).float() * ls).to(q_in.dtype)

    k_raw = F.linear(k_in, wk.to(torch.bfloat16))
    k_conv = dynamic_sconv(k_raw, k_in, k_static_w, k_wproj, same1, same2, same3, KV).view(N, KV, hd)
    k = unweighted_rms_norm_f32(k_conv, eps).to(q_in.dtype) if qk_clip < 0.0 else l2_clip(k_conv, q_clip_abs)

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
    pa_scale: torch.Tensor | None = None,
):
    N = q_in.shape[0]
    gate = torch.sigmoid(F.linear(q_in, wo_gate.to(torch.bfloat16)).float())
    gated = (attn_out.reshape(N, -1).float() * gate).to(q_in.dtype)
    proj = F.linear(gated, wo.to(torch.bfloat16))
    res = static_sconv(proj, pa_sconv_w, same1, same2, same3).float()
    return res * pa_scale.float() if pa_scale is not None else res


class _GateUp(torch.autograd.Function):
    """Forward-only `[wg; wu]` GEMM pack (`sr-54`, 0 state diffs vs independent LinearBackward)."""

    @staticmethod
    def forward(ctx, h, wg, wu):
        buf = torch.cat((wg, wu))
        gu = F.linear(h, buf)
        ctx.save_for_backward(h, wg, wu)
        return gu.split((wg.size(0), wu.size(0)), dim=1)

    @staticmethod
    def backward(ctx, dg, du):
        h, wg, wu = ctx.saved_tensors
        dg, du = dg.contiguous(), du.contiguous()
        return (du @ wu) + (dg @ wg), dg.T @ h, du.T @ h


def _mlp_and_sconv_prenormed(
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
    pm_scale: torch.Tensor | None = None,
    mlp_gate_sconv_w: torch.Tensor | None = None,
    mlp_up_sconv_w: torch.Tensor | None = None,
    x0_norm: torch.Tensor | None = None,
    x0_gate: torch.Tensor | None = None,
    doc_start: torch.Tensor | None = None,
):
    act_dt = h.dtype
    if x0_gate is not None and x0_norm is not None:
        h = (h.float() + x0_gate.float() * x0_norm.float()).to(act_dt)
    gate_raw, up_raw = _GateUp.apply(h, wg.to(act_dt), wu.to(act_dt))
    if mlp_gate_sconv_w is not None and mlp_up_sconv_w is not None and doc_start is not None:
        act = canond_swiglu(gate_raw, up_raw, mlp_gate_sconv_w, mlp_up_sconv_w, doc_start, gate_cap, up_cap).to(act_dt)
    else:
        if mlp_gate_sconv_w is not None:
            gate = static_sconv(gate_raw, mlp_gate_sconv_w, same1, same2, same3).float() * math.sqrt(5.0)
        else:
            gate = gate_raw.float()
        if mlp_up_sconv_w is not None:
            up = static_sconv(up_raw, mlp_up_sconv_w, same1, same2, same3).float() * math.sqrt(5.0)
        else:
            up = up_raw.float()
        act = (softcap(gate, gate_cap) * torch.sigmoid(gate) * softcap(up, up_cap)).to(act_dt)
    out = F.linear(act, wd.to(act_dt))
    res = static_sconv(out, pm_sconv_w, same1, same2, same3).float()
    return res * pm_scale.float() if pm_scale is not None else res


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
    pm_scale: torch.Tensor | None = None,
    mlp_gate_sconv_w: torch.Tensor | None = None,
    mlp_up_sconv_w: torch.Tensor | None = None,
    x0_norm: torch.Tensor | None = None,
    x0_gate: torch.Tensor | None = None,
    doc_start: torch.Tensor | None = None,
):
    h = rms_norm_f32(mlp_in_f32, ln_w, eps).to(torch.bfloat16)
    return _mlp_and_sconv_prenormed(
        h, wg, wu, wd, pm_sconv_w, same1, same2, same3, gate_cap, up_cap,
        pm_scale, mlp_gate_sconv_w, mlp_up_sconv_w, x0_norm, x0_gate, doc_start,
    )


def _block_ar_ln_fallback(normed_blocks, partial, query, ln_w, eps, out_dt):
    if query is None:
        return rms_norm_f32(partial, ln_w, eps).to(out_dt)
    h = _BLOCK_AR(normed_blocks, partial, query, eps)
    return rms_norm_f32(h, ln_w, eps).to(out_dt)


def _block_ar_ln3_fallback(normed_blocks, partial, query_3, q_ln, k_ln, v_ln, eps, out_dt):
    if query_3 is None:
        qh = kh = vh = partial
    else:
        qh, kh, vh = _BLOCK_AR(normed_blocks, partial, query_3, eps)
    return (
        rms_norm_f32(qh, q_ln, eps).to(out_dt),
        rms_norm_f32(kh, k_ln, eps).to(out_dt),
        rms_norm_f32(vh, v_ln, eps).to(out_dt),
    )


def _rms_norm_act_fallback(x, w, eps, out_dt):
    return rms_norm_f32(x, w, eps).to(out_dt)


def _unweighted_rms_act_fallback(x, eps, out_dt):
    return unweighted_rms_norm_f32(x, eps).to(out_dt)


def _slide_msg_gate_ln_fallback(h_in, qm, km, vm, q_gate, k_gate, v_gate, ln_w, eps, out_dt):
    return (
        _RMS_NORM_ACT(q_gate(h_in, qm), ln_w, eps, out_dt),
        _RMS_NORM_ACT(k_gate(h_in, km), ln_w, eps, out_dt),
        _RMS_NORM_ACT(v_gate(h_in, vm), ln_w, eps, out_dt),
    )


def _msg_gate_ln_fallback(h_in, m, gate, ln_w, eps, out_dt):
    return _RMS_NORM_ACT(gate(h_in, m), ln_w, eps, out_dt)


_SLIDE_PRE = _sliding_attn_pre
_FULL_PRE = _full_attn_pre
_ATTN_POST = _attn_out_and_sconv
_MLP_POST = _mlp_and_sconv
_MLP_POST_NORMED = _mlp_and_sconv_prenormed
_BLOCK_AR_LN = _block_ar_ln_fallback
_BLOCK_AR_LN3 = _block_ar_ln3_fallback
_RMS_NORM_ACT = _rms_norm_act_fallback
_UNWEIGHTED_RMS_ACT = _unweighted_rms_act_fallback
_SLIDE_MSG_GATE_LN = _slide_msg_gate_ln_fallback
_MSG_GATE_LN = _msg_gate_ln_fallback
unit_msar_12tap = None
canond_swiglu = None

# `<eos>`-isolated hashed `{2, 3}`-gram depth-source memory (`NextTransformer Hydra`, `sr-46` `#1c29cdb`)
_HYDRA_MULT = (
    (1000003, 999983),
    (1300021, 1299989),
    (1600033, 1599997, 1599991),
    (1900009, 1899997, 1899991),
)


def _hydra_read(
    ids: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    tables: tuple[torch.Tensor, ...],
    proj: torch.Tensor,
    pad_id: int,
    eps: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    t = ids.long()
    n = t.numel()
    if n > 1:
        lag1 = F.pad(torch.where(same1.flatten().bool(), t[:-1], pad_id), (1, 0), value=pad_id)
    else:
        lag1 = torch.full((n,), pad_id, dtype=torch.long, device=t.device)
    if n > 2:
        lag2 = F.pad(torch.where(same2.flatten().bool(), t[:-2], pad_id), (2, 0), value=pad_id)
    else:
        lag2 = torch.full((n,), pad_id, dtype=torch.long, device=t.device)
    lag1 = lag1 + 1
    lag2 = lag2 + 1
    parts = []
    for w, mult in zip(tables, _HYDRA_MULT):
        code = t * mult[0] + lag1 * mult[1]
        if len(mult) == 3:
            code = code + lag2 * mult[2]
        parts.append(F.embedding(code.remainder(w.shape[0]), w))
    z = unweighted_rms_norm_f32(torch.cat(parts, dim=-1), eps)
    return F.linear(z.to(out_dtype), proj.to(out_dtype))


_HYDRA_READ = _hydra_read


class EosHydraNgramMemory(nn.Module):
    """`<eos>`-isolated multi-head `{2, 3}`-gram depth-source memory (`Hydra`, `QuietAdam` zero-init projection)."""

    def __init__(self, c: dict):
        super().__init__()
        rows = int(c.get("hydra_ngram_rows", 4096))
        dim = int(c.get("hydra_ngram_dim", 160))
        if rows < 7 or dim <= 0 or dim % 4 != 0:
            raise ValueError("HydraMem requires hydra_ngram_rows >= 7 and hydra_ngram_dim > 0 divisible by 4")
        if rows * dim > (1 << 20):
            raise ValueError("HydraMem budget exceeded: hydra_ngram_rows * hydra_ngram_dim must be <= 2**20")
        sizes = []
        r = rows
        for _ in _HYDRA_MULT:
            while any(r % i == 0 for i in range(2, math.isqrt(r) + 1)):
                r -= 1
            sizes.append(r)
            r -= 1
        self.tables = nn.ModuleList(nn.Embedding(s, dim // 4) for s in sizes)
        self.ngram_proj = nn.Linear(dim, int(c["hidden"]), bias=False)
        nn.init.zeros_(self.ngram_proj.weight)
        self.pad_id = int(c["vocab"])
        self.eps = float(c["eps"])

    def forward(self, ids: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        return _HYDRA_READ(
            ids, same1, same2,
            tuple(t.weight for t in self.tables),
            self.ngram_proj.weight,
            self.pad_id, self.eps, out_dtype,
        )


_CRT_HASH_MULTS = (
    (1000003, 1000033, 1000037, 1000039),
    (1000099, 1000117, 1000121, 1000133),
    (1000159, 1000171, 1000183, 1000187),
    (1000199, 1000211, 1000213, 1000231),
    (1000253, 1000273, 1000289, 1000291),
    (1000303, 1000313, 1000333, 1000357),
    (1000367, 1000381, 1000393, 1000397),
    (1000403, 1000409, 1000423, 1000427),
)


class HydraOut234Memory(nn.Module):
    """Causal `<eos>`-isolated Multi-Hash CRT hashed `{2,3}` or `{2,3,4}`-gram readout memory (`HydraOut-CRT`)."""

    def __init__(self, c: dict):
        super().__init__()
        rows = max(128, int(c.get("hydra_out_rows", 16384)))
        dim = int(c.get("hydra_out_dim", 64))
        self.use_4gram = bool(c.get("hydra_out_4gram", True))
        self.crt_k = max(1, min(len(_CRT_HASH_MULTS), int(c.get("hydra_out_crt_k", 1))))
        self.n_orders = 3 if self.use_4gram else 2
        self.d_head = max(4, dim // self.crt_k)
        n_tbl = self.n_orders * self.crt_k
        sizes = []
        r = rows
        for _ in range(n_tbl):
            while r > 7 and any(r % i == 0 for i in range(2, math.isqrt(r) + 1)):
                r -= 1
            sizes.append(max(7, r))
            r = max(7, r - 1)
        self.sizes = tuple(sizes)
        self.tables = nn.ModuleList([nn.Embedding(s, self.d_head) for s in self.sizes])
        self.ngram_proj = nn.Linear(self.d_head * n_tbl, int(c["hidden"]), bias=False)
        self.eps = float(c.get("eps", 1e-6))

    def forward(
        self,
        ids: torch.Tensor,
        same1: torch.Tensor,
        same2: torch.Tensor,
        same3: torch.Tensor,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        t0 = ids.long()
        n = t0.numel()
        if n == 0:
            return torch.empty((0, self.ngram_proj.out_features), dtype=torch.float32, device=ids.device)
        z_bool = torch.zeros(n, dtype=torch.bool, device=ids.device)
        z_id = torch.zeros_like(t0)
        if n > 1:
            s1 = F.pad(same1.squeeze(-1) > 0.5, (1, 0), value=False)
            t1 = torch.where(s1, F.pad(t0[:-1], (1, 0), value=0), z_id)
        else:
            s1, t1 = z_bool, z_id
        if n > 2:
            s2 = F.pad(same2.squeeze(-1) > 0.5, (2, 0), value=False)
            t2 = torch.where(s2, F.pad(t0[:-2], (2, 0), value=0), z_id)
        else:
            s2, t2 = z_bool, z_id
        if self.use_4gram:
            if n > 3:
                s3 = F.pad(same3.squeeze(-1) > 0.5, (3, 0), value=False)
                t3 = torch.where(s3, F.pad(t0[:-3], (3, 0), value=0), z_id)
            else:
                s3, t3 = z_bool, z_id
        else:
            s3, t3 = z_bool, z_id
        m1 = s1.to(out_dtype).unsqueeze(-1)
        m2 = s2.to(out_dtype).unsqueeze(-1)
        m3 = s3.to(out_dtype).unsqueeze(-1) if self.use_4gram else None
        parts = []
        idx = 0
        for oi in range(self.n_orders):
            o_off = 17 * oi
            msk = m1 if oi == 0 else (m2 if oi == 1 else m3)
            for k in range(self.crt_k):
                c0, c1, c2, c3 = _CRT_HASH_MULTS[k]
                sz = self.sizes[idx]
                if oi == 0:
                    h = ((t0 * (c0 + o_off)) ^ (t1 * (c1 + o_off))).remainder(sz)
                elif oi == 1:
                    h = ((t0 * (c0 + o_off)) ^ (t1 * (c1 + o_off)) ^ (t2 * (c2 + o_off))).remainder(sz)
                else:
                    h = ((t0 * (c0 + o_off)) ^ (t1 * (c1 + o_off)) ^ (t2 * (c2 + o_off)) ^ (t3 * (c3 + o_off))).remainder(sz)
                parts.append(self.tables[idx](h).to(out_dtype) * msk)
                idx += 1
        proj = F.linear(torch.cat(parts, dim=-1), self.ngram_proj.weight.to(out_dtype))
        return F.rms_norm(proj.float(), (proj.shape[-1],), eps=self.eps)


def compile_blocks(**kw):
    """Compile fixed-shape dense projection/norm/short-conv/gate stages; Triton attention & AttnRes-v2 run directly."""
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MLP_POST_NORMED, _MSG_GATE, _HYDRA_READ
    _SLIDE_PRE = torch.compile(_sliding_attn_pre, **kw)
    _FULL_PRE = torch.compile(_full_attn_pre, **kw)
    _ATTN_POST = torch.compile(_attn_out_and_sconv, **kw)
    _MLP_POST = torch.compile(_mlp_and_sconv, **kw)
    _MLP_POST_NORMED = torch.compile(_mlp_and_sconv_prenormed, **kw)
    if _MSG_GATE is _msg_gate_fn:
        _MSG_GATE = torch.compile(_msg_gate_fn, **kw)
    _HYDRA_READ = torch.compile(_hydra_read, **kw)


def uncompile_blocks():
    """Revert block helpers to eager execution (used on Inductor fallback or eval)."""
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MLP_POST_NORMED, _MSG_GATE, _HYDRA_READ
    _SLIDE_PRE = _sliding_attn_pre
    _FULL_PRE = _full_attn_pre
    _ATTN_POST = _attn_out_and_sconv
    _MLP_POST = _mlp_and_sconv
    _MLP_POST_NORMED = _mlp_and_sconv_prenormed
    _MSG_GATE = _msg_gate_fn
    _HYDRA_READ = _hydra_read


@contextlib.contextmanager
def eager_eval_scope():
    """Temporarily run dense block helpers eagerly during variable-length holdout eval/calibration."""
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MLP_POST_NORMED, _MSG_GATE, _HYDRA_READ
    saved = (_SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MLP_POST_NORMED, _MSG_GATE, _HYDRA_READ)
    uncompile_blocks()
    try:
        yield
    finally:
        _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MLP_POST_NORMED, _MSG_GATE, _HYDRA_READ = saved


def _should_use_triton_attn(q: torch.Tensor) -> bool:
    return bool(
        _HAS_TRITON
        and _InklingTritonAttn is not None
        and (q.is_cuda or os.environ.get("NANOTB_TEST_TRITON_ATTN") == "1")
    )


class Block(nn.Module):
    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        D, H, KV, hd, I = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"], c["inter"]
        d_rel, rel_ext, sconv = c["d_rel"], c["rel_extent"], c["sconv_kernel_size"]
        full_every = max(1, int(c.get("full_attn_every", 6)))
        self.layer_idx = layer_idx
        self.is_sliding = ((layer_idx + 1) % full_every != 0)
        self.is_loop_layer = (int(c["loop_num_passes"]) > 1) and (int(c["loop_start"]) <= layer_idx < int(c["loop_end"]))
        self.is_block_boundary = (layer_idx % c["n_layers_per_attn_res_block"] == 0)
        self.H, self.KV, self.hd, self.d_rel = H, KV, hd, d_rel
        self.window = c["sliding_window_size"]
        self.rel_ext = rel_ext
        raw_qk_clip = abs(float(c["qk_l2_clip_threshold"]))
        self.qk_clip = -raw_qk_clip if bool(c.get("use_k_rmsnorm", False)) else raw_qk_clip
        self.rel_clip = c["rel_l2_clip_threshold"]
        self.gate_cap = c["mlp_gate_softcap"]
        self.up_cap = c["mlp_up_softcap"]
        self.eps = c["eps"]
        self.use_sublayer_scale = bool(c.get("sublayer_scale", True))
        self.reset_boundary = bool(c.get("reset_boundary", True))
        self.use_boundary_msar = bool(c.get("use_boundary_msar", False)) and self.is_block_boundary
        if self.use_boundary_msar:
            w_init = torch.zeros(12, 1, D, dtype=torch.float32)
            for r in range(1, 12):
                w_init[r].fill_(2.0 ** (-r))
            self.msar_w12 = nn.Parameter(w_init)
        else:
            self.register_parameter("msar_w12", None)
        if bool(c.get("use_x0_mlp", False)):
            self.x0_mlp_gate = nn.Parameter(torch.zeros(1))
        else:
            self.register_parameter("x0_mlp_gate", None)

        if layer_idx > 0 or bool(c.get("use_hydra_mem", False)):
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
            self.post_attn_scale = nn.Parameter(torch.full((D,), float(c.get("attn_out_scale_init", 2.0))))
            self.post_mlp_scale = nn.Parameter(torch.full((D,), float(c.get("mlp_out_scale_init", 0.5))))
        else:
            self.register_parameter("post_attn_scale", None)
            self.register_parameter("post_mlp_scale", None)

        self.gate_proj = nn.Linear(D, I, bias=False)
        self.up_proj = nn.Linear(D, I, bias=False)
        self.down_proj = nn.Linear(I, D, bias=False)

        self.use_canon_qd = bool(c.get("use_canon_qd", False))
        self.q_canon_only = bool(c.get("q_canon_only", False)) and not self.use_canon_qd
        self.use_canon_q = bool(c.get("use_canon_q", False)) or self.use_canon_qd or self.q_canon_only
        self.use_canon_d = (bool(c.get("use_canon_d", False)) or self.use_canon_qd) and not self.q_canon_only
        if self.use_canon_q:
            self.q_sconv = nn.Parameter(torch.zeros(sconv, 1, H * hd))
        else:
            self.register_parameter("q_sconv", None)
        if self.use_canon_d:
            self.mlp_gate_sconv = nn.Parameter(torch.zeros(sconv, 1, I))
            self.mlp_up_sconv = nn.Parameter(torch.zeros(sconv, 1, I))
        else:
            self.register_parameter("mlp_gate_sconv", None)
            self.register_parameter("mlp_up_sconv", None)

        if self.is_loop_layer:
            self.q_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.k_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.v_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.mlp_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)

    def forward(self, hidden_states: torch.Tensor, normed_blocks: list[torch.Tensor], messages, meta, x0_norm=None):
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens = meta
        dtype = hidden_states.dtype
        block_residual = hidden_states

        if self.is_sliding:
            if messages is None:
                q_in = k_in = v_in = _BLOCK_AR_LN(
                    normed_blocks, hidden_states, self.attn_res_query, self.input_layernorm, self.eps, dtype
                )
            else:
                h_in = hidden_states if self.attn_res_query is None else _BLOCK_AR(
                    normed_blocks, hidden_states, self.attn_res_query, self.eps
                )
                qm, km, vm, _mm = messages
                q_in, k_in, v_in = _SLIDE_MSG_GATE_LN(
                    h_in, qm, km, vm, self.q_msg_gate, self.k_msg_gate, self.v_msg_gate,
                    self.input_layernorm, self.eps, dtype,
                )
            q, k, v, rel_states, sinks = _SLIDE_PRE(
                q_in, k_in, v_in,
                self.q_proj.weight, self.q_scale,
                self.k_proj.weight, self.k_sconv,
                self.v_proj.weight, self.v_sconv,
                self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                same1, same2, same3,
                self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
                self.q_sconv,
            )
        else:
            if messages is None:
                q_in, k_in, v_in = _BLOCK_AR_LN3(
                    normed_blocks, hidden_states, self.attn_res_query,
                    self.q_input_layernorm, self.k_input_layernorm, self.v_input_layernorm, self.eps, dtype,
                )
            else:
                if self.attn_res_query is None:
                    qh = kh = vh = hidden_states
                else:
                    qh, kh, vh = _BLOCK_AR(normed_blocks, hidden_states, self.attn_res_query, self.eps)
                qm, km, vm, _mm = messages
                q_in = _MSG_GATE_LN(qh, qm, self.q_msg_gate, self.q_input_layernorm, self.eps, dtype)
                k_in = _MSG_GATE_LN(kh, km, self.k_msg_gate, self.k_input_layernorm, self.eps, dtype)
                v_in = _MSG_GATE_LN(vh, vm, self.v_msg_gate, self.v_input_layernorm, self.eps, dtype)
            q, k, v, rel_states, sinks = _FULL_PRE(
                q_in, k_in, v_in,
                self.q_proj.weight, self.q_scale,
                self.k_proj.weight, self.k_sconv_static, self.k_sconv_proj.weight,
                self.v_proj.weight, self.v_sconv_static, self.v_sconv_proj.weight,
                self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                log_scale, same1, same2, same3,
                self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
                self.q_sconv,
            )

        if _should_use_triton_attn(q):
            attn_out = _InklingTritonAttn.apply(
                q, k, v, rel_states, self.rel_proj.weight, sinks,
                doc_start, doc_end, self.is_sliding, self.window, self.rel_ext,
            )
        else:
            attn_out = inkling_attn_ref(
                q, k, v, rel_states, self.rel_proj.weight, sinks,
                cu_seqlens, self.is_sliding, self.window, self.rel_ext,
            )

        a_f32 = _ATTN_POST(attn_out, q_in, self.o_gate_proj.weight, self.o_proj.weight,
                           self.post_attn_sconv, same1, same2, same3, self.post_attn_scale)
        if self.is_block_boundary:
            normed_br = _UNWEIGHTED_RMS_ACT(block_residual, self.eps, dtype)
            if self.use_boundary_msar and self.msar_w12 is not None:
                u_msar = unit_msar_12tap(normed_br, self.msar_w12, doc_start)
                normed_br_msar = _UNWEIGHTED_RMS_ACT(u_msar, self.eps, dtype)
                mlp_blocks = [*normed_blocks, normed_br, normed_br_msar]
                nbr_out = (normed_br, normed_br_msar)
            else:
                mlp_blocks = [*normed_blocks, normed_br]
                nbr_out = normed_br
            residual = a_f32 if self.reset_boundary else (block_residual.float() + a_f32)
        else:
            nbr_out = None
            mlp_blocks = normed_blocks
            residual = block_residual.float() + a_f32

        if messages is None:
            m_h = _BLOCK_AR_LN(
                mlp_blocks, residual, self.mlp_res_query, self.post_attention_layernorm, self.eps, dtype
            )
            m_f32 = _MLP_POST_NORMED(
                m_h, self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
                self.post_mlp_sconv, same1, same2, same3, self.gate_cap, self.up_cap,
                self.post_mlp_scale, self.mlp_gate_sconv, self.mlp_up_sconv,
                x0_norm, self.x0_mlp_gate, doc_start,
            )
        else:
            m_in = _BLOCK_AR(mlp_blocks, residual, self.mlp_res_query, self.eps)
            m_in = self.mlp_msg_gate(m_in, messages[3])
            m_f32 = _MLP_POST(
                m_in, self.post_attention_layernorm,
                self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
                self.post_mlp_sconv, same1, same2, same3, self.gate_cap, self.up_cap, self.eps,
                self.post_mlp_scale, self.mlp_gate_sconv, self.mlp_up_sconv,
                x0_norm, self.x0_mlp_gate, doc_start,
            )
        return (residual + m_f32).to(dtype), nbr_out


class Inkling2Mini(nn.Module):
    def __init__(self, c=CONFIG, init_weights: bool = False, seed: int = 0):
        super().__init__()
        self.c = dict(CONFIG)
        self.c.update(c)
        self.c["arch"] = "inkling2"
        n_lp = int(self.c["loop_num_passes"])
        assert n_lp >= 1
        if n_lp > 1:
            assert self.c["loop_start"] > 0 and self.c["loop_start"] % self.c["n_layers_per_attn_res_block"] == 0
            assert self.c["loop_end"] > self.c["loop_start"] and self.c["loop_end"] % self.c["n_layers_per_attn_res_block"] == 0
        D = self.c["hidden"]
        num_loop = max(0, int(self.c["loop_end"]) - int(self.c["loop_start"]))
        self.embed = nn.Embedding(self.c["vocab"], D)
        self.embed_norm = nn.Parameter(torch.ones(D))
        self.use_smear = bool(self.c.get("use_smear", True))
        if self.use_smear:
            self.smear_proj = nn.Parameter(torch.zeros(1, D))
            self.smear_bias = nn.Parameter(torch.tensor([-2.0]))
        else:
            self.register_parameter("smear_proj", None)
            self.register_parameter("smear_bias", None)
        self.layers = nn.ModuleList([Block(self.c, i) for i in range(self.c["layers"])])
        if n_lp > 1 and num_loop > 0:
            self.message_queries = nn.Parameter(torch.zeros(num_loop, 4, D))
        else:
            self.register_parameter("message_queries", None)
        self.final_input_query = nn.Parameter(torch.zeros(D))
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, self.c["vocab"], bias=False)
        if bool(self.c.get("use_head_bias", False)):
            self.register_buffer("head_bias", torch.zeros(self.c["vocab"], dtype=torch.float32), persistent=True)
        else:
            self.register_buffer("head_bias", None, persistent=False)
        V_buf = int(self.c["vocab"])
        if bool(self.c.get("use_id_inv_tau", False)):
            self.register_buffer("id_inv_tau", torch.ones(V_buf, dtype=torch.float32), persistent=True)
        else:
            self.register_buffer("id_inv_tau", None, persistent=False)
        if bool(self.c.get("use_id_inv_tau", False)) and bool(self.c.get("use_readout_cal2", False)):
            mb_big = max(17, int(self.c.get("id_inv_tau_big_buckets", 16381)))
            self.register_buffer("id_inv_tau_l1", torch.ones(V_buf, dtype=torch.float32), persistent=True)
            self.register_buffer("id_inv_tau_l2", torch.ones(V_buf, dtype=torch.float32), persistent=True)
            self.register_buffer("id_inv_tau_big", torch.ones(mb_big, dtype=torch.float32), persistent=True)
        else:
            self.register_buffer("id_inv_tau_l1", None, persistent=False)
            self.register_buffer("id_inv_tau_l2", None, persistent=False)
            self.register_buffer("id_inv_tau_big", None, persistent=False)
        self.use_hydra_mem = bool(self.c.get("use_hydra_mem", False))
        self.memory = EosHydraNgramMemory(self.c) if self.use_hydra_mem else None
        if self.memory is not None and bool(self.c.get("use_hydra_out_gate", False)):
            self.memory_out_gate = nn.Parameter(
                torch.full((D,), float(self.c.get("hydra_out_gate_init", 0.25)))
            )
        else:
            self.register_parameter("memory_out_gate", None)
        if bool(self.c.get("use_hydra_out", False)):
            self.hydra_out = HydraOut234Memory(self.c)
            self.hydra_gate_out = nn.Parameter(
                torch.full((D,), float(self.c.get("hydra_out_gate_init", 0.25)))
            )
        else:
            self.hydra_out = None
            self.register_parameter("hydra_gate_out", None)
        self.emb_drop = float(self.c.get("emb_drop", 0.0))
        self.surface_rows = None
        self.head_surface_rows = None
        self._ws_dirty = True
        if init_weights:
            self.init_weights(seed)

    @torch.no_grad()
    def init_weights(self, seed: int):
        g = torch.Generator(device=self.embed.weight.device).manual_seed(int(seed))

        def tn(shape):
            t = torch.empty(shape, device=self.embed.weight.device)
            return nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g)

        D = self.c["hidden"]
        sconv_std = self.c.get("sconv_init_std", 0.02)
        z_emb = tn(self.embed.weight.shape)
        self.embed.weight.copy_(z_emb / D)
        if bool(self.c.get("indep_head_init", True)):
            z_head = tn(self.lm_head.weight.shape)
            self.lm_head.weight.copy_(z_head / math.sqrt(D))
        else:
            self.lm_head.weight.copy_(z_emb / math.sqrt(D))

        self.embed_norm.fill_(1.0)
        self.norm.fill_(1.0)
        self.final_input_query.zero_()
        if self.message_queries is not None:
            self.message_queries.zero_()
        if self.use_smear and self.smear_proj is not None:
            self.smear_proj.zero_()
            self.smear_bias.fill_(-2.0)

        for blk in self.layers:
            for m in blk.modules():
                if isinstance(m, nn.Linear):
                    m.weight.copy_(tn(m.weight.shape) / math.sqrt(m.weight.shape[1]))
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
            if blk.use_sublayer_scale and blk.post_attn_scale is not None:
                blk.post_attn_scale.fill_(float(self.c.get("attn_out_scale_init", 2.0)))
                blk.post_mlp_scale.fill_(float(self.c.get("mlp_out_scale_init", 0.5)))
            if blk.q_sconv is not None:
                blk.q_sconv.zero_()
            if blk.mlp_gate_sconv is not None:
                blk.mlp_gate_sconv.zero_()
            if blk.mlp_up_sconv is not None:
                blk.mlp_up_sconv.zero_()
            if blk.use_boundary_msar and blk.msar_w12 is not None:
                blk.msar_w12.zero_()
                for r in range(1, 12):
                    blk.msar_w12[r].fill_(2.0 ** (-r))
            if blk.x0_mlp_gate is not None:
                blk.x0_mlp_gate.zero_()
            if blk.is_loop_layer and bool(self.c.get("quiet_msg_gate", True)):
                for mg in (blk.q_msg_gate, blk.k_msg_gate, blk.v_msg_gate, blk.mlp_msg_gate):
                    mg.forget_gate_proj.weight.zero_()
                    mg.message_gate_proj.weight.zero_()

        if self.memory is not None:
            g_ext = torch.Generator(device=self.embed.weight.device).manual_seed(int(seed) + 77777)
            for tbl in self.memory.tables:
                nn.init.trunc_normal_(tbl.weight, 0.0, 1.0, -3.0, 3.0, generator=g_ext)
                tbl.weight.mul_(1.0 / math.sqrt(D))
            if bool(self.c.get("hydra_fixed", False)):
                nn.init.trunc_normal_(self.memory.ngram_proj.weight, 0.0, 0.02, -0.06, 0.06, generator=g_ext)
            else:
                self.memory.ngram_proj.weight.zero_()
        if self.memory_out_gate is not None:
            self.memory_out_gate.fill_(float(self.c.get("hydra_out_gate_init", 0.25)))
        if self.hydra_out is not None:
            g_ho = torch.Generator(device=self.embed.weight.device).manual_seed(int(seed) + 19387)
            for tbl in self.hydra_out.tables:
                nn.init.trunc_normal_(tbl.weight, 0.0, 0.02, -0.06, 0.06, generator=g_ho)
            nn.init.trunc_normal_(self.hydra_out.ngram_proj.weight, 0.0, 0.02, -0.06, 0.06, generator=g_ho)
            self.hydra_gate_out.fill_(float(self.c.get("hydra_out_gate_init", 0.25)))

    def logical_layer_windows(self) -> list[int]:
        """Returns attention window list (`1024` sliding vs `-1` full-32K) across all executed visits."""
        sw = int(self.c["sliding_window_size"])
        L = int(self.c["layers"])
        full_every = max(1, int(self.c.get("full_attn_every", 6)))
        n_lp = int(self.c["loop_num_passes"])
        if n_lp <= 1:
            return [-1 if ((l_i + 1) % full_every == 0) else sw for l_i in range(L)]
        ls_i, le_i = int(self.c["loop_start"]), int(self.c["loop_end"])
        out = []
        for l_i in range(ls_i):
            out.append(-1 if ((l_i + 1) % full_every == 0) else sw)
        for _ in range(n_lp):
            for l_i in range(ls_i, le_i):
                out.append(-1 if ((l_i + 1) % full_every == 0) else sw)
        for l_i in range(le_i, L):
            out.append(-1 if ((l_i + 1) % full_every == 0) else sw)
        return out

    def hidden(self, ids: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int = 0, num_passes: int | None = None):
        """ids [N] (flattened windows) -> final-normed hidden states [N, D] in bf16 on CUDA / fp32 on CPU."""
        out_dt = torch.bfloat16 if ids.is_cuda else torch.float32
        if ids.numel() == 0:
            return torch.empty((0, int(self.c["hidden"])), dtype=out_dt, device=ids.device)
        n_passes = int(self.c["loop_num_passes"]) if num_passes is None else int(num_passes)
        eps = self.c["eps"]
        doc_start, doc_end, log_scale, same1, same2, same3 = build_doc_meta(
            cu_seqlens, ids.numel(), self.c["log_scaling_n_floor"], self.c["log_scaling_alpha"]
        )
        meta = (doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens)

        if self.surface_rows is not None and self.surface_rows.numel() > 0:
            emb_raw = LEX.embed(ids, self.embed.weight, self.surface_rows)
        else:
            emb_raw = self.embed(ids)
        if self.training and self.emb_drop > 0.0:
            emb_raw = F.dropout(emb_raw, p=self.emb_drop, training=True)
        hidden_states = _RMS_NORM_ACT(emb_raw, self.embed_norm, eps, torch.bfloat16)
        if self.use_smear and self.smear_proj is not None and ids.numel() > 1:
            g_sm = 0.20 * torch.sigmoid(
                F.linear(hidden_states, self.smear_proj.to(hidden_states.dtype)).float() + self.smear_bias.float()
            )
            prev_h = F.pad(hidden_states[:-1].float() * same1, (0, 0, 1, 0))
            hidden_states = ((1.0 - g_sm) * hidden_states.float() + g_sm * prev_h).to(hidden_states.dtype)

        x0_norm = (
            _UNWEIGHTED_RMS_ACT(hidden_states, eps, hidden_states.dtype)
            if bool(self.c.get("use_x0_mlp", False))
            else None
        )

        normed_blocks: list[torch.Tensor] = []
        mem_for_out = None
        if self.memory is not None:
            mem = self.memory(ids, same1, same2, hidden_states.dtype)
            if bool(self.c.get("hydra_fixed", False)):
                mem = _UNWEIGHTED_RMS_ACT(mem, eps, hidden_states.dtype)
                mem_for_out = mem
            elif self.memory_out_gate is not None:
                mem_for_out = _UNWEIGHTED_RMS_ACT(mem, eps, hidden_states.dtype)
            normed_blocks = [mem]
        use_ckpt = torch.is_grad_enabled() and bool(self.c.get("checkpoint_loop", True))

        def _append_nbr(blocks, nbr):
            if nbr is None:
                return blocks
            if isinstance(nbr, tuple):
                return [*blocks, *nbr]
            return [*blocks, nbr]

        if n_passes <= 1:
            L = len(self.layers)
            # With zero-extra-VRAM fused `inkling_canond_swiglu`, `24L x 1024D` (`L*D=24576`) fits uncheckpointed on H100.
            ckpt_unloop = use_ckpt and (
                L >= int(self.c.get("unloop_ckpt_layers", 28))
                or L * int(self.c["hidden"]) > int(self.c.get("unloop_ckpt_ld", 28000))
            )
            ckpt_lo, ckpt_hi = L // 4, (3 * L) // 4
            for li, blk in enumerate(self.layers):
                if ckpt_unloop and (ckpt_lo <= li < ckpt_hi):
                    new_h, nbr = grad_ckpt(blk, hidden_states, normed_blocks, None, meta, x0_norm, use_reentrant=False)
                else:
                    new_h, nbr = blk(hidden_states, normed_blocks, None, meta, x0_norm)
                normed_blocks = _append_nbr(normed_blocks, nbr)
                hidden_states = new_h
        else:
            loop_start, loop_end = int(self.c["loop_start"]), int(self.c["loop_end"])
            for blk in self.layers[:loop_start]:
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta, x0_norm)
                normed_blocks = _append_nbr(normed_blocks, nbr)
                hidden_states = new_h

            pre_loop_hidden = hidden_states
            pre_loop_blocks = list(normed_blocks)
            num_pre_loop_blocks = len(pre_loop_blocks)

            for blk in self.layers[loop_start:loop_end]:
                if use_ckpt:
                    new_h, nbr = grad_ckpt(blk, hidden_states, normed_blocks, None, meta, x0_norm, use_reentrant=False)
                else:
                    new_h, nbr = blk(hidden_states, normed_blocks, None, meta, x0_norm)
                normed_blocks = _append_nbr(normed_blocks, nbr)
                hidden_states = new_h

            for _ in range(1, n_passes):
                prev_blocks = normed_blocks[num_pre_loop_blocks + 1:]
                prev_hidden = hidden_states
                hidden_states = pre_loop_hidden
                normed_blocks = list(pre_loop_blocks)
                all_msgs = message_attn_res_all(prev_blocks, prev_hidden, self.message_queries, eps)
                for li, blk in enumerate(self.layers[loop_start:loop_end]):
                    msgs_i = all_msgs[li].unbind(0)
                    if use_ckpt:
                        new_h, nbr = grad_ckpt(blk, hidden_states, normed_blocks, msgs_i, meta, x0_norm, use_reentrant=False)
                    else:
                        new_h, nbr = blk(hidden_states, normed_blocks, msgs_i, meta, x0_norm)
                    normed_blocks = _append_nbr(normed_blocks, nbr)
                    hidden_states = new_h

            for blk in self.layers[loop_end:]:
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta, x0_norm)
                normed_blocks = _append_nbr(normed_blocks, nbr)
                hidden_states = new_h

        h_out = _BLOCK_AR_LN(normed_blocks, hidden_states, self.final_input_query, self.norm, eps, out_dt)
        if self.memory_out_gate is not None and mem_for_out is not None:
            h_out = (h_out.float() + mem_for_out.float() * self.memory_out_gate.float()).to(out_dt)
        if self.hydra_out is not None:
            hm = self.hydra_out(ids, same1, same2, same3, out_dt)
            h_out = (h_out.float() + hm * self.hydra_gate_out.float()).to(out_dt)
        return h_out


_FAST_KERNELS_APPLIED = False


def apply_fast_kernels():
    """Idempotently wire all Group D/A H100 exact-equivalence Inkling 2 Mini kernels onto this module."""
    global _FAST_KERNELS_APPLIED, _BLOCK_AR, _BLOCK_AR_LN, _BLOCK_AR_LN3
    global _RMS_NORM_ACT, _UNWEIGHTED_RMS_ACT, message_attn_res_all
    global _SLIDE_MSG_GATE_LN, _MSG_GATE_LN, unit_msar_12tap, canond_swiglu
    if _FAST_KERNELS_APPLIED:
        return
    mod = sys.modules.get(__name__)
    if mod is None:
        return
    import inkling_static_sconv
    import inkling_dyn_sconv
    import inkling_ckpt
    import inkling_msg_gate
    import inkling_msar12
    import inkling_canond_swiglu
    unit_msar_12tap = inkling_msar12.unit_msar_12tap
    canond_swiglu = inkling_canond_swiglu.canond_swiglu
    inkling_static_sconv.patch(mod)
    inkling_dyn_sconv.patch(mod)
    if _HAS_TRITON:
        import inkling_attnres_v2
        import inkling_split_band_attn
        _BLOCK_AR = inkling_attnres_v2.block_attn_res
        _BLOCK_AR_LN = inkling_attnres_v2.block_attn_res_rms_norm
        _BLOCK_AR_LN3 = inkling_attnres_v2.block_attn_res_rms_norm_3way
        _RMS_NORM_ACT = inkling_attnres_v2.rms_norm_bf16
        _UNWEIGHTED_RMS_ACT = inkling_attnres_v2.unweighted_rms_norm_bf16
        message_attn_res_all = inkling_attnres_v2.message_attn_res_all
        inkling_split_band_attn.patch(mod)
        _SLIDE_MSG_GATE_LN = inkling_msg_gate.sliding_qkv_msg_gate_norm
        _MSG_GATE_LN = inkling_msg_gate.msg_gate_rms_norm
    inkling_ckpt.patch(mod)
    _FAST_KERNELS_APPLIED = True


apply_fast_kernels()
