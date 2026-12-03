"""Scaled Pure-Static Inkling 2 Mini Trunk + Group D SM90 Kernels + DualSurface + Split Loop Ckpt.

Starts from `/opt/start/arch/inkling_2_mini/` per the 08:00 UTC owner note:
  - 12 physical blocks (`3` prelude + `6` weight-shared core looped `3x` + `3` coda = `24` layer visits)
  - `5:1` sliding-1024 : full-32K attention (`L5, L11` global visits)
  - 4-tap `<eos>`-isolated static & dynamic causal short convolutions (`k=4`)
  - Input-conditioned relative-lag bias (`d_rel=16, rel_extent=1024`) + per-token attention sinks
  - Block Attention Residuals (`n_layers_per_attn_res_block=3`) + cross-pass `MessageGate` (`rank=32`)
  - Asymmetric softcapped SwiGLU (`gate_cap=4.0, up_cap=25.0`)
  - Compile-away 4-channel `DualSurface` vocabulary (`surface_rows`, `head_surface_rows`)
  - All 4 verified Group D / Group A H100 speedups (`SplitBandInklingAttn`, `block_attn_res`,
    `dynamic_sconv`, and no-replay `split_block` loop checkpointing)
  - Meta-device zero-init fast loading (`init_weights=False` + `load_state_dict(..., assign=True)`).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _torch_ckpt

import inkling_kernels as IK

EOS_ID = 151643

CONFIG_INKLING = dict(
    arch="inkling_2_mini",
    vocab=32768,
    eos_id=EOS_ID,
    seq_len=32768,
    layers=12,
    loop_start=3,
    loop_end=9,
    loop_num_passes=3,
    hidden=1024,
    inter=3072,
    heads=16,
    kv_heads=4,
    head_dim=64,
    sliding_window_size=1024,
    d_rel=16,
    rel_extent=1024,
    qk_l2_clip_threshold=16.0,
    rel_l2_clip_threshold=8.0,
    sconv_kernel_size=4,
    sconv_init_std=0.02,
    n_layers_per_attn_res_block=3,
    ar_reset_boundary=True,
    mlp_gate_softcap=4.0,
    mlp_up_softcap=25.0,
    loop_gate_rank=32,
    log_scaling_n_floor=2048,
    log_scaling_alpha=0.1,
    eps=1e-6,
    checkpoint_loop=True,
    emb_drop=0.0,
    use_smear=True,
    lexmix_mode="none",
    lexmix_gate_dim=32,
    lexmix_gate_bias=-1.5,
    use_head_bias=False,
    attn_mode="split_band",
    fourier_near=64,
    fourier_nfreq=32,
    use_xsa_full=False,
    use_sublayer_scale=False,
    attn_scale_init=2.0,
    mlp_scale_init=0.5,
    use_canon_d=False,
    use_hydra_out=False,
    hydra_dim=64,
    hydra_primes=(16381, 16369, 16363),
    hydra_gate_init=0.25,
)


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), w.float(), eps=eps).to(x.dtype)


def rms_norm_f32(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), w.float(), eps=eps)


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


def inkling_doc_boundaries(ids_2d: torch.Tensor, eos_id: int = EOS_ID):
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


def build_doc_meta(cu_seqlens: torch.Tensor, n_tokens: int, n_floor: int, alpha: float):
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


def static_sconv(x: torch.Tensor, w3: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor):
    return IK.static_sconv(x, w3, same1, same2, same3)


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
    out_dt = torch.bfloat16 if prev_hidden.is_cuda else prev_hidden.dtype
    return out.to(out_dt).permute(1, 0, 2).reshape(L_loop, Q_num, -1, D)


def _msg_gate_fn(
    h: torch.Tensor,
    m: torch.Tensor,
    w_down: torch.Tensor,
    w_forget: torch.Tensor,
    w_msg: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    hf, mf = h.float(), m.float()
    dt = torch.bfloat16 if h.is_cuda else m.dtype
    nh = F.rms_norm(hf, (hf.shape[-1],), eps=eps).to(dt)
    nm = F.rms_norm(mf, (mf.shape[-1],), eps=eps).to(dt)
    g = F.linear(torch.cat([nh, nm], dim=-1), w_down.to(dt)).float()
    fg = torch.tanh(F.linear(g, w_forget.float()))
    mg = torch.tanh(F.linear(g, w_msg.float()))
    return (1.0 - fg) * hf + mg * mf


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


def _sliding_attn_pre_ve(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    x0: torch.Tensor,
    wq: torch.Tensor,
    q_scale: torch.Tensor,
    wk: torch.Tensor,
    k_sconv_w: torch.Tensor,
    wv: torch.Tensor,
    wve: torch.Tensor,
    ve_gate_1d: torch.Tensor,
    ve_bias_1d: torch.Tensor,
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
    sig = torch.sigmoid(
        F.linear(v_in[:, :gd].float(), ve_gate_1d.view(KV, gd).float(), ve_bias_1d.float())
    )
    g_vr = (2.0 * (1.0 - sig)).to(dt).unsqueeze(-1)
    g_ve = (2.0 * sig).to(dt).unsqueeze(-1)
    v_in_sc = (g_vr * v_raw + g_ve * ve).reshape(N, KV * hd)
    v_conv = static_sconv(v_in_sc, v_sconv_w, same1, same2, same3).view(N, KV, hd)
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
    k_conv = IK.dynamic_sconv(k_raw, k_in, k_static_w, k_wproj, same1, same2, same3, KV).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(dt))
    v_conv = IK.dynamic_sconv(v_raw, v_in, v_static_w, v_wproj, same1, same2, same3, KV).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(dt)

    sinks = F.linear(q_in, wsink.to(dt)).float()
    rel_raw = F.linear(q_in, wrel.to(dt)).view(N, H, d_rel)
    rel_states = (scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip).float() * ls).to(dt)
    return q, k, v, rel_states, sinks


def _full_attn_pre_ve(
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
    wve: torch.Tensor,
    ve_gate_1d: torch.Tensor,
    ve_bias_1d: torch.Tensor,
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
    k_conv = IK.dynamic_sconv(k_raw, k_in, k_static_w, k_wproj, same1, same2, same3, KV).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(dt)).view(N, KV, hd)
    ve = F.linear(x0, wve.to(dt)).view(N, KV, hd)
    sig = torch.sigmoid(
        F.linear(v_in[:, :gd].float(), ve_gate_1d.view(KV, gd).float(), ve_bias_1d.float())
    )
    g_vr = (2.0 * (1.0 - sig)).to(dt).unsqueeze(-1)
    g_ve = (2.0 * sig).to(dt).unsqueeze(-1)
    v_in_sc = (g_vr * v_raw + g_ve * ve).reshape(N, KV * hd)
    v_conv = IK.dynamic_sconv(v_in_sc, v_in, v_static_w, v_wproj, same1, same2, same3, KV).view(N, KV, hd)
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
    pa_scale: torch.Tensor,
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
    if pa_scale is not None:
        out = out * pa_scale.float()
    return out


def _mlp_and_sconv(
    mlp_in_f32: torch.Tensor,
    ln_w: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    gu_sconv_w: torch.Tensor,
    wd: torch.Tensor,
    pm_sconv_w: torch.Tensor,
    pm_scale: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    eps: float,
    act_dt: torch.dtype,
):
    h = rms_norm_f32(mlp_in_f32, ln_w, eps).to(act_dt)
    if gu_sconv_w is not None:
        gu = F.linear(h, torch.cat([wg.to(act_dt), wu.to(act_dt)], dim=0))
        gu = IK.unit_sconv(gu, gu_sconv_w, same1, same2, same3)
        gate_t, up_t = gu.chunk(2, dim=-1)
        gate = gate_t.float()
        up = up_t.float()
    else:
        gate = F.linear(h, wg.to(act_dt)).float()
        up = F.linear(h, wu.to(act_dt)).float()
    act = (softcap(gate, gate_cap) * torch.sigmoid(gate) * softcap(up, up_cap)).to(act_dt)
    out = F.linear(act, wd.to(act_dt))
    out = static_sconv(out, pm_sconv_w, same1, same2, same3).float()
    if pm_scale is not None:
        out = out * pm_scale.float()
    return out


_SLIDE_PRE = _sliding_attn_pre
_SLIDE_PRE_VE = _sliding_attn_pre_ve
_FULL_PRE = _full_attn_pre
_FULL_PRE_VE = _full_attn_pre_ve
_ATTN_POST = _attn_out_and_sconv
_MLP_POST = _mlp_and_sconv
_MSG_GATE = _msg_gate_fn
_COMPILED_INKLING = False


def compile_inkling_blocks(*_unused, **kw):
    global _SLIDE_PRE, _SLIDE_PRE_VE, _FULL_PRE, _FULL_PRE_VE, _ATTN_POST, _MLP_POST, _MSG_GATE, _COMPILED_INKLING
    if _COMPILED_INKLING or not torch.cuda.is_available():
        return
    _SLIDE_PRE = torch.compile(_sliding_attn_pre, **kw)
    _SLIDE_PRE_VE = torch.compile(_sliding_attn_pre_ve, **kw)
    _FULL_PRE = torch.compile(_full_attn_pre, **kw)
    _FULL_PRE_VE = torch.compile(_full_attn_pre_ve, **kw)
    _ATTN_POST = torch.compile(_attn_out_and_sconv, **kw)
    _MLP_POST = torch.compile(_mlp_and_sconv, **kw)
    _MSG_GATE = torch.compile(_msg_gate_fn, **kw)
    _COMPILED_INKLING = True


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


def _blk_pre_step(blk, hidden_states: torch.Tensor, normed_blocks: list, messages, meta, x0: torch.Tensor):
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, step_pack = meta
    dtype = hidden_states.dtype
    if blk.is_sliding:
        h_in = hidden_states if blk.attn_res_query is None else IK.block_attn_res(
            normed_blocks, hidden_states, blk.attn_res_query, blk.eps
        )
        if messages is None:
            q_in = k_in = v_in = rms_norm_f32(h_in, blk.input_layernorm, blk.eps).to(dtype)
        else:
            qm, km, vm, _ = messages
            q_in = rms_norm_f32(blk.q_msg_gate(h_in, qm), blk.input_layernorm, blk.eps).to(dtype)
            k_in = rms_norm_f32(blk.k_msg_gate(h_in, km), blk.input_layernorm, blk.eps).to(dtype)
            v_in = rms_norm_f32(blk.v_msg_gate(h_in, vm), blk.input_layernorm, blk.eps).to(dtype)
        if blk.use_lexmix:
            q, k, v, rel_states, sinks = _SLIDE_PRE_VE(
                q_in, k_in, v_in, x0,
                blk.q_proj.weight, blk.q_scale,
                blk.k_proj.weight, blk.k_sconv,
                blk.v_proj.weight, blk.ve_proj.weight, blk.ve_gate_1d, blk.ve_bias_1d, blk.v_sconv,
                blk.sink_proj.weight, blk.rel_linear.weight, blk.rel_scale,
                same1, same2, same3,
                blk.H, blk.KV, blk.hd, blk.ve_gd, blk.d_rel, blk.qk_clip, blk.rel_clip, blk.eps,
            )
        else:
            q, k, v, rel_states, sinks = _SLIDE_PRE(
                q_in, k_in, v_in,
                blk.q_proj.weight, blk.q_scale,
                blk.k_proj.weight, blk.k_sconv,
                blk.v_proj.weight, blk.v_sconv,
                blk.sink_proj.weight, blk.rel_linear.weight, blk.rel_scale,
                same1, same2, same3,
                blk.H, blk.KV, blk.hd, blk.d_rel, blk.qk_clip, blk.rel_clip, blk.eps,
            )
    else:
        if blk.attn_res_query is None:
            qh = kh = vh = hidden_states
        else:
            qh, kh, vh = IK.block_attn_res(normed_blocks, hidden_states, blk.attn_res_query, blk.eps)
        if messages is not None:
            qm, km, vm, _ = messages
            qh = blk.q_msg_gate(qh, qm)
            kh = blk.k_msg_gate(kh, km)
            vh = blk.v_msg_gate(vh, vm)
        q_in = rms_norm_f32(qh, blk.q_input_layernorm, blk.eps).to(dtype)
        k_in = rms_norm_f32(kh, blk.k_input_layernorm, blk.eps).to(dtype)
        v_in = rms_norm_f32(vh, blk.v_input_layernorm, blk.eps).to(dtype)
        if blk.use_lexmix:
            q, k, v, rel_states, sinks = _FULL_PRE_VE(
                q_in, k_in, v_in, x0,
                blk.q_proj.weight, blk.q_scale,
                blk.k_proj.weight, blk.k_sconv_static, blk.k_sconv_proj.weight,
                blk.v_proj.weight, blk.ve_proj.weight, blk.ve_gate_1d, blk.ve_bias_1d,
                blk.v_sconv_static, blk.v_sconv_proj.weight,
                blk.sink_proj.weight, blk.rel_linear.weight, blk.rel_scale,
                log_scale, same1, same2, same3,
                blk.H, blk.KV, blk.hd, blk.ve_gd, blk.d_rel, blk.qk_clip, blk.rel_clip, blk.eps,
            )
        else:
            q, k, v, rel_states, sinks = _FULL_PRE(
                q_in, k_in, v_in,
                blk.q_proj.weight, blk.q_scale,
                blk.k_proj.weight, blk.k_sconv_static, blk.k_sconv_proj.weight,
                blk.v_proj.weight, blk.v_sconv_static, blk.v_sconv_proj.weight,
                blk.sink_proj.weight, blk.rel_linear.weight, blk.rel_scale,
                log_scale, same1, same2, same3,
                blk.H, blk.KV, blk.hd, blk.d_rel, blk.qk_clip, blk.rel_clip, blk.eps,
            )
    return q, k, v, rel_states, sinks, q_in


def _blk_attn_step(blk, q, k, v, rel_states, sinks, meta):
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, step_pack = meta
    if blk.attn_mode == "fourier":
        if IK.use_triton_on(q):
            out = IK.inkling_fourier_attn(
                q, k, v, rel_states, blk.rel_proj.weight, sinks,
                doc_start, doc_end, blk.is_sliding, blk.window, blk.rel_ext,
                near=blk.fourier_near, nfreq=blk.fourier_nfreq,
            )
        else:
            p_eff = IK.projected_rel_proj(
                blk.rel_proj.weight, blk.rel_ext, blk.window, blk.is_sliding,
                near=blk.fourier_near, nfreq=blk.fourier_nfreq,
            )
            out = inkling_attn_ref(
                q, k, v, rel_states, p_eff, sinks,
                cu_seqlens, blk.is_sliding, blk.window, blk.rel_ext,
            )
    elif IK.use_triton_on(q):
        out = IK.inkling_split_band_attn(
            q, k, v, rel_states, blk.rel_proj.weight, sinks,
            doc_start, doc_end, blk.is_sliding, blk.window, blk.rel_ext, step_pack,
        )
    else:
        out = inkling_attn_ref(
            q, k, v, rel_states, blk.rel_proj.weight, sinks,
            cu_seqlens, blk.is_sliding, blk.window, blk.rel_ext,
        )
    if blk.use_xsa:
        g = blk.H // blk.KV
        y_g = out.float().view(-1, blk.KV, g, blk.hd)
        vn = F.normalize(v.float(), dim=-1, eps=1e-6).unsqueeze(2)
        out = (y_g - (y_g * vn).sum(dim=-1, keepdim=True) * vn).view_as(out).to(out.dtype)
    return out


def _blk_post_step(blk, attn_out, q_in, hidden_states: torch.Tensor, normed_blocks: list, messages, meta):
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, step_pack = meta
    dtype = hidden_states.dtype
    block_residual = hidden_states
    a_f32 = _ATTN_POST(
        attn_out, q_in, blk.o_gate_proj.weight, blk.o_proj.weight,
        blk.post_attn_sconv, blk.post_attn_scale, same1, same2, same3,
    )
    if blk.is_block_boundary:
        normed_br = unweighted_rms_norm_f32(block_residual, blk.eps).to(dtype)
        mlp_blocks = [*normed_blocks, normed_br]
        residual = a_f32 if getattr(blk, "ar_reset_boundary", True) else (block_residual.float() + a_f32)
    else:
        normed_br = None
        mlp_blocks = normed_blocks
        residual = block_residual.float() + a_f32

    m_in = IK.block_attn_res(mlp_blocks, residual, blk.mlp_res_query, blk.eps)
    if messages is not None:
        m_in = blk.mlp_msg_gate(m_in, messages[3])
    m_f32 = _MLP_POST(
        m_in, blk.post_attention_layernorm,
        blk.gate_proj.weight, blk.up_proj.weight, blk.mlp_gu_sconv, blk.down_proj.weight,
        blk.post_mlp_sconv, blk.post_mlp_scale, same1, same2, same3, blk.gate_cap, blk.up_cap, blk.eps, dtype,
    )
    return (residual + m_f32).to(dtype), normed_br


def _split_ckpt_visit(blk, hidden_states: torch.Tensor, normed_blocks: list, messages, meta, x0: torch.Tensor):
    """Selective loop checkpoint (`sr-71/d-inkling-ckpt`): attention is never replayed in backward."""
    q, k, v, rel_states, sinks, q_in = _torch_ckpt(
        _blk_pre_step, blk, hidden_states, normed_blocks, messages, meta, x0, use_reentrant=False
    )
    attn_out = _blk_attn_step(blk, q, k, v, rel_states, sinks, meta)
    return _torch_ckpt(
        _blk_post_step, blk, attn_out, q_in, hidden_states, normed_blocks, messages, meta, use_reentrant=False
    )


class InklingBlock(nn.Module):
    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        D, H, KV, hd, I = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"], c["inter"]
        d_rel, rel_ext, sconv = c["d_rel"], c["rel_extent"], c["sconv_kernel_size"]
        self.layer_idx = layer_idx
        _fao = int(c.get("full_attn_offset", 5)) % 6
        self.is_sliding = (layer_idx % 6 != _fao)
        self.is_loop_layer = (int(c.get("loop_num_passes", 3)) > 1) and (c["loop_start"] <= layer_idx < c["loop_end"])
        self.is_block_boundary = (layer_idx % c["n_layers_per_attn_res_block"] == 0)
        self.ar_reset_boundary = bool(c.get("ar_reset_boundary", True))
        self.H, self.KV, self.hd, self.d_rel = H, KV, hd, d_rel
        self.window = c["sliding_window_size"]
        self.rel_ext = rel_ext
        self.attn_mode = str(c.get("attn_mode", "split_band")).lower()
        self.fourier_near = int(c.get("fourier_near", 64))
        self.fourier_nfreq = int(c.get("fourier_nfreq", 32))
        self.use_xsa = (not self.is_sliding) and bool(c.get("use_xsa_full", False))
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
        self.k_proj = nn.Linear(D, KV * hd, bias=False)
        self.v_proj = nn.Linear(D, KV * hd, bias=False)
        lm_mode = str(c.get("lexmix_mode", "none")).lower()
        self.use_lexmix = (
            (lm_mode == "all")
            or (lm_mode in ("boundary8", "every3") and ((layer_idx + 1) % 3 == 0))
            or (lm_mode == "full" and (not self.is_sliding))
        )
        self.ve_gd = min(int(c.get("lexmix_gate_dim", 32)), D)
        self.ve_bias_init = float(c.get("lexmix_gate_bias", -1.5))
        if self.use_lexmix:
            self.ve_proj = nn.Linear(D, KV * hd, bias=False)
            self.ve_gate_1d = nn.Parameter(torch.zeros(KV * self.ve_gd))
            self.ve_bias_1d = nn.Parameter(torch.full((KV,), self.ve_bias_init))
        else:
            self.ve_proj = None
            self.register_parameter("ve_gate_1d", None)
            self.register_parameter("ve_bias_1d", None)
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
        self.attn_scale_init = float(c.get("attn_scale_init", 2.0))
        self.mlp_scale_init = float(c.get("mlp_scale_init", 0.5))
        if bool(c.get("use_sublayer_scale", False)):
            self.post_attn_scale = nn.Parameter(torch.full((D,), self.attn_scale_init))
            self.post_mlp_scale = nn.Parameter(torch.full((D,), self.mlp_scale_init))
        else:
            self.register_parameter("post_attn_scale", None)
            self.register_parameter("post_mlp_scale", None)

        self.gate_proj = nn.Linear(D, I, bias=False)
        self.up_proj = nn.Linear(D, I, bias=False)
        self.use_canon_d = bool(c.get("use_canon_d", False))
        if self.use_canon_d:
            self.mlp_gu_sconv = nn.Parameter(torch.zeros(sconv, 1, 2 * I))
        else:
            self.register_parameter("mlp_gu_sconv", None)
        self.down_proj = nn.Linear(I, D, bias=False)

        if self.is_loop_layer:
            self.q_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.k_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.v_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.mlp_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)

    def forward(self, hidden_states: torch.Tensor, normed_blocks: list, messages, meta, x0: torch.Tensor):
        q, k, v, rel_states, sinks, q_in = _blk_pre_step(self, hidden_states, normed_blocks, messages, meta, x0)
        attn_out = _blk_attn_step(self, q, k, v, rel_states, sinks, meta)
        return _blk_post_step(self, attn_out, q_in, hidden_states, normed_blocks, messages, meta)


class Inkling2Mini(nn.Module):
    is_inkling = True

    def __init__(self, c=CONFIG_INKLING, init_weights: bool = True):
        super().__init__()
        self.c = dict(CONFIG_INKLING)
        self.c.update(c)
        self.c["arch"] = "inkling_2_mini"
        assert self.c["loop_num_passes"] >= 1
        if self.c["loop_num_passes"] > 1:
            assert self.c["loop_start"] > 0 and self.c["loop_start"] % self.c["n_layers_per_attn_res_block"] == 0
            assert self.c["loop_end"] % self.c["n_layers_per_attn_res_block"] == 0
        D = self.c["hidden"]
        num_loop = self.c["loop_end"] - self.c["loop_start"]
        self.emb_drop = float(self.c.get("emb_drop", 0.0))
        self.use_smear = bool(self.c.get("use_smear", True))
        self.embed = nn.Embedding(self.c["vocab"], D)
        if self.use_smear:
            self.smear_proj = nn.Parameter(torch.zeros(D))
            self.smear_bias = nn.Parameter(torch.full((1,), -2.0))
        else:
            self.register_parameter("smear_proj", None)
            self.register_parameter("smear_bias", None)
        self.embed_norm = nn.Parameter(torch.ones(D))
        self.layers = nn.ModuleList([InklingBlock(self.c, i) for i in range(self.c["layers"])])
        if self.c["loop_num_passes"] > 1:
            self.message_queries = nn.Parameter(torch.zeros(num_loop, 4, D))
        else:
            self.register_parameter("message_queries", None)
        self.final_input_query = nn.Parameter(torch.zeros(D))
        self.norm = nn.Parameter(torch.ones(D))
        self.use_hydra_out = bool(self.c.get("use_hydra_out", False))
        if self.use_hydra_out:
            hdim = int(self.c.get("hydra_dim", 64))
            primes = tuple(int(p) for p in self.c.get("hydra_primes", (16381, 16369, 16363)))
            assert len(primes) == 3, f"Expected 3 hydra_primes, got {primes}"
            self._hydra_primes = primes
            self._hydra_dim = hdim
            self.hydra_emb2 = nn.Parameter(torch.empty(primes[0], hdim))
            self.hydra_emb3 = nn.Parameter(torch.empty(primes[1], hdim))
            self.hydra_emb4 = nn.Parameter(torch.empty(primes[2], hdim))
            self.hydra_proj = nn.Linear(3 * hdim, D, bias=False)
            self.hydra_gate_out = nn.Parameter(torch.full((D,), float(self.c.get("hydra_gate_init", 0.25))))
            self.register_buffer("hydra_id_map", torch.arange(self.c["vocab"], dtype=torch.int32))
        else:
            self._hydra_primes = ()
            self._hydra_dim = 0
            self.register_parameter("hydra_emb2", None)
            self.register_parameter("hydra_emb3", None)
            self.register_parameter("hydra_emb4", None)
            self.hydra_proj = None
            self.register_parameter("hydra_gate_out", None)
            self.hydra_id_map = None
        self.lm_head = nn.Linear(D, self.c["vocab"], bias=False)
        self.register_buffer("surface_rows", None, persistent=False)
        self.register_buffer("head_surface_rows", None, persistent=False)
        if bool(self.c.get("use_head_bias", False)):
            self.register_buffer("head_bias", torch.zeros(self.c["vocab"], dtype=torch.float32))
        else:
            self.head_bias = None
        if init_weights:
            self.reset_parameters(int(self.c.get("init_seed", 1337)))

    def set_hydra_id_map(self, id_map: torch.Tensor):
        if self.use_hydra_out and self.hydra_id_map is not None:
            self.hydra_id_map.copy_(id_map.to(device=self.hydra_id_map.device, dtype=torch.int32))

    def enable_head_bias(self):
        if self.head_bias is None:
            self.register_buffer(
                "head_bias",
                torch.zeros(self.c["vocab"], dtype=torch.float32, device=self.embed.weight.device),
            )

    def mark_weights_dirty(self):
        pass

    def disable_compile(self):
        pass

    @torch.no_grad()
    def reset_parameters(self, seed: int = 1337):
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        dev = self.embed.weight.device

        def tn(shape):
            t = torch.empty(shape, dtype=torch.float32)
            nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g)
            return t.to(dev)

        D = self.c["hidden"]
        sconv_std = float(self.c.get("sconv_init_std", 0.02))
        z = tn(self.embed.weight.shape)
        self.embed.weight.copy_(z / D)
        z_head = tn(self.lm_head.weight.shape)
        self.lm_head.weight.copy_(z_head / math.sqrt(D))
        if self.head_bias is not None:
            self.head_bias.zero_()
        if self.smear_proj is not None:
            self.smear_proj.zero_()
            self.smear_bias.fill_(-2.0)

        self.embed_norm.fill_(1.0)
        self.norm.fill_(1.0)
        self.final_input_query.zero_()
        if self.use_hydra_out and self.hydra_proj is not None:
            self.hydra_emb2.copy_(tn(self.hydra_emb2.shape) * 0.02)
            self.hydra_emb3.copy_(tn(self.hydra_emb3.shape) * 0.02)
            self.hydra_emb4.copy_(tn(self.hydra_emb4.shape) * 0.02)
            self.hydra_proj.weight.copy_(tn(self.hydra_proj.weight.shape) / math.sqrt(self.hydra_proj.weight.shape[1]))
            self.hydra_gate_out.fill_(float(self.c.get("hydra_gate_init", 0.25)))
        if self.message_queries is not None:
            self.message_queries.zero_()

        for blk in self.layers:
            for m in blk.modules():
                if isinstance(m, nn.Linear) and m is not getattr(blk, "ve_proj", None):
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
            if blk.post_attn_scale is not None:
                blk.post_attn_scale.fill_(blk.attn_scale_init)
            if blk.post_mlp_scale is not None:
                blk.post_mlp_scale.fill_(blk.mlp_scale_init)
            if getattr(blk, "mlp_gu_sconv", None) is not None:
                blk.mlp_gu_sconv.zero_()

        g_ve = torch.Generator(device="cpu").manual_seed(int(seed) + 77777)
        for blk in self.layers:
            if getattr(blk, "ve_proj", None) is not None:
                t_ve = torch.empty(blk.ve_proj.weight.shape, dtype=torch.float32)
                nn.init.trunc_normal_(t_ve, 0.0, 1.0, -3.0, 3.0, generator=g_ve)
                blk.ve_proj.weight.copy_(t_ve.to(dev) / math.sqrt(blk.ve_proj.weight.shape[1]))
                blk.ve_gate_1d.zero_()
                blk.ve_bias_1d.fill_(blk.ve_bias_init)

    def embed_tokens(self, ids_flat: torch.Tensor) -> torch.Tensor:
        rows = getattr(self, "surface_rows", None)
        if rows is None:
            return self.embed(ids_flat)
        import lexical
        return lexical.embed(ids_flat, self.embed.weight, rows)

    @torch.no_grad()
    def fold_surface_rows(self):
        import lexical
        rows = getattr(self, "surface_rows", None)
        if rows is not None and rows.numel() > 0:
            lexical.fold_surface_rows_(self.embed.weight, rows)
            self.surface_rows = None
        h_rows = getattr(self, "head_surface_rows", None)
        if h_rows is not None and h_rows.numel() > 0:
            lexical.fold_surface_rows_(self.lm_head.weight, h_rows)
            self.head_surface_rows = None

    def param_counts(self):
        total = sum(p.numel() for p in self.parameters())
        emb = self.embed.weight.numel()
        head = self.lm_head.weight.numel()
        non_emb = total - emb - head
        loop_s, loop_e, n_passes = self.c["loop_start"], self.c["loop_end"], self.c["loop_num_passes"]
        loop_layer_params = sum(p.numel() for blk in self.layers[loop_s:loop_e] for p in blk.parameters())
        msg_q_numel = 0 if self.message_queries is None else self.message_queries.numel()
        if n_passes > 1:
            msg_gate_params = sum(
                p.numel()
                for blk in self.layers[loop_s:loop_e]
                for g in (blk.q_msg_gate, blk.k_msg_gate, blk.v_msg_gate, blk.mlp_msg_gate)
                for p in g.parameters()
            )
        else:
            msg_gate_params = 0
        logical_non_emb = (
            (non_emb - msg_gate_params - msg_q_numel)
            + max(0, n_passes - 1) * (loop_layer_params + msg_q_numel)
        )
        return dict(
            total_params=total,
            embed_params=emb,
            lm_head_params=head,
            embed_plus_head_params=emb + head,
            non_embed_params=non_emb,
            active_non_embed_params=non_emb,
            logical_non_embed_activations=logical_non_emb,
        )

    def _hydra_out_residual(
        self,
        ids: torch.Tensor,
        same1: torch.Tensor,
        same2: torch.Tensor,
        same3: torch.Tensor,
        eps: float,
        act_dt: torch.dtype,
    ) -> torch.Tensor:
        N = ids.numel()
        t0 = ids.to(torch.int64)
        if self.hydra_id_map is not None:
            t0 = self.hydra_id_map.index_select(0, t0).to(torch.int64)
        if N > 1:
            m1 = F.pad(same1.squeeze(-1), (1, 0), value=0.0)
            t1 = F.pad(t0[:-1], (1, 0), value=0)
        else:
            m1 = same1.new_zeros((N,))
            t1 = t0.new_zeros((N,))
        if N > 2:
            m2 = F.pad(same2.squeeze(-1), (2, 0), value=0.0)
            t2 = F.pad(t0[:-2], (2, 0), value=0)
        else:
            m2 = same1.new_zeros((N,))
            t2 = t0.new_zeros((N,))
        if N > 3:
            m3 = F.pad(same3.squeeze(-1), (3, 0), value=0.0)
            t3 = F.pad(t0[:-3], (3, 0), value=0)
        else:
            m3 = same1.new_zeros((N,))
            t3 = t0.new_zeros((N,))

        c0 = t0 * 2654435761
        c1 = t1 * 2246822519
        c2 = t2 * 3266489917
        c3 = t3 * 668265263
        p2, p3, p4 = self._hydra_primes
        h2 = ((c0 ^ c1) & 0x7FFFFFFFFFFFFFFF) % p2
        h3 = ((c0 ^ c1 ^ c2) & 0x7FFFFFFFFFFFFFFF) % p3
        h4 = ((c0 ^ c1 ^ c2 ^ c3) & 0x7FFFFFFFFFFFFFFF) % p4

        e2 = F.embedding(h2, self.hydra_emb2).to(act_dt) * m1.to(act_dt).unsqueeze(-1)
        e3 = F.embedding(h3, self.hydra_emb3).to(act_dt) * m2.to(act_dt).unsqueeze(-1)
        e4 = F.embedding(h4, self.hydra_emb4).to(act_dt) * m3.to(act_dt).unsqueeze(-1)
        cat = torch.cat([e2, e3, e4], dim=-1)
        proj = F.linear(cat, self.hydra_proj.weight.to(act_dt)).float()
        normed = F.rms_norm(proj, (proj.shape[-1],), eps=eps)
        return normed * self.hydra_gate_out.float()

    @torch.no_grad()
    def precast_eval_bf16_(self):
        """One-time eval BF16 precast for dense GEMM/embedding weights on CUDA (keeps rel_proj/sink_proj/norms/queries FP32)."""
        if not self.embed.weight.is_cuda:
            return self
        self.embed.weight.data = self.embed.weight.data.to(torch.bfloat16)
        self.lm_head.weight.data = self.lm_head.weight.data.to(torch.bfloat16)
        if getattr(self, "hydra_proj", None) is not None:
            self.hydra_proj.weight.data = self.hydra_proj.weight.data.to(torch.bfloat16)
        for nm in ("hydra_emb2", "hydra_emb3", "hydra_emb4"):
            p = getattr(self, nm, None)
            if p is not None:
                p.data = p.data.to(torch.bfloat16)
        for blk in self.layers:
            for nm in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "ve_proj"):
                mod = getattr(blk, nm, None)
                if mod is not None and getattr(mod, "weight", None) is not None:
                    mod.weight.data = mod.weight.data.to(torch.bfloat16)
        self.mark_weights_dirty()
        return self

    def hidden(self, ids: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int = 0, num_passes=None):
        """ids [N] flattened -> final-normed hidden states [N, D] (`bf16` on CUDA, `fp32` on CPU)."""
        n_passes = self.c["loop_num_passes"] if num_passes is None else int(num_passes)
        eps = self.c["eps"]
        n_toks = ids.numel()
        if n_toks == 0:
            out_dt = torch.bfloat16 if ids.is_cuda else torch.float32
            return ids.new_empty((0, self.c["hidden"]), dtype=out_dt)

        doc_start, doc_end, log_scale, same1, same2, same3 = build_doc_meta(
            cu_seqlens, n_toks, self.c["log_scaling_n_floor"], self.c["log_scaling_alpha"]
        )
        if IK.use_triton_on(ids) and str(self.c.get("attn_mode", "split_band")).lower() != "fourier":
            step_pack = IK.precompute_split_band_pack(
                doc_start,
                doc_end,
                n_toks,
                int(self.c["sliding_window_size"]),
                int(self.c["rel_extent"]),
                torch.is_grad_enabled(),
            )
        else:
            step_pack = None
        meta = (doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, step_pack)

        act_dt = torch.bfloat16 if ids.is_cuda else torch.float32
        x_emb = self.embed_tokens(ids)
        if self.training and self.emb_drop > 0.0:
            x_emb = F.dropout(x_emb, p=self.emb_drop, training=True)
        if self.use_smear and self.smear_proj is not None and n_toks > 0:
            xf = x_emb.float()
            prev_x = F.pad(xf[:-1] * same1, (0, 0, 1, 0)) if n_toks > 1 else torch.zeros_like(xf)
            gate = torch.sigmoid((xf * self.smear_proj.float()).sum(dim=-1, keepdim=True) + self.smear_bias.float())
            x_emb = (xf + gate * prev_x).to(x_emb.dtype)
        hidden_states = rms_norm_f32(x_emb, self.embed_norm, eps).to(act_dt)
        x0 = hidden_states
        normed_blocks: list = []

        loop_start, loop_end = self.c["loop_start"], self.c["loop_end"]

        for blk in self.layers[:loop_start]:
            new_h, nbr = blk(hidden_states, normed_blocks, None, meta, x0)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        pre_loop_hidden = hidden_states
        pre_loop_blocks = list(normed_blocks)
        num_pre_loop_blocks = len(pre_loop_blocks)
        use_ckpt = torch.is_grad_enabled() and bool(self.c.get("checkpoint_loop", True))

        for blk in self.layers[loop_start:loop_end]:
            if use_ckpt:
                new_h, nbr = _split_ckpt_visit(blk, hidden_states, normed_blocks, None, meta, x0)
            else:
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta, x0)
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
                msgs_i = all_msgs[li].unbind(0)
                if use_ckpt:
                    new_h, nbr = _split_ckpt_visit(blk, hidden_states, normed_blocks, msgs_i, meta, x0)
                else:
                    new_h, nbr = blk(hidden_states, normed_blocks, msgs_i, meta, x0)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

        for blk in self.layers[loop_end:]:
            new_h, nbr = blk(hidden_states, normed_blocks, None, meta, x0)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        final_h = IK.block_attn_res(normed_blocks, hidden_states, self.final_input_query, eps)
        h_out = rms_norm_f32(final_h, self.norm, eps)
        if self.use_hydra_out and self.hydra_proj is not None:
            h_out = h_out + self._hydra_out_residual(ids, same1, same2, same3, eps, act_dt)
        return h_out.to(act_dt)

    def forward(self, ids_2d: torch.Tensor):
        B, T = ids_2d.shape
        cu, mx = inkling_doc_boundaries(ids_2d, eos_id=int(self.c.get("eos_id", EOS_ID)))
        h = self.hidden(ids_2d.reshape(-1), cu, mx)
        w = self.lm_head.weight
        h_Rows = getattr(self, "head_surface_rows", None)
        if h_Rows is not None:
            import lexical
            w = lexical.compose_vocab(w, h_Rows)
        return F.linear(h, w.to(h.dtype)).view(B, T, -1)
