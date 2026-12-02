"""Scaled Inkling 2 Looped KV-Conv Backbone + MuonH/AdamH optimizer for nanotb speedrun.

Adapted from `/opt/start/arch/inkling_2_mini` (Thinking Machines Lab, Apache-2.0) with speedrun integrations:
  - Dynamic custom tokenizer `eos_id` & `vocab` (no hardcoded Llama-3 `128001`).
  - Compile-away disjoint `SurfaceEmbedding` channels folded into `embed.weight` before inference (zero eval cost).
  - Training-only annealed `emb_drop` / `mlp_drop` (`drop_scale` attribute).
  - Drop-in `hidden(...)`, `embed_tokens(...)`, `fold_surface_rows()`, and `InklingMuonH` interface matching `MHGAU`
    so `Inkling2Model` runs seamlessly standalone or inside cross-family heterogeneous ensembles (`Inkling2 + MHGAU`).
"""
import math
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

try:
    import triton
    import triton.language as tl
    from inkling_attn_fused import InklingAttnFused as _InklingAttnFused, _block_bounds as _inkling_block_bounds
    from inkling_attnres import block_attn_res as _block_attn_res_triton
    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False
    _InklingAttnFused = None
    _inkling_block_bounds = None
    _block_attn_res_triton = None

import optim_zero1 as OZ


INKLING_CONFIG = dict(
    arch="inkling2",
    vocab=32768,
    bos_id=0,
    eos_id=1,
    eot_id=-1,
    hidden=1024,
    inter=2560,
    layers=12,
    heads=12,
    kv_heads=4,
    head_dim=64,
    rope_dim=32,
    rope_theta=1000000.0,
    sliding_window_size=1024,
    d_rel=16,
    rel_extent=1024,
    log_scaling_n_floor=8192,
    log_scaling_alpha=0.1,
    qk_l2_clip_threshold=16.0,   # 2 * sqrt(head_dim=64)
    rel_l2_clip_threshold=8.0,   # 2 * sqrt(d_rel=16)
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
    emb_drop=0.015,
    mlp_drop=0.03,
    eps=1e-6,
    seq_len=32768,
)


# --------------------------------------------------------------------------------------------- norms & activations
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


# --------------------------------------------------------------------------------------------- document indexing
def doc_boundaries_1d(ids_1d: torch.Tensor, eos_id: int):
    N = int(ids_1d.numel())
    dev = ids_1d.device
    if N == 0:
        return torch.tensor([0], dtype=torch.int32, device=dev)
    starts = torch.zeros(N, dtype=torch.bool, device=dev)
    starts[0] = True
    if N > 1 and eos_id >= 0:
        starts[1:] = ids_1d[:-1] == int(eos_id)
    pos = torch.nonzero(starts).flatten().to(torch.int32)
    return torch.cat([pos, torch.tensor([N], dtype=torch.int32, device=dev)])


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


# --------------------------------------------------------------------------------------------- causal short convs
def static_sconv(x: torch.Tensor, w3: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor):
    xf = x.float()
    wf = w3.squeeze(1).float()
    y = xf * wf[0]
    if xf.shape[0] > 1:
        y1 = F.pad(xf[:-1] * same1, (0, 0, 1, 0))
        y = y + y1 * wf[1]
    if xf.shape[0] > 2:
        y2 = F.pad(xf[:-2] * same2, (0, 0, 2, 0))
        y = y + y2 * wf[2]
    if xf.shape[0] > 3:
        y3 = F.pad(xf[:-3] * same3, (0, 0, 3, 0))
        y = y + y3 * wf[3]
    return ((y + xf) * (1.0 / math.sqrt(5.0))).to(x.dtype)


def dynamic_sconv(
    x: torch.Tensor,
    dyn_in: torch.Tensor,
    static_w3: torch.Tensor,
    w_proj: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    num_heads: int,
):
    N, C = x.shape
    hd = C // num_heads
    xf = x.float()
    ad = dyn_in.dtype
    dyn_w = F.linear(dyn_in, w_proj.to(ad)).float().view(N, num_heads, 1, 4)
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


# ----------------------------------------------------------------------- Triton attention (Group D: sr-72/d-inkling-attn@72e23dbc)
# Uses in-kernel rel-lag bias (`inkling_attn_fused.py`, zero [N, H, rel_ext] HBM tensor, 0 SM90 spills) on CUDA,
# and falls back to `inkling_attn_ref` on CPU.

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


# ---------------------------------------------------------------------------- Block AttnRes & Cross-Pass Message Gate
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
            out.add_(probs[:, k:k + 1] * states[k].float())
        return out
    q2 = query.squeeze(1).float() * scale
    scores = torch.stack([F.linear(s.float(), q2) for s in states], dim=-1)
    probs = F.softmax(scores, dim=-1)
    out = probs[:, :, 0:1] * states[0].float().unsqueeze(1)
    for k in range(1, len(states)):
        out.add_(probs[:, :, k:k + 1] * states[k].float().unsqueeze(1))
    return out.unbind(1)


def message_attn_res_all(prev_normed_blocks: list, prev_hidden: torch.Tensor, queries: torch.Tensor, eps: float, act_dtype: torch.dtype):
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
    return out.to(act_dtype).permute(1, 0, 2).reshape(L_loop, Q_num, -1, D)


def _msg_gate_fn(
    h: torch.Tensor,
    m: torch.Tensor,
    w_down: torch.Tensor,
    w_forget: torch.Tensor,
    w_msg: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    ad = m.dtype
    hf, mf = h.float(), m.float()
    nh = F.rms_norm(hf, (hf.shape[-1],), eps=eps).to(ad)
    nm = F.rms_norm(mf, (mf.shape[-1],), eps=eps).to(ad)
    g = F.linear(torch.cat([nh, nm], dim=-1), w_down.to(ad)).float()
    fg = torch.tanh(F.linear(g, w_forget.float()))
    mg = torch.tanh(F.linear(g, w_msg.float()))
    return (1.0 - fg) * hf + mg * mf


def _block_attn_res_dispatch(normed_blocks: list, partial: torch.Tensor, query: torch.Tensor, eps: float):
    if _HAS_TRITON and _block_attn_res_triton is not None and partial.is_cuda and partial.numel() > 0:
        return _block_attn_res_triton(normed_blocks, partial, query, eps)
    return _block_attn_res_impl(normed_blocks, partial, query, eps)


_BLOCK_AR = _block_attn_res_dispatch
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
    q_in, k_in, v_in, wq, q_scale, wk, k_sconv_w, wv, v_sconv_w, wsink, wrel, rel_scale,
    same1, same2, same3, H: int, KV: int, hd: int, d_rel: int, qk_clip: float, rel_clip: float, eps: float,
):
    N = q_in.shape[0]
    ad = q_in.dtype
    q_raw = F.linear(q_in, wq.to(ad)).view(N, H, hd)
    q = scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip)

    k_raw = F.linear(k_in, wk.to(ad))
    k_conv = static_sconv(k_raw, k_sconv_w, same1, same2, same3).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(ad))
    v_conv = static_sconv(v_raw, v_sconv_w, same1, same2, same3).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(ad)

    sinks = F.linear(q_in, wsink.to(ad)).float()
    rel_raw = F.linear(q_in, wrel.to(ad)).view(N, H, d_rel)
    rel_states = scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip)
    return q, k, v, rel_states, sinks


def _full_attn_pre(
    q_in, k_in, v_in, wq, q_scale, wk, k_static_w, k_wproj, wv, v_static_w, v_wproj, wsink, wrel, rel_scale,
    log_scale, same1, same2, same3, H: int, KV: int, hd: int, d_rel: int, qk_clip: float, rel_clip: float, eps: float,
):
    N = q_in.shape[0]
    ad = q_in.dtype
    ls = log_scale[:, None, None]
    q_raw = F.linear(q_in, wq.to(ad)).view(N, H, hd)
    q = (scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip).float() * ls).to(ad)

    k_raw = F.linear(k_in, wk.to(ad))
    k_conv = dynamic_sconv(k_raw, k_in, k_static_w, k_wproj, same1, same2, same3, KV).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(ad))
    v_conv = dynamic_sconv(v_raw, v_in, v_static_w, v_wproj, same1, same2, same3, KV).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(ad)

    sinks = F.linear(q_in, wsink.to(ad)).float()
    rel_raw = F.linear(q_in, wrel.to(ad)).view(N, H, d_rel)
    rel_states = (scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip).float() * ls).to(ad)
    return q, k, v, rel_states, sinks


def _attn_out_and_sconv(attn_out, q_in, wo_gate, wo, pa_sconv_w, same1, same2, same3):
    N = q_in.shape[0]
    ad = q_in.dtype
    gate = torch.sigmoid(F.linear(q_in, wo_gate.to(ad)).float())
    gated = (attn_out.reshape(N, -1).float() * gate).to(ad)
    proj = F.linear(gated, wo.to(ad))
    return static_sconv(proj, pa_sconv_w, same1, same2, same3).float()


def _mlp_and_sconv(
    mlp_in_f32, ln_w, wg, wu, wd, pm_sconv_w, same1, same2, same3, gate_cap: float, up_cap: float, eps: float, act_dtype: torch.dtype,
):
    h = rms_norm_f32(mlp_in_f32, ln_w, eps).to(act_dtype)
    gate = F.linear(h, wg.to(act_dtype)).float()
    up = F.linear(h, wu.to(act_dtype)).float()
    act = (softcap(gate, gate_cap) * torch.sigmoid(gate) * softcap(up, up_cap)).to(act_dtype)
    out = F.linear(act, wd.to(act_dtype))
    return static_sconv(out, pm_sconv_w, same1, same2, same3).float()


_SLIDE_PRE = _sliding_attn_pre
_FULL_PRE = _full_attn_pre
_ATTN_POST = _attn_out_and_sconv
_MLP_POST = _mlp_and_sconv
_COMPILED = False


def compile_blocks(**kw):
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE, _COMPILED
    _SLIDE_PRE = torch.compile(_sliding_attn_pre, **kw)
    _FULL_PRE = torch.compile(_full_attn_pre, **kw)
    _ATTN_POST = torch.compile(_attn_out_and_sconv, **kw)
    _MLP_POST = torch.compile(_mlp_and_sconv, **kw)
    _MSG_GATE = torch.compile(_msg_gate_fn, **kw)
    _COMPILED = True


def uncompile_blocks():
    """Restore eager sublayer helpers before variable-length holdout SWA/ensemble eval (avoids Inductor recompiles)."""
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE, _COMPILED
    _SLIDE_PRE = _sliding_attn_pre
    _FULL_PRE = _full_attn_pre
    _ATTN_POST = _attn_out_and_sconv
    _MLP_POST = _mlp_and_sconv
    _MSG_GATE = _msg_gate_fn
    _COMPILED = False


class InklingBlock(nn.Module):
    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        D, H, KV, hd, I = int(c["hidden"]), int(c["heads"]), int(c["kv_heads"]), int(c["head_dim"]), int(c["inter"])
        d_rel, rel_ext, sconv = int(c["d_rel"]), int(c["rel_extent"]), int(c["sconv_kernel_size"])
        self.layer_idx = layer_idx
        self.mlp_dim = 0  # Inkling coda has post_mlp_sconv + _BLOCK_AR, so route TTA to pure 2TS/3TS Spherical Head
        self.inter = I
        self.is_sliding = ((layer_idx + 1) % 6 != 0)
        self.is_loop_layer = (int(c["loop_start"]) <= layer_idx < int(c["loop_end"]))
        self.is_block_boundary = (layer_idx % int(c["n_layers_per_attn_res_block"]) == 0)
        self.H, self.KV, self.hd, self.d_rel = H, KV, hd, d_rel
        self.window = int(c["sliding_window_size"])
        self.rel_ext = rel_ext
        self.qk_clip = float(c["qk_l2_clip_threshold"])
        self.rel_clip = float(c["rel_l2_clip_threshold"])
        self.gate_cap = float(c["mlp_gate_softcap"])
        self.up_cap = float(c["mlp_up_softcap"])
        self.eps = float(c["eps"])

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

        moe_e = int(c.get("moe_experts", 0))
        moe_s = int(c.get("moe_start_layer", c["loop_start"]))
        moe_end = int(c.get("moe_end_layer", c["loop_end"]))
        self.moe_experts = moe_e if (moe_e > 0 and moe_s <= layer_idx < moe_end) else 0
        if self.moe_experts > 0:
            from moe_ffn import SharedRoutedMoEFFN
            top_k = int(c.get("moe_top_k", 2))
            i_shared = int(c.get("moe_shared_inter", 0))
            i_exp = int(c.get("moe_exp_inter", max(128, (I - i_shared) // max(1, top_k))))
            n_router_passes = int(c["loop_num_passes"]) if self.is_loop_layer else 1
            self.moe = SharedRoutedMoEFFN(
                d_model=D,
                i_shared=i_shared,
                i_exp=i_exp,
                n_experts=self.moe_experts,
                top_k=top_k,
                num_passes=n_router_passes,
                gate_cap=self.gate_cap,
                up_cap=self.up_cap,
                eps=self.eps,
                balance_gamma=float(c.get("moe_balance_gamma", 0.004)),
                sqrt_gate=bool(c.get("moe_sqrt_gate", True)),
            )
            self.gate_proj = None
            self.up_proj = None
            self.down_proj = None
        else:
            self.moe = None
            self.gate_proj = nn.Linear(D, I, bias=False)
            self.up_proj = nn.Linear(D, I, bias=False)
            self.down_proj = nn.Linear(I, D, bias=False)

        if self.is_loop_layer:
            gr = int(c["loop_gate_rank"])
            self.q_msg_gate = MessageGate(D, gr, self.eps)
            self.k_msg_gate = MessageGate(D, gr, self.eps)
            self.v_msg_gate = MessageGate(D, gr, self.eps)
            self.mlp_msg_gate = MessageGate(D, gr, self.eps)

    def forward(self, hidden_states: torch.Tensor, normed_blocks: list, messages, meta, mlp_drop_p: float = 0.0, pass_idx: int = 0):
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bnd_s, bnd_f = meta
        dtype = hidden_states.dtype
        block_residual = hidden_states

        if self.is_sliding:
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
                qm, km, vm, mm = messages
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

        if _HAS_TRITON and _InklingAttnFused is not None and q.is_cuda:
            kv_lo_fwd, kv_lo_bwd, q_hi_bwd = bnd_s if self.is_sliding else bnd_f
            attn_out = _InklingAttnFused.apply(
                q, k, v, rel_states, self.rel_proj.weight, sinks,
                doc_start, doc_end, self.is_sliding, self.window, self.rel_ext,
                kv_lo_fwd, kv_lo_bwd, q_hi_bwd,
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
        if self.moe is not None:
            m_norm = rms_norm_f32(m_in, self.post_attention_layernorm, self.eps).to(dtype)
            m_raw = self.moe(m_norm, pass_idx=pass_idx).to(dtype)
            m_f32 = static_sconv(m_raw, self.post_mlp_sconv, same1, same2, same3).float()
        else:
            m_f32 = _MLP_POST(
                m_in, self.post_attention_layernorm,
                self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
                self.post_mlp_sconv, same1, same2, same3, self.gate_cap, self.up_cap, self.eps, dtype,
            )
        if self.training and mlp_drop_p > 0.0:
            m_f32 = F.dropout(m_f32, p=mlp_drop_p, training=True)
        return (residual + m_f32).to(dtype), normed_br


class Inkling2Model(nn.Module):
    """Scaled Inkling 2 Looped KV-Conv Backbone with compile-away SurfaceEmbedding & drop-in `MHGAU` interface."""

    def __init__(self, c=None):
        super().__init__()
        cfg = dict(INKLING_CONFIG)
        if c is not None:
            cfg.update(c)
        cfg["arch"] = "inkling2"
        cfg["qk_l2_clip_threshold"] = float(cfg.get("qk_l2_clip_threshold", 2.0 * math.sqrt(int(cfg["head_dim"]))))
        cfg["rel_l2_clip_threshold"] = float(cfg.get("rel_l2_clip_threshold", 2.0 * math.sqrt(int(cfg["d_rel"]))))
        self.c = cfg
        assert int(cfg["loop_start"]) > 0 and int(cfg["loop_start"]) % int(cfg["n_layers_per_attn_res_block"]) == 0
        assert int(cfg["loop_end"]) % int(cfg["n_layers_per_attn_res_block"]) == 0
        assert int(cfg["loop_num_passes"]) >= 1
        D = int(cfg["hidden"])
        num_loop = int(cfg["loop_end"]) - int(cfg["loop_start"])
        self.embed = nn.Embedding(int(cfg["vocab"]), D)
        self.embed_norm = nn.Parameter(torch.ones(D))
        self.layers = nn.ModuleList([InklingBlock(cfg, i) for i in range(int(cfg["layers"]))])
        self.message_queries = nn.Parameter(torch.zeros(num_loop, 4, D))
        self.final_input_query = nn.Parameter(torch.zeros(D))
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, int(cfg["vocab"]), bias=False)
        self.surface_rows = None
        self.drop_scale = 1.0
        self.neftune_eta = float(cfg.get("neftune_eta", 0.0))
        self.supports_pre_mlp_ttt = False
        self.use_layout_rope = False
        self._ws_dirty = False

    @torch.no_grad()
    def reset_parameters(self, seed: int = 0):
        g = torch.Generator(device=self.embed.weight.device).manual_seed(int(seed))

        def tn(shape):
            t = torch.empty(shape, device=self.embed.weight.device)
            return nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g)

        D = int(self.c["hidden"])
        sconv_std = float(self.c.get("sconv_init_std", 0.02))
        z = tn(self.embed.weight.shape)
        self.embed.weight.copy_(z / D)
        self.lm_head.weight.copy_(z / math.sqrt(D))

        self.embed_norm.fill_(1.0)
        self.norm.fill_(1.0)
        self.final_input_query.zero_()
        self.message_queries.zero_()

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
            if blk.moe is not None:
                blk.moe.reset_parameters(generator=g)

    def set_moe_freeze_bias(self, freeze: bool):
        for blk in self.layers:
            if blk.moe is not None:
                blk.moe.freeze_bias = bool(freeze)

    @torch.no_grad()
    def moe_load_summary(self):
        mx, mn = 0.0, 1e9
        found = False
        for blk in self.layers:
            if blk.moe is not None:
                found = True
                v = blk.moe.last_load_max_min
                mx = max(mx, float(v[0].item()))
                mn = min(mn, float(v[1].item()))
        return (mx, mn) if found else None

    def param_counts(self):
        total = sum(p.numel() for p in self.parameters())
        emb = self.embed.weight.numel()
        head = self.lm_head.weight.numel()
        non_emb = total - emb - head
        loop_s, loop_e, n_passes = int(self.c["loop_start"]), int(self.c["loop_end"]), int(self.c["loop_num_passes"])
        loop_layer_params = sum(p.numel() for blk in self.layers[loop_s:loop_e] for p in blk.parameters())
        msg_gate_params = sum(
            p.numel()
            for blk in self.layers[loop_s:loop_e]
            for g in (blk.q_msg_gate, blk.k_msg_gate, blk.v_msg_gate, blk.mlp_msg_gate)
            for p in g.parameters()
        )
        logical_non_emb = (
            (non_emb - msg_gate_params - self.message_queries.numel())
            + max(0, n_passes - 1) * (loop_layer_params + self.message_queries.numel())
        )
        return dict(
            total_params=total,
            non_embed_params=non_emb,
            logical_non_embed_activations=logical_non_emb,
        )

    def embed_tokens(self, ids: torch.Tensor) -> torch.Tensor:
        rows = getattr(self, "surface_rows", None)
        if rows is None:
            return self.embed(ids)
        import lexical as LX
        return LX.embed(ids, self.embed.weight, rows)

    @torch.no_grad()
    def fold_surface_rows(self):
        if getattr(self, "surface_rows", None) is None:
            return
        ids = torch.arange(len(self.embed.weight), device=self.embed.weight.device)
        self.embed.weight.copy_(self.embed_tokens(ids))
        self.surface_rows = None

    def hidden(
        self,
        ids_flat: torch.Tensor,
        cos=None,
        sin=None,
        doc_keep=None,
        cu_seqlens=None,
        max_seqlen: int = 0,
        log_pos=None,
        sink_local=None,
        bf16_layer_views=None,
        w_ve_all_leaf=None,
        return_pre_final_mlp: bool = False,
        num_passes=None,
    ):
        ids = ids_flat.reshape(-1)
        if cu_seqlens is None:
            cu_seqlens = doc_boundaries_1d(ids, int(self.c.get("eos_id", -1)))
        n_passes = int(self.c["loop_num_passes"]) if num_passes is None else int(num_passes)
        eps = float(self.c["eps"])
        act_dtype = torch.bfloat16 if ids.is_cuda else torch.float32
        n_tok = int(ids.numel())
        doc_start, doc_end, log_scale, same1, same2, same3 = build_doc_meta(
            cu_seqlens, n_tok, int(self.c["log_scaling_n_floor"]), float(self.c["log_scaling_alpha"])
        )
        if _HAS_TRITON and _inkling_block_bounds is not None and ids.is_cuda:
            bm_f, bn_f = _InklingAttnFused.FWD_TILE[0], _InklingAttnFused.FWD_TILE[1]
            win = int(self.c["sliding_window_size"])
            kv_lo_s_fwd, _ = _inkling_block_bounds(doc_start, doc_end, n_tok, True, win, bm_f, bn_f)
            kv_lo_f_fwd, _ = _inkling_block_bounds(doc_start, doc_end, n_tok, False, win, bm_f, bn_f)
            if torch.is_grad_enabled():
                bm_b, bn_b = _InklingAttnFused.BWD_TILE[0], _InklingAttnFused.BWD_TILE[1]
                kv_lo_s_bwd, q_hi_s_bwd = _inkling_block_bounds(doc_start, doc_end, n_tok, True, win, bm_b, bn_b)
                kv_lo_f_bwd, q_hi_f_bwd = _inkling_block_bounds(doc_start, doc_end, n_tok, False, win, bm_b, bn_b)
            else:
                kv_lo_s_bwd = q_hi_s_bwd = kv_lo_f_bwd = q_hi_f_bwd = None
            bnd_s = (kv_lo_s_fwd, kv_lo_s_bwd, q_hi_s_bwd)
            bnd_f = (kv_lo_f_fwd, kv_lo_f_bwd, q_hi_f_bwd)
        else:
            bnd_s = (None, None, None)
            bnd_f = (None, None, None)
        meta = (doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bnd_s, bnd_f)

        raw_emb = self.embed_tokens(ids)
        eff_neftune = float(getattr(self, "neftune_eta", 0.0)) * float(self.drop_scale)
        if self.training and eff_neftune > 0.0:
            rms = raw_emb.detach().float().pow(2).mean().add(1e-6).sqrt()
            raw_emb = raw_emb + (torch.rand_like(raw_emb) * 2.0 - 1.0) * (eff_neftune * rms).to(raw_emb.dtype)
        hidden_states = rms_norm(raw_emb, self.embed_norm, eps).to(act_dtype)
        eff_emb_drop = float(self.c.get("emb_drop", 0.0)) * float(self.drop_scale)
        eff_mlp_drop = float(self.c.get("mlp_drop", 0.0)) * float(self.drop_scale)
        if self.training and eff_emb_drop > 0.0:
            hidden_states = F.dropout(hidden_states, p=eff_emb_drop, training=True)

        normed_blocks = []
        loop_start, loop_end = int(self.c["loop_start"]), int(self.c["loop_end"])

        for blk in self.layers[:loop_start]:
            new_h, nbr = blk(hidden_states, normed_blocks, None, meta, eff_mlp_drop)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        pre_loop_hidden = hidden_states
        pre_loop_blocks = list(normed_blocks)
        num_pre_loop_blocks = len(pre_loop_blocks)
        use_ckpt = torch.is_grad_enabled() and bool(self.c.get("checkpoint_loop", True))

        for blk in self.layers[loop_start:loop_end]:
            if use_ckpt:
                new_h, nbr = grad_ckpt(blk, hidden_states, normed_blocks, None, meta, eff_mlp_drop, 0, use_reentrant=False)
            else:
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta, eff_mlp_drop, 0)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        for pass_i in range(1, n_passes):
            prev_blocks = normed_blocks[num_pre_loop_blocks + 1:]
            prev_hidden = hidden_states
            hidden_states = pre_loop_hidden
            normed_blocks = list(pre_loop_blocks)
            all_msgs = message_attn_res_all(prev_blocks, prev_hidden, self.message_queries, eps, act_dtype)
            for li, blk in enumerate(self.layers[loop_start:loop_end]):
                msgs_i = all_msgs[li].unbind(0)
                if use_ckpt:
                    new_h, nbr = grad_ckpt(blk, hidden_states, normed_blocks, msgs_i, meta, eff_mlp_drop, pass_i, use_reentrant=False)
                else:
                    new_h, nbr = blk(hidden_states, normed_blocks, msgs_i, meta, eff_mlp_drop, pass_i)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

        for blk in self.layers[loop_end:]:
            new_h, nbr = blk(hidden_states, normed_blocks, None, meta, eff_mlp_drop)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        final_h = _BLOCK_AR(normed_blocks, hidden_states, self.final_input_query, eps)
        return rms_norm_f32(final_h, self.norm, eps).to(act_dtype)


class InklingMuonH:
    """Hyperball MuonH (2D block matrices) + Sharded Global-Frobenius AdamH (`lm_head`) + AdamW (`embed`/1D/3D)
    exposing the exact interface of `ShardedSplitMuonH` for `train_member.py`."""

    def __init__(
        self,
        model: Inkling2Model,
        rank: int = 0,
        world: int = 1,
        momentum: float = 0.95,
        beta1: float = 0.9,
        beta2: float = 0.98,
        horizon_b2: bool = True,
        eps: float = 1e-12,
        max_grad_norm: float = 1.0,
        mom_warm_steps: int = 200,
        emb_wd: float = 0.025,
        head_row_eq: float = 0.0,
    ):
        self.model = model
        self.rank = int(rank)
        self.world = int(world)
        self.m_target = float(momentum)
        self.b1 = float(beta1)
        self.b2 = float(beta2)
        self.horizon_b2 = bool(horizon_b2)
        self.eps = float(eps)
        self.mgn = float(max_grad_norm)
        self.mom_warm_steps = int(mom_warm_steps)
        self.emb_wd = float(emb_wd)
        self.head_row_eq = float(head_row_eq)
        self.dev = model.embed.weight.device
        self.act_dtype = torch.bfloat16 if self.dev.type == "cuda" else torch.float32

        self.muon_params = [
            p for blk in model.layers for n, p in blk.named_parameters()
            if p.ndim == 2 and ("ve_gate" not in n)
        ]
        # 3D MoE expert weight banks ([E, 2*I_exp, D], [E, D, I_exp]) get per-expert Hyperball MuonH
        self.muon_3d_params = []
        for blk in model.layers:
            if getattr(blk, "moe", None) is not None:
                self.muon_3d_params.extend([blk.moe.w_gu, blk.moe.w_down])
        self._muon_3d_ids = {id(p) for p in self.muon_3d_params}
        self._muon_2d_ids = {id(p) for p in self.muon_params}
        self.muon_buf = [torch.zeros_like(p) for p in self.muon_params]
        self.muon_3d_buf = [torch.zeros_like(p) for p in self.muon_3d_params]
        self.groups = {}
        for i, p in enumerate(self.muon_params):
            key = tuple(sorted(p.shape))
            self.groups.setdefault(key, []).append(i)
        self.groups_3d = {}
        for i, p in enumerate(self.muon_3d_params):
            key = (p.shape[0], min(p.shape[1], p.shape[2]), max(p.shape[1], p.shape[2]))
            self.groups_3d.setdefault(key, []).append(i)

        self.head = model.lm_head.weight
        self.emb = model.embed.weight
        ve_embeds = getattr(model, "ve_embeds", None)
        self.emb_params = [self.emb] + ([e.weight for e in ve_embeds] if ve_embeds is not None else [])
        emb_and_head_ids = {id(self.head)} | {id(p) for p in self.emb_params}
        self.non2d_params = [
            p for p in model.parameters()
            if id(p) not in self._muon_2d_ids and id(p) not in self._muon_3d_ids and id(p) not in emb_and_head_ids
        ]
        self.adam_params = self.emb_params + self.non2d_params

        n_all = sum(p.numel() for p in model.parameters())
        assert sum(p.numel() for p in self.muon_params + self.muon_3d_params + [self.head] + self.adam_params) == n_all, (
            "InklingMuonH parameter partition mismatch"
        )

        # Flat buffer for single-call DDP all_reduce of (muon + muon_3d + adam) grads (safe with grad_ckpt + looped weight sharing)
        self._sync_params = self.muon_params + self.muon_3d_params + self.adam_params
        self._sync_numel = sum(p.numel() for p in self._sync_params)
        self._sync_buf = torch.zeros(self._sync_numel, dtype=torch.float32, device=self.dev) if self.world > 1 else None

        # Sharded `lm_head` Global-Frobenius AdamH matching `ShardedSplitMuonH` exactly (compatible with FusedDenseBF16CE)
        V, D = self.head.shape
        self.head_vocab = V
        self.head_per_rank = (V + self.world - 1) // self.world if self.world > 1 else V
        self.head_vocab_pad = self.head_per_rank * self.world if self.world > 1 else V
        self.head_r0 = self.rank * self.head_per_rank if self.world > 1 else 0
        self.head_r1 = min(V, self.head_r0 + self.head_per_rank)
        self.head_valid_rows = max(0, self.head_r1 - self.head_r0)
        self.head_has_pad = (self.head_vocab_pad != V)

        self.head_act_pad = torch.zeros((self.head_vocab_pad, D), dtype=self.act_dtype, device=self.dev)
        self.head_act_pad[:V].copy_(self.head.detach().to(self.act_dtype))
        self.head_act = self.head_act_pad[:V]

        self.head_sh = torch.zeros((self.head_per_rank, D), dtype=torch.float32, device=self.dev)
        if self.head_valid_rows > 0:
            self.head_sh[:self.head_valid_rows].copy_(self.head.detach()[self.head_r0:self.head_r1].float())
        self.h_mu_sh = torch.zeros_like(self.head_sh)
        self.h_nu_sh = torch.zeros_like(self.head_sh)
        self.g_head_sh = torch.zeros_like(self.head_sh)
        if self.head_row_eq > 0.0:
            self.head_s_eq = (D // 2) if (getattr(model, "head_surface_rows", None) is not None) else D
            self.head_r0_priv_t = self.head.detach()[:, :self.head_s_eq].float().square().sum(dim=1).mean().sqrt().to(device=self.dev, dtype=torch.float32)
            if self.head_has_pad:
                vm = torch.zeros((self.head_per_rank, 1), dtype=torch.float32, device=self.dev)
                if self.head_valid_rows > 0:
                    vm[:self.head_valid_rows] = 1.0
                self.head_valid_mask = vm
            else:
                self.head_valid_mask = None
        else:
            self.head_s_eq = 0
            self.head_r0_priv_t = None
            self.head_valid_mask = None

        self.t = 0
        self.cum_b1 = 1.0
        self.cum_b2_head = 1.0
        self.bf16_layer_views = None
        self.w_ve_all_leaf = None
        self._init_adam()

    def _init_adam(self):
        groups = [
            {"params": self.emb_params, "lr": 0.0, "weight_decay": self.emb_wd},
            {"params": self.non2d_params, "lr": 0.0, "weight_decay": 0.0},
        ]
        self.adam = torch.optim.AdamW(
            groups, lr=0.0, betas=(self.b1, self.b2), eps=self.eps, fused=(self.dev.type == "cuda")
        )

    @torch.no_grad()
    def warmup_compiled_helpers(self):
        one = torch.ones((), dtype=torch.float32, device=self.dev)
        zero = torch.zeros((), dtype=torch.float32, device=self.dev)
        omb2 = torch.tensor(1.0 - self.b2, dtype=torch.float32, device=self.dev)
        h_tmp = self.head_sh.clone()
        gh_tmp = torch.zeros_like(self.g_head_sh)
        hm_tmp = torch.zeros_like(self.h_mu_sh)
        hn_tmp = torch.zeros_like(self.h_nu_sh)
        u_tmp, sc_tmp = OZ._adamh_sh1_c(
            h_tmp, gh_tmp, hm_tmp, hn_tmp, one, self.b1, omb2, one, one, self.eps,
            self.head_row_eq, self.head_r0_priv_t, self.head_s_eq, self.head_valid_mask,
        )
        _ = OZ._adamh_sh2_c(h_tmp, u_tmp, sc_tmp, zero, self.act_dtype)

    @torch.no_grad()
    def reset_from_model(self):
        for b in self.muon_buf:
            b.zero_()
        for b in self.muon_3d_buf:
            b.zero_()
        self.head_act_pad.zero_()
        self.head_act_pad[:self.head_vocab].copy_(self.head.detach().to(self.act_dtype))
        self.head_sh.zero_()
        if self.head_valid_rows > 0:
            self.head_sh[:self.head_valid_rows].copy_(self.head.detach()[self.head_r0:self.head_r1].float())
        self.h_mu_sh.zero_()
        self.h_nu_sh.zero_()
        self.g_head_sh.zero_()
        if self.head_row_eq > 0.0 and self.head_s_eq > 0:
            self.head_r0_priv_t.copy_(
                self.head.detach()[:, :self.head_s_eq].float().square().sum(dim=1).mean().sqrt()
            )
        self.t = 0
        self.cum_b1 = 1.0
        self.cum_b2_head = 1.0
        self._init_adam()

    @torch.no_grad()
    def zero_grads(self):
        for p in self.model.parameters():
            p.grad = None
        self.g_head_sh.zero_()

    @torch.no_grad()
    def sync_fp32_to_model(self):
        use_dist = dist.is_initialized() and self.world > 1
        V, D = self.head_vocab, self.head.shape[1]
        if use_dist:
            full_head = torch.empty((self.head_vocab_pad, D), dtype=torch.float32, device=self.dev)
            dist.all_gather_into_tensor(full_head, self.head_sh)
            self.head.copy_(full_head[:V])
            nu_row_sh = self.h_nu_sh.mean(dim=-1).contiguous()
            full_nu = torch.empty((self.head_vocab_pad,), dtype=torch.float32, device=self.dev)
            dist.all_gather_into_tensor(full_nu, nu_row_sh)
            row_nu = full_nu[:V].clone()
        else:
            self.head.copy_(self.head_sh[:V])
            row_nu = self.h_nu_sh[:V].mean(dim=-1).clone()
        return row_nu

    @torch.no_grad()
    def step(
        self,
        lr: float,
        adam_lr: float,
        gW_full_or_pad,
        head_works_list,
        mom_cd_frac: float = 0.0,
        batch_mult: float = 1.0,
        emb_wd_scale: float = 1.0,
        fball_r_step: float = 1.0,
    ):
        self.t += 1
        dev = self.dev
        use_dist = dist.is_initialized() and self.world > 1

        eff_pow = max(0.25, float(batch_mult)) if self.horizon_b2 else 1.0
        b2_head_eff = self.b2 ** eff_pow
        self.cum_b1 *= self.b1
        self.cum_b2_head *= b2_head_eff
        cool_m = self.m_target - (self.m_target - 0.85) * max(0.0, min(1.0, float(mom_cd_frac)))
        w_t = min(1.0, float(self.t) / max(1.0, float(self.mom_warm_steps)))
        mom_val = (1.0 - w_t) * 0.85 + w_t * cool_m

        # 1. Single-call flat DDP all_reduce for (muon + adam) grads
        if use_dist:
            off = 0
            for p in self._sync_params:
                n = p.numel()
                if p.grad is not None:
                    self._sync_buf[off:off + n].copy_(p.grad.detach().reshape(-1).float())
                else:
                    self._sync_buf[off:off + n].zero_()
                off += n
            dist.all_reduce(self._sync_buf, op=dist.ReduceOp.AVG)
            off = 0
            for p in self._sync_params:
                n = p.numel()
                if p.grad is None:
                    p.grad = self._sync_buf[off:off + n].view_as(p).to(p.dtype).clone()
                else:
                    p.grad.copy_(self._sync_buf[off:off + n].view_as(p).to(p.dtype))
                off += n

        # 2. Sharded Global-Frobenius AdamH on `lm_head`
        is_gloo = use_dist and dist.get_backend() == "gloo"
        for wk in head_works_list:
            wk.wait()
        head_works_list.clear()
        if is_gloo and gW_full_or_pad is not None:
            self.g_head_sh.zero_()
            if self.head_valid_rows > 0:
                self.g_head_sh[:self.head_valid_rows].copy_(gW_full_or_pad[self.head_r0:self.head_r1])
        elif not use_dist and gW_full_or_pad is not None:
            self.g_head_sh.copy_(gW_full_or_pad[:self.head_per_rank])
        if self.head_has_pad and self.head_valid_rows < self.head_per_rank:
            self.g_head_sh[self.head_valid_rows:].zero_()
            self.head_sh[self.head_valid_rows:].zero_()

        gh_sq = self.g_head_sh.double().square().sum()
        if use_dist:
            dist.all_reduce(gh_sq, op=dist.ReduceOp.SUM)
        gnorm_head = gh_sq.clamp(min=0.0).sqrt().float()
        head_clip = torch.clamp(self.mgn / gnorm_head.clamp(min=1e-12), max=1.0)

        one_m_b2_t = torch.tensor(1.0 - b2_head_eff, dtype=torch.float32, device=dev)
        bc1_t = torch.tensor(max(1e-8, 1.0 - self.cum_b1), dtype=torch.float32, device=dev)
        bc2_t = torch.tensor(max(1e-8, 1.0 - self.cum_b2_head), dtype=torch.float32, device=dev)
        lr_t = torch.tensor(float(lr), dtype=torch.float32, device=dev)

        u_sh, sc_loc = OZ._adamh_sh1_c(
            self.head_sh, self.g_head_sh, self.h_mu_sh, self.h_nu_sh,
            head_clip, self.b1, one_m_b2_t, bc1_t, bc2_t, self.eps,
            self.head_row_eq, self.head_r0_priv_t, self.head_s_eq, self.head_valid_mask,
        )
        if use_dist:
            dist.all_reduce(sc_loc, op=dist.ReduceOp.SUM)
        h_bf16_sh = OZ._adamh_sh2_c(self.head_sh, u_sh, sc_loc, lr_t, self.act_dtype)
        if use_dist:
            dist.all_gather_into_tensor(self.head_act_pad, h_bf16_sh.contiguous())
        else:
            self.head_act_pad[:self.head_vocab].copy_(h_bf16_sh[:self.head_vocab])

        # 3. Hyperball MuonH (PolarExpress-5 + Frobenius-sphere norm retraction) on 2D block matrices + 3D MoE expert banks
        all_muon_p = self.muon_params + self.muon_3d_params
        all_muon_b = self.muon_buf + self.muon_3d_buf
        m_grads = [p.grad if p.grad is not None else torch.zeros_like(p) for p in all_muon_p]
        gnorm_muon = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(m_grads)))
        m_clip = torch.clamp(self.mgn / gnorm_muon.clamp(min=1e-12), max=1.0)
        torch._foreach_mul_(m_grads, m_clip)
        torch._foreach_mul_(all_muon_b, mom_val)
        torch._foreach_add_(all_muon_b, m_grads)
        upd_all = torch._foreach_add(m_grads, torch._foreach_mul(all_muon_b, mom_val))
        n2d = len(self.muon_params)
        upd = upd_all[:n2d]
        upd3 = upd_all[n2d:]
        for key, idx in self.groups.items():
            ps = [self.muon_params[i] for i in idx]
            tr = [p.shape[0] > p.shape[1] for p in ps]
            U = torch.stack([upd[i].mT if t else upd[i] for i, t in zip(idx, tr)])
            P = torch.stack([p.mT if t else p for p, t in zip(ps, tr)])
            O = OZ.polar_express_fp32(U)
            newP = OZ.norm_preserving(P, O, lr, fball_r_step)
            for p, t, q in zip(ps, tr, newP.unbind(0)):
                p.copy_(q.mT if t else q)
        for key, idx in self.groups_3d.items():
            E_k = key[0]
            ps = [self.muon_3d_params[i] for i in idx]
            tr = [p.shape[1] > p.shape[2] for p in ps]
            # Flatten [len(idx), E, m, n] -> [len(idx)*E, m, n], sharded across world if divisible
            U = torch.cat([upd3[i].transpose(-1, -2) if t else upd3[i] for i, t in zip(idx, tr)], dim=0)
            P = torch.cat([p.transpose(-1, -2) if t else p for p, t in zip(ps, tr)], dim=0)
            n_tot = U.shape[0]
            if use_dist and (n_tot % self.world == 0):
                per = n_tot // self.world
                r0 = self.rank * per
                O_loc = OZ.polar_express_fp32(U[r0:r0 + per])
                newP_loc = OZ.norm_preserving(P[r0:r0 + per], O_loc, lr, fball_r_step).contiguous()
                newP = torch.empty_like(P)
                dist.all_gather_into_tensor(newP, newP_loc)
            else:
                O = OZ.polar_express_fp32(U)
                newP = OZ.norm_preserving(P, O, lr, fball_r_step)
            for k_i, (p, t) in enumerate(zip(ps, tr)):
                q = newP[k_i * E_k:(k_i + 1) * E_k]
                p.copy_(q.transpose(-1, -2) if t else q)

        # 4. AdamW on `embed` (emb_wd) + 1D/3D params (wd=0)
        a_grads = [p.grad for p in self.adam_params if p.grad is not None]
        if a_grads:
            gnorm_adam = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(a_grads)))
            a_clip = torch.clamp(self.mgn / gnorm_adam.clamp(min=1e-12), max=1.0)
            torch._foreach_mul_(a_grads, a_clip)
        else:
            gnorm_adam = torch.zeros((), dtype=torch.float32, device=dev)
        for grp in self.adam.param_groups:
            grp["lr"] = float(adam_lr)
        self.adam.param_groups[0]["weight_decay"] = self.emb_wd * max(0.0, float(emb_wd_scale))
        self.adam.step()

        # 5. Batched aux-loss-free MoE router_bias update (1 all_reduce per step, 100% grad_ckpt safe)
        if self.muon_3d_params:
            from moe_ffn import update_all_moe_balances
            update_all_moe_balances(self.model)

        return {"gnorm_muon": gnorm_muon, "gnorm_head": gnorm_head, "gnorm_adam": gnorm_adam}
