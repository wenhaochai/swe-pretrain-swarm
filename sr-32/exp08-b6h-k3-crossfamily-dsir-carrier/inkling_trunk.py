"""Modular Unlooped/Looped Inkling 2 Mini Trunk (`13:30` & `15:10 UTC` Owner Direction + Group D SM90 Kernels).

Integrates:
1. Unlooped (`loop_num_passes = 1`, `18L` physical layers, `has_msg_gates = False` -> zero dead DDP/ZeRO-1 params)
   and looped (`loop_num_passes >= 2`) Inkling 2 Mini configurations with `5:1` sliding-1024 : full-32K (`L5, L11, L17`),
   4-tap causal K/V + post-sublayer short convolutions, relative-lag bias (`d_rel=16, rel_extent=1024`), and `BlockAttnRes`
   (`n_layers_per_attn_res_block = 3`).
2. `SublayerScale(attn_sublayer_scale=2.0, mlp_sublayer_scale=0.5)` (`sr-04`) fused into compiled post-sublayer epilogues.
3. `#33e57c7` (`indep_head + emb_sqrtD`) independent embedding/head initialization + `DualSurface` (`set_surface_rows` /
   `fold_surface_rows` / `embed_tokens` 100% plug-compatible with `MHGAU`).
4. Group D Hopper SM90 kernels:
   - `inkling_attn_fused` (`sr-72` tile-lag Triton sliding-1024 + self-tested `sr-48` `SplitBandInklingAttn` Full-32K FA)
   - `inkling_attnres` (`sr-71` fused `BlockAttnRes` forward + persistent-tile backward)
   - `inkling_sconv` (`sr-71` opaque `sr71::dyn_sconv` custom op preventing 31 ms Inductor N-reduction fusion)
   - `inkling_static_sconv` (`sr-54` zero-spill SM90 Triton `sr54::static_sconv` custom op replacing 66+66 `F.pad` copies)
"""
from __future__ import annotations

import math
import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _torch_ckpt

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import lexical as LEX
from inkling_msar12 import unit_msar_12tap
from inkling_sconv import dynamic_sconv
from inkling_static_sconv import static_sconv
from inkling_attnres import (
    block_attn_res as _fused_block_attn_res,
    block_attn_res_rms_norm as _fused_block_ar_rms_norm,
    block_attn_res_rms_norm_3way as _fused_block_ar_rms_norm_3way,
    message_attn_res_all as _fused_message_attn_res_all,
    rms_norm_bf16 as _triton_rms_norm_bf16,
    unweighted_rms_norm_bf16 as _triton_unweighted_rms_norm_bf16,
)

from inkling_attn_fourier import inkling_attn_fourier, projected_rel_proj

try:
    import triton  # noqa: F401
    from inkling_attn_fused import inkling_attn_fused, precompute_attn_bounds
    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False
    inkling_attn_fused = None
    precompute_attn_bounds = None


def _use_triton_kernels(t: torch.Tensor) -> bool:
    return _HAS_TRITON and (t.is_cuda or os.environ.get("TRITON_INTERPRET") == "1")


INKLING_CONFIG = dict(
    arch="inkling_2_mini",
    vocab=32768,
    bos_id=0,
    eos_id=8,
    eval_sink_bos=True,
    seq_len=32768,
    hidden=1024,
    layers=18,
    heads=16,
    kv_heads=4,
    head_dim=64,
    inter=3072,
    d_rel=16,
    rel_extent=1024,
    sliding_window_size=1024,
    sliding_window_every_n=6,
    full_attn_offset=-1,
    full_attn_layers=(),
    sconv_kernel_size=4,
    sconv_init_std=0.02,
    n_layers_per_attn_res_block=3,
    loop_start=3,
    loop_end=15,
    loop_num_passes=1,
    loop_gate_rank=32,
    checkpoint_loop=False,
    attn_sublayer_scale=2.0,
    mlp_sublayer_scale=0.5,
    mlp_down_radius_scale=0.408248290463863,
    use_xsa_full=False,
    mlp_gate_softcap=4.0,
    mlp_up_softcap=25.0,
    log_scaling_alpha=0.1,
    log_scaling_n_floor=8192,
    eps=1e-6,
    head_bias=False,
    emb_drop=0.0,
    use_smear=True,
    use_x0_mlp=False,
    use_boundary_msar=True,
    msar_bstride=0,
    attn_fourier=True,
    fourier_near=64,
    fourier_nfreq=32,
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


def _block_attn_res_dispatch(normed_blocks: list, partial: torch.Tensor, query: torch.Tensor, eps: float):
    if _use_triton_kernels(partial):
        return _fused_block_attn_res(normed_blocks, partial, query, eps)
    return _block_attn_res_impl(normed_blocks, partial, query, eps)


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
    q_raw = F.linear(q_in, wq.to(torch.bfloat16)).view(N, H, hd)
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
):
    N = q_in.shape[0]
    ls = log_scale[:, None, None]
    q_raw = F.linear(q_in, wq.to(torch.bfloat16)).view(N, H, hd)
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
    sub_scale: float,
):
    N = q_in.shape[0]
    gate = torch.sigmoid(F.linear(q_in, wo_gate.to(torch.bfloat16)).float())
    gated = (attn_out.reshape(N, -1).float() * gate).to(q_in.dtype)
    proj = F.linear(gated, wo.to(torch.bfloat16))
    out = static_sconv(proj, pa_sconv_w, same1, same2, same3).float()
    return out * sub_scale if sub_scale != 1.0 else out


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
    sub_scale: float,
):
    h = rms_norm_f32(mlp_in_f32, ln_w, eps).to(torch.bfloat16)
    gate = F.linear(h, wg.to(torch.bfloat16)).float()
    up = F.linear(h, wu.to(torch.bfloat16)).float()
    act = (softcap(gate, gate_cap) * torch.sigmoid(gate) * softcap(up, up_cap)).to(torch.bfloat16)
    out = F.linear(act, wd.to(torch.bfloat16))
    res = static_sconv(out, pm_sconv_w, same1, same2, same3).float()
    return res * sub_scale if sub_scale != 1.0 else res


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
    sub_scale: float,
):
    gate = F.linear(h, wg.to(torch.bfloat16)).float()
    up = F.linear(h, wu.to(torch.bfloat16)).float()
    act = (softcap(gate, gate_cap) * torch.sigmoid(gate) * softcap(up, up_cap)).to(torch.bfloat16)
    out = F.linear(act, wd.to(torch.bfloat16))
    res = static_sconv(out, pm_sconv_w, same1, same2, same3).float()
    return res * sub_scale if sub_scale != 1.0 else res


_BLOCK_AR = _block_attn_res_dispatch
_MSG_GATE = _msg_gate_fn
_SLIDE_PRE = _sliding_attn_pre
_FULL_PRE = _full_attn_pre
_ATTN_POST = _attn_out_and_sconv
_MLP_POST = _mlp_and_sconv
_MLP_POST_NORMED = _mlp_normed_and_sconv
_IS_COMPILED = False


def reset_compiled_inkling_blocks():
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MLP_POST_NORMED, _MSG_GATE, _IS_COMPILED
    _SLIDE_PRE = _sliding_attn_pre
    _FULL_PRE = _full_attn_pre
    _ATTN_POST = _attn_out_and_sconv
    _MLP_POST = _mlp_and_sconv
    _MLP_POST_NORMED = _mlp_normed_and_sconv
    _MSG_GATE = _msg_gate_fn
    _IS_COMPILED = False


def compile_inkling_blocks(**kw):
    """Compile the fixed-shape dense projection/norm/short-conv/gate stages; Triton attention runs directly."""
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MLP_POST_NORMED, _MSG_GATE, _IS_COMPILED
    if _IS_COMPILED:
        return
    try:
        torch._dynamo.config.cache_size_limit = max(64, int(getattr(torch._dynamo.config, "cache_size_limit", 8)))
    except Exception:
        pass
    _SLIDE_PRE = torch.compile(_sliding_attn_pre, **kw)
    _FULL_PRE = torch.compile(_full_attn_pre, **kw)
    _ATTN_POST = torch.compile(_attn_out_and_sconv, **kw)
    _MLP_POST = torch.compile(_mlp_and_sconv, **kw)
    _MLP_POST_NORMED = torch.compile(_mlp_normed_and_sconv, **kw)
    _MSG_GATE = torch.compile(_msg_gate_fn, **kw)
    _IS_COMPILED = True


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


def is_inkling_layer_sliding(
    layer_idx: int,
    n_layers_tot: int,
    sw_every: int,
    full_attn_offset: int = -1,
    full_attn_layers=(),
) -> bool:
    if full_attn_layers:
        return int(layer_idx) not in {int(x) for x in full_attn_layers}
    sw_ev = max(1, int(sw_every))
    if int(full_attn_offset) >= 0:
        return (int(layer_idx) % sw_ev) != int(full_attn_offset)
    return (((int(layer_idx) + 1) % sw_ev != 0) and (int(layer_idx) != int(n_layers_tot) - 1))


class InklingBlock(nn.Module):
    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        D, H, KV, hd, I = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"], c["inter"]
        d_rel, rel_ext, sconv = c["d_rel"], c["rel_extent"], c["sconv_kernel_size"]
        self.layer_idx = layer_idx
        sw_every = max(1, int(c.get("sliding_window_every_n", 6)))
        n_layers_tot = int(c["layers"])
        self.is_sliding = is_inkling_layer_sliding(
            layer_idx,
            n_layers_tot,
            sw_every,
            int(c.get("full_attn_offset", -1)),
            c.get("full_attn_layers", ()),
        )
        self.use_xsa = bool(c.get("use_xsa_full", False)) and (not self.is_sliding)
        self.is_loop_layer = (c["loop_start"] <= layer_idx < c["loop_end"])
        self.has_msg_gates = bool(self.is_loop_layer and int(c.get("loop_num_passes", 1)) > 1)
        b_sz = int(c["n_layers_per_attn_res_block"])
        self.is_block_boundary = (layer_idx % b_sz == 0)
        n_boundaries = (int(c["layers"]) + b_sz - 1) // b_sz
        msar_bstride = int(c.get("msar_bstride", 0)) or max(1, (n_boundaries + 3) // 4)
        use_msar = bool(c.get("use_boundary_msar", True)) and self.is_block_boundary and ((layer_idx // b_sz) % msar_bstride == 0)
        if use_msar:
            w_msar = torch.zeros((12, 1, D), dtype=torch.float32)
            for r in range(1, 12):
                w_msar[r].fill_(0.5 ** r)
            self.msar_w12 = nn.Parameter(w_msar)
        else:
            self.register_parameter("msar_w12", None)
        self.H, self.KV, self.hd, self.d_rel = H, KV, hd, d_rel
        self.window = c["sliding_window_size"]
        self.rel_ext = rel_ext
        self.attn_fourier = bool(c.get("attn_fourier", True))
        self.fourier_near = int(c.get("fourier_near", 64))
        self.fourier_nfreq = int(c.get("fourier_nfreq", 32))
        self.qk_clip = float(c.get("qk_l2_clip_threshold", 2.0 * math.sqrt(hd)))
        self.rel_clip = float(c.get("rel_l2_clip_threshold", 2.0 * math.sqrt(d_rel)))
        self.gate_cap = float(c["mlp_gate_softcap"])
        self.up_cap = float(c["mlp_up_softcap"])
        self.attn_sub_scale = float(c.get("attn_sublayer_scale", 1.0))
        self.mlp_sub_scale = float(c.get("mlp_sublayer_scale", 1.0))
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

        self.gate_proj = nn.Linear(D, I, bias=False)
        self.up_proj = nn.Linear(D, I, bias=False)
        self.down_proj = nn.Linear(I, D, bias=False)
        if bool(c.get("use_x0_mlp", False)):
            self.x0_mlp_gate = nn.Parameter(torch.zeros(1))
        else:
            self.register_parameter("x0_mlp_gate", None)

        if self.has_msg_gates:
            self.q_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.k_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.v_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.mlp_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)

    def forward(self, hidden_states: torch.Tensor, normed_blocks: list, messages, meta):
        q, k, v, rel_states, sinks, q_in = _ckpt_pre(self, hidden_states, normed_blocks, messages, meta)
        attn_out = _ckpt_attn(self, q, k, v, rel_states, sinks, meta)
        return _ckpt_post(self, attn_out, q_in, hidden_states, normed_blocks, messages, meta)


def _ckpt_pre(blk: InklingBlock, hidden_states: torch.Tensor, normed_blocks: list, messages, meta, eager: bool = False):
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, bounds_fl, split_meta, _x0_norm = meta
    dtype = hidden_states.dtype
    use_eager = eager or (not torch.is_grad_enabled())
    slide_fn = _sliding_attn_pre if use_eager else _SLIDE_PRE
    full_fn = _full_attn_pre if use_eager else _FULL_PRE
    msg_fn = _msg_gate_fn if use_eager else _MSG_GATE
    use_triton_ar = _use_triton_kernels(hidden_states)
    if blk.is_sliding:
        if (messages is None or not blk.has_msg_gates) and use_triton_ar:
            if blk.attn_res_query is None:
                q_in = k_in = v_in = _triton_rms_norm_bf16(hidden_states, blk.input_layernorm, blk.eps, out_dtype=dtype)
            else:
                q_in = k_in = v_in = _fused_block_ar_rms_norm(
                    normed_blocks, hidden_states, blk.attn_res_query, blk.input_layernorm, blk.eps, out_dtype=dtype
                )
        else:
            h_in = hidden_states if blk.attn_res_query is None else _BLOCK_AR(
                normed_blocks, hidden_states, blk.attn_res_query, blk.eps
            )
            if messages is None or not blk.has_msg_gates:
                q_in = k_in = v_in = rms_norm_f32(h_in, blk.input_layernorm, blk.eps).to(dtype)
            else:
                qm, km, vm, mm = messages
                q_in = rms_norm_f32(msg_fn(h_in, qm, blk.q_msg_gate.down_proj.weight, blk.q_msg_gate.forget_gate_proj.weight, blk.q_msg_gate.message_gate_proj.weight, blk.eps), blk.input_layernorm, blk.eps).to(dtype)
                k_in = rms_norm_f32(msg_fn(h_in, km, blk.k_msg_gate.down_proj.weight, blk.k_msg_gate.forget_gate_proj.weight, blk.k_msg_gate.message_gate_proj.weight, blk.eps), blk.input_layernorm, blk.eps).to(dtype)
                v_in = rms_norm_f32(msg_fn(h_in, vm, blk.v_msg_gate.down_proj.weight, blk.v_msg_gate.forget_gate_proj.weight, blk.v_msg_gate.message_gate_proj.weight, blk.eps), blk.input_layernorm, blk.eps).to(dtype)
        q, k, v, rel_states, sinks = slide_fn(
            q_in, k_in, v_in,
            blk.q_proj.weight, blk.q_scale,
            blk.k_proj.weight, blk.k_sconv,
            blk.v_proj.weight, blk.v_sconv,
            blk.sink_proj.weight, blk.rel_linear.weight, blk.rel_scale,
            same1, same2, same3,
            blk.H, blk.KV, blk.hd, blk.d_rel, blk.qk_clip, blk.rel_clip, blk.eps,
        )
    else:
        if (messages is None or not blk.has_msg_gates) and use_triton_ar and blk.attn_res_query is not None:
            q_in, k_in, v_in = _fused_block_ar_rms_norm_3way(
                normed_blocks,
                hidden_states,
                blk.attn_res_query,
                blk.q_input_layernorm,
                blk.k_input_layernorm,
                blk.v_input_layernorm,
                blk.eps,
                out_dtype=dtype,
            )
        else:
            if blk.attn_res_query is None:
                qh = kh = vh = hidden_states
            else:
                qh, kh, vh = _BLOCK_AR(normed_blocks, hidden_states, blk.attn_res_query, blk.eps)
            if messages is not None and blk.has_msg_gates:
                qm, km, vm, mm = messages
                qh = msg_fn(qh, qm, blk.q_msg_gate.down_proj.weight, blk.q_msg_gate.forget_gate_proj.weight, blk.q_msg_gate.message_gate_proj.weight, blk.eps)
                kh = msg_fn(kh, km, blk.k_msg_gate.down_proj.weight, blk.k_msg_gate.forget_gate_proj.weight, blk.k_msg_gate.message_gate_proj.weight, blk.eps)
                vh = msg_fn(vh, vm, blk.v_msg_gate.down_proj.weight, blk.v_msg_gate.forget_gate_proj.weight, blk.v_msg_gate.message_gate_proj.weight, blk.eps)
            q_in = rms_norm_f32(qh, blk.q_input_layernorm, blk.eps).to(dtype)
            k_in = rms_norm_f32(kh, blk.k_input_layernorm, blk.eps).to(dtype)
            v_in = rms_norm_f32(vh, blk.v_input_layernorm, blk.eps).to(dtype)
        q, k, v, rel_states, sinks = full_fn(
            q_in, k_in, v_in,
            blk.q_proj.weight, blk.q_scale,
            blk.k_proj.weight, blk.k_sconv_static, blk.k_sconv_proj.weight,
            blk.v_proj.weight, blk.v_sconv_static, blk.v_sconv_proj.weight,
            blk.sink_proj.weight, blk.rel_linear.weight, blk.rel_scale,
            log_scale, same1, same2, same3,
            blk.H, blk.KV, blk.hd, blk.d_rel, blk.qk_clip, blk.rel_clip, blk.eps,
        )
    return q, k, v, rel_states, sinks, q_in


def _ckpt_attn(blk: InklingBlock, q, k, v, rel_states, sinks, meta):
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, bounds_fl, split_meta, _x0_norm = meta
    if _use_triton_kernels(q):
        if blk.attn_fourier:
            out = inkling_attn_fourier(
                q, k, v, rel_states, blk.rel_proj.weight, sinks,
                doc_start, doc_end, blk.is_sliding, blk.window, blk.rel_ext,
                near=blk.fourier_near, nfreq=blk.fourier_nfreq,
            )
        else:
            out = inkling_attn_fused(
                q, k, v, rel_states, blk.rel_proj.weight, sinks,
                doc_start, doc_end, blk.is_sliding, blk.window, blk.rel_ext,
                bounds_sl if blk.is_sliding else bounds_fl,
                split_meta=None if blk.is_sliding else split_meta,
            )
    else:
        rel_w = (
            projected_rel_proj(
                blk.rel_proj.weight, blk.rel_ext, blk.window, blk.is_sliding,
                near=blk.fourier_near, nfreq=blk.fourier_nfreq,
            )
            if blk.attn_fourier
            else blk.rel_proj.weight
        )
        out = inkling_attn_ref(
            q, k, v, rel_states, rel_w, sinks,
            cu_seqlens, blk.is_sliding, blk.window, blk.rel_ext,
        )
    if blk.use_xsa:
        g = blk.H // blk.KV
        y_g = out.float().view(-1, blk.KV, g, blk.hd)
        vn = F.normalize(v.float(), dim=-1, eps=1e-6).unsqueeze(2)
        out = (y_g - (y_g * vn).sum(dim=-1, keepdim=True) * vn).view_as(out).to(out.dtype)
    return out


def _ckpt_post(blk: InklingBlock, attn_out, q_in, hidden_states: torch.Tensor, normed_blocks: list, messages, meta, eager: bool = False):
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, bounds_fl, split_meta, x0_norm = meta
    dtype = hidden_states.dtype
    use_eager = eager or (not torch.is_grad_enabled())
    attn_post_fn = _attn_out_and_sconv if use_eager else _ATTN_POST
    mlp_post_fn = _mlp_and_sconv if use_eager else _MLP_POST
    mlp_normed_fn = _mlp_normed_and_sconv if use_eager else _MLP_POST_NORMED
    msg_fn = _msg_gate_fn if use_eager else _MSG_GATE
    use_triton_ar = _use_triton_kernels(hidden_states)
    block_residual = hidden_states
    a_f32 = attn_post_fn(
        attn_out, q_in, blk.o_gate_proj.weight, blk.o_proj.weight,
        blk.post_attn_sconv, same1, same2, same3, blk.attn_sub_scale,
    )
    if blk.is_block_boundary:
        normed_br = (
            _triton_unweighted_rms_norm_bf16(block_residual, blk.eps, out_dtype=dtype)
            if use_triton_ar
            else unweighted_rms_norm_f32(block_residual, blk.eps).to(dtype)
        )
        if blk.msar_w12 is not None:
            u_msar = unit_msar_12tap(normed_br, blk.msar_w12, doc_start, doc_end)
            normed_br_msar = (
                _triton_unweighted_rms_norm_bf16(u_msar, blk.eps, out_dtype=dtype)
                if use_triton_ar
                else unweighted_rms_norm_f32(u_msar, blk.eps).to(dtype)
            )
            mlp_blocks = [*normed_blocks, normed_br, normed_br_msar]
        else:
            normed_br_msar = None
            mlp_blocks = [*normed_blocks, normed_br]
        residual = a_f32
    else:
        normed_br = None
        normed_br_msar = None
        mlp_blocks = normed_blocks
        residual = block_residual.float() + a_f32

    if messages is None or not blk.has_msg_gates:
        if use_triton_ar:
            h_mlp = _fused_block_ar_rms_norm(
                mlp_blocks, residual, blk.mlp_res_query, blk.post_attention_layernorm, blk.eps, out_dtype=dtype
            )
        else:
            m_in = _BLOCK_AR(mlp_blocks, residual, blk.mlp_res_query, blk.eps)
            h_mlp = rms_norm_f32(m_in, blk.post_attention_layernorm, blk.eps).to(dtype)
        if blk.x0_mlp_gate is not None and x0_norm is not None:
            h_mlp = (h_mlp.float() + blk.x0_mlp_gate.float() * x0_norm.float()).to(dtype)
        m_f32 = mlp_normed_fn(
            h_mlp,
            blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight,
            blk.post_mlp_sconv, same1, same2, same3, blk.gate_cap, blk.up_cap,
            blk.mlp_sub_scale,
        )
    else:
        m_in = _BLOCK_AR(mlp_blocks, residual, blk.mlp_res_query, blk.eps)
        m_in = msg_fn(
            m_in, messages[3],
            blk.mlp_msg_gate.down_proj.weight, blk.mlp_msg_gate.forget_gate_proj.weight, blk.mlp_msg_gate.message_gate_proj.weight,
            blk.eps,
        )
        m_f32 = mlp_post_fn(
            m_in, blk.post_attention_layernorm,
            blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight,
            blk.post_mlp_sconv, same1, same2, same3, blk.gate_cap, blk.up_cap, blk.eps,
            blk.mlp_sub_scale,
        )
    return (residual + m_f32).to(dtype), normed_br, normed_br_msar


def split_block(blk: InklingBlock, hidden_states: torch.Tensor, normed_blocks: list, messages, meta):
    """`checkpoint(pre, eager=True) -> attention (kept) -> checkpoint(post, eager=True)` (avoids N3 compile-in-ckpt)."""
    q, k, v, rel_states, sinks, q_in = _torch_ckpt(
        _ckpt_pre, blk, hidden_states, normed_blocks, messages, meta, True, use_reentrant=False
    )
    attn_out = _ckpt_attn(blk, q, k, v, rel_states, sinks, meta)
    return _torch_ckpt(
        _ckpt_post, blk, attn_out, q_in, hidden_states, normed_blocks, messages, meta, True, use_reentrant=False
    )


class Inkling2Mini(nn.Module):
    is_inkling = True

    def __init__(self, c=INKLING_CONFIG, skip_init: bool = False):
        super().__init__()
        self.c = dict(INKLING_CONFIG)
        self.c.update(c)
        self.c["arch"] = "inkling_2_mini"
        if "mlp_dim" in self.c and "inter" not in c:
            self.c["inter"] = int(self.c["mlp_dim"])
        assert self.c["loop_start"] > 0 and self.c["loop_start"] % self.c["n_layers_per_attn_res_block"] == 0
        assert self.c["loop_end"] % self.c["n_layers_per_attn_res_block"] == 0
        assert self.c["loop_num_passes"] >= 1
        D = int(self.c["hidden"])
        n_passes = int(self.c["loop_num_passes"])
        num_loop = int(self.c["loop_end"] - self.c["loop_start"])
        self.embed = nn.Embedding(int(self.c["vocab"]), D)
        if bool(self.c.get("use_smear", False)):
            self.smear_gate = nn.Parameter(torch.zeros(D))
        else:
            self.register_parameter("smear_gate", None)
        self.embed_norm = nn.Parameter(torch.ones(D))
        self.layers = nn.ModuleList([InklingBlock(self.c, i) for i in range(int(self.c["layers"]))])
        if n_passes > 1:
            self.message_queries = nn.Parameter(torch.zeros(num_loop, 4, D))
        else:
            self.register_parameter("message_queries", None)
        self.final_input_query = nn.Parameter(torch.zeros(D))
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, int(self.c["vocab"]), bias=bool(self.c.get("head_bias", False)))
        self.register_buffer("head_bias_buf", torch.zeros(int(self.c["vocab"]), dtype=torch.float32), persistent=True)
        self._has_head_bias_buf = False

        # Non-persistent compile-away DualSurface buffers (folded into weights before save)
        self.register_buffer("surface_rows", None, persistent=False)
        self.register_buffer("head_surface_rows", None, persistent=False)
        self.register_buffer("disp_gate", None, persistent=False)
        self.disp_mode = str(self.c.get("disp_mode", "pos_excess"))
        self.priv_drop_p = 0.0
        self.emb_drop_p = float(self.c.get("emb_drop", 0.0))
        self._ws_dirty = True
        self._compile_disabled = False
        self._force_ckpt_loop = False
        if not skip_init and self.embed.weight.device.type != "meta":
            self.init_weights()

    def compile_blocks(self, **kw):
        compile_inkling_blocks(**kw)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        hb_key = prefix + "head_bias_buf"
        if hb_key not in state_dict:
            dev = self.embed.weight.device if not self.embed.weight.is_meta else torch.device("cpu")
            state_dict[hb_key] = torch.zeros(int(self.c["vocab"]), dtype=torch.float32, device=dev)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        if self.head_bias_buf is not None and not self.head_bias_buf.is_meta:
            self._has_head_bias_buf = bool(float(self.head_bias_buf.detach().abs().max().item()) > 0.0)

    @torch.no_grad()
    def set_head_bias_buf(self, bias_1d: torch.Tensor | None):
        if bias_1d is None or bias_1d.numel() == 0:
            self.head_bias_buf.zero_()
            self._has_head_bias_buf = False
            return
        self.head_bias_buf.copy_(bias_1d.to(device=self.head_bias_buf.device, dtype=torch.float32))
        self._has_head_bias_buf = bool(float(self.head_bias_buf.detach().abs().max().item()) > 0.0)

    def embed_tokens(self, ids: torch.Tensor) -> torch.Tensor:
        rows = getattr(self, "surface_rows", None)
        if rows is None or rows.numel() == 0:
            return self.embed(ids)
        return LEX.embed(ids, self.embed.weight, rows)

    @torch.no_grad()
    def set_surface_rows(self, rows: torch.Tensor, use_in_surface: bool = True, use_surf_head: bool = True):
        if rows is None:
            self.surface_rows = None
            self.head_surface_rows = None
            return
        r = rows.to(device=self.embed.weight.device, dtype=torch.long)
        if use_in_surface:
            self.surface_rows = r.clone()
            LEX.zero_non_owner_(self.embed.weight.data, self.surface_rows)
        else:
            self.surface_rows = None
        if use_surf_head:
            self.head_surface_rows = r.clone()
            LEX.zero_non_owner_(self.lm_head.weight.data, self.head_surface_rows)
        else:
            self.head_surface_rows = None
        self._ws_dirty = True

    @torch.no_grad()
    def fold_surface_rows(self):
        if getattr(self, "surface_rows", None) is not None and self.surface_rows.numel() > 0:
            LEX.fold_surface_rows_(self.embed.weight.data, self.surface_rows)
            self.surface_rows = None
            self._ws_dirty = True
        if getattr(self, "head_surface_rows", None) is not None and self.head_surface_rows.numel() > 0:
            LEX.fold_surface_rows_(self.lm_head.weight.data, self.head_surface_rows)
            self.head_surface_rows = None
            self._ws_dirty = True

    def effective_bias(self):
        b = self.lm_head.bias
        if b is not None:
            g = self.disp_gate
            if g is not None and g.numel() > 0:
                b_med = b.detach().median()
                diff = b - b_med
                if self.disp_mode == "full_center":
                    b = b_med + g * diff
                else:
                    b = b_med + g * torch.clamp(diff, min=0.0) + torch.clamp(diff, max=0.0)
        if getattr(self, "_has_head_bias_buf", False) and self.head_bias_buf is not None:
            return self.head_bias_buf if b is None else (b.float() + self.head_bias_buf)
        return b

    def mark_weights_dirty(self):
        self._ws_dirty = True

    def set_dropout(self, emb_p: float = 0.0):
        self.emb_drop_p = max(0.0, float(emb_p))

    @torch.no_grad()
    def init_weights(self, seed: int = 1337):
        dev = self.embed.weight.device
        g = torch.Generator(device="cpu").manual_seed(int(seed))

        def tn(shape):
            t = torch.empty(shape, dtype=torch.float32)
            nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g)
            return t.to(dev)

        D = int(self.c["hidden"])
        sconv_std = float(self.c.get("sconv_init_std", 0.02))
        z_emb = tn(self.embed.weight.shape)
        z_head = tn(self.lm_head.weight.shape)
        self.embed.weight.copy_(z_emb / math.sqrt(D))
        self.lm_head.weight.copy_(z_head / math.sqrt(D))
        if self.lm_head.bias is not None:
            self.lm_head.bias.zero_()
        if self.smear_gate is not None:
            self.smear_gate.zero_()
        if self.head_bias_buf is not None:
            self.head_bias_buf.zero_()
        self._has_head_bias_buf = False

        self.embed_norm.fill_(1.0)
        self.norm.fill_(1.0)
        self.final_input_query.zero_()
        if self.message_queries is not None:
            self.message_queries.zero_()

        down_r = float(self.c.get("mlp_down_radius_scale", 1.0))
        for blk in self.layers:
            for m in blk.modules():
                if isinstance(m, nn.Linear):
                    m.weight.copy_(tn(m.weight.shape) / math.sqrt(m.weight.shape[1]))
            if down_r != 1.0:
                blk.down_proj.weight.mul_(down_r)
            if blk.attn_res_query is not None:
                blk.attn_res_query.zero_()
            blk.mlp_res_query.zero_()
            if blk.x0_mlp_gate is not None:
                blk.x0_mlp_gate.zero_()
            if blk.msar_w12 is not None:
                blk.msar_w12.zero_()
                for r in range(1, 12):
                    blk.msar_w12[r].fill_(0.5 ** r)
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
        self._ws_dirty = True

    reset_parameters = init_weights

    def param_counts(self):
        total = sum(p.numel() for p in self.parameters())
        emb = self.embed.weight.numel()
        head = self.lm_head.weight.numel() + (self.lm_head.bias.numel() if self.lm_head.bias is not None else 0)
        non_emb = total - emb - head
        return dict(
            total_params=total,
            embed_params=emb,
            lm_head_params=head,
            embed_plus_head_params=emb + head,
            non_embed_params=non_emb,
            active_non_embed_params=non_emb,
        )

    def hidden(self, ids: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int = 0, num_passes=None):
        """ids [N] -> final-normed hidden states [N, D] (`bf16` on CUDA, `fp32` on CPU)."""
        n_passes = int(self.c["loop_num_passes"] if num_passes is None else num_passes)
        eps = float(self.c["eps"])
        n_toks = ids.numel()
        if n_toks == 0:
            out_dt = torch.bfloat16 if (ids.is_cuda or os.environ.get("NANOTB_CPU_BF16_TEST") == "1") else torch.float32
            return torch.empty((0, int(self.c["hidden"])), dtype=out_dt, device=ids.device)
        doc_start, doc_end, log_scale, same1, same2, same3 = build_doc_meta(
            cu_seqlens, n_toks, int(self.c["log_scaling_n_floor"]), float(self.c["log_scaling_alpha"])
        )
        use_triton_ar = _use_triton_kernels(ids)
        if use_triton_ar:
            bounds_sl, bounds_fl, split_meta = precompute_attn_bounds(
                doc_start, doc_end, n_toks,
                int(self.c["sliding_window_size"]),
                torch.is_grad_enabled(),
                rel_ext=int(self.c["rel_extent"]),
                max_seqlen=int(max_seqlen),
            )
        else:
            bounds_sl = None
            bounds_fl = None
            split_meta = None

        x_emb = self.embed_tokens(ids)
        if self.smear_gate is not None and n_toks > 1:
            sg = self.smear_gate.to(dtype=x_emb.dtype)
            s1 = same1.to(dtype=x_emb.dtype)
            x_emb = torch.cat([x_emb[:1], x_emb[1:] + (sg * s1) * x_emb[:-1]], dim=0)
        if self.priv_drop_p > 0.0 and self.training and getattr(self, "surface_rows", None) is not None and x_emb.shape[0] > 0:
            s1_d = x_emb.shape[-1] // 2
            keep_p = 1.0 - float(self.priv_drop_p)
            mask = (
                (torch.rand((x_emb.shape[0], 1), device=x_emb.device, dtype=torch.float32) < keep_p).to(x_emb.dtype)
                * (1.0 / keep_p)
            )
            x_emb = torch.cat((x_emb[:, :s1_d] * mask, x_emb[:, s1_d:]), dim=-1)
        if self.training and self.emb_drop_p > 0.0:
            x_emb = F.dropout(x_emb, p=self.emb_drop_p, training=True)
        hidden_states = (
            _triton_rms_norm_bf16(x_emb, self.embed_norm, eps, out_dtype=torch.bfloat16)
            if use_triton_ar
            else rms_norm(x_emb, self.embed_norm, eps).to(torch.bfloat16)
        )
        x0_norm = hidden_states if bool(self.c.get("use_x0_mlp", False)) else None
        meta = (doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, bounds_fl, split_meta, x0_norm)
        normed_blocks: list = []

        loop_start, loop_end = int(self.c["loop_start"]), int(self.c["loop_end"])
        # Adaptive activation checkpointing: enable automatically at >32K tokens/GPU or when DDP HBM guard triggers
        use_ckpt = torch.is_grad_enabled() and (
            bool(self.c.get("checkpoint_loop", False))
            or bool(getattr(self, "_force_ckpt_loop", False))
            or n_toks > 32768
        )

        for blk in self.layers[:loop_start]:
            new_h, nbr, nbr_msar = blk(hidden_states, normed_blocks, None, meta)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr, nbr_msar] if nbr_msar is not None else [*normed_blocks, nbr]
            hidden_states = new_h

        pre_loop_hidden = hidden_states
        pre_loop_blocks = list(normed_blocks)
        num_pre_loop_blocks = len(pre_loop_blocks)

        for blk in self.layers[loop_start:loop_end]:
            if use_ckpt:
                new_h, nbr, nbr_msar = split_block(blk, hidden_states, normed_blocks, None, meta)
            else:
                new_h, nbr, nbr_msar = blk(hidden_states, normed_blocks, None, meta)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr, nbr_msar] if nbr_msar is not None else [*normed_blocks, nbr]
            hidden_states = new_h

        if n_passes > 1 and self.message_queries is not None:
            skip_k = 2 if (self.layers[loop_start].msar_w12 is not None) else 1
            for _ in range(1, n_passes):
                prev_blocks = normed_blocks[num_pre_loop_blocks + skip_k:]
                prev_hidden = hidden_states
                hidden_states = pre_loop_hidden
                normed_blocks = list(pre_loop_blocks)
                all_msgs = (
                    _fused_message_attn_res_all(prev_blocks, prev_hidden, self.message_queries, eps)
                    if use_triton_ar
                    else message_attn_res_all(prev_blocks, prev_hidden, self.message_queries, eps)
                )
                for li, blk in enumerate(self.layers[loop_start:loop_end]):
                    msgs_i = all_msgs[li].unbind(0)
                    if use_ckpt:
                        new_h, nbr, nbr_msar = split_block(blk, hidden_states, normed_blocks, msgs_i, meta)
                    else:
                        new_h, nbr, nbr_msar = blk(hidden_states, normed_blocks, msgs_i, meta)
                    if nbr is not None:
                        normed_blocks = [*normed_blocks, nbr, nbr_msar] if nbr_msar is not None else [*normed_blocks, nbr]
                    hidden_states = new_h

        for blk in self.layers[loop_end:]:
            new_h, nbr, nbr_msar = blk(hidden_states, normed_blocks, None, meta)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr, nbr_msar] if nbr_msar is not None else [*normed_blocks, nbr]
            hidden_states = new_h

        out_dt = torch.bfloat16 if (hidden_states.is_cuda or os.environ.get("NANOTB_CPU_BF16_TEST") == "1") else torch.float32
        if use_triton_ar:
            return _fused_block_ar_rms_norm(normed_blocks, hidden_states, self.final_input_query, self.norm, eps, out_dtype=out_dt)
        final_h = _BLOCK_AR(normed_blocks, hidden_states, self.final_input_query, eps)
        return rms_norm_f32(final_h, self.norm, eps).to(out_dt)
