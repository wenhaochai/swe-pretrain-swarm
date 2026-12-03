"""Pure-Static Unlooped 18L x 1024D All-18L Orthonormal DCT-II Split-Band FA3 Inkling 2 Mini Trunk
for Cross-Family K=3 Ensemble (`exp10`: Deep-24L MHGAU + Wide-16L MHGAU + Inkling 2 Mini).

Architecture faithfully extends `/opt/start/arch/inkling_2_mini/` with verified SM90 upgrades:
  - Unlooped 18-layer D=1024, I=3072, H=16, KV=4, hd=64 (`~310.8M` params, 0% Muon pad),
  - 5:1 sliding-window-1024 : full-32K attention (`full_attn_offset=3` -> global layers `[3, 9, 15]`),
  - All-18L Orthonormal DCT-II Split-Band FA3 (`64` exact near taps + `32` DCT-II far modes, `nanotb/399`),
  - Exclusive Self Attention (`XSA`, removing self-value projection on full-attention layers `[3, 9, 15]`),
  - 4-tap `<eos>`-isolated short convolutions (`static_sconv` sliding K/V + post-sublayer, `dynamic_sconv` full K/V),
  - Zero-Extra-VRAM Fused SM90 `Canon-D + Softcap-SwiGLU` (`gate_cap=4.0`, `up_cap=25.0`),
  - Input-conditioned relative-lag bias + learned attention sinks + L2 QK/Rel clip + `SublayerScale(2.0, 0.5)`,
  - Zero-Copy `BlockAttnRes(blk_sz=3)` + aligned `BoundaryLexMixV([3, 6, 9, 12, 15, 17])` + `SMEAR`,
  - Compile-away 4-channel `DualSurface` (`surface_rows` + `head_surface_rows`, `0.000 s` eval cost),
  - Asymmetric sigmoid `[0, 23]` logit softcap (`23 * sigmoid((raw + 5) / 7.5)`),
  - Strictly static, strictly causal, strictly stateless neural LM (Rule 1 compliant).
"""
from __future__ import annotations

import math
import os
import sys as _sys

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _torch_ckpt

_INK_DIR = os.path.dirname(os.path.abspath(__file__))
if _INK_DIR not in _sys.path:
    _sys.path.insert(0, _INK_DIR)

import docmeta as _docmeta_mod
import inkling_attn_fourier as _attn_fourier_mod
import inkling_attn_fused as _attn_fused_mod
import inkling_attnres as _attnres_mod
import inkling_attnres_v2 as _attnres_v2_mod
import inkling_canond_swiglu as _canond_swiglu_mod
import inkling_sconv as _sconv_mod
import inkling_static_sconv as _static_sconv_mod
import lexical as LEX
import ordered_mix as _ordered_mix_mod

EOS_ID = 32757

CONFIG_INK18_FOURIER = dict(
    arch="inkling2_mini",
    vocab=32768,
    bos_id=32756,
    eos_id=32757,
    eot_id=-1,
    hidden=1024,
    inter=3072,
    layers=18,
    heads=16,
    kv_heads=4,
    head_dim=64,
    sliding_window_size=1024,
    d_rel=16,
    rel_extent=1024,
    fourier_rel_near=64,
    fourier_rel_freqs=32,
    use_xsa_full=False,
    mlp_down_radius_scale=1.0 / math.sqrt(6.0),
    log_scaling_n_floor=8192,
    log_scaling_alpha=0.1,
    qk_l2_clip_threshold=16.0,
    rel_l2_clip_threshold=8.0,
    sconv_kernel_size=4,
    sconv_init_std=0.02,
    n_layers_per_attn_res_block=3,
    full_attn_every=6,
    full_attn_offset=3,
    mlp_gate_softcap=4.0,
    mlp_up_softcap=25.0,
    loop_start=6,
    loop_end=18,
    loop_num_passes=1,
    loop_gate_rank=32,
    checkpoint_loop=False,
    loop_ckpt_mode="none",
    use_smear=True,
    sublayer_scale=True,
    attn_scale_init=2.0,
    mlp_scale_init=0.5,
    indep_head=False,
    emb_sqrtD=False,
    use_q_canon=False,
    use_mlp_canon=False,
    use_canon_d=True,
    use_split_band_attn=True,
    use_blexmixv=True,
    blex_every=3,
    blex_gate_dim=32,
    blex_gate_bias=-1.5,
    logit_softcap="asym_sigmoid",
    eps=1e-6,
    seq_len=32768,
)


def apply_logit_softcap(logits: torch.Tensor, mode: str = "none") -> torch.Tensor:
    if mode == "asym_sigmoid":
        return 23.0 * torch.sigmoid(((logits + 5.0) * (1.0 / 7.5)).clamp(-80.0, 80.0))
    return logits


def doc_boundaries(ids_2d: torch.Tensor, eos_id: int = EOS_ID):
    """Build packed `cu_seqlens` (int32) + `max_seqlen` from `[B, T]` token ids split at `eos_id`."""
    B, T = ids_2d.shape
    dev = ids_2d.device
    if B == 0 or T == 0:
        return torch.zeros(1, dtype=torch.int32, device=dev), 0
    is_eos = ids_2d == int(eos_id)
    starts = torch.zeros((B, T), dtype=torch.bool, device=dev)
    starts[:, 0] = True
    if T > 1:
        starts[:, 1:] = is_eos[:, :-1]
    flat_starts = torch.nonzero(starts.reshape(-1), as_tuple=False).squeeze(1).to(torch.int32)
    N = B * T
    cu = torch.cat((flat_starts, torch.tensor([N], dtype=torch.int32, device=dev)), dim=0)
    mx = int((cu[1:] - cu[:-1]).max().item()) if cu.numel() > 1 else 0
    return cu.contiguous(), mx


def build_doc_meta(cu_seqlens: torch.Tensor, n_tokens: int, n_floor: int, alpha: float):
    if n_tokens == 0:
        z_i = torch.zeros(0, dtype=torch.int32, device=cu_seqlens.device)
        z_f = torch.zeros(0, dtype=torch.float32, device=cu_seqlens.device)
        z_s = torch.zeros((0, 1), dtype=torch.float32, device=cu_seqlens.device)
        return z_i, z_i, z_f, z_s, z_s, z_s
    return _docmeta_mod.build_doc_meta(cu_seqlens, n_tokens, n_floor, alpha)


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


def static_sconv_cpu(x: torch.Tensor, w3: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor):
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


def static_sconv(x: torch.Tensor, w3: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor):
    if x.is_cuda:
        return _static_sconv_mod.static_sconv(x, w3, same1, same2, same3)
    return static_sconv_cpu(x, w3, same1, same2, same3)


def canon_sconv(x: torch.Tensor, w3: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor):
    xf = x.float()
    wf = w3.squeeze(1).float()
    y = xf * wf[0]
    if xf.shape[0] > 1:
        y = y + F.pad(xf[:-1] * same1, (0, 0, 1, 0)) * wf[1]
    if xf.shape[0] > 2:
        y = y + F.pad(xf[:-2] * same2, (0, 0, 2, 0)) * wf[2]
    if xf.shape[0] > 3:
        y = y + F.pad(xf[:-3] * same3, (0, 0, 3, 0)) * wf[3]
    return (y + xf).to(x.dtype)


def dynamic_sconv_cpu(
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
    dt = dyn_in.dtype
    dyn_w = F.linear(dyn_in, w_proj.to(dt)).float().view(N, num_heads, 1, 4)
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
    if x.is_cuda or os.environ.get("NANOTB_CPU_BF16_TEST", "0") == "1":
        return _sconv_mod.dynamic_sconv(x, dyn_in, static_w3, w_proj, same1, same2, same3, num_heads)
    return dynamic_sconv_cpu(x, dyn_in, static_w3, w_proj, same1, same2, same3, num_heads)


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
    # Cause N2(b) hard guard: never silently fall back to O(N^2) einsum on CUDA (64 GiB OOM).
    assert not q.is_cuda, "inkling_attn_ref is CPU-only; CUDA must use inkling_attn_fourier or inkling_attn_fused"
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


_BLOCK_AR = _attnres_mod.block_attn_res


def message_attn_res_all(prev_normed_blocks: list, prev_hidden: torch.Tensor, queries: torch.Tensor, eps: float):
    out = _ordered_mix_mod.message_attn_res_all(prev_normed_blocks, prev_hidden, queries, eps)
    return out if prev_hidden.dtype == torch.bfloat16 else out.to(prev_hidden.dtype)


def _msg_gate_fn(h, m, w_down, w_forget, w_msg, eps: float) -> torch.Tensor:
    hf, mf = h.float(), m.float()
    dt = torch.bfloat16 if (h.is_cuda or os.environ.get("NANOTB_CPU_BF16_TEST", "0") == "1") else torch.float32
    nh = F.rms_norm(hf, (hf.shape[-1],), eps=eps).to(dt)
    nm = F.rms_norm(mf, (mf.shape[-1],), eps=eps).to(dt)
    g = F.linear(torch.cat([nh, nm], dim=-1), w_down.to(dt)).float()
    fg = torch.tanh(F.linear(g, w_forget.float()))
    mg = torch.tanh(F.linear(g, w_msg.float()))
    return (1.0 - fg) * hf + mg * mf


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
    q_in, k_in, v_in,
    wq, q_scale, wk, k_sconv_w, wv, v_sconv_w,
    wsink, wrel, rel_scale,
    same1, same2, same3,
    H: int, KV: int, hd: int, d_rel: int, qk_clip: float, rel_clip: float, eps: float,
    q_canon_w=None, x0=None, wve=None, ve_gate_1d=None, ve_bias_1d=None, blex_gd: int = 32,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    q_raw = F.linear(q_in, wq.to(dt))
    if q_canon_w is not None:
        q_raw = canon_sconv(q_raw, q_canon_w, same1, same2, same3)
    q = scaled_l2_clip(q_raw.view(N, H, hd), q_scale.view(H, hd), qk_clip)

    k_raw = F.linear(k_in, wk.to(dt))
    k_conv = static_sconv(k_raw, k_sconv_w, same1, same2, same3).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw_3d = F.linear(v_in, wv.to(dt)).view(N, KV, hd)
    if wve is not None and x0 is not None:
        ve = F.linear(x0, wve.to(dt)).view(N, KV, hd)
        logits_g = F.linear(v_in[:, :blex_gd].float(), ve_gate_1d.view(KV, blex_gd).float(), ve_bias_1d.float())
        sig = torch.sigmoid(logits_g)
        g_ve = (2.0 * sig).to(dt).unsqueeze(-1)
        g_vr = (2.0 * (1.0 - sig)).to(dt).unsqueeze(-1)
        v_in_sc = (g_vr * v_raw_3d + g_ve * ve).reshape(N, KV * hd)
    else:
        v_in_sc = v_raw_3d.reshape(N, KV * hd)
    v_conv = static_sconv(v_in_sc, v_sconv_w, same1, same2, same3).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(dt)

    sinks = F.linear(q_in, wsink.to(dt)).float()
    rel_raw = F.linear(q_in, wrel.to(dt)).view(N, H, d_rel)
    rel_states = scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip)
    return q, k, v, rel_states, sinks


def _full_attn_pre(
    q_in, k_in, v_in,
    wq, q_scale, wk, k_static_w, k_wproj, wv, v_static_w, v_wproj,
    wsink, wrel, rel_scale, log_scale,
    same1, same2, same3,
    H: int, KV: int, hd: int, d_rel: int, qk_clip: float, rel_clip: float, eps: float,
    q_canon_w=None, x0=None, wve=None, ve_gate_1d=None, ve_bias_1d=None, blex_gd: int = 32,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    ls = log_scale[:, None, None]
    q_raw = F.linear(q_in, wq.to(dt))
    if q_canon_w is not None:
        q_raw = canon_sconv(q_raw, q_canon_w, same1, same2, same3)
    q = (scaled_l2_clip(q_raw.view(N, H, hd), q_scale.view(H, hd), qk_clip).float() * ls).to(dt)

    k_raw = F.linear(k_in, wk.to(dt))
    k_conv = dynamic_sconv(k_raw, k_in, k_static_w, k_wproj, same1, same2, same3, KV).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw_3d = F.linear(v_in, wv.to(dt)).view(N, KV, hd)
    if wve is not None and x0 is not None:
        ve = F.linear(x0, wve.to(dt)).view(N, KV, hd)
        logits_g = F.linear(v_in[:, :blex_gd].float(), ve_gate_1d.view(KV, blex_gd).float(), ve_bias_1d.float())
        sig = torch.sigmoid(logits_g)
        g_ve = (2.0 * sig).to(dt).unsqueeze(-1)
        g_vr = (2.0 * (1.0 - sig)).to(dt).unsqueeze(-1)
        v_in_sc = (g_vr * v_raw_3d + g_ve * ve).reshape(N, KV * hd)
    else:
        v_in_sc = v_raw_3d.reshape(N, KV * hd)
    v_conv = dynamic_sconv(v_in_sc, v_in, v_static_w, v_wproj, same1, same2, same3, KV).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(dt)

    sinks = F.linear(q_in, wsink.to(dt)).float()
    rel_raw = F.linear(q_in, wrel.to(dt)).view(N, H, d_rel)
    rel_states = (scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip).float() * ls).to(dt)
    return q, k, v, rel_states, sinks


def _attn_out_and_sconv(attn_out, q_in, wo_gate, wo, pa_sconv_w, same1, same2, same3, pa_scale=None):
    N = q_in.shape[0]
    dt = q_in.dtype
    gate = torch.sigmoid(F.linear(q_in, wo_gate.to(dt)).float())
    gated = (attn_out.reshape(N, -1).float() * gate).to(dt)
    proj = F.linear(gated, wo.to(dt))
    res = static_sconv(proj, pa_sconv_w, same1, same2, same3).float()
    return res * pa_scale.float() if pa_scale is not None else res


def _mlp_and_sconv(
    mlp_in_f32, ln_w, wg, wu, wd, pm_sconv_w,
    same1, same2, same3, gate_cap: float, up_cap: float, eps: float,
    act_dt: torch.dtype = torch.bfloat16, pm_scale=None,
    mlp_in_canon_w=None, canond_wg=None, canond_wu=None, doc_start=None, w_gu_pack=None,
):
    h = mlp_in_f32 if ln_w is None else rms_norm_f32(mlp_in_f32, ln_w, eps).to(act_dt)
    w_gu = w_gu_pack if w_gu_pack is not None else torch.cat((wg.to(act_dt), wu.to(act_dt)), dim=0)
    gu_raw = F.linear(h, w_gu)
    if canond_wg is not None and canond_wu is not None and doc_start is not None:
        act = _canond_swiglu_mod.canond_swiglu_packed(gu_raw, canond_wg, canond_wu, doc_start, gate_cap, up_cap)
    elif mlp_in_canon_w is not None:
        gu_conv = canon_sconv(gu_raw, mlp_in_canon_w, same1, same2, same3)
        gate_t, up_t = gu_conv.chunk(2, dim=-1)
        gate = gate_t.float()
        up = up_t.float()
        act = (softcap(gate, gate_cap) * torch.sigmoid(gate) * softcap(up, up_cap)).to(act_dt)
    else:
        I = wg.shape[0]
        gate = gu_raw[:, :I].float()
        up = gu_raw[:, I:].float()
        act = (softcap(gate, gate_cap) * torch.sigmoid(gate) * softcap(up, up_cap)).to(act_dt)
    out = F.linear(act, wd.to(act_dt))
    res = static_sconv(out, pm_sconv_w, same1, same2, same3).float()
    return res * pm_scale.float() if pm_scale is not None else res


_SLIDE_PRE = _sliding_attn_pre
_FULL_PRE = _full_attn_pre
_ATTN_POST = _attn_out_and_sconv
_MLP_POST = _mlp_and_sconv


def compile_inkling_blocks(**kw):
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE
    _SLIDE_PRE = torch.compile(_sliding_attn_pre, **kw)
    _FULL_PRE = torch.compile(_full_attn_pre, **kw)
    _ATTN_POST = torch.compile(_attn_out_and_sconv, **kw)
    _MLP_POST = torch.compile(_mlp_and_sconv, **kw)
    _MSG_GATE = torch.compile(_msg_gate_fn, **kw)


def reset_compiled_inkling_blocks():
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE
    _SLIDE_PRE = _sliding_attn_pre
    _FULL_PRE = _full_attn_pre
    _ATTN_POST = _attn_out_and_sconv
    _MLP_POST = _mlp_and_sconv
    _MSG_GATE = _msg_gate_fn


class Block(nn.Module):
    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        D, H, KV, hd, I = int(c["hidden"]), int(c["heads"]), int(c["kv_heads"]), int(c["head_dim"]), int(c["inter"])
        d_rel, rel_ext, sconv = int(c["d_rel"]), int(c["rel_extent"]), int(c["sconv_kernel_size"])
        self.layer_idx = layer_idx
        self.is_sliding = (
            (layer_idx % int(c.get("full_attn_every", 6))) != int(c.get("full_attn_offset", 3))
        )
        self.use_split_band_attn = bool(c.get("use_split_band_attn", True))
        self.fourier_rel_near = int(c.get("fourier_rel_near", 64))
        self.fourier_rel_freqs = int(c.get("fourier_rel_freqs", 32))
        self.use_xsa_full = bool(c.get("use_xsa_full", True)) and (not self.is_sliding)
        self.is_loop_layer = (int(c["loop_num_passes"]) > 1) and (int(c["loop_start"]) <= layer_idx < int(c["loop_end"]))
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
        self.use_q_canon = bool(c.get("use_q_canon", False))
        if self.use_q_canon:
            self.q_canon_sconv = nn.Parameter(torch.zeros(sconv, 1, H * hd))
        else:
            self.register_parameter("q_canon_sconv", None)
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
        self.use_mlp_canon = bool(c.get("use_mlp_canon", False))
        if self.use_mlp_canon:
            self.mlp_in_canon_sconv = nn.Parameter(torch.zeros(sconv, 1, 2 * I))
        else:
            self.register_parameter("mlp_in_canon_sconv", None)
        self.use_canon_d = bool(c.get("use_canon_d", True))
        if self.use_canon_d:
            assert sconv == 4, f"Fused Canon-D requires sconv_kernel_size=4, got {sconv}"
            self.mlp_gate_sconv = nn.Parameter(torch.zeros(sconv, 1, I))
            self.mlp_up_sconv = nn.Parameter(torch.zeros(sconv, 1, I))
        else:
            self.register_parameter("mlp_gate_sconv", None)
            self.register_parameter("mlp_up_sconv", None)
        self._w_gu_bf16 = None

        if self.is_loop_layer:
            self.q_msg_gate = MessageGate(D, int(c["loop_gate_rank"]), self.eps)
            self.k_msg_gate = MessageGate(D, int(c["loop_gate_rank"]), self.eps)
            self.v_msg_gate = MessageGate(D, int(c["loop_gate_rank"]), self.eps)
            self.mlp_msg_gate = MessageGate(D, int(c["loop_gate_rank"]), self.eps)

        blex_every = int(c.get("blex_every", 3))
        full_off = int(c.get("full_attn_offset", 3))
        n_layers = int(c.get("layers", 18))
        if bool(c.get("use_blexmixv", True)) and blex_every > 0:
            if (full_off % blex_every) == 0:
                self.has_blex = ((layer_idx > 0) and (layer_idx % blex_every == 0)) or (layer_idx == n_layers - 1)
            else:
                self.has_blex = ((layer_idx + 1) % blex_every == 0)
        else:
            self.has_blex = False
        self.blex_gate_dim = min(D, int(c.get("blex_gate_dim", 32)))
        if self.has_blex:
            self.ve_proj = nn.Linear(D, KV * hd, bias=False)
            self.ve_gate_1d = nn.Parameter(torch.zeros(KV * self.blex_gate_dim))
            self.ve_bias_1d = nn.Parameter(torch.full((KV,), float(c.get("blex_gate_bias", -1.5))))
        else:
            self.ve_proj = None
            self.register_parameter("ve_gate_1d", None)
            self.register_parameter("ve_bias_1d", None)
        self.has_pve = False

    def forward_pre(self, hidden_states, normed_blocks, messages, meta, x0=None):
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens = meta
        dtype = hidden_states.dtype
        wve = self.ve_proj.weight if self.has_blex else None
        x0_in = x0 if self.has_blex else None
        if self.is_sliding:
            if messages is None:
                q_in = k_in = v_in = _attnres_v2_mod.block_attn_res_rms_norm(
                    normed_blocks, hidden_states, self.attn_res_query,
                    self.input_layernorm, self.eps, dtype,
                )
            else:
                h_in = hidden_states if self.attn_res_query is None else _BLOCK_AR(
                    normed_blocks, hidden_states, self.attn_res_query, self.eps
                )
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
                self.q_canon_sconv, x0_in, wve, self.ve_gate_1d, self.ve_bias_1d, self.blex_gate_dim,
            )
        else:
            if messages is None:
                q_in, k_in, v_in = _attnres_v2_mod.block_attn_res_rms_norm_3way(
                    normed_blocks, hidden_states, self.attn_res_query,
                    self.q_input_layernorm, self.k_input_layernorm, self.v_input_layernorm,
                    self.eps, dtype,
                )
            else:
                if self.attn_res_query is None:
                    qh = kh = vh = hidden_states
                else:
                    qh, kh, vh = _BLOCK_AR(normed_blocks, hidden_states, self.attn_res_query, self.eps)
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
                self.q_canon_sconv, x0_in, wve, self.ve_gate_1d, self.ve_bias_1d, self.blex_gate_dim,
            )
        return q, k, v, rel_states, sinks, q_in

    def forward_attn(self, q, k, v, rel_states, sinks, meta):
        doc_start, doc_end, _, _, _, _, cu_seqlens = meta
        f_near = int(self.fourier_rel_near)
        f_freqs = int(self.fourier_rel_freqs)
        use_fourier = (f_near > 0) and (f_near < int(self.rel_ext)) and (f_freqs > 0)
        if q.is_cuda:
            if use_fourier:
                attn_out = _attn_fourier_mod.inkling_attn_fourier(
                    q, k, v, rel_states, self.rel_proj.weight, sinks,
                    doc_start, doc_end, self.is_sliding, self.window, self.rel_ext,
                    f_near, f_freqs,
                )
            else:
                _attn_fused_mod.InklingAttnFused.SPLIT_FAR = bool(self.use_split_band_attn)
                attn_out = _attn_fused_mod.inkling_attn_fused(
                    q, k, v, rel_states, self.rel_proj.weight, sinks,
                    doc_start, doc_end, self.is_sliding, self.window, self.rel_ext,
                )
        else:
            w_rel = (
                _attn_fourier_mod.projected_rel_proj(self.rel_proj.weight, f_near, f_freqs)
                if use_fourier
                else self.rel_proj.weight
            )
            attn_out = inkling_attn_ref(
                q, k, v, rel_states, w_rel, sinks,
                cu_seqlens, self.is_sliding, self.window, self.rel_ext,
            )
        if self.use_xsa_full:
            v_rep = v.repeat_interleave(self.H // self.KV, dim=1).float()
            ao_f = attn_out.float()
            v_n2 = v_rep.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-6)
            dot = (ao_f * v_rep).sum(dim=-1, keepdim=True) / v_n2
            attn_out = (ao_f - dot * v_rep).to(attn_out.dtype)
        return attn_out

    def forward_post(self, attn_out, q_in, hidden_states, normed_blocks, messages, meta):
        doc_start, _, _, same1, same2, same3, _ = meta
        dtype = hidden_states.dtype
        block_residual = hidden_states
        pa_sc = self.post_attn_scale if self.use_sublayer_scale else None
        pm_sc = self.post_mlp_scale if self.use_sublayer_scale else None
        a_f32 = _ATTN_POST(
            attn_out, q_in, self.o_gate_proj.weight, self.o_proj.weight,
            self.post_attn_sconv, same1, same2, same3, pa_sc,
        )
        if self.is_block_boundary:
            normed_br = _attnres_v2_mod.unweighted_rms_norm_bf16(block_residual, self.eps, dtype)
            mlp_blocks = [*normed_blocks, normed_br]
            residual = a_f32
        else:
            normed_br = None
            mlp_blocks = normed_blocks
            residual = block_residual.float() + a_f32

        if messages is None:
            m_in = _attnres_v2_mod.block_attn_res_rms_norm(
                mlp_blocks, residual, self.mlp_res_query,
                self.post_attention_layernorm, self.eps, dtype,
            )
            mlp_ln_w = None
        else:
            m_in = _BLOCK_AR(mlp_blocks, residual, self.mlp_res_query, self.eps)
            m_in = self.mlp_msg_gate(m_in, messages[3])
            mlp_ln_w = self.post_attention_layernorm
        m_f32 = _MLP_POST(
            m_in, mlp_ln_w,
            self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
            self.post_mlp_sconv, same1, same2, same3, self.gate_cap, self.up_cap, self.eps, dtype, pm_sc,
            self.mlp_in_canon_sconv,
            self.mlp_gate_sconv if self.use_canon_d else None,
            self.mlp_up_sconv if self.use_canon_d else None,
            doc_start if self.use_canon_d else None,
            self._w_gu_bf16,
        )
        return (residual + m_f32).to(dtype), normed_br

    def forward(self, hidden_states, normed_blocks, messages, meta, x0=None):
        q, k, v, rel_states, sinks, q_in = self.forward_pre(hidden_states, normed_blocks, messages, meta, x0=x0)
        attn_out = self.forward_attn(q, k, v, rel_states, sinks, meta)
        return self.forward_post(attn_out, q_in, hidden_states, normed_blocks, messages, meta)

    def forward_split_ckpt(self, hidden_states, normed_blocks, messages, meta, x0=None):
        q, k, v, rel_states, sinks, q_in = _torch_ckpt(
            self.forward_pre, hidden_states, normed_blocks, messages, meta, x0,
            use_reentrant=False,
        )
        attn_out = self.forward_attn(q, k, v, rel_states, sinks, meta)
        return _torch_ckpt(
            self.forward_post, attn_out, q_in, hidden_states, normed_blocks, messages, meta,
            use_reentrant=False,
        )


class Inkling2Mini(nn.Module):
    def __init__(self, c=CONFIG_INK18_FOURIER, init_weights: bool = False, seed: int = 1337):
        super().__init__()
        merged = dict(CONFIG_INK18_FOURIER)
        merged.update(c or {})
        self.c = merged
        D = int(self.c["hidden"])
        V = int(self.c["vocab"])
        n_layers = int(self.c["layers"])
        assert int(self.c["loop_num_passes"]) >= 1
        num_loop = int(self.c["loop_end"]) - int(self.c["loop_start"])
        self.embed = nn.Embedding(V, D)
        self.embed_norm = nn.Parameter(torch.ones(D))
        self.use_smear = bool(self.c.get("use_smear", True))
        if self.use_smear:
            self.smear_proj = nn.Parameter(torch.zeros(D))
            self.smear_bias = nn.Parameter(torch.full((1,), -2.0))
        else:
            self.register_parameter("smear_proj", None)
            self.register_parameter("smear_bias", None)
        self.use_hydra_mem = False
        self.hydra_embeds = None
        self.hydra_proj = None
        self.layers = nn.ModuleList([Block(self.c, i) for i in range(n_layers)])
        if int(self.c["loop_num_passes"]) > 1:
            self.message_queries = nn.Parameter(torch.zeros(num_loop, 4, D))
        else:
            self.register_parameter("message_queries", None)
        self.final_input_query = nn.Parameter(torch.zeros(D))
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, V, bias=False)
        self.register_buffer("head_bias", torch.zeros(V, dtype=torch.float32))

        self.surface_rows = None
        self.head_surface_rows = None
        self._ws_dirty = True
        self.loop_ckpt_mode = (
            str(self.c.get("loop_ckpt_mode", "none"))
            if bool(self.c.get("checkpoint_loop", False))
            else "none"
        )
        if init_weights:
            self.init_weights(seed)

    def effective_lm_head_weight(self, dtype=None):
        W = self.lm_head.weight
        if self.head_surface_rows is not None and self.head_surface_rows.numel() > 0:
            W = LEX.compose_vocab(W, self.head_surface_rows)
        return W.to(dtype) if dtype is not None else W

    @torch.no_grad()
    def fold_surface_weights_(self):
        if self.surface_rows is not None and self.surface_rows.numel() > 0:
            LEX.fold_surface_rows_(self.embed.weight.data, self.surface_rows)
            self.surface_rows = None
        if self.head_surface_rows is not None and self.head_surface_rows.numel() > 0:
            LEX.fold_surface_rows_(self.lm_head.weight.data, self.head_surface_rows)
            self.head_surface_rows = None
        self._ws_dirty = True

    @torch.no_grad()
    def prepare_bf16_eval(self):
        if self.embed.weight.is_cuda:
            for blk in self.layers:
                for m in blk.modules():
                    if isinstance(m, nn.Linear) and (m is not blk.rel_proj):
                        m.weight.data = m.weight.data.to(torch.bfloat16)
                blk._w_gu_bf16 = torch.cat((blk.gate_proj.weight.data, blk.up_proj.weight.data), dim=0).contiguous()

    @torch.no_grad()
    def init_weights(self, seed: int = 1337):
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        dev = self.embed.weight.device

        def tn(shape):
            t = torch.empty(shape, dtype=torch.float32)
            nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g)
            return t.to(dev)

        D = int(self.c["hidden"])
        sconv_std = float(self.c.get("sconv_init_std", 0.02))
        z_emb = tn(self.embed.weight.shape)
        emb_div = math.sqrt(D) if bool(self.c.get("emb_sqrtD", False)) else float(D)
        self.embed.weight.copy_(z_emb / emb_div)
        if bool(self.c.get("indep_head", False)):
            g_h = torch.Generator(device="cpu").manual_seed(int(seed) + 1000003)
            t_h = torch.empty(self.lm_head.weight.shape, dtype=torch.float32)
            nn.init.trunc_normal_(t_h, 0.0, 1.0, -3.0, 3.0, generator=g_h)
            self.lm_head.weight.copy_(t_h.to(dev) / math.sqrt(D))
        else:
            self.lm_head.weight.copy_(z_emb / math.sqrt(D))

        self.embed_norm.fill_(1.0)
        if self.use_smear:
            self.smear_proj.zero_()
            self.smear_bias.fill_(-2.0)
        self.norm.fill_(1.0)
        self.final_input_query.zero_()
        self.head_bias.zero_()
        if self.message_queries is not None:
            self.message_queries.zero_()

        down_r_scale = float(self.c.get("mlp_down_radius_scale", 1.0))
        for blk in self.layers:
            for m in blk.modules():
                if isinstance(m, nn.Linear) and (m is not blk.ve_proj):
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
            if blk.use_q_canon:
                blk.q_canon_sconv.zero_()
            if blk.use_mlp_canon:
                blk.mlp_in_canon_sconv.zero_()
            if blk.use_canon_d:
                blk.mlp_gate_sconv.zero_()
                blk.mlp_up_sconv.zero_()
            blk.post_attn_sconv.copy_(tn(blk.post_attn_sconv.shape) * sconv_std)
            blk.post_mlp_sconv.copy_(tn(blk.post_mlp_sconv.shape) * sconv_std)
            if blk.use_sublayer_scale:
                blk.post_attn_scale.fill_(float(self.c.get("attn_scale_init", 2.0)))
                blk.post_mlp_scale.fill_(float(self.c.get("mlp_scale_init", 0.5)))
        if any(blk.has_blex for blk in self.layers):
            g_ve = torch.Generator(device="cpu").manual_seed(int(seed) + 77777)
            for blk in self.layers:
                if blk.has_blex:
                    t_ve = torch.empty(blk.ve_proj.weight.shape, dtype=torch.float32)
                    nn.init.trunc_normal_(t_ve, 0.0, 1.0, -3.0, 3.0, generator=g_ve)
                    blk.ve_proj.weight.copy_(t_ve.to(dev) / math.sqrt(blk.ve_proj.weight.shape[1]))
                    blk.ve_gate_1d.zero_()
                    blk.ve_bias_1d.fill_(float(self.c.get("blex_gate_bias", -1.5)))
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
            non_embed_params=non_emb,
        )

    def _embed_lookup(self, ids_flat: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
        if self.surface_rows is not None and self.surface_rows.numel() > 0:
            return LEX.embed(ids_flat, self.embed.weight, self.surface_rows).to(dt)
        return self.embed(ids_flat).to(dt)

    def hidden(
        self,
        ids_flat: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int = 0,
        neftune_eta: float = 0.0,
        emb_drop_p: float = 0.0,
    ) -> torch.Tensor:
        N = ids_flat.numel()
        use_bf16 = ids_flat.is_cuda or os.environ.get("NANOTB_CPU_BF16_TEST", "0") == "1"
        dt = torch.bfloat16 if use_bf16 else torch.float32
        if N == 0:
            return torch.empty((0, int(self.c["hidden"])), dtype=dt, device=ids_flat.device)

        n_passes = int(self.c["loop_num_passes"])
        eps = float(self.c["eps"])
        doc_start, doc_end, log_scale, same1, same2, same3 = build_doc_meta(
            cu_seqlens, N, int(self.c["log_scaling_n_floor"]), float(self.c["log_scaling_alpha"])
        )
        doc_start._split_band_pack = {}
        meta = (doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens)

        raw = self._embed_lookup(ids_flat, dt)
        emb_pre_scale = math.sqrt(float(self.c["hidden"])) if bool(self.c.get("emb_sqrtD", False)) else float(self.c["hidden"])
        raw_scaled = raw.float() * emb_pre_scale
        if self.training:
            if neftune_eta > 0.0:
                rms = raw_scaled.detach().pow(2).mean().add(1e-6).sqrt()
                noise = (torch.rand_like(raw_scaled) * 2.0 - 1.0) * (neftune_eta * rms)
                raw_scaled = raw_scaled + noise
            if emb_drop_p > 0.0:
                raw_scaled = F.dropout(raw_scaled, p=float(emb_drop_p), training=True)

        hidden_states = _attnres_v2_mod.rms_norm_bf16(raw_scaled, self.embed_norm, eps, dt)
        if self.use_smear and N > 1:
            g_sm = 0.20 * torch.sigmoid(
                (hidden_states.float() @ self.smear_proj.float()).unsqueeze(-1) + self.smear_bias.float()
            )
            prev_h = F.pad(hidden_states[:-1].float() * same1, (0, 0, 1, 0))
            hidden_states = ((1.0 - g_sm) * hidden_states.float() + g_sm * prev_h).to(dt)
        x0 = hidden_states
        normed_blocks: list[torch.Tensor] = []

        loop_start = min(int(self.c["loop_start"]), len(self.layers))
        loop_end = min(int(self.c["loop_end"]), len(self.layers))
        ckpt_mode = self.loop_ckpt_mode if torch.is_grad_enabled() else "none"

        def _run_blk(blk: Block, h_cur, nb_cur, msgs_cur):
            if ckpt_mode == "split":
                return blk.forward_split_ckpt(h_cur, nb_cur, msgs_cur, meta, x0=x0)
            if ckpt_mode == "full":
                return _torch_ckpt(blk, h_cur, nb_cur, msgs_cur, meta, x0, use_reentrant=False)
            return blk(h_cur, nb_cur, msgs_cur, meta, x0=x0)

        for li in range(0, loop_start):
            blk = self.layers[li]
            new_h, nbr = blk(hidden_states, normed_blocks, None, meta, x0=x0)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        pre_loop_hidden = hidden_states
        pre_loop_blocks = list(normed_blocks)
        num_pre_loop_blocks = len(pre_loop_blocks)

        for li in range(loop_start, loop_end):
            blk = self.layers[li]
            new_h, nbr = _run_blk(blk, hidden_states, normed_blocks, None)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        for _p in range(1, n_passes):
            prev_blocks = normed_blocks[num_pre_loop_blocks + 1 :]
            prev_hidden = hidden_states
            hidden_states = pre_loop_hidden
            normed_blocks = list(pre_loop_blocks)
            all_msgs = message_attn_res_all(prev_blocks, prev_hidden, self.message_queries, eps)
            for off_l, li in enumerate(range(loop_start, loop_end)):
                blk = self.layers[li]
                msgs_i = all_msgs[off_l].unbind(0)
                new_h, nbr = _run_blk(blk, hidden_states, normed_blocks, msgs_i)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

        for li in range(loop_end, len(self.layers)):
            blk = self.layers[li]
            new_h, nbr = blk(hidden_states, normed_blocks, None, meta, x0=x0)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        return _attnres_v2_mod.block_attn_res_rms_norm(
            normed_blocks, hidden_states, self.final_input_query, self.norm, eps, dt,
        )

    def forward(self, ids_2d: torch.Tensor) -> torch.Tensor:
        B, T = ids_2d.shape
        cu, mx = doc_boundaries(ids_2d, eos_id=int(self.c.get("eos_id", EOS_ID)))
        h = self.hidden(ids_2d.reshape(-1), cu, mx)
        W = self.effective_lm_head_weight(h.dtype)
        logits = (h @ W.t()).float()
        if self.head_bias is not None and bool(self.head_bias.any().item()):
            logits = logits + self.head_bias.float().unsqueeze(0)
        logits = apply_logit_softcap(logits, str(self.c.get("logit_softcap", "none")))
        return logits.view(B, T, -1)


class _InklingM:
    """Pure-static causal eval wrapper for `Inkling2Mini` (strictly stateless)."""

    def __init__(self, model: Inkling2Mini, tok, device, context: int):
        self.model = model
        self.tok = tok
        self.device = torch.device(device)
        self.bos_id = None
        self.eos_id = int(model.c.get("eos_id", EOS_ID))
        self.context = int(context)
        self._is_custom = hasattr(tok, "encode") and hasattr(tok, "token_offsets")
        self._W_cache = None
        self._W_cache_dt = None
        self._b_cache = None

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
    def logits(self, ids: torch.Tensor) -> torch.Tensor:
        ids = ids.to(self.device, dtype=torch.long)
        B, T = ids.shape
        assert T <= self.context
        cu, mx = doc_boundaries(ids, eos_id=self.eos_id)
        h = self.model.hidden(ids.reshape(-1), cu, mx)
        if self._W_cache is None or self._W_cache_dt != h.dtype:
            self._W_cache = self.model.effective_lm_head_weight(h.dtype).contiguous()
            self._W_cache_dt = h.dtype
        if self._b_cache is None:
            b = getattr(self.model, "head_bias", None)
            self._b_cache = (
                b.detach().float().view(1, -1).contiguous()
                if (b is not None and bool(b.any().item()))
                else False
            )
        W = self._W_cache
        b_add = self._b_cache if self._b_cache is not False else None
        mode = str(self.model.c.get("logit_softcap", "none"))
        out = torch.empty(B * T, W.shape[0], dtype=torch.float32, device=self.device)
        for i in range(0, B * T, 4096):
            chunk = (h[i : i + 4096] @ W.t()).float()
            if b_add is not None:
                chunk.add_(b_add)
            out[i : i + 4096] = apply_logit_softcap(chunk, mode)
        return out.view(B, T, -1)
