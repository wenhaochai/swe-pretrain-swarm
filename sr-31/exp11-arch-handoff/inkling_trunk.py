"""Inkling 2 Mini pure-static causal LM trunk (`1-pass` default, SM90 fused kernels, `NorMuonH DenseVE`).

Architecture & kernel stack:
  - Native `Inkling 2 Mini` block (`BlockAttnRes`, `<eos>`-isolated `k=4` static/dynamic `sconv`,
    1,024-tap query-conditioned `rel_bias` + attention `sinks` via `SplitBandInklingAttn`,
    log-length Q/rel scaling on global 32K layers, `L2` Q/K/rel clipping, gated SwiGLU softcaps).
  - Unlooped `1-pass` default (`loop_num_passes=1`, `0` dead `MessageGate` / `message_queries` params)
    with configurable `16L x 1024D` (`full_every=4`, `block=4`, `0.00%` 8-GPU ZeRO-1 padding) or
    `12L / 18L / 24L` (`full_every=6`, `block=6`).
  - `NorMuonH DenseVE` (`Zhou et al., 2024`; `sr-01 #b5c1330`): single concatenated GEMM from
    un-smeared `x0 = RMSNorm(embed(ids) * D)` into per-layer `[D -> KV*hd]` `MuonH` projections,
    zero-init `tanh` per-KV-head gate (`100%` identity at step 0), and unit-RMS value stabilization.
  - Optional `<eos>`-isolated convex or additive input `Smear` and `Canon-D` `unit_sconv`.
  - Pure-static (`test_time_adaptation = False`), `20:55 UTC` `spec_from_file_location`-safe.
"""
from __future__ import annotations

import math
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _torch_ckpt

import lexical as LEX
import inkling_attnres_v2 as _ar2
import inkling_static_sconv as _inkling_static_sconv
import inkling_dyn_sconv as _inkling_dyn_sconv
from inkling_split_band_attn import inkling_split_band_attn
from inkling_attn_fourier import projected_rel_proj as _projected_rel_proj, inkling_attn_fourier
from inkling_canond_swiglu import canond_swiglu_packed, self_check as canond_swiglu_self_check
from inkling_holo_ema import holo_ema_bank

EOS_ID_DEFAULT = 32001

INKLING_CONFIG = dict(
    arch="inkling2",
    vocab=32768,
    eos_id=EOS_ID_DEFAULT,
    eot_id=32004,
    hidden=1024,
    inter=3072,
    mlp_dim=3072,
    layers=18,
    heads=16,
    kv_heads=4,
    head_dim=64,
    sliding_window_size=1024,
    full_every=6,
    full_attn_offset=3,
    d_rel=16,
    rel_extent=1024,
    fourier_rel_near=64,
    fourier_rel_freqs=32,
    qk_l2_clip_threshold=16.0,
    rel_l2_clip_threshold=8.0,
    log_scaling_alpha=0.1,
    log_scaling_n_floor=8192,
    sconv_kernel_size=4,
    sconv_init_std=0.02,
    n_layers_per_attn_res_block=3,
    ar_reset_boundary=False,
    mlp_gate_softcap=4.0,
    mlp_up_softcap=25.0,
    loop_start=3,
    loop_end=15,
    loop_num_passes=1,
    loop_gate_rank=32,
    use_dense_ve=False,
    ve_every=3,
    ve_at_offset=0,
    ve_mode="lexmix",
    ve_bias_init=-1.5,
    use_smear=True,
    smear_mode="convex",
    smear_max=0.20,
    smear_bias_init=-2.0,
    use_canon_d=True,
    use_canon_ac=True,
    use_mlp_x0=True,
    use_hydra_mem=True,
    hydra_source0=True,
    hydra_l0_attn=False,
    hydra_rows=8192,
    hydra_head_dim=64,
    hydra_heads=2,
    hydra_prime_offset=0,
    use_holo_dual=False,
    use_xsa_full=False,
    use_sublayer_scale=True,
    sublayer_attn_init=2.0,
    sublayer_mlp_init=0.5,
    use_key_rmsnorm=False,
    indep_head=True,
    head_bias=True,
    eps=1e-6,
    seq_len=32768,
    checkpoint_loop=False,
    emb_drop=0.0,
)

static_sconv = _inkling_static_sconv.static_sconv
unit_sconv = _inkling_static_sconv.unit_sconv
dynamic_sconv = _inkling_dyn_sconv.dynamic_sconv
message_attn_res_all = _ar2.message_attn_res_all


def _use_triton_kernels(x: torch.Tensor) -> bool:
    return (
        x.is_cuda
        and x.dtype in (torch.float16, torch.bfloat16)
        and os.environ.get("INKLING_REF_KERNELS", "0") != "1"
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


def doc_boundaries(ids_2d: torch.Tensor, eos_id: int = EOS_ID_DEFAULT):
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
    doc_start._sr48_pack = {}
    doc_start._split_band_pack = {}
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
    """Exact per-document differentiable FP32 reference (`0.0` cross-doc leakage, O(sum L_d^2) RAM/compute)."""
    N, H, hd = q.shape
    if N == 0:
        return q.new_empty((0, H, hd))
    KV = k.shape[1]
    rep = H // KV
    scale = hd ** -0.5
    cu_list = cu_seqlens.detach().cpu().tolist()
    outs = []
    w_rel_f = rel_proj_w.float()
    for d in range(len(cu_list) - 1):
        s = int(cu_list[d])
        e = int(cu_list[d + 1])
        L = e - s
        if L <= 0:
            continue
        qs = q[s:e].float()
        ks = k[s:e].float().repeat_interleave(rep, dim=1)
        vs = v[s:e].float().repeat_interleave(rep, dim=1)
        scores = torch.einsum("qhd,khd->hqk", qs, ks) * scale
        ext_d = min(int(rel_ext), L)
        rl = F.linear(rel_states[s:e].float(), w_rel_f[:ext_d]).permute(1, 0, 2)
        idx = torch.arange(L, device=q.device, dtype=torch.int64)
        dist = idx[:, None] - idx[None, :]
        gather_idx = dist.clamp(0, max(0, ext_d - 1)).unsqueeze(0).expand(H, L, L)
        pos_bias = rl.gather(-1, gather_idx).masked_fill((dist < 0) | (dist >= ext_d), 0.0)
        scores = scores + pos_bias
        invalid = dist < 0
        if is_sliding:
            invalid = invalid | (dist >= int(window))
        scores = scores.masked_fill(invalid.unsqueeze(0), float("-inf"))
        s_col = sinks[s:e].float().transpose(0, 1).unsqueeze(-1)
        probs = F.softmax(torch.cat([scores, s_col], dim=-1), dim=-1)[..., :-1]
        outs.append(torch.einsum("hqk,khd->qhd", probs, vs).to(q.dtype))
    return torch.cat(outs, dim=0) if len(outs) > 1 else outs[0]


def _block_attn_res_dispatch(normed_blocks: list, partial: torch.Tensor, query: torch.Tensor, eps: float):
    return _ar2.block_attn_res(normed_blocks, partial, query, eps)


def _msg_gate_fn(
    h: torch.Tensor,
    m: torch.Tensor,
    w_down: torch.Tensor,
    w_forget: torch.Tensor,
    w_msg: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    hf, mf = h.float(), m.float()
    work_dt = torch.bfloat16 if h.is_cuda else torch.float32
    nh = F.rms_norm(hf, (hf.shape[-1],), eps=eps).to(work_dt)
    nm = F.rms_norm(mf, (mf.shape[-1],), eps=eps).to(work_dt)
    g = F.linear(torch.cat([nh, nm], dim=-1), w_down.to(work_dt)).float()
    fg = torch.tanh(F.linear(g, w_forget.float()))
    mg = torch.tanh(F.linear(g, w_msg.float()))
    return (1.0 - fg) * hf + mg * mf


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
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    same_qkv: bool,
    canon_a_w: torch.Tensor | None,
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
    use_key_rmsnorm: bool = False,
):
    N = q_in.shape[0]
    w_dt = q_in.dtype
    if canon_a_w is not None:
        q_in = unit_sconv(q_in, canon_a_w, same1, same2, same3)
        if same_qkv:
            k_in = v_in = q_in
        else:
            k_in = unit_sconv(k_in, canon_a_w, same1, same2, same3)
            v_in = unit_sconv(v_in, canon_a_w, same1, same2, same3)
    if same_qkv:
        q_dim = H * hd
        kv_dim = KV * hd
        r_dim = H * d_rel
        w_pack = torch.cat(
            [wq.to(w_dt), wk.to(w_dt), wv.to(w_dt), wrel.to(w_dt)], dim=0
        )
        proj = F.linear(q_in, w_pack)
        q_raw, kv_raw, rel_raw = proj.split([q_dim, 2 * kv_dim, r_dim], dim=-1)
        q_raw = q_raw.view(N, H, hd)
        sinks = F.linear(q_in.float(), wsink.float()).contiguous()
        rel_raw = rel_raw.view(N, H, d_rel)
        kv_conv = static_sconv(
            kv_raw.contiguous(), torch.cat([k_sconv_w, v_sconv_w], dim=-1), same1, same2, same3
        )
        k_conv, v_conv = kv_conv.split(kv_dim, dim=-1)
        k_conv = k_conv.view(N, KV, hd)
        v_conv = v_conv.view(N, KV, hd)
    else:
        q_raw = F.linear(q_in, wq.to(w_dt)).view(N, H, hd)
        k_raw = F.linear(k_in, wk.to(w_dt))
        v_raw = F.linear(v_in, wv.to(w_dt))
        sinks = F.linear(q_in.float(), wsink.float()).contiguous()
        rel_raw = F.linear(q_in, wrel.to(w_dt)).view(N, H, d_rel)
        k_conv = static_sconv(k_raw, k_sconv_w, same1, same2, same3).view(N, KV, hd)
        v_conv = static_sconv(v_raw, v_sconv_w, same1, same2, same3).view(N, KV, hd)

    q = scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip)
    k = unweighted_rms_norm_f32(k_conv, eps).to(w_dt) if use_key_rmsnorm else l2_clip(k_conv, qk_clip)
    v = unweighted_rms_norm_f32(v_conv, eps).to(w_dt)
    rel_states = scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip)
    return q, k, v, rel_states, sinks


def _full_attn_pre(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    canon_a_w: torch.Tensor | None,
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
    use_key_rmsnorm: bool = False,
):
    N = q_in.shape[0]
    w_dt = q_in.dtype
    if canon_a_w is not None:
        q_in = unit_sconv(q_in, canon_a_w, same1, same2, same3)
        k_in = unit_sconv(k_in, canon_a_w, same1, same2, same3)
        v_in = unit_sconv(v_in, canon_a_w, same1, same2, same3)
    ls = log_scale[:, None, None]
    q_raw = F.linear(q_in, wq.to(w_dt)).view(N, H, hd)
    q = (scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip).float() * ls).to(w_dt)

    k_raw = F.linear(k_in, wk.to(w_dt))
    k_conv = dynamic_sconv(k_raw, k_in, k_static_w, k_wproj, same1, same2, same3, KV).view(N, KV, hd)
    k = unweighted_rms_norm_f32(k_conv, eps).to(w_dt) if use_key_rmsnorm else l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(w_dt))
    v_conv = dynamic_sconv(v_raw, v_in, v_static_w, v_wproj, same1, same2, same3, KV).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(w_dt)

    sinks = F.linear(q_in.float(), wsink.float()).contiguous()
    rel_raw = F.linear(q_in, wrel.to(w_dt)).view(N, H, d_rel)
    rel_states = (scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip).float() * ls).to(w_dt)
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
    w_dt = q_in.dtype
    gate = torch.sigmoid(F.linear(q_in, wo_gate.to(w_dt)).float())
    gated = (attn_out.reshape(N, -1).float() * gate).to(w_dt)
    proj = F.linear(gated, wo.to(w_dt))
    return static_sconv(proj, pa_sconv_w, same1, same2, same3).float()


def _mlp_and_sconv_prenormed(
    h_bf16: torch.Tensor,
    x0_dt: torch.Tensor | None,
    mlp_x0_gate: torch.Tensor | None,
    canon_c_w: torch.Tensor | None,
    wg: torch.Tensor,
    wu: torch.Tensor,
    gu_sconv_w: torch.Tensor | None,
    wd: torch.Tensor,
    pm_sconv_w: torch.Tensor,
    doc_start: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    gate_cap: float,
    up_cap: float,
):
    w_dt = h_bf16.dtype
    if mlp_x0_gate is not None and x0_dt is not None:
        h_bf16 = (h_bf16.float() + x0_dt.float() * mlp_x0_gate.float()).to(w_dt)
    if canon_c_w is not None:
        h_bf16 = unit_sconv(h_bf16, canon_c_w, same1, same2, same3)
    gu = F.linear(h_bf16, torch.cat([wg.to(w_dt), wu.to(w_dt)], dim=0))
    if gu_sconv_w is not None:
        act = canond_swiglu_packed(gu, gu_sconv_w, doc_start, gate_cap, up_cap)
    else:
        gate, up = gu.chunk(2, dim=-1)
        gf = gate.float()
        uf = up.float()
        act = (softcap(gf, gate_cap) * torch.sigmoid(gf) * softcap(uf, up_cap)).to(w_dt)
    out = F.linear(act, wd.to(w_dt))
    return static_sconv(out, pm_sconv_w, same1, same2, same3).float()


def _mlp_and_sconv(
    mlp_in_f32: torch.Tensor,
    ln_w: torch.Tensor,
    x0_dt: torch.Tensor | None,
    mlp_x0_gate: torch.Tensor | None,
    canon_c_w: torch.Tensor | None,
    wg: torch.Tensor,
    wu: torch.Tensor,
    gu_sconv_w: torch.Tensor | None,
    wd: torch.Tensor,
    pm_sconv_w: torch.Tensor,
    doc_start: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    eps: float,
):
    w_dt = torch.bfloat16 if mlp_in_f32.is_cuda else torch.float32
    h = rms_norm_f32(mlp_in_f32, ln_w, eps).to(w_dt)
    return _mlp_and_sconv_prenormed(
        h, x0_dt, mlp_x0_gate, canon_c_w, wg, wu, gu_sconv_w, wd, pm_sconv_w,
        doc_start, same1, same2, same3, gate_cap, up_cap
    )


_HYDRA_MULTIPLIERS = (
    (1000003, 1000033, 1000037),
    (1000039, 1000081, 1000099),
    (1000117, 1000121, 1000133),
    (1000151, 1000159, 1000171),
    (1000183, 1000187, 1000193),
    (1000199, 1000211, 1000213),
    (1000231, 1000249, 1000253),
    (1000273, 1000289, 1000291),
    (1000303, 1000313, 1000333),
    (1000357, 1000367, 1000381),
    (1000393, 1000397, 1000403),
    (1000409, 1000423, 1000427),
)


def _primes_below(n: int, k: int) -> list:
    out = []
    cand = max(2, int(n) - 1)
    while len(out) < k and cand >= 2:
        is_p = True
        d = 2
        while d * d <= cand:
            if cand % d == 0:
                is_p = False
                break
            d += 1
        if is_p:
            out.append(cand)
        cand -= 1
    return out


def _hydra_mem_fn(
    ids: torch.Tensor,
    doc_start: torch.Tensor,
    tables: list,
    norm_w: torch.Tensor,
    proj_w: torch.Tensor,
    scale: torch.Tensor,
    orders: tuple,
    heads: int,
    sizes: tuple,
    pad_id: int,
    eps: float,
    mult_offset: int = 0,
) -> torch.Tensor:
    N = ids.shape[0]
    n_idx = torch.arange(N, device=ids.device, dtype=torch.int32)
    p1 = (n_idx - 1).clamp_min(0).long()
    p2 = (n_idx - 2).clamp_min(0).long()
    idx0 = ids.long()
    idx1 = torch.where((n_idx - 1) >= doc_start, idx0.index_select(0, p1), pad_id)
    idx2 = torch.where((n_idx - 2) >= doc_start, idx0.index_select(0, p2), pad_id)
    i1p = idx1 + 1
    i2p = idx2 + 1
    parts = []
    slot = 0
    for n_ord in orders:
        for _ in range(heads):
            m0, m1, m2 = _HYDRA_MULTIPLIERS[(mult_offset + slot) % len(_HYDRA_MULTIPLIERS)]
            code = idx0 * m0 + i1p * m1
            if n_ord >= 3:
                code = code + i2p * m2
            parts.append(F.embedding(torch.remainder(code, sizes[slot]), tables[slot]))
            slot += 1
    cat = torch.cat(parts, dim=-1)
    dt = torch.bfloat16 if ids.is_cuda else torch.float32
    normed = rms_norm_f32(cat, norm_w, eps).to(dt)
    proj_bf = F.linear(normed, proj_w.to(dt))
    if scale is None:
        return unweighted_rms_norm_f32(proj_bf, eps).to(dt)
    return proj_bf.float() * scale.float()


_SLIDE_PRE = _sliding_attn_pre
_FULL_PRE = _full_attn_pre
_ATTN_POST = _attn_out_and_sconv
_MLP_POST = _mlp_and_sconv
_MLP_POST_NORMED = _mlp_and_sconv_prenormed
_HYDRA_MEM = _hydra_mem_fn
_COMPILED_INKLING = False


def compile_inkling_blocks(**kw):
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MLP_POST_NORMED, _MSG_GATE, _HYDRA_MEM, _COMPILED_INKLING
    if _COMPILED_INKLING:
        return
    _SLIDE_PRE = torch.compile(_sliding_attn_pre, **kw)
    _FULL_PRE = torch.compile(_full_attn_pre, **kw)
    _ATTN_POST = torch.compile(_attn_out_and_sconv, **kw)
    _MLP_POST = torch.compile(_mlp_and_sconv, **kw)
    _MLP_POST_NORMED = torch.compile(_mlp_and_sconv_prenormed, **kw)
    _MSG_GATE = torch.compile(_msg_gate_fn, **kw)
    _HYDRA_MEM = torch.compile(_hydra_mem_fn, **kw)
    _COMPILED_INKLING = True


class HydraLexicalMemory(nn.Module):
    """Session-isolated hashed `{2, 3}`-gram input memory (`NextTransformer Hydra`) with Source-0 AttnRes option."""

    def __init__(self, c: dict):
        super().__init__()
        D = int(c["hidden"])
        rows = max(64, int(c.get("hydra_rows", 8192)))
        hd = max(8, int(c.get("hydra_head_dim", 64)))
        heads = max(1, int(c.get("hydra_heads", 2)))
        self.orders = (2, 3)
        self.heads = heads
        self.prime_offset = max(0, int(c.get("hydra_prime_offset", 0)))
        n_tables = len(self.orders) * heads
        all_primes = _primes_below(rows, n_tables + self.prime_offset)
        self.sizes = tuple(all_primes[self.prime_offset : self.prime_offset + n_tables])
        self.pad_id = int(c["vocab"])
        self.eps = float(c.get("eps", 1e-6))
        self.tables = nn.ModuleList([nn.Embedding(sz, hd) for sz in self.sizes])
        cat_dim = n_tables * hd
        self.norm = nn.Parameter(torch.ones(cat_dim))
        self.proj = nn.Linear(cat_dim, D, bias=False)
        self.source0 = bool(c.get("hydra_source0", True))
        if self.source0:
            self.register_parameter("scale", None)
        else:
            self.scale = nn.Parameter(torch.zeros(D))

    def forward(self, ids: torch.Tensor, doc_start: torch.Tensor) -> torch.Tensor:
        return _HYDRA_MEM(
            ids,
            doc_start,
            [t.weight for t in self.tables],
            self.norm,
            self.proj.weight,
            self.scale,
            self.orders,
            self.heads,
            self.sizes,
            self.pad_id,
            self.eps,
            self.prime_offset,
        )


class InklingBlock(nn.Module):
    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        D, H, KV, hd, I = int(c["hidden"]), int(c["heads"]), int(c["kv_heads"]), int(c["head_dim"]), int(c["inter"])
        d_rel, rel_ext, sconv = int(c["d_rel"]), int(c["rel_extent"]), int(c["sconv_kernel_size"])
        full_every = int(c.get("full_every", 4 if int(c["layers"]) == 16 else 6))
        full_offset = int(c.get("full_attn_offset", -1))
        self.layer_idx = layer_idx
        if full_offset >= 0:
            self.is_sliding = ((layer_idx % full_every) != (full_offset % full_every))
        else:
            self.is_sliding = ((layer_idx + 1) % full_every != 0)
        self.is_loop_layer = (int(c.get("loop_num_passes", 1)) > 1) and (int(c["loop_start"]) <= layer_idx < int(c["loop_end"]))
        self.is_block_boundary = (layer_idx % int(c["n_layers_per_attn_res_block"]) == 0)
        self.ar_reset_boundary = bool(c.get("ar_reset_boundary", True))
        self.H, self.KV, self.hd, self.d_rel = H, KV, hd, d_rel
        self.window = int(c["sliding_window_size"])
        self.rel_ext = rel_ext
        self.fourier_rel_near = int(c.get("fourier_rel_near", 64))
        self.fourier_rel_freqs = int(c.get("fourier_rel_freqs", 32))
        self.qk_clip = float(c.get("qk_l2_clip_threshold", 2.0 * math.sqrt(hd)))
        self.rel_clip = float(c.get("rel_l2_clip_threshold", 2.0 * math.sqrt(d_rel)))
        self.gate_cap = float(c["mlp_gate_softcap"])
        self.up_cap = float(c["mlp_up_softcap"])
        self.eps = float(c["eps"])
        self.use_key_rmsnorm = bool(c.get("use_key_rmsnorm", False))
        self.use_sublayer_scale = bool(c.get("use_sublayer_scale", False))
        self.use_xsa_full = bool(c.get("use_xsa_full", False)) and (not self.is_sliding)
        self.use_holo_dual = bool(c.get("use_holo_dual", False)) and (layer_idx == 0)
        if self.use_holo_dual:
            self.holo_projs = nn.ModuleList([nn.Linear(D, D, bias=False) for _ in range(4)])
            self.holo_gate = nn.Parameter(torch.zeros(D))
        else:
            self.holo_projs = None
            self.register_parameter("holo_gate", None)
        self._eval_holo_cat = None
        ve_every = max(1, int(c.get("ve_every", 1)))
        ve_off = int(c.get("ve_at_offset", -1))
        if ve_every == 1:
            ve_hit = True
        elif ve_off >= 0:
            ve_hit = ((layer_idx % ve_every) == (ve_off % ve_every))
        else:
            ve_hit = ((layer_idx + 1) % ve_every == 0)
        self.has_ve = bool(c.get("use_dense_ve", True)) and ve_hit
        self.ve_mode = str(c.get("ve_mode", "dense_ve"))

        has_src0 = (
            bool(c.get("use_hydra_mem", False))
            and bool(c.get("hydra_source0", True))
            and bool(c.get("hydra_l0_attn", False))
        )
        if layer_idx > 0 or has_src0:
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

        if self.has_ve:
            self.ve_proj = nn.Linear(D, KV * hd, bias=False)
            self.ve_gate_w = nn.Parameter(torch.zeros(1, KV, D))
            self.ve_gate_b = nn.Parameter(torch.zeros(KV))
        else:
            self.register_module("ve_proj", None)
            self.register_parameter("ve_gate_w", None)
            self.register_parameter("ve_gate_b", None)

        self.o_gate_proj = nn.Linear(D, H * hd, bias=False)
        self.o_proj = nn.Linear(H * hd, D, bias=False)
        self.sink_proj = nn.Linear(D, H, bias=False)
        self.rel_linear = nn.Linear(D, H * d_rel, bias=False)
        self.rel_scale = nn.Parameter(torch.ones(H * d_rel))
        self.rel_proj = nn.Linear(d_rel, rel_ext, bias=False)

        self.post_attn_sconv = nn.Parameter(torch.zeros(sconv, 1, D))
        self.post_mlp_sconv = nn.Parameter(torch.zeros(sconv, 1, D))
        if self.use_sublayer_scale:
            self.post_attn_scale = nn.Parameter(torch.full((D,), float(c.get("sublayer_attn_init", 2.0))))
            self.post_mlp_scale = nn.Parameter(torch.full((D,), float(c.get("sublayer_mlp_init", 0.5))))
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
        self.use_canon_ac = bool(c.get("use_canon_ac", False))
        if self.use_canon_ac:
            self.canon_a = nn.Parameter(torch.zeros(sconv, 1, D))
            self.canon_c = nn.Parameter(torch.zeros(sconv, 1, D))
        else:
            self.register_parameter("canon_a", None)
            self.register_parameter("canon_c", None)
        self.use_mlp_x0 = bool(c.get("use_mlp_x0", False))
        if self.use_mlp_x0:
            self.mlp_x0_gate = nn.Parameter(torch.full((D,), float(c.get("mlp_x0_init", 0.08))))
        else:
            self.register_parameter("mlp_x0_gate", None)
        self.down_proj = nn.Linear(I, D, bias=False)

        if self.is_loop_layer:
            self.q_msg_gate = MessageGate(D, int(c["loop_gate_rank"]), self.eps)
            self.k_msg_gate = MessageGate(D, int(c["loop_gate_rank"]), self.eps)
            self.v_msg_gate = MessageGate(D, int(c["loop_gate_rank"]), self.eps)
            self.mlp_msg_gate = MessageGate(D, int(c["loop_gate_rank"]), self.eps)

    def forward(self, hidden_states: torch.Tensor, normed_blocks: list, messages, meta, ve_slice=None, x0_dt=None):
        q, k, v, rel_states, sinks, q_in = _ckpt_pre(self, hidden_states, normed_blocks, messages, meta, ve_slice)
        attn_out = _ckpt_attn(self, q, k, v, rel_states, sinks, meta)
        return _ckpt_post(self, attn_out, q_in, hidden_states, normed_blocks, messages, meta, x0_dt)


def _ckpt_pre(blk: InklingBlock, hidden_states: torch.Tensor, normed_blocks: list, messages, meta, ve_slice=None):
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens = meta
    dtype = hidden_states.dtype
    if blk.is_sliding:
        if messages is None:
            if blk.attn_res_query is None:
                q_in = k_in = v_in = _ar2.rms_norm_bf16(hidden_states, blk.input_layernorm, blk.eps, dtype)
            else:
                q_in = k_in = v_in = _ar2.block_attn_res_rms_norm(
                    normed_blocks, hidden_states, blk.attn_res_query, blk.input_layernorm, blk.eps, dtype
                )
        else:
            h_in = hidden_states if blk.attn_res_query is None else _BLOCK_AR(
                normed_blocks, hidden_states, blk.attn_res_query, blk.eps
            )
            qm, km, vm, mm = messages
            q_in = rms_norm_f32(blk.q_msg_gate(h_in, qm), blk.input_layernorm, blk.eps).to(dtype)
            k_in = rms_norm_f32(blk.k_msg_gate(h_in, km), blk.input_layernorm, blk.eps).to(dtype)
            v_in = rms_norm_f32(blk.v_msg_gate(h_in, vm), blk.input_layernorm, blk.eps).to(dtype)
        q, k, v, rel_states, sinks = _SLIDE_PRE(
            q_in, k_in, v_in, messages is None,
            blk.canon_a,
            blk.q_proj.weight, blk.q_scale,
            blk.k_proj.weight, blk.k_sconv,
            blk.v_proj.weight, blk.v_sconv,
            blk.sink_proj.weight, blk.rel_linear.weight, blk.rel_scale,
            same1, same2, same3,
            blk.H, blk.KV, blk.hd, blk.d_rel, blk.qk_clip, blk.rel_clip, blk.eps,
            blk.use_key_rmsnorm,
        )
    else:
        if messages is None and blk.attn_res_query is not None:
            q_in, k_in, v_in = _ar2.block_attn_res_rms_norm_3way(
                normed_blocks, hidden_states, blk.attn_res_query,
                blk.q_input_layernorm, blk.k_input_layernorm, blk.v_input_layernorm, blk.eps, dtype,
            )
        else:
            if blk.attn_res_query is None:
                qh = kh = vh = hidden_states
            else:
                qh, kh, vh = _BLOCK_AR(normed_blocks, hidden_states, blk.attn_res_query, blk.eps)
            if messages is not None:
                qm, km, vm, mm = messages
                qh = blk.q_msg_gate(qh, qm)
                kh = blk.k_msg_gate(kh, km)
                vh = blk.v_msg_gate(vh, vm)
            q_in = _ar2.rms_norm_bf16(qh, blk.q_input_layernorm, blk.eps, dtype)
            k_in = _ar2.rms_norm_bf16(kh, blk.k_input_layernorm, blk.eps, dtype)
            v_in = _ar2.rms_norm_bf16(vh, blk.v_input_layernorm, blk.eps, dtype)
        q, k, v, rel_states, sinks = _FULL_PRE(
            q_in, k_in, v_in,
            blk.canon_a,
            blk.q_proj.weight, blk.q_scale,
            blk.k_proj.weight, blk.k_sconv_static, blk.k_sconv_proj.weight,
            blk.v_proj.weight, blk.v_sconv_static, blk.v_sconv_proj.weight,
            blk.sink_proj.weight, blk.rel_linear.weight, blk.rel_scale,
            log_scale, same1, same2, same3,
            blk.H, blk.KV, blk.hd, blk.d_rel, blk.qk_clip, blk.rel_clip, blk.eps,
            blk.use_key_rmsnorm,
        )

    if blk.has_ve and ve_slice is not None:
        ve_h = unweighted_rms_norm_f32(ve_slice, blk.eps)
        gate_lin = F.linear(q_in.float(), blk.ve_gate_w[0].float(), blk.ve_gate_b.float())
        if blk.ve_mode == "lexmix":
            g_ve = torch.sigmoid(gate_lin).unsqueeze(-1)
            v = unweighted_rms_norm_f32(((1.0 - g_ve) * v.float() + g_ve * ve_h).to(dtype), blk.eps).to(dtype)
        else:
            g_ve = torch.tanh(gate_lin).unsqueeze(-1)
            v = unweighted_rms_norm_f32((v.float() + g_ve * ve_h).to(dtype), blk.eps).to(dtype)

    return q, k, v, rel_states, sinks, q_in


def _ckpt_attn(blk: InklingBlock, q, k, v, rel_states, sinks, meta):
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens = meta
    use_fourier = (
        blk.fourier_rel_near > 0
        and blk.fourier_rel_freqs > 0
        and (blk.rel_ext - blk.fourier_rel_near) > blk.fourier_rel_freqs
    )
    if _use_triton_kernels(q):
        if use_fourier and inkling_attn_fourier is not None:
            out = inkling_attn_fourier(
                q, k, v, rel_states, blk.rel_proj.weight, sinks,
                doc_start, doc_end, blk.is_sliding, blk.window, blk.rel_ext,
                blk.fourier_rel_near, blk.fourier_rel_freqs,
            )
        else:
            out = inkling_split_band_attn(
                q, k, v, rel_states, blk.rel_proj.weight, sinks,
                doc_start, doc_end, blk.is_sliding, blk.window, blk.rel_ext,
            )
    else:
        w_rel = (
            _projected_rel_proj(blk.rel_proj.weight, blk.fourier_rel_near, blk.fourier_rel_freqs)
            if use_fourier
            else blk.rel_proj.weight
        )
        out = inkling_attn_ref(
            q, k, v, rel_states, w_rel, sinks,
            cu_seqlens, blk.is_sliding, blk.window, blk.rel_ext,
        )
    if blk.use_xsa_full:
        g = blk.H // blk.KV
        y_g = out.float().view(-1, blk.KV, g, blk.hd)
        vn = F.normalize(v.float(), dim=-1, eps=1e-6).unsqueeze(2)
        out = (y_g - (y_g * vn).sum(dim=-1, keepdim=True) * vn).view_as(out).to(out.dtype)
    return out


def _ckpt_post(
    blk: InklingBlock, attn_out, q_in, hidden_states: torch.Tensor, normed_blocks: list, messages, meta, x0_dt=None
):
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens = meta
    dtype = hidden_states.dtype
    block_residual = hidden_states
    a_f32 = _ATTN_POST(
        attn_out, q_in, blk.o_gate_proj.weight, blk.o_proj.weight,
        blk.post_attn_sconv, same1, same2, same3,
    )
    if blk.post_attn_scale is not None:
        a_f32 = a_f32 * blk.post_attn_scale.float()
    if blk.is_block_boundary:
        normed_br = _ar2.unweighted_rms_norm_bf16(block_residual, blk.eps, dtype)
        mlp_blocks = [*normed_blocks, normed_br]
        residual = a_f32 if blk.ar_reset_boundary else (block_residual.float() + a_f32)
    else:
        normed_br = None
        mlp_blocks = normed_blocks
        residual = block_residual.float() + a_f32

    if messages is None:
        m_h = _ar2.block_attn_res_rms_norm(
            mlp_blocks, residual, blk.mlp_res_query, blk.post_attention_layernorm, blk.eps, dtype
        )
        m_f32 = _MLP_POST_NORMED(
            m_h, x0_dt, blk.mlp_x0_gate, blk.canon_c,
            blk.gate_proj.weight, blk.up_proj.weight, blk.mlp_gu_sconv, blk.down_proj.weight,
            blk.post_mlp_sconv, doc_start, same1, same2, same3, blk.gate_cap, blk.up_cap,
        )
    else:
        m_in = _BLOCK_AR(mlp_blocks, residual, blk.mlp_res_query, blk.eps)
        m_in = blk.mlp_msg_gate(m_in, messages[3])
        m_f32 = _MLP_POST(
            m_in, blk.post_attention_layernorm, x0_dt, blk.mlp_x0_gate, blk.canon_c,
            blk.gate_proj.weight, blk.up_proj.weight, blk.mlp_gu_sconv, blk.down_proj.weight,
            blk.post_mlp_sconv, doc_start, same1, same2, same3, blk.gate_cap, blk.up_cap, blk.eps,
        )
    if blk.post_mlp_scale is not None:
        m_f32 = m_f32 * blk.post_mlp_scale.float()
    return (residual + m_f32).to(dtype), normed_br


def split_block(
    blk: InklingBlock, hidden_states: torch.Tensor, normed_blocks: list, messages, meta, ve_slice=None, x0_dt=None
):
    q, k, v, rel_states, sinks, q_in = _torch_ckpt(
        _ckpt_pre, blk, hidden_states, normed_blocks, messages, meta, ve_slice, use_reentrant=False
    )
    attn_out = _ckpt_attn(blk, q, k, v, rel_states, sinks, meta)
    return _torch_ckpt(
        _ckpt_post, blk, attn_out, q_in, hidden_states, normed_blocks, messages, meta, x0_dt, use_reentrant=False
    )


class Inkling2Mini(nn.Module):
    is_inkling = True

    def __init__(self, c=None, init_weights: bool = True):
        super().__init__()
        self.c = dict(INKLING_CONFIG)
        if c is not None:
            self.c.update(c)
        self.c["arch"] = "inkling2"
        if "mlp_dim" in self.c and (c is not None and "mlp_dim" in c and "inter" not in c):
            self.c["inter"] = int(self.c["mlp_dim"])
        else:
            self.c["mlp_dim"] = int(self.c["inter"])
        L = int(self.c["layers"])
        if c is None or "full_every" not in c:
            self.c["full_every"] = 4 if (L % 4 == 0 and L % 6 != 0) else 6
        if c is None or "n_layers_per_attn_res_block" not in c:
            self.c["n_layers_per_attn_res_block"] = 4 if (L % 4 == 0 and L % 6 != 0) else 3

        self.n_visits = L if int(self.c.get("loop_num_passes", 1)) <= 1 else (
            L + (int(self.c["loop_num_passes"]) - 1) * max(0, int(self.c["loop_end"]) - int(self.c["loop_start"]))
        )
        self.has_loop = int(self.c.get("loop_num_passes", 1)) > 1
        if self.has_loop:
            assert int(self.c["loop_start"]) > 0
            assert int(self.c["loop_start"]) % int(self.c["n_layers_per_attn_res_block"]) == 0
            assert int(self.c["loop_end"]) % int(self.c["n_layers_per_attn_res_block"]) == 0

        V = int(self.c["vocab"])
        D = int(self.c["hidden"])
        num_loop = max(0, int(self.c["loop_end"]) - int(self.c["loop_start"]))
        self.use_smear = bool(self.c.get("use_smear", False))
        self.smear_mode = str(self.c.get("smear_mode", "convex"))
        self.smear_max = float(self.c.get("smear_max", 0.20))

        self.embed = nn.Embedding(V, D)
        self.embed_norm = nn.Parameter(torch.ones(D))
        if self.use_smear:
            self.smear_proj = nn.Parameter(torch.zeros(D))
            self.smear_bias = nn.Parameter(torch.zeros(1))
        else:
            self.register_parameter("smear_proj", None)
            self.register_parameter("smear_bias", None)
        if bool(self.c.get("use_hydra_mem", False)):
            self.hydra_mem = HydraLexicalMemory(self.c)
        else:
            self.hydra_mem = None

        self.layers = nn.ModuleList([InklingBlock(self.c, i) for i in range(L)])
        self._ve_layer_indices = [i for i, blk in enumerate(self.layers) if blk.has_ve]
        self._layer_to_ve_slot = {li: s for s, li in enumerate(self._ve_layer_indices)}

        if self.has_loop:
            self.message_queries = nn.Parameter(torch.zeros(num_loop, 4, D))
        else:
            self.register_parameter("message_queries", None)
        self.final_input_query = nn.Parameter(torch.zeros(D))
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, V, bias=bool(self.c.get("head_bias", False)))
        self.register_buffer("logit_bias", torch.zeros(V, dtype=torch.float32))
        self.register_buffer("disp_gate", torch.ones((), dtype=torch.float32))
        self.register_buffer("id_inv_tau", torch.ones(V, dtype=torch.float32))
        self.register_buffer("surface_rows", None, persistent=False)
        self.register_buffer("head_surface_rows", None, persistent=False)
        self.priv_drop_p = 0.0
        self.emb_drop_p = float(self.c.get("emb_drop", 0.0))
        self._ws_dirty = True
        if init_weights:
            self.init_weights()

    def set_surface_rows(self, rows):
        if rows is None:
            self.surface_rows = None
        else:
            self.surface_rows = rows.to(device=self.embed.weight.device, dtype=torch.long).contiguous()

    def set_head_surface_rows(self, rows):
        if rows is None:
            self.head_surface_rows = None
        else:
            self.head_surface_rows = rows.to(device=self.lm_head.weight.device, dtype=torch.long).contiguous()

    def embed_tokens(self, ids: torch.Tensor) -> torch.Tensor:
        if self.surface_rows is not None and self.surface_rows.numel() > 0:
            return LEX.embed(ids, self.embed.weight, self.surface_rows)
        return self.embed(ids)

    def effective_head_weight(self) -> torch.Tensor:
        if self.head_surface_rows is not None and self.head_surface_rows.numel() > 0:
            return LEX.compose_vocab(self.lm_head.weight, self.head_surface_rows)
        return self.lm_head.weight

    def effective_bias(self):
        lb = self.logit_bias.float()
        hb = self.lm_head.bias
        if hb is None:
            return lb
        b = hb.float()
        dg = self.disp_gate.float()
        if bool((dg < 0.999999).item()):
            med = b.detach().median()
            pos_ex = F.relu(b - med)
            b = b - pos_ex * (1.0 - dg)
        return lb + b

    @torch.no_grad()
    def fold_surface_rows(self) -> bool:
        folded_any = False
        if self.surface_rows is not None and self.surface_rows.numel() > 0:
            V = int(self.embed.weight.shape[0])
            ids = torch.arange(V, device=self.embed.weight.device, dtype=torch.long)
            folded = LEX.embed(ids, self.embed.weight, self.surface_rows)
            self.embed.weight.copy_(folded)
            self.surface_rows = None
            folded_any = True
        if self.head_surface_rows is not None and self.head_surface_rows.numel() > 0:
            LEX.fold_surface_rows_(self.lm_head.weight, self.head_surface_rows)
            self.head_surface_rows = None
            folded_any = True
        if self.lm_head.bias is not None:
            eff_b = self.effective_bias().detach().float().clone()
            self.logit_bias.copy_(eff_b)
            self.lm_head.bias.zero_()
            self.disp_gate.fill_(1.0)
        return folded_any

    def mark_weights_dirty(self):
        self._ws_dirty = True

    def set_dropout(self, emb_p: float = 0.0):
        self.emb_drop_p = max(0.0, float(emb_p))

    @torch.no_grad()
    def init_weights(self, seed: int = 1337):
        dev = self.embed.weight.device
        if dev.type == "cuda":
            g = torch.Generator(device=dev).manual_seed(int(seed))

            def tn(shape):
                t = torch.empty(shape, dtype=torch.float32, device=dev)
                nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g)
                return t
        else:
            g = torch.Generator(device="cpu").manual_seed(int(seed))

            def tn(shape):
                t = torch.empty(shape, dtype=torch.float32)
                nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g)
                return t.to(dev)

        D = int(self.c["hidden"])
        sconv_std = float(self.c.get("sconv_init_std", 0.02))
        z_emb = tn(self.embed.weight.shape)
        z_head = tn(self.lm_head.weight.shape) if bool(self.c.get("indep_head", True)) else z_emb
        self.embed.weight.copy_(z_emb / float(D))
        self.lm_head.weight.copy_(z_head / math.sqrt(float(D)))
        if self.lm_head.bias is not None:
            self.lm_head.bias.zero_()
        self.logit_bias.zero_()
        self.disp_gate.fill_(1.0)

        self.embed_norm.fill_(1.0)
        if self.smear_proj is not None:
            self.smear_proj.zero_()
            b0 = float(self.c.get("smear_bias_init", -2.0)) if self.smear_mode == "convex" else 0.0
            self.smear_bias.fill_(b0)
        self.norm.fill_(1.0)
        self.final_input_query.zero_()
        if self.message_queries is not None:
            self.message_queries.zero_()

        for blk in self.layers:
            holo_set = set(blk.holo_projs) if blk.holo_projs is not None else set()
            for m in blk.modules():
                if m in holo_set:
                    continue
                if isinstance(m, nn.Linear):
                    m.weight.copy_(tn(m.weight.shape) / math.sqrt(float(m.weight.shape[1])))
            if blk.holo_projs is not None:
                blk.holo_gate.zero_()
                for hk, hm in enumerate(blk.holo_projs):
                    g_h = torch.Generator(device="cpu").manual_seed(int(seed) + 9091 + hk)
                    ht = torch.empty(hm.weight.shape, dtype=torch.float32)
                    nn.init.trunc_normal_(ht, 0.0, 1.0, -3.0, 3.0, generator=g_h)
                    hm.weight.copy_(ht.to(dev) / math.sqrt(4.0 * float(hm.weight.shape[1])))
                blk._eval_holo_cat = None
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
            if blk.has_ve:
                blk.ve_gate_w.zero_()
                ve_b0 = float(self.c.get("ve_bias_init", -1.5)) if blk.ve_mode == "lexmix" else 0.0
                blk.ve_gate_b.fill_(ve_b0)
            blk.post_attention_layernorm.fill_(1.0)
            blk.q_scale.fill_(1.0)
            blk.rel_scale.fill_(1.0)
            blk.post_attn_sconv.copy_(tn(blk.post_attn_sconv.shape) * sconv_std)
            blk.post_mlp_sconv.copy_(tn(blk.post_mlp_sconv.shape) * sconv_std)
            if blk.post_attn_scale is not None:
                blk.post_attn_scale.fill_(float(self.c.get("sublayer_attn_init", 2.0)))
                blk.post_mlp_scale.fill_(float(self.c.get("sublayer_mlp_init", 0.5)))
            if blk.mlp_gu_sconv is not None:
                blk.mlp_gu_sconv.zero_()
            if blk.canon_a is not None:
                blk.canon_a.zero_()
            if blk.canon_c is not None:
                blk.canon_c.zero_()
            if blk.mlp_x0_gate is not None:
                blk.mlp_x0_gate.fill_(float(self.c.get("mlp_x0_init", 0.08)))
        if self.hydra_mem is not None:
            hm = self.hydra_mem
            cat_d = hm.proj.weight.shape[1]
            for tbl in hm.tables:
                tbl.weight.copy_(tn(tbl.weight.shape) / float(cat_d))
            hm.norm.fill_(1.0)
            hm.proj.weight.copy_(tn(hm.proj.weight.shape) / math.sqrt(float(cat_d)))
            if hm.scale is not None:
                hm.scale.zero_()
        self.id_inv_tau.fill_(1.0)
        self._ws_dirty = True

    reset_parameters = init_weights

    def get_visit_provider(self, v: int):
        n_passes = int(self.c.get("loop_num_passes", 1))
        if n_passes <= 1:
            blk = self.layers[int(v)]
        else:
            ls = int(self.c["loop_start"])
            le = int(self.c["loop_end"])
            span = max(1, le - ls)
            loop_tot = n_passes * span
            vi = int(v)
            if vi < ls:
                blk = self.layers[vi]
            elif vi < ls + loop_tot:
                blk = self.layers[ls + ((vi - ls) % span)]
            else:
                blk = self.layers[le + (vi - ls - loop_tot)]

        class _VisitProxy:
            __slots__ = ("window", "layer_idx", "is_sliding")

            def __init__(self, b: InklingBlock):
                self.window = int(b.window) if b.is_sliding else -1
                self.layer_idx = int(b.layer_idx)
                self.is_sliding = bool(b.is_sliding)

        return _VisitProxy(blk)

    def param_counts(self):
        total = sum(p.numel() for p in self.parameters())
        emb = self.embed.weight.numel()
        hydra_tbl = (
            sum(t.weight.numel() for t in self.hydra_mem.tables)
            if self.hydra_mem is not None
            else 0
        )
        head = self.lm_head.weight.numel() + (self.lm_head.bias.numel() if self.lm_head.bias is not None else 0)
        non_emb = total - emb - hydra_tbl - head
        return dict(
            total_params=total,
            embed_params=emb,
            hydra_table_params=hydra_tbl,
            lm_head_params=head,
            embed_plus_head_params=emb + hydra_tbl + head,
            non_embed_params=non_emb,
            active_non_embed_params=non_emb,
        )

    def hidden(self, ids: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int = 0, num_passes=None):
        n_passes = int(self.c["loop_num_passes"]) if num_passes is None else int(num_passes)
        eps = float(self.c["eps"])
        n_toks = ids.numel()
        work_dt = torch.bfloat16 if ids.is_cuda else torch.float32
        D = int(self.c["hidden"])
        KV = int(self.c["kv_heads"])
        hd = int(self.c["head_dim"])
        if n_toks == 0:
            return torch.empty((0, D), dtype=work_dt, device=ids.device)
        doc_start, doc_end, log_scale, same1, same2, same3 = build_doc_meta(
            cu_seqlens, n_toks, int(self.c["log_scaling_n_floor"]), float(self.c["log_scaling_alpha"])
        )
        meta = (doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens)

        if self.surface_rows is not None and self.surface_rows.numel() > 0:
            x_emb = LEX.embed(ids, self.embed.weight, self.surface_rows)
            if self.priv_drop_p > 0.0 and self.training and x_emb.shape[0] > 0:
                s1 = x_emb.shape[-1] // 2
                keep_p = 1.0 - float(self.priv_drop_p)
                mask = (
                    (torch.rand((x_emb.shape[0], 1), device=x_emb.device, dtype=torch.float32) < keep_p).to(x_emb.dtype)
                    * (1.0 / keep_p)
                )
                x_emb = torch.cat((x_emb[:, :s1] * mask, x_emb[:, s1:]), dim=-1)
        else:
            x_emb = self.embed(ids)
        if self.training and self.emb_drop_p > 0.0:
            x_emb = F.dropout(x_emb, p=self.emb_drop_p, training=True)

        x0_raw = rms_norm_f32(x_emb.float() * float(D), self.embed_norm, eps)
        x0_dt = x0_raw.to(work_dt)

        # Single-GEMM `NorMuonH DenseVE` across all VE-enabled layers from un-smeared `x0_raw`
        n_ve = len(self._ve_layer_indices)
        if n_ve > 0:
            w_ve_cat = torch.cat([self.layers[li].ve_proj.weight.to(work_dt) for li in self._ve_layer_indices], dim=0)
            ve_all = F.linear(x0_dt, w_ve_cat).view(n_toks, n_ve, KV, hd)
        else:
            ve_all = None

        if self.use_smear and self.smear_proj is not None and n_toks > 1:
            g_raw = torch.sigmoid(
                (x0_raw * self.smear_proj.float()).sum(dim=-1, keepdim=True) + self.smear_bias.float()
            )
            prev_x0 = F.pad(x0_raw[:-1] * same1, (0, 0, 1, 0))
            if self.smear_mode == "convex":
                alpha = self.smear_max * g_raw
                h0 = unweighted_rms_norm_f32((1.0 - alpha) * x0_raw + alpha * prev_x0, eps)
            else:
                h0 = x0_raw + g_raw * prev_x0
        else:
            h0 = x0_raw

        hidden_states = h0.to(work_dt)
        normed_blocks: list = []
        if self.hydra_mem is not None:
            h_mem = self.hydra_mem(ids, doc_start)
            if self.hydra_mem.source0:
                normed_blocks.append(h_mem.to(work_dt))
            else:
                hidden_states = (hidden_states.float() + h_mem.float()).to(work_dt)
        b0 = self.layers[0]
        if b0.holo_projs is not None:
            hb = holo_ema_bank(hidden_states, doc_start, doc_end, cu_seqlens)
            in_dt = hb.dtype
            if (
                (not self.training)
                and (not torch.is_grad_enabled())
                and (b0._eval_holo_cat is not None)
                and (b0._eval_holo_cat.dtype == in_dt)
                and (b0._eval_holo_cat.device == hb.device)
            ):
                w_holo = b0._eval_holo_cat
            else:
                w_holo = torch.cat(
                    [hm.weight if hm.weight.dtype == in_dt else hm.weight.to(in_dt) for hm in b0.holo_projs],
                    dim=1,
                )
            hp = F.linear(hb, w_holo).float()
            hidden_states = (hidden_states.float() + b0.holo_gate.float() * hp).to(work_dt)
            normed_blocks.append(unweighted_rms_norm_f32(hp, eps).to(work_dt))
        use_ckpt = torch.is_grad_enabled() and bool(self.c.get("checkpoint_loop", False))
        n_L = len(self.layers)

        def _ve_for(li: int):
            if ve_all is None:
                return None
            s = self._layer_to_ve_slot.get(li, -1)
            return ve_all[:, s] if s >= 0 else None

        if n_passes <= 1:
            for blk in self.layers:
                ve_s = _ve_for(blk.layer_idx)
                if use_ckpt and 1 <= blk.layer_idx < n_L - 1:
                    new_h, nbr = split_block(blk, hidden_states, normed_blocks, None, meta, ve_s, x0_dt)
                else:
                    new_h, nbr = blk(hidden_states, normed_blocks, None, meta, ve_s, x0_dt)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h
        else:
            loop_start, loop_end = int(self.c["loop_start"]), int(self.c["loop_end"])
            for blk in self.layers[:loop_start]:
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta, _ve_for(blk.layer_idx), x0_dt)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

            pre_loop_hidden = hidden_states
            pre_loop_blocks = list(normed_blocks)
            num_pre_loop_blocks = len(pre_loop_blocks)

            for blk in self.layers[loop_start:loop_end]:
                ve_s = _ve_for(blk.layer_idx)
                if use_ckpt:
                    new_h, nbr = split_block(blk, hidden_states, normed_blocks, None, meta, ve_s, x0_dt)
                else:
                    new_h, nbr = blk(hidden_states, normed_blocks, None, meta, ve_s, x0_dt)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

            for _ in range(1, n_passes):
                prev_blocks = normed_blocks[num_pre_loop_blocks + 1:]
                prev_hidden = hidden_states
                hidden_states = pre_loop_hidden
                normed_blocks = list(pre_loop_blocks)
                all_msgs = message_attn_res_all(prev_blocks, prev_hidden, self.message_queries, eps)
                for li_rel, blk in enumerate(self.layers[loop_start:loop_end]):
                    msgs_i = all_msgs[li_rel].unbind(0)
                    ve_s = _ve_for(blk.layer_idx)
                    if use_ckpt:
                        new_h, nbr = split_block(blk, hidden_states, normed_blocks, msgs_i, meta, ve_s, x0_dt)
                    else:
                        new_h, nbr = blk(hidden_states, normed_blocks, msgs_i, meta, ve_s, x0_dt)
                    if nbr is not None:
                        normed_blocks = [*normed_blocks, nbr]
                    hidden_states = new_h

            for blk in self.layers[loop_end:]:
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta, _ve_for(blk.layer_idx), x0_dt)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

        return _ar2.block_attn_res_rms_norm(
            normed_blocks, hidden_states, self.final_input_query, self.norm, eps, work_dt
        )

    def forward(self, ids_2d: torch.Tensor, num_passes=None) -> torch.Tensor:
        B, T = ids_2d.shape
        if B * T == 0:
            return torch.empty((B, T, int(self.c["vocab"])), dtype=torch.float32, device=ids_2d.device)
        flat_ids = ids_2d.reshape(-1)
        cu, mx = doc_boundaries(ids_2d, eos_id=int(self.c.get("eos_id", EOS_ID_DEFAULT)))
        h = self.hidden(flat_ids, cu, mx, num_passes=num_passes)
        W = self.effective_head_weight()
        eb = self.effective_bias()
        b_f = eb.float() if (eb is not None and (eb.requires_grad or bool(eb.abs().max().item() > 0.0))) else None
        logits = F.linear(h.float(), W.float(), b_f)
        if bool((self.id_inv_tau - 1.0).abs().max().item() > 1e-6):
            logits = logits * self.id_inv_tau.index_select(0, flat_ids).float().unsqueeze(-1)
        return logits.view(B, T, -1)
