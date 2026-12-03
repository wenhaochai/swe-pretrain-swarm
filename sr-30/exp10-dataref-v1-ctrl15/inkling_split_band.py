"""Exact Split-Band Full-32K Attention + Zero-Interference Augmented FarBand-RelLag (`sr-16`, `#ccc4ff4`).

Decomposes `Inkling 2 Mini`'s Full-32K causal attention visits (`L5` x 3 loop passes + `L11` x 1 coda pass) into two
disjoint causal bands merged via exact log-sum-exp (`LSE`) associativity:
  1. Near Band (`0 <= t - s < W`, `W = rel_ext = 1024`, plus per-token `sinks`):
     Executed by Group D's fused Triton `InklingAttnFused` sliding kernel (`FWD 64x64`, `BWD 32x64` rolled GQA),
     keeping `RelLag-1024` 100% untouched inside `[0, W)`.
  2. Far Band (`t - s >= W`, excess lag `Delta = (t - s) - W = u - v >= 0` on active docs with `L_d > W`):
     Executed as a square `F_d x F_d` (`F_d = L_d - W`) causal varlen FlashAttention problem (`SM90 FA3` ->
     `aten::_flash_attention_{forward,backward}` -> exact FP32 reference fallback), optionally augmented with
     zero-initialized rank-`2R` non-aliasing Fourier relative-lag carriers (`FarBand-RelLag`) appended orthogonally
     to `(Q_far, K_far)` (`V_far` zero-padded) at fixed `softmax_scale = hd ** -0.5` so the `hd`-dim content dot
     product is preserved 100% unchanged across the `lag = W` seam.
"""
from dataclasses import dataclass
import math
import os
from typing import Optional

import torch
import torch.nn.functional as F

try:
    import triton
    from inkling_attn_fused import (
        InklingAttnFused,
        _block_bounds,
        _bwd_dkv_kernel,
        _bwd_dq_kernel,
        _fwd_kernel,
    )
    _HAS_TRITON = True
except ImportError:
    triton = None
    InklingAttnFused = None
    _block_bounds = None
    _bwd_dkv_kernel = None
    _bwd_dq_kernel = None
    _fwd_kernel = None
    _HAS_TRITON = False


@dataclass
class FarBandMeta:
    has_far: bool
    split_w: int
    far_rel_ranks: int
    hd: int = 64
    gamma: float = 0.0
    q_far_idx: Optional[torch.Tensor] = None
    kv_far_idx: Optional[torch.Tensor] = None
    cu_far: Optional[torch.Tensor] = None
    max_far: int = 0
    cos_u: Optional[torch.Tensor] = None
    sin_u: Optional[torch.Tensor] = None
    phi_k: Optional[torch.Tensor] = None


_OMEGA_CACHE: dict = {}
_FA3_MOD_CACHE: dict = {}
_FAR_BACKEND_CACHE: dict = {}


def compute_far_omegas(split_w: int, max_ctx: int, far_rel_ranks: int, device: torch.device) -> torch.Tensor:
    """Log-spaced non-aliasing frequencies `omega_m = pi / H_m` with `H_m in [W, max(2W, max_ctx)]`."""
    R = int(far_rel_ranks)
    if R <= 0:
        return torch.empty(0, dtype=torch.float32, device=device)
    w_lo = float(max(1, int(split_w)))
    w_hi = max(2.0 * w_lo, float(max_ctx))
    key = (w_lo, w_hi, R, device.type, device.index if device.type == "cuda" else -1)
    cached = _OMEGA_CACHE.get(key)
    if cached is not None:
        return cached
    if R == 1:
        half_periods = torch.tensor([w_hi], dtype=torch.float64, device=device)
    else:
        frac = torch.linspace(0.0, 1.0, R, dtype=torch.float64, device=device)
        half_periods = w_lo * ((w_hi / w_lo) ** frac)
    omegas = (math.pi / half_periods).to(torch.float32).contiguous()
    _OMEGA_CACHE[key] = omegas
    return omegas


def build_far_meta(
    doc_start: torch.Tensor,
    doc_end: torch.Tensor,
    cu_seqlens: torch.Tensor,
    n_tokens: int,
    split_w: int,
    max_seqlen: int,
    max_ctx: int,
    far_rel_ranks: int,
    kv_heads: int,
    hd: int,
    act_dtype: torch.dtype,
) -> FarBandMeta:
    """Precompute active far-band varlen indices and deterministic Fourier key/query carriers once per step."""
    R = int(far_rel_ranks)
    W = int(split_w)
    if n_tokens <= W or (max_seqlen > 0 and max_seqlen <= W):
        return FarBandMeta(has_far=False, split_w=W, far_rel_ranks=R, hd=int(hd))

    doc_lens = cu_seqlens[1:] - cu_seqlens[:-1]
    far_lens = (doc_lens - W).clamp(min=0)
    act_far_lens = far_lens[far_lens > 0]
    if int(act_far_lens.numel()) == 0:
        return FarBandMeta(has_far=False, split_w=W, far_rel_ranks=R, hd=int(hd))

    device = cu_seqlens.device
    cu_far = F.pad(torch.cumsum(act_far_lens, dim=0, dtype=torch.int32), (1, 0), value=0).contiguous()
    max_far = int(act_far_lens.max().item())

    idx = torch.arange(n_tokens, device=device, dtype=torch.int32)
    kv_far_idx = torch.nonzero((doc_end - idx) > W).reshape(-1)
    q_far_idx = kv_far_idx + W

    if R <= 0:
        return FarBandMeta(
            has_far=True,
            split_w=W,
            far_rel_ranks=0,
            hd=int(hd),
            q_far_idx=q_far_idx,
            kv_far_idx=kv_far_idx,
            cu_far=cu_far,
            max_far=max_far,
        )

    local_pos = (kv_far_idx - doc_start.index_select(0, kv_far_idx).long()).float()
    omegas = compute_far_omegas(W, max_ctx, R, device)
    angles = local_pos[:, None] * omegas[None, :]
    cos_raw = torch.cos(angles)
    sin_raw = torch.sin(angles)

    gamma = math.sqrt(float(hd) / float(R))
    cos_u = (cos_raw * gamma).unsqueeze(1).contiguous()
    sin_u = (sin_raw * gamma).unsqueeze(1).contiguous()
    # Seam-anchored carrier (`cos(omega_m Delta) - 1` + `sin(omega_m Delta)`):
    # append 2 even-aligned slots `[+1.0, 0.0]` on keys paired with `[-gamma * sum_m z_{2m}, 0.0]` on queries
    # so `S_h^{far}(Delta = 0) === (1/sqrt(hd)) <Q, K>` with zero DC jump across the `lag = W` seam.
    rot_k = torch.stack((cos_raw, sin_raw), dim=-1).flatten(-2)
    dc_k = torch.zeros((rot_k.shape[0], 2), dtype=rot_k.dtype, device=device)
    dc_k[:, 0] = 1.0
    phi_k_1 = torch.cat((rot_k, dc_k), dim=-1).to(act_dtype)
    phi_k = phi_k_1.unsqueeze(1).expand(-1, int(kv_heads), -1).contiguous()

    return FarBandMeta(
        has_far=True,
        split_w=W,
        far_rel_ranks=R,
        hd=int(hd),
        gamma=gamma,
        q_far_idx=q_far_idx,
        kv_far_idx=kv_far_idx,
        cu_far=cu_far,
        max_far=max_far,
        cos_u=cos_u,
        sin_u=sin_u,
        phi_k=phi_k,
    )


def build_far_phi_q(
    rel_states: torch.Tensor,
    far_rel_proj: Optional[torch.Tensor],
    far_rel_bias: Optional[torch.Tensor],
    far_meta: FarBandMeta,
    cap: float,
    out_dtype: torch.dtype,
) -> Optional[torch.Tensor]:
    """Build seam-anchored, `D ** -0.5` Adam-calibrated far-band query carrier `phi_Q(u, h) in R^{2R + 2}`."""
    if far_meta.far_rel_ranks <= 0 or far_rel_bias is None:
        return None
    if not far_meta.has_far:
        z0 = far_rel_bias.sum() * 0.0
        if far_rel_proj is not None:
            z0 = z0 + far_rel_proj.sum() * 0.0
        return z0.view(1, 1, 1).to(out_dtype)

    r_far = rel_states.index_select(0, far_meta.q_far_idx).float()
    h_q = int(r_far.shape[1])
    d_rel = int(r_far.shape[2])
    d_model = max(1, h_q * max(1, int(far_meta.hd)))
    bias_scale = float(d_model) ** -0.5
    proj_scale = float(d_model * max(1, d_rel)) ** -0.5
    bias_f = far_rel_bias.float() * bias_scale
    if far_rel_proj is not None:
        z = F.linear(r_far, far_rel_proj.squeeze(0).float()) * proj_scale + bias_f
    else:
        z = bias_f + (r_far[..., :1] * 0.0)
    inv_cap = 1.0 / float(cap)
    z = torch.tanh(z * inv_cap) * float(cap)
    z_even = z[..., 0::2]
    z_odd = z[..., 1::2]
    q_cos = z_even * far_meta.cos_u + z_odd * far_meta.sin_u
    q_sin = z_even * far_meta.sin_u - z_odd * far_meta.cos_u
    rot_q = torch.stack((q_cos, q_sin), dim=-1).flatten(-2)
    q_dc = -z_even.sum(dim=-1, keepdim=True) * float(far_meta.gamma)
    q_zero = torch.zeros_like(q_dc)
    return torch.cat((rot_q, q_dc, q_zero), dim=-1).to(out_dtype).contiguous()


def _load_fa3_iface(dev_idx: int):
    if dev_idx in _FA3_MOD_CACHE:
        return _FA3_MOD_CACHE[dev_idx]
    try:
        major, _ = torch.cuda.get_device_capability(dev_idx)
        if major != 9:
            _FA3_MOD_CACHE[dev_idx] = None
            return None
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        from kernels import get_kernel
        try:
            mod = get_kernel("kernels-community/flash-attn3", version=1)
        except Exception:
            if "HF_HOME" not in os.environ:
                for cand in (
                    "<root>/cache/huggingface",
                    "/root/.cache/huggingface",
                    "/tmp/huggingface",
                ):
                    if os.path.isdir(cand):
                        os.environ["HF_HOME"] = cand
                        break
            mod = get_kernel("kernels-community/flash-attn3", version=1)
        iface = getattr(mod, "flash_attn_interface", None)
        _FA3_MOD_CACHE[dev_idx] = iface
        return iface
    except Exception:
        _FA3_MOD_CACHE[dev_idx] = None
        return None


@torch.inference_mode(False)
def _far_ref_fwd_bwd_oracle(q_aug, k_aug, v_hd, out_near_sub, lse_near_sub, dout_sub, cu_far, sm_scale: float):
    """Exact FP32 varlen causal far-band + merged-LSE forward & backward oracle for backend self-verification."""
    qf = q_aug.detach().clone().float().requires_grad_(True)
    kf = k_aug.detach().clone().float().requires_grad_(True)
    vf = v_hd.detach().clone().float().requires_grad_(True)
    lse_n_f = lse_near_sub.detach().clone().float()
    out_n_f = out_near_sub.detach().clone().float()
    dout_f = dout_sub.detach().clone().float()
    H, KV = qf.shape[1], kf.shape[1]
    rep = H // KV
    cu_list = cu_far.tolist()
    outs, lses = [], []
    for i in range(len(cu_list) - 1):
        s0, s1 = int(cu_list[i]), int(cu_list[i + 1])
        F_d = s1 - s0
        qs = qf[s0:s1]
        ks = kf[s0:s1].repeat_interleave(rep, dim=1)
        vs = vf[s0:s1].repeat_interleave(rep, dim=1)
        sc = torch.einsum("qhd,khd->hqk", qs, ks) * float(sm_scale)
        idx = torch.arange(F_d, device=qf.device)
        sc = sc.masked_fill((idx[:, None] < idx[None, :]).unsqueeze(0), float("-inf"))
        lse_d = torch.logsumexp(sc, dim=-1).transpose(0, 1)
        p_d = torch.exp(sc - lse_d.transpose(0, 1).unsqueeze(-1))
        out_d = torch.einsum("hqk,khd->qhd", p_d, vs)
        outs.append(out_d)
        lses.append(lse_d)
    out_far = torch.cat(outs, dim=0)
    lse_far = torch.cat(lses, dim=0)
    lse_tot = torch.logaddexp(lse_n_f, lse_far)
    w_n = torch.exp(lse_n_f - lse_tot).unsqueeze(-1)
    w_f = torch.exp(lse_far - lse_tot).unsqueeze(-1)
    out_tot = out_n_f * w_n + out_far * w_f
    dq_ref, dk_ref, dv_ref = torch.autograd.grad(out_tot, (qf, kf, vf), grad_outputs=dout_f)
    return out_tot, lse_tot, dq_ref, dk_ref, dv_ref


def _pad_last(x: torch.Tensor, target_d: int) -> torch.Tensor:
    rem = target_d - x.shape[-1]
    if rem <= 0:
        return x.contiguous()
    return F.pad(x, (0, rem)).contiguous()


def _run_flash_candidate_fwd(kind: str, iface, q_pad, k_pad, v_pad, cu_far, max_far: int, sm_scale: float):
    if kind == "fa3":
        out_f, lse_f, _, _ = iface._flash_attn_forward(
            q_pad, k_pad, v_pad, None, None, None, None, cu_far, cu_far, None, None, None, max_far, max_far,
            None, None, None, None, None, None, None, None, None, float(sm_scale),
            causal=True, window_size_left=-1, window_size_right=0, attention_chunk=0, softcap=0.0,
            num_splits=1, pack_gqa=None, sm_margin=0,
        )
        return out_f, lse_f, None
    out_f, lse_f, rng_f, _, _ = torch.ops.aten._flash_attention_forward(
        q_pad, k_pad, v_pad, cu_far, cu_far, max_far, max_far,
        0.0, True, False, scale=float(sm_scale),
    )
    return out_f, lse_f, rng_f


def _run_flash_candidate_bwd(
    kind: str,
    iface,
    dout_pad,
    q_pad,
    k_pad,
    v_pad,
    out_tot_pad,
    lse_tot_nh,
    lse_head_major: bool,
    cu_far,
    max_far: int,
    sm_scale: float,
    rng_f,
):
    lse_arg = lse_tot_nh.transpose(0, 1).contiguous() if lse_head_major else lse_tot_nh.contiguous()
    if kind == "fa3":
        dq_pad = torch.empty_like(q_pad)
        dk_pad = torch.empty_like(k_pad)
        dv_pad = torch.empty_like(v_pad)
        iface._flash_attn_backward(
            dout_pad, q_pad, k_pad, v_pad, out_tot_pad, lse_arg,
            cu_far, cu_far, None, None, max_far, max_far,
            dq_pad, dk_pad, dv_pad, float(sm_scale), True, -1, 0, 0.0, False, 0,
        )
        return dq_pad, dk_pad, dv_pad
    unused = torch.empty(0, device=q_pad.device)
    dq_pad, dk_pad, dv_pad = torch.ops.aten._flash_attention_backward(
        dout_pad, q_pad, k_pad, v_pad, out_tot_pad, lse_arg,
        cu_far, cu_far, max_far, max_far,
        0.0, True, rng_f, unused, scale=float(sm_scale),
    )
    return dq_pad, dk_pad, dv_pad


@torch.inference_mode(False)
def get_far_flash_spec(device: torch.device, H: int, KV: int, hd: int, aug_dim: int):
    """Select and numerically verify (`fwd` + merged-`LSE` `bwd`) the fastest far-band Flash backend once per shape."""
    if device.type != "cuda" or os.environ.get("TRITON_INTERPRET") == "1":
        return ("ref", None, aug_dim, False)
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (int(dev_idx), int(H), int(KV), int(hd), int(aug_dim))
    cached = _FAR_BACKEND_CACHE.get(key)
    if cached is not None:
        return cached

    cand_dims = [d for d in (64, 80, 96, 128, 160, 192, 256) if d >= aug_dim]
    sm_scale = float(hd) ** -0.5
    total_q = 64  # deliberately != H so LSE head-major [H, total_q] vs token-major [total_q, H] is unambiguous
    g = torch.Generator(device=device).manual_seed(20261202)
    q_aug = torch.randn((total_q, H, aug_dim), device=device, dtype=torch.bfloat16, generator=g)
    k_aug = torch.randn((total_q, KV, aug_dim), device=device, dtype=torch.bfloat16, generator=g)
    v_hd = torch.randn((total_q, KV, hd), device=device, dtype=torch.bfloat16, generator=g)
    out_near_sub = torch.randn((total_q, H, hd), device=device, dtype=torch.bfloat16, generator=g)
    lse_near_sub = torch.randn((total_q, H), device=device, dtype=torch.float32, generator=g) * 1.5 + 2.0
    dout_sub = torch.randn((total_q, H, hd), device=device, dtype=torch.bfloat16, generator=g)
    cu_far = torch.tensor([0, 29, total_q], device=device, dtype=torch.int32)
    max_far = 35

    with torch.enable_grad():
        out_ref, lse_ref, dq_ref, dk_ref, dv_ref = _far_ref_fwd_bwd_oracle(
            q_aug, k_aug, v_hd, out_near_sub, lse_near_sub, dout_sub, cu_far, sm_scale
        )

    iface = _load_fa3_iface(dev_idx)
    backends = ([("fa3", iface)] if iface is not None else []) + [("aten", None)]
    for kind, mod_iface in backends:
        for hd_pad in cand_dims:
            try:
                q_pad = _pad_last(q_aug, hd_pad)
                k_pad = _pad_last(k_aug, hd_pad)
                v_pad = _pad_last(v_hd, hd_pad)
                out_f, lse_f, rng_f = _run_flash_candidate_fwd(
                    kind, mod_iface, q_pad, k_pad, v_pad, cu_far, max_far, sm_scale
                )
                if lse_f.shape == (H, total_q):
                    lse_hm = True
                    lse_f_nh = lse_f.transpose(0, 1).float()
                elif lse_f.shape == (total_q, H):
                    lse_hm = False
                    lse_f_nh = lse_f.float()
                else:
                    continue

                lse_tot_nh = torch.logaddexp(lse_near_sub, lse_f_nh)
                w_n = torch.exp(lse_near_sub - lse_tot_nh).unsqueeze(-1)
                w_f = torch.exp(lse_f_nh - lse_tot_nh).unsqueeze(-1)
                out_tot_hd = (out_near_sub.float() * w_n + out_f[..., :hd].float() * w_f).to(torch.bfloat16)

                dout_pad = _pad_last(dout_sub, hd_pad)
                out_tot_pad = _pad_last(out_tot_hd, hd_pad)
                dq_pad, dk_pad, dv_pad = _run_flash_candidate_bwd(
                    kind, mod_iface, dout_pad, q_pad, k_pad, v_pad, out_tot_pad, lse_tot_nh,
                    lse_hm, cu_far, max_far, sm_scale, rng_f,
                )
                err_out = float((out_tot_hd.float() - out_ref).abs().max().item())
                err_lse = float((lse_tot_nh - lse_ref).abs().max().item())
                err_dq = float((dq_pad[..., :aug_dim].float() - dq_ref).abs().max().item())
                err_dk = float((dk_pad[..., :aug_dim].float() - dk_ref).abs().max().item())
                err_dv = float((dv_pad[..., :hd].float() - dv_ref).abs().max().item())
                if err_out < 3e-2 and err_lse < 2e-2 and max(err_dq, err_dk, err_dv) < 8e-2:
                    spec = (kind, mod_iface, int(hd_pad), bool(lse_hm))
                    _FAR_BACKEND_CACHE[key] = spec
                    return spec
            except Exception:
                continue

    spec = ("ref", None, int(aug_dim), False)
    _FAR_BACKEND_CACHE[key] = spec
    return spec


def _far_exact_varlen_fwd(q_aug: torch.Tensor, k_aug: torch.Tensor, v_hd: torch.Tensor, cu_far: torch.Tensor, sm_scale: float):
    """Exact chunked FP32 varlen causal far-band forward (used under TRITON_INTERPRET=1 or non-Flash fallback)."""
    H, hd = q_aug.shape[1], v_hd.shape[2]
    KV = k_aug.shape[1]
    rep = H // KV
    total_far = q_aug.shape[0]
    out_far = torch.empty((total_far, H, hd), dtype=q_aug.dtype, device=q_aug.device)
    lse_far = torch.empty((total_far, H), dtype=torch.float32, device=q_aug.device)
    cu_list = cu_far.tolist()
    CHUNK_Q = 256
    for i in range(len(cu_list) - 1):
        s0, s1 = int(cu_list[i]), int(cu_list[i + 1])
        F_d = s1 - s0
        ks = k_aug[s0:s1].float().repeat_interleave(rep, dim=1)
        vs = v_hd[s0:s1].float().repeat_interleave(rep, dim=1)
        for u0 in range(0, F_d, CHUNK_Q):
            u1 = min(F_d, u0 + CHUNK_Q)
            qs = q_aug[s0 + u0:s0 + u1].float()
            ks_c = ks[:u1]
            vs_c = vs[:u1]
            sc = torch.einsum("qhd,khd->hqk", qs, ks_c) * float(sm_scale)
            u_idx = torch.arange(u0, u1, device=q_aug.device)
            v_idx = torch.arange(0, u1, device=q_aug.device)
            sc = sc.masked_fill((u_idx[:, None] < v_idx[None, :]).unsqueeze(0), float("-inf"))
            lse_c = torch.logsumexp(sc, dim=-1).transpose(0, 1)
            p_c = torch.exp(sc - lse_c.transpose(0, 1).unsqueeze(-1))
            out_c = torch.einsum("hqk,khd->qhd", p_c, vs_c)
            out_far[s0 + u0:s0 + u1] = out_c.to(q_aug.dtype)
            lse_far[s0 + u0:s0 + u1] = lse_c
    return out_far, lse_far


def _far_exact_varlen_bwd(
    dout_sub: torch.Tensor,
    q_aug: torch.Tensor,
    k_aug: torch.Tensor,
    v_hd: torch.Tensor,
    lse_tot_sub: torch.Tensor,
    delta_sub: torch.Tensor,
    cu_far: torch.Tensor,
    sm_scale: float,
):
    """Exact chunked FP32 varlen causal far-band backward given merged global `(lse_tot_sub, delta_sub)`."""
    H, aug_dim = q_aug.shape[1], q_aug.shape[2]
    KV, hd = k_aug.shape[1], v_hd.shape[2]
    rep = H // KV
    dq_aug = torch.zeros((q_aug.shape[0], H, aug_dim), dtype=torch.float32, device=q_aug.device)
    dk_aug = torch.zeros((k_aug.shape[0], KV, aug_dim), dtype=torch.float32, device=k_aug.device)
    dv_hd = torch.zeros((v_hd.shape[0], KV, hd), dtype=torch.float32, device=v_hd.device)
    cu_list = cu_far.tolist()
    CHUNK_Q = 256
    for i in range(len(cu_list) - 1):
        s0, s1 = int(cu_list[i]), int(cu_list[i + 1])
        F_d = s1 - s0
        ks = k_aug[s0:s1].float().repeat_interleave(rep, dim=1)
        vs = v_hd[s0:s1].float().repeat_interleave(rep, dim=1)
        dk_d = torch.zeros((F_d, H, aug_dim), dtype=torch.float32, device=k_aug.device)
        dv_d = torch.zeros((F_d, H, hd), dtype=torch.float32, device=v_hd.device)
        for u0 in range(0, F_d, CHUNK_Q):
            u1 = min(F_d, u0 + CHUNK_Q)
            qs = q_aug[s0 + u0:s0 + u1].float()
            dos = dout_sub[s0 + u0:s0 + u1].float()
            lse_c = lse_tot_sub[s0 + u0:s0 + u1].transpose(0, 1).unsqueeze(-1)
            del_c = delta_sub[s0 + u0:s0 + u1].transpose(0, 1).unsqueeze(-1)
            ks_c = ks[:u1]
            vs_c = vs[:u1]
            sc = torch.einsum("qhd,khd->hqk", qs, ks_c) * float(sm_scale)
            u_idx = torch.arange(u0, u1, device=q_aug.device)
            v_idx = torch.arange(0, u1, device=q_aug.device)
            valid = (u_idx[:, None] >= v_idx[None, :]).unsqueeze(0)
            p = torch.where(valid, torch.exp(sc - lse_c), 0.0)
            dp = torch.einsum("qhd,khd->hqk", dos, vs_c)
            ds = p * (dp - del_c)
            dq_aug[s0 + u0:s0 + u1] = torch.einsum("hqk,khd->qhd", ds, ks_c) * float(sm_scale)
            dk_d[:u1] += torch.einsum("hqk,qhd->khd", ds, qs) * float(sm_scale)
            dv_d[:u1] += torch.einsum("hqk,qhd->khd", p, dos)
        dk_aug[s0:s1] = dk_d.view(F_d, KV, rep, aug_dim).sum(dim=2)
        dv_hd[s0:s1] = dv_d.view(F_d, KV, rep, hd).sum(dim=2)
    return dq_aug.to(q_aug.dtype), dk_aug.to(k_aug.dtype), dv_hd.to(v_hd.dtype)


class SplitBandFullAttnFn(torch.autograd.Function):
    """Exact Split-Band Full-32K Attention (`Near` Triton SWA+RelLag+Sinks + `Far` FA3/FA2 + `FarBand-RelLag`)."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        rel_states: torch.Tensor,
        rel_proj_w: torch.Tensor,
        sinks: torch.Tensor,
        phi_q: Optional[torch.Tensor],
        doc_start: torch.Tensor,
        doc_end: torch.Tensor,
        sl_bounds,
        far_meta: FarBandMeta,
        split_w: int,
        rel_ext: int,
    ):
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        r = rel_states.to(q.dtype).contiguous()
        P = rel_proj_w.float().contiguous()
        sinks_f = sinks.float().contiguous()
        N, H, HD = q.shape
        KV, DR = k.shape[1], r.shape[-1]
        sm_scale = HD ** -0.5

        BM, BN, NW, NST = InklingAttnFused.FWD_TILE
        if sl_bounds is not None:
            kv_lo, bwd_bounds = sl_bounds
        else:
            kv_lo, _ = _block_bounds(doc_start, doc_end, N, True, split_w, BM, BN)
            bwd_bounds = None

        out_near = torch.empty_like(q)
        lse_near = torch.empty((N, H), dtype=torch.float32, device=q.device)
        _fwd_kernel[(triton.cdiv(N, BM), H)](
            q, k, v, r, P, sinks_f, doc_start, kv_lo, out_near, lse_near,
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
            N, sm_scale,
            GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=split_w, IS_SLIDING=True, BM=BM, BN=BN,
            LAGW=triton.next_power_of_2(BM + BN), num_warps=NW, num_stages=NST,
        )

        if not far_meta.has_far:
            empty_rng = torch.empty(0, dtype=torch.uint8, device=q.device)
            phi_save = phi_q if phi_q is not None else empty_rng
            if not torch.is_inference_mode_enabled():
                ctx.save_for_backward(q, k, v, r, P, sinks_f, phi_save, out_near, lse_near, doc_start, doc_end, empty_rng)
            ctx.has_far = False
            ctx.has_phi = phi_q is not None
            ctx.cfg = (split_w, rel_ext, rel_states.dtype, rel_proj_w.dtype, sinks.dtype)
            ctx.bwd_bounds = bwd_bounds
            ctx.far_meta = far_meta
            ctx.spec = None
            return out_near

        q_sub = q.index_select(0, far_meta.q_far_idx)
        k_sub = k.index_select(0, far_meta.kv_far_idx)
        v_sub = v.index_select(0, far_meta.kv_far_idx)
        if phi_q is not None and far_meta.phi_k is not None:
            phi_q_c = phi_q.to(q.dtype).contiguous()
            phi_k_c = far_meta.phi_k.to(k.dtype)
            q_aug = torch.cat((q_sub, phi_q_c), dim=-1)
            k_aug = torch.cat((k_sub, phi_k_c), dim=-1)
        else:
            phi_q_c = None
            q_aug = q_sub
            k_aug = k_sub

        aug_dim = q_aug.shape[-1]
        kind, mod_iface, hd_pad, lse_hm = get_far_flash_spec(q.device, H, KV, HD, aug_dim)
        if kind == "ref":
            out_far_hd, lse_far_nh = _far_exact_varlen_fwd(q_aug, k_aug, v_sub, far_meta.cu_far, sm_scale)
            rng_save = torch.empty(0, dtype=torch.uint8, device=q.device)
        else:
            q_pad = _pad_last(q_aug, hd_pad)
            k_pad = _pad_last(k_aug, hd_pad)
            v_pad = _pad_last(v_sub, hd_pad)
            out_f, lse_f, rng_f = _run_flash_candidate_fwd(
                kind, mod_iface, q_pad, k_pad, v_pad, far_meta.cu_far, far_meta.max_far, sm_scale
            )
            lse_far_nh = lse_f.transpose(0, 1).float() if lse_hm else lse_f.float()
            out_far_hd = out_f[..., :HD]
            rng_save = rng_f if rng_f is not None else torch.empty(0, dtype=torch.uint8, device=q.device)

        lse_n_sub = lse_near.index_select(0, far_meta.q_far_idx)
        out_n_sub = out_near.index_select(0, far_meta.q_far_idx)
        lse_tot_sub = torch.logaddexp(lse_n_sub, lse_far_nh)
        w_n = torch.exp(lse_n_sub - lse_tot_sub).unsqueeze(-1)
        w_f = torch.exp(lse_far_nh - lse_tot_sub).unsqueeze(-1)
        out_tot_sub = (out_n_sub.float() * w_n + out_far_hd.float() * w_f).to(q.dtype)

        out_total = out_near.clone()
        lse_total = lse_near.clone()
        out_total.index_copy_(0, far_meta.q_far_idx, out_tot_sub)
        lse_total.index_copy_(0, far_meta.q_far_idx, lse_tot_sub)

        phi_save = phi_q_c if phi_q_c is not None else torch.empty(0, dtype=torch.uint8, device=q.device)
        if not torch.is_inference_mode_enabled():
            ctx.save_for_backward(q, k, v, r, P, sinks_f, phi_save, out_total, lse_total, doc_start, doc_end, rng_save)
        ctx.has_far = True
        ctx.has_phi = phi_q_c is not None
        ctx.cfg = (split_w, rel_ext, rel_states.dtype, rel_proj_w.dtype, sinks.dtype)
        ctx.bwd_bounds = bwd_bounds
        ctx.far_meta = far_meta
        ctx.spec = (kind, mod_iface, hd_pad, lse_hm, aug_dim)
        return out_total

    @staticmethod
    def backward(ctx, dout):
        q, k, v, r, P, sinks_f, phi_save, out_total, lse_total, doc_start, doc_end, rng_save = ctx.saved_tensors
        split_w, rel_ext, r_dtype, p_dtype, s_dtype = ctx.cfg
        N, H, HD = q.shape
        KV, DR = k.shape[1], r.shape[-1]
        sm_scale = HD ** -0.5

        BM, BN, NW, NST = InklingAttnFused.BWD_TILE
        if ctx.bwd_bounds is not None:
            kv_lo, q_hi = ctx.bwd_bounds
        else:
            kv_lo, q_hi = _block_bounds(doc_start, doc_end, N, True, split_w, BM, BN)

        NS = InklingAttnFused.N_SLOTS
        LAGW = triton.next_power_of_2(BM + BN)
        do = dout.to(q.dtype).contiguous()
        delta = (do.float() * out_total.float()).sum(-1).contiguous()
        dsinks = -torch.exp(sinks_f - lse_total) * delta

        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        dr = torch.empty_like(r)
        dps = torch.zeros((NS, rel_ext, DR), dtype=torch.float32, device=q.device)
        common = dict(
            GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=split_w, IS_SLIDING=True,
            BM=BM, BN=BN, LAGW=LAGW, num_warps=NW, num_stages=NST,
        )
        _bwd_dq_kernel[(triton.cdiv(N, BM), H)](
            q, k, v, r, P, do, lse_total, delta, doc_start, kv_lo, dq, dr, dps,
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse_total.stride(0),
            N, sm_scale, NS, **common,
        )
        _bwd_dkv_kernel[(triton.cdiv(N, BN), KV)](
            q, k, v, r, P, do, lse_total, delta, doc_end, q_hi, dk, dv,
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse_total.stride(0),
            N, sm_scale, **common,
        )
        dP = dps.sum(0).to(p_dtype)

        if not ctx.has_far:
            d_phi_q = torch.zeros_like(phi_save) if ctx.has_phi else None
            return dq, dk, dv, dr.to(r_dtype), dP, dsinks.to(s_dtype), d_phi_q, None, None, None, None, None, None

        far_meta = ctx.far_meta
        kind, mod_iface, hd_pad, lse_hm, aug_dim = ctx.spec
        q_sub = q.index_select(0, far_meta.q_far_idx)
        k_sub = k.index_select(0, far_meta.kv_far_idx)
        v_sub = v.index_select(0, far_meta.kv_far_idx)
        if ctx.has_phi:
            q_aug = torch.cat((q_sub, phi_save), dim=-1)
            k_aug = torch.cat((k_sub, far_meta.phi_k.to(k.dtype)), dim=-1)
        else:
            q_aug = q_sub
            k_aug = k_sub

        dout_sub = do.index_select(0, far_meta.q_far_idx)
        out_sub = out_total.index_select(0, far_meta.q_far_idx)
        lse_sub = lse_total.index_select(0, far_meta.q_far_idx)

        if kind == "ref":
            delta_sub = delta.index_select(0, far_meta.q_far_idx)
            dq_aug, dk_aug, dv_far = _far_exact_varlen_bwd(
                dout_sub, q_aug, k_aug, v_sub, lse_sub, delta_sub, far_meta.cu_far, sm_scale
            )
        else:
            q_pad = _pad_last(q_aug, hd_pad)
            k_pad = _pad_last(k_aug, hd_pad)
            v_pad = _pad_last(v_sub, hd_pad)
            dout_pad = _pad_last(dout_sub, hd_pad)
            out_pad = _pad_last(out_sub, hd_pad)
            rng_arg = rng_save if rng_save.numel() > 0 else None
            dq_pad, dk_pad, dv_pad = _run_flash_candidate_bwd(
                kind, mod_iface, dout_pad, q_pad, k_pad, v_pad, out_pad, lse_sub,
                lse_hm, far_meta.cu_far, far_meta.max_far, sm_scale, rng_arg,
            )
            dq_aug = dq_pad[..., :aug_dim]
            dk_aug = dk_pad[..., :aug_dim]
            dv_far = dv_pad[..., :HD]

        dq.index_add_(0, far_meta.q_far_idx, dq_aug[..., :HD].to(q.dtype))
        dk.index_add_(0, far_meta.kv_far_idx, dk_aug[..., :HD].to(k.dtype))
        dv.index_add_(0, far_meta.kv_far_idx, dv_far.to(v.dtype))
        d_phi_q = dq_aug[..., HD:aug_dim].to(phi_save.dtype).contiguous() if ctx.has_phi else None
        return dq, dk, dv, dr.to(r_dtype), dP, dsinks.to(s_dtype), d_phi_q, None, None, None, None, None, None


def split_band_full_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_states: torch.Tensor,
    rel_proj_w: torch.Tensor,
    sinks: torch.Tensor,
    far_rel_proj: Optional[torch.Tensor],
    far_rel_bias: Optional[torch.Tensor],
    far_rel_cap: float,
    doc_start: torch.Tensor,
    doc_end: torch.Tensor,
    sl_bounds,
    far_meta: FarBandMeta,
    split_w: int,
    rel_ext: int,
) -> torch.Tensor:
    phi_q = build_far_phi_q(rel_states, far_rel_proj, far_rel_bias, far_meta, far_rel_cap, q.dtype)
    return SplitBandFullAttnFn.apply(
        q, k, v, rel_states, rel_proj_w, sinks, phi_q,
        doc_start, doc_end, sl_bounds, far_meta, int(split_w), int(rel_ext),
    )


def split_band_attn_ref(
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
    max_ctx: int = 32768,
    far_rel_ranks: int = 0,
    far_rel_proj: Optional[torch.Tensor] = None,
    far_rel_bias: Optional[torch.Tensor] = None,
    far_rel_cap: float = 8.0,
) -> torch.Tensor:
    """Standalone single-softmax FP32 PyTorch reference for `Inkling 2 Mini` + `FarBand-RelLag`."""
    N, H, hd = q.shape
    if N == 0:
        return q.new_empty((0, H, hd))
    KV = k.shape[1]
    rep = H // KV
    scale = hd ** -0.5
    rel_logits_all = F.linear(rel_states.float(), rel_proj_w.float())
    qs_all = q.float()
    ks_all = k.float().repeat_interleave(rep, dim=1)
    vs_all = v.float().repeat_interleave(rep, dim=1)

    R = int(far_rel_ranks)
    use_far = (not is_sliding) and R > 0 and far_rel_bias is not None
    if use_far:
        split_w = max(int(window), int(rel_ext))
        rf = rel_states.float()
        d_rel = int(rf.shape[-1])
        d_model = max(1, int(H) * max(1, int(hd)))
        bias_scale = float(d_model) ** -0.5
        proj_scale = float(d_model * max(1, d_rel)) ** -0.5
        bias_f = far_rel_bias.float() * bias_scale
        if far_rel_proj is not None:
            z_all = F.linear(rf, far_rel_proj.squeeze(0).float()) * proj_scale + bias_f
        else:
            z_all = bias_f + (rf[..., :1] * 0.0)
        z_all = torch.tanh(z_all * (1.0 / float(far_rel_cap))) * float(far_rel_cap)
        omegas = compute_far_omegas(split_w, max_ctx, R, q.device)
        inv_sqrt_r = 1.0 / math.sqrt(float(R))
    else:
        split_w = 0
        z_all = None
        omegas = None
        inv_sqrt_r = 0.0

    cu_list = cu_seqlens.tolist()
    outs = []
    any_far = False
    for d_i in range(len(cu_list) - 1):
        s, e = int(cu_list[d_i]), int(cu_list[d_i + 1])
        L = e - s
        if L <= 0:
            continue
        qs = qs_all[s:e]
        ks = ks_all[s:e]
        vs = vs_all[s:e]
        scores = torch.einsum("qhd,khd->hqk", qs, ks) * scale
        idx = torch.arange(L, device=q.device, dtype=torch.int64)
        dist = idx[:, None] - idx[None, :]
        rl = rel_logits_all[s:e].permute(1, 0, 2)
        gather_idx = dist.clamp(0, rel_ext - 1).unsqueeze(0).expand(H, L, L)
        pos_bias = rl.gather(-1, gather_idx).masked_fill((dist < 0) | (dist >= rel_ext), 0.0)
        scores = scores + pos_bias

        if use_far and L > split_w:
            any_far = True
            zd = z_all[s:e]
            z_even = zd[..., 0::2].permute(1, 0, 2)
            z_odd = zd[..., 1::2].permute(1, 0, 2)
            delta = (dist - split_w).clamp(min=0).float()
            ang = delta[..., None] * omegas[None, None, :]
            far_bias = (
                torch.einsum("hqr,qkr->hqk", z_even, torch.cos(ang) - 1.0)
                + torch.einsum("hqr,qkr->hqk", z_odd, torch.sin(ang))
            ) * inv_sqrt_r
            scores = scores + far_bias.masked_fill((dist < split_w).unsqueeze(0), 0.0)

        invalid = dist < 0
        if is_sliding:
            invalid = invalid | (dist >= window)
        scores = scores.masked_fill(invalid.unsqueeze(0), float("-inf"))
        s_col = sinks[s:e].float().transpose(0, 1).unsqueeze(-1)
        probs = F.softmax(torch.cat([scores, s_col], dim=-1), dim=-1)[..., :-1]
        outs.append(torch.einsum("hqk,khd->qhd", probs, vs))

    out = torch.cat(outs, dim=0)
    if use_far and not any_far:
        out = out + (z_all.sum() * 0.0)
    return out.to(q.dtype)
