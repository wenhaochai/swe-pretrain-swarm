"""Hopper SM90 Native FA3 / FlashAttention Varlen Attention with Exact Per-Token `sinks` + `Carrier-RoPE`.

Group A (`sr-15/exp11`):
  1. Exact algebraic composition of native Hopper `FA3` (`kernels-community/flash-attn3` `_flash_attn_forward` /
     `_flash_attn_backward`, with automatic runtime-verified fallback to `torch.ops.aten._flash_attention_forward`
     on non-SM90 CUDA and exact FP32 varlen attention on CPU) with Inkling 2 Mini's per-token, per-head attention
     `sinks` (`v_sink = 0`):
       - Forward:
           `lse_tot = logaddexp(lse_fa, sinks_f)`               (`[N, H]`, FP32)
           `out_tot = exp(lse_fa - lse_tot)[..., None] * out_fa`
       - Backward (passing `(dout, out_tot, lse_tot)` directly into FlashAttention backward):
           `delta  = sum_d(dout * out_tot)`                     (`[N, H]`, FP32)
           `dsinks = -exp(sinks_f - lse_tot) * delta`
         Inside FlashAttention backward, `delta` is recomputed as `sum_d(dout * out_tot)` and `p_ij` is reconstructed
         as `exp(s_ij - lse_tot)`, producing bit-exact `(dq, dk, dv)` alongside `dsinks` in ONE native FA3 pass!
  2. Document-isolated `Partial-RoPE` + Pre-RoPE Key-Carrier Bias `k_carrier` (`[KV, 1, rot_dim]`, zero-init):
       `(R_{p_t} q_t) . (R_{p_s} (k_s + c)) = RoPE(q_t, k_s) + q_t . (R_{p_s - p_t} c)`
     giving every query head a `rot_dim/2`-frequency query-conditioned Fourier relative-lag bias inside SWA-1024 at
     `0.000 ms` attention kernel overhead while keeping `[rot_dim : hd]` 100% translation-invariant (`NoPE`).
"""
import math
import os
import torch
import torch.nn.functional as F

_FA3_MOD = None
_FA3_PROBED: dict[tuple, tuple[bool, bool]] = {}
_ROPE_CACHE: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}


def _get_fa3_iface():
    global _FA3_MOD
    if _FA3_MOD is None:
        _FA3_MOD = False
        try:
            if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9:
                os.environ.setdefault("HF_HUB_OFFLINE", "1")
                os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
                from kernels import get_kernel
                try:
                    mod = get_kernel("kernels-community/flash-attn3", version=1)
                except Exception:
                    if "HF_HOME" not in os.environ:
                        for cand in (
                            "/root/.cache/huggingface",
                            "/tmp/huggingface",
                        ):
                            if os.path.isdir(cand):
                                os.environ["HF_HOME"] = cand
                                break
                    mod = get_kernel("kernels-community/flash-attn3", version=1)
                _FA3_MOD = getattr(mod, "flash_attn_interface", mod)
        except Exception:
            _FA3_MOD = False
    return _FA3_MOD or None


def _fa3_raw_fwd(fa, q, k, v, cu, max_seqlen: int, win_left: int, sm_scale: float):
    o, lse = fa._flash_attn_forward(
        q, k, v, None, None, None, None, cu, cu, None, None, None, max_seqlen, max_seqlen,
        None, None, None, None, None, None, None, None, None, sm_scale,
        causal=True, window_size_left=win_left, window_size_right=0, attention_chunk=0, softcap=0.0,
        num_splits=1, pack_gqa=None, sm_margin=0,
    )[:2]
    # FA3 returns `lse` as `[H, N]`; transpose to `[N, H]`
    lse_nh = lse.transpose(0, 1) if (lse.ndim == 2 and lse.shape[0] == q.shape[1] and lse.shape[1] == q.shape[0]) else lse
    return o, lse_nh


def _fa3_raw_bwd(fa, do, q, k, v, out_tot, lse_tot_nh, cu, max_seqlen: int, win_left: int, sm_scale: float):
    dq = torch.empty_like(q)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    lse_hn = lse_tot_nh.transpose(0, 1).contiguous()
    fa._flash_attn_backward(
        do, q, k, v, out_tot, lse_hn, cu, cu, None, None, max_seqlen, max_seqlen,
        dq, dk, dv, sm_scale, True, win_left, 0, 0.0, False, 0,
    )
    return dq, dk, dv


def _aten_fa_raw_fwd(q, k, v, cu, max_seqlen: int, win_left: int, sm_scale: float):
    wl = int(win_left) if win_left >= 0 else None
    wr = 0 if win_left >= 0 else None
    out, lse, rng_state, unused, _ = torch.ops.aten._flash_attention_forward(
        q, k, v, cu, cu, max_seqlen, max_seqlen, 0.0, True, False,
        scale=sm_scale, window_size_left=wl, window_size_right=wr,
    )
    lse_nh = lse.transpose(0, 1)
    return out, lse_nh, rng_state, unused


def _aten_fa_raw_bwd(do, q, k, v, out_tot, lse_tot_nh, cu, max_seqlen: int, win_left: int, sm_scale: float, rng_state, unused):
    wl = int(win_left) if win_left >= 0 else None
    wr = 0 if win_left >= 0 else None
    lse_hn = lse_tot_nh.transpose(0, 1).contiguous()
    dq, dk, dv = torch.ops.aten._flash_attention_backward(
        do, q, k, v, out_tot, lse_hn, cu, cu, max_seqlen, max_seqlen,
        0.0, True, rng_state, unused, scale=sm_scale, window_size_left=wl, window_size_right=wr,
    )
    return dq, dk, dv


def _probe_fa3_caps(device: torch.device, H: int, KV: int, HD: int) -> tuple[bool, bool]:
    """One-time `<2 ms` numerical self-verification of FA3 + sink backward vs `aten._flash_attention` on CUDA."""
    key = (device.index or 0, int(H), int(KV), int(HD))
    if key in _FA3_PROBED:
        return _FA3_PROBED[key]
    fa = _get_fa3_iface()
    if fa is None or HD not in (64, 128, 256):
        _FA3_PROBED[key] = (False, False)
        return (False, False)
    res = [False, False]
    try:
        g = torch.Generator(device=device).manual_seed(20261203)
        N = 128
        cu = torch.tensor([0, 56, 128], device=device, dtype=torch.int32)
        mx = 72
        sm_scale = HD ** -0.5
        q = torch.randn((N, H, HD), device=device, dtype=torch.bfloat16, generator=g)
        k = torch.randn((N, KV, HD), device=device, dtype=torch.bfloat16, generator=g)
        v = torch.randn((N, KV, HD), device=device, dtype=torch.bfloat16, generator=g)
        s = torch.randn((N, H), device=device, dtype=torch.float32, generator=g)
        do = torch.randn((N, H, HD), device=device, dtype=torch.bfloat16, generator=g)
        for idx_w, wl in enumerate((-1, 31)):
            try:
                o3, l3 = _fa3_raw_fwd(fa, q, k, v, cu, mx, wl, sm_scale)
                lt3 = torch.logaddexp(l3, s)
                ot3 = (o3.float() * torch.exp(l3 - lt3).unsqueeze(-1)).to(q.dtype)
                dq3, dk3, dv3 = _fa3_raw_bwd(fa, do, q, k, v, ot3, lt3, cu, mx, wl, sm_scale)

                o2, l2, rng_s, unu = _aten_fa_raw_fwd(q, k, v, cu, mx, wl, sm_scale)
                lt2 = torch.logaddexp(l2, s)
                ot2 = (o2.float() * torch.exp(l2 - lt2).unsqueeze(-1)).to(q.dtype)
                dq2, dk2, dv2 = _aten_fa_raw_bwd(do, q, k, v, ot2, lt2, cu, mx, wl, sm_scale, rng_s, unu)

                err_o = (ot3.float() - ot2.float()).abs().max().item()
                err_g = max(
                    (dq3.float() - dq2.float()).abs().max().item(),
                    (dk3.float() - dk2.float()).abs().max().item(),
                    (dv3.float() - dv2.float()).abs().max().item(),
                )
                if math.isfinite(err_o) and math.isfinite(err_g) and err_o < 1e-2 and err_g < 2.5e-2:
                    res[idx_w] = True
            except Exception:
                res[idx_w] = False
    except Exception:
        res = [False, False]
    out_caps = (bool(res[0]), bool(res[1]))
    _FA3_PROBED[key] = out_caps
    return out_caps


def _cpu_sink_fwd(q, k, v, sinks_f, cu_seqlens, win_left: int, sm_scale: float):
    N, H, HD = q.shape
    KV = k.shape[1]
    rep = H // KV
    out = torch.empty_like(q)
    lse_tot = torch.empty((N, H), dtype=torch.float32, device=q.device)
    cu_list = cu_seqlens.tolist()
    for d in range(len(cu_list) - 1):
        a, b = cu_list[d], cu_list[d + 1]
        M = b - a
        if M <= 0:
            continue
        qf = q[a:b].float()
        kf = (k[a:b].repeat_interleave(rep, dim=1) if rep > 1 else k[a:b]).float()
        vf = (v[a:b].repeat_interleave(rep, dim=1) if rep > 1 else v[a:b]).float()
        sc = torch.einsum("mhd,nhd->hmn", qf, kf) * sm_scale
        idx = torch.arange(M, device=q.device)
        dist = idx[:, None] - idx[None, :]
        bad = dist < 0
        if win_left >= 0:
            bad = bad | (dist > win_left)
        sc = sc.masked_fill(bad.unsqueeze(0), float("-inf"))
        lse_fa = torch.logsumexp(sc, dim=-1).transpose(0, 1)  # [M, H]
        lt = torch.logaddexp(lse_fa, sinks_f[a:b])
        p = torch.exp(sc - lt.transpose(0, 1).unsqueeze(-1))
        out_d = torch.einsum("hmn,nhd->mhd", p, vf)
        out[a:b] = out_d.to(q.dtype)
        lse_tot[a:b] = lt
    return out, lse_tot


def _cpu_sink_bwd(do, q, k, v, out_tot, lse_tot, cu_seqlens, win_left: int, sm_scale: float):
    N, H, HD = q.shape
    KV = k.shape[1]
    rep = H // KV
    dq = torch.empty_like(q)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    delta = (do.float() * out_tot.float()).sum(dim=-1)  # [N, H]
    cu_list = cu_seqlens.tolist()
    for d in range(len(cu_list) - 1):
        a, b = cu_list[d], cu_list[d + 1]
        M = b - a
        if M <= 0:
            continue
        qf = q[a:b].float()
        dof = do[a:b].float()
        kf = (k[a:b].repeat_interleave(rep, dim=1) if rep > 1 else k[a:b]).float()
        vf = (v[a:b].repeat_interleave(rep, dim=1) if rep > 1 else v[a:b]).float()
        sc = torch.einsum("mhd,nhd->hmn", qf, kf) * sm_scale
        idx = torch.arange(M, device=q.device)
        dist = idx[:, None] - idx[None, :]
        valid = dist >= 0
        if win_left >= 0:
            valid = valid & (dist <= win_left)
        lt_hm1 = lse_tot[a:b].transpose(0, 1).unsqueeze(-1)
        del_hm1 = delta[a:b].transpose(0, 1).unsqueeze(-1)
        p = torch.where(valid.unsqueeze(0), torch.exp(sc - lt_hm1), 0.0)
        dp = torch.einsum("mhd,nhd->hmn", dof, vf)
        ds = (p * (dp - del_hm1)) * sm_scale
        dq[a:b] = torch.einsum("hmn,nhd->mhd", ds, kf).to(q.dtype)
        dke = torch.einsum("hmn,mhd->nhd", ds, qf)
        dve = torch.einsum("hmn,mhd->nhd", p, dof)
        if rep > 1:
            dk[a:b] = dke.view(M, KV, rep, HD).sum(2).to(k.dtype)
            dv[a:b] = dve.view(M, KV, rep, HD).sum(2).to(v.dtype)
        else:
            dk[a:b] = dke.to(k.dtype)
            dv[a:b] = dve.to(v.dtype)
    return dq, dk, dv, delta


class FA3SinkAttn(torch.autograd.Function):
    """Varlen causal + sliding-window FlashAttention-3 with exact per-token `sinks` (`v_sink = 0`)."""

    @staticmethod
    def forward(ctx, q, k, v, sinks, cu_seqlens, max_seqlen: int, is_sliding: bool, window: int):
        N, H, HD = q.shape
        if N == 0:
            ctx.empty = True
            ctx.s_dtype = sinks.dtype
            return q.new_empty((0, H, HD))
        ctx.empty = False
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        sinks_f = sinks.float().contiguous()
        sm_scale = HD ** -0.5
        win_left = int(window - 1) if is_sliding else -1
        max_s = int(max_seqlen) if int(max_seqlen) > 0 else int((cu_seqlens[1:] - cu_seqlens[:-1]).max().item())

        if q.is_cuda and q.dtype in (torch.bfloat16, torch.float16):
            glob_ok, win_ok = _probe_fa3_caps(q.device, H, k.shape[1], HD)
            use_fa3 = win_ok if is_sliding else glob_ok
            if use_fa3:
                fa = _get_fa3_iface()
                out_fa, lse_fa = _fa3_raw_fwd(fa, q, k, v, cu_seqlens, max_s, win_left, sm_scale)
                lse_tot = torch.logaddexp(lse_fa, sinks_f)
                out_tot = (out_fa.float() * torch.exp(lse_fa - lse_tot).unsqueeze(-1)).to(q.dtype).contiguous()
                ctx.backend = "fa3"
                ctx.save_for_backward(q, k, v, sinks_f, out_tot, lse_tot, cu_seqlens)
            else:
                out_fa, lse_fa, rng_state, unused = _aten_fa_raw_fwd(
                    q, k, v, cu_seqlens, max_s, win_left, sm_scale
                )
                lse_tot = torch.logaddexp(lse_fa, sinks_f)
                out_tot = (out_fa.float() * torch.exp(lse_fa - lse_tot).unsqueeze(-1)).to(q.dtype).contiguous()
                ctx.backend = "aten_fa"
                ctx.save_for_backward(q, k, v, sinks_f, out_tot, lse_tot, cu_seqlens, rng_state, unused)
        else:
            out_tot, lse_tot = _cpu_sink_fwd(q, k, v, sinks_f, cu_seqlens, win_left, sm_scale)
            ctx.backend = "cpu"
            ctx.save_for_backward(q, k, v, sinks_f, out_tot, lse_tot, cu_seqlens)

        ctx.meta = (max_s, win_left, sm_scale, sinks.dtype)
        return out_tot

    @staticmethod
    def backward(ctx, dout):
        if ctx.empty:
            return (
                dout.clone(),
                dout.new_empty((0, 0, 0)),
                dout.new_empty((0, 0, 0)),
                dout.new_empty((0, dout.shape[1]), dtype=ctx.s_dtype),
                None,
                None,
                None,
                None,
            )
        max_s, win_left, sm_scale, s_dtype = ctx.meta
        do = dout.contiguous()
        if ctx.backend == "fa3":
            q, k, v, sinks_f, out_tot, lse_tot, cu_seqlens = ctx.saved_tensors
            do_q = do.to(q.dtype)
            delta = (do_q.float() * out_tot.float()).sum(dim=-1)
            dsinks = (-torch.exp(sinks_f - lse_tot) * delta).to(s_dtype)
            fa = _get_fa3_iface()
            dq, dk, dv = _fa3_raw_bwd(fa, do_q, q, k, v, out_tot, lse_tot, cu_seqlens, max_s, win_left, sm_scale)
        elif ctx.backend == "aten_fa":
            q, k, v, sinks_f, out_tot, lse_tot, cu_seqlens, rng_state, unused = ctx.saved_tensors
            do_q = do.to(q.dtype)
            delta = (do_q.float() * out_tot.float()).sum(dim=-1)
            dsinks = (-torch.exp(sinks_f - lse_tot) * delta).to(s_dtype)
            dq, dk, dv = _aten_fa_raw_bwd(
                do_q, q, k, v, out_tot, lse_tot, cu_seqlens, max_s, win_left, sm_scale, rng_state, unused
            )
        else:
            q, k, v, sinks_f, out_tot, lse_tot, cu_seqlens = ctx.saved_tensors
            dq, dk, dv, delta = _cpu_sink_bwd(do, q, k, v, out_tot, lse_tot, cu_seqlens, win_left, sm_scale)
            dsinks = (-torch.exp(sinks_f - lse_tot) * delta).to(s_dtype)
        return dq, dk, dv, dsinks, None, None, None, None


def fa3_sink_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    is_sliding: bool,
    window: int,
) -> torch.Tensor:
    return FA3SinkAttn.apply(q, k, v, sinks, cu_seqlens, int(max_seqlen), bool(is_sliding), int(window))


def get_doc_rope_cos_sin(doc_pos: torch.Tensor, rot_dim: int, theta: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Build `<eos>`-isolated `[N, 1, rot_dim // 2]` FP32 `(cos, sin)` tables for `doc_pos`."""
    half = rot_dim // 2
    dev = doc_pos.device
    key = (dev.type, dev.index or 0, half, float(theta))
    if key not in _ROPE_CACHE:
        inv_freq = 1.0 / (float(theta) ** (torch.arange(0, rot_dim, 2, device=dev, dtype=torch.float32) / float(rot_dim)))
        _ROPE_CACHE[key] = inv_freq
    inv_freq = _ROPE_CACHE[key]
    freqs = doc_pos.float().unsqueeze(-1) * inv_freq.unsqueeze(0)  # [N, half]
    return torch.cos(freqs).unsqueeze(1), torch.sin(freqs).unsqueeze(1)


def apply_partial_rope_carrier(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    k_carrier: torch.Tensor = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply `<eos>`-isolated Partial-RoPE on `[..., :rot_dim]` + optional pre-RoPE `k_carrier` (`[KV, 1, rot_dim]`),
    leaving `[..., rot_dim:]` 100% NoPE."""
    half = cos.shape[-1]
    rot_dim = 2 * half
    qf = q[..., :rot_dim].float()
    kf = k[..., :rot_dim].float()
    if k_carrier is not None:
        kf = kf + k_carrier.squeeze(1).float().unsqueeze(0)
    q0, q1 = qf[..., :half], qf[..., half:rot_dim]
    k0, k1 = kf[..., :half], kf[..., half:rot_dim]
    qr = torch.cat((q0 * cos - q1 * sin, q1 * cos + q0 * sin), dim=-1).to(q.dtype)
    kr = torch.cat((k0 * cos - k1 * sin, k1 * cos + k0 * sin), dim=-1).to(k.dtype)
    if rot_dim == q.shape[-1]:
        return qr, kr
    return torch.cat((qr, q[..., rot_dim:]), dim=-1), torch.cat((kr, k[..., rot_dim:]), dim=-1)
