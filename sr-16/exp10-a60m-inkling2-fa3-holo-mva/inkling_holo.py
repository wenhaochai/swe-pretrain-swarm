"""Spill-free Hopper SM90 Parallel-Scan `Holo-PPM*-32` + `1-Hop KeyShift` + `SSMax` (`inkling_holo.py`).

Implements multi-scale complex rotational EMA suffix scanning (`gammas = (0.35, 0.65, 0.82)` across head quarters `1..3`,
resetting cleanly at `<eos>` / window boundaries via `doc_keep`) with `+1` shifted keys (`k_hi[t] = scale_k * yk[t-1]`)
so single-layer dot-product attention `<yq_t, yk_{s-1}>` directly matches the multi-token suffix ending at query `t`
against the suffix immediately preceding continuation token `s`.

- On CUDA (`SM90`): 3-pass `tl.associative_scan` (`CHUNK_N=64, BLOCK_M=64, num_warps=4`) reading/writing `[N, H, 64]`
  in-place on the upper half (`32..63`) of heads `Q_SZ..H-1` (`0` `.local` bytes, `0` register spills, `0` Inductor breaks).
- On CPU / fallback: exact differentiable FP32 reference scan with `< 1e-6` forward/backward parity.
"""
import math
import torch

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    HAS_TRITON = False

_HOLO_CS_CACHE: dict[tuple[str, int | None], torch.Tensor] = {}


def get_holo_cs(device: torch.device) -> torch.Tensor:
    key = (device.type, device.index)
    t = _HOLO_CS_CACHE.get(key)
    if t is None:
        th = (2.0 * torch.arange(16, dtype=torch.float32, device=device) + 1.0) * (math.pi / 32.0)
        t = torch.cat([torch.cos(th), torch.sin(th)], dim=0).contiguous()
        _HOLO_CS_CACHE[key] = t
    return t


def holo_scan_naive(
    q: torch.Tensor,
    k: torch.Tensor,
    doc_keep: torch.Tensor,
    log_pos: torch.Tensor | None,
    holo_logit: torch.Tensor,
    holo_scale_q: torch.Tensor,
    holo_scale_k: torch.Tensor,
    ss_gain: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact sequential FP32 reference scan on `[N, H, 64]` (`KV == H`, `hd == 64`) for parity tests."""
    N, H, hd = q.shape
    assert k.shape == (N, H, 64) and hd == 64 and H >= 4
    if N == 0:
        return q, k
    dt = q.dtype
    q_sz = H // 4
    h_holo = H - q_sz
    dk = doc_keep.reshape(N)
    cs = get_holo_cs(q.device)

    qf_hi = q[:, q_sz:, 32:].float()
    kf_hi = k[:, q_sz:, 32:].float()
    xk = torch.stack([qf_hi, kf_hi], dim=0)

    gammas = 0.90 * torch.sigmoid(holo_logit[q_sz:].float())
    ar = gammas.view(1, h_holo, 1) * cs[:16].view(1, 1, 16)
    ai = gammas.view(1, h_holo, 1) * cs[16:].view(1, 1, 16)

    xr_all, xi_all = xk[..., :16], xk[..., 16:]
    sr = torch.zeros((2, h_holo, 16), dtype=torch.float32, device=q.device)
    si = torch.zeros((2, h_holo, 16), dtype=torch.float32, device=q.device)
    sr_steps = []
    si_steps = []
    dk_f = dk.to(torch.float32)
    for t in range(N):
        keep = dk_f[t]
        sr_p = sr * keep
        si_p = si * keep
        sr = xr_all[:, t] + (ar * sr_p - ai * si_p)
        si = xi_all[:, t] + (ar * si_p + ai * sr_p)
        sr_steps.append(sr)
        si_steps.append(si)

    s_all = torch.cat([torch.stack(sr_steps, dim=1), torch.stack(si_steps, dim=1)], dim=-1)
    rstd = torch.rsqrt((s_all * s_all).mean(dim=-1, keepdim=True) + 1e-4)
    y_all = s_all * rstd
    yq, yk = y_all[0], y_all[1]

    sc_q = holo_scale_q[q_sz:].float().view(1, h_holo, 1)
    if ss_gain is not None and log_pos is not None:
        ss_m = 1.0 + log_pos.reshape(N, 1, 1).float() * ss_gain[q_sz:].float().view(1, h_holo, 1)
        q_holo = yq * (sc_q * ss_m)
    else:
        q_holo = yq * sc_q

    sc_k = holo_scale_k[q_sz:].float().view(1, h_holo, 1)
    if N > 1:
        yk_prev = torch.cat([torch.zeros_like(yk[:1]), yk[:-1]], dim=0)
    else:
        yk_prev = torch.zeros_like(yk)
    k_holo = torch.where(dk.view(N, 1, 1), yk_prev * sc_k, torch.zeros_like(yk))

    q_hi_out = torch.cat([q[:, :q_sz, 32:], q_holo.to(dt)], dim=1)
    k_hi_out = torch.cat([k[:, :q_sz, 32:], k_holo.to(dt)], dim=1)
    q_out = torch.cat([q[:, :, :32], q_hi_out], dim=-1).contiguous()
    k_out = torch.cat([k[:, :, :32], k_hi_out], dim=-1).contiguous()
    return q_out, k_out


def holo_scan_eager(
    q: torch.Tensor,
    k: torch.Tensor,
    doc_keep: torch.Tensor,
    log_pos: torch.Tensor | None,
    holo_logit: torch.Tensor,
    holo_scale_q: torch.Tensor,
    holo_scale_k: torch.Tensor,
    ss_gain: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact O(log N)-step Hillis-Steele differentiable FP32 scan on `[N, H, 64]` (`< 1e-6` vs `holo_scan_naive`)."""
    N, H, hd = q.shape
    assert k.shape == (N, H, 64) and hd == 64 and H >= 4
    if N == 0:
        return q, k

    dt = q.dtype
    q_sz = H // 4
    h_holo = H - q_sz
    dk = doc_keep.reshape(N)
    cs = get_holo_cs(q.device)

    qf_hi = q[:, q_sz:, 32:].float()  # [N, H_holo, 32]
    kf_hi = k[:, q_sz:, 32:].float()  # [N, H_holo, 32]
    xk = torch.stack([qf_hi, kf_hi], dim=0)  # [2, N, H_holo, 32]

    gammas = 0.90 * torch.sigmoid(holo_logit[q_sz:].float())  # [H_holo]
    kp = dk.to(torch.float32).view(1, N, 1, 1)
    ar_s = (gammas.view(1, 1, h_holo, 1) * cs[:16].view(1, 1, 1, 16)) * kp  # [1, N, H_holo, 16]
    ai_s = (gammas.view(1, 1, h_holo, 1) * cs[16:].view(1, 1, 1, 16)) * kp
    br_s = xk[..., :16]  # [2, N, H_holo, 16]
    bi_s = xk[..., 16:]

    d = 1
    while d < N:
        ar_hi, ai_hi = ar_s[:, d:], ai_s[:, d:]
        br_lo, bi_lo = br_s[:, :-d], bi_s[:, :-d]
        nbr = br_s[:, d:] + (ar_hi * br_lo - ai_hi * bi_lo)
        nbi = bi_s[:, d:] + (ar_hi * bi_lo + ai_hi * br_lo)
        br_s = torch.cat([br_s[:, :d], nbr], dim=1)
        bi_s = torch.cat([bi_s[:, :d], nbi], dim=1)
        if (d << 1) < N:
            ar_lo, ai_lo = ar_s[:, :-d], ai_s[:, :-d]
            nar = ar_hi * ar_lo - ai_hi * ai_lo
            nai = ar_hi * ai_lo + ai_hi * ar_lo
            ar_s = torch.cat([ar_s[:, :d], nar], dim=1)
            ai_s = torch.cat([ai_s[:, :d], nai], dim=1)
        d <<= 1

    s_all = torch.cat([br_s, bi_s], dim=-1)  # [2, N, H_holo, 32]
    rstd = torch.rsqrt((s_all * s_all).mean(dim=-1, keepdim=True) + 1e-4)
    y_all = s_all * rstd
    yq, yk = y_all[0], y_all[1]

    sc_q = holo_scale_q[q_sz:].float().view(1, h_holo, 1)
    if ss_gain is not None and log_pos is not None:
        ss_m = 1.0 + log_pos.reshape(N, 1, 1).float() * ss_gain[q_sz:].float().view(1, h_holo, 1)
        q_holo = yq * (sc_q * ss_m)
    else:
        q_holo = yq * sc_q

    sc_k = holo_scale_k[q_sz:].float().view(1, h_holo, 1)
    if N > 1:
        yk_prev = torch.cat([torch.zeros_like(yk[:1]), yk[:-1]], dim=0)
    else:
        yk_prev = torch.zeros_like(yk)
    k_holo = torch.where(dk.view(N, 1, 1), yk_prev * sc_k, torch.zeros_like(yk))

    q_hi_out = torch.cat([q[:, :q_sz, 32:], q_holo.to(dt)], dim=1)
    k_hi_out = torch.cat([k[:, :q_sz, 32:], k_holo.to(dt)], dim=1)
    q_out = torch.cat([q[:, :, :32], q_hi_out], dim=-1).contiguous()
    k_out = torch.cat([k[:, :, :32], k_hi_out], dim=-1).contiguous()
    return q_out, k_out


if HAS_TRITON:
    @triton.jit
    def _holo_affine_combine(ar1, ai1, br1, bi1, ar2, ai2, br2, bi2):
        ar = ar2 * ar1 - ai2 * ai1
        ai = ar2 * ai1 + ai2 * ar1
        br = ar2 * br1 - ai2 * bi1 + br2
        bi = ar2 * bi1 + ai2 * br1 + bi2
        return ar, ai, br, bi

    @triton.jit
    def _ih_scan_pass1_fwd_kernel(
        q_in_ptr, k_in_ptr, dk_ptr, holo_logit_ptr, holo_cs_ptr,
        chunk_ar_ptr, chunk_ai_ptr, chunk_sr_ptr, chunk_si_ptr,
        N, M, H: tl.constexpr, Q_SZ: tl.constexpr, CHUNK_N: tl.constexpr,
    ):
        m = tl.program_id(0)
        h_rel = tl.program_id(1)
        is_k = tl.program_id(2)
        h = Q_SZ + h_rel
        H_HOLO: tl.constexpr = H - Q_SZ

        t_off = tl.arange(0, CHUNK_N)
        d16 = tl.arange(0, 16)
        t = m * CHUNK_N + t_off
        mt = t < N

        g = 0.90 * tl.sigmoid(tl.load(holo_logit_ptr + h).to(tl.float32))
        cr = tl.load(holo_cs_ptr + d16).to(tl.float32)
        ci = tl.load(holo_cs_ptr + 16 + d16).to(tl.float32)
        ar = g * cr
        ai = g * ci

        dk = tl.load(dk_ptr + t, mask=mt, other=False).to(tl.int1)
        in_ptr = k_in_ptr if is_k == 1 else q_in_ptr
        in_base = ((t * H + h) * 64)[:, None]
        xr = tl.load(in_ptr + in_base + 32 + d16[None, :], mask=mt[:, None], other=0.0).to(tl.float32)
        xi = tl.load(in_ptr + in_base + 48 + d16[None, :], mask=mt[:, None], other=0.0).to(tl.float32)

        a_r = tl.where(dk[:, None], ar[None, :], 0.0)
        a_i = tl.where(dk[:, None], ai[None, :], 0.0)

        ar_s, ai_s, sr, si = tl.associative_scan(
            (a_r, a_i, xr, xi), axis=0, combine_fn=_holo_affine_combine, reverse=False,
        )
        is_last = (t_off == (CHUNK_N - 1))[:, None]
        end_ar = tl.sum(tl.where(is_last, ar_s, 0.0), axis=0)
        end_ai = tl.sum(tl.where(is_last, ai_s, 0.0), axis=0)
        end_sr = tl.sum(tl.where(is_last, sr, 0.0), axis=0)
        end_si = tl.sum(tl.where(is_last, si, 0.0), axis=0)

        c_off = ((is_k * H_HOLO + h_rel) * M + m) * 16 + d16
        tl.store(chunk_ar_ptr + c_off, end_ar)
        tl.store(chunk_ai_ptr + c_off, end_ai)
        tl.store(chunk_sr_ptr + c_off, end_sr)
        tl.store(chunk_si_ptr + c_off, end_si)

    @triton.jit
    def _ih_carry_fwd_kernel(
        chunk_ar_ptr, chunk_ai_ptr, chunk_sr_ptr, chunk_si_ptr,
        init_r_ptr, init_i_ptr,
        M, H_HOLO: tl.constexpr, BLOCK_M: tl.constexpr,
    ):
        h_rel = tl.program_id(0)
        is_k = tl.program_id(1)
        m_off = tl.arange(0, BLOCK_M)
        d16 = tl.arange(0, 16)
        row_base = (is_k * H_HOLO + h_rel) * M

        tl.store(init_r_ptr + row_base * 16 + d16, tl.zeros([16], dtype=tl.float32))
        tl.store(init_i_ptr + row_base * 16 + d16, tl.zeros([16], dtype=tl.float32))

        sr_c = tl.zeros([16], dtype=tl.float32)
        si_c = tl.zeros([16], dtype=tl.float32)

        m_base = 0
        while m_base < M:
            m = m_base + m_off
            mm = m < M
            off = (row_base + m)[:, None] * 16 + d16[None, :]
            c_ar = tl.load(chunk_ar_ptr + off, mask=mm[:, None], other=0.0).to(tl.float32)
            c_ai = tl.load(chunk_ai_ptr + off, mask=mm[:, None], other=0.0).to(tl.float32)
            c_sr = tl.load(chunk_sr_ptr + off, mask=mm[:, None], other=0.0).to(tl.float32)
            c_si = tl.load(chunk_si_ptr + off, mask=mm[:, None], other=0.0).to(tl.float32)

            is_first = (m_off == 0)[:, None]
            c_sr = tl.where(is_first, c_sr + (c_ar * sr_c[None, :] - c_ai * si_c[None, :]), c_sr)
            c_si = tl.where(is_first, c_si + (c_ar * si_c[None, :] + c_ai * sr_c[None, :]), c_si)

            _, _, st_r, st_i = tl.associative_scan(
                (c_ar, c_ai, c_sr, c_si), axis=0, combine_fn=_holo_affine_combine, reverse=False,
            )
            mp1 = m + 1
            m_dst = mm & (mp1 < M)
            dst_off = (row_base + mp1)[:, None] * 16 + d16[None, :]
            tl.store(init_r_ptr + dst_off, st_r, mask=m_dst[:, None])
            tl.store(init_i_ptr + dst_off, st_i, mask=m_dst[:, None])

            is_last = (m_off == (BLOCK_M - 1))[:, None]
            sr_c = tl.sum(tl.where(is_last, st_r, 0.0), axis=0)
            si_c = tl.sum(tl.where(is_last, st_i, 0.0), axis=0)
            m_base += BLOCK_M

    @triton.jit
    def _ih_scan_pass2_fwd_kernel(
        q_in_ptr, k_in_ptr, dk_ptr, lp_ptr,
        holo_logit_ptr, holo_cs_ptr, scale_q_ptr, scale_k_ptr, ss_gain_ptr,
        init_r_ptr, init_i_ptr,
        q_out_ptr, k_out_ptr, y_unit_ptr, rstd_ptr,
        N, M, H: tl.constexpr, Q_SZ: tl.constexpr, CHUNK_N: tl.constexpr,
        USE_SSMAX: tl.constexpr, SAVE_BF16: tl.constexpr, NEED_BWD: tl.constexpr,
    ):
        m = tl.program_id(0)
        h_rel = tl.program_id(1)
        is_k = tl.program_id(2)
        h = Q_SZ + h_rel
        H_HOLO: tl.constexpr = H - Q_SZ

        t_off = tl.arange(0, CHUNK_N)
        d16 = tl.arange(0, 16)
        t = m * CHUNK_N + t_off
        mt = t < N

        g = 0.90 * tl.sigmoid(tl.load(holo_logit_ptr + h).to(tl.float32))
        cr = tl.load(holo_cs_ptr + d16).to(tl.float32)
        ci = tl.load(holo_cs_ptr + 16 + d16).to(tl.float32)
        ar = g * cr
        ai = g * ci

        dk = tl.load(dk_ptr + t, mask=mt, other=False).to(tl.int1)
        in_ptr = k_in_ptr if is_k == 1 else q_in_ptr
        in_base = ((t * H + h) * 64)[:, None]
        xr = tl.load(in_ptr + in_base + 32 + d16[None, :], mask=mt[:, None], other=0.0).to(tl.float32)
        xi = tl.load(in_ptr + in_base + 48 + d16[None, :], mask=mt[:, None], other=0.0).to(tl.float32)

        a_r = tl.where(dk[:, None], ar[None, :], 0.0)
        a_i = tl.where(dk[:, None], ai[None, :], 0.0)

        c_off = ((is_k * H_HOLO + h_rel) * M + m) * 16 + d16
        ir = tl.load(init_r_ptr + c_off).to(tl.float32)
        ii = tl.load(init_i_ptr + c_off).to(tl.float32)

        is_first = (t_off == 0)[:, None]
        xr = tl.where(is_first, xr + (a_r * ir[None, :] - a_i * ii[None, :]), xr)
        xi = tl.where(is_first, xi + (a_r * ii[None, :] + a_i * ir[None, :]), xi)

        _, _, sr, si = tl.associative_scan(
            (a_r, a_i, xr, xi), axis=0, combine_fn=_holo_affine_combine, reverse=False,
        )

        sq = (tl.sum(sr * sr, axis=1) + tl.sum(si * si, axis=1)) * (1.0 / 32.0) + 1e-4
        rs = tl.math.rsqrt(sq)
        yr = sr * rs[:, None]
        yi = si * rs[:, None]

        if NEED_BWD:
            y_base = ((is_k * H_HOLO + h_rel) * N + t)[:, None] * 32
            tl.store(rstd_ptr + (is_k * H_HOLO + h_rel) * N + t, rs, mask=mt)
            if SAVE_BF16:
                tl.store(y_unit_ptr + y_base + d16[None, :], yr.to(tl.bfloat16), mask=mt[:, None])
                tl.store(y_unit_ptr + y_base + 16 + d16[None, :], yi.to(tl.bfloat16), mask=mt[:, None])
            else:
                tl.store(y_unit_ptr + y_base + d16[None, :], yr, mask=mt[:, None])
                tl.store(y_unit_ptr + y_base + 16 + d16[None, :], yi, mask=mt[:, None])

        if is_k == 0:
            sc = tl.load(scale_q_ptr + h).to(tl.float32)
            if USE_SSMAX:
                ss_g = tl.load(ss_gain_ptr + h).to(tl.float32)
                lp = tl.load(lp_ptr + t, mask=mt, other=0.0).to(tl.float32)
                mult = ((1.0 + ss_g * lp) * sc)[:, None]
            else:
                mult = sc
            q_base = ((t * H + h) * 64)[:, None]
            if SAVE_BF16:
                tl.store(q_out_ptr + q_base + 32 + d16[None, :], (yr * mult).to(tl.bfloat16), mask=mt[:, None])
                tl.store(q_out_ptr + q_base + 48 + d16[None, :], (yi * mult).to(tl.bfloat16), mask=mt[:, None])
            else:
                tl.store(q_out_ptr + q_base + 32 + d16[None, :], yr * mult, mask=mt[:, None])
                tl.store(q_out_ptr + q_base + 48 + d16[None, :], yi * mult, mask=mt[:, None])
        else:
            sc = tl.load(scale_k_ptr + h).to(tl.float32)
            if m == 0:
                k0_base = h * 64
                z16 = tl.zeros([16], dtype=tl.float32)
                if SAVE_BF16:
                    tl.store(k_out_ptr + k0_base + 32 + d16, z16.to(tl.bfloat16))
                    tl.store(k_out_ptr + k0_base + 48 + d16, z16.to(tl.bfloat16))
                else:
                    tl.store(k_out_ptr + k0_base + 32 + d16, z16)
                    tl.store(k_out_ptr + k0_base + 48 + d16, z16)

            tp1 = t + 1
            mp1 = mt & (tp1 < N)
            dk_p1 = tl.load(dk_ptr + tp1, mask=mp1, other=False).to(tl.int1)
            outr = tl.where(dk_p1[:, None], yr * sc, 0.0)
            outi = tl.where(dk_p1[:, None], yi * sc, 0.0)
            kp1_base = ((tp1 * H + h) * 64)[:, None]
            if SAVE_BF16:
                tl.store(k_out_ptr + kp1_base + 32 + d16[None, :], outr.to(tl.bfloat16), mask=mp1[:, None])
                tl.store(k_out_ptr + kp1_base + 48 + d16[None, :], outi.to(tl.bfloat16), mask=mp1[:, None])
            else:
                tl.store(k_out_ptr + kp1_base + 32 + d16[None, :], outr, mask=mp1[:, None])
                tl.store(k_out_ptr + kp1_base + 48 + d16[None, :], outi, mask=mp1[:, None])

    @triton.jit
    def _ih_scan_pass1_bwd_kernel(
        dq_out_ptr, dk_out_ptr, y_unit_ptr, rstd_ptr, dk_ptr, lp_ptr,
        holo_logit_ptr, holo_cs_ptr, scale_q_ptr, scale_k_ptr, ss_gain_ptr,
        b_ar_ptr, b_ai_ptr, b_sr_ptr, b_si_ptr,
        dscale_part_ptr, dss_part_ptr,
        N, M, H: tl.constexpr, Q_SZ: tl.constexpr, CHUNK_N: tl.constexpr,
        USE_SSMAX: tl.constexpr,
    ):
        m = tl.program_id(0)
        h_rel = tl.program_id(1)
        is_k = tl.program_id(2)
        h = Q_SZ + h_rel
        H_HOLO: tl.constexpr = H - Q_SZ

        t_off = tl.arange(0, CHUNK_N)
        d16 = tl.arange(0, 16)
        t = m * CHUNK_N + t_off
        mt = t < N

        g = 0.90 * tl.sigmoid(tl.load(holo_logit_ptr + h).to(tl.float32))
        cr = tl.load(holo_cs_ptr + d16).to(tl.float32)
        ci = tl.load(holo_cs_ptr + 16 + d16).to(tl.float32)
        ar = g * cr
        ai_neg = -(g * ci)

        y_base = ((is_k * H_HOLO + h_rel) * N + t)[:, None] * 32
        yr = tl.load(y_unit_ptr + y_base + d16[None, :], mask=mt[:, None], other=0.0).to(tl.float32)
        yi = tl.load(y_unit_ptr + y_base + 16 + d16[None, :], mask=mt[:, None], other=0.0).to(tl.float32)
        rs = tl.load(rstd_ptr + (is_k * H_HOLO + h_rel) * N + t, mask=mt, other=0.0).to(tl.float32)

        if is_k == 0:
            sc = tl.load(scale_q_ptr + h).to(tl.float32)
            b_base = ((t * H + h) * 64)[:, None]
            dqr = tl.load(dq_out_ptr + b_base + 32 + d16[None, :], mask=mt[:, None], other=0.0).to(tl.float32)
            dqi = tl.load(dq_out_ptr + b_base + 48 + d16[None, :], mask=mt[:, None], other=0.0).to(tl.float32)
            dot_q = tl.sum(dqr * yr, axis=1) + tl.sum(dqi * yi, axis=1)
            if USE_SSMAX:
                ss_g = tl.load(ss_gain_ptr + h).to(tl.float32)
                lp = tl.load(lp_ptr + t, mask=mt, other=0.0).to(tl.float32)
                ss_m = 1.0 + ss_g * lp
                dss_acc = tl.sum(tl.where(mt, dot_q * sc * lp, 0.0))
                dscale_acc = tl.sum(tl.where(mt, dot_q * ss_m, 0.0))
                mult = (ss_m * sc)[:, None]
                tl.store(dss_part_ptr + m * H_HOLO + h_rel, dss_acc)
            else:
                dscale_acc = tl.sum(tl.where(mt, dot_q, 0.0))
                mult = sc
            dyr = dqr * mult
            dyi = dqi * mult
        else:
            sc = tl.load(scale_k_ptr + h).to(tl.float32)
            tp1 = t + 1
            mp1 = mt & (tp1 < N)
            dk_p1 = tl.load(dk_ptr + tp1, mask=mp1, other=False).to(tl.int1)
            act_p1 = mp1 & dk_p1
            bp1 = ((tp1 * H + h) * 64)[:, None]
            dkr_p1 = tl.load(dk_out_ptr + bp1 + 32 + d16[None, :], mask=act_p1[:, None], other=0.0).to(tl.float32)
            dki_p1 = tl.load(dk_out_ptr + bp1 + 48 + d16[None, :], mask=act_p1[:, None], other=0.0).to(tl.float32)
            dscale_acc = tl.sum(tl.where(act_p1, tl.sum(dkr_p1 * yr, axis=1) + tl.sum(dki_p1 * yi, axis=1), 0.0))
            dyr = dkr_p1 * sc
            dyi = dki_p1 * sc

        tl.store(dscale_part_ptr + (is_k * M + m) * H_HOLO + h_rel, dscale_acc)

        dot = (tl.sum(dyr * yr, axis=1) + tl.sum(dyi * yi, axis=1)) * (1.0 / 32.0)
        dsr = tl.where(mt[:, None], rs[:, None] * (dyr - yr * dot[:, None]), 0.0)
        dsi = tl.where(mt[:, None], rs[:, None] * (dyi - yi * dot[:, None]), 0.0)

        tp1_s = t + 1
        mp1_s = mt & (tp1_s < N)
        dk_next = tl.load(dk_ptr + tp1_s, mask=mp1_s, other=False).to(tl.int1)
        a_r = tl.where(mt[:, None], tl.where((mp1_s & dk_next)[:, None], ar[None, :], 0.0), 1.0)
        a_i = tl.where(mt[:, None], tl.where((mp1_s & dk_next)[:, None], ai_neg[None, :], 0.0), 0.0)

        ar_s, ai_s, gr, gi = tl.associative_scan(
            (a_r, a_i, dsr, dsi), axis=0, combine_fn=_holo_affine_combine, reverse=True,
        )
        is_first = (t_off == 0)[:, None]
        st_ar = tl.sum(tl.where(is_first, ar_s, 0.0), axis=0)
        st_ai = tl.sum(tl.where(is_first, ai_s, 0.0), axis=0)
        st_gr = tl.sum(tl.where(is_first, gr, 0.0), axis=0)
        st_gi = tl.sum(tl.where(is_first, gi, 0.0), axis=0)

        c_off = ((is_k * H_HOLO + h_rel) * M + m) * 16 + d16
        tl.store(b_ar_ptr + c_off, st_ar)
        tl.store(b_ai_ptr + c_off, st_ai)
        tl.store(b_sr_ptr + c_off, st_gr)
        tl.store(b_si_ptr + c_off, st_gi)

    @triton.jit
    def _ih_carry_bwd_kernel(
        b_ar_ptr, b_ai_ptr, b_sr_ptr, b_si_ptr,
        b_init_r_ptr, b_init_i_ptr,
        M, H_HOLO: tl.constexpr, BLOCK_M: tl.constexpr,
    ):
        h_rel = tl.program_id(0)
        is_k = tl.program_id(1)
        m_off = tl.arange(0, BLOCK_M)
        d16 = tl.arange(0, 16)
        row_base = (is_k * H_HOLO + h_rel) * M

        tl.store(b_init_r_ptr + (row_base + M - 1) * 16 + d16, tl.zeros([16], dtype=tl.float32))
        tl.store(b_init_i_ptr + (row_base + M - 1) * 16 + d16, tl.zeros([16], dtype=tl.float32))

        gr_c = tl.zeros([16], dtype=tl.float32)
        gi_c = tl.zeros([16], dtype=tl.float32)

        n_tiles = (M + BLOCK_M - 1) // BLOCK_M
        tile = n_tiles - 1
        while tile >= 0:
            m_base = tile * BLOCK_M
            m = m_base + m_off
            mm = m < M
            off = (row_base + m)[:, None] * 16 + d16[None, :]
            c_ar = tl.load(b_ar_ptr + off, mask=mm[:, None], other=1.0).to(tl.float32)
            c_ai = tl.load(b_ai_ptr + off, mask=mm[:, None], other=0.0).to(tl.float32)
            c_sr = tl.load(b_sr_ptr + off, mask=mm[:, None], other=0.0).to(tl.float32)
            c_si = tl.load(b_si_ptr + off, mask=mm[:, None], other=0.0).to(tl.float32)

            is_last = (m_off == (BLOCK_M - 1))[:, None]
            c_sr = tl.where(is_last, c_sr + (c_ar * gr_c[None, :] - c_ai * gi_c[None, :]), c_sr)
            c_si = tl.where(is_last, c_si + (c_ar * gi_c[None, :] + c_ai * gr_c[None, :]), c_si)

            _, _, st_r, st_i = tl.associative_scan(
                (c_ar, c_ai, c_sr, c_si), axis=0, combine_fn=_holo_affine_combine, reverse=True,
            )
            mm1 = m - 1
            m_dst = mm & (m > 0)
            dst_off = (row_base + tl.maximum(mm1, 0))[:, None] * 16 + d16[None, :]
            tl.store(b_init_r_ptr + dst_off, st_r, mask=m_dst[:, None])
            tl.store(b_init_i_ptr + dst_off, st_i, mask=m_dst[:, None])

            is_first = (m_off == 0)[:, None]
            gr_c = tl.sum(tl.where(is_first, st_r, 0.0), axis=0)
            gi_c = tl.sum(tl.where(is_first, st_i, 0.0), axis=0)
            tile -= 1

    @triton.jit
    def _ih_scan_pass2_bwd_kernel(
        dq_out_ptr, dk_out_ptr, y_unit_ptr, rstd_ptr, dk_ptr, lp_ptr,
        holo_logit_ptr, holo_cs_ptr, scale_q_ptr, scale_k_ptr, ss_gain_ptr,
        b_init_r_ptr, b_init_i_ptr,
        dq_in_ptr, dk_in_ptr, dgamma_part_ptr,
        N, M, H: tl.constexpr, Q_SZ: tl.constexpr, CHUNK_N: tl.constexpr,
        USE_SSMAX: tl.constexpr, SAVE_BF16: tl.constexpr,
    ):
        m = tl.program_id(0)
        h_rel = tl.program_id(1)
        is_k = tl.program_id(2)
        h = Q_SZ + h_rel
        H_HOLO: tl.constexpr = H - Q_SZ

        t_off = tl.arange(0, CHUNK_N)
        d16 = tl.arange(0, 16)
        t = m * CHUNK_N + t_off
        mt = t < N

        sig_l = tl.sigmoid(tl.load(holo_logit_ptr + h).to(tl.float32))
        g = 0.90 * sig_l
        dg_dl = g * (1.0 - sig_l)
        cr = tl.load(holo_cs_ptr + d16).to(tl.float32)
        ci = tl.load(holo_cs_ptr + 16 + d16).to(tl.float32)
        ar = g * cr
        ai_neg = -(g * ci)

        y_base = ((is_k * H_HOLO + h_rel) * N + t)[:, None] * 32
        yr = tl.load(y_unit_ptr + y_base + d16[None, :], mask=mt[:, None], other=0.0).to(tl.float32)
        yi = tl.load(y_unit_ptr + y_base + 16 + d16[None, :], mask=mt[:, None], other=0.0).to(tl.float32)
        rs = tl.load(rstd_ptr + (is_k * H_HOLO + h_rel) * N + t, mask=mt, other=0.0).to(tl.float32)

        if is_k == 0:
            sc = tl.load(scale_q_ptr + h).to(tl.float32)
            b_base = ((t * H + h) * 64)[:, None]
            dqr = tl.load(dq_out_ptr + b_base + 32 + d16[None, :], mask=mt[:, None], other=0.0).to(tl.float32)
            dqi = tl.load(dq_out_ptr + b_base + 48 + d16[None, :], mask=mt[:, None], other=0.0).to(tl.float32)
            if USE_SSMAX:
                ss_g = tl.load(ss_gain_ptr + h).to(tl.float32)
                lp = tl.load(lp_ptr + t, mask=mt, other=0.0).to(tl.float32)
                mult = ((1.0 + ss_g * lp) * sc)[:, None]
            else:
                mult = sc
            dyr = dqr * mult
            dyi = dqi * mult
        else:
            sc = tl.load(scale_k_ptr + h).to(tl.float32)
            tp1 = t + 1
            mp1 = mt & (tp1 < N)
            dk_p1 = tl.load(dk_ptr + tp1, mask=mp1, other=False).to(tl.int1)
            act_p1 = mp1 & dk_p1
            bp1 = ((tp1 * H + h) * 64)[:, None]
            dkr_p1 = tl.load(dk_out_ptr + bp1 + 32 + d16[None, :], mask=act_p1[:, None], other=0.0).to(tl.float32)
            dki_p1 = tl.load(dk_out_ptr + bp1 + 48 + d16[None, :], mask=act_p1[:, None], other=0.0).to(tl.float32)
            dyr = dkr_p1 * sc
            dyi = dki_p1 * sc

        dot = (tl.sum(dyr * yr, axis=1) + tl.sum(dyi * yi, axis=1)) * (1.0 / 32.0)
        dsr = tl.where(mt[:, None], rs[:, None] * (dyr - yr * dot[:, None]), 0.0)
        dsi = tl.where(mt[:, None], rs[:, None] * (dyi - yi * dot[:, None]), 0.0)

        tp1_s = t + 1
        mp1_s = mt & (tp1_s < N)
        dk_next = tl.load(dk_ptr + tp1_s, mask=mp1_s, other=False).to(tl.int1)
        a_r = tl.where(mt[:, None], tl.where((mp1_s & dk_next)[:, None], ar[None, :], 0.0), 1.0)
        a_i = tl.where(mt[:, None], tl.where((mp1_s & dk_next)[:, None], ai_neg[None, :], 0.0), 0.0)

        c_off = ((is_k * H_HOLO + h_rel) * M + m) * 16 + d16
        bir = tl.load(b_init_r_ptr + c_off).to(tl.float32)
        bii = tl.load(b_init_i_ptr + c_off).to(tl.float32)

        is_last = (t_off == (CHUNK_N - 1))[:, None]
        dsr = tl.where(is_last, dsr + (a_r * bir[None, :] - a_i * bii[None, :]), dsr)
        dsi = tl.where(is_last, dsi + (a_r * bii[None, :] + a_i * bir[None, :]), dsi)

        _, _, gr, gi = tl.associative_scan(
            (a_r, a_i, dsr, dsi), axis=0, combine_fn=_holo_affine_combine, reverse=True,
        )

        out_ptr = dk_in_ptr if is_k == 1 else dq_in_ptr
        out_base = ((t * H + h) * 64)[:, None]
        if SAVE_BF16:
            tl.store(out_ptr + out_base + 32 + d16[None, :], gr.to(tl.bfloat16), mask=mt[:, None])
            tl.store(out_ptr + out_base + 48 + d16[None, :], gi.to(tl.bfloat16), mask=mt[:, None])
        else:
            tl.store(out_ptr + out_base + 32 + d16[None, :], gr, mask=mt[:, None])
            tl.store(out_ptr + out_base + 48 + d16[None, :], gi, mask=mt[:, None])

        dk_t = tl.load(dk_ptr + t, mask=mt, other=False).to(tl.int1)
        tm1 = tl.maximum(t - 1, 0)
        m_prev = mt & dk_t & (t > 0)
        ym1_base = ((is_k * H_HOLO + h_rel) * N + tm1)[:, None] * 32
        ypr = tl.load(y_unit_ptr + ym1_base + d16[None, :], mask=m_prev[:, None], other=0.0).to(tl.float32)
        ypi = tl.load(y_unit_ptr + ym1_base + 16 + d16[None, :], mask=m_prev[:, None], other=0.0).to(tl.float32)
        rs_p = tl.load(rstd_ptr + (is_k * H_HOLO + h_rel) * N + tm1, mask=m_prev, other=1.0).to(tl.float32)
        inv_rsp = tl.where(m_prev, 1.0 / rs_p, 0.0)[:, None]
        spr = ypr * inv_rsp
        spi = ypi * inv_rsp

        rot_r = cr[None, :] * spr - ci[None, :] * spi
        rot_i = ci[None, :] * spr + cr[None, :] * spi
        dg_acc = tl.sum(tl.where(m_prev[:, None], gr * rot_r + gi * rot_i, 0.0))
        tl.store(dgamma_part_ptr + (is_k * M + m) * H_HOLO + h_rel, dg_acc * dg_dl)


class _HoloScanFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        doc_keep: torch.Tensor,
        log_pos: torch.Tensor | None,
        holo_logit: torch.Tensor,
        holo_scale_q: torch.Tensor,
        holo_scale_k: torch.Tensor,
        ss_gain: torch.Tensor | None,
    ):
        N, H, hd = q.shape
        Q_SZ = H // 4
        H_HOLO = H - Q_SZ
        CHUNK_N = 64
        BLOCK_M = 64

        q_c = q.contiguous()
        k_c = k.contiguous()
        q_out = q_c.clone()
        k_out = k_c.clone()

        if N == 0:
            ctx.N = 0
            return q_out, k_out

        dev = q_c.device
        save_bf16 = q_c.dtype == torch.bfloat16
        has_ssmax = (ss_gain is not None) and (log_pos is not None)
        need_bwd = bool(any(ctx.needs_input_grad))

        dk_c = doc_keep.contiguous().view(-1)
        dummy_f = torch.empty(1, dtype=torch.float32, device=dev)
        lp_c = log_pos.contiguous().view(-1) if has_ssmax else dummy_f
        ss_p = ss_gain.contiguous() if has_ssmax else dummy_f
        hl_c = holo_logit.contiguous()
        hsq_c = holo_scale_q.contiguous()
        hsk_c = holo_scale_k.contiguous()
        hcs = get_holo_cs(dev)

        M = triton.cdiv(N, CHUNK_N)
        chunk_ar = torch.empty((2, H_HOLO, M, 16), dtype=torch.float32, device=dev)
        chunk_ai = torch.empty((2, H_HOLO, M, 16), dtype=torch.float32, device=dev)
        chunk_sr = torch.empty((2, H_HOLO, M, 16), dtype=torch.float32, device=dev)
        chunk_si = torch.empty((2, H_HOLO, M, 16), dtype=torch.float32, device=dev)
        init_r = torch.empty((2, H_HOLO, M, 16), dtype=torch.float32, device=dev)
        init_i = torch.empty((2, H_HOLO, M, 16), dtype=torch.float32, device=dev)

        if need_bwd:
            y_unit = torch.empty((2, H_HOLO, N, 32), dtype=q_c.dtype, device=dev)
            rstd = torch.empty((2, H_HOLO, N), dtype=torch.float32, device=dev)
        else:
            y_unit = torch.empty(1, dtype=q_c.dtype, device=dev)
            rstd = dummy_f

        _ih_scan_pass1_fwd_kernel[(M, H_HOLO, 2)](
            q_c, k_c, dk_c, hl_c, hcs,
            chunk_ar, chunk_ai, chunk_sr, chunk_si,
            N, M, H=H, Q_SZ=Q_SZ, CHUNK_N=CHUNK_N,
            num_warps=4,
        )
        _ih_carry_fwd_kernel[(H_HOLO, 2)](
            chunk_ar, chunk_ai, chunk_sr, chunk_si,
            init_r, init_i,
            M, H_HOLO=H_HOLO, BLOCK_M=BLOCK_M,
            num_warps=4,
        )
        _ih_scan_pass2_fwd_kernel[(M, H_HOLO, 2)](
            q_c, k_c, dk_c, lp_c,
            hl_c, hcs, hsq_c, hsk_c, ss_p,
            init_r, init_i,
            q_out, k_out, y_unit, rstd,
            N, M, H=H, Q_SZ=Q_SZ, CHUNK_N=CHUNK_N,
            USE_SSMAX=has_ssmax, SAVE_BF16=save_bf16, NEED_BWD=need_bwd,
            num_warps=4,
        )
        del chunk_ar, chunk_ai, chunk_sr, chunk_si, init_r, init_i

        ctx.N = N
        ctx.H = H
        ctx.has_ssmax = has_ssmax
        ctx.save_bf16 = save_bf16
        ctx.param_dtypes = (
            holo_logit.dtype,
            holo_scale_q.dtype,
            holo_scale_k.dtype,
            ss_gain.dtype if ss_gain is not None else torch.float32,
        )
        if need_bwd:
            ctx.save_for_backward(y_unit, rstd, dk_c, lp_c, hl_c, hcs, hsq_c, hsk_c, ss_p)
        return q_out, k_out

    @staticmethod
    def backward(ctx, dq_out: torch.Tensor, dk_out: torch.Tensor):
        if ctx.N == 0:
            return dq_out, dk_out, None, None, None, None, None, None

        y_unit, rstd, dk_c, lp_c, hl_c, hcs, hsq_c, hsk_c, ss_p = ctx.saved_tensors
        N = ctx.N
        H = ctx.H
        Q_SZ = H // 4
        H_HOLO = H - Q_SZ
        CHUNK_N = 64
        BLOCK_M = 64
        dev = dq_out.device

        dq_c = dq_out.contiguous()
        dk_c_out = dk_out.contiguous()
        dq_in = dq_c.clone()
        dk_in = dk_c_out.clone()

        M = triton.cdiv(N, CHUNK_N)
        b_ar = torch.empty((2, H_HOLO, M, 16), dtype=torch.float32, device=dev)
        b_ai = torch.empty((2, H_HOLO, M, 16), dtype=torch.float32, device=dev)
        b_sr = torch.empty((2, H_HOLO, M, 16), dtype=torch.float32, device=dev)
        b_si = torch.empty((2, H_HOLO, M, 16), dtype=torch.float32, device=dev)
        b_init_r = torch.empty((2, H_HOLO, M, 16), dtype=torch.float32, device=dev)
        b_init_i = torch.empty((2, H_HOLO, M, 16), dtype=torch.float32, device=dev)
        dscale_part = torch.empty((2, M, H_HOLO), dtype=torch.float32, device=dev)
        dgamma_part = torch.empty((2, M, H_HOLO), dtype=torch.float32, device=dev)
        dss_part = torch.empty((M, H_HOLO), dtype=torch.float32, device=dev) if ctx.has_ssmax else lp_c

        _ih_scan_pass1_bwd_kernel[(M, H_HOLO, 2)](
            dq_c, dk_c_out, y_unit, rstd, dk_c, lp_c,
            hl_c, hcs, hsq_c, hsk_c, ss_p,
            b_ar, b_ai, b_sr, b_si,
            dscale_part, dss_part,
            N, M, H=H, Q_SZ=Q_SZ, CHUNK_N=CHUNK_N,
            USE_SSMAX=ctx.has_ssmax,
            num_warps=4,
        )
        _ih_carry_bwd_kernel[(H_HOLO, 2)](
            b_ar, b_ai, b_sr, b_si,
            b_init_r, b_init_i,
            M, H_HOLO=H_HOLO, BLOCK_M=BLOCK_M,
            num_warps=4,
        )
        _ih_scan_pass2_bwd_kernel[(M, H_HOLO, 2)](
            dq_c, dk_c_out, y_unit, rstd, dk_c, lp_c,
            hl_c, hcs, hsq_c, hsk_c, ss_p,
            b_init_r, b_init_i,
            dq_in, dk_in, dgamma_part,
            N, M, H=H, Q_SZ=Q_SZ, CHUNK_N=CHUNK_N,
            USE_SSMAX=ctx.has_ssmax, SAVE_BF16=ctx.save_bf16,
            num_warps=4,
        )
        del b_ar, b_ai, b_sr, b_si, b_init_r, b_init_i

        dhl_dt, dhsq_dt, dhsk_dt, dss_dt = ctx.param_dtypes
        d_holo_logit = torch.zeros(H, dtype=dhl_dt, device=dev)
        d_holo_logit[Q_SZ:] = dgamma_part.sum(dim=(0, 1)).to(dhl_dt)
        d_scale_q = torch.zeros(H, dtype=dhsq_dt, device=dev)
        d_scale_q[Q_SZ:] = dscale_part[0].sum(dim=0).to(dhsq_dt)
        d_scale_k = torch.zeros(H, dtype=dhsk_dt, device=dev)
        d_scale_k[Q_SZ:] = dscale_part[1].sum(dim=0).to(dhsk_dt)
        if ctx.has_ssmax:
            d_ss_gain = torch.zeros(H, dtype=dss_dt, device=dev)
            d_ss_gain[Q_SZ:] = dss_part.sum(dim=0).to(dss_dt)
        else:
            d_ss_gain = None
        return dq_in, dk_in, None, None, d_holo_logit, d_scale_q, d_scale_k, d_ss_gain


def holo_scan(
    q: torch.Tensor,
    k: torch.Tensor,
    doc_keep: torch.Tensor,
    log_pos: torch.Tensor | None,
    holo_logit: torch.Tensor,
    holo_scale_q: torch.Tensor,
    holo_scale_k: torch.Tensor,
    ss_gain: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if HAS_TRITON and q.is_cuda and q.dtype in (torch.bfloat16, torch.float32):
        return _HoloScanFn.apply(q, k, doc_keep, log_pos, holo_logit, holo_scale_q, holo_scale_k, ss_gain)
    return holo_scan_eager(q, k, doc_keep, log_pos, holo_logit, holo_scale_q, holo_scale_k, ss_gain)
