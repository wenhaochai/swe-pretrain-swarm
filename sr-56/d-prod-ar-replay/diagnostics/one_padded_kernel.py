"""Research-only scalar-row kernel from the production port: change only post-exp normalization."""
import triton
import triton.language as tl


@triton.jit
def _ar1_padded_fwd(
    P_ptr, Q_ptr, W_ptr,
    B0_ptr, B1_ptr, B2_ptr, B3_ptr, B4_ptr, B5_ptr,
    B6_ptr, B7_ptr, B8_ptr, B9_ptr, B10_ptr, B11_ptr,
    Y_ptr, RSTD_P_ptr, PROBS_ptr, RSTD_M_ptr,
    stride_pn, stride_bn, stride_yn, stride_probn,
    N, D: tl.constexpr, scale, eps,
    NB: tl.constexpr,
    FUSE_LN: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
    CHUNK_RSTD: tl.constexpr = False,
):
    pid = tl.program_id(0)
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D
    inv_d = 1.0 / D

    q = tl.load(Q_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32) * scale
    if FUSE_LN:
        ln_w = tl.load(W_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)

    row0 = pid.to(tl.int64) * ROWS_PER_CTA
    for r in range(ROWS_PER_CTA):
        row = row0 + r
        if row < N:
            p_raw = tl.load(P_ptr + row * stride_pn + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            if CHUNK_RSTD:
                ss = 0.
                for d0 in range(0, D, 64):
                    col = d0 + tl.arange(0, 64)
                    part = tl.load(P_ptr + row * stride_pn + col, mask=col < D, other=0.).to(tl.float32)
                    ss += tl.sum(part * part, axis=0)
                rstd_p = tl.rsqrt(ss * inv_d + eps)
            else:
                rstd_p = tl.rsqrt(tl.sum(p_raw * p_raw, axis=0) * inv_d + eps)
            tl.store(RSTD_P_ptr + row, rstd_p)
            vp = p_raw * rstd_p
            lp = tl.sum(vp * q, axis=0)
            m_max = lp

            b_off = row * stride_bn + offs_d
            if NB > 0:
                b0 = tl.load(B0_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                l0 = tl.sum(b0 * q, axis=0)
                m_max = tl.maximum(m_max, l0)
            if NB > 1:
                b1 = tl.load(B1_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                l1 = tl.sum(b1 * q, axis=0)
                m_max = tl.maximum(m_max, l1)
            if NB > 2:
                b2 = tl.load(B2_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                l2 = tl.sum(b2 * q, axis=0)
                m_max = tl.maximum(m_max, l2)
            if NB > 3:
                b3 = tl.load(B3_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                l3 = tl.sum(b3 * q, axis=0)
                m_max = tl.maximum(m_max, l3)
            if NB > 4:
                b4 = tl.load(B4_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                l4 = tl.sum(b4 * q, axis=0)
                m_max = tl.maximum(m_max, l4)
            if NB > 5:
                b5 = tl.load(B5_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                l5 = tl.sum(b5 * q, axis=0)
                m_max = tl.maximum(m_max, l5)
            if NB > 6:
                b6 = tl.load(B6_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                l6 = tl.sum(b6 * q, axis=0)
                m_max = tl.maximum(m_max, l6)
            if NB > 7:
                b7 = tl.load(B7_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                l7 = tl.sum(b7 * q, axis=0)
                m_max = tl.maximum(m_max, l7)
            if NB > 8:
                b8 = tl.load(B8_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                l8 = tl.sum(b8 * q, axis=0)
                m_max = tl.maximum(m_max, l8)
            if NB > 9:
                b9 = tl.load(B9_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                l9 = tl.sum(b9 * q, axis=0)
                m_max = tl.maximum(m_max, l9)
            if NB > 10:
                b10 = tl.load(B10_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                l10 = tl.sum(b10 * q, axis=0)
                m_max = tl.maximum(m_max, l10)
            if NB > 11:
                b11 = tl.load(B11_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                l11 = tl.sum(b11 * q, axis=0)
                m_max = tl.maximum(m_max, l11)

            ep = tl.exp(lp - m_max)
            width: tl.constexpr = triton.next_power_of_2(max(2, NB + 1))
            col = tl.arange(0, width)
            terms = tl.where(col == NB, ep, 0.)
            if NB > 0:
                e0 = tl.exp(l0 - m_max); terms += tl.where(col == 0, e0, 0.)
            if NB > 1:
                e1 = tl.exp(l1 - m_max); terms += tl.where(col == 1, e1, 0.)
            if NB > 2:
                e2 = tl.exp(l2 - m_max); terms += tl.where(col == 2, e2, 0.)
            if NB > 3:
                e3 = tl.exp(l3 - m_max); terms += tl.where(col == 3, e3, 0.)
            if NB > 4:
                e4 = tl.exp(l4 - m_max); terms += tl.where(col == 4, e4, 0.)
            if NB > 5:
                e5 = tl.exp(l5 - m_max); terms += tl.where(col == 5, e5, 0.)
            if NB > 6:
                e6 = tl.exp(l6 - m_max); terms += tl.where(col == 6, e6, 0.)
            if NB > 7:
                e7 = tl.exp(l7 - m_max); terms += tl.where(col == 7, e7, 0.)
            if NB > 8:
                e8 = tl.exp(l8 - m_max); terms += tl.where(col == 8, e8, 0.)
            if NB > 9:
                e9 = tl.exp(l9 - m_max); terms += tl.where(col == 9, e9, 0.)
            if NB > 10:
                e10 = tl.exp(l10 - m_max); terms += tl.where(col == 10, e10, 0.)
            if NB > 11:
                e11 = tl.exp(l11 - m_max); terms += tl.where(col == 11, e11, 0.)

            denom = tl.sum(terms, axis=0)
            pp = ep / denom
            prob_base = PROBS_ptr + row * stride_probn
            tl.store(prob_base + NB, pp)
            out = pp * vp
            if NB > 0:
                pr0 = e0 / denom; tl.store(prob_base + 0, pr0); out += pr0 * b0
            if NB > 1:
                pr1 = e1 / denom; tl.store(prob_base + 1, pr1); out += pr1 * b1
            if NB > 2:
                pr2 = e2 / denom; tl.store(prob_base + 2, pr2); out += pr2 * b2
            if NB > 3:
                pr3 = e3 / denom; tl.store(prob_base + 3, pr3); out += pr3 * b3
            if NB > 4:
                pr4 = e4 / denom; tl.store(prob_base + 4, pr4); out += pr4 * b4
            if NB > 5:
                pr5 = e5 / denom; tl.store(prob_base + 5, pr5); out += pr5 * b5
            if NB > 6:
                pr6 = e6 / denom; tl.store(prob_base + 6, pr6); out += pr6 * b6
            if NB > 7:
                pr7 = e7 / denom; tl.store(prob_base + 7, pr7); out += pr7 * b7
            if NB > 8:
                pr8 = e8 / denom; tl.store(prob_base + 8, pr8); out += pr8 * b8
            if NB > 9:
                pr9 = e9 / denom; tl.store(prob_base + 9, pr9); out += pr9 * b9
            if NB > 10:
                pr10 = e10 / denom; tl.store(prob_base + 10, pr10); out += pr10 * b10
            if NB > 11:
                pr11 = e11 / denom; tl.store(prob_base + 11, pr11); out += pr11 * b11

            if FUSE_LN:
                rstd_m = tl.rsqrt(tl.sum(out * out, axis=0) * inv_d + eps)
                tl.store(RSTD_M_ptr + row, rstd_m)
                y = (out * rstd_m) * ln_w
                tl.store(Y_ptr + row * stride_yn + offs_d, y, mask=mask_d)
            else:
                tl.store(Y_ptr + row * stride_yn + offs_d, out, mask=mask_d)
