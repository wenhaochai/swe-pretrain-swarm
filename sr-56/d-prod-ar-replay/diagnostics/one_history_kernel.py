"""Research-only single-query backward with ordered feature dots and padded depth mean."""
import triton
import triton.language as tl
from one_padded_kernel import _ordered_dot


@triton.jit
def _ar1_history_bwd(
    DY_ptr, P_ptr, Q_ptr, W_ptr,
    B0_ptr, B1_ptr, B2_ptr, B3_ptr, B4_ptr, B5_ptr,
    B6_ptr, B7_ptr, B8_ptr, B9_ptr, B10_ptr, B11_ptr,
    RSTD_P_ptr, PROBS_ptr, RSTD_M_ptr,
    DP_ptr, DQ_PART_ptr, DW_PART_ptr,
    DB0_ptr, DB1_ptr, DB2_ptr, DB3_ptr, DB4_ptr, DB5_ptr,
    DB6_ptr, DB7_ptr, DB8_ptr, DB9_ptr, DB10_ptr, DB11_ptr,
    stride_dyn, stride_pn, stride_bn, stride_probn, stride_dpn, stride_dbn,
    N, D: tl.constexpr, scale,
    NB: tl.constexpr,
    FUSE_LN: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
    STATE_TILES: tl.constexpr = False,
    PARTIAL_MODE: tl.constexpr = 0,
):
    pid = tl.program_id(0)
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D
    inv_d = 1.0 / D

    q_raw = tl.load(Q_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    q_scaled = q_raw * scale
    dq_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
    if FUSE_LN:
        ln_w = tl.load(W_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        dw_acc = tl.zeros([BLOCK_D], dtype=tl.float32)

    if STATE_TILES:
        tl.static_assert(ROWS_PER_CTA == 8)
        if NB > 0: a0 = tl.full((BLOCK_D,), 0., tl.float32)
        if NB > 1: a1 = tl.full((BLOCK_D,), 0., tl.float32)
        if NB > 2: a2 = tl.full((BLOCK_D,), 0., tl.float32)
        if NB > 3: a3 = tl.full((BLOCK_D,), 0., tl.float32)
        if NB > 4: a4 = tl.full((BLOCK_D,), 0., tl.float32)
        if NB > 5: a5 = tl.full((BLOCK_D,), 0., tl.float32)
        if NB > 6: a6 = tl.full((BLOCK_D,), 0., tl.float32)
        if NB > 7: a7 = tl.full((BLOCK_D,), 0., tl.float32)
        if NB > 8: a8 = tl.full((BLOCK_D,), 0., tl.float32)
        if NB > 9: a9 = tl.full((BLOCK_D,), 0., tl.float32)
        if NB > 10: a10 = tl.full((BLOCK_D,), 0., tl.float32)
        if NB > 11: a11 = tl.full((BLOCK_D,), 0., tl.float32)

    row0 = pid.to(tl.int64) * ROWS_PER_CTA
    for r in range(ROWS_PER_CTA):
        row = row0 + r
        if row < N:
            p_raw = tl.load(P_ptr + row * stride_pn + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            rstd_p = tl.load(RSTD_P_ptr + row).to(tl.float32)
            vp = p_raw * rstd_p
            dy = tl.load(DY_ptr + row * stride_dyn + offs_d, mask=mask_d, other=0.0).to(tl.float32)

            prob_base = PROBS_ptr + row * stride_probn
            pp = tl.load(prob_base + NB).to(tl.float32)
            b_off = row * stride_bn + offs_d
            if NB > 0:
                b0 = tl.load(B0_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                pr0 = tl.load(prob_base + 0).to(tl.float32)
            if NB > 1:
                b1 = tl.load(B1_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                pr1 = tl.load(prob_base + 1).to(tl.float32)
            if NB > 2:
                b2 = tl.load(B2_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                pr2 = tl.load(prob_base + 2).to(tl.float32)
            if NB > 3:
                b3 = tl.load(B3_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                pr3 = tl.load(prob_base + 3).to(tl.float32)
            if NB > 4:
                b4 = tl.load(B4_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                pr4 = tl.load(prob_base + 4).to(tl.float32)
            if NB > 5:
                b5 = tl.load(B5_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                pr5 = tl.load(prob_base + 5).to(tl.float32)
            if NB > 6:
                b6 = tl.load(B6_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                pr6 = tl.load(prob_base + 6).to(tl.float32)
            if NB > 7:
                b7 = tl.load(B7_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                pr7 = tl.load(prob_base + 7).to(tl.float32)
            if NB > 8:
                b8 = tl.load(B8_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                pr8 = tl.load(prob_base + 8).to(tl.float32)
            if NB > 9:
                b9 = tl.load(B9_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                pr9 = tl.load(prob_base + 9).to(tl.float32)
            if NB > 10:
                b10 = tl.load(B10_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                pr10 = tl.load(prob_base + 10).to(tl.float32)
            if NB > 11:
                b11 = tl.load(B11_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                pr11 = tl.load(prob_base + 11).to(tl.float32)

            if FUSE_LN:
                m_vec = pp * vp
                if NB > 0: m_vec += pr0 * b0
                if NB > 1: m_vec += pr1 * b1
                if NB > 2: m_vec += pr2 * b2
                if NB > 3: m_vec += pr3 * b3
                if NB > 4: m_vec += pr4 * b4
                if NB > 5: m_vec += pr5 * b5
                if NB > 6: m_vec += pr6 * b6
                if NB > 7: m_vec += pr7 * b7
                if NB > 8: m_vec += pr8 * b8
                if NB > 9: m_vec += pr9 * b9
                if NB > 10: m_vec += pr10 * b10
                if NB > 11: m_vec += pr11 * b11
                rstd_m = tl.load(RSTD_M_ptr + row).to(tl.float32)
                m_hat = m_vec * rstd_m
                dw_acc += dy * m_hat
                dy_w = dy * ln_w
                c_m = tl.sum(dy_w * m_hat, axis=0) * inv_d
                dm = rstd_m * (dy_w - c_m * m_hat)
            else:
                dm = dy

            gp = _ordered_dot(dm, vp, BLOCK_D)
            width: tl.constexpr = triton.next_power_of_2(max(2, NB + 1))
            col = tl.arange(0, width)
            terms = tl.where(col == NB, pp * gp, 0.)
            if NB > 0:
                g0 = _ordered_dot(dm, b0, BLOCK_D)
                terms += tl.where(col == 0, pr0 * g0, 0.)
            if NB > 1:
                g1 = _ordered_dot(dm, b1, BLOCK_D)
                terms += tl.where(col == 1, pr1 * g1, 0.)
            if NB > 2:
                g2 = _ordered_dot(dm, b2, BLOCK_D)
                terms += tl.where(col == 2, pr2 * g2, 0.)
            if NB > 3:
                g3 = _ordered_dot(dm, b3, BLOCK_D)
                terms += tl.where(col == 3, pr3 * g3, 0.)
            if NB > 4:
                g4 = _ordered_dot(dm, b4, BLOCK_D)
                terms += tl.where(col == 4, pr4 * g4, 0.)
            if NB > 5:
                g5 = _ordered_dot(dm, b5, BLOCK_D)
                terms += tl.where(col == 5, pr5 * g5, 0.)
            if NB > 6:
                g6 = _ordered_dot(dm, b6, BLOCK_D)
                terms += tl.where(col == 6, pr6 * g6, 0.)
            if NB > 7:
                g7 = _ordered_dot(dm, b7, BLOCK_D)
                terms += tl.where(col == 7, pr7 * g7, 0.)
            if NB > 8:
                g8 = _ordered_dot(dm, b8, BLOCK_D)
                terms += tl.where(col == 8, pr8 * g8, 0.)
            if NB > 9:
                g9 = _ordered_dot(dm, b9, BLOCK_D)
                terms += tl.where(col == 9, pr9 * g9, 0.)
            if NB > 10:
                g10 = _ordered_dot(dm, b10, BLOCK_D)
                terms += tl.where(col == 10, pr10 * g10, 0.)
            if NB > 11:
                g11 = _ordered_dot(dm, b11, BLOCK_D)
                terms += tl.where(col == 11, pr11 * g11, 0.)
            g_bar = tl.sum(terms, axis=0)

            dlp = pp * (gp - g_bar)
            if STATE_TILES: dq_acc += dlp * vp
            else: dq_row = dlp * vp
            db_off = row * stride_dbn + offs_d
            if NB > 0:
                dl0 = pr0 * (g0 - g_bar)
                if STATE_TILES: a0 += dl0 * b0
                else: dq_row += dl0 * b0
                tl.store(DB0_ptr + db_off, pr0 * dm + dl0 * q_scaled, mask=mask_d)
            if NB > 1:
                dl1 = pr1 * (g1 - g_bar)
                if STATE_TILES: a1 += dl1 * b1
                else: dq_row += dl1 * b1
                tl.store(DB1_ptr + db_off, pr1 * dm + dl1 * q_scaled, mask=mask_d)
            if NB > 2:
                dl2 = pr2 * (g2 - g_bar)
                if STATE_TILES: a2 += dl2 * b2
                else: dq_row += dl2 * b2
                tl.store(DB2_ptr + db_off, pr2 * dm + dl2 * q_scaled, mask=mask_d)
            if NB > 3:
                dl3 = pr3 * (g3 - g_bar)
                if STATE_TILES: a3 += dl3 * b3
                else: dq_row += dl3 * b3
                tl.store(DB3_ptr + db_off, pr3 * dm + dl3 * q_scaled, mask=mask_d)
            if NB > 4:
                dl4 = pr4 * (g4 - g_bar)
                if STATE_TILES: a4 += dl4 * b4
                else: dq_row += dl4 * b4
                tl.store(DB4_ptr + db_off, pr4 * dm + dl4 * q_scaled, mask=mask_d)
            if NB > 5:
                dl5 = pr5 * (g5 - g_bar)
                if STATE_TILES: a5 += dl5 * b5
                else: dq_row += dl5 * b5
                tl.store(DB5_ptr + db_off, pr5 * dm + dl5 * q_scaled, mask=mask_d)
            if NB > 6:
                dl6 = pr6 * (g6 - g_bar)
                if STATE_TILES: a6 += dl6 * b6
                else: dq_row += dl6 * b6
                tl.store(DB6_ptr + db_off, pr6 * dm + dl6 * q_scaled, mask=mask_d)
            if NB > 7:
                dl7 = pr7 * (g7 - g_bar)
                if STATE_TILES: a7 += dl7 * b7
                else: dq_row += dl7 * b7
                tl.store(DB7_ptr + db_off, pr7 * dm + dl7 * q_scaled, mask=mask_d)
            if NB > 8:
                dl8 = pr8 * (g8 - g_bar)
                if STATE_TILES: a8 += dl8 * b8
                else: dq_row += dl8 * b8
                tl.store(DB8_ptr + db_off, pr8 * dm + dl8 * q_scaled, mask=mask_d)
            if NB > 9:
                dl9 = pr9 * (g9 - g_bar)
                if STATE_TILES: a9 += dl9 * b9
                else: dq_row += dl9 * b9
                tl.store(DB9_ptr + db_off, pr9 * dm + dl9 * q_scaled, mask=mask_d)
            if NB > 10:
                dl10 = pr10 * (g10 - g_bar)
                if STATE_TILES: a10 += dl10 * b10
                else: dq_row += dl10 * b10
                tl.store(DB10_ptr + db_off, pr10 * dm + dl10 * q_scaled, mask=mask_d)
            if NB > 11:
                dl11 = pr11 * (g11 - g_bar)
                if STATE_TILES: a11 += dl11 * b11
                else: dq_row += dl11 * b11
                tl.store(DB11_ptr + db_off, pr11 * dm + dl11 * q_scaled, mask=mask_d)

            if not STATE_TILES: dq_acc += dq_row * scale
            dvp = pp * dm + dlp * q_scaled
            if PARTIAL_MODE == 2:
                sp = _ordered_dot(vp, q_raw, BLOCK_D)
                c_p = (pp * gp + dlp * sp * scale) / D
            elif PARTIAL_MODE == 1:
                c_p = _ordered_dot(dvp, vp, BLOCK_D) * inv_d
            else:
                c_p = tl.sum(dvp * vp, axis=0) * inv_d
            dp = rstd_p * (dvp - c_p * vp)
            tl.store(DP_ptr + row * stride_dpn + offs_d, dp, mask=mask_d)

    if STATE_TILES:
        if NB > 0: dq_acc += a0
        if NB > 1: dq_acc += a1
        if NB > 2: dq_acc += a2
        if NB > 3: dq_acc += a3
        if NB > 4: dq_acc += a4
        if NB > 5: dq_acc += a5
        if NB > 6: dq_acc += a6
        if NB > 7: dq_acc += a7
        if NB > 8: dq_acc += a8
        if NB > 9: dq_acc += a9
        if NB > 10: dq_acc += a10
        if NB > 11: dq_acc += a11
        dq_acc *= scale
    tl.store(DQ_PART_ptr + pid.to(tl.int64) * D + offs_d, dq_acc, mask=mask_d)
    if FUSE_LN:
        tl.store(DW_PART_ptr + pid.to(tl.int64) * D + offs_d, dw_acc, mask=mask_d)
