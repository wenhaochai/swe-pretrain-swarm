"""Zero-scratch SM90 Triton in-place softcap + pre-bias `ChunkedCE` for Inkling 2 Mini (Group D, sr-54, issue #11c8876).

Drop-in superset of `inkling_inplace_ce` (`#cf29eb9`) supporting both:
1. Stock `/opt/start/arch/inkling_2_mini/train.py::ChunkedCE` (`6` args: `h, W32, tgt, w, chunk, gW_out`), and
2. Softcapped pre-bias `ChunkedCE` (`sr-51/inkling2-prebias-fused`, `#33e57c7`, official `Inkling-2-Mini` `tanh30`,
   `sr-50` `nanotb/285` `asym23`, `sr-65` `#eabd868`, `sr-56` `#7a8cb4e` log-marginal prior `b_v`):
   - `"linear"` (`MODE=0`): `logits = raw * scale + b_v`, `d(logits)/d(raw) = scale`
   - `"tanh30"` / `"tanh"` (`MODE=1`): `t = tanh(raw / cap)`, `logits = cap * t + b_v`, `d(logits)/d(raw) = 1 - t^2`
   - `"asym23"` / `"asym_sigmoid"` (`MODE=2`): `u = sigmoid((raw + shift) * inv_temp)`,
     `logits = cap * u + b_v`, `d(logits)/d(raw) = (cap * inv_temp) * u * (1 - u)`
   plus optional `z_loss` (`z_loss * lse^2`) and optional deterministic zero-atomic `dbias` (`dbias_out` or `bias.requires_grad`).

Usage:
    import train as T, inkling_softcap_ce
    inkling_softcap_ce.patch(T)   # auto-handles both 6-arg stock and 8+-arg softcap+prebias ChunkedCE
"""
from __future__ import annotations

import os
import torch

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False


MODE_LINEAR = 0
MODE_TANH = 1
MODE_ASYM_SIGMOID = 2

SMALL_CFG = (256, 4, 2)       # (BLOCK_V, num_warps, num_stages) for V <= 512
LARGE_CFG = (4096, 16, 2)     # (BLOCK_V, num_warps, num_stages) for V > 512 on Hopper SM90 (64 B warp-reduce SMEM, 0 spills)
DBIAS_ROW_CFG = (2048, 16, 1) # (BLOCK_V, num_warps, num_stages) for 3-pass dbias fwd_lse/bwd_inplace (32-40 regs, 0 spills)
INTERP_CFG = (512, 4, 1)      # Fast Python AST tile size when TRITON_INTERPRET=1
DBIAS_CFG = (256, 128, 4, 2)  # (BLOCK_V_DB, GROUP_M, num_warps, num_stages) for deterministic per-group dbias reduction


def _use_triton(t: torch.Tensor) -> bool:
    return _HAS_TRITON and (t.is_cuda or os.environ.get("TRITON_INTERPRET") == "1")


def parse_head_spec(
    head_mode: str | None = "linear",
    *,
    cap: float | None = None,
    shift: float | None = None,
    inv_temp: float | None = None,
    scale: float = 1.0,
) -> tuple[int, float, float, float, float, float]:
    """Return `(mode_id, cap_f, shift_f, inv_temp_f, jac_scale_f, scale_f)` as exact Python floats."""
    hm = "linear" if head_mode is None else str(head_mode).strip().lower()
    if hm == "linear":
        s = float(scale)
        return (MODE_LINEAR, 0.0, 0.0, 0.0, s, s)
    if hm.startswith("linear:"):
        s = float(hm.split(":", 1)[1])
        return (MODE_LINEAR, 0.0, 0.0, 0.0, s, s)
    if hm == "tanh30":
        c = 30.0 if cap is None else float(cap)
        it = (1.0 / c) if inv_temp is None else float(inv_temp)
        js = 1.0 if inv_temp is None else float(c * it)
        return (MODE_TANH, c, 0.0, it, js, 1.0)
    if hm == "tanh" or hm.startswith("tanh:"):
        if hm.startswith("tanh:") and cap is None:
            c = float(hm.split(":", 1)[1])
        else:
            c = 30.0 if cap is None else float(cap)
        it = (1.0 / c) if inv_temp is None else float(inv_temp)
        js = 1.0 if inv_temp is None else float(c * it)
        return (MODE_TANH, c, 0.0, it, js, 1.0)
    if hm == "asym23":
        c = 23.0 if cap is None else float(cap)
        sh = 5.0 if shift is None else float(shift)
        it = (1.0 / 7.5) if inv_temp is None else float(inv_temp)
        js = (23.0 / 7.5) if (cap is None and inv_temp is None) else float(c * it)
        return (MODE_ASYM_SIGMOID, c, sh, it, js, 1.0)
    if hm in ("asym_sigmoid", "sigmoid") or hm.startswith("asym:"):
        if hm.startswith("asym:"):
            parts = hm.split(":")
            if len(parts) != 4:
                raise ValueError(f"Expected 'asym:<cap>:<shift>:<temp>', got {head_mode!r}")
            c = float(parts[1]) if cap is None else float(cap)
            sh = float(parts[2]) if shift is None else float(shift)
            temp = float(parts[3])
            it = (1.0 / temp) if inv_temp is None else float(inv_temp)
            js = (c / temp) if inv_temp is None else float(c * it)
        else:
            c = 23.0 if cap is None else float(cap)
            sh = 5.0 if shift is None else float(shift)
            it = (1.0 / 7.5) if inv_temp is None else float(inv_temp)
            js = float(c * it)
        return (MODE_ASYM_SIGMOID, c, sh, it, js, 1.0)
    raise ValueError(f"unknown head_mode: {head_mode!r}")


if _HAS_TRITON:
    @triton.jit
    def _fast_exact_tanh(z):
        az = tl.abs(z)
        e = tl.exp(-2.0 * az)
        mag = (1.0 - e) / (1.0 + e)
        z2 = z * z
        small = z * (1.0 - z2 * (0.3333333432674408 - 0.13333334028720856 * z2))
        return tl.where(az < 2.0e-2, small, tl.where(z >= 0.0, mag, -mag))

    @triton.jit
    def _fast_exact_sigmoid(z):
        az = tl.abs(z)
        e = tl.exp(-az)
        return tl.where(z >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))

    @triton.jit
    def _eval_logit(raw, b, cap, shift, inv_temp, scale_logit, MODE: tl.constexpr):
        if MODE == 0:
            return raw * scale_logit + b
        elif MODE == 1:
            t = _fast_exact_tanh(raw * inv_temp)
            return cap * t + b
        else:
            u = _fast_exact_sigmoid((raw + shift) * inv_temp)
            return cap * u + b

    @triton.jit
    def _eval_logit_and_jac(raw, b, cap, shift, inv_temp, jac_scale, scale_logit, MODE: tl.constexpr):
        if MODE == 0:
            return raw * scale_logit + b, scale_logit
        elif MODE == 1:
            t = _fast_exact_tanh(raw * inv_temp)
            return cap * t + b, jac_scale * (1.0 - t * t)
        else:
            u = _fast_exact_sigmoid((raw + shift) * inv_temp)
            return cap * u + b, jac_scale * u * (1.0 - u)

    @triton.jit
    def _softcap_inplace_ce_kernel(
        OUT_ptr, BIAS_ptr, TGT_ptr, W_VEC_ptr, INV_N_ptr, LOSS_ptr,
        stride_om, stride_b, stride_t, stride_w,
        V,
        cap, shift, inv_temp, jac_scale, scale_logit, z_loss,
        MODE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_ZLOSS: tl.constexpr,
        BLOCK_V: tl.constexpr,
        N_TILES: tl.constexpr,
    ):
        row = tl.program_id(0)
        row_ptr = OUT_ptr + row.to(tl.int64) * stride_om
        w_r = tl.load(W_VEC_ptr + row.to(tl.int64) * stride_w).to(tl.float32)
        tgt_r = tl.load(TGT_ptr + row.to(tl.int64) * stride_t).to(tl.int64)
        inv_n = tl.load(INV_N_ptr).to(tl.float32)
        row_scale = w_r * inv_n

        if w_r == 0.0:
            tl.store(LOSS_ptr + row, 0.0)
            neg_zero_tgt = (MODE != 0) or (scale_logit >= 0.0)
            for tile in tl.range(0, N_TILES, loop_unroll_factor=1):
                cols = tile * BLOCK_V + tl.arange(0, BLOCK_V)
                mask = cols < V
                z = tl.where((cols == tgt_r) & neg_zero_tgt, -0.0, 0.0)
                tl.store(row_ptr + cols, z.to(OUT_ptr.dtype.element_ty), mask=mask)
        else:
            m = -float("inf")
            d = 0.0
            for tile in tl.range(0, N_TILES, loop_unroll_factor=1):
                cols = tile * BLOCK_V + tl.arange(0, BLOCK_V)
                mask = cols < V
                raw = tl.load(row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                if HAS_BIAS:
                    b = tl.load(BIAS_ptr + cols.to(tl.int64) * stride_b, mask=mask, other=0.0).to(tl.float32)
                else:
                    b = 0.0
                lg = _eval_logit(raw, b, cap, shift, inv_temp, scale_logit, MODE)
                lg_masked = tl.where(mask, lg, -float("inf"))
                m_tile = tl.max(lg_masked, axis=0)
                m_new = tl.maximum(m, m_tile)
                alpha = tl.where(m == -float("inf"), 0.0, tl.exp(m - m_new))
                beta = tl.where(m_new == -float("inf"), 0.0, tl.exp(lg_masked - m_new))
                d = d * alpha + tl.sum(tl.where(mask, beta, 0.0), axis=0)
                m = m_new

            lse = m + tl.log(d)
            raw_t = tl.load(row_ptr + tgt_r).to(tl.float32)
            if HAS_BIAS:
                b_t = tl.load(BIAS_ptr + tgt_r * stride_b).to(tl.float32)
            else:
                b_t = 0.0
            tl_val = _eval_logit(raw_t, b_t, cap, shift, inv_temp, scale_logit, MODE)
            if HAS_ZLOSS:
                tl.store(LOSS_ptr + row, ((lse - tl_val) + z_loss * lse * lse) * w_r)
                p_mult = 1.0 + 2.0 * z_loss * lse
            else:
                tl.store(LOSS_ptr + row, (lse - tl_val) * w_r)
                p_mult = 1.0

            for tile in tl.range(0, N_TILES, loop_unroll_factor=1):
                cols = tile * BLOCK_V + tl.arange(0, BLOCK_V)
                mask = cols < V
                raw = tl.load(row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                if HAS_BIAS:
                    b = tl.load(BIAS_ptr + cols.to(tl.int64) * stride_b, mask=mask, other=0.0).to(tl.float32)
                else:
                    b = 0.0
                lg, jac = _eval_logit_and_jac(raw, b, cap, shift, inv_temp, jac_scale, scale_logit, MODE)
                dp = p_mult * tl.exp(lg - lse) - tl.where(cols == tgt_r, 1.0, 0.0)
                g_raw = dp * jac * row_scale
                tl.store(row_ptr + cols, g_raw.to(OUT_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _softcap_ce_fwd_lse_kernel(
        OUT_ptr, BIAS_ptr, TGT_ptr, W_VEC_ptr, LOSS_ptr, LSE_ptr,
        stride_om, stride_b, stride_t, stride_w,
        V,
        cap, shift, inv_temp, scale_logit, z_loss,
        MODE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_ZLOSS: tl.constexpr,
        BLOCK_V: tl.constexpr,
        N_TILES: tl.constexpr,
    ):
        """Pass-1 only (used when deterministic `dbias` reduction needs `raw` + `lse` before Pass-2 overwrite)."""
        row = tl.program_id(0)
        row_ptr = OUT_ptr + row.to(tl.int64) * stride_om
        w_r = tl.load(W_VEC_ptr + row.to(tl.int64) * stride_w).to(tl.float32)
        tgt_r = tl.load(TGT_ptr + row.to(tl.int64) * stride_t).to(tl.int64)

        if w_r == 0.0:
            tl.store(LOSS_ptr + row, 0.0)
            tl.store(LSE_ptr + row, 0.0)
        else:
            m = -float("inf")
            d = 0.0
            for tile in tl.range(0, N_TILES, loop_unroll_factor=1):
                cols = tile * BLOCK_V + tl.arange(0, BLOCK_V)
                mask = cols < V
                raw = tl.load(row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                if HAS_BIAS:
                    b = tl.load(BIAS_ptr + cols.to(tl.int64) * stride_b, mask=mask, other=0.0).to(tl.float32)
                else:
                    b = 0.0
                lg = _eval_logit(raw, b, cap, shift, inv_temp, scale_logit, MODE)
                lg_masked = tl.where(mask, lg, -float("inf"))
                m_tile = tl.max(lg_masked, axis=0)
                m_new = tl.maximum(m, m_tile)
                alpha = tl.where(m == -float("inf"), 0.0, tl.exp(m - m_new))
                beta = tl.where(m_new == -float("inf"), 0.0, tl.exp(lg_masked - m_new))
                d = d * alpha + tl.sum(tl.where(mask, beta, 0.0), axis=0)
                m = m_new

            lse = m + tl.log(d)
            raw_t = tl.load(row_ptr + tgt_r).to(tl.float32)
            if HAS_BIAS:
                b_t = tl.load(BIAS_ptr + tgt_r * stride_b).to(tl.float32)
            else:
                b_t = 0.0
            tl_val = _eval_logit(raw_t, b_t, cap, shift, inv_temp, scale_logit, MODE)
            if HAS_ZLOSS:
                tl.store(LOSS_ptr + row, ((lse - tl_val) + z_loss * lse * lse) * w_r)
            else:
                tl.store(LOSS_ptr + row, (lse - tl_val) * w_r)
            tl.store(LSE_ptr + row, lse)

    @triton.jit
    def _softcap_ce_dbias_part_kernel(
        OUT_ptr, BIAS_ptr, TGT_ptr, W_VEC_ptr, INV_N_ptr, LSE_ptr, DBIAS_PART_ptr,
        stride_om, stride_b, stride_t, stride_w, stride_dp,
        M, V,
        cap, shift, inv_temp, scale_logit, z_loss,
        MODE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_ZLOSS: tl.constexpr,
        BLOCK_V: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        """Deterministic zero-atomic per-row-group `dbias_part[pid_m, cols]` reduction."""
        pid_v = tl.program_id(0)
        pid_m = tl.program_id(1)
        cols = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
        mask = cols < V
        inv_n = tl.load(INV_N_ptr).to(tl.float32)
        if HAS_BIAS:
            b = tl.load(BIAS_ptr + cols.to(tl.int64) * stride_b, mask=mask, other=0.0).to(tl.float32)
        else:
            b = 0.0

        acc = tl.zeros((BLOCK_V,), dtype=tl.float32)
        r_start = pid_m * GROUP_M
        for r_off in tl.range(0, GROUP_M, loop_unroll_factor=1):
            r = r_start + r_off
            if r < M:
                w_r = tl.load(W_VEC_ptr + r.to(tl.int64) * stride_w).to(tl.float32)
                if w_r != 0.0:
                    tgt_r = tl.load(TGT_ptr + r.to(tl.int64) * stride_t).to(tl.int64)
                    lse = tl.load(LSE_ptr + r).to(tl.float32)
                    row_ptr = OUT_ptr + r.to(tl.int64) * stride_om
                    raw = tl.load(row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                    lg = _eval_logit(raw, b, cap, shift, inv_temp, scale_logit, MODE)
                    p_mult = (1.0 + 2.0 * z_loss * lse) if HAS_ZLOSS else 1.0
                    dp = p_mult * tl.exp(lg - lse) - tl.where(cols == tgt_r, 1.0, 0.0)
                    acc += tl.where(mask, dp * (w_r * inv_n), 0.0)

        tl.store(DBIAS_PART_ptr + pid_m.to(tl.int64) * stride_dp + cols, acc, mask=mask)

    @triton.jit
    def _softcap_ce_bwd_inplace_kernel(
        OUT_ptr, BIAS_ptr, TGT_ptr, W_VEC_ptr, INV_N_ptr, LSE_ptr,
        stride_om, stride_b, stride_t, stride_w,
        V,
        cap, shift, inv_temp, jac_scale, scale_logit, z_loss,
        MODE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_ZLOSS: tl.constexpr,
        BLOCK_V: tl.constexpr,
        N_TILES: tl.constexpr,
    ):
        """Pass-2 in-place `grad_raw` overwrite using precomputed `LSE_ptr`."""
        row = tl.program_id(0)
        row_ptr = OUT_ptr + row.to(tl.int64) * stride_om
        w_r = tl.load(W_VEC_ptr + row.to(tl.int64) * stride_w).to(tl.float32)
        tgt_r = tl.load(TGT_ptr + row.to(tl.int64) * stride_t).to(tl.int64)
        inv_n = tl.load(INV_N_ptr).to(tl.float32)
        row_scale = w_r * inv_n

        if w_r == 0.0:
            neg_zero_tgt = (MODE != 0) or (scale_logit >= 0.0)
            for tile in tl.range(0, N_TILES, loop_unroll_factor=1):
                cols = tile * BLOCK_V + tl.arange(0, BLOCK_V)
                mask = cols < V
                z = tl.where((cols == tgt_r) & neg_zero_tgt, -0.0, 0.0)
                tl.store(row_ptr + cols, z.to(OUT_ptr.dtype.element_ty), mask=mask)
        else:
            lse = tl.load(LSE_ptr + row).to(tl.float32)
            p_mult = (1.0 + 2.0 * z_loss * lse) if HAS_ZLOSS else 1.0
            for tile in tl.range(0, N_TILES, loop_unroll_factor=1):
                cols = tile * BLOCK_V + tl.arange(0, BLOCK_V)
                mask = cols < V
                raw = tl.load(row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                if HAS_BIAS:
                    b = tl.load(BIAS_ptr + cols.to(tl.int64) * stride_b, mask=mask, other=0.0).to(tl.float32)
                else:
                    b = 0.0
                lg, jac = _eval_logit_and_jac(raw, b, cap, shift, inv_temp, jac_scale, scale_logit, MODE)
                dp = p_mult * tl.exp(lg - lse) - tl.where(cols == tgt_r, 1.0, 0.0)
                g_raw = dp * jac * row_scale
                tl.store(row_ptr + cols, g_raw.to(OUT_ptr.dtype.element_ty), mask=mask)


def _cpu_softcap_rows(
    out: torch.Tensor,
    tgt: torch.Tensor,
    w: torch.Tensor,
    inv_n_t: torch.Tensor,
    bias: torch.Tensor | None,
    mode_id: int,
    cap: float,
    shift: float,
    inv_temp: float,
    jac_scale: float,
    scale_logit: float,
    z_loss: float,
    dbias_acc: torch.Tensor | None,
    sub_rows: int = 512,
) -> torch.Tensor:
    """Exact FP32 row-tiled softcap + pre-bias softmax-CE without `one_hot` allocation."""
    M, V = out.shape
    loss_sum = torch.zeros((), dtype=torch.float32, device=out.device)
    inv_n_f = inv_n_t.float()
    b_f = bias.float().unsqueeze(0) if bias is not None else None
    for r0 in range(0, M, sub_rows):
        r1 = min(r0 + sub_rows, M)
        raw = out[r0:r1].float()
        t_sub = tgt[r0:r1].long()
        w_sub = w[r0:r1].float()
        if mode_id == MODE_LINEAR:
            lg = raw * scale_logit if scale_logit != 1.0 else raw
            if b_f is not None:
                lg = lg + b_f if (scale_logit != 1.0) else raw.add(b_f)
            jac = None if scale_logit == 1.0 else scale_logit
        elif mode_id == MODE_TANH:
            t = torch.tanh(raw * inv_temp)
            lg = cap * t
            if b_f is not None:
                lg = lg + b_f
            jac = (1.0 - t * t) if jac_scale == 1.0 else (jac_scale * (1.0 - t * t))
        else:
            u = torch.sigmoid((raw + shift) * inv_temp)
            lg = cap * u
            if b_f is not None:
                lg = lg + b_f
            jac = jac_scale * u * (1.0 - u)

        lse = torch.logsumexp(lg, dim=-1)
        tl_val = lg.gather(1, t_sub[:, None]).squeeze(1)
        if z_loss != 0.0:
            loss_sum = loss_sum + (((lse - tl_val) + z_loss * lse * lse) * w_sub).sum()
            p_mult = (1.0 + 2.0 * z_loss * lse)[:, None]
        else:
            loss_sum = loss_sum + ((lse - tl_val) * w_sub).sum()
            p_mult = None

        lg.sub_(lse[:, None]).exp_()
        if p_mult is not None:
            lg.mul_(p_mult)
        lg.scatter_add_(1, t_sub[:, None], torch.full((r1 - r0, 1), -1.0, dtype=torch.float32, device=out.device))
        row_sc = (w_sub * inv_n_f)[:, None]
        if dbias_acc is not None:
            dbias_acc.add_((lg * row_sc).sum(dim=0))
        if jac is not None:
            lg.mul_(jac)
        lg.mul_(row_sc)
        out[r0:r1].copy_(lg.to(out.dtype))
    return loss_sum


def inplace_softcap_ce_(
    out: torch.Tensor,
    tgt: torch.Tensor,
    w: torch.Tensor,
    inv_n: torch.Tensor | float,
    bias: torch.Tensor | None = None,
    head_mode: str | None = "linear",
    *,
    cap: float | None = None,
    shift: float | None = None,
    inv_temp: float | None = None,
    scale: float = 1.0,
    z_loss: float = 0.0,
    dbias_acc: torch.Tensor | None = None,
) -> torch.Tensor:
    """In-place overwrite `out` (`[M, V]` raw `h @ W^T` -> `d(loss)/d(raw)` in `out.dtype`), returning FP32 loss sum."""
    M, V = out.shape
    if M == 0 or V == 0:
        return torch.zeros((), dtype=torch.float32, device=out.device)
    assert out.stride(-1) == 1, "out rows must be contiguous along vocabulary axis"
    if bias is not None:
        assert bias.ndim == 1 and bias.shape[0] == V, f"Expected bias shape ({V},), got {tuple(bias.shape)}"

    mode_id, cap_f, shift_f, inv_temp_f, jac_scale_f, scale_f = parse_head_spec(
        head_mode, cap=cap, shift=shift, inv_temp=inv_temp, scale=scale
    )
    z_loss_f = float(z_loss)
    inv_n_t = inv_n if isinstance(inv_n, torch.Tensor) else torch.tensor(float(inv_n), dtype=torch.float32, device=out.device)
    if inv_n_t.ndim > 0:
        inv_n_t = inv_n_t.reshape(())

    if not _use_triton(out):
        return _cpu_softcap_rows(
            out, tgt, w, inv_n_t, bias,
            mode_id, cap_f, shift_f, inv_temp_f, jac_scale_f, scale_f, z_loss_f, dbias_acc,
        )

    if V <= 512:
        bv, nw, ns = SMALL_CFG
    elif not out.is_cuda:
        bv, nw, ns = INTERP_CFG
    else:
        bv, nw, ns = LARGE_CFG
    n_tiles = triton.cdiv(V, bv)
    has_bias = bias is not None
    has_zloss = z_loss_f != 0.0
    bias_ptr = bias if has_bias else out
    stride_b = bias.stride(0) if has_bias else 0

    loss_vec = torch.empty((M,), dtype=torch.float32, device=out.device)
    if dbias_acc is None:
        _softcap_inplace_ce_kernel[(M,)](
            out, bias_ptr, tgt, w, inv_n_t, loss_vec,
            out.stride(0), stride_b, tgt.stride(0), w.stride(0),
            V,
            cap_f, shift_f, inv_temp_f, jac_scale_f, scale_f, z_loss_f,
            MODE=mode_id, HAS_BIAS=has_bias, HAS_ZLOSS=has_zloss,
            BLOCK_V=bv, N_TILES=n_tiles, num_warps=nw, num_stages=ns,
        )
        return loss_vec.sum()

    # Deterministic zero-atomic `dbias` path when `dbias_acc` is requested:
    bv_r, nw_r, ns_r = SMALL_CFG if V <= 512 else (INTERP_CFG if not out.is_cuda else DBIAS_ROW_CFG)
    n_tiles_r = triton.cdiv(V, bv_r)
    lse_vec = torch.empty((M,), dtype=torch.float32, device=out.device)
    _softcap_ce_fwd_lse_kernel[(M,)](
        out, bias_ptr, tgt, w, loss_vec, lse_vec,
        out.stride(0), stride_b, tgt.stride(0), w.stride(0),
        V,
        cap_f, shift_f, inv_temp_f, scale_f, z_loss_f,
        MODE=mode_id, HAS_BIAS=has_bias, HAS_ZLOSS=has_zloss,
        BLOCK_V=bv_r, N_TILES=n_tiles_r, num_warps=nw_r, num_stages=ns_r,
    )
    bv_db, gm_db, nw_db, ns_db = DBIAS_CFG if out.is_cuda else (256, 32, 4, 1)
    n_gm = triton.cdiv(M, gm_db)
    n_bv = triton.cdiv(V, bv_db)
    dbias_part = torch.empty((n_gm, V), dtype=torch.float32, device=out.device)
    _softcap_ce_dbias_part_kernel[(n_bv, n_gm)](
        out, bias_ptr, tgt, w, inv_n_t, lse_vec, dbias_part,
        out.stride(0), stride_b, tgt.stride(0), w.stride(0), dbias_part.stride(0),
        M, V,
        cap_f, shift_f, inv_temp_f, scale_f, z_loss_f,
        MODE=mode_id, HAS_BIAS=has_bias, HAS_ZLOSS=has_zloss,
        BLOCK_V=bv_db, GROUP_M=gm_db, num_warps=nw_db, num_stages=ns_db,
    )
    dbias_acc.add_(dbias_part.sum(dim=0))
    del dbias_part
    _softcap_ce_bwd_inplace_kernel[(M,)](
        out, bias_ptr, tgt, w, inv_n_t, lse_vec,
        out.stride(0), stride_b, tgt.stride(0), w.stride(0),
        V,
        cap_f, shift_f, inv_temp_f, jac_scale_f, scale_f, z_loss_f,
        MODE=mode_id, HAS_BIAS=has_bias, HAS_ZLOSS=has_zloss,
        BLOCK_V=bv_r, N_TILES=n_tiles_r, num_warps=nw_r, num_stages=ns_r,
    )
    return loss_vec.sum()


def ce_chunk_softcap(
    h: torch.Tensor,
    W: torch.Tensor,
    tgt: torch.Tensor,
    w: torch.Tensor,
    inv_n: torch.Tensor | float,
    out: torch.Tensor,
    bias: torch.Tensor | None = None,
    head_mode: str | None = "linear",
    *,
    cap: float | None = None,
    shift: float | None = None,
    inv_temp: float | None = None,
    scale: float = 1.0,
    z_loss: float = 0.0,
    dbias_acc: torch.Tensor | None = None,
) -> torch.Tensor:
    """Drop-in replacement for both 6-arg stock `_ce_chunk` and 8-arg softcap+prebias `_ce_chunk` (`0 B` logits scratch)."""
    M = h.shape[0]
    if M == 0:
        return torch.zeros((), dtype=torch.float32, device=h.device)
    if h.dtype == out.dtype and W.dtype == out.dtype and out.stride(-1) == 1:
        torch.mm(h, W.t(), out=out)
        return inplace_softcap_ce_(
            out, tgt, w, inv_n, bias=bias, head_mode=head_mode,
            cap=cap, shift=shift, inv_temp=inv_temp, scale=scale,
            z_loss=z_loss, dbias_acc=dbias_acc,
        )
    # Mixed-dtype fallback (e.g. FP32 h/W into BF16 out)
    raw = (h @ W.t()).float()
    inv_n_t = inv_n if isinstance(inv_n, torch.Tensor) else torch.tensor(float(inv_n), dtype=torch.float32, device=h.device)
    if inv_n_t.ndim > 0:
        inv_n_t = inv_n_t.reshape(())
    mode_id, cap_f, shift_f, inv_temp_f, jac_scale_f, scale_f = parse_head_spec(
        head_mode, cap=cap, shift=shift, inv_temp=inv_temp, scale=scale
    )
    loss = _cpu_softcap_rows(
        raw, tgt, w, inv_n_t, bias,
        mode_id, cap_f, shift_f, inv_temp_f, jac_scale_f, scale_f, float(z_loss), dbias_acc,
        sub_rows=max(M, 1),
    )
    out.copy_(raw.to(out.dtype))
    return loss


class SoftcapChunkedCE(torch.autograd.Function):
    """Unified zero-scratch `ChunkedCE` supporting:
    - 6-arg stock: `apply(h, W32, tgt, w, chunk, gW_out)`
    - 8-arg pre-bias softcap (`sr-51`): `apply(h, W32, tgt, w, chunk, gW_out, bias, head_mode)`
    - 9/10-arg trainable bias / z_loss: `apply(h, W32, tgt, w, chunk, gW_out, bias, head_mode, dbias_out, z_loss)`
      (also returns `dbias` via autograd when `bias` is a Tensor with `requires_grad=True`).
    """

    @staticmethod
    def forward(ctx, h, W32, tgt, w, chunk, gW_out, *extra):
        bias = extra[0] if len(extra) >= 1 else None
        head_mode = extra[1] if len(extra) >= 2 else "linear"
        dbias_out = extra[2] if len(extra) >= 3 else None
        z_loss = float(extra[3]) if len(extra) >= 4 else 0.0

        need_bias_grad = isinstance(bias, torch.Tensor) and bias.requires_grad
        dbias_acc = None
        if dbias_out is not None or need_bias_grad:
            dbias_acc = torch.zeros((W32.shape[0],), dtype=torch.float32, device=h.device)

        W = W32.to(torch.bfloat16)
        inv_n = 1.0 / w.sum().clamp(min=1.0)
        g = torch.empty(h.shape[0], W.shape[0], dtype=torch.bfloat16, device=h.device)
        loss = torch.zeros((), device=h.device, dtype=torch.float32)
        for i in range(0, h.shape[0], chunk):
            loss += ce_chunk_softcap(
                h[i:i + chunk], W, tgt[i:i + chunk], w[i:i + chunk], inv_n, g[i:i + chunk],
                bias=bias, head_mode=head_mode, z_loss=z_loss, dbias_acc=dbias_acc,
            )
        gW_out.copy_(g.t() @ h)
        gh = g @ W
        del g

        if dbias_out is not None and dbias_acc is not None:
            dbias_out.copy_(dbias_acc.to(dbias_out.dtype))

        ctx.n_extra = len(extra)
        ctx.need_bias_grad = need_bias_grad
        ctx.bias_dtype = bias.dtype if need_bias_grad else None
        if need_bias_grad:
            ctx.save_for_backward(gh, dbias_acc)
        else:
            ctx.save_for_backward(gh)
        return loss * inv_n

    @staticmethod
    def backward(ctx, go):
        if ctx.need_bias_grad:
            gh, dbias_acc = ctx.saved_tensors
            gb = (dbias_acc * go.float()).to(ctx.bias_dtype)
        else:
            (gh,) = ctx.saved_tensors
            gb = None
        extra_grads = [None] * ctx.n_extra
        if ctx.n_extra >= 1 and ctx.need_bias_grad:
            extra_grads[0] = gb
        return (gh * go.to(gh.dtype), None, None, None, None, None, *extra_grads)


# Backwards-compatible aliases with `inkling_inplace_ce`
inplace_softmax_ce_ = inplace_softcap_ce_
ce_chunk_inplace = ce_chunk_softcap
InplaceChunkedCE = SoftcapChunkedCE


def patch(T):
    """Patch `train.py` module `T` in place (works on both stock 6-arg and `sr-51` 8-arg `ChunkedCE` modules)."""
    T._ce_chunk = ce_chunk_softcap
    T._ce_chunk_c = ce_chunk_softcap
    T.ChunkedCE = SoftcapChunkedCE
    return T
