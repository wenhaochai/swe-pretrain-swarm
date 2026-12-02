"""Fused In-Tile Inkling Attention + Factorized 16-Scale Bernstein-Laplace 32K Lag Basis (`sr-07` Group A + Group D).

Builds on `sr-72/d-inkling-attn/inkling_attn_fused.py` (`a58d218`) with:
  1. Separate SM90-tuned forward `FWD_TILE = (64, 64, 8, 2)` and backward `BWD_TILE = (32, 64, 8, 2)` tiles + BF16
     TensorCore `dt.to(r.dtype)` relative-lag adjoints + rolled GQA loop in `_bwd_dkv_kernel` + SSA-clean gradient
     scope (`pseg2` / `pm2`), cutting backward shared memory from `94.2 KB -> ~32 KB` and eliminating SM90 stack spills.
  2. Hoisted per-window `_block_bounds` (`precompute_attn_bounds` called twice per `hidden()` inside `build_doc_meta`
     instead of `24x` in forward + `24x` in backward).
  3. Factorized 16-Scale Bernstein-Laplace 32K Relative Lag Bias (`USE_LAPLACE=True`, `NB_LAP=16`) for global full-32K
     attention visits (`NoPE`):
       - Alongside the verbatim `0..1023` 1-token `RelLag-1024` table, each query head projects `rel_states[t, h, d_rel]`
         onto `16` log-spaced multi-horizon exponential basis functions `phi_b(m - n) = exp(-(m - n) / tau_b)` spanning
         `tau_b in [256, 65536]` tokens (`b = 0..15`).
       - `exp(-(m - n) / tau_b) = exp(-(m - (n0 + BN - 1)) / tau_b) * exp(-((BN - 1) - (n - n0)) / tau_b)` factors to
         exact rank-`16` across every `BM x BN` Triton tile, where `C[b, ni] = exp(-(BN - 1 - ni) / tau_b)` is hoisted
         OUTSIDE the tile loop (`in [0.781, 1.0]`) and `m - (n0 + BN - 1) >= -(BN - 1)` everywhere in the causal region
         (`exp <= 1.279`, overflow-impossible at any context length).
       - Forward adds one `[BM, 16] x [16, BN]` `tl.dot` per tile; `_bwd_dq_kernel` accumulates exact `dw_lap` via one
         atomics-free `[BM, BN] x [BN, 16]` `tl.dot` per tile (`0` extra HBM tensors).
"""
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False

NB_LAPLACE = 16
LAPLACE_TAU_MIN = 256.0
LAPLACE_TAU_MAX = 65536.0

_INV_TAU_CACHE: dict[tuple[torch.device, int], torch.Tensor] = {}


def get_laplace_inv_tau(device: torch.device, nb: int = NB_LAPLACE) -> torch.Tensor:
    key = (device, int(nb))
    t = _INV_TAU_CACHE.get(key)
    if t is None:
        idx = torch.arange(nb, dtype=torch.float64)
        ratio = LAPLACE_TAU_MAX / LAPLACE_TAU_MIN
        taus = LAPLACE_TAU_MIN * (ratio ** (idx / max(1, nb - 1)))
        t = (1.0 / taus).to(dtype=torch.float32, device=device).contiguous()
        _INV_TAU_CACHE[key] = t
    return t


if _HAS_TRITON:
    @triton.jit
    def _tile_bias_fwd(r, P_ptr, m0, n0, REL: tl.constexpr, DR: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                       LAGW: tl.constexpr):
        base = m0 - n0 - (BN - 1)
        offs_l = tl.arange(0, LAGW)
        lag = base + offs_l
        pm = (lag >= 0) & (lag < REL) & (offs_l < (BM + BN - 1))
        offs_c = tl.arange(0, DR)
        pseg = tl.load(P_ptr + lag[None, :] * DR + offs_c[:, None], mask=pm[None, :], other=0.0)
        t = tl.dot(r, pseg.to(r.dtype))
        idx = tl.arange(0, BM)[:, None] - tl.arange(0, BN)[None, :] + (BN - 1)
        return tl.gather(t, idx, axis=1)

    @triton.jit
    def _fwd_kernel(Q, K, V, R, P, WL, INV_TAU, SINK, DS, KVLO, KVHI, OUT, LSE,
                    sqn, sqh, skn, skh, srn, srh, swn, swh, ssn, N, sm_scale,
                    GQA: tl.constexpr, HD: tl.constexpr, DR: tl.constexpr, REL: tl.constexpr, WINDOW: tl.constexpr,
                    IS_SLIDING: tl.constexpr, USE_LAPLACE: tl.constexpr, NB_LAP: tl.constexpr,
                    BM: tl.constexpr, BN: tl.constexpr, LAGW: tl.constexpr):
        pid_m = tl.program_id(0)
        pid_h = tl.program_id(1)
        kvh = pid_h // GQA
        m0 = pid_m * BM
        offs_m = m0 + tl.arange(0, BM)
        offs_d = tl.arange(0, HD)
        mask_m = offs_m < N
        ds_m = tl.load(DS + offs_m, mask=mask_m, other=N)
        q = tl.load(Q + offs_m[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :], mask=mask_m[:, None], other=0.0)
        r = tl.load(R + offs_m[:, None].to(tl.int64) * srn + pid_h * srh + tl.arange(0, DR)[None, :],
                    mask=mask_m[:, None], other=0.0)
        if USE_LAPLACE:
            offs_b = tl.arange(0, NB_LAP)
            w_lap = tl.load(
                WL + offs_m[:, None].to(tl.int64) * swn + pid_h * swh + offs_b[None, :],
                mask=mask_m[:, None], other=0.0,
            ).to(tl.float32)
            inv_t = tl.load(INV_TAU + offs_b).to(tl.float32)
            col_rem = ((BN - 1) - tl.arange(0, BN)).to(tl.float32)
            c_tile = tl.exp(-inv_t[:, None] * col_rem[None, :]).to(q.dtype)
        m_i = tl.load(SINK + offs_m.to(tl.int64) * ssn + pid_h, mask=mask_m, other=0.0).to(tl.float32)
        l_i = tl.full([BM], 1.0, dtype=tl.float32)
        acc = tl.zeros([BM, HD], dtype=tl.float32)
        lo = tl.load(KVLO + pid_m)
        hi = tl.load(KVHI + pid_m)
        for n0 in range(lo, hi, BN):
            offs_n = n0 + tl.arange(0, BN)
            mask_n = offs_n < hi
            k = tl.load(K + offs_n[:, None].to(tl.int64) * skn + kvh * skh + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            v = tl.load(V + offs_n[:, None].to(tl.int64) * skn + kvh * skh + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            qk = tl.dot(q, tl.trans(k)) * sm_scale
            dist = offs_m[:, None] - offs_n[None, :]
            valid = mask_m[:, None] & mask_n[None, :] & (offs_n[None, :] >= ds_m[:, None]) & (dist >= 0)
            if IS_SLIDING:
                valid = valid & (dist < WINDOW)
            if n0 + BN > m0 - REL + 1:
                bias = _tile_bias_fwd(r, P, m0, n0, REL, DR, BM, BN, LAGW)
                qk = qk + tl.where(dist < REL, bias, 0.0)
            if USE_LAPLACE:
                row_dm = (offs_m - (n0 + BN - 1)).to(tl.float32)
                a_tile = (w_lap * tl.exp(-row_dm[:, None] * inv_t[None, :])).to(q.dtype)
                qk = qk + tl.dot(a_tile, c_tile)
            qk = tl.where(valid, qk, -float("inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            alpha = tl.exp(m_i - m_ij)
            p = tl.exp(qk - m_ij[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_ij
        tl.store(OUT + offs_m[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :], (acc / l_i[:, None]).to(q.dtype),
                 mask=mask_m[:, None])
        tl.store(LSE + offs_m.to(tl.int64) * ssn + pid_h, m_i + tl.log(l_i), mask=mask_m)

    @triton.jit
    def _bwd_dq_kernel(Q, K, V, R, P, WL, INV_TAU, DO, LSE, DELTA, DS, KVLO, KVHI, DQ, DR_OUT, DPS, DWL,
                       sqn, sqh, skn, skh, srn, srh, swn, swh, ssn, N, sm_scale, n_slots,
                       GQA: tl.constexpr, HD: tl.constexpr, DR: tl.constexpr, REL: tl.constexpr, WINDOW: tl.constexpr,
                       IS_SLIDING: tl.constexpr, USE_LAPLACE: tl.constexpr, NB_LAP: tl.constexpr,
                       BM: tl.constexpr, BN: tl.constexpr, LAGW: tl.constexpr):
        pid_m = tl.program_id(0)
        pid_h = tl.program_id(1)
        kvh = pid_h // GQA
        m0 = pid_m * BM
        offs_m = m0 + tl.arange(0, BM)
        offs_d = tl.arange(0, HD)
        offs_c = tl.arange(0, DR)
        offs_l = tl.arange(0, LAGW)
        mask_m = offs_m < N
        ds_m = tl.load(DS + offs_m, mask=mask_m, other=N)
        q = tl.load(Q + offs_m[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :], mask=mask_m[:, None], other=0.0)
        do = tl.load(DO + offs_m[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :], mask=mask_m[:, None], other=0.0)
        r = tl.load(R + offs_m[:, None].to(tl.int64) * srn + pid_h * srh + offs_c[None, :], mask=mask_m[:, None], other=0.0)
        if USE_LAPLACE:
            offs_b = tl.arange(0, NB_LAP)
            w_lap = tl.load(
                WL + offs_m[:, None].to(tl.int64) * swn + pid_h * swh + offs_b[None, :],
                mask=mask_m[:, None], other=0.0,
            )
            inv_t = tl.load(INV_TAU + offs_b).to(tl.float32)
            dw_lap = tl.zeros([BM, NB_LAP], dtype=tl.float32)
        lse = tl.load(LSE + offs_m.to(tl.int64) * ssn + pid_h, mask=mask_m, other=0.0)
        delta = tl.load(DELTA + offs_m.to(tl.int64) * ssn + pid_h, mask=mask_m, other=0.0)
        dq = tl.zeros([BM, HD], dtype=tl.float32)
        dr = tl.zeros([BM, DR], dtype=tl.float32)
        slot = (pid_m * tl.num_programs(1) + pid_h) % n_slots
        lo = tl.load(KVLO + pid_m)
        hi = tl.load(KVHI + pid_m)
        for n0 in range(lo, hi, BN):
            offs_n = n0 + tl.arange(0, BN)
            mask_n = offs_n < hi
            k = tl.load(K + offs_n[:, None].to(tl.int64) * skn + kvh * skh + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            v = tl.load(V + offs_n[:, None].to(tl.int64) * skn + kvh * skh + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            qk = tl.dot(q, tl.trans(k)) * sm_scale
            dist = offs_m[:, None] - offs_n[None, :]
            valid = mask_m[:, None] & mask_n[None, :] & (offs_n[None, :] >= ds_m[:, None]) & (dist >= 0)
            if IS_SLIDING:
                valid = valid & (dist < WINDOW)
            band = n0 + BN > m0 - REL + 1
            if band:
                bias = _tile_bias_fwd(r, P, m0, n0, REL, DR, BM, BN, LAGW)
                qk = qk + tl.where(dist < REL, bias, 0.0)
            if USE_LAPLACE:
                col_rem = ((BN - 1) - tl.arange(0, BN)).to(tl.float32)
                c_tile = tl.exp(-inv_t[:, None] * col_rem[None, :]).to(q.dtype)
                a_scale = tl.exp(-(offs_m - (n0 + BN - 1)).to(tl.float32)[:, None] * inv_t[None, :])
                qk = qk + tl.dot((w_lap.to(tl.float32) * a_scale).to(q.dtype), c_tile)
            p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.0)
            dp = tl.dot(do, tl.trans(v))
            ds = p * (dp - delta[:, None])
            dq += tl.dot(ds.to(k.dtype), k)
            if band:
                dsb = tl.where(dist < REL, ds, 0.0)
                lag2 = m0 - n0 - (BN - 1) + offs_l
                pm2 = (lag2 >= 0) & (lag2 < REL) & (offs_l < (BM + BN - 1))
                pseg2 = tl.load(P + lag2[None, :] * DR + offs_c[:, None], mask=pm2[None, :], other=0.0).to(r.dtype)
                inv = tl.arange(0, BM)[:, None] + (BN - 1) - offs_l[None, :]
                inv_ok = (inv >= 0) & (inv < BN)
                inv_c = tl.minimum(tl.maximum(inv, 0), BN - 1)
                dtc = tl.where(inv_ok & pm2[None, :], tl.gather(dsb, inv_c, axis=1), 0.0).to(r.dtype)
                dr += tl.dot(dtc, tl.trans(pseg2))
                dpseg = tl.dot(tl.trans(r), dtc)
                tl.atomic_add(DPS + slot * (REL * DR) + lag2[None, :] * DR + offs_c[:, None], dpseg, mask=pm2[None, :])
            if USE_LAPLACE:
                col_rem2 = ((BN - 1) - tl.arange(0, BN)).to(tl.float32)
                c_tile2 = tl.exp(-inv_t[:, None] * col_rem2[None, :]).to(q.dtype)
                a_scale2 = tl.exp(-(offs_m - (n0 + BN - 1)).to(tl.float32)[:, None] * inv_t[None, :])
                dw_lap += tl.dot(ds.to(q.dtype), tl.trans(c_tile2)) * a_scale2
        tl.store(DQ + offs_m[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :], (dq * sm_scale).to(q.dtype),
                 mask=mask_m[:, None])
        tl.store(DR_OUT + offs_m[:, None].to(tl.int64) * srn + pid_h * srh + offs_c[None, :], dr.to(r.dtype),
                 mask=mask_m[:, None])
        if USE_LAPLACE:
            offs_b2 = tl.arange(0, NB_LAP)
            tl.store(
                DWL + offs_m[:, None].to(tl.int64) * swn + pid_h * swh + offs_b2[None, :],
                dw_lap, mask=mask_m[:, None],
            )

    @triton.jit
    def _bwd_dkv_kernel(Q, K, V, R, P, WL, INV_TAU, DO, LSE, DELTA, DE, QHI, DK, DV,
                        sqn, sqh, skn, skh, srn, srh, swn, swh, ssn, N, sm_scale,
                        GQA: tl.constexpr, HD: tl.constexpr, DR: tl.constexpr, REL: tl.constexpr, WINDOW: tl.constexpr,
                        IS_SLIDING: tl.constexpr, USE_LAPLACE: tl.constexpr, NB_LAP: tl.constexpr,
                        BM: tl.constexpr, BN: tl.constexpr, LAGW: tl.constexpr):
        pid_n = tl.program_id(0)
        pid_kv = tl.program_id(1)
        n0 = pid_n * BN
        offs_n = n0 + tl.arange(0, BN)
        offs_d = tl.arange(0, HD)
        offs_c = tl.arange(0, DR)
        offs_l = tl.arange(0, LAGW)
        mask_n = offs_n < N
        de_n = tl.load(DE + offs_n, mask=mask_n, other=0)
        k = tl.load(K + offs_n[:, None].to(tl.int64) * skn + pid_kv * skh + offs_d[None, :], mask=mask_n[:, None], other=0.0)
        v = tl.load(V + offs_n[:, None].to(tl.int64) * skn + pid_kv * skh + offs_d[None, :], mask=mask_n[:, None], other=0.0)
        if USE_LAPLACE:
            offs_b = tl.arange(0, NB_LAP)
            inv_t = tl.load(INV_TAU + offs_b).to(tl.float32)
        dk = tl.zeros([BN, HD], dtype=tl.float32)
        dv = tl.zeros([BN, HD], dtype=tl.float32)
        lo = (n0 // BM) * BM
        hi = tl.load(QHI + pid_n)
        for m0 in range(lo, hi, BM):
            offs_m = m0 + tl.arange(0, BM)
            mask_m = offs_m < hi
            dist = offs_m[:, None] - offs_n[None, :]
            valid = mask_m[:, None] & mask_n[None, :] & (offs_m[:, None] < de_n[None, :]) & (dist >= 0)
            if IS_SLIDING:
                valid = valid & (dist < WINDOW)
            band = n0 + BN > m0 - REL + 1
            if band:
                lag = m0 - n0 - (BN - 1) + offs_l
                pm = (lag >= 0) & (lag < REL) & (offs_l < (BM + BN - 1))
                pseg_t = tl.load(P + lag[None, :] * DR + offs_c[:, None], mask=pm[None, :], other=0.0).to(k.dtype)
            else:
                pseg_t = tl.zeros([DR, LAGW], dtype=k.dtype)
            for g in range(0, GQA):
                h = pid_kv * GQA + g
                q = tl.load(Q + offs_m[:, None].to(tl.int64) * sqn + h * sqh + offs_d[None, :], mask=mask_m[:, None], other=0.0)
                do = tl.load(DO + offs_m[:, None].to(tl.int64) * sqn + h * sqh + offs_d[None, :], mask=mask_m[:, None], other=0.0)
                lse = tl.load(LSE + offs_m.to(tl.int64) * ssn + h, mask=mask_m, other=0.0)
                delta = tl.load(DELTA + offs_m.to(tl.int64) * ssn + h, mask=mask_m, other=0.0)
                qk = tl.dot(q, tl.trans(k)) * sm_scale
                if band:
                    r = tl.load(R + offs_m[:, None].to(tl.int64) * srn + h * srh + offs_c[None, :], mask=mask_m[:, None], other=0.0)
                    idx = tl.arange(0, BM)[:, None] - tl.arange(0, BN)[None, :] + (BN - 1)
                    bias = tl.gather(tl.dot(r, pseg_t), idx, axis=1)
                    qk = qk + tl.where(dist < REL, bias, 0.0)
                if USE_LAPLACE:
                    offs_b2 = tl.arange(0, NB_LAP)
                    w_lap = tl.load(
                        WL + offs_m[:, None].to(tl.int64) * swn + h * swh + offs_b2[None, :],
                        mask=mask_m[:, None], other=0.0,
                    ).to(tl.float32)
                    a_scale = tl.exp(-(offs_m - (n0 + BN - 1)).to(tl.float32)[:, None] * inv_t[None, :])
                    c_tile = tl.exp(-inv_t[:, None] * ((BN - 1) - tl.arange(0, BN)).to(tl.float32)[None, :]).to(k.dtype)
                    qk = qk + tl.dot((w_lap * a_scale).to(k.dtype), c_tile)
                p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.0)
                dv += tl.dot(tl.trans(p.to(do.dtype)), do)
                dp = tl.dot(do, tl.trans(v))
                ds = p * (dp - delta[:, None])
                dk += tl.dot(tl.trans(ds.to(q.dtype)), q)
        tl.store(DK + offs_n[:, None].to(tl.int64) * skn + pid_kv * skh + offs_d[None, :], (dk * sm_scale).to(k.dtype),
                 mask=mask_n[:, None])
        tl.store(DV + offs_n[:, None].to(tl.int64) * skn + pid_kv * skh + offs_d[None, :], dv.to(v.dtype), mask=mask_n[:, None])


def _block_bounds(doc_start: torch.Tensor, doc_end: torch.Tensor, N: int, is_sliding: bool, window: int, BM: int, BN: int):
    nb_m = (N + BM - 1) // BM
    nb_n = (N + BN - 1) // BN
    idx = torch.arange(N, device=doc_start.device, dtype=torch.int64)
    lo_tok = doc_start.long()
    if is_sliding:
        lo_tok = torch.maximum(lo_tok, idx - (window - 1))
    lo_tok = torch.nn.functional.pad(lo_tok, (0, nb_m * BM - N), value=N)
    kv_lo = (lo_tok.view(nb_m, BM).amin(1) // BN * BN).to(torch.int32).contiguous()
    kv_hi = ((torch.arange(nb_m, device=doc_start.device, dtype=torch.int64) + 1) * BM).clamp(max=N).to(torch.int32).contiguous()
    hi_tok = doc_end.long()
    if is_sliding:
        hi_tok = torch.minimum(hi_tok, idx + window)
    hi_tok = torch.nn.functional.pad(hi_tok, (0, nb_n * BN - N), value=0)
    q_hi = hi_tok.view(nb_n, BN).amax(1).clamp(max=N).to(torch.int32).contiguous()
    return kv_lo, kv_hi, q_hi


class InklingAttnMS32K(torch.autograd.Function):
    FWD_TILE = (64, 64, 8, 2)       # (BM, BN, num_warps, num_stages)
    BWD_DQ_SWA_TILE = (32, 64, 8, 2)
    BWD_DQ_FULL_TILE = (32, 32, 8, 2)  # SM90 zero-spill (STACK:0 LOCAL:0) global Laplace-32K dQ tile
    BWD_DKV_TILE = (32, 64, 8, 2)      # SM90 zero-spill (STACK:0 LOCAL:0) hoisted-pseg_t dKV tile
    N_SLOTS = 64

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        rel_states: torch.Tensor,
        rel_proj_w: torch.Tensor,
        sinks: torch.Tensor,
        w_lap: torch.Tensor | None,
        doc_start: torch.Tensor,
        doc_end: torch.Tensor,
        is_sliding: bool,
        window: int,
        rel_ext: int,
        bounds: tuple | None = None,
    ):
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        r = rel_states.to(q.dtype).contiguous()
        P = rel_proj_w.float().contiguous()
        sinks_f = sinks.float().contiguous()
        N, H, HD = q.shape
        KV, DR = k.shape[1], r.shape[-1]
        use_lap = (w_lap is not None) and (not is_sliding)
        if use_lap:
            wl_b = w_lap.to(q.dtype).contiguous()
            nb_lap = wl_b.shape[-1]
            inv_tau = get_laplace_inv_tau(q.device, nb_lap)
            swn, swh = wl_b.stride(0), wl_b.stride(1)
        else:
            wl_b = q
            nb_lap = NB_LAPLACE
            inv_tau = sinks_f
            swn, swh = 0, 0

        A = InklingAttnMS32K
        BM_F, BN_F, NW_F, NS_F = A.FWD_TILE
        dq_tile = A.BWD_DQ_SWA_TILE if is_sliding else A.BWD_DQ_FULL_TILE
        dkv_tile = A.BWD_DKV_TILE
        if bounds is not None:
            kv_lo_f, kv_hi_f, kv_lo_b, kv_hi_b, q_hi_b = bounds
        else:
            kv_lo_f, kv_hi_f, _ = _block_bounds(doc_start, doc_end, N, is_sliding, window, BM_F, BN_F)
            if torch.is_grad_enabled():
                kv_lo_b, kv_hi_b, q_hi_dq = _block_bounds(doc_start, doc_end, N, is_sliding, window, dq_tile[0], dq_tile[1])
                if dkv_tile[:2] == dq_tile[:2]:
                    q_hi_b = q_hi_dq
                else:
                    _, _, q_hi_b = _block_bounds(doc_start, doc_end, N, is_sliding, window, dkv_tile[0], dkv_tile[1])
            else:
                kv_lo_b = kv_hi_b = q_hi_b = kv_lo_f

        out = torch.empty_like(q)
        lse = torch.empty((N, H), dtype=torch.float32, device=q.device)
        sm_scale = HD ** -0.5
        _fwd_kernel[(triton.cdiv(N, BM_F), H)](
            q, k, v, r, P, wl_b, inv_tau, sinks_f, doc_start, kv_lo_f, kv_hi_f, out, lse,
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1),
            swn, swh, sinks_f.stride(0), N, sm_scale,
            GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window,
            IS_SLIDING=is_sliding, USE_LAPLACE=use_lap, NB_LAP=nb_lap,
            BM=BM_F, BN=BN_F, LAGW=triton.next_power_of_2(BM_F + BN_F),
            num_warps=NW_F, num_stages=NS_F,
        )
        saved_wl = wl_b if use_lap else torch.empty(0, device=q.device, dtype=q.dtype)
        ctx.save_for_backward(q, k, v, r, P, saved_wl, sinks_f, out, lse, doc_start, doc_end, kv_lo_b, kv_hi_b, q_hi_b)
        ctx.meta = (is_sliding, window, rel_ext, use_lap, nb_lap)
        ctx.dq_tile = dq_tile
        ctx.dkv_tile = dkv_tile
        ctx.rel_dtype = rel_states.dtype
        ctx.w_lap_dtype = w_lap.dtype if use_lap else torch.float32
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        q, k, v, r, P, saved_wl, sinks_f, out, lse, doc_start, doc_end, kv_lo_b, kv_hi_b, q_hi_b = ctx.saved_tensors
        is_sliding, window, rel_ext, use_lap, nb_lap = ctx.meta
        BM_DQ, BN_DQ, NW_DQ, NST_DQ = ctx.dq_tile
        BM_DKV, BN_DKV, NW_DKV, NST_DKV = ctx.dkv_tile
        LAGW_DQ = triton.next_power_of_2(BM_DQ + BN_DQ)
        LAGW_DKV = triton.next_power_of_2(BM_DKV + BN_DKV)
        do = dout.to(q.dtype).contiguous()
        N, H, HD = q.shape
        KV, DR = k.shape[1], r.shape[-1]
        NS = InklingAttnMS32K.N_SLOTS
        sm_scale = HD ** -0.5

        delta = (out.float() * do.float()).sum(dim=-1).contiguous()
        dsinks = (-torch.exp(sinks_f - lse) * delta).to(sinks_f.dtype)

        dq = torch.empty_like(q)
        dr = torch.empty_like(r)
        dps = torch.zeros((NS, rel_ext, DR), dtype=torch.float32, device=q.device)
        if use_lap:
            wl_b = saved_wl
            inv_tau = get_laplace_inv_tau(q.device, nb_lap)
            dwl = torch.empty((N, H, nb_lap), dtype=torch.float32, device=q.device)
            swn, swh = wl_b.stride(0), wl_b.stride(1)
        else:
            wl_b = q
            inv_tau = sinks_f
            dwl = sinks_f
            swn, swh = 0, 0

        _bwd_dq_kernel[(triton.cdiv(N, BM_DQ), H)](
            q, k, v, r, P, wl_b, inv_tau, do, lse, delta, doc_start, kv_lo_b, kv_hi_b, dq, dr, dps, dwl,
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1),
            swn, swh, lse.stride(0), N, sm_scale, NS,
            GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window,
            IS_SLIDING=is_sliding, USE_LAPLACE=use_lap, NB_LAP=nb_lap,
            BM=BM_DQ, BN=BN_DQ, LAGW=LAGW_DQ,
            num_warps=NW_DQ, num_stages=NST_DQ,
        )
        dp_w = dps.sum(dim=0).to(P.dtype)

        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        _bwd_dkv_kernel[(triton.cdiv(N, BN_DKV), KV)](
            q, k, v, r, P, wl_b, inv_tau, do, lse, delta, doc_end, q_hi_b, dk, dv,
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1),
            swn, swh, lse.stride(0), N, sm_scale,
            GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window,
            IS_SLIDING=is_sliding, USE_LAPLACE=use_lap, NB_LAP=nb_lap,
            BM=BM_DKV, BN=BN_DKV, LAGW=LAGW_DKV,
            num_warps=NW_DKV, num_stages=NST_DKV,
        )
        dw_lap_out = dwl.to(ctx.w_lap_dtype) if use_lap else None
        return dq, dk, dv, dr.to(ctx.rel_dtype), dp_w, dsinks, dw_lap_out, None, None, None, None, None, None


def precompute_attn_bounds(doc_start: torch.Tensor, doc_end: torch.Tensor, N: int, is_sliding: bool, window: int,
                           need_bwd: bool = True) -> tuple:
    """Precomputes `(kv_lo_fwd, kv_hi_fwd, kv_lo_bwd, kv_hi_bwd, q_hi_bwd)` once per forward pass."""
    A = InklingAttnMS32K
    BM_F, BN_F, _, _ = A.FWD_TILE
    dq_tile = A.BWD_DQ_SWA_TILE if is_sliding else A.BWD_DQ_FULL_TILE
    dkv_tile = A.BWD_DKV_TILE
    kv_lo_f, kv_hi_f, q_hi_f = _block_bounds(doc_start, doc_end, N, is_sliding, window, BM_F, BN_F)
    if not need_bwd:
        return (kv_lo_f, kv_hi_f, kv_lo_f, kv_hi_f, q_hi_f)
    kv_lo_b, kv_hi_b, q_hi_dq = _block_bounds(doc_start, doc_end, N, is_sliding, window, dq_tile[0], dq_tile[1])
    if dkv_tile[:2] == dq_tile[:2]:
        return (kv_lo_f, kv_hi_f, kv_lo_b, kv_hi_b, q_hi_dq)
    _, _, q_hi_b = _block_bounds(doc_start, doc_end, N, is_sliding, window, dkv_tile[0], dkv_tile[1])
    return (kv_lo_f, kv_hi_f, kv_lo_b, kv_hi_b, q_hi_b)


def inkling_attn_ms32k_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_states: torch.Tensor,
    rel_proj_w: torch.Tensor,
    sinks: torch.Tensor,
    w_lap: torch.Tensor | None,
    cu_seqlens: torch.Tensor,
    is_sliding: bool,
    window: int,
    rel_ext: int,
) -> torch.Tensor:
    """Exact differentiable FP32 PyTorch reference for `InklingAttnMS32K` (CPU fallback + gradient verification)."""
    N, H, hd = q.shape
    KV = k.shape[1]
    gqa = H // KV
    scale = hd ** -0.5
    use_lap = (w_lap is not None) and (not is_sliding)
    inv_tau = get_laplace_inv_tau(q.device, w_lap.shape[-1]) if use_lap else None
    rel_logits = F.linear(rel_states.float(), rel_proj_w.float())  # [N, H, rel_ext]
    out_parts = []
    cu = cu_seqlens.tolist()
    for d_i in range(len(cu) - 1):
        a, b = int(cu[d_i]), int(cu[d_i + 1])
        L = b - a
        if L <= 0:
            continue
        qd = q[a:b].float().permute(1, 0, 2)               # [H, L, hd]
        kd = k[a:b].float().repeat_interleave(gqa, dim=1).permute(1, 2, 0)  # [H, hd, L]
        vd = v[a:b].float().repeat_interleave(gqa, dim=1).permute(1, 0, 2)  # [H, L, hd]
        scores = torch.matmul(qd, kd) * scale              # [H, L, L]
        pos = torch.arange(L, device=q.device)
        dist = pos[:, None] - pos[None, :]                 # [L, L]
        valid = dist >= 0
        if is_sliding:
            valid = valid & (dist < window)
        in_rel = valid & (dist < rel_ext)
        d_clamp = dist.clamp(0, rel_ext - 1).unsqueeze(0).expand(H, L, L)
        rb = torch.gather(rel_logits[a:b].permute(1, 0, 2), 2, d_clamp)
        scores = scores + torch.where(in_rel.unsqueeze(0), rb, torch.zeros_like(rb))
        if use_lap:
            wl_t = w_lap[a:b].float()                      # [L, H, B]
            lap_chunks = []
            bn_step = 256
            for n0 in range(0, L, bn_step):
                n1 = min(L, n0 + bn_step)
                bn = n1 - n0
                col_rem = ((bn - 1) - torch.arange(bn, device=q.device, dtype=torch.float32))
                c_tile = torch.exp(-inv_tau[:, None] * col_rem[None, :])          # [B, bn]
                row_dm = (pos - (n1 - 1)).float()                                 # [L]
                # Zero above-block rows (pos < n0) before exp so negative row_dm never exceeds bn-1 <= 255
                a_scale = torch.where(
                    (pos >= n0)[:, None],
                    torch.exp(-row_dm.clamp(min=-(bn - 1))[:, None] * inv_tau[None, :]),
                    torch.zeros((L, wl_t.shape[-1]), device=q.device, dtype=torch.float32),
                )
                lap_chunks.append(torch.einsum("mhb,bn->hmn", wl_t * a_scale[:, None, :], c_tile))
            lap_b = torch.cat(lap_chunks, dim=-1)
            scores = scores + torch.where(valid.unsqueeze(0), lap_b, torch.zeros_like(lap_b))
        scores = torch.where(valid.unsqueeze(0), scores, torch.full_like(scores, -float("inf")))
        sink_col = sinks[a:b].float().permute(1, 0).unsqueeze(-1)  # [H, L, 1]
        full_logits = torch.cat([sink_col, scores], dim=-1)        # [H, L, L+1]
        probs = torch.softmax(full_logits, dim=-1)[..., 1:]        # [H, L, L]
        od = torch.matmul(probs, vd).permute(1, 0, 2).to(q.dtype)  # [L, H, hd]
        out_parts.append(od)
    return torch.cat(out_parts, dim=0) if out_parts else torch.zeros_like(q)
