"""Exact Algebraic 3-Band `IsoNorm-Fourier` FlashAttention-3 (`Near Triton` + `Mid Augmented-QK FA3` + `Far FA3`).

Algebraic identity for `0 <= near_ext < window` (`window = 1024`, e.g. `near_ext = 64, nfreq = 32`):
  Let `P_near = rel_proj_w[:near_ext]` (`[near_ext, DR]`) and `P_freq = rel_proj_w[near_ext:]` (`[nfreq, DR]`),
  and let `B_iso[l - near_ext, f] = gamma_f^2 * cos(omega_f * l)` (`l in [near_ext, window - 1]`), where
  `gamma_f = rsqrt(sum_{l=near_ext}^{window-1} cos^2(omega_f * l))` ensures exact unit column norm `||B_iso[:, f]||_2 == 1`
  so NorMuonH's row-equalized Frobenius updates induce uniform lag-space perturbation across all frequencies.

  Defining `P_eff = cat([P_near, B_iso @ P_freq], dim=0)` (`[window, DR]`), for every document `[s, e)` and query `m`:
    1. Near band (`max(s, m - near_ext + 1) <= n <= m` plus per-token `sinks[m, h]`):
        Exact Triton `_fwd_kernel(..., REL=near_ext, WINDOW=near_ext, IS_SLIDING=True)` (`16x` fewer KV tiles & `16x`
       smaller `drl` `[N, H, near_ext]` than dense `REL = 1024`).
    2. Mid band (`max(s, m - window + 1) <= n <= m - near_ext` on documents with `e - s > near_ext`):
       Using within-document positions `p_t = t - doc_start[t]` and `alpha_f = gamma_f * HD**0.25` so
       `sm_scale * alpha_f^2 == gamma_f^2`:
         `c[m, h, f] = <r[m, h], P_freq[f]>`
         `q_trig[m, h, 2f:2f+2] = c[m, h, f] * alpha_f * (cos(omega_f * p_m), sin(omega_f * p_m))`
         `k_trig[n, g, 2f:2f+2] = alpha_f * (cos(omega_f * p_n), sin(omega_f * p_n))`  (head-independent -> preserves GQA!)
       Then `sm_scale * <[q, q_trig], [k, k_trig]> == sm_scale * <q, k> + sum_f c[m,h,f] * gamma_f^2 * cos(omega_f*(m-n))`
       and `v_pad = [v, 0]` reduces the entire `[near_ext, window - 1]` band to a single native Hopper WGMMA FA3 call with
       `causal=True, window_size_left=window - near_ext - 1, window_size_right=0`!
    3. Far band (`s <= n <= m - window` when `not is_sliding` and `e - s > window`):
       Native Hopper WGMMA FA3 (`HD = 64`, `causal=True, window_size_left=-1, window_size_right=0`).
    4. Exact 3-way associative log-sum-exp merge (`near + mid [+ far]`) in FP32, with exact global `(out_tot, lse_tot)`
       passed into Near Triton bwd + Mid FA3 bwd + Far FA3 bwd, and per-layer reconstruction of `(q_mid_aug, k_mid_aug)`
       in backward (`0` extra persistent HBM across layers).

Falls back seamlessly to `inkling_split_band_attn(..., P_eff, ..., rel_ext=window)` on CPU, non-SM90 GPUs, or if FA3
is unavailable or fails the startup numerical equivalence self-test (`verify_fourier_fa3_sm90`).
Zero cross-call state (`nanotb.score --stateless` safe): per-step bounds cache attaches transiently to `doc_start`.
"""
import math
import torch
import torch.nn.functional as F

try:
    import triton
except Exception:
    triton = None

from inkling_split_band_attn import (
    SplitBandInklingAttn,
    _block_bounds,
    _build_far_pack,
    _bwd_dkv_kernel,
    _bwd_dq_kernel,
    _fwd_kernel,
    _get_fa3_iface,
    inkling_split_band_attn,
)

_FA3_AUG_HD_CACHE = {}


def build_isonorm_fourier_basis(window: int, near_ext: int, nfreq: int, device=None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct exact unit-column-norm log-spaced cosine basis `(b_iso, omega_f, gamma_f)` on `[near_ext, window - 1]`."""
    mid_len = int(window) - int(near_ext)
    if mid_len <= 0 or int(nfreq) <= 0:
        z2 = torch.zeros((max(0, mid_len), max(0, int(nfreq))), dtype=torch.float32, device=device)
        z1 = torch.zeros((max(0, int(nfreq)),), dtype=torch.float32, device=device)
        return z2, z1, z1.clone()
    # Log-spaced periods spanning `[max(4.0, near_ext / 2), 2.0 * window]` -> smooth multi-scale lag resolution
    p_min = max(4.0, 0.5 * float(max(8, int(near_ext))))
    p_max = 2.0 * float(window)
    if int(nfreq) == 1:
        periods = torch.tensor([math.sqrt(p_min * p_max)], dtype=torch.float64, device=device)
    else:
        t = torch.linspace(0.0, 1.0, int(nfreq), dtype=torch.float64, device=device)
        periods = p_min * ((p_max / p_min) ** t)
    omega64 = (2.0 * math.pi) / periods  # [F]
    lags64 = torch.arange(int(near_ext), int(window), dtype=torch.float64, device=device)  # [mid_len]
    cos_mat = torch.cos(lags64[:, None] * omega64[None, :])  # [mid_len, F]
    col_norm_sq = cos_mat.square().sum(dim=0).clamp(min=1e-12)  # [F]
    gamma64 = col_norm_sq.pow(-0.25)  # gamma_f^2 == 1 / ||cos_col||_2 -> ||b_iso[:, f]||_2 == 1.0
    b_iso = (cos_mat * (gamma64 * gamma64)[None, :]).float().contiguous()
    omega_f = omega64.float().contiguous()
    gamma_f = gamma64.float().contiguous()
    return b_iso, omega_f, gamma_f


def _pick_fa3_aug_hd(hd_raw: int, win_left: int):
    """Return smallest FA3-supported `hd_aug >= hd_raw` verified for `window_size_left = win_left` fwd+bwd, else `None`."""
    iface = _get_fa3_iface()
    if iface is None or not torch.cuda.is_available():
        return None
    dev_idx = torch.cuda.current_device()
    key = (dev_idx, int(hd_raw), int(win_left))
    if key in _FA3_AUG_HD_CACHE:
        return _FA3_AUG_HD_CACHE[key]
    chosen = None
    dev = torch.device("cuda", dev_idx)
    for cand in (64, 96, 128, 192, 256):
        if cand < hd_raw:
            continue
        try:
            tq = torch.zeros((32, 16, cand), dtype=torch.bfloat16, device=dev)
            tk = torch.zeros((32, 4, cand), dtype=torch.bfloat16, device=dev)
            tv = torch.zeros((32, 4, cand), dtype=torch.bfloat16, device=dev)
            tcu = torch.tensor([0, 32], dtype=torch.int32, device=dev)
            to, tlse = iface._flash_attn_forward(
                tq, tk, tv, None, None, None, None, tcu, tcu, None, None, None, 32, 32,
                None, None, None, None, None, None, None, None, None, 64 ** -0.5,
                causal=True, window_size_left=int(win_left), window_size_right=0, attention_chunk=0, softcap=0.0,
                num_splits=1, pack_gqa=None, sm_margin=0,
            )[:2]
            tdq, tdk, tdv = torch.empty_like(tq), torch.empty_like(tk), torch.empty_like(tv)
            iface._flash_attn_backward(
                torch.zeros_like(to), tq, tk, tv, to, tlse, tcu, tcu, None, None, 32, 32,
                tdq, tdk, tdv, 64 ** -0.5, True, int(win_left), 0, 0.0, False, 0,
            )
            chosen = cand
            break
        except Exception:
            continue
    _FA3_AUG_HD_CACHE[key] = chosen
    return chosen


def _build_trig_pair(pos_1d: torch.Tensor, omega_f: torch.Tensor, alpha_f: torch.Tensor) -> torch.Tensor:
    """Return `[M, F, 2]` FP32 tensor `alpha_f * (cos(omega_f * pos), sin(omega_f * pos))`."""
    ang = pos_1d.float()[:, None] * omega_f.float()[None, :]  # [M, F]
    cs = torch.stack((torch.cos(ang), torch.sin(ang)), dim=-1)  # [M, F, 2]
    return cs * alpha_f.float()[None, :, None]


def _assemble_mid_aug(
    q_mid: torch.Tensor,
    k_mid: torch.Tensor,
    v_mid: torch.Tensor,
    r_mid: torch.Tensor,
    p_freq: torch.Tensor,
    pos_q: torch.Tensor,
    pos_kv: torch.Tensor,
    omega_f: torch.Tensor,
    gamma_f: torch.Tensor,
    sm_scale: float,
    hd_aug: int,
):
    """Assemble `(q_mid_aug, k_mid_aug, v_mid_pad, trig_q)` preserving `GQA = H // KV` (`k_mid_aug` has `KV` heads)."""
    N_mid, H, HD = q_mid.shape
    KV = k_mid.shape[1]
    nfreq = int(omega_f.numel())
    alpha_f = gamma_f.float() * (1.0 / math.sqrt(sm_scale))  # sm_scale * alpha_f^2 == gamma_f^2

    trig_q = _build_trig_pair(pos_q, omega_f, alpha_f)  # [N_mid, F, 2] FP32
    trig_kv = _build_trig_pair(pos_kv, omega_f, alpha_f)  # [N_mid, F, 2] FP32

    c_mid = F.linear(r_mid.float(), p_freq.float())  # [N_mid, H, F] FP32
    q_trig = (c_mid.unsqueeze(-1) * trig_q.unsqueeze(1)).reshape(N_mid, H, 2 * nfreq).to(q_mid.dtype)
    k_trig = trig_kv.reshape(N_mid, 1, 2 * nfreq).expand(N_mid, KV, 2 * nfreq).to(k_mid.dtype)

    pad_qk = hd_aug - (HD + 2 * nfreq)
    if pad_qk > 0:
        z_q = torch.zeros((N_mid, H, pad_qk), dtype=q_mid.dtype, device=q_mid.device)
        z_k = torch.zeros((N_mid, KV, pad_qk), dtype=k_mid.dtype, device=k_mid.device)
        q_mid_aug = torch.cat((q_mid, q_trig, z_q), dim=-1).contiguous()
        k_mid_aug = torch.cat((k_mid, k_trig, z_k), dim=-1).contiguous()
    else:
        q_mid_aug = torch.cat((q_mid, q_trig), dim=-1).contiguous()
        k_mid_aug = torch.cat((k_mid, k_trig), dim=-1).contiguous()

    v_mid_pad = F.pad(v_mid, (0, hd_aug - HD)).contiguous()
    return q_mid_aug, k_mid_aug, v_mid_pad, trig_q


class IsoNormFourierFA3(torch.autograd.Function):
    FWD_TILE = SplitBandInklingAttn.FWD_TILE
    BWD_TILE = SplitBandInklingAttn.BWD_TILE

    @staticmethod
    def _get_step_meta(doc_start, doc_end, N: int, is_sliding: bool, window: int, near_ext: int, need_bwd: bool):
        pack = getattr(doc_start, "_sr48_pack", None)
        near_key = ("f_near", near_ext, need_bwd, IsoNormFourierFA3.FWD_TILE[:2], IsoNormFourierFA3.BWD_TILE[:2])
        if isinstance(pack, dict) and near_key in pack:
            kv_lo_fwd, kv_lo_bwd, q_hi_bwd = pack[near_key]
        else:
            BM_f, BN_f = IsoNormFourierFA3.FWD_TILE[:2]
            kv_lo_fwd, _ = _block_bounds(doc_start, doc_end, N, True, near_ext, BM_f, BN_f)
            if need_bwd:
                BM_b, BN_b = IsoNormFourierFA3.BWD_TILE[:2]
                kv_lo_bwd, q_hi_bwd = _block_bounds(doc_start, doc_end, N, True, near_ext, BM_b, BN_b)
            else:
                kv_lo_bwd, q_hi_bwd = None, None
            if isinstance(pack, dict):
                pack[near_key] = (kv_lo_fwd, kv_lo_bwd, q_hi_bwd)

        mid_key = ("f_mid", near_ext)
        if isinstance(pack, dict) and mid_key in pack:
            (mid_pack,) = pack[mid_key]
        else:
            raw_mid = _build_far_pack(doc_start, doc_end, N, near_ext)
            if raw_mid is None:
                mid_pack = None
            else:
                mid_q_idx, mid_kv_idx, cu_mid, max_mid = raw_mid
                ds64 = doc_start.long()
                pos_q = (mid_q_idx - ds64.index_select(0, mid_q_idx)).to(torch.int32).contiguous()
                pos_kv = (mid_kv_idx - ds64.index_select(0, mid_kv_idx)).to(torch.int32).contiguous()
                mid_pack = (mid_q_idx, mid_kv_idx, cu_mid, max_mid, pos_q, pos_kv)
            if isinstance(pack, dict):
                pack[mid_key] = (mid_pack,)

        if is_sliding:
            return kv_lo_fwd, kv_lo_bwd, q_hi_bwd, mid_pack, None
        far_key = ("far", window)
        if isinstance(pack, dict) and far_key in pack:
            (far_pack,) = pack[far_key]
        else:
            far_pack = _build_far_pack(doc_start, doc_end, N, window)
            if isinstance(pack, dict):
                pack[far_key] = (far_pack,)
        return kv_lo_fwd, kv_lo_bwd, q_hi_bwd, mid_pack, far_pack

    @staticmethod
    def _run_fwd(
        ctx, q, k, v, rel_states, rel_proj_w, omega_f, gamma_f, sinks, doc_start, doc_end,
        is_sliding: bool, window: int, near_ext: int, nfreq: int, hd_aug: int,
    ):
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        r = rel_states.to(q.dtype).contiguous()
        P_all = rel_proj_w.float().contiguous()
        P_near = P_all[:near_ext].contiguous()
        P_freq = P_all[near_ext:].contiguous()
        sinks_f = sinks.float().contiguous()
        N, H, HD = q.shape
        KV, DR = k.shape[1], r.shape[-1]
        sm_scale = HD ** -0.5
        win_left = int(window) - int(near_ext) - 1
        need_bwd = (ctx is not None) and any(ctx.needs_input_grad[:9])
        fa3_iface = _get_fa3_iface()

        kv_lo_fwd, kv_lo_bwd, q_hi_bwd, mid_pack, far_pack = IsoNormFourierFA3._get_step_meta(
            doc_start, doc_end, N, is_sliding, window, near_ext, need_bwd
        )

        # Band 1: Exact Near-Band Triton (`0 <= m - n < near_ext` + sinks)
        BM, BN, NW, NST = IsoNormFourierFA3.FWD_TILE
        out_near = torch.empty_like(q)
        lse_near = torch.empty((N, H), dtype=torch.float32, device=q.device)
        _fwd_kernel[(triton.cdiv(N, BM), H)](
            q, k, v, r, P_near, sinks_f, doc_start, kv_lo_fwd, out_near, lse_near,
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
            N, sm_scale,
            GQA=H // KV, HD=HD, DR=DR, REL=near_ext, WINDOW=near_ext, IS_SLIDING=True, BM=BM, BN=BN,
            LAGW=triton.next_power_of_2(BM + BN), num_warps=NW, num_stages=NST,
        )

        if mid_pack is None:
            if need_bwd:
                ctx.band_flags = (False, False)
                ctx.save_for_backward(
                    q, k, v, r, P_all, omega_f, gamma_f, sinks_f, out_near, lse_near,
                    doc_start, doc_end, kv_lo_bwd, q_hi_bwd,
                )
                ctx.cfg = (window, near_ext, nfreq, hd_aug, rel_states.dtype, rel_proj_w.dtype, sinks.dtype, 0, 0)
            return out_near

        # Band 2: Exact Mid-Band Augmented-QK Hopper FA3 (`near_ext <= m - n < window`, GQA=4 preserved)
        mid_q_idx, mid_kv_idx, cu_mid, max_mid, pos_q, pos_kv = mid_pack
        q_mid = q.index_select(0, mid_q_idx)
        k_mid = k.index_select(0, mid_kv_idx)
        v_mid = v.index_select(0, mid_kv_idx)
        r_mid = r.index_select(0, mid_q_idx)
        q_mid_aug, k_mid_aug, v_mid_pad, _ = _assemble_mid_aug(
            q_mid, k_mid, v_mid, r_mid, P_freq, pos_q, pos_kv, omega_f, gamma_f, sm_scale, hd_aug
        )
        out_mid_pad, lse_mid_fa = fa3_iface._flash_attn_forward(
            q_mid_aug, k_mid_aug, v_mid_pad, None, None, None, None, cu_mid, cu_mid, None, None, None, max_mid, max_mid,
            None, None, None, None, None, None, None, None, None, sm_scale,
            causal=True, window_size_left=win_left, window_size_right=0, attention_chunk=0, softcap=0.0,
            num_splits=1, pack_gqa=None, sm_margin=0,
        )[:2]
        out_mid_f = out_mid_pad[:, :, :HD].float()
        lse_mid = lse_mid_fa.transpose(0, 1)
        del q_mid_aug, k_mid_aug, v_mid_pad, out_mid_pad

        lse_near_mid = lse_near.index_select(0, mid_q_idx)
        out_near_mid = out_near.index_select(0, mid_q_idx).float()
        lse_nm = torch.logaddexp(lse_near_mid, lse_mid)
        out_nm_f = (
            torch.exp(lse_near_mid - lse_nm).unsqueeze(-1) * out_near_mid
            + torch.exp(lse_mid - lse_nm).unsqueeze(-1) * out_mid_f
        )

        has_far = (not is_sliding) and (far_pack is not None)
        if not has_far:
            out = out_near.clone() if need_bwd else out_near
            out.index_copy_(0, mid_q_idx, out_nm_f.to(q.dtype))
            if need_bwd:
                lse = lse_near.clone()
                lse.index_copy_(0, mid_q_idx, lse_nm)
                ctx.band_flags = (True, False)
                ctx.save_for_backward(
                    q, k, v, r, P_all, omega_f, gamma_f, sinks_f, out, lse,
                    doc_start, doc_end, kv_lo_bwd, q_hi_bwd,
                    mid_q_idx, mid_kv_idx, cu_mid, pos_q, pos_kv,
                )
                ctx.cfg = (window, near_ext, nfreq, hd_aug, rel_states.dtype, rel_proj_w.dtype, sinks.dtype, max_mid, 0)
            return out

        # Band 3: Exact Far-Band Hopper FA3 (`m - n >= window`, standard `HD = 64`)
        far_q_idx, far_kv_idx, cu_far, max_far = far_pack
        q_far = q.index_select(0, far_q_idx).contiguous()
        k_far = k.index_select(0, far_kv_idx).contiguous()
        v_far = v.index_select(0, far_kv_idx).contiguous()
        out_far, lse_far_fa = fa3_iface._flash_attn_forward(
            q_far, k_far, v_far, None, None, None, None, cu_far, cu_far, None, None, None, max_far, max_far,
            None, None, None, None, None, None, None, None, None, sm_scale,
            causal=True, window_size_left=-1, window_size_right=0, attention_chunk=0, softcap=0.0,
            num_splits=1, pack_gqa=None, sm_margin=0,
        )[:2]
        lse_far = lse_far_fa.transpose(0, 1)

        # Keep FP32 precision across both `mid` and `far` merges before single final cast to `q.dtype`
        lse = lse_near.clone()
        lse.index_copy_(0, mid_q_idx, lse_nm)
        out_f32 = out_near.float()
        out_f32.index_copy_(0, mid_q_idx, out_nm_f)

        lse_nm_far = lse.index_select(0, far_q_idx)
        out_nm_far = out_f32.index_select(0, far_q_idx)
        lse_tot_far = torch.logaddexp(lse_nm_far, lse_far)
        out_tot_far = (
            torch.exp(lse_nm_far - lse_tot_far).unsqueeze(-1) * out_nm_far
            + torch.exp(lse_far - lse_tot_far).unsqueeze(-1) * out_far.float()
        )
        lse.index_copy_(0, far_q_idx, lse_tot_far)
        out_f32.index_copy_(0, far_q_idx, out_tot_far)
        out = out_f32.to(q.dtype)
        del out_f32

        if need_bwd:
            ctx.band_flags = (True, True)
            ctx.save_for_backward(
                q, k, v, r, P_all, omega_f, gamma_f, sinks_f, out, lse,
                doc_start, doc_end, kv_lo_bwd, q_hi_bwd,
                mid_q_idx, mid_kv_idx, cu_mid, pos_q, pos_kv,
                far_q_idx, far_kv_idx, cu_far,
            )
            ctx.cfg = (window, near_ext, nfreq, hd_aug, rel_states.dtype, rel_proj_w.dtype, sinks.dtype, max_mid, max_far)
        return out

    @staticmethod
    def forward(
        ctx, q, k, v, rel_states, rel_proj_w, omega_f, gamma_f, sinks, doc_start, doc_end,
        is_sliding: bool, window: int, near_ext: int, nfreq: int, hd_aug: int,
    ):
        return IsoNormFourierFA3._run_fwd(
            ctx, q, k, v, rel_states, rel_proj_w, omega_f, gamma_f, sinks, doc_start, doc_end,
            is_sliding, window, near_ext, nfreq, hd_aug,
        )

    @staticmethod
    def backward(ctx, dout):
        has_mid, has_far = ctx.band_flags
        window, near_ext, nfreq, hd_aug, r_dtype, p_dtype, s_dtype, max_mid, max_far = ctx.cfg
        saved = ctx.saved_tensors
        if has_mid and has_far:
            (
                q, k, v, r, P_all, omega_f, gamma_f, sinks_f, out, lse,
                doc_start, doc_end, kv_lo_bwd, q_hi_bwd,
                mid_q_idx, mid_kv_idx, cu_mid, pos_q, pos_kv,
                far_q_idx, far_kv_idx, cu_far,
            ) = saved
        elif has_mid:
            (
                q, k, v, r, P_all, omega_f, gamma_f, sinks_f, out, lse,
                doc_start, doc_end, kv_lo_bwd, q_hi_bwd,
                mid_q_idx, mid_kv_idx, cu_mid, pos_q, pos_kv,
            ) = saved
        else:
            (
                q, k, v, r, P_all, omega_f, gamma_f, sinks_f, out, lse,
                doc_start, doc_end, kv_lo_bwd, q_hi_bwd,
            ) = saved

        N, H, HD = q.shape
        KV, DR = k.shape[1], r.shape[-1]
        sm_scale = HD ** -0.5
        win_left = int(window) - int(near_ext) - 1
        BM, BN, NW, NST = IsoNormFourierFA3.BWD_TILE
        NS = SplitBandInklingAttn.N_SLOTS
        LAGW = triton.next_power_of_2(BM + BN)
        P_near = P_all[:near_ext].contiguous()
        P_freq = P_all[near_ext:].contiguous()

        do = dout.to(q.dtype).contiguous()
        delta = (do.float() * out.float()).sum(-1).contiguous()
        dsinks = -torch.exp(sinks_f - lse) * delta

        # Band 1 backward: Near-Band Triton (`0 <= m - n < near_ext`)
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        drl = torch.zeros((N, H, near_ext), dtype=r.dtype, device=q.device)
        common = dict(
            GQA=H // KV, HD=HD, DR=DR, REL=near_ext, WINDOW=near_ext, IS_SLIDING=True,
            BM=BM, BN=BN, LAGW=LAGW, num_warps=NW, num_stages=NST,
        )
        _bwd_dq_kernel[(triton.cdiv(N, BM), H)](
            q, k, v, r, P_near, do, lse, delta, doc_start, kv_lo_bwd, dq, q, P_near, drl,
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
            drl.stride(0), drl.stride(1), N, sm_scale, NS, DENSE_DRL=True, **common,
        )
        _bwd_dkv_kernel[(triton.cdiv(N, BN), KV)](
            q, k, v, r, P_near, do, lse, delta, doc_end, q_hi_bwd, dk, dv,
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
            N, sm_scale, **common,
        )
        dr = torch.matmul(drl, P_near.to(drl.dtype)).float()
        dP_near = torch.matmul(drl.reshape(-1, near_ext).t(), r.reshape(-1, DR)).float()
        del drl

        fa3_iface = _get_fa3_iface()
        if has_mid:
            q_mid = q.index_select(0, mid_q_idx)
            k_mid = k.index_select(0, mid_kv_idx)
            v_mid = v.index_select(0, mid_kv_idx)
            r_mid = r.index_select(0, mid_q_idx)
            q_mid_aug, k_mid_aug, v_mid_pad, trig_q = _assemble_mid_aug(
                q_mid, k_mid, v_mid, r_mid, P_freq, pos_q, pos_kv, omega_f, gamma_f, sm_scale, hd_aug
            )
            do_mid_pad = F.pad(do.index_select(0, mid_q_idx), (0, hd_aug - HD)).contiguous()
            out_tot_mid_pad = F.pad(out.index_select(0, mid_q_idx), (0, hd_aug - HD)).contiguous()
            lse_tot_mid_fa = lse.index_select(0, mid_q_idx).transpose(0, 1).contiguous()
            dq_mid_aug = torch.empty_like(q_mid_aug)
            dk_mid_aug = torch.empty_like(k_mid_aug)
            dv_mid_pad = torch.empty_like(v_mid_pad)
            fa3_iface._flash_attn_backward(
                do_mid_pad, q_mid_aug, k_mid_aug, v_mid_pad, out_tot_mid_pad, lse_tot_mid_fa,
                cu_mid, cu_mid, None, None, max_mid, max_mid,
                dq_mid_aug, dk_mid_aug, dv_mid_pad, sm_scale, True, win_left, 0, 0.0, False, 0,
            )
            dq.index_copy_(0, mid_q_idx, (dq.index_select(0, mid_q_idx).float() + dq_mid_aug[:, :, :HD].float()).to(q.dtype))
            dk.index_copy_(0, mid_kv_idx, (dk.index_select(0, mid_kv_idx).float() + dk_mid_aug[:, :, :HD].float()).to(k.dtype))
            dv.index_copy_(0, mid_kv_idx, (dv.index_select(0, mid_kv_idx).float() + dv_mid_pad[:, :, :HD].float()).to(v.dtype))

            # Chain rule through `q_trig[m, h, 2f:2f+2] = c[m, h, f] * trig_q[m, f, :]` and `c = r_mid @ P_freq.T`
            N_mid = q_mid.shape[0]
            dq_trig_f = dq_mid_aug[:, :, HD:HD + 2 * nfreq].float().view(N_mid, H, nfreq, 2)
            dc_mid = (dq_trig_f * trig_q.unsqueeze(1)).sum(dim=-1)  # [N_mid, H, nfreq] FP32
            dr_mid = torch.matmul(dc_mid, P_freq)  # [N_mid, H, DR] FP32
            dr.index_copy_(0, mid_q_idx, dr.index_select(0, mid_q_idx) + dr_mid)
            dP_freq = torch.matmul(dc_mid.reshape(-1, nfreq).t(), r_mid.float().reshape(-1, DR))  # [nfreq, DR] FP32
            del q_mid_aug, k_mid_aug, v_mid_pad, do_mid_pad, out_tot_mid_pad, dq_mid_aug, dk_mid_aug, dv_mid_pad
        else:
            dP_freq = torch.zeros_like(P_freq)

        if has_far:
            q_far = q.index_select(0, far_q_idx).contiguous()
            k_far = k.index_select(0, far_kv_idx).contiguous()
            v_far = v.index_select(0, far_kv_idx).contiguous()
            do_far = do.index_select(0, far_q_idx).contiguous()
            out_tot_far = out.index_select(0, far_q_idx).contiguous()
            lse_tot_far_fa = lse.index_select(0, far_q_idx).transpose(0, 1).contiguous()
            dq_far = torch.empty_like(q_far)
            dk_far = torch.empty_like(k_far)
            dv_far = torch.empty_like(v_far)
            fa3_iface._flash_attn_backward(
                do_far, q_far, k_far, v_far, out_tot_far, lse_tot_far_fa,
                cu_far, cu_far, None, None, max_far, max_far,
                dq_far, dk_far, dv_far, sm_scale, True, -1, 0, 0.0, False, 0,
            )
            dq.index_copy_(0, far_q_idx, (dq.index_select(0, far_q_idx).float() + dq_far.float()).to(q.dtype))
            dk.index_copy_(0, far_kv_idx, (dk.index_select(0, far_kv_idx).float() + dk_far.float()).to(k.dtype))
            dv.index_copy_(0, far_kv_idx, (dv.index_select(0, far_kv_idx).float() + dv_far.float()).to(v.dtype))

        dP_all = torch.cat((dP_near, dP_freq), dim=0).to(p_dtype)
        return (
            dq, dk, dv, dr.to(r_dtype), dP_all, None, None, dsinks.to(s_dtype),
            None, None, None, None, None, None, None,
        )


_VERIFIED_CFGS = {}


def verify_fourier_fa3_sm90(window: int, near_ext: int, nfreq: int, device: torch.device) -> bool:
    """Strict pre-clock GPU numerical equivalence test of `IsoNormFourierFA3` vs `SplitBandInklingAttn(P_eff)`."""
    if device.type != "cuda" or int(near_ext) <= 0 or int(nfreq) <= 0 or int(near_ext) >= int(window):
        return False
    key = (device.index, int(window), int(near_ext), int(nfreq))
    if key in _VERIFIED_CFGS:
        return _VERIFIED_CFGS[key]
    win_left = int(window) - int(near_ext) - 1
    hd_aug = _pick_fa3_aug_hd(64 + 2 * int(nfreq), win_left)
    if hd_aug is None:
        _VERIFIED_CFGS[key] = False
        return False
    try:
        gen = torch.Generator(device=device).manual_seed(20261202)
        # Multi-doc varlen spanning L < near_ext (32), near_ext < L < window (320), and L > window (1280)
        lens = [32, 320, 1280]
        N = sum(lens)
        H, KV, HD, DR = 16, 4, 64, 16
        ds_list, de_list = [], []
        cur = 0
        for L in lens:
            ds_list.extend([cur] * L)
            de_list.extend([cur + L] * L)
            cur += L
        doc_start = torch.tensor(ds_list, dtype=torch.int32, device=device)
        doc_end = torch.tensor(de_list, dtype=torch.int32, device=device)
        b_iso, omega_f, gamma_f = build_isonorm_fourier_basis(window, near_ext, nfreq, device=device)

        q0 = torch.randn((N, H, HD), generator=gen, device=device, dtype=torch.bfloat16)
        k0 = torch.randn((N, KV, HD), generator=gen, device=device, dtype=torch.bfloat16)
        v0 = torch.randn((N, KV, HD), generator=gen, device=device, dtype=torch.bfloat16)
        r0 = torch.randn((N, H, DR), generator=gen, device=device, dtype=torch.bfloat16)
        P0 = torch.randn((near_ext + nfreq, DR), generator=gen, device=device, dtype=torch.float32) * (DR ** -0.5)
        s0 = torch.randn((N, H), generator=gen, device=device, dtype=torch.float32)
        go = torch.randn((N, H, HD), generator=gen, device=device, dtype=torch.bfloat16)

        for is_sliding in (True, False):
            q1 = q0.clone().requires_grad_(True)
            k1 = k0.clone().requires_grad_(True)
            v1 = v0.clone().requires_grad_(True)
            r1 = r0.clone().requires_grad_(True)
            P1 = P0.clone().requires_grad_(True)
            s1 = s0.clone().requires_grad_(True)
            o1 = IsoNormFourierFA3.apply(
                q1, k1, v1, r1, P1, omega_f, gamma_f, s1, doc_start, doc_end,
                is_sliding, window, near_ext, nfreq, hd_aug,
            )
            (o1.float() * go.float()).sum().backward()

            q2 = q0.clone().requires_grad_(True)
            k2 = k0.clone().requires_grad_(True)
            v2 = v0.clone().requires_grad_(True)
            r2 = r0.clone().requires_grad_(True)
            P2 = P0.clone().requires_grad_(True)
            s2 = s0.clone().requires_grad_(True)
            P_eff = torch.cat((P2[:near_ext], b_iso @ P2[near_ext:]), dim=0)
            o2 = SplitBandInklingAttn.apply(
                q2, k2, v2, r2, P_eff, s2, doc_start, doc_end, is_sliding, window, window
            )
            (o2.float() * go.float()).sum().backward()

            o_rel = float((o1.float() - o2.float()).norm() / o2.float().norm().clamp(min=1e-8))
            if o_rel >= 1.5e-2:
                _VERIFIED_CFGS[key] = False
                return False
            for g_a, g_b in (
                (q1.grad, q2.grad),
                (k1.grad, k2.grad),
                (v1.grad, v2.grad),
                (r1.grad, r2.grad),
                (P1.grad, P2.grad),
                (s1.grad, s2.grad),
            ):
                rel = float((g_a.float() - g_b.float()).norm() / g_b.float().norm().clamp(min=1e-8))
                if rel >= 2.5e-2:
                    _VERIFIED_CFGS[key] = False
                    return False
        _VERIFIED_CFGS[key] = True
        return True
    except Exception:
        _VERIFIED_CFGS[key] = False
        return False


def inkling_fourier_attn(
    q, k, v, rel_states, rel_proj_w, b_iso, omega_f, gamma_f, sinks, doc_start, doc_end,
    is_sliding: bool, window: int, near_ext: int, nfreq: int,
):
    """Exact 3-Band `IsoNorm-Fourier-FA3` on verified SM90 BF16, falling back to `SplitBandInklingAttn(P_eff)`."""
    near_ext = int(near_ext)
    nfreq = int(nfreq)
    window = int(window)
    if near_ext <= 0 or nfreq <= 0 or near_ext >= window:
        return inkling_split_band_attn(
            q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding, window, window
        )
    if (
        q.is_cuda
        and q.dtype in (torch.bfloat16, torch.float16)
        and q.shape[-1] == 64
        and verify_fourier_fa3_sm90(window, near_ext, nfreq, q.device)
    ):
        hd_aug = _pick_fa3_aug_hd(64 + 2 * nfreq, window - near_ext - 1)
        if hd_aug is not None:
            if not torch.is_grad_enabled():
                return IsoNormFourierFA3._run_fwd(
                    None, q, k, v, rel_states, rel_proj_w, omega_f, gamma_f, sinks, doc_start, doc_end,
                    is_sliding, window, near_ext, nfreq, hd_aug,
                )
            return IsoNormFourierFA3.apply(
                q, k, v, rel_states, rel_proj_w, omega_f, gamma_f, sinks, doc_start, doc_end,
                is_sliding, window, near_ext, nfreq, hd_aug,
            )
    P_eff = torch.cat((rel_proj_w[:near_ext].float(), b_iso.float() @ rel_proj_w[near_ext:].float()), dim=0)
    return inkling_split_band_attn(
        q, k, v, rel_states, P_eff, sinks, doc_start, doc_end, is_sliding, window, window
    )
