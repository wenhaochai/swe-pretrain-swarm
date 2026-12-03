"""Exact Algebraic Split-Band RelLag-1024 + Far-Band FlashAttention for Inkling 2 Mini (sr-48 / sr-22).

Reuses the verified SM90 rolled-GQA `inkling_attn_fused` Triton kernels (`0B` spills on Hopper) on the
`W = rel_ext = 1024` near band + sinks, and executes `lag >= W` via built-in `aten::_flash_attention_forward`
(or exact FP32/CPU fallback), merging via exact `logaddexp` associativity with zero cross-call global state.
"""
import torch
import torch.nn.functional as F
import triton

from inkling_attn_fused import (
    _block_bounds,
    _bwd_dkv_kernel,
    _bwd_dq_kernel,
    _fa3_iface,
    _fwd_kernel,
)


def _build_far_pack(doc_start: torch.Tensor, doc_end: torch.Tensor, N: int, rel_ext: int):
    """Vectorized ragged far-band (`dist >= rel_ext`) index bijection across packed documents."""
    if N <= rel_ext:
        return None
    idx = torch.arange(N, device=doc_start.device, dtype=torch.int64)
    ds64 = doc_start.long()
    de64 = doc_end.long()
    starts = torch.nonzero((idx - ds64) == rel_ext, as_tuple=False).squeeze(-1)
    if starts.numel() == 0:
        return None
    far_q_idx = torch.nonzero((idx - ds64) >= rel_ext, as_tuple=False).squeeze(-1)
    far_kv_idx = torch.nonzero((de64 - idx) > rel_ext, as_tuple=False).squeeze(-1)
    far_lens = (de64.index_select(0, starts) - starts).to(torch.int32)
    cu_far = F.pad(far_lens.cumsum(0, dtype=torch.int32), (1, 0), value=0).contiguous()
    max_far = int(far_lens.amax().item())
    return far_q_idx, far_kv_idx, cu_far, max_far


def _far_band_ref_fwd(q_far: torch.Tensor, k_far: torch.Tensor, v_far: torch.Tensor, cu_far: torch.Tensor, sm_scale: float):
    """Exact FP32/CPU far-band varlen causal FlashAttention fallback (used for TRITON_INTERPRET=1 & CPU tests)."""
    N_far, H, _ = q_far.shape
    KV = k_far.shape[1]
    gqa = H // KV
    out_far = torch.empty((N_far, H, q_far.shape[2]), dtype=q_far.dtype, device=q_far.device)
    lse_far = torch.empty((N_far, H), dtype=torch.float32, device=q_far.device)
    use_cpu_aten = (not q_far.is_cuda) and (q_far.dtype == torch.float32)
    cu_cpu = cu_far.tolist()
    for d in range(len(cu_cpu) - 1):
        a, b = cu_cpu[d], cu_cpu[d + 1]
        M = b - a
        if M <= 0:
            continue
        ke = k_far[a:b].repeat_interleave(gqa, dim=1) if gqa > 1 else k_far[a:b]
        ve = v_far[a:b].repeat_interleave(gqa, dim=1) if gqa > 1 else v_far[a:b]
        if use_cpu_aten:
            q4 = q_far[a:b].permute(1, 0, 2).unsqueeze(0).contiguous()
            k4 = ke.permute(1, 0, 2).unsqueeze(0).contiguous()
            v4 = ve.permute(1, 0, 2).unsqueeze(0).contiguous()
            o4, l3 = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu(
                q4, k4, v4, 0.0, True, scale=sm_scale
            )
            out_far[a:b] = o4.squeeze(0).permute(1, 0, 2)
            lse_far[a:b] = l3.squeeze(0).transpose(0, 1)
        else:
            qf = q_far[a:b].float()
            kf = ke.float()
            vf = ve.float()
            sc = torch.einsum("mhd,nhd->hmn", qf, kf) * sm_scale
            idx_m = torch.arange(M, device=q_far.device)
            sc = sc.masked_fill(idx_m[:, None] < idx_m[None, :], float("-inf"))
            lse_d = torch.logsumexp(sc, dim=-1)
            p_d = torch.exp(sc - lse_d.unsqueeze(-1)).to(q_far.dtype).float()
            out_d = torch.einsum("hmn,nhd->mhd", p_d, vf)
            out_far[a:b] = out_d.to(q_far.dtype)
            lse_far[a:b] = lse_d.transpose(0, 1)
    return out_far, lse_far


def _far_band_ref_bwd(
    do_far: torch.Tensor,
    q_far: torch.Tensor,
    k_far: torch.Tensor,
    v_far: torch.Tensor,
    out_tot_far: torch.Tensor,
    lse_tot_far: torch.Tensor,
    delta_tot_far: torch.Tensor,
    cu_far: torch.Tensor,
    sm_scale: float,
):
    """Exact FP32/CPU far-band backward given merged total `out_tot_far`, `lse_tot_far [N_far, H]`, `delta_tot_far`."""
    N_far, H, HD = q_far.shape
    KV = k_far.shape[1]
    gqa = H // KV
    dq_far = torch.empty((N_far, H, HD), dtype=q_far.dtype, device=q_far.device)
    dk_far = torch.empty((N_far, KV, HD), dtype=k_far.dtype, device=k_far.device)
    dv_far = torch.empty((N_far, KV, HD), dtype=v_far.dtype, device=v_far.device)
    use_cpu_aten = (not q_far.is_cuda) and (q_far.dtype == torch.float32)
    cu_cpu = cu_far.tolist()
    for d in range(len(cu_cpu) - 1):
        a, b = cu_cpu[d], cu_cpu[d + 1]
        M = b - a
        if M <= 0:
            continue
        ke = k_far[a:b].repeat_interleave(gqa, dim=1) if gqa > 1 else k_far[a:b]
        ve = v_far[a:b].repeat_interleave(gqa, dim=1) if gqa > 1 else v_far[a:b]
        if use_cpu_aten:
            do4 = do_far[a:b].permute(1, 0, 2).unsqueeze(0).contiguous()
            q4 = q_far[a:b].permute(1, 0, 2).unsqueeze(0).contiguous()
            k4 = ke.permute(1, 0, 2).unsqueeze(0).contiguous()
            v4 = ve.permute(1, 0, 2).unsqueeze(0).contiguous()
            o4 = out_tot_far[a:b].permute(1, 0, 2).unsqueeze(0).contiguous()
            l3 = lse_tot_far[a:b].unsqueeze(0).transpose(1, 2)
            dq4, dk4, dv4 = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu_backward(
                do4, q4, k4, v4, o4, l3, 0.0, True, scale=sm_scale
            )
            dq_far[a:b] = dq4.squeeze(0).permute(1, 0, 2)
            dke = dk4.squeeze(0).permute(1, 0, 2)
            dve = dv4.squeeze(0).permute(1, 0, 2)
        else:
            qf = q_far[a:b].float()
            kf = ke.float()
            vf = ve.float()
            dof = do_far[a:b].float()
            lse_d = lse_tot_far[a:b].transpose(0, 1).unsqueeze(-1)
            del_d = delta_tot_far[a:b].transpose(0, 1).unsqueeze(-1)
            sc = torch.einsum("mhd,nhd->hmn", qf, kf) * sm_scale
            idx_m = torch.arange(M, device=q_far.device)
            valid = idx_m[:, None] >= idx_m[None, :]
            p = torch.where(valid.unsqueeze(0), torch.exp(sc - lse_d), 0.0)
            dp = torch.einsum("mhd,nhd->hmn", dof, vf)
            ds = p * (dp - del_d)
            dq_far[a:b] = (torch.einsum("hmn,nhd->mhd", ds.to(q_far.dtype).float(), kf) * sm_scale).to(q_far.dtype)
            dke = torch.einsum("hmn,mhd->nhd", ds.to(q_far.dtype).float(), qf) * sm_scale
            dve = torch.einsum("hmn,mhd->nhd", p.to(q_far.dtype).float(), dof)
        if gqa > 1:
            dk_far[a:b] = dke.view(M, KV, gqa, HD).sum(2).to(k_far.dtype)
            dv_far[a:b] = dve.view(M, KV, gqa, HD).sum(2).to(v_far.dtype)
        else:
            dk_far[a:b] = dke.to(k_far.dtype)
            dv_far[a:b] = dve.to(v_far.dtype)
    return dq_far, dk_far, dv_far


class SplitBandInklingAttn(torch.autograd.Function):
    FWD_TILE = (64, 64, 8, 2)
    BWD_TILE = (32, 64, 8, 2)
    N_SLOTS = 64

    @staticmethod
    def _get_step_meta(
        doc_start: torch.Tensor,
        doc_end: torch.Tensor,
        N: int,
        is_sliding: bool,
        window: int,
        rel_ext: int,
        need_bwd: bool = True,
        sl_bounds=None,
    ):
        near_win = window if is_sliding else rel_ext
        pack = getattr(doc_start, "_sr48_pack", None)
        key = (near_win, rel_ext, bool(need_bwd), bool(is_sliding))
        if isinstance(pack, dict) and key in pack:
            return pack[key]
        if sl_bounds is not None and near_win == window and len(sl_bounds) == 3:
            kv_lo_fwd, kv_lo_bwd, q_hi_bwd = sl_bounds
            if not need_bwd:
                kv_lo_bwd = q_hi_bwd = None
        else:
            BM_f, BN_f = SplitBandInklingAttn.FWD_TILE[:2]
            BM_b, BN_b = SplitBandInklingAttn.BWD_TILE[:2]
            kv_lo_fwd, _ = _block_bounds(doc_start, doc_end, N, True, near_win, BM_f, BN_f)
            if need_bwd:
                kv_lo_bwd, q_hi_bwd = _block_bounds(doc_start, doc_end, N, True, near_win, BM_b, BN_b)
            else:
                kv_lo_bwd = q_hi_bwd = None
        far_pack = None if is_sliding else _build_far_pack(doc_start, doc_end, N, rel_ext)
        res = (kv_lo_fwd, kv_lo_bwd, q_hi_bwd, far_pack)
        if isinstance(pack, dict):
            pack[key] = res
        return res

    @staticmethod
    def forward(
        ctx,
        q,
        k,
        v,
        rel_states,
        rel_proj_w,
        sinks,
        doc_start,
        doc_end,
        is_sliding: bool,
        window: int,
        rel_ext: int,
        sl_bounds=None,
    ):
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        r = rel_states.to(q.dtype).contiguous()
        P = rel_proj_w.float().contiguous()
        sinks_f = sinks.float().contiguous()
        N, H, HD = q.shape
        KV, DR = k.shape[1], r.shape[-1]
        sm_scale = HD ** -0.5
        near_win = window if is_sliding else rel_ext

        kv_lo_fwd, kv_lo_bwd, q_hi_bwd, far_pack = SplitBandInklingAttn._get_step_meta(
            doc_start, doc_end, N, is_sliding, window, rel_ext,
            need_bwd=torch.is_grad_enabled(), sl_bounds=sl_bounds,
        )

        BM, BN, NW, NST = SplitBandInklingAttn.FWD_TILE
        out_near = torch.empty((N, H, HD), dtype=q.dtype, device=q.device)
        lse_near = torch.empty((N, H), dtype=torch.float32, device=q.device)
        rl_dummy = r
        _fwd_kernel[(triton.cdiv(N, BM), H)](
            q, k, v, r, P, sinks_f, doc_start, kv_lo_fwd, out_near, lse_near, rl_dummy,
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
            rl_dummy.stride(0), rl_dummy.stride(1), N, sm_scale,
            GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=near_win, IS_SLIDING=True, BM=BM, BN=BN,
            LAGW=triton.next_power_of_2(BM + BN), MAT=False, num_warps=NW, num_stages=NST,
        )

        if is_sliding or far_pack is None:
            ctx.has_far = False
            ctx.save_for_backward(q, k, v, r, P, sinks_f, out_near, lse_near, doc_start, doc_end, kv_lo_bwd, q_hi_bwd)
            ctx.cfg = (near_win, rel_ext, rel_states.dtype, rel_proj_w.dtype, sinks.dtype, 0, False)
            ctx.tile = SplitBandInklingAttn.BWD_TILE
            return out_near

        far_q_idx, far_kv_idx, cu_far, max_far = far_pack
        q_far = q.index_select(0, far_q_idx)
        k_far = k.index_select(0, far_kv_idx)
        v_far = v.index_select(0, far_kv_idx)
        use_cuda_fa = q.is_cuda and (q.dtype in (torch.bfloat16, torch.float16))
        fa3 = (_fa3_iface() if (use_cuda_fa and q.shape[-1] in (64, 96, 128, 192, 256)) else None)
        if fa3 is not None:
            far_mode = "fa3"
            out_far, lse_fa = fa3._flash_attn_forward(
                q_far, k_far, v_far, None, None, None, None, cu_far, cu_far, None, None, None, max_far, max_far,
                None, None, None, None, None, None, None, None, None, sm_scale,
                causal=True, window_size_left=-1, window_size_right=0, attention_chunk=0, softcap=0.0,
                num_splits=1, pack_gqa=None, sm_margin=0,
            )[:2]
            lse_far = lse_fa.transpose(0, 1)
            rng_state = torch.empty((0,), dtype=torch.uint8, device=q.device)
            unused = torch.empty((0,), dtype=torch.uint8, device=q.device)
        elif use_cuda_fa:
            far_mode = "aten"
            out_far, lse_fa, rng_state, unused, _ = torch.ops.aten._flash_attention_forward(
                q_far, k_far, v_far, cu_far, cu_far, max_far, max_far, 0.0, True, False, scale=sm_scale
            )
            lse_far = lse_fa.transpose(0, 1)
        else:
            far_mode = "ref"
            out_far, lse_far = _far_band_ref_fwd(q_far, k_far, v_far, cu_far, sm_scale)
            rng_state = torch.empty((0,), dtype=torch.uint8, device=q.device)
            unused = torch.empty((0,), dtype=torch.uint8, device=q.device)

        lse_near_sub = lse_near.index_select(0, far_q_idx)
        out_near_sub = out_near.index_select(0, far_q_idx).float()
        lse_sub = torch.logaddexp(lse_near_sub, lse_far)
        w_near = torch.exp(lse_near_sub - lse_sub).unsqueeze(-1)
        w_far = torch.exp(lse_far - lse_sub).unsqueeze(-1)
        out_sub = (w_near * out_near_sub + w_far * out_far.float()).to(q.dtype)

        out = out_near.clone()
        lse = lse_near.clone()
        out.index_copy_(0, far_q_idx, out_sub)
        lse.index_copy_(0, far_q_idx, lse_sub)

        ctx.has_far = True
        ctx.save_for_backward(
            q, k, v, r, P, sinks_f, out, lse, doc_start, doc_end, kv_lo_bwd, q_hi_bwd,
            far_q_idx, far_kv_idx, cu_far, rng_state, unused,
        )
        ctx.cfg = (near_win, rel_ext, rel_states.dtype, rel_proj_w.dtype, sinks.dtype, max_far, far_mode)
        ctx.tile = SplitBandInklingAttn.BWD_TILE
        return out

    @staticmethod
    def backward(ctx, dout):
        saved = ctx.saved_tensors
        near_win, rel_ext, r_dtype, p_dtype, s_dtype, max_far, far_mode = ctx.cfg
        if ctx.has_far:
            (
                q, k, v, r, P, sinks_f, out, lse, doc_start, doc_end, kv_lo_bwd, q_hi_bwd,
                far_q_idx, far_kv_idx, cu_far, rng_state, unused,
            ) = saved
        else:
            q, k, v, r, P, sinks_f, out, lse, doc_start, doc_end, kv_lo_bwd, q_hi_bwd = saved

        N, H, HD = q.shape
        KV, DR = k.shape[1], r.shape[-1]
        sm_scale = HD ** -0.5
        BM, BN, NW, NST = ctx.tile
        if kv_lo_bwd is None or q_hi_bwd is None:
            kv_lo_bwd, q_hi_bwd = _block_bounds(doc_start, doc_end, N, True, near_win, BM, BN)
        NS = SplitBandInklingAttn.N_SLOTS
        LAGW = triton.next_power_of_2(BM + BN)

        do = dout.to(q.dtype).contiguous()
        delta = (do.float() * out.float()).sum(-1).contiguous()
        dsinks = -torch.exp(sinks_f - lse) * delta
        dq = torch.empty((N, H, HD), dtype=q.dtype, device=q.device)
        dk = torch.empty((N, KV, HD), dtype=k.dtype, device=k.device)
        dv = torch.empty((N, KV, HD), dtype=v.dtype, device=v.device)
        dr_dummy = torch.empty((N, H, DR), dtype=r.dtype, device=r.device)
        drl = torch.zeros((N, H, rel_ext), dtype=r.dtype, device=q.device)
        common = dict(
            GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=near_win, IS_SLIDING=True,
            BM=BM, BN=BN, LAGW=LAGW, MAT=False, num_warps=NW, num_stages=NST,
        )
        _bwd_dq_kernel[(triton.cdiv(N, BM), H)](
            q, k, v, r, P, do, lse, delta, doc_start, kv_lo_bwd, dq, dr_dummy, dr_dummy, drl, drl,
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
            drl.stride(0), drl.stride(1), N, sm_scale, NS, DENSE_DRL=True, **common,
        )
        _bwd_dkv_kernel[(triton.cdiv(N, BN), KV)](
            q, k, v, r, P, do, lse, delta, doc_end, q_hi_bwd, dk, dv, r,
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
            r.stride(0), r.stride(1), N, sm_scale, **common,
        )
        dr = torch.matmul(drl, P.to(drl.dtype))
        dP = torch.matmul(drl.reshape(-1, rel_ext).t(), r.reshape(-1, DR)).float().to(p_dtype)

        if ctx.has_far:
            q_far = q.index_select(0, far_q_idx)
            k_far = k.index_select(0, far_kv_idx)
            v_far = v.index_select(0, far_kv_idx)
            do_far = do.index_select(0, far_q_idx)
            out_tot_far = out.index_select(0, far_q_idx)
            if far_mode == "fa3":
                fa3 = _fa3_iface()
                lse_tot_fa = lse.index_select(0, far_q_idx).transpose(0, 1).contiguous()
                dq_far = torch.empty_like(q_far)
                dk_far = torch.empty_like(k_far)
                dv_far = torch.empty_like(v_far)
                fa3._flash_attn_backward(
                    do_far, q_far, k_far, v_far, out_tot_far, lse_tot_fa,
                    cu_far, cu_far, None, None, max_far, max_far,
                    dq_far, dk_far, dv_far, sm_scale, True, -1, 0, 0.0, False, 0,
                )
            elif far_mode == "aten":
                lse_tot_fa = lse.index_select(0, far_q_idx).transpose(0, 1).contiguous()
                dq_far, dk_far, dv_far = torch.ops.aten._flash_attention_backward(
                    do_far, q_far, k_far, v_far, out_tot_far, lse_tot_fa,
                    cu_far, cu_far, max_far, max_far, 0.0, True, rng_state, unused, scale=sm_scale,
                )
            else:
                lse_tot_far = lse.index_select(0, far_q_idx)
                delta_tot_far = delta.index_select(0, far_q_idx)
                dq_far, dk_far, dv_far = _far_band_ref_bwd(
                    do_far, q_far, k_far, v_far, out_tot_far, lse_tot_far, delta_tot_far, cu_far, sm_scale
                )
            dq.index_copy_(0, far_q_idx, (dq.index_select(0, far_q_idx).float() + dq_far.float()).to(q.dtype))
            dk.index_copy_(0, far_kv_idx, (dk.index_select(0, far_kv_idx).float() + dk_far.float()).to(k.dtype))
            dv.index_copy_(0, far_kv_idx, (dv.index_select(0, far_kv_idx).float() + dv_far.float()).to(v.dtype))

        return dq, dk, dv, dr.to(r_dtype), dP, dsinks.to(s_dtype), None, None, None, None, None, None


def inkling_split_band_attn(
    q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding, window, rel_ext, sl_bounds=None
):
    return SplitBandInklingAttn.apply(
        q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding, window, rel_ext, sl_bounds
    )
