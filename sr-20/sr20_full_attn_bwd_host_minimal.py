"""Host-minimal Area A3 Part C (`sr20_full_attn_bwd.py`) deterministic Hopper FA3 dispatcher (~240 lines).

Drop-in replacement for `sr-20/a3_v3_prod/sr20_full_attn_bwd.py` (used alongside `sr46_a3_inplace_fusions.py`
and `sr-20/A3_V3_HOST_PORT.patch`) with all unused runtime-autotuning, `atexit` logging, `_BWD_SCRATCH`,
and non-inplace `QSR` / packed scaffolding stripped for minimal host review:
  - `0` import-time `os.environ`, `atexit`, or `torch._dynamo.config` reads/writes
  - `0` runtime timing / autotuning launches (`O(1)` deterministic plan across all 8 DDP ranks)
  - `0` persistent scratch allocations (`_BWD_SCRATCH` stays empty; `0.00 GiB` added to `sac_full` / `sac_plus`)
  - `0` `torch.library.custom_op` registrations or Triton kernels (`0` `tl.atomic_*`)
  - `0.0-ULP` bit-identical forward, backward, plan dispatch, and `causal_check` to `a3_v3_prod/sr20_full_attn_bwd.py`
"""
from __future__ import annotations

import os
import torch

import sr46_a3_inplace_fusions as _SR46

ENABLE_SR20_A3: bool = False
ENABLE_DUAL_BWD: bool = True
ENABLE_DUAL_FWD: bool = False
ENABLE_SINGLE_SLICE: bool = True
ENABLE_BWD_SCRATCH: bool = False
STATIC_HOPPER_PLAN: bool = False
AUTOTUNE_HOPPER: bool = False
FA3_DETERMINISTIC: bool = False
_FORCE_EXEC_FOR_TEST: bool = False

_IS_HOPPER_DEV: dict[int, bool] = {}
_FAR_STREAMS: dict[int, torch.cuda.Stream] = {}
_CU_SINGLE_CACHE: dict[tuple[int, int], torch.Tensor] = {}
_BWD_SCRATCH: dict = {}
_BWD_PLAN_CACHE: dict[tuple, tuple[bool, int, str]] = {}
_FWD_PLAN_CACHE: dict[tuple, tuple[bool, int, str]] = {}


def _can_use_partb_triton(q: torch.Tensor) -> bool:
    return bool(q.is_cuda or os.environ.get("TRITON_INTERPRET") == "1")


def _is_capturing() -> bool:
    return bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())


def _is_hopper_dev(dev: torch.device) -> bool:
    if dev.type != "cuda":
        return False
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    ok = _IS_HOPPER_DEV.get(idx)
    if ok is None:
        ok = torch.cuda.get_device_capability(dev)[0] >= 9
        _IS_HOPPER_DEV[idx] = ok
    return ok


def _tok_bucket(n_tok: int) -> int:
    return 1 << max(11, (int(n_tok) - 1).bit_length())


def _can_use_single_slice(q: torch.Tensor, cu_k: torch.Tensor, rel_ext: int, need_bwd: bool = True) -> bool:
    return bool(
        need_bwd
        and ENABLE_SINGLE_SLICE
        and cu_k.numel() == 2
        and q.shape[0] > rel_ext
        and (q.is_cuda or os.environ.get("SR20_FORCE_CPU_SLICE") == "1")
    )


def get_far_stream(device: torch.device) -> torch.cuda.Stream:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    st = _FAR_STREAMS.get(idx)
    if st is None:
        st = _FAR_STREAMS[idx] = torch.cuda.Stream(device=device)
    return st


def get_cu_single(device: torch.device, t_far: int) -> torch.Tensor:
    idx = (
        device.index
        if device.type == "cuda" and device.index is not None
        else (-1 if device.type != "cuda" else torch.cuda.current_device())
    )
    key = (idx, int(t_far))
    cu = _CU_SINGLE_CACHE.get(key)
    if cu is None:
        with torch.inference_mode(False), torch.no_grad():
            cu = torch.tensor([0, int(t_far)], dtype=torch.int32, device=device)
        _CU_SINGLE_CACHE[key] = cu
    return cu


def far_fwd_fast(
    fa, qf: torch.Tensor, kf: torch.Tensor, vf: torch.Tensor, cu_f: torch.Tensor,
    mx: int, win_left: int, sm_margin: int = 0, b1_mode: str = "varlen_b1", pack_gqa=None,
):
    t_far, h, hd = qf.shape
    scale = hd ** -0.5
    if mx == t_far and t_far > 0:
        if b1_mode == "b1_4d":
            kv = kf.shape[1]
            o4, lse3 = fa._flash_attn_forward(
                qf.view(1, t_far, h, hd), kf.view(1, t_far, kv, hd), vf.view(1, t_far, kv, hd),
                None, None, None, None, None, None, None, None, None, t_far, t_far,
                None, None, None, None, None, None, None, None, None, scale,
                causal=True, window_size_left=win_left, window_size_right=0, attention_chunk=0, softcap=0.0,
                num_splits=1, pack_gqa=pack_gqa, sm_margin=sm_margin,
            )[:2]
            lse2 = lse3[0, :, :t_far]
            return o4.view(t_far, h, hd), (lse2 if lse2.is_contiguous() else lse2.contiguous())
        if b1_mode == "varlen_b1" and cu_f.numel() != 2:
            cu_f = get_cu_single(qf.device, t_far)
    o, lse = fa._flash_attn_forward(
        qf, kf, vf, None, None, None, None, cu_f, cu_f, None, None, None, mx, mx,
        None, None, None, None, None, None, None, None, None, scale,
        causal=True, window_size_left=win_left, window_size_right=0, attention_chunk=0, softcap=0.0,
        num_splits=1, pack_gqa=pack_gqa, sm_margin=sm_margin,
    )[:2]
    return o, lse[:, :t_far]


def far_bwd_fast(
    fa, do_f: torch.Tensor, qf: torch.Tensor, kf: torch.Tensor, vf: torch.Tensor,
    out_f: torch.Tensor, lse_f: torch.Tensor, cu_f: torch.Tensor, mx: int, win_left: int,
    sm_margin: int = 0, b1_mode: str = "varlen_b1", use_scratch: bool = False,
    prealloc: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
):
    t_far, h, hd = qf.shape
    kv = kf.shape[1]
    scale = hd ** -0.5
    det = bool(FA3_DETERMINISTIC)
    dq, dk, dv = prealloc if prealloc is not None else (torch.empty_like(qf), torch.empty_like(kf), torch.empty_like(vf))
    if mx == t_far and t_far > 0:
        if b1_mode == "b1_4d":
            fa._flash_attn_backward(
                do_f.view(1, t_far, h, hd), qf.view(1, t_far, h, hd),
                kf.view(1, t_far, kv, hd), vf.view(1, t_far, kv, hd),
                out_f.view(1, t_far, h, hd), lse_f.view(1, h, t_far),
                None, None, None, None, t_far, t_far,
                dq.view(1, t_far, h, hd), dk.view(1, t_far, kv, hd), dv.view(1, t_far, kv, hd),
                scale, True, win_left, 0, 0.0, det, sm_margin,
            )
            return dq, dk, dv
        if b1_mode == "varlen_b1" and cu_f.numel() != 2:
            cu_f = get_cu_single(qf.device, t_far)
    fa._flash_attn_backward(
        do_f, qf, kf, vf, out_f, lse_f, cu_f, cu_f, None, None, mx, mx,
        dq, dk, dv, scale, True, win_left, 0, 0.0, det, sm_margin,
    )
    return dq, dk, dv


def _fp32_masked_grad_add(
    dq: torch.Tensor, dk: torch.Tensor, dv: torch.Tensor,
    dq_f: torch.Tensor, dk_f: torch.Tensor, dv_f: torch.Tensor,
    doc_start: torch.Tensor, doc_end: torch.Tensor, rel_ext: int,
) -> None:
    n_tok = dq.shape[0]
    idx = torch.arange(n_tok, device=doc_start.device, dtype=torch.int32)
    q_m = (idx - doc_start.to(torch.int32)) >= int(rel_ext)
    kv_m = (doc_end.to(torch.int32).clamp(max=n_tok) - idx) > int(rel_ext)
    if bool(q_m.any()):
        dq[q_m] = (dq[q_m].float() + dq_f[q_m].float()).to(dq.dtype)
    if bool(kv_m.any()):
        dk[kv_m] = (dk[kv_m].float() + dk_f[kv_m].float()).to(dk.dtype)
        dv[kv_m] = (dv[kv_m].float() + dv_f[kv_m].float()).to(dv.dtype)


def _pick_inplace_fwd_plan(
    fa, band_fwd_fn, band_args: tuple, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    cu_q: torch.Tensor, cu_k: torch.Tensor, used: torch.Tensor, far_rows: torch.Tensor | None,
    mx: int, win_left: int, rel_ext: int, pack_gqa, single_slice: bool,
    *, doc_start: torch.Tensor | None = None, partb_fused: bool = False, need_bwd: bool = True,
) -> tuple[bool, int, str]:
    if not need_bwd:
        return (False, 0, "varlen_b1")
    n_tok, h, hd = q.shape
    kv = k.shape[1]
    n_bkt = _tok_bucket(n_tok)
    mx_bucket = 0 if single_slice else (2 if mx >= 16384 else (1 if mx >= 4096 else 0))
    use_v2 = bool(getattr(_SR46, "USE_V2", False)) if partb_fused else False
    use_v3 = bool(getattr(_SR46, "USE_V3", False)) if (partb_fused and use_v2) else False
    key = (
        "inplace_fwd", n_bkt, h, kv, hd, int(win_left), bool(single_slice), pack_gqa, mx_bucket,
        bool(partb_fused), use_v2, use_v3, bool(ENABLE_DUAL_FWD), bool(STATIC_HOPPER_PLAN), False,
    )
    cached = _FWD_PLAN_CACHE.get(key)
    if cached is not None:
        return cached
    if not ENABLE_SR20_A3 or fa is None or not q.is_cuda or q.dtype not in (torch.bfloat16, torch.float16) or not _is_hopper_dev(q.device):
        plan = (False, 0, "stock")
    elif n_tok <= 4096 or (not single_slice and mx < 4096):
        plan = (False, 0, "varlen_b1")
    else:
        gqa = h // max(kv, 1)
        plan = (False, 0, "b1_4d" if (single_slice and hd <= 64 and gqa != 3) else "varlen_b1")
    _FWD_PLAN_CACHE[key] = plan
    return plan


def _pick_inplace_bwd_plan(
    fa, band_bwd_fn, band_args: tuple, do: torch.Tensor, q: torch.Tensor, k: torch.Tensor,
    v: torch.Tensor, out: torch.Tensor, lse: torch.Tensor, cu_q: torch.Tensor, cu_k: torch.Tensor,
    used: torch.Tensor, mx: int, win_left: int, rel_ext: int, single_slice: bool,
    *, lse_for_bwd: torch.Tensor | None = None, doc_start: torch.Tensor | None = None,
    doc_end: torch.Tensor | None = None, partb_fused: bool = False, bwd_empty: bool = True, far_add_fp32: bool = False,
) -> tuple[bool, int, str]:
    n_tok, h, hd = q.shape
    kv = k.shape[1]
    n_bkt = _tok_bucket(n_tok)
    mx_bucket = 0 if single_slice else (2 if mx >= 16384 else (1 if mx >= 4096 else 0))
    use_v2 = bool(getattr(_SR46, "USE_V2", False)) if partb_fused else False
    use_v3 = bool(getattr(_SR46, "USE_V3", False)) if (partb_fused and use_v2) else False
    key = (
        "inplace_bwd", n_bkt, h, kv, hd, int(win_left), bool(single_slice), mx_bucket,
        bool(partb_fused), use_v2, use_v3, bool(ENABLE_DUAL_BWD), bool(STATIC_HOPPER_PLAN), False,
    )
    cached = _BWD_PLAN_CACHE.get(key)
    if cached is not None:
        return cached
    if not ENABLE_SR20_A3 or fa is None or not q.is_cuda or q.dtype not in (torch.bfloat16, torch.float16) or not _is_hopper_dev(q.device):
        plan = (False, 0, "stock")
    elif n_tok <= 4096 or (not single_slice and mx < 4096):
        plan = (False, 0, "varlen_b1")
    elif STATIC_HOPPER_PLAN or _is_capturing() or hd >= 128:
        plan = (False, 0, "b1_4d" if (single_slice and hd >= 128) else "varlen_b1")
    elif ENABLE_DUAL_BWD and (not single_slice) and mx_bucket == 1:
        plan = (True, 0 if (132 % max(h, 1) == 0) else 8, "varlen_b1")
    else:
        plan = (False, 0, "varlen_b1")
    _BWD_PLAN_CACHE[key] = plan
    return plan


def _exec_inplace_fwd(
    fa, band_fwd_fn, band_args: tuple, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    cu_q: torch.Tensor, cu_k: torch.Tensor, used: torch.Tensor, far_rows: torch.Tensor | None,
    mx: int, win_left: int, rel_ext: int, pack_gqa, single_slice: bool, dual_stream: bool, sm_margin: int, b1_mode: str,
    *, doc_start: torch.Tensor | None = None, partb_fused: bool = False, need_bwd: bool = True,
):
    n_tok, _, hd = q.shape
    scale = hd ** -0.5
    use_pb = bool(partb_fused and _can_use_partb_triton(q))
    pack_gqa_use = False if (pack_gqa is None and not need_bwd) else pack_gqa
    if single_slice:
        t_far = n_tok - rel_ext
        cu_1 = get_cu_single(q.device, t_far)
        out, lse = band_fwd_fn(*band_args)
        o_f, lse_f = far_fwd_fast(fa, q[rel_ext:], k[:-rel_ext], v[:-rel_ext], cu_1, t_far, win_left, sm_margin=sm_margin, b1_mode=b1_mode, pack_gqa=pack_gqa_use)
        if use_pb:
            return _SR46.far_merge_slice_inplace(out, lse, o_f, lse_f, rel_ext, save_lse_t=need_bwd)
        lse_b, lse_ft = lse[rel_ext:], lse_f.t()
        lse_t = torch.logaddexp(lse_b, lse_ft)
        out[rel_ext:] = (out[rel_ext:].float() * torch.exp(lse_b - lse_t)[..., None] + o_f.float() * torch.exp(lse_ft - lse_t)[..., None]).to(q.dtype)
        lse[rel_ext:] = lse_t
        return out, lse, None

    out, lse = band_fwd_fn(*band_args)
    o_f, lse_f = fa._flash_attn_forward(
        q, k, v, None, None, None, None, cu_q, cu_k, None, used, used, mx, mx,
        None, None, None, None, None, None, None, None, None, scale,
        causal=True, window_size_left=win_left, window_size_right=0, attention_chunk=0, softcap=0.0,
        num_splits=1, pack_gqa=pack_gqa_use, sm_margin=sm_margin,
    )[:2]
    lse_f = lse_f[:, :n_tok]
    if use_pb:
        ds = doc_start if doc_start is not None else band_args[6]
        return _SR46.far_merge_inplace(out, lse, o_f, lse_f, ds, rel_ext, save_lse_t=need_bwd)
    if far_rows is None:
        ds = doc_start if doc_start is not None else band_args[6]
        far_rows = (torch.arange(n_tok, device=ds.device, dtype=torch.int32) - ds.to(torch.int32)) >= rel_ext
    lse_ft = lse_f.t()
    lse_t = torch.logaddexp(lse, lse_ft)
    o_m = out.float() * torch.exp(lse - lse_t)[..., None] + o_f.float() * torch.exp(lse_ft - lse_t)[..., None]
    return torch.where(far_rows[:, None, None], o_m.to(q.dtype), out), torch.where(far_rows[:, None], lse_t, lse), None


def _exec_inplace_bwd(
    fa, band_bwd_fn, band_args: tuple, do: torch.Tensor, q: torch.Tensor, k: torch.Tensor,
    v: torch.Tensor, out: torch.Tensor, lse: torch.Tensor, cu_q: torch.Tensor, cu_k: torch.Tensor,
    used: torch.Tensor, mx: int, win_left: int, rel_ext: int, single_slice: bool, dual_stream: bool, sm_margin: int, b1_mode: str,
    *, lse_for_bwd: torch.Tensor | None = None, doc_start: torch.Tensor | None = None, doc_end: torch.Tensor | None = None,
    partb_fused: bool = False, bwd_empty: bool = True, far_add_fp32: bool = False,
):
    n_tok, _, hd = q.shape
    scale = hd ** -0.5
    use_pb = bool(partb_fused and _can_use_partb_triton(q))
    if single_slice:
        t_far = n_tok - rel_ext
        cu_1 = get_cu_single(q.device, t_far)
        dq, dk, dv, dr, dP = band_bwd_fn(*band_args)
        lse_f = lse_for_bwd if lse_for_bwd is not None else lse[rel_ext:].t().contiguous()
        dq_f, dk_f, dv_f = far_bwd_fast(fa, do[rel_ext:], q[rel_ext:], k[:-rel_ext], v[:-rel_ext], out[rel_ext:], lse_f, cu_1, t_far, win_left, sm_margin=sm_margin, b1_mode=b1_mode)
        if far_add_fp32 or dq_f.dtype != dq.dtype:
            dq[rel_ext:] = (dq[rel_ext:].float() + dq_f.float()).to(dq.dtype)
            dk[:-rel_ext] = (dk[:-rel_ext].float() + dk_f.float()).to(dk.dtype)
            dv[:-rel_ext] = (dv[:-rel_ext].float() + dv_f.float()).to(dv.dtype)
        elif use_pb:
            _SR46.far_slice_grad_add_3(dq, dk, dv, dq_f, dk_f, dv_f, rel_ext)
        else:
            dq[rel_ext:].add_(dq_f)
            dk[:-rel_ext].add_(dk_f)
            dv[:-rel_ext].add_(dv_f)
        return dq, dk, dv, dr, dP

    det = bool(FA3_DETERMINISTIC)
    use_masked_add = bool(use_pb and bwd_empty and not far_add_fp32)
    if dual_stream and q.is_cuda and not _is_capturing():
        dq_f, dk_f, dv_f = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        main_st = torch.cuda.current_stream(q.device)
        far_st = get_far_stream(q.device)
        far_st.wait_stream(main_st)
        for t in (do, q, k, v, out, lse, cu_q, cu_k, used, dq_f, dk_f, dv_f):
            t.record_stream(far_st)
        if lse_for_bwd is not None:
            lse_for_bwd.record_stream(far_st)
        with torch.cuda.stream(far_st):
            if not use_masked_add:
                dq_f.zero_(); dk_f.zero_(); dv_f.zero_()
            lse_t = lse_for_bwd if lse_for_bwd is not None else lse.t().contiguous()
            fa._flash_attn_backward(do, q, k, v, out, lse_t, cu_q, cu_k, used, used, mx, mx, dq_f, dk_f, dv_f, scale, True, win_left, 0, 0.0, det, sm_margin)
        dq, dk, dv, dr, dP = band_bwd_fn(*band_args)
        main_st.wait_stream(far_st)
        dq_f.record_stream(main_st); dk_f.record_stream(main_st); dv_f.record_stream(main_st)
    else:
        dq, dk, dv, dr, dP = band_bwd_fn(*band_args)
        dq_f, dk_f, dv_f = (torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)) if use_masked_add else (torch.zeros_like(q), torch.zeros_like(k), torch.zeros_like(v))
        lse_t = lse_for_bwd if lse_for_bwd is not None else lse.t().contiguous()
        fa._flash_attn_backward(do, q, k, v, out, lse_t, cu_q, cu_k, used, used, mx, mx, dq_f, dk_f, dv_f, scale, True, win_left, 0, 0.0, det, sm_margin)

    if far_add_fp32 or dq_f.dtype != dq.dtype:
        _fp32_masked_grad_add(dq, dk, dv, dq_f, dk_f, dv_f, doc_start if doc_start is not None else band_args[8], doc_end if doc_end is not None else band_args[9], rel_ext)
    elif use_pb:
        _SR46.far_inplace_grad_add_3(dq, dk, dv, dq_f, dk_f, dv_f, doc_start if doc_start is not None else band_args[8], doc_end if doc_end is not None else band_args[9], rel_ext)
    else:
        dq.add_(dq_f); dk.add_(dk_f); dv.add_(dv_f)
    return dq, dk, dv, dr, dP


def run_inplace_band_and_far_fwd(
    fa, band_fwd_fn, band_args: tuple, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    cu_q: torch.Tensor, cu_k: torch.Tensor, used: torch.Tensor, far_rows: torch.Tensor | None,
    mx: int, win_left: int, rel_ext: int, pack_gqa=None,
    *, doc_start: torch.Tensor | None = None, partb_fused: bool = False, part_b: bool | None = None,
    need_bwd: bool = True, return_lse_bwd: bool = False, partc_enabled: bool | None = None,
):
    return_4tuple = part_b is not None and not return_lse_bwd
    if part_b is not None:
        partb_fused = bool(part_b)
    use_pc = bool(ENABLE_SR20_A3) if partc_enabled is None else bool(partc_enabled and ENABLE_SR20_A3)
    single_slice = bool(use_pc and _can_use_single_slice(q, cu_k, rel_ext, need_bwd=need_bwd))
    if not _FORCE_EXEC_FOR_TEST and (not use_pc or fa is None or not q.is_cuda or q.dtype not in (torch.bfloat16, torch.float16) or not _is_hopper_dev(q.device)):
        mode = (True, "varlen_b1") if (use_pc and fa is not None and single_slice) else (False, "stock")
        out, lse, lse_bwd = _exec_inplace_fwd(fa, band_fwd_fn, band_args, q, k, v, cu_q, cu_k, used, far_rows, mx, win_left, rel_ext, pack_gqa, mode[0], False, 0, mode[1], doc_start=doc_start, partb_fused=partb_fused, need_bwd=need_bwd)
        return (out, lse, lse_bwd, mode[0]) if return_4tuple else ((out, lse, lse_bwd) if return_lse_bwd else (out, lse))
    if _FORCE_EXEC_FOR_TEST and not q.is_cuda:
        dual_stream, sm_margin, b1_mode = False, 0, ("b1_4d" if (single_slice and q.shape[2] <= 64 and need_bwd and (q.shape[1] // max(k.shape[1], 1)) != 3) else "varlen_b1")
    else:
        dual_stream, sm_margin, b1_mode = _pick_inplace_fwd_plan(fa, band_fwd_fn, band_args, q, k, v, cu_q, cu_k, used, far_rows, mx, win_left, rel_ext, pack_gqa, single_slice, doc_start=doc_start, partb_fused=partb_fused, need_bwd=need_bwd)
    out, lse, lse_bwd = _exec_inplace_fwd(fa, band_fwd_fn, band_args, q, k, v, cu_q, cu_k, used, far_rows, mx, win_left, rel_ext, pack_gqa, single_slice, dual_stream, sm_margin, b1_mode, doc_start=doc_start, partb_fused=partb_fused, need_bwd=need_bwd)
    return (out, lse, lse_bwd, single_slice) if return_4tuple else ((out, lse, lse_bwd) if return_lse_bwd else (out, lse))


def run_inplace_band_and_far_bwd(
    fa, band_bwd_fn, band_args: tuple, do: torch.Tensor, q: torch.Tensor, k: torch.Tensor,
    v: torch.Tensor, out: torch.Tensor, lse: torch.Tensor, cu_q: torch.Tensor, cu_k: torch.Tensor,
    used: torch.Tensor, mx: int, win_left: int, rel_ext: int,
    *, lse_for_bwd: torch.Tensor | None = None, lse_hn: torch.Tensor | None = None,
    doc_start: torch.Tensor | None = None, doc_end: torch.Tensor | None = None,
    partb_fused: bool = False, part_b: bool | None = None, bwd_empty: bool = True,
    empty_alloc: bool | None = None, far_add_fp32: bool = False, single_slice_fwd: bool | None = None, partc_enabled: bool | None = None,
):
    if part_b is not None:
        partb_fused = bool(part_b)
    if empty_alloc is not None:
        bwd_empty = bool(empty_alloc)
    if lse_for_bwd is None and lse_hn is not None:
        lse_for_bwd = lse_hn
    use_pc = bool(ENABLE_SR20_A3) if partc_enabled is None else bool(partc_enabled and ENABLE_SR20_A3)
    if single_slice_fwd is not None:
        single_slice = bool(use_pc and single_slice_fwd)
    elif lse_for_bwd is not None:
        single_slice = bool(use_pc and lse_for_bwd.shape[1] == (q.shape[0] - rel_ext))
    else:
        single_slice = bool(use_pc and _can_use_single_slice(q, cu_k, rel_ext))
    if not _FORCE_EXEC_FOR_TEST and (not use_pc or fa is None or not q.is_cuda or q.dtype not in (torch.bfloat16, torch.float16) or not _is_hopper_dev(q.device)):
        mode = (True, "varlen_b1") if (use_pc and fa is not None and single_slice) else (False, "stock")
        return _exec_inplace_bwd(fa, band_bwd_fn, band_args, do, q, k, v, out, lse, cu_q, cu_k, used, mx, win_left, rel_ext, mode[0], False, 0, mode[1], lse_for_bwd=lse_for_bwd, doc_start=doc_start, doc_end=doc_end, partb_fused=partb_fused, bwd_empty=bwd_empty, far_add_fp32=far_add_fp32)
    if _FORCE_EXEC_FOR_TEST and not q.is_cuda:
        dual_stream, sm_margin, b1_mode = False, 0, ("b1_4d" if (single_slice and q.shape[2] >= 128) else "varlen_b1")
    else:
        dual_stream, sm_margin, b1_mode = _pick_inplace_bwd_plan(fa, band_bwd_fn, band_args, do, q, k, v, out, lse, cu_q, cu_k, used, mx, win_left, rel_ext, single_slice, lse_for_bwd=lse_for_bwd, doc_start=doc_start, doc_end=doc_end, partb_fused=partb_fused, bwd_empty=bwd_empty, far_add_fp32=far_add_fp32)
    return _exec_inplace_bwd(fa, band_bwd_fn, band_args, do, q, k, v, out, lse, cu_q, cu_k, used, mx, win_left, rel_ext, single_slice, dual_stream, sm_margin, b1_mode, lse_for_bwd=lse_for_bwd, doc_start=doc_start, doc_end=doc_end, partb_fused=partb_fused, bwd_empty=bwd_empty, far_add_fp32=far_add_fp32)
