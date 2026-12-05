"""Area A3 Part C v3.1 (sr-20) + Part A (`FAR_INPLACE`, sr-69) + Part B v3 (`sr46_a3_inplace_fusions`, sr-46):
Hopper FA3 backward/forward fast dispatch (`0.00 GiB` persistent scratch by default, fixed deterministic Hopper
launch plans, single-doc `single_slice` `b1_4d` / `varlen_b1` fused Triton merge & grad-add, and short-doc skip).

Scope (ANNOUNCEMENTS.md Rules 2, 12, 13; [KERNEL][A3] plan #f008a21 Part A + Part B + Part C):
  1. Zero-cost all-short-doc skip (`max_seqlen <= rel_ext` => `_far_desc` returns `None`, skipping FA3 fwd, merge, & bwd;
     disabled under `need_bwd=False` so `causal_check` is strictly invariant to future EOS tokens).
  2. Single-doc `[0, N]` (`cu_seqlens.numel() == 2`) zero-memset contiguous-slice `[rel_ext:]` / `[:-rel_ext]` path:
     - Fixed Hopper dispatch (`AUTOTUNE_HOPPER = False`, `ENABLE_DUAL_FWD = False`): `b1_4d` fwd for `hd<=64 & GQA!=3`,
       `varlen_b1` fwd for `GQA=3` / `hd>=128` (`0.0-ULP` bit-exact to `Part A+B`), and single-stream `b1_4d` bwd at
       `hd>=128` (`1.2B`).
     - With `A3_PARTB_FUSED=True`: fuses single-doc LSE merge + `[H, T_far]` backward `lse_hn` transpose into
       1 zero-spill Triton launch (`far_merge_slice_inplace`) and fuses `(dq, dk, dv)` accumulation into 1 zero-spill
       Triton launch (`far_slice_grad_add_3`) (`0` `.zero_()`, `0` `lse.t()`).
  3. Multi-doc `FAR_INPLACE` (`cu_k.numel() > 2`):
     - With `A3_PARTB_FUSED=True` + `A3_BWD_EMPTY=True`: allocates unzeroed `empty_like` buffers (`ENABLE_BWD_SCRATCH = False`
       by default -> `0.00 GiB` persistent scratch overhead) and masks non-far rows inside `far_inplace_grad_add_3`
       (`0` `.zero_()` memsets, `0` `lse.t().contiguous()`, `0` Triton atomics).
     - Fixed Hopper backward plan: single-stream at `hd >= 128` (`1.2B`); dual-stream `sm_margin = 0 if 132 % H == 0 else 8`
       only at `hd <= 64` & `4096 <= mx < 16384` (unless `STATIC_HOPPER_PLAN = True`).

Nothing changes at import (`ENABLE_SR20_A3 = False` until enabled by `inkling_attn_fused.set_a3_enabled(True)`).
"""
from __future__ import annotations

import atexit
import os
import torch
import torch.nn.functional as F

import sr46_a3_inplace_fusions as _SR46

ENABLE_SR20_A3 = os.environ.get("SR20_A3_BWD", "0") == "1"
ENABLE_FULL_QSR_FUSE = os.environ.get("SR20_A3_QSR", "0") != "0"
ENABLE_DUAL_BWD = os.environ.get("SR20_A3_DUAL_BWD", "1") != "0"
ENABLE_DUAL_FWD = os.environ.get("SR20_A3_DUAL_FWD", "0") != "0"
ENABLE_SINGLE_SLICE = os.environ.get("SR20_A3_SINGLE_SLICE", "1") != "0"
ENABLE_BWD_SCRATCH = os.environ.get("SR20_A3_SCRATCH", "0") != "0"
STATIC_HOPPER_PLAN = os.environ.get("SR20_A3_STATIC_PLAN", "0") != "0"
AUTOTUNE_HOPPER = os.environ.get("SR20_A3_AUTOTUNE", "0") != "0"
FA3_DETERMINISTIC = os.environ.get("SR20_A3_FA3_DET", "0") == "1"
_FORCE_EXEC_FOR_TEST = False

_IS_HOPPER_DEV: dict[int, bool] = {}
_FAR_STREAMS: dict[int, torch.cuda.Stream] = {}
_CU_SINGLE_CACHE: dict[tuple[int, int], torch.Tensor] = {}
_BWD_SCRATCH: dict[tuple[int, torch.dtype, int, int, int], tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_STATIC_BWD_SCRATCH = _BWD_SCRATCH
_BWD_PLAN_CACHE: dict[tuple, tuple[bool, int, str]] = {}
_FWD_PLAN_CACHE: dict[tuple, tuple[bool, int, str]] = {}
_SR20_REPORT: list[str] = []

BWD_TOL = (2e-3, 2e-2)
FWD_TOL = (2e-3, 2e-2)
DUAL_WIN_RATIO = 0.98  # require >= 2.0% and >= 0.15 ms speedup to enable dual-stream overlap
DUAL_MIN_SAVE_MS = 0.15


_ATEXIT_REG = False


def _sr20_atexit() -> None:
    if _SR20_REPORT:
        print("[sr20_a3 summary] " + " || ".join(_SR20_REPORT), flush=True)
        _SR20_REPORT.clear()


def _say(msg: str) -> None:
    global _ATEXIT_REG
    if os.environ.get("RANK", "0") == "0":
        if not _ATEXIT_REG:
            atexit.register(_sr20_atexit)
            _ATEXIT_REG = True
        _SR20_REPORT.append(msg)
        print(msg, flush=True)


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
    """Power-of-2 bucket >= 2048 so training shapes (32768, 65536) map 1-to-1 while unpadded nanotb.score sessions hit <= 5 keys."""
    return 1 << max(11, (int(n_tok) - 1).bit_length())


def _uninf(x):
    if not isinstance(x, torch.Tensor):
        return x
    return x.detach().clone() if x.is_inference() else x.detach()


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


def _get_bwd_scratch(n_rows: int, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _, h, hd = q.shape
    kv = k.shape[1]
    dev = q.device
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    key = (idx, q.dtype, h, kv, hd)
    cur = _BWD_SCRATCH.get(key)
    if cur is None or cur[0] < n_rows:
        cap = max(int(n_rows), 32768)
        with torch.inference_mode(False), torch.no_grad():
            dq_b = torch.empty((cap, h, hd), dtype=q.dtype, device=dev)
            dk_b = torch.empty((cap, kv, hd), dtype=k.dtype, device=dev)
            dv_b = torch.empty((cap, kv, hd), dtype=k.dtype, device=dev)
        _BWD_SCRATCH[key] = cur = (cap, dq_b, dk_b, dv_b)
    _, dq_b, dk_b, dv_b = cur
    return dq_b[:n_rows], dk_b[:n_rows], dv_b[:n_rows]


def _rel_cmp(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
    d = (a.float() - b.float()).abs()
    rms = float(d.norm() / b.float().norm().clamp_min(1e-12))
    mx = float(d.max() / b.float().abs().max().clamp_min(1e-12))
    return rms, mx


def _time_cuda_ms(fn, reps: int = 6) -> float:
    fn()
    torch.cuda.synchronize()
    e0 = torch.cuda.Event(enable_timing=True)
    e1 = torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(reps):
        fn()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / reps


def far_fwd_fast(
    fa,
    qf: torch.Tensor,
    kf: torch.Tensor,
    vf: torch.Tensor,
    cu_f: torch.Tensor,
    mx: int,
    win_left: int,
    sm_margin: int = 0,
    b1_mode: str = "varlen_b1",
    pack_gqa=None,
):
    """Hopper FA3 forward on contiguous/packed far tensors with `mx == T_far` 4D `B=1` fast path."""
    t_far, h, hd = qf.shape
    scale = hd ** -0.5
    if mx == t_far and t_far > 0:
        if b1_mode == "b1_4d":
            kv = kf.shape[1]
            o4, lse3 = fa._flash_attn_forward(
                qf.view(1, t_far, h, hd),
                kf.view(1, t_far, kv, hd),
                vf.view(1, t_far, kv, hd),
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
    fa,
    do_f: torch.Tensor,
    qf: torch.Tensor,
    kf: torch.Tensor,
    vf: torch.Tensor,
    out_f: torch.Tensor,
    lse_f: torch.Tensor,
    cu_f: torch.Tensor,
    mx: int,
    win_left: int,
    sm_margin: int = 0,
    b1_mode: str = "varlen_b1",
    use_scratch: bool = False,
    prealloc: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
):
    """Hopper FA3 backward on contiguous/packed far tensors with zero-memset `empty_like` & `mx == T_far` 4D `B=1`."""
    t_far, h, hd = qf.shape
    kv = kf.shape[1]
    scale = hd ** -0.5
    if prealloc is not None:
        dq, dk, dv = prealloc
    elif use_scratch and qf.is_cuda:
        dq, dk, dv = _get_bwd_scratch(t_far, qf, kf)
    else:
        dq, dk, dv = torch.empty_like(qf), torch.empty_like(kf), torch.empty_like(vf)

    if mx == t_far and t_far > 0:
        if b1_mode == "b1_4d":
            fa._flash_attn_backward(
                do_f.view(1, t_far, h, hd),
                qf.view(1, t_far, h, hd),
                kf.view(1, t_far, kv, hd),
                vf.view(1, t_far, kv, hd),
                out_f.view(1, t_far, h, hd),
                lse_f.view(1, h, t_far),
                None, None, None, None, t_far, t_far,
                dq.view(1, t_far, h, hd),
                dk.view(1, t_far, kv, hd),
                dv.view(1, t_far, kv, hd),
                scale, True, win_left, 0, 0.0, bool(FA3_DETERMINISTIC), sm_margin,
            )
            return dq, dk, dv
        if b1_mode == "varlen_b1" and cu_f.numel() != 2:
            cu_f = get_cu_single(qf.device, t_far)

    fa._flash_attn_backward(
        do_f, qf, kf, vf, out_f, lse_f, cu_f, cu_f, None, None, mx, mx,
        dq, dk, dv, scale, True, win_left, 0, 0.0, bool(FA3_DETERMINISTIC), sm_margin,
    )
    return dq, dk, dv


# ------------------------------------------------------- Part A (`FAR_INPLACE`) + Part B (`sr-46`) + Part C (`sr-20`)

def _fp32_masked_grad_add(
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    dq_f: torch.Tensor,
    dk_f: torch.Tensor,
    dv_f: torch.Tensor,
    doc_start: torch.Tensor,
    doc_end: torch.Tensor,
    rel_ext: int,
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


def _exec_inplace_bwd(
    fa,
    band_bwd_fn,
    band_args: tuple,
    do: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    cu_q: torch.Tensor,
    cu_k: torch.Tensor,
    used: torch.Tensor,
    mx: int,
    win_left: int,
    rel_ext: int,
    single_slice: bool,
    dual_stream: bool,
    sm_margin: int,
    b1_mode: str,
    use_scratch: bool = True,
    *,
    lse_for_bwd: torch.Tensor | None = None,
    doc_start: torch.Tensor | None = None,
    doc_end: torch.Tensor | None = None,
    partb_fused: bool = False,
    bwd_empty: bool = True,
    far_add_fp32: bool = False,
):
    n_tok, _, hd = q.shape
    scale = hd ** -0.5
    use_pb = bool(partb_fused and _can_use_partb_triton(q))

    if single_slice:
        t_far = n_tok - rel_ext
        cu_1 = get_cu_single(q.device, t_far)
        if dual_stream and q.is_cuda and not _is_capturing():
            qf_s, kf_s, vf_s = q[rel_ext:], k[:-rel_ext], v[:-rel_ext]
            pre_s = (
                _get_bwd_scratch(t_far, qf_s, kf_s)
                if use_scratch
                else (torch.empty_like(qf_s), torch.empty_like(kf_s), torch.empty_like(vf_s))
            )
            main_st = torch.cuda.current_stream(q.device)
            far_st = get_far_stream(q.device)
            far_st.wait_stream(main_st)
            for t in (do, q, k, v, out, lse, cu_1, *pre_s):
                t.record_stream(far_st)
            if lse_for_bwd is not None:
                lse_for_bwd.record_stream(far_st)
            with torch.cuda.stream(far_st):
                lse_f = lse_for_bwd if lse_for_bwd is not None else lse[rel_ext:].t().contiguous()
                dq_f, dk_f, dv_f = far_bwd_fast(
                    fa, do[rel_ext:], qf_s, kf_s, vf_s, out[rel_ext:],
                    lse_f, cu_1, t_far, win_left, sm_margin=sm_margin, b1_mode=b1_mode,
                    use_scratch=use_scratch, prealloc=pre_s,
                )
            dq, dk, dv, dr, dP = band_bwd_fn(*band_args)
            main_st.wait_stream(far_st)
            dq_f.record_stream(main_st)
            dk_f.record_stream(main_st)
            dv_f.record_stream(main_st)
        else:
            dq, dk, dv, dr, dP = band_bwd_fn(*band_args)
            lse_f = lse_for_bwd if lse_for_bwd is not None else lse[rel_ext:].t().contiguous()
            dq_f, dk_f, dv_f = far_bwd_fast(
                fa, do[rel_ext:], q[rel_ext:], k[:-rel_ext], v[:-rel_ext], out[rel_ext:],
                lse_f, cu_1, t_far, win_left, sm_margin=sm_margin, b1_mode=b1_mode, use_scratch=use_scratch,
            )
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

    # Multi-doc FAR_INPLACE (`cu_k.numel() > 2`):
    # With `partb_fused=True` + `bwd_empty=True`, `_get_bwd_scratch` skips all 3 `.zero_()` memsets because
    # `far_inplace_grad_add_3` masks non-far rows via `doc_start`/`doc_end` (`0` empty_like, `0` zero_, `1` add kernel).
    use_masked_add = bool(use_pb and bwd_empty and not far_add_fp32)
    if dual_stream and q.is_cuda and not _is_capturing():
        if use_scratch:
            dq_f, dk_f, dv_f = _get_bwd_scratch(n_tok, q, k)
        else:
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
                dq_f.zero_()
                dk_f.zero_()
                dv_f.zero_()
            lse_t = lse_for_bwd if lse_for_bwd is not None else lse.t().contiguous()
            fa._flash_attn_backward(
                do, q, k, v, out, lse_t, cu_q, cu_k, used, used, mx, mx,
                dq_f, dk_f, dv_f, scale, True, win_left, 0, 0.0, bool(FA3_DETERMINISTIC), sm_margin,
            )
        dq, dk, dv, dr, dP = band_bwd_fn(*band_args)
        main_st.wait_stream(far_st)
        dq_f.record_stream(main_st)
        dk_f.record_stream(main_st)
        dv_f.record_stream(main_st)
    else:
        dq, dk, dv, dr, dP = band_bwd_fn(*band_args)
        if use_scratch and q.is_cuda:
            dq_f, dk_f, dv_f = _get_bwd_scratch(n_tok, q, k)
            if not use_masked_add:
                dq_f.zero_()
                dk_f.zero_()
                dv_f.zero_()
        elif use_masked_add:
            dq_f, dk_f, dv_f = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        else:
            dq_f, dk_f, dv_f = torch.zeros_like(q), torch.zeros_like(k), torch.zeros_like(v)
        lse_t = lse_for_bwd if lse_for_bwd is not None else lse.t().contiguous()
        fa._flash_attn_backward(
            do, q, k, v, out, lse_t, cu_q, cu_k, used, used, mx, mx,
            dq_f, dk_f, dv_f, scale, True, win_left, 0, 0.0, bool(FA3_DETERMINISTIC), sm_margin,
        )

    if far_add_fp32 or dq_f.dtype != dq.dtype:
        ds = doc_start if doc_start is not None else band_args[8]
        de = doc_end if doc_end is not None else band_args[9]
        _fp32_masked_grad_add(dq, dk, dv, dq_f, dk_f, dv_f, ds, de, rel_ext)
    elif use_pb:
        ds = doc_start if doc_start is not None else band_args[8]
        de = doc_end if doc_end is not None else band_args[9]
        _SR46.far_inplace_grad_add_3(dq, dk, dv, dq_f, dk_f, dv_f, ds, de, rel_ext)
    else:
        dq.add_(dq_f)
        dk.add_(dk_f)
        dv.add_(dv_f)
    return dq, dk, dv, dr, dP


def _pick_inplace_bwd_plan(
    fa,
    band_bwd_fn,
    band_args: tuple,
    do: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    cu_q: torch.Tensor,
    cu_k: torch.Tensor,
    used: torch.Tensor,
    mx: int,
    win_left: int,
    rel_ext: int,
    single_slice: bool,
    *,
    lse_for_bwd: torch.Tensor | None = None,
    doc_start: torch.Tensor | None = None,
    doc_end: torch.Tensor | None = None,
    partb_fused: bool = False,
    bwd_empty: bool = True,
    far_add_fp32: bool = False,
) -> tuple[bool, int, str]:
    n_tok, h, hd = q.shape
    kv = k.shape[1]
    n_bkt = _tok_bucket(n_tok)
    mx_bucket = 0 if single_slice else (2 if mx >= 16384 else (1 if mx >= 4096 else 0))
    use_v2 = bool(getattr(_SR46, "USE_V2", False)) if partb_fused else False
    use_v3 = bool(getattr(_SR46, "USE_V3", False)) if (partb_fused and use_v2) else False
    key = (
        "inplace_bwd", n_bkt, h, kv, hd, int(win_left), bool(single_slice), mx_bucket,
        bool(partb_fused), use_v2, use_v3, bool(ENABLE_DUAL_BWD), bool(STATIC_HOPPER_PLAN), bool(AUTOTUNE_HOPPER),
    )
    cached = _BWD_PLAN_CACHE.get(key)
    if cached is not None:
        return cached

    if (
        not ENABLE_SR20_A3
        or fa is None
        or not q.is_cuda
        or q.dtype not in (torch.bfloat16, torch.float16)
        or not _is_hopper_dev(q.device)
    ):
        plan = (False, 0, "stock")
        _BWD_PLAN_CACHE[key] = plan
        return plan

    if n_tok <= 4096 or (not single_slice and mx < 4096):
        plan = (False, 0, "varlen_b1")
        _BWD_PLAN_CACHE[key] = plan
        return plan

    if STATIC_HOPPER_PLAN or _is_capturing():
        plan = (False, 0, "b1_4d" if (single_slice and hd >= 128) else "varlen_b1")
        _BWD_PLAN_CACHE[key] = plan
        return plan

    # Zero-stall Hopper DDP plan (`AUTOTUNE_HOPPER=False` default):
    #   - `hd >= 128` (`1.2B`): single-stream `(False, 0, "b1_4d" if single_slice else "varlen_b1")` avoids mid-run
    #     per-rank `cuda.synchronize()` DDP stalls (`+14.1s` / `+355ms` p90), secondary-stream FA3 `dq_accum` pool
    #     growth (`33.66 GiB` peak unchanged), and SM/L2 contention with `gl128` + ZeRO-1 `reduce_scatter`, while
    #     guaranteeing `b1_4d` on `1_2b single` (`-1.292 ms/call = -15.50 ms/step`).
    #   - `hd <= 64` (`130M`, `300M`, `520M`): `s1m0` and `s0m2` (`mx >= 16384`) use `(False, 0, "varlen_b1")`, while
    #     `s0m1` (`4096 <= mx < 16384`) overlaps `far || band` with `sm_margin = 0` when `132 % H == 0` (`300M` `H=12`)
    #     and `sm_margin = 8` otherwise (`130M` `H=8`, `520M` `H=16`).
    if not AUTOTUNE_HOPPER:
        if hd >= 128:
            plan = (False, 0, "b1_4d" if single_slice else "varlen_b1")
        elif ENABLE_DUAL_BWD and (not single_slice) and mx_bucket == 1:
            plan = (True, 0 if (132 % max(h, 1) == 0) else 8, "varlen_b1")
        else:
            plan = (False, 0, "varlen_b1")
        _BWD_PLAN_CACHE[key] = plan
        return plan

    try:
        with torch.inference_mode(False), torch.no_grad():
            _ = band_bwd_fn(*band_args)
            best_b1 = "varlen_b1"
            b1_msg = "multi_varlen"
            if single_slice:
                t_far = n_tok - rel_ext
                cu_1 = get_cu_single(q.device, t_far)
                lse_f = lse_for_bwd if lse_for_bwd is not None else lse[rel_ext:].t().contiguous()
                dq_ref, dk_ref, dv_ref = far_bwd_fast(
                    fa, do[rel_ext:], q[rel_ext:], k[:-rel_ext], v[:-rel_ext], out[rel_ext:],
                    lse_f, cu_1, t_far, win_left, 0, "stock", False,
                )
                best_b1_ms = _time_cuda_ms(
                    lambda: far_bwd_fast(
                        fa, do[rel_ext:], q[rel_ext:], k[:-rel_ext], v[:-rel_ext], out[rel_ext:],
                        lse_f, cu_1, t_far, win_left, 0, "varlen_b1", True,
                    ),
                    reps=5,
                )
                b1_msg = f"varlen_b1={best_b1_ms:.2f}ms"
                try:
                    dq_4d, dk_4d, dv_4d = far_bwd_fast(
                        fa, do[rel_ext:], q[rel_ext:], k[:-rel_ext], v[:-rel_ext], out[rel_ext:],
                        lse_f, cu_1, t_far, win_left, 0, "b1_4d", False,
                    )
                    errs = [_rel_cmp(dq_4d, dq_ref), _rel_cmp(dk_4d, dk_ref), _rel_cmp(dv_4d, dv_ref)]
                    ok_4d = all(r < BWD_TOL[0] and m < BWD_TOL[1] for r, m in errs)
                    t_4d = _time_cuda_ms(
                        lambda: far_bwd_fast(
                            fa, do[rel_ext:], q[rel_ext:], k[:-rel_ext], v[:-rel_ext], out[rel_ext:],
                            lse_f, cu_1, t_far, win_left, 0, "b1_4d", True,
                        ),
                        reps=5,
                    )
                    b1_msg += f" b1_4d={'OK' if ok_4d else 'ERR'}({t_4d:.2f}ms)"
                    if ok_4d and t_4d < best_b1_ms * 0.995:
                        best_b1, best_b1_ms = "b1_4d", t_4d
                except Exception as exc:  # noqa: BLE001
                    b1_msg += f" b1_4d={type(exc).__name__}"

            def _run_cand(dual: bool, margin: int):
                return _exec_inplace_bwd(
                    fa, band_bwd_fn, band_args, do, q, k, v, out, lse, cu_q, cu_k, used,
                    mx, win_left, rel_ext, single_slice, dual, margin, best_b1, True,
                    lse_for_bwd=lse_for_bwd, doc_start=doc_start, doc_end=doc_end,
                    partb_fused=partb_fused, bwd_empty=bwd_empty, far_add_fp32=far_add_fp32,
                )

            best_dual, best_margin = False, 0
            dual_msg = "dual_bwd=off"
            if ENABLE_DUAL_BWD:
                seq_ms = _time_cuda_ms(lambda: _run_cand(False, 0), reps=7)
                best_ms = seq_ms
                dual_msg = f"seq={seq_ms:.2f}ms"
                ref_outs = _exec_inplace_bwd(
                    fa, band_bwd_fn, band_args, do, q, k, v, out, lse, cu_q, cu_k, used,
                    mx, win_left, rel_ext, single_slice, False, 0, best_b1, False,
                    lse_for_bwd=lse_for_bwd, doc_start=doc_start, doc_end=doc_end,
                    partb_fused=partb_fused, bwd_empty=bwd_empty, far_add_fp32=far_add_fp32,
                )
                for margin in (0, 8, 16, 24, 32):
                    try:
                        cand_outs = _run_cand(True, margin)
                        errs = [_rel_cmp(c, r) for c, r in zip(cand_outs[:3], ref_outs[:3])]
                        ok_m = all(r < BWD_TOL[0] and m < BWD_TOL[1] for r, m in errs)
                        t_m = _time_cuda_ms(lambda m=margin: _run_cand(True, m), reps=7)
                        dual_msg += f" | m{margin}={'OK' if ok_m else 'ERR'}({t_m:.2f}ms)"
                        thresh = min(seq_ms * DUAL_WIN_RATIO, seq_ms - DUAL_MIN_SAVE_MS) if not best_dual else best_ms * 0.995
                        if ok_m and t_m < thresh:
                            best_dual, best_margin, best_ms = True, margin, t_m
                    except Exception as exc:  # noqa: BLE001
                        dual_msg += f" | m{margin}={type(exc).__name__}"

            plan = (best_dual, best_margin, best_b1)
            _say(
                f"[a3_ibwd] N={n_tok} H={h}/{kv} hd={hd} s1={int(single_slice)} pb={int(partb_fused)} "
                f"{b1_msg} | {dual_msg} -> dual={int(best_dual)} m={best_margin} {best_b1}"
            )
    except Exception as exc:  # noqa: BLE001
        _say(f"[a3_ibwd] fallback N={n_tok} H={h}/{kv} hd={hd}: {type(exc).__name__}: {str(exc)[:200]}")
        plan = (False, 0, "varlen_b1")

    _BWD_PLAN_CACHE[key] = plan
    return plan


def run_inplace_band_and_far_bwd(
    fa,
    band_bwd_fn,
    band_args: tuple,
    do: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    cu_q: torch.Tensor,
    cu_k: torch.Tensor,
    used: torch.Tensor,
    mx: int,
    win_left: int,
    rel_ext: int,
    *,
    lse_for_bwd: torch.Tensor | None = None,
    lse_hn: torch.Tensor | None = None,
    doc_start: torch.Tensor | None = None,
    doc_end: torch.Tensor | None = None,
    partb_fused: bool = False,
    part_b: bool | None = None,
    bwd_empty: bool = True,
    empty_alloc: bool | None = None,
    far_add_fp32: bool = False,
    single_slice_fwd: bool | None = None,
    partc_enabled: bool | None = None,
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
    if not _FORCE_EXEC_FOR_TEST and (
        not use_pc
        or fa is None
        or not q.is_cuda
        or q.dtype not in (torch.bfloat16, torch.float16)
        or not _is_hopper_dev(q.device)
    ):
        if use_pc and fa is not None and single_slice:
            return _exec_inplace_bwd(
                fa, band_bwd_fn, band_args, do, q, k, v, out, lse, cu_q, cu_k, used,
                mx, win_left, rel_ext, True, False, 0, "varlen_b1", False,
                lse_for_bwd=lse_for_bwd, doc_start=doc_start, doc_end=doc_end,
                partb_fused=partb_fused, bwd_empty=bwd_empty, far_add_fp32=far_add_fp32,
            )
        return _exec_inplace_bwd(
            fa, band_bwd_fn, band_args, do, q, k, v, out, lse, cu_q, cu_k, used,
            mx, win_left, rel_ext, False, False, 0, "stock", False,
            lse_for_bwd=lse_for_bwd, doc_start=doc_start, doc_end=doc_end,
            partb_fused=partb_fused, bwd_empty=bwd_empty, far_add_fp32=far_add_fp32,
        )

    if _FORCE_EXEC_FOR_TEST and not q.is_cuda:
        dual_stream, sm_margin, b1_mode = False, 0, ("b1_4d" if (single_slice and q.shape[2] >= 128) else "varlen_b1")
        use_scratch = False
    else:
        dual_stream, sm_margin, b1_mode = _pick_inplace_bwd_plan(
            fa, band_bwd_fn, band_args, do, q, k, v, out, lse, cu_q, cu_k, used, mx, win_left, rel_ext, single_slice,
            lse_for_bwd=lse_for_bwd, doc_start=doc_start, doc_end=doc_end,
            partb_fused=partb_fused, bwd_empty=bwd_empty, far_add_fp32=far_add_fp32,
        )
        use_scratch = bool(ENABLE_BWD_SCRATCH)
    return _exec_inplace_bwd(
        fa, band_bwd_fn, band_args, do, q, k, v, out, lse, cu_q, cu_k, used,
        mx, win_left, rel_ext, single_slice, dual_stream, sm_margin, b1_mode, use_scratch,
        lse_for_bwd=lse_for_bwd, doc_start=doc_start, doc_end=doc_end,
        partb_fused=partb_fused, bwd_empty=bwd_empty, far_add_fp32=far_add_fp32,
    )


def _exec_inplace_fwd(
    fa,
    band_fwd_fn,
    band_args: tuple,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_q: torch.Tensor,
    cu_k: torch.Tensor,
    used: torch.Tensor,
    far_rows: torch.Tensor | None,
    mx: int,
    win_left: int,
    rel_ext: int,
    pack_gqa,
    single_slice: bool,
    dual_stream: bool,
    sm_margin: int,
    b1_mode: str,
    *,
    doc_start: torch.Tensor | None = None,
    partb_fused: bool = False,
    need_bwd: bool = True,
):
    n_tok, _, hd = q.shape
    scale = hd ** -0.5
    use_pb = bool(partb_fused and _can_use_partb_triton(q))
    # Pin pack_gqa=False when not need_bwd so FA3's heuristic never depends on batch_size = cu_q.numel() - 1
    pack_gqa_use = False if (pack_gqa is None and not need_bwd) else pack_gqa

    if single_slice:
        t_far = n_tok - rel_ext
        cu_1 = get_cu_single(q.device, t_far)
        if dual_stream and q.is_cuda and not _is_capturing():
            main_st = torch.cuda.current_stream(q.device)
            far_st = get_far_stream(q.device)
            far_st.wait_stream(main_st)
            for t in (q, k, v, cu_1):
                t.record_stream(far_st)
            with torch.cuda.stream(far_st):
                o_f, lse_f = far_fwd_fast(
                    fa, q[rel_ext:], k[:-rel_ext], v[:-rel_ext], cu_1, t_far, win_left,
                    sm_margin=sm_margin, b1_mode=b1_mode, pack_gqa=pack_gqa_use,
                )
            out, lse = band_fwd_fn(*band_args)
            main_st.wait_stream(far_st)
            o_f.record_stream(main_st)
            lse_f.record_stream(main_st)
        else:
            out, lse = band_fwd_fn(*band_args)
            o_f, lse_f = far_fwd_fast(
                fa, q[rel_ext:], k[:-rel_ext], v[:-rel_ext], cu_1, t_far, win_left,
                sm_margin=sm_margin, b1_mode=b1_mode, pack_gqa=pack_gqa_use,
            )
        if use_pb:
            out, lse, lse_for_bwd = _SR46.far_merge_slice_inplace(out, lse, o_f, lse_f, rel_ext, save_lse_t=need_bwd)
            return out, lse, lse_for_bwd
        lse_b = lse[rel_ext:]
        lse_ft = lse_f.t()
        lse_t = torch.logaddexp(lse_b, lse_ft)
        o_m = out[rel_ext:].float() * torch.exp(lse_b - lse_t)[..., None] + \
            o_f.float() * torch.exp(lse_ft - lse_t)[..., None]
        out[rel_ext:] = o_m.to(q.dtype)
        lse[rel_ext:] = lse_t
        return out, lse, None

    if dual_stream and q.is_cuda and not _is_capturing():
        main_st = torch.cuda.current_stream(q.device)
        far_st = get_far_stream(q.device)
        far_st.wait_stream(main_st)
        for t in (q, k, v, cu_q, cu_k, used):
            t.record_stream(far_st)
        with torch.cuda.stream(far_st):
            o_f, lse_f = fa._flash_attn_forward(
                q, k, v, None, None, None, None, cu_q, cu_k, None, used, used, mx, mx,
                None, None, None, None, None, None, None, None, None, scale,
                causal=True, window_size_left=win_left, window_size_right=0, attention_chunk=0, softcap=0.0,
                num_splits=1, pack_gqa=pack_gqa_use, sm_margin=sm_margin,
            )[:2]
            lse_f = lse_f[:, :n_tok]
        out, lse = band_fwd_fn(*band_args)
        main_st.wait_stream(far_st)
        o_f.record_stream(main_st)
        lse_f.record_stream(main_st)
    else:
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
        out, lse, lse_for_bwd = _SR46.far_merge_inplace(out, lse, o_f, lse_f, ds, rel_ext, save_lse_t=need_bwd)
        return out, lse, lse_for_bwd

    if far_rows is None:
        ds = doc_start if doc_start is not None else band_args[6]
        idx = torch.arange(n_tok, device=ds.device, dtype=torch.int32)
        far_rows = (idx - ds.to(torch.int32)) >= rel_ext
    lse_ft = lse_f.t()
    lse_t = torch.logaddexp(lse, lse_ft)
    o_m = out.float() * torch.exp(lse - lse_t)[..., None] + o_f.float() * torch.exp(lse_ft - lse_t)[..., None]
    out = torch.where(far_rows[:, None, None], o_m.to(q.dtype), out)
    lse = torch.where(far_rows[:, None], lse_t, lse)
    return out, lse, None


def _pick_inplace_fwd_plan(
    fa,
    band_fwd_fn,
    band_args: tuple,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_q: torch.Tensor,
    cu_k: torch.Tensor,
    used: torch.Tensor,
    far_rows: torch.Tensor | None,
    mx: int,
    win_left: int,
    rel_ext: int,
    pack_gqa,
    single_slice: bool,
    *,
    doc_start: torch.Tensor | None = None,
    partb_fused: bool = False,
    need_bwd: bool = True,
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
        bool(partb_fused), use_v2, use_v3, bool(ENABLE_DUAL_FWD), bool(STATIC_HOPPER_PLAN), bool(AUTOTUNE_HOPPER),
    )
    cached = _FWD_PLAN_CACHE.get(key)
    if cached is not None:
        return cached

    if (
        not ENABLE_SR20_A3
        or fa is None
        or not q.is_cuda
        or q.dtype not in (torch.bfloat16, torch.float16)
        or not _is_hopper_dev(q.device)
    ):
        plan = (False, 0, "stock")
        _FWD_PLAN_CACHE[key] = plan
        return plan

    if n_tok <= 4096 or (not single_slice and mx < 4096):
        plan = (False, 0, "varlen_b1")
        _FWD_PLAN_CACHE[key] = plan
        return plan

    gqa = h // max(kv, 1)
    if STATIC_HOPPER_PLAN or (not ENABLE_DUAL_FWD and not AUTOTUNE_HOPPER) or _is_capturing():
        plan = (False, 0, "b1_4d" if (single_slice and hd <= 64 and gqa != 3) else "varlen_b1")
        _FWD_PLAN_CACHE[key] = plan
        return plan

    if not ENABLE_DUAL_FWD and (not single_slice or hd >= 128 or gqa == 3):
        plan = (False, 0, "varlen_b1")
        _FWD_PLAN_CACHE[key] = plan
        return plan

    try:
        with torch.inference_mode(False), torch.no_grad():
            qc, kc, vc = _uninf(q), _uninf(k), _uninf(v)
            b_args_c = (qc, kc, vc) + tuple(_uninf(x) for x in band_args[3:])
            _ = band_fwd_fn(*b_args_c)

            best_b1 = "varlen_b1"
            b1_msg = "multi_varlen"
            if single_slice:
                t_far = n_tok - rel_ext
                cu_1 = get_cu_single(qc.device, t_far)
                o_ref, l_ref = far_fwd_fast(fa, qc[rel_ext:], kc[:-rel_ext], vc[:-rel_ext], cu_1, t_far, win_left, 0, "stock", pack_gqa)
                best_b1_ms = _time_cuda_ms(
                    lambda: far_fwd_fast(fa, qc[rel_ext:], kc[:-rel_ext], vc[:-rel_ext], cu_1, t_far, win_left, 0, "varlen_b1", pack_gqa),
                    reps=5,
                )
                b1_msg = f"varlen_b1={best_b1_ms:.2f}ms"
                try:
                    o_4d, l_4d = far_fwd_fast(fa, qc[rel_ext:], kc[:-rel_ext], vc[:-rel_ext], cu_1, t_far, win_left, 0, "b1_4d", pack_gqa)
                    errs = [_rel_cmp(o_4d, o_ref), _rel_cmp(l_4d, l_ref)]
                    ok_4d = all(r < FWD_TOL[0] and m < FWD_TOL[1] for r, m in errs)
                    t_4d = _time_cuda_ms(
                        lambda: far_fwd_fast(fa, qc[rel_ext:], kc[:-rel_ext], vc[:-rel_ext], cu_1, t_far, win_left, 0, "b1_4d", pack_gqa),
                        reps=5,
                    )
                    b1_msg += f" b1_4d={'OK' if ok_4d else 'ERR'}({t_4d:.2f}ms)"
                    if ok_4d and t_4d < best_b1_ms * 0.995:
                        best_b1, best_b1_ms = "b1_4d", t_4d
                except Exception as exc:  # noqa: BLE001
                    b1_msg += f" b1_4d={type(exc).__name__}"

            best_dual, best_margin = False, 0
            dual_msg = "dual_fwd=off"
            if ENABLE_DUAL_FWD:
                cu_qc, cu_kc, used_c = _uninf(cu_q), _uninf(cu_k), _uninf(used)
                fr_c = _uninf(far_rows) if far_rows is not None else None
                ds_c = _uninf(doc_start) if doc_start is not None else b_args_c[6]

                def _run_f(dual: bool, margin: int):
                    return _exec_inplace_fwd(
                        fa, band_fwd_fn, b_args_c, qc, kc, vc, cu_qc, cu_kc, used_c, fr_c,
                        mx, win_left, rel_ext, pack_gqa, single_slice, dual, margin, best_b1,
                        doc_start=ds_c, partb_fused=partb_fused, need_bwd=need_bwd,
                    )

                seq_ms = _time_cuda_ms(lambda: _run_f(False, 0), reps=7)
                best_ms = seq_ms
                dual_msg = f"seq={seq_ms:.2f}ms"
                ref_o, ref_l, _ = _run_f(False, 0)
                for margin in (0, 8, 16, 24, 32):
                    try:
                        co, cl, _ = _run_f(True, margin)
                        errs = [_rel_cmp(co, ref_o), _rel_cmp(cl, ref_l)]
                        ok_m = all(r < FWD_TOL[0] and m < FWD_TOL[1] for r, m in errs)
                        t_m = _time_cuda_ms(lambda m=margin: _run_f(True, m), reps=7)
                        dual_msg += f" | m{margin}={'OK' if ok_m else 'ERR'}({t_m:.2f}ms)"
                        thresh = min(seq_ms * DUAL_WIN_RATIO, seq_ms - DUAL_MIN_SAVE_MS) if not best_dual else best_ms * 0.995
                        if ok_m and t_m < thresh:
                            best_dual, best_margin, best_ms = True, margin, t_m
                    except Exception as exc:  # noqa: BLE001
                        dual_msg += f" | m{margin}={type(exc).__name__}"

            plan = (best_dual, best_margin, best_b1)
            _say(
                f"[a3_ifwd] N={n_tok} H={h}/{kv} hd={hd} s1={int(single_slice)} pb={int(partb_fused)} "
                f"{b1_msg} | {dual_msg} -> dual={int(best_dual)} m={best_margin} {best_b1}"
            )
    except Exception as exc:  # noqa: BLE001
        _say(f"[a3_ifwd] fallback N={n_tok} H={h}/{kv} hd={hd}: {type(exc).__name__}: {str(exc)[:200]}")
        plan = (False, 0, "varlen_b1")

    _FWD_PLAN_CACHE[key] = plan
    return plan


def run_inplace_band_and_far_fwd(
    fa,
    band_fwd_fn,
    band_args: tuple,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_q: torch.Tensor,
    cu_k: torch.Tensor,
    used: torch.Tensor,
    far_rows: torch.Tensor | None,
    mx: int,
    win_left: int,
    rel_ext: int,
    pack_gqa=None,
    *,
    doc_start: torch.Tensor | None = None,
    partb_fused: bool = False,
    part_b: bool | None = None,
    need_bwd: bool = True,
    return_lse_bwd: bool = False,
    partc_enabled: bool | None = None,
):
    return_4tuple = part_b is not None and not return_lse_bwd
    if part_b is not None:
        partb_fused = bool(part_b)
    use_pc = bool(ENABLE_SR20_A3) if partc_enabled is None else bool(partc_enabled and ENABLE_SR20_A3)
    single_slice = bool(use_pc and _can_use_single_slice(q, cu_k, rel_ext, need_bwd=need_bwd))
    if not _FORCE_EXEC_FOR_TEST and (
        not use_pc
        or fa is None
        or not q.is_cuda
        or q.dtype not in (torch.bfloat16, torch.float16)
        or not _is_hopper_dev(q.device)
    ):
        if use_pc and fa is not None and single_slice:
            out, lse, lse_bwd = _exec_inplace_fwd(
                fa, band_fwd_fn, band_args, q, k, v, cu_q, cu_k, used, far_rows,
                mx, win_left, rel_ext, pack_gqa, True, False, 0, "varlen_b1",
                doc_start=doc_start, partb_fused=partb_fused, need_bwd=need_bwd,
            )
            s1_ret = True
        else:
            out, lse, lse_bwd = _exec_inplace_fwd(
                fa, band_fwd_fn, band_args, q, k, v, cu_q, cu_k, used, far_rows,
                mx, win_left, rel_ext, pack_gqa, False, False, 0, "stock",
                doc_start=doc_start, partb_fused=partb_fused, need_bwd=need_bwd,
            )
            s1_ret = False
        if return_4tuple:
            return out, lse, lse_bwd, s1_ret
        return (out, lse, lse_bwd) if return_lse_bwd else (out, lse)

    if _FORCE_EXEC_FOR_TEST and not q.is_cuda:
        dual_stream, sm_margin, b1_mode = False, 0, ("b1_4d" if (single_slice and q.shape[2] <= 64 and need_bwd) else "varlen_b1")
    else:
        dual_stream, sm_margin, b1_mode = _pick_inplace_fwd_plan(
            fa, band_fwd_fn, band_args, q, k, v, cu_q, cu_k, used, far_rows, mx, win_left, rel_ext, pack_gqa, single_slice,
            doc_start=doc_start, partb_fused=partb_fused, need_bwd=need_bwd,
        )
    out, lse, lse_bwd = _exec_inplace_fwd(
        fa, band_fwd_fn, band_args, q, k, v, cu_q, cu_k, used, far_rows,
        mx, win_left, rel_ext, pack_gqa, single_slice, dual_stream, sm_margin, b1_mode,
        doc_start=doc_start, partb_fused=partb_fused, need_bwd=need_bwd,
    )
    if return_4tuple:
        return out, lse, lse_bwd, single_slice
    return (out, lse, lse_bwd) if return_lse_bwd else (out, lse)


def full_q_sink_rel_proj(
    q_in: torch.Tensor,
    wq: torch.Tensor,
    wsink: torch.Tensor,
    wrel: torch.Tensor,
    H: int,
    hd: int,
    d_rel: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """16-row-aligned horizontal `[wq; wsink_pad; wrel]` single-GEMM fusion for full-32K `_full_attn_pre` only."""
    n_tok = q_in.shape[0]
    dt = q_in.dtype
    if not (ENABLE_SR20_A3 and ENABLE_FULL_QSR_FUSE):
        q_raw = F.linear(q_in, wq.to(dt)).view(n_tok, H, hd)
        sinks = F.linear(q_in, wsink.to(dt)).float()
        rel_raw = F.linear(q_in, wrel.to(dt)).view(n_tok, H, d_rel)
        return q_raw, sinks, rel_raw

    pad_s = (-H) & 15
    ws_dt = F.pad(wsink.to(dt), (0, 0, 0, pad_s)) if pad_s else wsink.to(dt)
    w_qsr = torch.cat((wq.to(dt), ws_dt, wrel.to(dt)), dim=0)
    qsr = F.linear(q_in, w_qsr)
    q_end = H * hd
    s_end = q_end + H + pad_s
    q_raw = qsr[:, :q_end].unflatten(-1, (H, hd))
    sinks = qsr[:, q_end : q_end + H].float()
    rel_raw = qsr[:, s_end:].unflatten(-1, (H, d_rel))
    return q_raw, sinks, rel_raw
