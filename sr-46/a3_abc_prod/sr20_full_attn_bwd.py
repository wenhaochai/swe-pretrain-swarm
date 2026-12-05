"""Area A3 Unified Part C (`sr-20`) + Part B (`sr-46`) + Part A (`sr-69` `FAR_INPLACE`) integration.

Combines:
  - Part A (`sr-69`): unpacked `FAR_INPLACE` FA3 `seqused` calling convention + host `max_seqlen` bound.
  - Part B (`sr-46`, `sr46_a3_inplace_fusions`):
      1. `far_desc_cu` 1-CTA `(cu_q, cu_k, used)` descriptor (`0` `far_rows` allocation).
      2. `far_merge_inplace` 1-pass `(out, lse)` merge + simultaneous `[H, N]` / `[H, T_far]` `lse_hn` output
         on both `multi_doc` and `single_slice` (`0` `[N,H,HD]` temporaries, NaN-safe on inactive rows).
      3. `bwd_prep_do_delta_dsinks` 1-pass `(do, delta, dsinks)` across all sliding + full layers.
      4. `far_inplace_grad_add_3` 1-launch 3-tensor `(dq, dk, dv)` masked/sliced in-place grad add (`0.0 ULP`
         vs `add_`), eliminating all 3 `.zero_()` memsets AND `lse.t().contiguous()` on `far_st`.
  - Part C (`sr-20`):
      1. Host-int `max_seqlen <= rel_ext` (`m_far == 0`) zero-cost skip of FA3 fwd, merge, & bwd.
      2. Single-doc `[0, N]` (`cu_k.numel() == 2`) `[rel_ext:]` / `[:-rel_ext]` slice + `b1_4d` vs `varlen_b1` picker.
      3. Static `inference_mode(False)` `(dq_f, dk_f, dv_f)` scratch slab + dual-stream `_band || _far` `sm_margin`
         auto-picker (`DUAL_WIN_RATIO = 0.985`).
      4. 16-row-aligned `_FULL_PRE` `full_q_sink_rel_proj` `[wq; wsink_pad; wrel]` single-GEMM fusion.
"""
from __future__ import annotations

import atexit
import os
import torch
import torch.nn.functional as F

import sr46_a3_inplace_fusions as _PBF

ENABLE_SR20_A3 = os.environ.get("SR20_A3_BWD", "1") != "0"
ENABLE_FULL_QSR_FUSE = os.environ.get("SR20_A3_QSR", "0") != "0"
ENABLE_DUAL_BWD = os.environ.get("SR20_A3_DUAL_BWD", "1") != "0"
ENABLE_DUAL_FWD = os.environ.get("SR20_A3_DUAL_FWD", "1") != "0"
ENABLE_SINGLE_SLICE = os.environ.get("SR20_A3_SINGLE_SLICE", "1") != "0"
STATIC_HOPPER_PLAN = os.environ.get("SR20_A3_STATIC_PLAN", "0") != "0"
_FORCE_EXEC_FOR_TEST = False

_FAR_STREAMS: dict[int, torch.cuda.Stream] = {}
_CU_SINGLE_CACHE: dict[tuple[int, int], torch.Tensor] = {}
_BWD_SCRATCH: dict[tuple[int, torch.dtype, int, int, int], tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_STATIC_BWD_SCRATCH = _BWD_SCRATCH
_BWD_PLAN_CACHE: dict[tuple, tuple[bool, int, str]] = {}
_FWD_PLAN_CACHE: dict[tuple, tuple[bool, int, str]] = {}
_SR20_REPORT: list[str] = []

BWD_TOL = (2e-3, 2e-2)
FWD_TOL = (2e-3, 2e-2)
DUAL_WIN_RATIO = 0.98
DUAL_MIN_SAVE_MS = 0.10


def _say(msg: str) -> None:
    if os.environ.get("RANK", "0") == "0":
        _SR20_REPORT.append(msg)
        print(msg, flush=True)


def _sr20_atexit() -> None:
    if _SR20_REPORT:
        print("[sr20_a3 summary] " + " || ".join(_SR20_REPORT), flush=True)
        _SR20_REPORT.clear()


atexit.register(_sr20_atexit)


def _tok_bucket(n_tok: int) -> int:
    """Power-of-2 bucket >= 2048 so training shapes (32768, 65536) map 1-to-1 while unpadded nanotb.score sessions hit <= 5 keys."""
    return 1 << max(11, (int(n_tok) - 1).bit_length())


def _uninf(x):
    if not isinstance(x, torch.Tensor):
        return x
    return x.detach().clone() if x.is_inference() else x.detach()


def _hopper_active(q: torch.Tensor, fa) -> bool:
    if not ENABLE_SR20_A3 or fa is None:
        return False
    if _FORCE_EXEC_FOR_TEST:
        return True
    return (
        q.is_cuda
        and q.dtype in (torch.bfloat16, torch.float16)
        and torch.cuda.get_device_capability(q.device)[0] >= 9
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
            return o4.view(t_far, h, hd), lse3.view(h, t_far)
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
    use_scratch: bool = True,
):
    """Hopper FA3 backward on contiguous/packed far tensors with static scratch slab & `mx == T_far` 4D `B=1`."""
    t_far, h, hd = qf.shape
    kv = kf.shape[1]
    scale = hd ** -0.5
    if use_scratch and qf.is_cuda:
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
                scale, True, win_left, 0, 0.0, False, sm_margin,
            )
            return dq, dk, dv
        if b1_mode == "varlen_b1" and cu_f.numel() != 2:
            cu_f = get_cu_single(qf.device, t_far)

    fa._flash_attn_backward(
        do_f, qf, kf, vf, out_f, lse_f, cu_f, cu_f, None, None, mx, mx,
        dq, dk, dv, scale, True, win_left, 0, 0.0, False, sm_margin,
    )
    return dq, dk, dv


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
):
    n_tok = dq.shape[0]
    idx = torch.arange(n_tok, device=doc_start.device, dtype=torch.int32)
    q_m = (idx - doc_start.to(torch.int32)) >= int(rel_ext)
    kv_m = (doc_end.to(torch.int32).clamp(max=n_tok) - idx) > int(rel_ext)
    if bool(q_m.any()):
        dq[q_m] = (dq[q_m].float() + dq_f[q_m].float()).to(dq.dtype)
    if bool(kv_m.any()):
        dk[kv_m] = (dk[kv_m].float() + dk_f[kv_m].float()).to(dk.dtype)
        dv[kv_m] = (dv[kv_m].float() + dv_f[kv_m].float()).to(dv.dtype)
    return dq, dk, dv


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
    part_b: bool = False,
    empty_alloc: bool = False,
    far_add_fp32: bool = False,
    lse_hn: torch.Tensor | None = None,
    doc_start: torch.Tensor | None = None,
    doc_end: torch.Tensor | None = None,
):
    n_tok, _, hd = q.shape
    scale = hd ** -0.5

    if single_slice:
        t_far = n_tok - rel_ext
        cu_1 = get_cu_single(q.device, t_far)
        ready_lse_f = lse_hn if (part_b and lse_hn is not None and lse_hn.shape[1] == t_far) else None
        if dual_stream and q.is_cuda:
            main_st = torch.cuda.current_stream(q.device)
            far_st = get_far_stream(q.device)
            far_st.wait_stream(main_st)
            for t in (do, q, k, v, out, lse, cu_1):
                t.record_stream(far_st)
            if ready_lse_f is not None:
                ready_lse_f.record_stream(far_st)
            with torch.cuda.stream(far_st):
                lse_f = ready_lse_f if ready_lse_f is not None else lse[rel_ext:].t().contiguous()
                dq_f, dk_f, dv_f = far_bwd_fast(
                    fa, do[rel_ext:], q[rel_ext:], k[:-rel_ext], v[:-rel_ext], out[rel_ext:],
                    lse_f, cu_1, t_far, win_left, sm_margin=sm_margin, b1_mode=b1_mode, use_scratch=use_scratch,
                )
            dq, dk, dv, dr, dP = band_bwd_fn(*band_args)
            main_st.wait_stream(far_st)
            dq_f.record_stream(main_st)
            dk_f.record_stream(main_st)
            dv_f.record_stream(main_st)
        else:
            dq, dk, dv, dr, dP = band_bwd_fn(*band_args)
            lse_f = ready_lse_f if ready_lse_f is not None else lse[rel_ext:].t().contiguous()
            dq_f, dk_f, dv_f = far_bwd_fast(
                fa, do[rel_ext:], q[rel_ext:], k[:-rel_ext], v[:-rel_ext], out[rel_ext:],
                lse_f, cu_1, t_far, win_left, sm_margin=sm_margin, b1_mode=b1_mode, use_scratch=use_scratch,
            )
        if far_add_fp32 or dq_f.dtype != dq.dtype:
            dq[rel_ext:] = (dq[rel_ext:].float() + dq_f.float()).to(dq.dtype)
            dk[:-rel_ext] = (dk[:-rel_ext].float() + dk_f.float()).to(dk.dtype)
            dv[:-rel_ext] = (dv[:-rel_ext].float() + dv_f.float()).to(dv.dtype)
        elif part_b:
            _PBF.far_inplace_grad_add_3(
                dq[rel_ext:], dk[:-rel_ext], dv[:-rel_ext], dq_f, dk_f, dv_f,
                None, None, 0, single_slice=True,
            )
        else:
            dq[rel_ext:].add_(dq_f)
            dk[:-rel_ext].add_(dk_f)
            dv[:-rel_ext].add_(dv_f)
        return dq, dk, dv, dr, dP

    # Multi-doc FAR_INPLACE (`cu_k.numel() > 2`): Part B skips `.zero_()` + `lse.t()` on `far_st` + 1-launch grad add
    no_zero = bool(part_b and empty_alloc and not far_add_fp32)
    ready_lse_t = lse_hn if (part_b and lse_hn is not None and lse_hn.shape[1] == n_tok) else None
    if dual_stream and q.is_cuda:
        main_st = torch.cuda.current_stream(q.device)
        far_st = get_far_stream(q.device)
        far_st.wait_stream(main_st)
        for t in (do, q, k, v, out, lse, cu_q, cu_k, used):
            t.record_stream(far_st)
        if ready_lse_t is not None:
            ready_lse_t.record_stream(far_st)
        with torch.cuda.stream(far_st):
            if use_scratch:
                dq_f, dk_f, dv_f = _get_bwd_scratch(n_tok, q, k)
                if not no_zero:
                    dq_f.zero_()
                    dk_f.zero_()
                    dv_f.zero_()
            elif no_zero:
                dq_f, dk_f, dv_f = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
            else:
                dq_f, dk_f, dv_f = torch.zeros_like(q), torch.zeros_like(k), torch.zeros_like(v)
            lse_t = ready_lse_t if ready_lse_t is not None else lse.t().contiguous()
            fa._flash_attn_backward(
                do, q, k, v, out, lse_t, cu_q, cu_k, used, used, mx, mx,
                dq_f, dk_f, dv_f, scale, True, win_left, 0, 0.0, False, sm_margin,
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
            if not no_zero:
                dq_f.zero_()
                dk_f.zero_()
                dv_f.zero_()
        elif no_zero:
            dq_f, dk_f, dv_f = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        else:
            dq_f, dk_f, dv_f = torch.zeros_like(q), torch.zeros_like(k), torch.zeros_like(v)
        lse_t = ready_lse_t if ready_lse_t is not None else lse.t().contiguous()
        fa._flash_attn_backward(
            do, q, k, v, out, lse_t, cu_q, cu_k, used, used, mx, mx,
            dq_f, dk_f, dv_f, scale, True, win_left, 0, 0.0, False, sm_margin,
        )
    if far_add_fp32 or dq_f.dtype != dq.dtype:
        assert doc_start is not None and doc_end is not None
        _fp32_masked_grad_add(dq, dk, dv, dq_f, dk_f, dv_f, doc_start, doc_end, rel_ext)
    elif part_b:
        _PBF.far_inplace_grad_add_3(dq, dk, dv, dq_f, dk_f, dv_f, doc_start, doc_end, rel_ext, single_slice=False)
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
    part_b: bool,
    empty_alloc: bool,
    far_add_fp32: bool,
    lse_hn: torch.Tensor | None,
    doc_start: torch.Tensor | None,
    doc_end: torch.Tensor | None,
) -> tuple[bool, int, str]:
    n_tok, h, hd = q.shape
    kv = k.shape[1]
    n_bkt = _tok_bucket(n_tok)
    mx_bucket = 0 if single_slice else (2 if mx >= 16384 else (1 if mx >= 4096 else 0))
    use_v2 = bool(getattr(_PBF, "USE_V2", False)) if part_b else False
    key = (
        "inplace_bwd", n_bkt, h, kv, hd, int(win_left), bool(single_slice),
        mx_bucket, bool(part_b), bool(empty_alloc), use_v2, bool(STATIC_HOPPER_PLAN),
    )
    cached = _BWD_PLAN_CACHE.get(key)
    if cached is not None:
        return cached

    if not q.is_cuda or q.dtype not in (torch.bfloat16, torch.float16) or torch.cuda.get_device_capability(q.device)[0] < 9:
        plan = (False, 0, "b1_4d" if (single_slice and _FORCE_EXEC_FOR_TEST) else "varlen_b1")
        _BWD_PLAN_CACHE[key] = plan
        return plan

    if n_tok <= 4096 or (not single_slice and mx < 2048):
        plan = (False, 0, "varlen_b1")
        _BWD_PLAN_CACHE[key] = plan
        return plan

    if STATIC_HOPPER_PLAN:
        plan = (False, 0, "b1_4d" if (single_slice and hd >= 128) else "varlen_b1")
        _BWD_PLAN_CACHE[key] = plan
        return plan

    if not single_slice and not ENABLE_DUAL_BWD:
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
                lse_f = (
                    lse_hn
                    if (part_b and lse_hn is not None and lse_hn.shape[1] == t_far)
                    else lse[rel_ext:].t().contiguous()
                )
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

            def _run_cand(dual: bool, margin: int, scratch: bool = True):
                return _exec_inplace_bwd(
                    fa, band_bwd_fn, band_args, do, q, k, v, out, lse, cu_q, cu_k, used,
                    mx, win_left, rel_ext, single_slice, dual, margin, best_b1, scratch,
                    part_b=part_b, empty_alloc=empty_alloc, far_add_fp32=far_add_fp32,
                    lse_hn=lse_hn, doc_start=doc_start, doc_end=doc_end,
                )

            seq_ms = _time_cuda_ms(lambda: _run_cand(False, 0, True), reps=7)
            best_dual, best_margin, best_ms = False, 0, seq_ms
            dual_msg = f"seq={seq_ms:.2f}ms"

            if ENABLE_DUAL_BWD:
                ref_outs = _run_cand(False, 0, False)
                for margin in (0, 8, 16, 24, 32):
                    try:
                        cand_outs = _run_cand(True, margin, True)
                        errs = [_rel_cmp(c, r) for c, r in zip(cand_outs[:3], ref_outs[:3])]
                        ok_m = all(r < BWD_TOL[0] and m < BWD_TOL[1] for r, m in errs)
                        t_m = _time_cuda_ms(lambda m=margin: _run_cand(True, m, True), reps=7)
                        dual_msg += f" | m{margin}={'OK' if ok_m else 'ERR'}({t_m:.2f}ms)"
                        thresh = min(seq_ms * DUAL_WIN_RATIO, seq_ms - DUAL_MIN_SAVE_MS) if not best_dual else best_ms * 0.995
                        if ok_m and t_m < thresh:
                            best_dual, best_margin, best_ms = True, margin, t_m
                    except Exception as exc:  # noqa: BLE001
                        dual_msg += f" | m{margin}={type(exc).__name__}"

            plan = (best_dual, best_margin, best_b1)
            _say(f"[a3_ibwd] N={n_tok} H={h}/{kv} hd={hd} s1={int(single_slice)} pb={int(part_b)} {b1_msg} | {dual_msg} -> dual={int(best_dual)} m={best_margin} {best_b1}")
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
    part_b: bool = False,
    empty_alloc: bool = False,
    far_add_fp32: bool = False,
    lse_hn: torch.Tensor | None = None,
    single_slice_fwd: bool | None = None,
    doc_start: torch.Tensor | None = None,
    doc_end: torch.Tensor | None = None,
):
    if not _hopper_active(q, fa):
        dq, dk, dv, dr, dP = band_bwd_fn(*band_args)
        no_zero = bool(part_b and empty_alloc and not far_add_fp32)
        if no_zero:
            dq_f, dk_f, dv_f = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        else:
            dq_f, dk_f, dv_f = torch.zeros_like(q), torch.zeros_like(k), torch.zeros_like(v)
        lse_t = lse_hn if (part_b and lse_hn is not None) else lse.t().contiguous()
        fa._flash_attn_backward(
            do, q, k, v, out, lse_t, cu_q, cu_k, used, used, mx, mx,
            dq_f, dk_f, dv_f, q.shape[-1] ** -0.5, True, win_left, 0, 0.0, False, 0,
        )
        if far_add_fp32 or dq_f.dtype != dq.dtype:
            assert doc_start is not None and doc_end is not None
            _fp32_masked_grad_add(dq, dk, dv, dq_f, dk_f, dv_f, doc_start, doc_end, rel_ext)
        elif part_b:
            _PBF.far_inplace_grad_add_3(dq, dk, dv, dq_f, dk_f, dv_f, doc_start, doc_end, rel_ext, single_slice=False)
        else:
            dq.add_(dq_f)
            dk.add_(dk_f)
            dv.add_(dv_f)
        return dq, dk, dv, dr, dP

    single_slice = (
        bool(single_slice_fwd)
        if single_slice_fwd is not None
        else bool(ENABLE_SINGLE_SLICE and cu_k.numel() == 2 and q.shape[0] > rel_ext)
    )
    dual_stream, sm_margin, b1_mode = _pick_inplace_bwd_plan(
        fa, band_bwd_fn, band_args, do, q, k, v, out, lse, cu_q, cu_k, used, mx, win_left, rel_ext, single_slice,
        part_b=part_b, empty_alloc=empty_alloc, far_add_fp32=far_add_fp32,
        lse_hn=lse_hn, doc_start=doc_start, doc_end=doc_end,
    )
    return _exec_inplace_bwd(
        fa, band_bwd_fn, band_args, do, q, k, v, out, lse, cu_q, cu_k, used,
        mx, win_left, rel_ext, single_slice, dual_stream, sm_margin, b1_mode, True,
        part_b=part_b, empty_alloc=empty_alloc, far_add_fp32=far_add_fp32,
        lse_hn=lse_hn, doc_start=doc_start, doc_end=doc_end,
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
    part_b: bool = False,
    doc_start: torch.Tensor | None = None,
    need_bwd: bool = True,
):
    n_tok, _, hd = q.shape
    scale = hd ** -0.5
    # Pin pack_gqa=False when not need_bwd so FA3's heuristic never depends on batch_size = cu_q.numel() - 1
    pack_gqa_use = False if (pack_gqa is None and not need_bwd) else pack_gqa

    if single_slice:
        t_far = n_tok - rel_ext
        cu_1 = get_cu_single(q.device, t_far)
        if dual_stream and q.is_cuda:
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
        if part_b:
            _, _, lse_hn = _PBF.far_merge_inplace(
                out[rel_ext:], lse[rel_ext:], o_f, lse_f, None, 0,
                save_lse_t=bool(need_bwd), single_slice=True,
            )
            return out, lse, lse_hn
        lse_b = lse[rel_ext:]
        lse_ft = lse_f.t()
        lse_t = torch.logaddexp(lse_b, lse_ft)
        o_m = out[rel_ext:].float() * torch.exp(lse_b - lse_t)[..., None] + \
            o_f.float() * torch.exp(lse_ft - lse_t)[..., None]
        out[rel_ext:] = o_m.to(q.dtype)
        lse[rel_ext:] = lse_t
        return out, lse, None

    if dual_stream and q.is_cuda:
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

    if part_b:
        return _PBF.far_merge_inplace(
            out, lse, o_f, lse_f, doc_start, rel_ext,
            save_lse_t=bool(need_bwd), single_slice=False,
        )
    assert far_rows is not None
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
    part_b: bool,
    doc_start: torch.Tensor | None,
    need_bwd: bool,
) -> tuple[bool, int, str]:
    if not need_bwd:
        return (False, 0, "varlen_b1")
    n_tok, h, hd = q.shape
    kv = k.shape[1]
    n_bkt = _tok_bucket(n_tok)
    mx_bucket = 0 if single_slice else (2 if mx >= 16384 else (1 if mx >= 4096 else 0))
    use_v2 = bool(getattr(_PBF, "USE_V2", False)) if part_b else False
    key = (
        "inplace_fwd", n_bkt, h, kv, hd, int(win_left), bool(single_slice),
        pack_gqa, mx_bucket, bool(part_b), use_v2, bool(STATIC_HOPPER_PLAN),
    )
    cached = _FWD_PLAN_CACHE.get(key)
    if cached is not None:
        return cached

    if not q.is_cuda or q.dtype not in (torch.bfloat16, torch.float16) or torch.cuda.get_device_capability(q.device)[0] < 9:
        plan = (False, 0, "b1_4d" if (single_slice and _FORCE_EXEC_FOR_TEST) else "varlen_b1")
        _FWD_PLAN_CACHE[key] = plan
        return plan

    if n_tok <= 4096 or (not single_slice and mx < 2048):
        plan = (False, 0, "varlen_b1")
        _FWD_PLAN_CACHE[key] = plan
        return plan

    if STATIC_HOPPER_PLAN:
        plan = (False, 0, "b1_4d" if single_slice else "varlen_b1")
        _FWD_PLAN_CACHE[key] = plan
        return plan

    if not single_slice and not ENABLE_DUAL_FWD:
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

            cu_qc, cu_kc, used_c = _uninf(cu_q), _uninf(cu_k), _uninf(used)
            fr_c = _uninf(far_rows) if far_rows is not None else None
            ds_c = _uninf(doc_start) if doc_start is not None else None

            def _run_f(dual: bool, margin: int):
                return _exec_inplace_fwd(
                    fa, band_fwd_fn, b_args_c, qc, kc, vc, cu_qc, cu_kc, used_c, fr_c,
                    mx, win_left, rel_ext, pack_gqa, single_slice, dual, margin, best_b1,
                    part_b=part_b, doc_start=ds_c, need_bwd=need_bwd,
                )

            seq_ms = _time_cuda_ms(lambda: _run_f(False, 0), reps=7)
            best_dual, best_margin, best_ms = False, 0, seq_ms
            dual_msg = f"seq={seq_ms:.2f}ms"

            if ENABLE_DUAL_FWD:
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
            _say(f"[a3_ifwd] N={n_tok} H={h}/{kv} hd={hd} s1={int(single_slice)} pb={int(part_b)} {b1_msg} | {dual_msg} -> dual={int(best_dual)} m={best_margin} {best_b1}")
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
    part_b: bool = False,
    doc_start: torch.Tensor | None = None,
    need_bwd: bool = True,
):
    if not _hopper_active(q, fa):
        pack_gqa_use = False if (pack_gqa is None and not need_bwd) else pack_gqa
        out, lse = band_fwd_fn(*band_args)
        o_f, lse_f = fa._flash_attn_forward(
            q, k, v, None, None, None, None, cu_q, cu_k, None, used, used, mx, mx,
            None, None, None, None, None, None, None, None, None, q.shape[-1] ** -0.5,
            causal=True, window_size_left=win_left, window_size_right=0, attention_chunk=0, softcap=0.0,
            num_splits=1, pack_gqa=pack_gqa_use, sm_margin=0,
        )[:2]
        lse_f = lse_f[:, :q.shape[0]]
        if part_b:
            out, lse, lse_hn = _PBF.far_merge_inplace(
                out, lse, o_f, lse_f, doc_start, rel_ext,
                save_lse_t=bool(need_bwd), single_slice=False,
            )
            return out, lse, lse_hn, False
        assert far_rows is not None
        lse_ft = lse_f.t()
        lse_t = torch.logaddexp(lse, lse_ft)
        o_m = out.float() * torch.exp(lse - lse_t)[..., None] + o_f.float() * torch.exp(lse_ft - lse_t)[..., None]
        out = torch.where(far_rows[:, None, None], o_m.to(q.dtype), out)
        lse = torch.where(far_rows[:, None], lse_t, lse)
        return out, lse, None, False

    single_slice = bool(need_bwd and ENABLE_SINGLE_SLICE and cu_k.numel() == 2 and q.shape[0] > rel_ext)
    dual_stream, sm_margin, b1_mode = _pick_inplace_fwd_plan(
        fa, band_fwd_fn, band_args, q, k, v, cu_q, cu_k, used, far_rows, mx, win_left, rel_ext, pack_gqa, single_slice,
        part_b=part_b, doc_start=doc_start, need_bwd=need_bwd,
    )
    out, lse, lse_hn = _exec_inplace_fwd(
        fa, band_fwd_fn, band_args, q, k, v, cu_q, cu_k, used, far_rows,
        mx, win_left, rel_ext, pack_gqa, single_slice, dual_stream, sm_margin, b1_mode,
        part_b=part_b, doc_start=doc_start, need_bwd=need_bwd,
    )
    return out, lse, lse_hn, single_slice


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
