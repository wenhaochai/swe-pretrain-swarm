"""Area A3 Part C (sr-20): Full-32K backward far-field dispatch, dual-stream band||far overlap, and _FULL_PRE Q/Sink/Rel GEMM fusion.

Scope (ANNOUNCEMENTS.md Rules 2, 12, 13; [KERNEL][A3] plan #f008a21 Part C):
  1. Hopper FA3 `_far_bwd` fast dispatch + reusable static `(dq_f, dk_f, dv_f)` scratch slab:
     - Zero-sync CPU `mx == T_far` (`M_active == 1`) detection: self-checks and auto-picks between
       4D fixed-batch `B=1` (`cu_seqlens=None`, hardware 4D TMA clamping + causal LPT scheduler, no `+128*B`
       varlen `dq_accum` padding) and compacted 2-element varlen `cu_f = [0, T_far]` (stripping zero-length docs).
  2. Dual-stream concurrent `_band_bwd || _far_bwd` and `_band_fwd || _far_fwd` SM-partitioned execution:
     - Auto-picks `(dual_stream, sm_margin in {0, 8, 16, 24, 32}, b1_mode)` per `(N, H, KV, HD)` shape on first use
       using CUDA-event timing and exact parity verification (`rms < 2e-3`), requiring `>= 1.5%` wall-clock gain over
       sequential execution so regressions cannot occur on any ladder shape.
     - Zero-sync contiguous-slice fast path when `cu_seqlens.numel() == 2` (`[0, N]` single-doc window).
  3. Full-layer-only `_FULL_PRE` horizontal `[wq; wsink_pad; wrel]` 16-row-aligned single-GEMM projection
     (`full_q_sink_rel_proj`, `is_sliding == False` only), preserving exact `state_dict` keys, checkpoint resume,
     `torch.inference_mode()` compatibility, and zero overlap with A1/A2/A4/A5/A10/A11 or A3 Parts A/B.
"""
from __future__ import annotations

import atexit
import os
import torch
import torch.nn.functional as F

ENABLE_SR20_A3 = os.environ.get("SR20_A3_BWD", "1") != "0"
ENABLE_FULL_QSR_FUSE = os.environ.get("SR20_A3_QSR", "1") != "0"
ENABLE_DUAL_BWD = os.environ.get("SR20_A3_DUAL_BWD", "1") != "0"
ENABLE_DUAL_FWD = os.environ.get("SR20_A3_DUAL_FWD", "1") != "0"

_FAR_STREAMS: dict[int, torch.cuda.Stream] = {}
_CU_SINGLE_CACHE: dict[tuple[int, int], torch.Tensor] = {}
_BWD_SCRATCH: dict[tuple[int, torch.dtype, int, int, int], tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_BWD_PLAN_CACHE: dict[tuple, tuple[bool, int, str]] = {}
_FWD_PLAN_CACHE: dict[tuple, tuple[bool, int, str]] = {}
_SR20_REPORT: list[str] = []

BWD_TOL = (2e-3, 2e-2)
FWD_TOL = (2e-3, 2e-2)
DUAL_WIN_RATIO = 0.985  # require >= 1.5% speedup to enable dual-stream overlap


def _say(msg: str) -> None:
    if os.environ.get("RANK", "0") == "0":
        _SR20_REPORT.append(msg)
        print(msg, flush=True)


def _sr20_atexit() -> None:
    if _SR20_REPORT:
        print("[sr20_a3 summary] " + " || ".join(_SR20_REPORT), flush=True)


atexit.register(_sr20_atexit)


def get_far_stream(device: torch.device) -> torch.cuda.Stream:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    st = _FAR_STREAMS.get(idx)
    if st is None:
        st = _FAR_STREAMS[idx] = torch.cuda.Stream(device=device)
    return st


def get_cu_single(device: torch.device, t_far: int) -> torch.Tensor:
    idx = device.index if device.type == "cuda" and device.index is not None else (-1 if device.type != "cuda" else torch.cuda.current_device())
    key = (idx, int(t_far))
    cu = _CU_SINGLE_CACHE.get(key)
    if cu is None:
        with torch.inference_mode(False), torch.no_grad():
            cu = torch.tensor([0, int(t_far)], dtype=torch.int32, device=device)
        _CU_SINGLE_CACHE[key] = cu
    return cu


def _get_bwd_scratch(qf: torch.Tensor, kf: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    t_far, h, hd = qf.shape
    kv = kf.shape[1]
    dev = qf.device
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    key = (idx, qf.dtype, h, kv, hd)
    cur = _BWD_SCRATCH.get(key)
    if cur is None or cur[0] < t_far:
        cap = max(int(t_far), 32768)
        if cap < t_far:
            cap = int(t_far)
        with torch.inference_mode(False), torch.no_grad():
            dq_b = torch.empty((cap, h, hd), dtype=qf.dtype, device=dev)
            dk_b = torch.empty((cap, kv, hd), dtype=kf.dtype, device=dev)
            dv_b = torch.empty((cap, kv, hd), dtype=kf.dtype, device=dev)
        _BWD_SCRATCH[key] = cur = (cap, dq_b, dk_b, dv_b)
    _, dq_b, dk_b, dv_b = cur
    return dq_b[:t_far], dk_b[:t_far], dv_b[:t_far]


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
):
    """Hopper FA3 forward with zero-sync single-doc (`mx == T_far`) fast path and configurable `sm_margin`."""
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
                num_splits=1, pack_gqa=None, sm_margin=sm_margin,
            )[:2]
            return o4.view(t_far, h, hd), lse3.view(h, t_far)
        if b1_mode == "varlen_b1" and cu_f.numel() != 2:
            cu_f = get_cu_single(qf.device, t_far)
    o, lse = fa._flash_attn_forward(
        qf, kf, vf, None, None, None, None, cu_f, cu_f, None, None, None, mx, mx,
        None, None, None, None, None, None, None, None, None, scale,
        causal=True, window_size_left=win_left, window_size_right=0, attention_chunk=0, softcap=0.0,
        num_splits=1, pack_gqa=None, sm_margin=sm_margin,
    )[:2]
    return o, lse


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
    """Hopper FA3 backward with static scratch slab, `mx == T_far` (`B=1`) fast path, and `sm_margin`."""
    t_far, h, hd = qf.shape
    kv = kf.shape[1]
    scale = hd ** -0.5
    if use_scratch and qf.is_cuda:
        dq, dk, dv = _get_bwd_scratch(qf, kf)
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


def _pick_bwd_plan(
    fa,
    band_bwd_fn,
    band_args: tuple,
    do: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    far_meta: tuple,
    mx: int,
    win_left: int,
    rel_ext: int,
) -> tuple[bool, int, str]:
    n_tok, h, hd = q.shape
    kv = k.shape[1]
    is_contig = len(far_meta) == 1
    key = ("bwd", n_tok, h, kv, hd, int(win_left), bool(is_contig))
    cached = _BWD_PLAN_CACHE.get(key)
    if cached is not None:
        return cached

    if not ENABLE_SR20_A3 or fa is None or not q.is_cuda or torch.cuda.get_device_capability(q.device)[0] < 9:
        plan = (False, 0, "stock")
        _BWD_PLAN_CACHE[key] = plan
        return plan

    try:
        with torch.inference_mode(False), torch.no_grad():
            # Warm up _band_bwd first so _gl_pick finishes before we time concurrent overlap
            _ = band_bwd_fn(*band_args)

            if is_contig:
                cu_f = far_meta[0]
                do_f, qf, kf, vf, out_f = do[rel_ext:], q[rel_ext:], k[:-rel_ext], v[:-rel_ext], out[rel_ext:]
                lse_f = lse[rel_ext:].t().contiguous()
            else:
                idx_q, idx_k, cu_f = far_meta
                do_f, qf, kf, vf, out_f = do[idx_q], q[idx_q], k[idx_k], v[idx_k], out[idx_q]
                lse_f = lse[idx_q].t().contiguous()

            t_far = qf.shape[0]
            # Synthetic single-doc test slice to validate both varlen_b1 and b1_4d parity vs stock varlen
            cu_1 = get_cu_single(q.device, t_far)
            dq_ref, dk_ref, dv_ref = far_bwd_fast(
                fa, do_f, qf, kf, vf, out_f, lse_f, cu_1, t_far, win_left, sm_margin=0, b1_mode="stock", use_scratch=False
            )
            best_b1 = "varlen_b1"
            best_b1_ms = _time_cuda_ms(
                lambda: far_bwd_fast(fa, do_f, qf, kf, vf, out_f, lse_f, cu_1, t_far, win_left, 0, "varlen_b1", True),
                reps=5,
            )
            b1_msg = f"varlen_b1={best_b1_ms:.2f}ms"
            try:
                dq_4d, dk_4d, dv_4d = far_bwd_fast(
                    fa, do_f, qf, kf, vf, out_f, lse_f, cu_1, t_far, win_left, sm_margin=0, b1_mode="b1_4d", use_scratch=False
                )
                errs = [_rel_cmp(dq_4d, dq_ref), _rel_cmp(dk_4d, dk_ref), _rel_cmp(dv_4d, dv_ref)]
                ok_4d = all(r < BWD_TOL[0] and m < BWD_TOL[1] for r, m in errs)
                t_4d = _time_cuda_ms(
                    lambda: far_bwd_fast(fa, do_f, qf, kf, vf, out_f, lse_f, cu_1, t_far, win_left, 0, "b1_4d", True),
                    reps=5,
                )
                b1_msg += f" b1_4d={'OK' if ok_4d else 'ERR'}({t_4d:.2f}ms)"
                if ok_4d and t_4d < best_b1_ms * 0.995:
                    best_b1, best_b1_ms = "b1_4d", t_4d
            except Exception as exc:  # noqa: BLE001
                b1_msg += f" b1_4d={type(exc).__name__}"

            def _run_cand(dual: bool, margin: int):
                return _exec_band_and_far_bwd(
                    fa, band_bwd_fn, band_args, do, q, k, v, out, lse, far_meta,
                    mx, win_left, rel_ext, False, dual, margin, best_b1,
                )

            seq_ms = _time_cuda_ms(lambda: _run_cand(False, 0), reps=5)
            best_dual, best_margin, best_ms = False, 0, seq_ms
            dual_msg = f"seq={seq_ms:.2f}ms"

            if ENABLE_DUAL_BWD:
                ref_outs = _run_cand(False, 0)
                for margin in (0, 8, 16, 24, 32):
                    try:
                        cand_outs = _run_cand(True, margin)
                        errs = [_rel_cmp(c, r) for c, r in zip(cand_outs[:3], ref_outs[:3])]
                        ok_m = all(r < BWD_TOL[0] and m < BWD_TOL[1] for r, m in errs)
                        t_m = _time_cuda_ms(lambda m=margin: _run_cand(True, m), reps=5)
                        dual_msg += f" | dual_m{margin}={'OK' if ok_m else 'ERR'}({t_m:.2f}ms)"
                        thresh = seq_ms * DUAL_WIN_RATIO if not best_dual else best_ms * 0.995
                        if ok_m and t_m < thresh:
                            best_dual, best_margin, best_ms = True, margin, t_m
                    except Exception as exc:  # noqa: BLE001
                        dual_msg += f" | dual_m{margin}={type(exc).__name__}"

            plan = (best_dual, best_margin, best_b1)
            _say(f"[a3_bwd] N={n_tok} H={h}/{kv} hd={hd} {b1_msg} | {dual_msg} -> dual={int(best_dual)} m={best_margin} {best_b1}")
    except Exception as exc:  # noqa: BLE001
        _say(f"[a3_bwd] fallback N={n_tok} H={h}/{kv} hd={hd}: {type(exc).__name__}: {str(exc)[:200]}")
        plan = (False, 0, "varlen_b1")

    _BWD_PLAN_CACHE[key] = plan
    return plan


def _exec_band_and_far_bwd(
    fa,
    band_bwd_fn,
    band_args: tuple,
    do: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    far_meta: tuple,
    mx: int,
    win_left: int,
    rel_ext: int,
    far_add_fp32: bool,
    dual_stream: bool,
    sm_margin: int,
    b1_mode: str,
):
    is_contig = len(far_meta) == 1
    if dual_stream and fa is not None and q.is_cuda:
        main_st = torch.cuda.current_stream(q.device)
        far_st = get_far_stream(q.device)
        far_st.wait_stream(main_st)
        for t in (do, q, k, v, out, lse):
            t.record_stream(far_st)
        for t in far_meta:
            t.record_stream(far_st)
        with torch.cuda.stream(far_st):
            if is_contig:
                cu_f = far_meta[0]
                do_f, qf, kf, vf, out_f = do[rel_ext:], q[rel_ext:], k[:-rel_ext], v[:-rel_ext], out[rel_ext:]
                lse_f = lse[rel_ext:].t().contiguous()
            else:
                idx_q, idx_k, cu_f = far_meta
                do_f, qf, kf, vf, out_f = do[idx_q], q[idx_q], k[idx_k], v[idx_k], out[idx_q]
                lse_f = lse[idx_q].t().contiguous()
            dq_f, dk_f, dv_f = far_bwd_fast(
                fa, do_f, qf, kf, vf, out_f, lse_f, cu_f, mx, win_left,
                sm_margin=sm_margin, b1_mode=b1_mode, use_scratch=True,
            )
        dq, dk, dv, dr, dP = band_bwd_fn(*band_args)
        main_st.wait_stream(far_st)
        dq_f.record_stream(main_st)
        dk_f.record_stream(main_st)
        dv_f.record_stream(main_st)
    else:
        dq, dk, dv, dr, dP = band_bwd_fn(*band_args)
        if is_contig:
            cu_f = far_meta[0]
            do_f, qf, kf, vf, out_f = do[rel_ext:], q[rel_ext:], k[:-rel_ext], v[:-rel_ext], out[rel_ext:]
            lse_f = lse[rel_ext:].t().contiguous()
        else:
            idx_q, idx_k, cu_f = far_meta
            do_f, qf, kf, vf, out_f = do[idx_q], q[idx_q], k[idx_k], v[idx_k], out[idx_q]
            lse_f = lse[idx_q].t().contiguous()
        if fa is None:
            from inkling_attn_fused import _far_bwd_torch
            dq_f, dk_f, dv_f = _far_bwd_torch(do_f, qf, kf, vf, out_f, lse_f, cu_f, mx, win_left)
        else:
            dq_f, dk_f, dv_f = far_bwd_fast(
                fa, do_f, qf, kf, vf, out_f, lse_f, cu_f, mx, win_left,
                sm_margin=sm_margin, b1_mode=b1_mode, use_scratch=True,
            )

    if is_contig:
        if far_add_fp32 or dq_f.dtype != dq.dtype:
            dq_f32 = dq.float()
            dk_f32 = dk.float()
            dv_f32 = dv.float()
            dq_f32[rel_ext:].add_(dq_f.float())
            dk_f32[:-rel_ext].add_(dk_f.float())
            dv_f32[:-rel_ext].add_(dv_f.float())
            dq, dk, dv = dq_f32.to(q.dtype), dk_f32.to(k.dtype), dv_f32.to(v.dtype)
        else:
            dq[rel_ext:].add_(dq_f)
            dk[:-rel_ext].add_(dk_f)
            dv[:-rel_ext].add_(dv_f)
    else:
        idx_q, idx_k, _ = far_meta
        if far_add_fp32 or dq_f.dtype != dq.dtype:
            dq = dq.float().index_add_(0, idx_q, dq_f.float()).to(q.dtype)
            dk = dk.float().index_add_(0, idx_k, dk_f.float()).to(k.dtype)
            dv = dv.float().index_add_(0, idx_k, dv_f.float()).to(v.dtype)
        else:
            dq.index_add_(0, idx_q, dq_f.to(dq.dtype))
            dk.index_add_(0, idx_k, dk_f.to(dk.dtype))
            dv.index_add_(0, idx_k, dv_f.to(dv.dtype))
    return dq, dk, dv, dr, dP


def run_band_and_far_bwd(
    fa,
    band_bwd_fn,
    band_args: tuple,
    do: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    far_meta: tuple,
    mx: int,
    win_left: int,
    rel_ext: int,
    far_add_fp32: bool,
):
    dual_stream, sm_margin, b1_mode = _pick_bwd_plan(
        fa, band_bwd_fn, band_args, do, q, k, v, out, lse, far_meta, mx, win_left, rel_ext
    )
    return _exec_band_and_far_bwd(
        fa, band_bwd_fn, band_args, do, q, k, v, out, lse, far_meta,
        mx, win_left, rel_ext, far_add_fp32, dual_stream, sm_margin, b1_mode,
    )


def _exec_band_and_far_fwd(
    fa,
    band_fwd_fn,
    band_args: tuple,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    far_meta: tuple,
    mx: int,
    win_left: int,
    rel_ext: int,
    dual_stream: bool,
    sm_margin: int,
    b1_mode: str,
):
    is_contig = len(far_meta) == 1
    if dual_stream and fa is not None and q.is_cuda:
        main_st = torch.cuda.current_stream(q.device)
        far_st = get_far_stream(q.device)
        far_st.wait_stream(main_st)
        for t in (q, k, v):
            t.record_stream(far_st)
        for t in far_meta:
            t.record_stream(far_st)
        with torch.cuda.stream(far_st):
            if is_contig:
                cu_f = far_meta[0]
                qf, kf, vf = q[rel_ext:], k[:-rel_ext], v[:-rel_ext]
            else:
                idx_q, idx_k, cu_f = far_meta
                qf, kf, vf = q[idx_q], k[idx_k], v[idx_k]
            o_f, lse_f = far_fwd_fast(fa, qf, kf, vf, cu_f, mx, win_left, sm_margin=sm_margin, b1_mode=b1_mode)
        out, lse = band_fwd_fn(*band_args)
        main_st.wait_stream(far_st)
        o_f.record_stream(main_st)
        lse_f.record_stream(main_st)
    else:
        out, lse = band_fwd_fn(*band_args)
        if is_contig:
            cu_f = far_meta[0]
            qf, kf, vf = q[rel_ext:], k[:-rel_ext], v[:-rel_ext]
        else:
            idx_q, idx_k, cu_f = far_meta
            qf, kf, vf = q[idx_q], k[idx_k], v[idx_k]
        if fa is None:
            from inkling_attn_fused import _far_fwd_torch
            o_f, lse_f = _far_fwd_torch(qf, kf, vf, cu_f, mx, win_left)
        else:
            o_f, lse_f = far_fwd_fast(fa, qf, kf, vf, cu_f, mx, win_left, sm_margin=sm_margin, b1_mode=b1_mode)

    if is_contig:
        lse_b = lse[rel_ext:]
        lse_ft = lse_f.t()
        lse_t = torch.logaddexp(lse_b, lse_ft)
        o_m = out[rel_ext:].float() * torch.exp(lse_b - lse_t)[..., None] + \
            o_f.float() * torch.exp(lse_ft - lse_t)[..., None]
        out[rel_ext:] = o_m.to(q.dtype)
        lse[rel_ext:] = lse_t
    else:
        idx_q = far_meta[0]
        lse_b = lse[idx_q]
        lse_ft = lse_f.t()
        lse_t = torch.logaddexp(lse_b, lse_ft)
        o_m = out[idx_q].float() * torch.exp(lse_b - lse_t)[..., None] + \
            o_f.float() * torch.exp(lse_ft - lse_t)[..., None]
        out[idx_q] = o_m.to(q.dtype)
        lse[idx_q] = lse_t
    return out, lse


def _pick_fwd_plan(
    fa,
    band_fwd_fn,
    band_args: tuple,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    far_meta: tuple,
    mx: int,
    win_left: int,
    rel_ext: int,
) -> tuple[bool, int, str]:
    n_tok, h, hd = q.shape
    kv = k.shape[1]
    is_contig = len(far_meta) == 1
    key = ("fwd", n_tok, h, kv, hd, int(win_left), bool(is_contig))
    cached = _FWD_PLAN_CACHE.get(key)
    if cached is not None:
        return cached

    if not ENABLE_SR20_A3 or fa is None or not q.is_cuda or torch.cuda.get_device_capability(q.device)[0] < 9:
        plan = (False, 0, "stock")
        _FWD_PLAN_CACHE[key] = plan
        return plan

    try:
        with torch.inference_mode(False), torch.no_grad():
            qc, kc, vc = q.detach().clone(), k.detach().clone(), v.detach().clone()
            b_args_c = (qc, kc, vc) + tuple(x.detach().clone() if isinstance(x, torch.Tensor) else x for x in band_args[3:])
            f_meta_c = tuple(x.detach().clone() for x in far_meta)
            _ = band_fwd_fn(*b_args_c)

            qf = qc[rel_ext:] if is_contig else qc[f_meta_c[0]]
            kf = kc[:-rel_ext] if is_contig else kc[f_meta_c[1]]
            vf = vc[:-rel_ext] if is_contig else vc[f_meta_c[1]]
            t_far = qf.shape[0]
            cu_1 = get_cu_single(qc.device, t_far)
            o_ref, l_ref = far_fwd_fast(fa, qf, kf, vf, cu_1, t_far, win_left, 0, "stock")
            best_b1 = "varlen_b1"
            best_b1_ms = _time_cuda_ms(lambda: far_fwd_fast(fa, qf, kf, vf, cu_1, t_far, win_left, 0, "varlen_b1"), reps=5)
            b1_msg = f"varlen_b1={best_b1_ms:.2f}ms"
            try:
                o_4d, l_4d = far_fwd_fast(fa, qf, kf, vf, cu_1, t_far, win_left, 0, "b1_4d")
                errs = [_rel_cmp(o_4d, o_ref), _rel_cmp(l_4d, l_ref)]
                ok_4d = all(r < FWD_TOL[0] and m < FWD_TOL[1] for r, m in errs)
                t_4d = _time_cuda_ms(lambda: far_fwd_fast(fa, qf, kf, vf, cu_1, t_far, win_left, 0, "b1_4d"), reps=5)
                b1_msg += f" b1_4d={'OK' if ok_4d else 'ERR'}({t_4d:.2f}ms)"
                if ok_4d and t_4d < best_b1_ms * 0.995:
                    best_b1, best_b1_ms = "b1_4d", t_4d
            except Exception as exc:  # noqa: BLE001
                b1_msg += f" b1_4d={type(exc).__name__}"

            def _run_f(dual: bool, margin: int):
                return _exec_band_and_far_fwd(
                    fa, band_fwd_fn, b_args_c, qc, kc, vc, f_meta_c, mx, win_left, rel_ext, dual, margin, best_b1
                )

            seq_ms = _time_cuda_ms(lambda: _run_f(False, 0), reps=5)
            best_dual, best_margin, best_ms = False, 0, seq_ms
            dual_msg = f"seq={seq_ms:.2f}ms"

            if ENABLE_DUAL_FWD:
                ref_o, ref_l = _run_f(False, 0)
                for margin in (0, 8, 16, 24, 32):
                    try:
                        co, cl = _run_f(True, margin)
                        errs = [_rel_cmp(co, ref_o), _rel_cmp(cl, ref_l)]
                        ok_m = all(r < FWD_TOL[0] and m < FWD_TOL[1] for r, m in errs)
                        t_m = _time_cuda_ms(lambda m=margin: _run_f(True, m), reps=5)
                        dual_msg += f" | dual_m{margin}={'OK' if ok_m else 'ERR'}({t_m:.2f}ms)"
                        thresh = seq_ms * DUAL_WIN_RATIO if not best_dual else best_ms * 0.995
                        if ok_m and t_m < thresh:
                            best_dual, best_margin, best_ms = True, margin, t_m
                    except Exception as exc:  # noqa: BLE001
                        dual_msg += f" | dual_m{margin}={type(exc).__name__}"

            plan = (best_dual, best_margin, best_b1)
            _say(f"[a3_fwd] N={n_tok} H={h}/{kv} hd={hd} {b1_msg} | {dual_msg} -> dual={int(best_dual)} m={best_margin} {best_b1}")
    except Exception as exc:  # noqa: BLE001
        _say(f"[a3_fwd] fallback N={n_tok} H={h}/{kv} hd={hd}: {type(exc).__name__}: {str(exc)[:200]}")
        plan = (False, 0, "varlen_b1")

    _FWD_PLAN_CACHE[key] = plan
    return plan


def run_band_and_far_fwd(
    fa,
    band_fwd_fn,
    band_args: tuple,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    far_meta: tuple,
    mx: int,
    win_left: int,
    rel_ext: int,
):
    dual_stream, sm_margin, b1_mode = _pick_fwd_plan(
        fa, band_fwd_fn, band_args, q, k, v, far_meta, mx, win_left, rel_ext
    )
    return _exec_band_and_far_fwd(
        fa, band_fwd_fn, band_args, q, k, v, far_meta, mx, win_left, rel_ext,
        dual_stream, sm_margin, b1_mode,
    )


def full_q_sink_rel_proj(
    q_in: torch.Tensor,
    wq: torch.Tensor,
    wsink: torch.Tensor,
    wrel: torch.Tensor,
    H: int,
    hd: int,
    d_rel: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """16-row-aligned horizontal `[wq; wsink_pad; wrel]` single GEMM for full-32K layers (`is_sliding == False`)."""
    N = q_in.shape[0]
    dt = q_in.dtype
    if not (ENABLE_SR20_A3 and ENABLE_FULL_QSR_FUSE):
        q_raw = F.linear(q_in, wq.to(dt)).view(N, H, hd)
        sinks = F.linear(q_in, wsink.to(dt)).float()
        rel_raw = F.linear(q_in, wrel.to(dt)).view(N, H, d_rel)
        return q_raw, sinks, rel_raw

    # Pad wsink rows to a multiple of 16 so N_out = H*hd + H_pad + H*d_rel is 32-byte TMA/WGMMA aligned
    # across all 4 ladder shapes (656 @ 130M, 976 @ 300M [avoids 972 % 8 == 4!], 1296 @ 520M, 2320 @ 1.2B).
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
