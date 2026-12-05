"""sr-46 Area A3: 8-rank max-over-ranks step timing (Rule 12(c)) + rank-0 CUDA/ATen-glue profiler.

Records async CUDA events + host timestamps on every rank with zero mid-run synchronization,
then computes at the end via `dist.all_reduce(..., ReduceOp.MAX)`:
  - Rule 12(c) steady-state median `ms/step` after 20 warmup steps (`max` over all 8 ranks)
  - Rank-0 `torch.profiler` CUDA kernel + eager ATen-glue table on one steady-state step (`prof_step=30`).
"""
from __future__ import annotations

import collections
import io
import sys
import time

import torch
import torch.distributed as dist

_STAGES: dict[str, list[tuple]] = collections.defaultdict(list)
_PROF_LINES: list[str] = []
_NOTES: list[str] = []
_DONE_PROF: set[str] = set()

_CATS = (
    ("nccl", ("nccl",)),
    ("attention (FA3/band)", ("flash", "fmha", "flash_fwd", "flash_bwd", "_fwd_kernel", "_bwd_dq", "_bwd_dkv")),
    ("a3_far_fused", ("_far_pack", "_far_merge", "_bwd_prep_kernel", "_far_grad_add")),
    ("gemm", ("gemm", "nvjet", "cutlass", "xmma", "sm90_", "cublas", "gemv")),
    ("inductor triton", ("triton_",)),
    ("aten elementwise/reduce/index", ("at::native", "elementwise", "reduce_kernel", "index")),
    ("memcpy/memset", ("memcpy", "memset")),
)


def _cat(name: str) -> str:
    n = name.lower()
    for c, keys in _CATS:
        if any(k in n for k in keys):
            return c
    return "other (custom Triton/CUDA)"


def note(line: str) -> None:
    _NOTES.append(str(line))
    print(line, flush=True)


class _Tee(io.TextIOBase):
    def __init__(self, out):
        self.out, self.buf = out, []

    def write(self, s):
        self.buf.append(s)
        return self.out.write(s)

    def flush(self):
        self.out.flush()


def _dev_us(e) -> float:
    if torch.cuda.is_available():
        return float(getattr(e, "device_time_total", None) or getattr(e, "cuda_time_total", 0) or 0)
    return float(getattr(e, "cpu_time_total", 0) or 0)


def _self_dev_us(e) -> float:
    if torch.cuda.is_available():
        return float(getattr(e, "self_device_time_total", None) or getattr(e, "self_cuda_time_total", 0) or 0)
    return float(getattr(e, "self_cpu_time_total", 0) or 0)


def _is_eager_aten(e) -> bool:
    return str(getattr(e, "device_type", "")).endswith("CPU") and _self_dev_us(e) > 0 and e.key.startswith("aten::")


def _summarize_prof(prof, stage: str, top_rows: int = 24, glue_rows: int = 14) -> None:
    tot_glue = sum(_self_dev_us(e) for e in prof.key_averages() if _is_eager_aten(e)) / 1e3
    _PROF_LINES.append(f"[a3prof] {stage}: eager aten glue = {tot_glue:.2f} ms:")
    rows_g = sorted((e for e in prof.key_averages(group_by_input_shape=True) if _is_eager_aten(e)), key=lambda e: -_self_dev_us(e))
    for e in rows_g[:glue_rows]:
        shp = ",".join("x".join(map(str, s)) for s in (e.input_shapes or []) if s)[:56]
        _PROF_LINES.append(f"[a3prof]   {_self_dev_us(e) / 1e3:6.2f} ms {e.count:4d}x {e.key[:26]} [{shp}]")

    kern = lambda e: not (torch.cuda.is_available() and str(getattr(e, "device_type", "")).endswith("CPU"))  # noqa: E731
    ev = [e for e in prof.key_averages() if _dev_us(e) > 0 and kern(e)]
    ev.sort(key=lambda e: -_dev_us(e))
    tot = sum(_dev_us(e) for e in ev) / 1e3
    cats = collections.Counter()
    for e in ev:
        cats[_cat(e.key)] += _dev_us(e) / 1e3
    _PROF_LINES.append(f"[a3prof] {stage}: {tot:.1f} ms summed CUDA kernel time")
    _PROF_LINES.append(
        "[a3prof]   by category: "
        + "; ".join(f"{c} {ms:.1f} ms ({100 * ms / max(tot, 1e-9):.0f}%)" for c, ms in cats.most_common())
    )
    for e in ev[:top_rows]:
        _PROF_LINES.append(f"[a3prof]   {_dev_us(e) / 1e3:6.2f} ms {e.count:4d}x {e.key[:70]}")


class step_ctx:
    """Async per-step timing across ALL ranks + optional single-step `torch.profiler` on rank 0."""

    def __init__(self, stage: str, do_prof: bool, rank: int, is_cuda: bool):
        self.stage = stage
        self.rank = rank
        self.is_cuda = is_cuda
        self.prof = (rank == 0) and bool(do_prof) and (stage not in _DONE_PROF) and is_cuda

    def __enter__(self):
        self.t0 = time.perf_counter()
        if self.prof:
            try:
                self.p = torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CUDA, torch.profiler.ProfilerActivity.CPU],
                    record_shapes=True,
                )
                self.p.__enter__()
                self.tee = _Tee(sys.stdout)
                sys.stdout = self.tee
            except Exception as e:
                _PROF_LINES.append(f"[a3prof] {self.stage}: profiler start failed: {type(e).__name__}: {str(e)[:120]}")
                self.prof = False
        if self.is_cuda:
            self.ev0 = torch.cuda.Event(enable_timing=True)
            self.ev1 = torch.cuda.Event(enable_timing=True)
            self.ev0.record()
        return self

    def __exit__(self, *exc):
        t1 = time.perf_counter()
        if self.is_cuda:
            self.ev1.record()
            _STAGES[self.stage].append((self.ev0, self.ev1, self.t0, t1))
        else:
            _STAGES[self.stage].append((None, None, self.t0, t1))
        if self.prof:
            _DONE_PROF.add(self.stage)
            sys.stdout = self.tee.out
            try:
                torch.cuda.synchronize()
                self.p.__exit__(None, None, None)
                _summarize_prof(self.p, self.stage)
            except Exception as e:
                _PROF_LINES.append(f"[a3prof] {self.stage}: profiler exit failed: {type(e).__name__}: {str(e)[:120]}")
        return False


def resolve_stage_stats(stage: str, device: torch.device, world: int, warmup: int = 20) -> dict:
    """Synchronizes once and computes `max-over-ranks` median `ms/step` after `warmup` steps (Rule 12(c))."""
    rows = _STAGES.get(stage, [])
    if not rows:
        return {}
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        gpu_ms = [float(a.elapsed_time(b)) for a, b, _, _ in rows]
    else:
        gpu_ms = [(t1 - t0) * 1e3 for _, _, t0, t1 in rows]
    # Step-to-step wall interval (`t1[i] - t1[i-1]` for `i >= 1`, `t1[0] - t0[0]` for `i == 0`)
    wall_ms = [(rows[0][3] - rows[0][2]) * 1e3] + [
        (rows[i][3] - rows[i - 1][3]) * 1e3 for i in range(1, len(rows))
    ]

    t_gpu = torch.tensor(gpu_ms, dtype=torch.float32, device=device)
    t_wall = torch.tensor(wall_ms, dtype=torch.float32, device=device)
    t_gpu_r0 = t_gpu.clone()
    t_wall_r0 = t_wall.clone()
    if world > 1 and dist.is_initialized():
        dist.all_reduce(t_gpu, op=dist.ReduceOp.MAX)
        dist.all_reduce(t_wall, op=dist.ReduceOp.MAX)

    ss_from = warmup if len(rows) > warmup else 0
    g_ss = sorted(t_gpu[ss_from:].cpu().tolist())
    w_ss = sorted(t_wall[ss_from:].cpu().tolist())
    g_r0 = sorted(t_gpu_r0[ss_from:].cpu().tolist())
    w_r0 = sorted(t_wall_r0[ss_from:].cpu().tolist())
    med = lambda v: v[len(v) // 2] if v else float("nan")  # noqa: E731
    p10 = lambda v: v[len(v) // 10] if v else float("nan")  # noqa: E731
    p90 = lambda v: v[(9 * len(v)) // 10] if v else float("nan")  # noqa: E731
    return {
        "stage": stage,
        "n_total": len(rows),
        "n_steady": len(g_ss),
        "warmup": ss_from,
        "gpu_maxrank_med_ms": round(med(g_ss), 2),
        "gpu_maxrank_p10_ms": round(p10(g_ss), 2),
        "gpu_maxrank_p90_ms": round(p90(g_ss), 2),
        "wall_maxrank_med_ms": round(med(w_ss), 2),
        "wall_maxrank_p10_ms": round(p10(w_ss), 2),
        "wall_maxrank_p90_ms": round(p90(w_ss), 2),
        "gpu_r0_med_ms": round(med(g_r0), 2),
        "wall_r0_med_ms": round(med(w_r0), 2),
    }


def emit_final_report(title: str) -> None:
    print(f"===== sr-46 A3 report: {title} =====", flush=True)
    for ln in _PROF_LINES:
        print(ln, flush=True)
    for ln in _NOTES:
        print("[a3 final] " + ln, flush=True)
