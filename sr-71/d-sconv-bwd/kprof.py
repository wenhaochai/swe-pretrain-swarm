"""sr-71 group D: GPU step timing for every training step and one torch.profiler kernel breakdown per stage (rank 0).

    import kprof as KP
    with KP.step(stage_key, prof_tag, rank):    # around run_step(...)
        ...
    KP.note(line)                               # repeated at the end of the report (startup lines fall out of the tail)
    KP.report()                                 # at the very end: tables, then step medians, then notes

Per-step timing uses CUDA events resolved at the end (no extra synchronization). The profiled step (the trainer's own
prof_tag step, stage_steps == 25) runs under torch.profiler with CUDA activity only, so each row is one kernel.
"""
import collections
import io
import sys
import time

import torch

_STEPS = collections.defaultdict(list)   # stage -> [(start event, end event, host start)]
_LINES = []
_NOTES = []   # printed last, so they survive the judge's ~9 KB train.log tail
_ROWS = 12   # ~2 KB per table: both S2 tables + medians + notes fit in the tail
TITLE = "step profile"
_DONE = set()
_CATS = (
    ("nccl", ("nccl",)),
    ("attention (flash/FA3)", ("flash", "fmha", "flash_fwd", "flash_bwd")),
    ("gemm", ("gemm", "nvjet", "cutlass", "xmma", "sm90_", "cublas", "gemv")),
    ("inductor triton", ("triton_",)),
    ("aten elementwise/reduce", ("at::native", "elementwise", "reduce_kernel")),
    ("memcpy/memset", ("memcpy", "memset")),
)


def _cat(name):
    n = name.lower()
    for c, keys in _CATS:
        if any(k in n for k in keys):
            return c
    return "other (custom Triton/CUDA)"


class _Tee(io.TextIOBase):
    def __init__(self, out):
        self.out, self.buf = out, []

    def write(self, s):
        self.buf.append(s)
        return self.out.write(s)

    def flush(self):
        self.out.flush()


class step:
    def __init__(self, stage, prof_tag, rank):
        self.on = rank == 0
        self.stage = stage
        self.prof = self.on and prof_tag is not None and stage not in _DONE
        self.cuda = torch.cuda.is_available()

    def __enter__(self):
        if not self.on:
            return self
        self.t0 = time.perf_counter()
        if self.prof:
            try:
                acts = [torch.profiler.ProfilerActivity.CUDA if self.cuda else torch.profiler.ProfilerActivity.CPU]
                self.p = torch.profiler.profile(activities=acts)
                self.p.__enter__()
                self.tee = _Tee(sys.stdout)
                sys.stdout = self.tee
            except Exception as e:   # profiling must never break training
                _LINES.append(f"[kprof] {self.stage}: profiler start failed: {type(e).__name__}: {str(e)[:150]}")
                self.prof = False
        if self.cuda:
            self.a, self.b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            self.a.record()
        return self

    def __exit__(self, *exc):
        if not self.on:
            return False
        if self.cuda:
            self.b.record()
            _STEPS[self.stage].append((self.a, self.b, self.t0))
        else:
            _STEPS[self.stage].append((None, time.perf_counter() - self.t0, self.t0))
        if self.prof:
            _DONE.add(self.stage)
            sys.stdout = self.tee.out
            try:
                if self.cuda:
                    torch.cuda.synchronize()
                self.p.__exit__(None, None, None)
                own = "".join(self.tee.buf).splitlines()
                _summarize(self.p, self.stage, [ln for ln in own if "prof_cuda_events" in ln])
            except Exception as e:
                _LINES.append(f"[kprof] {self.stage}: profiler failed: {type(e).__name__}: {str(e)[:150]}")
        return False


def note(line):
    _NOTES.append(str(line))


def _dev_us(e):
    # device time only: runtime calls (cudaLaunchKernel, Command Buffer Full, ...) have none and are dropped
    if torch.cuda.is_available():
        return getattr(e, "device_time_total", None) or getattr(e, "cuda_time_total", 0) or 0
    return getattr(e, "cpu_time_total", 0)


def _summarize(prof, stage, own_lines):
    ev = [e for e in prof.key_averages() if _dev_us(e) > 0]
    ev.sort(key=lambda e: -_dev_us(e))
    tot = sum(_dev_us(e) for e in ev) / 1e3
    cats = collections.Counter()
    for e in ev:
        cats[_cat(e.key)] += _dev_us(e) / 1e3
    _LINES.append(f"[kprof] {stage}: {tot:.1f} ms summed kernel time in the profiled step (NCCL overlaps compute)")
    _LINES.extend(f"[kprof]   {ln.strip()}" for ln in own_lines)
    _LINES.append("[kprof]   by category: " + "; ".join(f"{c} {ms:.1f} ms ({100 * ms / max(tot, 1e-9):.0f}%)"
                                                     for c, ms in cats.most_common()))
    for e in ev[:_ROWS]:
        _LINES.append(f"[kprof] {_dev_us(e) / 1e3:7.2f} ms {e.count:4d}x {e.key[:72]}")


def report():
    try:
        if torch.cuda.is_available() and _STEPS:
            torch.cuda.synchronize()
        out = []
        for stage, rows in _STEPS.items():
            gpu = sorted(a.elapsed_time(b) if a is not None else b * 1e3 for a, b, _ in rows)
            host = sorted((t1 - t0) * 1e3 for (_, _, t0), (_, _, t1) in zip(rows, rows[1:]))
            med = lambda v: v[len(v) // 2] if v else float("nan")   # noqa: E731
            out.append(f"[kprof] {stage}: {len(rows)} steps; GPU ms/step median {med(gpu):.1f} (p10 "
                       f"{gpu[len(gpu) // 10]:.1f}, p90 {gpu[9 * len(gpu) // 10]:.1f}); host step-to-step median "
                       f"{med(host):.1f} ms; GPU sum {sum(gpu) / 1e3:.1f} s")
        if out or _LINES:
            print(f"===== sr-71 kprof: {TITLE} (rank 0) =====", flush=True)
            for ln in _LINES + out + _NOTES:
                print(ln, flush=True)
    except Exception as e:
        print(f"[kprof] report failed: {type(e).__name__}: {e}", flush=True)
