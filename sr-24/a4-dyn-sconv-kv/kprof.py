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
_ROWS = 3    # compact per-stage table so 8-stage (4-shape m0/m1) tables + medians + notes + gl summary fit < 9 KB tail
TITLE = "step profile"
GLUE = ""   # stage-key prefix (e.g. "S2"): that stage's profiled step also records CPU ops, shapes and Python stacks
GLUE_ROWS = 14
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
        self.glue = bool(GLUE) and stage.startswith(GLUE)
        self.cuda = torch.cuda.is_available()

    def __enter__(self):
        if not self.on:
            return self
        self.t0 = time.perf_counter()
        if self.prof:
            try:
                acts = [torch.profiler.ProfilerActivity.CUDA if self.cuda else torch.profiler.ProfilerActivity.CPU]
                if self.glue and self.cuda:
                    acts.append(torch.profiler.ProfilerActivity.CPU)
                kw = {}
                if self.glue:   # verbose: without it torch 2.10 returned empty e.stack in a CPU test
                    kw = dict(record_shapes=True, with_stack=True,
                              experimental_config=torch._C._profiler._ExperimentalConfig(verbose=True))
                self.p = torch.profiler.profile(activities=acts, **kw)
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
                _summarize(self.p, self.stage, [ln for ln in own if "prof_cuda_events" in ln], self.glue)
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


def _self_dev_us(e):
    if torch.cuda.is_available():
        return getattr(e, "self_device_time_total", None) or getattr(e, "self_cuda_time_total", 0) or 0
    return getattr(e, "self_cpu_time_total", 0)


def _is_op(e):
    # eager aten ops that launched kernels themselves (kernel rows are device-typed; custom ops and compiled graphs
    # are already named by their kernels in the main table)
    return str(getattr(e, "device_type", "")).endswith("CPU") and _self_dev_us(e) > 0 and e.key.startswith("aten::")


def _frames(stack, n=3):
    lib = ("site-packages", "torch/", "triton/", "<built-in", "nn.Module:", "contextlib.py", "functools.py")
    keep = [f for f in (stack or []) if not any(k in f for k in lib)]
    return " < ".join(f.split("/")[-1].replace(": ", ":") for f in keep[:n]) or "(no user frame)"


def _glue(prof, stage):
    # 1) by op and input shapes: which aten op on which tensors; 2) by Python call site (innermost user frames)
    tot = sum(_self_dev_us(e) for e in prof.key_averages() if _is_op(e)) / 1e3
    _LINES.append(f"[kprof] {stage}: aten glue by op+shapes ({tot:.1f} ms of kernels launched directly by aten ops):")
    rows = sorted((e for e in prof.key_averages(group_by_input_shape=True) if _is_op(e)), key=lambda e: -_self_dev_us(e))
    for e in rows[:GLUE_ROWS]:
        shp = ",".join("x".join(map(str, s)) for s in (e.input_shapes or []) if s)[:60]
        _LINES.append(f"[kprof] {_self_dev_us(e) / 1e3:7.2f} ms {e.count:4d}x {e.key[:28]} [{shp}]")
    _LINES.append(f"[kprof] {stage}: aten glue by call site (innermost user frames; bwd ops show their fwd site):")
    site = collections.defaultdict(lambda: [0.0, 0])
    for e in prof.events():
        if _is_op(e):
            r = site[(e.key, _frames(e.stack))]
            r[0] += _self_dev_us(e)
            r[1] += 1
    for (k, fr), (us, n) in sorted(site.items(), key=lambda kv: -kv[1][0])[:GLUE_ROWS]:
        _LINES.append(f"[kprof] {us / 1e3:7.2f} ms {n:4d}x {k[:24]} @ {fr[:110]}")


def _summarize(prof, stage, own_lines, glue=False):
    if glue:
        try:
            _glue(prof, stage)
        except Exception as e:
            _LINES.append(f"[kprof] {stage}: glue failed: {type(e).__name__}: {str(e)[:150]}")
    kern = lambda e: not (glue and torch.cuda.is_available() and str(e.device_type).endswith("CPU"))   # noqa: E731
    ev = [e for e in prof.key_averages() if _dev_us(e) > 0 and kern(e)]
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
        if out or _LINES or _NOTES:
            print(f"===== sr-71 kprof: {TITLE} (rank 0) =====", flush=True)
            for ln in _LINES + out + _NOTES:
                print(ln, flush=True)
    except Exception as e:
        print(f"[kprof] report failed: {type(e).__name__}: {e}", flush=True)
