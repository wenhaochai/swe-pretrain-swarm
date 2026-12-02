"""CPU smoke of bench_sconv.py's code paths (no GPU in the sandbox): maps device="cuda" to CPU, CUDA events to wall
clock, torch.compile to aot_eager (no C++ compiler here). Numbers are meaningless; only crashes matter.

    python3 cpu_dry.py --sections pre,trunk --variants D512 --tokens 2048
"""
import os
import runpy
import sys
import time

import torch
import torch._dynamo  # noqa: F401  # import before patching torch.Generator (used in annotations)
import torch.distributed.tensor  # noqa: F401

os.environ["BENCH_DRY"] = "1"


def _dev(kw):
    if str(kw.get("device", "")).startswith("cuda"):
        kw["device"] = "cpu"
    return kw


for name in ("randn", "rand", "randint", "zeros", "ones", "empty", "tensor", "arange", "full"):
    f = getattr(torch, name)
    setattr(torch, name, (lambda f: lambda *a, **kw: f(*a, **_dev(kw)))(f))
_Gen = torch.Generator
torch.Generator = lambda device="cpu": _Gen(device="cpu")
torch.Tensor.cuda = lambda self, *a, **k: self
torch.nn.Module.cuda = lambda self, *a, **k: self


class _Event:
    def __init__(self, **kw):
        self.t = 0.0

    def record(self):
        self.t = time.perf_counter()

    def elapsed_time(self, other):
        return (other.t - self.t) * 1e3


torch.cuda.Event = _Event
torch.cuda.synchronize = lambda *a: None
torch.cuda.get_device_name = lambda *a: "cpu-dry"
torch.cuda.max_memory_allocated = lambda *a: 0
torch.cuda.reset_peak_memory_stats = lambda *a: None
torch.cuda.empty_cache = lambda *a: None
_compile = torch.compile
torch.compile = lambda fn=None, **kw: _compile(fn, **dict(kw, backend="aot_eager"))
sys.argv = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench_sconv.py"), *sys.argv[1:]]
runpy.run_path(sys.argv[0], run_name="__main__")
