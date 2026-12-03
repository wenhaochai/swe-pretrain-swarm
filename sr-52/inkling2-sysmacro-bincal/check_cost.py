"""One CPU tile-workload, not a prediction of GPU judge wall time. No model/data."""
from pathlib import Path
import resource
from statistics import median
import sys
from time import perf_counter

import torch

sys.path.insert(0,str(Path(__file__).resolve().parent/'recipe'))
import train as T


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def measure(fn, n):
    samples=[]
    for _ in range(n):
        t=perf_counter(); fn(); samples.append(perf_counter()-t)
    return 1000*median(samples)


if __name__=='__main__':
    torch.manual_seed(51); torch.set_num_threads(4)
    # Materialize 1/16 of a full output (128 MiB); time without allocation/reset.
    # Alternate reciprocal scalings to avoid unbounded repeated multiplication.
    z=torch.randn(2048,32768,dtype=torch.bfloat16); z[::2,0]=10
    floor=peak(); cost=[]
    for k in range(5):
        t=perf_counter(); T.M.apply_frozen_bins_(z,(1., .95,1.05) if k%2==0 else (1.,1/.95,1/1.05))
        cost.append((perf_counter()-t)*1000)
    scratch=peak()-floor
    off=measure(lambda:T.M.apply_frozen_bins_(z,(0.,1.,1.)),9)
    score_ms=median(cost[1:]); del z
    # Timed input/logits already present, exclude prep, projection and fitting threshold.
    x=torch.randn(128,32768); y=torch.randint(32768,(128,)); static=torch.empty(9)
    def static_tile():
        for k,s in enumerate(T.CAL_SCALES): static[k]=torch.nn.functional.cross_entropy(x*s,y,reduction='sum')
    def two_tile(): T.BinFit().add(x,y)
    static_tile(); two_tile()
    print(f'CPU threads=4 score_bf16=2048x32768 two_bin_ms={score_ms:.3f} identity_ms={off:.5f} '
          f'scaled_32K_ms={16*score_ms:.1f} extra_peak_MiB={scratch:.1f} (process high-water delta); '
          f'fit_f32=128x32768 static_grid_ms={measure(static_tile,3):.1f} two_bin_grid_ms={measure(two_tile,3):.1f}')
