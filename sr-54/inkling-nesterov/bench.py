"""Use the owner's exact matrix geometries; no weights or corpus needed."""
import os
from pathlib import Path
import statistics
import sys
import time

import torch

sys.path[:0] = [str(Path(__file__).resolve().parent), sys.argv[1], '/task']
from nesterov import directions
import model as M


def reference(g, b, m):
    return torch._foreach_add(g, torch._foreach_mul(b, m))


def main():
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2]); torch.set_num_threads(1)
    torch.manual_seed(5470)
    with torch.device('meta'):
        model = M.Inkling2Mini(dict(M.CONFIG))
    shapes = [p.shape for block in model.layers for p in block.parameters() if p.ndim==2]
    g,b = [[torch.randn(s) for s in shapes] for _ in range(2)]
    for a,c in zip(reference(g,b,.95),directions(g,b,.95)):
        assert torch.equal(a.view(torch.int32),c.view(torch.int32))
    times=[[],[]]
    for k in range(10):
        for j in (k%2,1-k%2):
            start=time.perf_counter(); result=(reference,directions)[j](g,b,.95); del result
            if k>=2: times[j].append(time.perf_counter()-start)
    print('matrix count',len(g),'direction bytes',sum(p.numel()*p.element_size() for p in g),
          'median seconds',list(map(statistics.median,times)),'wins',sum(x>y for x,y in zip(*times)),
          'paired ratio',statistics.median(x/y for x,y in zip(*times)), flush=True)


if __name__=='__main__':main()
