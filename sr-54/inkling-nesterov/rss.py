"""One direction build per fresh process: incremental Linux peak RSS, not GPU memory."""
import os
from pathlib import Path
import resource
import sys

import torch

sys.path[:0] = [str(Path(__file__).resolve().parent), sys.argv[1], '/task']
from bench import reference, directions, M


def main(arm):
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:2]); torch.set_num_threads(1)
    with torch.device('meta'):
        model=M.Inkling2Mini(dict(M.CONFIG))
    shapes=[p.shape for block in model.layers for p in block.parameters() if p.ndim==2]
    f=(reference,directions)[arm]
    f([torch.ones(1)], [torch.ones(1)], .95)
    g,b=[[torch.ones(s) for s in shapes] for _ in range(2)]
    before=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    out=f(g,b,.95)
    after=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    assert len(out)==len(shapes) and all(float(t.flatten()[0])==float(out[0].flatten()[0]) for t in out)
    print('arm',arm,'ru_maxrss KiB before/after/difference',before,after,after-before,flush=True)


if __name__=='__main__':main(int(sys.argv[2]))
