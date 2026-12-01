"""Time a complete sweep of the owner's eight oriented Muon groups."""
from collections import Counter
import hashlib
from pathlib import Path
import statistics
import sys
import time

import torch

sys.path[:0] = [str(Path(__file__).resolve().parent), sys.argv[1], '/task']
import model as M
import train as T
from ns_scratch import newton_schulz


def identical(x, y):
    assert torch.equal(x.contiguous().view(torch.int32), y.contiguous().view(torch.int32))


def main():
    torch.set_num_threads(1); torch.manual_seed(5478)
    assert hashlib.sha256(Path(T.__file__).read_bytes()).hexdigest() == 'cbc8e4986c192e4c9a7693bd9343c6040dff942ffea0bf9e0b67fc82c33693d5'
    with torch.device('meta'):
        model = M.Inkling2Mini(dict(M.CONFIG))
    groups = Counter(tuple(sorted(p.shape)) for blk in model.layers for p in blk.parameters() if p.ndim == 2)
    inputs = [torch.randn(n, r, c) for (r,c), n in groups.items()]
    for x in [torch.zeros(2,3,5), torch.randn(3,5,4).mT, torch.randn(3,1,7)*1e-16, *inputs]:
        original = x.clone()
        for steps in (0,1,5):
            identical(T.newton_schulz(x, steps), newton_schulz(x, steps)); identical(x, original)
    print('exact outputs and unmodified inputs:', list(groups.items()), flush=True)
    times = [[], []]; cpus = [[], []]
    for pair in range(6):
        for arm in (pair%2, 1-pair%2):
            f = (T.newton_schulz, newton_schulz)[arm]
            start=time.perf_counter(); cpu=time.process_time()
            for x in inputs: f(x)
            times[arm].append(time.perf_counter()-start); cpus[arm].append(time.process_time()-cpu)
        print('pair', pair, 'wall', *[a[-1] for a in times], 'cpu', *[a[-1] for a in cpus], flush=True)
    print('median wall', list(map(statistics.median,times)), 'median CPU', list(map(statistics.median,cpus)),
          'paired wall ratio', statistics.median(a/b for a,b in zip(*times)), flush=True)


if __name__ == '__main__': main()
