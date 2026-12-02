"""Compare candidate CPU batch contents to the unmodified threaded loader, including wraparound."""
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'd-packed-mlp-abba' / 'job')]
from batch_rows import BatchRows
from train import Loader, M


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    rng = np.random.default_rng(17)
    t, b, world = 63, 8, 4
    toks = rng.integers(1, 50, size=11*t+9, dtype=np.uint32)
    toks[::7] = M.EOS_ID
    toks[1::7] = M.BOS_ID
    start = 19
    n = len(toks)//t
    count = 0
    for rank in range(world):
        ref = Loader(toks,t,b,rank,world,42,start_step=start,pin=False)
        scratch = BatchRows(M.CONFIG['vocab'])
        try:
            for step in range(start,start+16):
                # Reference owns the permutation; change neither RNG nor sampling.
                slots = [(ref.a*((step*b+j)%n)+ref.b)%n for j in range(b)]
                windows = [toks[w*t:(w+1)*t] for w in slots]
                ids, rows = scratch.prepare(windows,rank*(b//world),b//world)
                ids = torch.from_numpy(ids)
                cu, mx = M.doc_boundaries(ids)
                ref_ids, ref_cu, ref_mx = ref.next(torch.device('cpu'))
                for x,y in [(ids.flatten(),ref_ids),(cu,ref_cu),(torch.from_numpy(rows),ref.uniq)]:
                    assert x.dtype == y.dtype and torch.equal(x,y)
                assert mx == ref_mx
                count += 1
        finally:
            ref.close()
    print(f'PASS: {count} rank/step outputs: ids, cu, max_doc, sorted global row IDs.',flush=True)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('requires assertions')
    main()
