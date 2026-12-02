"""CPU-only experiment: exposed get time with a fast or sleeping consumer."""
import argparse
import json
import os
from pathlib import Path
import queue
import statistics
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'd-packed-mlp-abba' / 'job')]
from batch_rows import BatchRows
from train import Loader, M


class Stock(Loader):
    def _run(self):
        os.sched_setaffinity(0, {2})
        super()._run()


class Bitmap(Loader):
    def _run(self):
        os.sched_setaffinity(0, {2})
        scratch = BatchRows(M.CONFIG['vocab'])
        s = self.step
        while not self.stop_ev.is_set():
            slots = [(self.a*((s*self.B+j)%self.n)+self.b)%self.n for j in range(self.B)]
            ids, rows = scratch.prepare([self.toks[w*self.T:(w+1)*self.T] for w in slots], self.lo, self.bl)
            t = torch.from_numpy(ids)
            cu, mx = M.doc_boundaries(t)
            item = (t.flatten(), cu, mx, torch.from_numpy(rows))
            while not self.stop_ev.is_set():
                try:
                    self.q.put(item, timeout=0.1)
                    break
                except queue.Full:
                    continue
            s += 1


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('output', type=Path)
    args = ap.parse_args()
    os.sched_setaffinity(0, {3})
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    b,t = 8,8192
    rng = np.random.default_rng(54)
    toks = rng.integers(0,M.CONFIG['vocab'],size=41*t+17,dtype=np.uint32)
    toks[800::801] = M.EOS_ID
    def loader(arm):
        return (Stock if arm=='A' else Bitmap)(toks,t,b,3,8,42,start_step=19,pin=False)
    # Compare the actual queued tuples before timing either implementation.
    a,z = loader('A'),loader('B')
    try:
        for _ in range(24):
            for x,y in zip(a.q.get(timeout=30),z.q.get(timeout=30),strict=True):
                if isinstance(x,torch.Tensor):
                    assert x.dtype == y.dtype and torch.equal(x,y)
                else:
                    assert x == y
    finally:
        a.close()
        z.close()
    runs = []
    for delay in (0,80):
        for arm in 'ABBABAAB':
            obj = loader(arm)
            try:
                for _ in range(4):
                    obj.q.get(timeout=30)
                    if delay: time.sleep(delay/1000)
                waits = []
                start = time.perf_counter_ns()
                for _ in range(16):
                    tic = time.perf_counter_ns()
                    item = obj.q.get(timeout=30)
                    waits.append((time.perf_counter_ns()-tic)/1e6)
                    del item
                    if delay: time.sleep(delay/1000)
                elapsed = (time.perf_counter_ns()-start)/1e6
                runs.append(dict(arm=arm,delay_ms=delay,wait_ms=waits,elapsed_ms=elapsed))
                print(delay,arm,round(statistics.mean(waits),3),round(elapsed/16,3),flush=True)
            finally:
                obj.close()
    with args.output.open('x') as f:
        json.dump(dict(batch=b,T=t,vocab=M.CONFIG['vocab'],rank=3,world=8,seed=54,
                       producer_cpu=2,consumer_cpu=3,parity_batches=24,numpy=np.__version__,runs=runs),f,indent=1)


if __name__=='__main__':
    if not __debug__: raise RuntimeError('requires assertions enabled')
    main()
