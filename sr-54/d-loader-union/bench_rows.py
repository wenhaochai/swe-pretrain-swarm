"""Equal-window single-CPU loader preparation ABBA; synthetic, memory-resident inputs only."""
import argparse
import json
from pathlib import Path
import statistics
import sys
import time

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from batch_rows import BatchRows


def baseline(wins, lo, local):
    allw = [np.asarray(w, dtype=np.int64) for w in wins]
    return np.stack(allw[lo:lo+local]), np.unique(np.concatenate(allw))


def equal(a,b):
    return all(x.dtype == y.dtype == np.int64 and x.shape == y.shape and np.array_equal(x,y)
               for x,y in zip(a,b,strict=True))


def make(rng,b,t,v,law):
    w = rng.integers(0,v,size=(b,t),dtype=np.uint32)
    if law == 'head_tail':
        keep = rng.random((b,t)) < .90
        w[keep] %= min(v,512)
    w[:,0] = 0
    w[:,-1] = v-1
    return list(w)


def edges():
    scratch = BatchRows(32)
    x = [np.arange(16,dtype=np.uint32)[::2], np.full(8,31,np.uint32)]
    old = scratch.prepare(x,0,1)
    assert equal(old,baseline(x,0,1))
    y = [np.ones(8,np.uint32)]*3
    assert equal(scratch.prepare(y,1,2),baseline(y,1,2)) and equal(old,baseline(x,0,1))
    for bad in (np.array([32],np.uint32), np.array([-1],np.int64)):
        try: scratch.prepare([bad],0,1)
        except (ValueError,IndexError): pass
        else: raise AssertionError('accepted invalid IDs')
    assert equal(scratch.prepare(y,0,1),baseline(y,0,1))


def ms_by_arm(order, values):
    return [statistics.mean(dt for arm,dt in zip(order,values,strict=True) if arm==key) for key in 'AB']


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cycles',type=int,default=12)
    ap.add_argument('--json',type=Path)
    args = ap.parse_args()
    if not __debug__ or args.cycles < 2:
        raise ValueError('requires assertions enabled and >=2 cycles')
    edges()
    rng = np.random.default_rng(54)
    rows = []
    for b,t,v in ((8,32768,128256),(16,32768,128256),(8,32768,32768)):
        for law in ('uniform','head_tail'):
            scratch = BatchRows(v)
            corpus = [make(rng,b,t,v,law) for _ in range(4)]
            l = b//8
            for wins in corpus:
                for rank in range(8):
                    assert equal(baseline(wins,rank*l,l),scratch.prepare(wins,rank*l,l))
            pairs = []
            for i in range(args.cycles):
                wins = corpus[i%4]
                order = 'ABBA' if i%2 == 0 else 'BAAB'
                times, cpu = [], []
                for arm in order:
                    run = baseline if arm=='A' else scratch.prepare
                    start = time.perf_counter_ns()
                    c0 = time.thread_time_ns()
                    result = run(wins,(i%8)*l,l)
                    cpu.append((time.thread_time_ns()-c0)/1e6)
                    times.append((time.perf_counter_ns()-start)/1e6)
                    del result
                a,b_ms = ms_by_arm(order,times)
                ac,bc = ms_by_arm(order,cpu)
                pairs.append(dict(order=order,ms=times,A_ms=a,B_ms=b_ms,ratio=a/b_ms,
                                  thread_ms=cpu,A_thread_ms=ac,B_thread_ms=bc,thread_ratio=ac/bc))
            row = dict(batch=b,tokens=t,vocab=v,law=law,cycles=pairs,
                       A_ms=statistics.median(p['A_ms'] for p in pairs), B_ms=statistics.median(p['B_ms'] for p in pairs),
                       paired_ratio=statistics.median(p['ratio'] for p in pairs),
                       A_thread_ms=statistics.median(p['A_thread_ms'] for p in pairs),
                       B_thread_ms=statistics.median(p['B_thread_ms'] for p in pairs),
                       paired_thread_ratio=statistics.median(p['thread_ratio'] for p in pairs))
            rows.append(row)
            print(b,t,v,law,row['A_ms'],row['B_ms'],row['paired_ratio'],flush=True)
    if args.json:
        with args.json.open('x') as f:
            json.dump(dict(scope='single CPU, in-memory synthetic uint32 source windows, prepare only',numpy=np.__version__,rows=rows),f,indent=1)


if __name__=='__main__':
    main()
