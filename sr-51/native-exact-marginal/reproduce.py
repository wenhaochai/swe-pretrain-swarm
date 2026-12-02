"""Standalone TRAIN marginal: exact counts vs block samples at matched smoothing."""
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent/'native-marginal-budget'))
import check as prior


def exact(src, off, vocab, chunk=2**20):
    buf = np.empty(chunk, dtype=np.int64)
    count = np.zeros(vocab, dtype=np.int64)
    used = end = total = 0
    for a,b in sorted(off.tolist()):
        if a < end or not 0 <= a <= b <= len(src):
            raise ValueError('invalid or overlapping offsets')
        end = b
        a += 1
        while a < b:
            n = min(chunk-used, b-a)
            buf[used:used+n] = src[a:a+n]
            a += n; used += n; total += n
            if used == chunk:
                if buf.min() < 0 or buf.max() >= vocab: raise ValueError('invalid target')
                count += np.bincount(buf, minlength=vocab); used = 0
    if used:
        tail = buf[:used]
        if tail.min() < 0 or tail.max() >= vocab: raise ValueError('invalid target')
        count += np.bincount(tail, minlength=vocab)
    assert count.sum() == total == np.maximum(off[:,1]-off[:,0]-1, 0).sum()
    return count


def check():
    src = np.array([255,4,6,255,255,255,1,4,6,6]); off = np.array([[5,10],[0,3],[4,4],[3,4]])
    for chunk in (1,2,3,4,7,64):
        assert np.array_equal(exact(src,off,8,chunk),np.bincount([4,6,1,4,6,6],minlength=8))
    assert not exact(src,off[:0],8).any()


def main():
    fixture,panel,path = map(Path,sys.argv[1:]); check()
    src = np.memmap('/data/train/tokens.bin', mode='r', dtype=np.uint32)
    off = np.load('/data/train/offsets.npy', allow_pickle=False)
    fit = np.load(fixture/'train/offsets.npy',allow_pickle=False)
    vocab = prior.CONFIG['vocab']
    tok = prior.Tokenizer.from_file(str(fixture/'tokenizer/tokenizer.json'))
    rows = list(prior.panel_rows(src,off,fit,panel,tok))
    t = perf_counter(); full = exact(src,fit,vocab); fit_s = perf_counter()-t
    baseline = json.loads((here.parent/'native-marginal-budget/results.json').read_text()); seeds=[]
    for seed in (0,1):
        y = prior.targets(src,fit,seed+8301,1); sampled = np.bincount(y,minlength=vocab)
        costs = [np.log2(c.sum()+vocab)-np.log2(c+1.) for c in (sampled, full*(len(y)/full.sum()), full)]
        per = np.array([[n,*(cost[ids].sum() for cost in costs)] for n,ids in rows]); tot = per.sum(0); vals = tot[1:]/tot[0]
        assert abs(vals[0]-baseline[seed]['bpb'][0]) < 1e-10
        boot = per[np.random.default_rng(52).integers(len(per),size=(10000,len(per)))].sum(1)
        seeds.append(dict(seed=seed,bpb=vals.tolist(),per_repo_bytes_bits=per.tolist(),matched_delta_ci=np.quantile((boot[:,2]-boot[:,1])/boot[:,0],[.025,.975]).tolist(),matched_wins=int((per[:,2]<per[:,1]).sum())))
    # Timing only. Never use the full-TRAIN histogram to score the fixture panel.
    t = perf_counter(); measure = exact(src,off,vocab); elapsed = perf_counter()-t
    result=dict(order=['sample','exact_matched_mass','exact_raw'],seeds=seeds,bytes=sum(n for n,_ in rows),targets=sum(len(ids) for _,ids in rows),fit_seconds=fit_s,fit_targets=int(full.sum()),fit_supported=int(np.count_nonzero(full)),full_train_measured_seconds=elapsed,full_train_targets=int(measure.sum()))
    with path.open('x') as f: json.dump(result,f,indent=2);f.write('\n')
    print(result['full_train_measured_seconds'],[s['bpb'] for s in seeds])


if __name__ == '__main__': main()
