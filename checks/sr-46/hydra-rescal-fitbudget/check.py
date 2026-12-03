"""Verify saved aggregates, replay sample selection, and reconstruct paired comparisons."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
AGE = Path('/workspace/hydra-rescal-age46')
AGE_SHA = '01cc94adccde0022915b9c38de9eb5c71c4b437fb934e3a0b12c9c0cc0f2bac3'
ARCHIVE = {'46211':'5c965fbbb753e1307353b50adefe87d8f4c2c3752b1cd61725c63cb6242168ff',
           '46212':'e85358a3293197ad3069eb07adec488f82a73176314c634ad2e81e38abda2c08'}

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def digest(ids): return hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest()

def check(path,partial):
    assert not sys.flags.optimize
    r=json.loads(path.read_text())
    pins={'run.py':AGE_SHA, **{f'seed{s}.json':h for s,h in ARCHIVE.items()}}
    assert pins==r['age_sha256']=={k:sha(AGE/k) for k in pins}
    assert r['source_sha256']==sha(ROOT/'run.py') and r['shuffle_seed']==20261202
    assert r['worker_exit'].keys()==ARCHIVE.keys()
    done={s for s,status in r['worker_exit'].items() if status==0}
    assert done==r['seeds'].keys() and (partial or done==ARCHIVE.keys())
    common={}
    for seed in sorted(done):
        a=r['seeds'][seed]; ref=json.loads((AGE/f'seed{seed}.json').read_text())
        assert a['steps']==256 and a['train_positions']==256*2*160 and a['fit_windows']==ref['fit_windows']==1469
        assert a['seed']==int(seed) and a['cpu']=={'46211':25,'46212':29}[seed]
        assert a['arg_bytes']==ref['per_repo_bytes'] and a['arg_targets']==ref['per_repo_targets'] and a['other_targets']==ref['other_tokens']
        assert sum(a['arg_bytes'])==3924 and sum(a['other_targets'])==12746
        assert set(a['budgets'])=={'8','32','128'} and set(a['losses'])=={'raw','8','32','128'}
        full=np.sort(np.random.default_rng(9327).choice(1469,size=128,replace=False))
        order=np.random.default_rng(20261202).permutation(full)
        assert digest(full)==ref['cal_sha256'] and digest(order)==a['order_sha256']
        sched=np.random.default_rng(int(seed)).integers(0,1469,size=(256,2))
        previous=set(); prev_arg=0
        for n in (8,32,128):
            b=a['budgets'][str(n)]; subset=np.sort(order[:n])
            assert previous < set(subset.tolist()) and (n==128 or not np.array_equal(subset,full[:n]))
            previous=set(subset.tolist())
            assert digest(subset)==b['set_sha256'] and b['windows']==n
            assert b['optimizer_overlap']==int(np.isin(subset,sched).sum())
            assert prev_arg<b['arg_targets']<=b['last_arg_prefix_positions']<=b['prefix_positions']==160*n
            assert b['arg_targets']<=b['lex_targets']==158*n
            prev_arg=b['arg_targets']
            counts=(b['arg_targets'],b['lex_targets'],b['last_arg_prefix_positions'])
            assert common.setdefault(n,counts)==counts
            print(seed,n,'fit: argument targets, lexical targets, trimmed positions',counts,'dense positions',b['prefix_positions'],'overlap',b['optimizer_overlap'])
        assert a['budgets']['128']['arg_targets']==ref['cal_arg'] and a['budgets']['128']['lex_targets']==ref['cal_lex']
        losses=a['losses']; base=ref['runs']['256']
        assert losses['raw']==base['raw'] and losses['128']==base['refit']
        for bucket,den in [('arg_bits',3924),('other_bits',12746)]:
            for arm,row in losses.items():
                arr=row[bucket]; assert set(row)=={'arg_bits','other_bits'} and len(arr)==14 and all(math.isfinite(v) and v>0 for v in arr)
                print(seed,bucket,arm,'rate',f'{sum(arr)/den:.8f}')
            for left,right in itertools.combinations(('raw','8','32','128'),2):
                ds=[x-y for x,y in zip(losses[right][bucket],losses[left][bucket])]
                print(seed,bucket,right,'minus',left,'delta',f'{sum(ds)/den:+.8f}','wins',sum(d<0 for d in ds),'ties',ds.count(0))
    print('COMPLETE; exact raw/128 per-repo replay on both buckets' if done==ARCHIVE.keys() else f'PARTIAL: worker exits {r["worker_exit"]}')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('aggregate',nargs='?',type=Path,default=ROOT/'aggregate.json'); p.add_argument('--partial',action='store_true'); opts=p.parse_args(); check(opts.aggregate,opts.partial)
