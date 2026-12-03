"""Check archived measurements without a model or corpus; print paired results."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
BASE=Path('/workspace/hydra-rescal-fitbudget46')
PINS={'run.py':'59651efe28a94108b1900191ba6ff3da360d564b207092595b9e390ba1f2cf9b', 'check.py':'12e1512ed8b371285abda0bdea077ebb9595a35d769129a0e0a21ee02f6bda55', 'aggregate.json':'86ad2a1f26f2cab0f8a1421184ade58358579174b722cf8bdc83dca3e395e626'}
ARMS=('raw','full32','gate32','full128','gate128')
BUCKETS=('arg_bits','other_bits')

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def check(path,partial=False,repos=False):
    assert sys.flags.isolated and sys.dont_write_bytecode and not sys.flags.optimize
    data=json.loads(path.read_bytes()); assert data['source_sha256']==sha(ROOT/'run.py')
    assert {k:sha(BASE/k) for k in PINS}==PINS==data['parent_sha256']
    subprocess.run(['timeout','60','taskset','-c','25',sys.executable,'-IB',str(BASE/'check.py')],stdout=subprocess.DEVNULL,check=True)
    prior=json.loads((BASE/'aggregate.json').read_bytes())['seeds']
    exits=data['worker_exit']; assert set(exits)==set(prior) and all(type(v) is int for v in exits.values())
    done={s for s,v in exits.items() if v==0}; assert done==set(data['seeds']) and (partial or done==set(prior))
    common={}
    for seed in sorted(done):
        a=data['seeds'][seed]; old=prior[seed]
        for k in ('seed','cpu','steps','train_positions','fit_windows','order_sha256','arg_targets','arg_bytes','other_targets'): assert a[k]==old[k]
        keys=a['repos']; assert keys==sorted(set(keys)) and len(keys)==14 and common.setdefault('repos',keys)==keys
        assert (sum(a['arg_bytes']),sum(a['arg_targets']),sum(a['other_targets']))==(3924,1562,12746)
        assert set(a['gates'])==set(a['budgets'])==set(a['probes'])=={'32','128'}
        for k in ('32','128'):
            b=a['budgets'][k]; assert b==old['budgets'][k]
            gate=a['gates'][k]; assert gate==common.setdefault(k,gate)
            assert a['probes'][k]==dict(prefixes=19,future_substitution=True,eos_suffix=True,stateless_repeat=True)
            p,c=gate['p'],gate['c']; assert p==b['arg_targets']/b['lex_targets'] and 0<c<1 and 0<gate['seen']<=gate['vocab']
            print(f"{seed} fit {k}: p={p:.8f} c={c:.8f} unseen scale={p/c:.8f} seen IDs={gate['seen']}/{gate['vocab']}")
            for label,n in [('fit_valid',b['lex_targets']),('check_arg',1562),('check_other',12746)]:
                v=gate[label]; qs=v['quantiles']; assert v['count']==n and 0<=v['unseen']<=n
                assert len(qs)==5 and qs==sorted(qs) and 0<qs[0]<=v['mean']<=qs[-1]<1/c+1e-6
                if label=='fit_valid': assert abs(v['mean']-1)<1e-7 and v['unseen']==0
                print('  scale',label,'count',n,'unseen',v['unseen'],'mean',f"{v['mean']:.6f}",'min/p10/p50/p90/max',*(f'{q:.6f}' for q in qs))
        losses=a['losses']; assert set(losses)==set(ARMS)
        for arm,ref in [('raw','raw'),('full32','32'),('full128','128')]: assert losses[arm]==old['losses'][ref]
        for arm in ARMS:
            assert set(losses[arm])==set(BUCKETS)
            for bucket in BUCKETS:
                bits=losses[arm][bucket]; assert len(bits)==14 and all(math.isfinite(v) and v>0 for v in bits)
        for bucket,den in zip(BUCKETS,(3924,12746)):
            print(seed,bucket,'pooled rates',*(f'{arm}={sum(losses[arm][bucket])/den:.8f}' for arm in ARMS))
            for left,right in [('raw','full32'),('raw','gate32'),('full32','gate32'),('raw','full128'),('raw','gate128'),('full128','gate128'),('gate32','gate128')]:
                ds=[q-p for p,q in zip(losses[left][bucket],losses[right][bucket])]
                print(seed,bucket,right,'minus',left,'delta',f'{sum(ds)/den:+.8f}','wins',sum(d<0 for d in ds),'ties',ds.count(0.))
        if repos:
            print('repo | arg bytes | arg targets | other targets | arg bits by arm | other bits by arm; order:',*ARMS)
            for i,key in enumerate(keys):
                print(key,a['arg_bytes'][i],a['arg_targets'][i],a['other_targets'][i],*(' '.join(f'{losses[arm][bucket][i]:.6f}' for arm in ARMS) for bucket in BUCKETS),sep=' | ')
    print(f"{'COMPLETE' if done==set(prior) else 'PARTIAL'}; exits={exits}; {len(done)*3*2*14} exact reference repository bit sums; gated-map probes passed for {len(done)*2} fits")

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('aggregate',nargs='?',type=Path,default=ROOT/'aggregate.json'); parser.add_argument('--partial',action='store_true'); parser.add_argument('--repos',action='store_true'); args=parser.parse_args(); check(args.aggregate,args.partial,args.repos)
