"""Single-seed speedrun receipt validator. No network, training, or dispatch."""
import json
import math
from pathlib import Path
import re
import sys


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(obj, key):
    v = obj[key]
    require(type(v) in (int,float) and math.isfinite(v) and v >= 0, key)
    return v


def scorecard(receipt, job, sha):
    require(type(job) is int and job >= 0 and re.fullmatch(r'[0-9a-f]{64}', sha), 'expected identity')
    require(receipt['kind']=='status' and receipt['state']=='completed' and type(receipt['job']) is int and receipt['job']==job, 'receipt identity/state')
    r=receipt['returned']; require(r['submission_sha256']==sha and r['mode']=='speedrun' and set(r['seeds'])=={'0'},'submission/mode/seeds')
    s=r['seeds']['0']; require(type(s['seed']) is int and s['seed']==0 and type(s['exit_code']) is int and s['exit_code']==0, 'seed/exit')
    require(r['ok'] is True and r['error'] is None and all(o[k] is False for o in (r,s) for k in ('killed','over_budget')), 'run health')
    for k in ('roundtrip_check','offsets_check','causal_check','stateless_check'):
        require(s[k] is True and (k not in r or r[k] is True), k)
    require(s['dev_access']==[] and s['test_time_adaptation'] is False,'dev access or adaptation')
    metrics={}
    for k in ('dev_bpb_tool_args','dev_bpb','dev_bpb_reply','dev_bpb_tool_call','total_seconds','train_wall_seconds','score_seconds'):
        v=number(r,k); require(v==number(s,k), 'seed/aggregate '+k); metrics[k]=v
    require(type(s['steps']) is int and s['steps']>0 and number(r,'target')==.100,'steps/target')
    require(r['reached'] is (metrics['dev_bpb_tool_args']<=r['target']), 'target flag')
    require(0<metrics['total_seconds']<=number(r,'budget_seconds'),'judged time')
    return dict(job=job,submission_sha256=sha,seed=0,steps=s['steps'],reached=r['reached'],**metrics)


if __name__=='__main__':
    print(json.dumps(scorecard(json.loads(Path(sys.argv[1]).read_bytes()),int(sys.argv[2]),sys.argv[3]),indent=2))
