"""Read-only audit. No path here submits, polls, cancels, or writes a judge result."""
import argparse
import json
import math
from pathlib import Path

RUN = '20261202-234259-7981ed44'  # anchored by sr-50 job 1's archive at /426
ARMS = {'control': '696c7d609f1d8292a704d2a80a4a42bbc610d6f3d4940016bac22b8d35bf1498',
        'bytejoin': '06ef7da39856eab3229b9c35bed160d2aabd9509f519913d507410628ec49bdb'}

def require(ok, reason):
    if not ok: raise ValueError(reason)

def validate(arm, receipt, status, rows):
    job=receipt.get('job'); sha=ARMS[arm]
    require(receipt.get('kind')=='call' and type(job) is int and job>3,'not an accepted v2 job receipt')
    require(status.get('kind')=='status' and status.get('job')==job and status.get('state')=='completed','missing matching completed status')
    d=status.get('returned') or {}; require(d.get('submission_sha256')==sha,'wrong direct archive')
    hit=[r for r in rows if r.get('agent')=='sr-50' and r.get('kind')=='auto_train' and (s:=r.get('source') or {}).get('run')==RUN and s.get('job')==job and s.get('grant')=='train']
    require(len(hit)==1,'expected exactly one scoped index row'); r=hit[0]; n=r['numbers']; require(r['source'].get('digest')=='sha256:'+sha and [f.get('sha256') for f in r['files']]==[sha],'wrong indexed archive')
    for x in (d,n):
        for k in ('ok','budget_declared','roundtrip_check','causal_check'): require(x.get(k) is True,k)
        for k in ('over_budget','killed'): require(x.get(k) is False,k)
        require('error' in x and x['error'] is None and x.get('mode')=='speedrun' and x.get('budget_seconds')==900,'budget/mode/error')
        for k in ('dev_bpb_tool_args','total_seconds','train_wall_seconds','score_seconds'):
            require(type(x.get(k)) in (int,float) and math.isfinite(x[k]) and x[k]>=0 and d[k]==n[k],k)
        require(0<x['total_seconds']<=900 and min(x['train_wall_seconds'],x['score_seconds'])>0,'invalid measured duration')
    for k,expected in [('test_time_adaptation',False),('offsets_check',True),('stateless_check',True)]:
        require(n.get(k) is expected and (k not in d or d[k] is expected),k)
    require(type(n.get('steps')) is int and n['steps']>0,'steps'); require(isinstance(d.get('seeds'),dict) and len(d['seeds'])==1,'single judge seed')
    seed,detail=next(iter(d['seeds'].items())); require(isinstance(detail,dict) and type(detail.get('seed')) is int and str(detail['seed'])==seed,'seed identity')
    require(detail.get('dev_access')==[] and detail.get('exit_code')==0,'dev access or exit code')
    for k in ('dev_bpb_tool_args','total_seconds','train_wall_seconds','score_seconds','steps','offsets_check','stateless_check','roundtrip_check','causal_check','test_time_adaptation','killed','over_budget'):
        require(detail.get(k)==n[k], 'seed detail: '+k)
    return dict(arm=arm,job=job,index=r['id'],seed=seed,**{k:n[k] for k in ('dev_bpb_tool_args','total_seconds','steps','train_wall_seconds','score_seconds')})

def compare(control,treatment):
    require(control['arm']=='control' and treatment['arm']=='bytejoin' and treatment['job']>control['job'] and treatment['seed']==control['seed'],'unmatched arms, job order or seed')
    return {k:treatment[k]-control[k] for k in ('dev_bpb_tool_args','total_seconds','steps')}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('index',type=Path);p.add_argument('control',nargs=2,type=Path,metavar='CONTROL_FILE',help='control receipt followed by direct status');p.add_argument('--bytejoin',nargs=2,type=Path,metavar=('RECEIPT','STATUS'));a=p.parse_args();rows=[json.loads(l) for l in a.index.read_bytes().splitlines()];report={}
    for arm in ARMS:
        paths=getattr(a,arm)
        if paths:report[arm]=validate(arm,*(json.loads(path.read_bytes()) for path in paths),rows)
    if a.bytejoin:report['bytejoin_minus_control']=compare(report['control'],report['bytejoin'])
    print(json.dumps(report,indent=2))
