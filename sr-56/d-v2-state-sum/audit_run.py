"""Read one v2 stdout + collector record; optionally compare a second matched arm."""
import hashlib
import json
import math
from pathlib import Path
import re
import sys

HERE=Path(__file__).resolve().parent
SHAPES=[(16,16384),(8,32768),(8,32768)]
PF='[preflight] Inkling2Mini '
MARK='[v2-state-sum] '


def need(ok,why):
    if not ok:raise ValueError(why)


def manifest(stock):
    result={}
    for p in (HERE/'job').iterdir():
        if not p.is_file():continue
        data=p.read_bytes()
        if stock and p.name=='inkling_attnres_v2.py':
            flag=b'\nBATCH_STATE_SUM = True\n';need(data.count(flag)==1,'ambiguous switch');data=data.replace(flag,b'\nBATCH_STATE_SUM = False\n')
        result[p.name]=hashlib.sha256(data).hexdigest()
    need(len(result)==15,'unexpected source tree');return result


def positive(x):return type(x) in (int,float) and math.isfinite(x) and x>0


def wall_parts(n):
    total,train,score=(n[k] for k in ('total_seconds','train_wall_seconds','score_seconds'))
    need(all(positive(v) for v in (total,train,score)), 'invalid official wall interval')
    gap=total-train-score
    need(gap>=-1e-6, 'official subintervals exceed total')
    return dict(train_wall_s=train,score_wall_s=score,train_score_gap_s=gap,score_fraction=score/total)


def audit(text,record):
    arms=[s for s in (False,True) if manifest(s)==record['files_sha256']];need(len(arms)==1,'not a staged v2 payload');stock=arms[0]
    n=record['numbers'];need(all(n.get(k) is True for k in ('ok','roundtrip_check','causal_check','offsets_check','stateless_check')) and n.get('test_time_adaptation') is False,'official scorer checks')
    need(all(positive(n[k]) for k in ('total_seconds','dev_bpb_tool_args')),'invalid official result')
    lines=text.splitlines();pf=[i for i,l in enumerate(lines) if PF in l];foot=[i for i,l in enumerate(lines) if MARK in l];need(len(pf)==len(foot)==1 and pf[0]<foot[0],'missing, repeated or reordered evidence')
    m=re.fullmatch(r'D=1024 L=12\(x1\) N_loc=32768 peak_hbm=([0-9]+\.[0-9]+)GiB ckpt=([01]) split_ckpt=([01]) dt=([0-9]+\.[0-9]+)s',lines[pf[0]].split(PF,1)[1].strip());need(m is not None,'preflight signature');peak,c,s,dt=m.groups();need(positive(float(peak)) and positive(float(dt)),'invalid preflight')
    policy='off' if c=='0' else ('split' if s=='1' else 'standard');f=json.loads(lines[foot[0]].split(MARK,1)[1]);op=f['operator'];need(f['world']==8 and 'H100' in f['device'] and op['equal'] is True and op['checked_per_rank']==362496 and op['sum_elements_per_rank']==22503424,'native operator or hardware gate')
    need(len(f['stages'])==1 and len(f['stages'][0])==3,'not the expected single-member schedule');rows=f['stages'][0];prev=0
    for i,(r,shape) in enumerate(zip(rows,SHAPES,strict=True),1):
        steps,sec,end,rate=(r[k] for k in ('steps','step_s','end_s','tokens_per_s'));need((r['B'],r['T'])==shape and r['stage']==i,'stage order or geometry');need(type(steps) is int and steps>0 and type(rate) is int and rate>0 and positive(sec) and positive(end) and end>prev,'stage timing values')
        # Intersect intervals for the same unrounded stage duration: cumulative time,
        # mean time/step and rounded throughput must all agree.
        tokens=steps*math.prod(shape);lo=max(end-prev-.0100001,steps*(sec-.0000050001),tokens/(rate+.500001));hi=min(end-prev+.0100001,steps*(sec+.0000050001),tokens/(rate-.500001));need(lo<=hi,'inconsistent stage arithmetic');prev=end
    need(sum(r['steps'] for r in rows)==n['steps'],'official step count');return dict(id=record['id'],arm='stock' if stock else 'batch',policy=policy,ckpt=int(c),split_ckpt=int(s),peak_preflight_gib=float(peak),device=f['device'],steps=n['steps'],official_seconds=n['total_seconds'],wall=wall_parts(n),argument_bpb=n['dev_bpb_tool_args'],stages=rows)


def compare(a,b):
    need({a['arm'],b['arm']}=={'stock','batch'} and a['device']==b['device'],'not matched devices or arms');stock,batch=(a,b) if a['arm']=='stock' else (b,a)
    same=stock['policy']==batch['policy'];delta={k:batch['wall'][k]-stock['wall'][k] for k in ('train_wall_s','score_wall_s','train_score_gap_s')};return dict(batch_minus_stock_seconds=dict(total=batch['official_seconds']-stock['official_seconds'],**delta),same_checkpoint_policy=same,observed_stock_over_batch=[s['step_s']/b['step_s'] for s,b in zip(stock['stages'],batch['stages'],strict=True)],interpretation='within-policy stage means' if same else 'different workloads; not an isolated reduction timing')


if __name__=='__main__':
    paths=sys.argv[1:];need(len(paths) in (2,4),'expected LOG RECORD [LOG RECORD]');arms=[audit(Path(l).read_text(),json.loads(Path(r).read_text())) for l,r in zip(paths[::2],paths[1::2],strict=True)];print(json.dumps(dict(runs=arms,comparison=compare(*arms) if len(arms)==2 else None),indent=2))
