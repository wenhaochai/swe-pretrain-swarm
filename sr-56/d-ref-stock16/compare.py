"""Compare stage means in two raw trainer stdout logs against their official auto records."""
import json
import math
from pathlib import Path
import sys


DIGEST = {16:'d86086ae8b9e19957ef51a607abc3751b0e8c4c5873a3cc754118e597c476de6',
          4:'a04aa711fd58408c5d5288f1a49b1e178512d514bced76ca07a3c300cc68eef7'}
SHAPES = [(16,16384),(8,32768),(8,32768)]
MARK = '[ref-tiles-v1] '


def require(ok, message):
    if not ok: raise ValueError(message)


def num(x):
    return type(x) in (int,float) and math.isfinite(x)


def arm(text, record, tiles):
    lines=[s.split(MARK,1)[1] for s in text.splitlines() if MARK in s]
    require(len(lines)==1,'expected one complete footer in raw stdout')
    f=json.loads(lines[0]); n=record['numbers']
    require(record['source']['digest']=='sha256:'+DIGEST[tiles], 'wrong official payload digest')
    require(all(n[k] is True for k in ('ok','roundtrip_check','offsets_check','causal_check','stateless_check')), 'unsuccessful official run')
    require(f['tiles']==tiles and f['world']==8 and 'H100' in f['device'], 'wrong treatment or hardware')
    op=f['operator']; q=op['query_rel_l2']
    require(all(num(op[k]) and op[k]==0 for k in ('output_abs','state_grad_abs')) and num(q) and 0<=q<=1e-5, 'failed operator comparison')
    require(len(f['stages'])==1 and len(f['stages'][0])==3,'incomplete single-member schedule')
    rows=f['stages'][0]; start=0
    for i,(row,shape) in enumerate(zip(rows,SHAPES,strict=True),1):
        require(row['stage']==i and (row['B'],row['T'])==shape, 'wrong stage or shape')
        steps,sec,end,rate=(row[k] for k in ('steps','step_s','end_s','tokens_per_s'))
        require(type(steps) is int and steps>0 and num(sec) and sec>0 and num(end) and end>start and type(rate) is int and rate>0,'invalid stage timing')
        # Each end_s is rounded to .01 s; step_s is rounded to .00001 s.
        require(abs(end-start-steps*sec)<=.010001+steps*.000005001,'stage time inconsistent with elapsed time')
        bt=math.prod(shape); require(bt/(sec+.000005001)-.501<=rate<=bt/max(sec-.000005001,1e-12)+.501,'inconsistent tokens/s')
        start=end
    require(sum(r['steps'] for r in rows)==n['steps'],'footer/official step count mismatch')
    require(all(num(n[k]) and n[k]>0 for k in ('total_seconds','dev_bpb_tool_args')),'invalid official metric')
    return f


def compare(stock,short):
    require(stock['device']==short['device'],'device model mismatch')
    rows=[]
    for a,b in zip(stock['stages'][0],short['stages'][0],strict=True):
        rows.append(dict(stage=a['stage'],global_tokens=a['B']*a['T'],stock_steps=a['steps'],short_steps=b['steps'],
                         stock_ms=a['step_s']*1000,short_ms=b['step_s']*1000,stock_over_short=a['step_s']/b['step_s']))
    return rows


if __name__=='__main__':
    _,log16,auto16,log4,auto4=sys.argv
    def read(log,auto,t): return arm(Path(log).read_text(),json.loads(Path(auto).read_text()),t)
    print(json.dumps(compare(read(log16,auto16,16), read(log4,auto4,4)),indent=2))
