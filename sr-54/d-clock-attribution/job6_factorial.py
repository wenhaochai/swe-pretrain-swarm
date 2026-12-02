"""Job 6 only: validate native marginal times, then compare complete mirrored cycles."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean,median

ARMS=('d4_base','d4_sconv','d4_ce','d4_both')
CYCLE=ARMS+ARMS[::-1]


def need(ok,msg):
    if not ok: raise ValueError(msg)


def analyze(clock,args,summary,native,log):
    block=args['ar_ab'];need(type(block) is int and block>=1,'invalid arm block length')
    need(clock and clock[0].get('event')=='init','missing clock init')
    steps=clock[1:]
    if steps and steps[-1].get('event')=='end':
        end=steps[-1];steps=steps[:-1]
        need(steps and end['steps']==len(steps) and end['total']==steps[-1]['total'],'invalid clock end')
    n=len(steps);need(0<n==summary['steps'],'step count mismatch')
    times=[];totals=[];labels=[];prev=0
    for i,r in enumerate(steps):
        dt=r['dt']; total=r['total']
        need(r.get('step')==i+1 and math.isfinite(dt) and dt>0 and math.isfinite(total),'invalid clock step')
        need(abs(total-prev-dt)<=1.501e-6,'clock accumulation mismatch')
        prev=total;times.append(dt);totals.append(total);labels.append(CYCLE[i//block%8])
    need(abs(prev-summary['train_seconds'])<=.501e-6,'summary total mismatch')
    interval=args['log_every'];need(interval>=1,'invalid log interval')
    want=[s for s in range(1,n+1) if s<=4 or s%interval==0]
    need([r['step'] for r in log]==want,'sparse log step mismatch')
    last=0
    for r in log:
        s=r['step'];need(r['arm']==labels[s-1] and abs(r['clock_s']-totals[s-1])<=.501e-6,'sparse log arm or clock mismatch')
        seconds=(totals[s-1]-(totals[last-1] if last else 0))/(s-last)
        need(abs(r['step_s']-seconds)<=1.001e-6,'sparse log interval mean mismatch');last=s
    cycle=8*block;skip=0 if args['max_steps'] else min(cycle,n)
    buckets={a:[times[i] for i in range(skip,n) if labels[i]==a] for a in ARMS}
    need(set(native)=={a for a,g in buckets.items() if g},'native arms disagree')
    for a,(count,med,avg) in native.items():
        v=buckets[a];need(count==len(v) and abs(med-median(v))<=.501e-6 and abs(avg-mean(v))<=.501e-6,'native marginal mismatch')
    contrasts=[]
    for start in range(skip,n-cycle+1,cycle):
        base,sc,ce,both=(mean(times[i] for i in range(start,start+cycle) if labels[i]==a) for a in ARMS)
        contrasts.append(dict(first_step=start+1,last_step=start+cycle,sconv_without_ce=base/sc,
                              sconv_with_ce=ce/both,ce_without_sconv=base/ce,ce_with_sconv=sc/both,
                              combined=base/both,interaction=(base/both)/((base/sc)*(base/ce))))
    medians={k:median(r[k] for r in contrasts) for k in contrasts[0] if k not in ('first_step','last_step')} if contrasts else None
    return dict(scope='rank-zero clock intervals, not rank maxima or time-to-quality',steps=n,
                warmup_excluded=skip,tail_excluded=(n-skip)%cycle,complete_cycles=len(contrasts),
                native_counts={a:len(v) for a,v in buckets.items()},median_within_cycle=medians,cycles=contrasts)


def load(root):
    def read(name): return json.loads((root/name).read_text())
    def lines(name): return [json.loads(l) for l in (root/name).read_text().splitlines()]
    return lines('clock.jsonl'),read('config.json')['args'],read('summary.json'),read('abba.json')['abba'],lines('train_log.jsonl')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    print(json.dumps(analyze(*load(p.parse_args().root)),indent=1,allow_nan=False))
