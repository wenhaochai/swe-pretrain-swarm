"""Account for rank-zero elapsed intervals, keeping inter-step gaps arm-neutral."""
import argparse
import json
import math
from pathlib import Path
import statistics
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'d-packed-mlp-abba'))
from analyze_pairs import analyze


def need(ok,what):
    if not ok: raise ValueError(what)


def load(root):
    def read(name): return json.loads((root/name).read_text())
    def lines(name): return [json.loads(x) for x in (root/name).read_text().splitlines()]
    return lines('clock.jsonl'),lines('train_log.jsonl'),read('summary.json'),read('config.json')['args']


def account(clock,trace,summary,args):
    need(clock and clock[0].get('event')=='init','missing clock init')
    records=clock[1:]
    if records and records[-1].get('event')=='end':
        end=records[-1];records=records[:-1]
        need(records and end['steps']==len(records) and end['total']==records[-1]['total'],'invalid end record')
    need(records and len(records)==len(trace)==summary['steps'],'unequal step counts')
    need(clock[0]['world_size']==summary['world_size'],'world size disagrees')
    need(args['ar_ab']==1,'only ar_ab=1 supported')
    warm=4*args['warmup_cycles']
    gaps=[];prev_total=0;prev_end=0
    for i,(c,r) in enumerate(zip(records,trace,strict=True)):
        need(c.get('step')==r['step']==i+1,'step mismatch')
        start,dt,total=c['t0'],c['dt'],c['total']
        need(all(math.isfinite(x) and x>=0 for x in (start,dt,total,r['clock_s'])),'invalid clock')
        need(math.isfinite(r['rank_max_step_s']) and r['rank_max_step_s']>0,'invalid rank-max time')
        need(abs(total-r['clock_s'])<=0.501e-6 and abs(total-prev_total-dt)<=1.501e-6,'clock totals disagree')
        if i:
            gap=start-prev_end
            need(gap>=-1.501e-6,'overlapping updates')
            gaps.append(gap)
        prev_total,prev_end=total,start+dt
        if not summary['gate_passed']:
            need((r['phase'],r['arm'])==('stock_only','A'),'failed gate produced candidate timing')
        else:
            phase='warmup' if i<warm else 'measure'
            j=i if i<warm else i-warm
            order='ABBA' if j//4%2==0 else 'BAAB'
            need((r['phase'],r['arm'])==(phase,order[j%4]),'unexpected phase or arm')
    need(abs(summary['train_seconds']-prev_total)<=0.501e-6,'summary total disagrees')
    paired=analyze(trace)
    need(summary['complete_cycles']==paired.get('complete_cycles',0) and
         summary['discarded_tail_steps']==paired.get('excluded_tail_steps',0),'summary cycles disagree')
    median=paired.get('median_cycle_A_over_B'); saved=summary['median_speedup']
    need((median is None and saved is None) or (median is not None and saved is not None and math.isclose(median,saved,rel_tol=1e-12)),'summary ratio disagrees')
    span=prev_end-records[0]['t0']; active=sum(c['dt'] for c in records)
    need(abs(span-active-sum(gaps))<1e-7*len(records),'rank-zero budget does not reconcile')
    return dict(steps=len(trace),world=summary['world_size'],pre_first_start_s=records[0]['t0'],
                rank0_loop_span_s=span,rank0_clocked_s=active,rank0_interstep_s=sum(gaps),
                interstep_fraction=sum(gaps)/span if span else None,median_interstep_s=statistics.median(gaps) if gaps else None,
                init_to_last_stop_s=prev_end,post_last_stop_s=None,rankmax_comparison=paired)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('root',type=Path)
    args=p.parse_args(); print(json.dumps(account(*load(args.root)),indent=1,allow_nan=False))
