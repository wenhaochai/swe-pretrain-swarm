"""Exercise accounting on real smoke artifacts and injected inconsistencies."""
import copy
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from account import account,load


def main(roots,out):
    inputs=[load(p) for p in roots]; results=[account(*x) for x in inputs]
    assert [(r['steps'],r['rankmax_comparison']['status']) for r in results]==[(12,'timed'),(10,'timed'),(3,'stock_only')]
    assert results[1]['rankmax_comparison']['excluded_tail_steps']==2
    checks={}
    def reject(idx,edit,key):
        x=copy.deepcopy(inputs[idx]); edit(*x)
        try: account(*x)
        except ValueError as e: checks[key]=str(e)
        else: raise AssertionError(key)
    reject(0,lambda c,r,s,a:c[5].update(step=999),'step_number')
    reject(0,lambda c,r,s,a:r[2].update(clock_s=123),'cumulative_clock')
    reject(0,lambda c,r,s,a:c[4].update(t0=c[3]['t0']),'overlap')
    reject(0,lambda c,r,s,a:r[0].update(arm='B'),'arm_order')
    reject(0,lambda c,r,s,a:s.update(median_speedup=10),'ratio')
    reject(1,lambda c,r,s,a:s.update(discarded_tail_steps=0),'tail')
    reject(2,lambda c,r,s,a:r[0].update(arm='B'),'failed_gate')
    reject(0,lambda c,r,s,a:c.append(dict(event='end',steps=len(r),total=0)),'end')
    x=copy.deepcopy(inputs[0]); split=6; delay=3
    for c in x[0][split+1:]: c['t0']+=delay
    lag=account(*x)
    assert abs(lag['rank0_interstep_s']-results[0]['rank0_interstep_s']-delay)<1e-8
    assert lag['rankmax_comparison']==results[0]['rankmax_comparison']
    with out.open('x') as f: json.dump(dict(mixed=results[0],tail=results[1],fault=results[2],
            rejection_controls=checks,injected_gap_seconds=delay),f,indent=1,allow_nan=False)
    for r in results: print(r,flush=True)


if __name__=='__main__':
    if not __debug__ or len(sys.argv)!=5: raise SystemExit('test.py MIXED TAIL FAULT FRESH_JSON')
    main(list(map(Path,sys.argv[1:-1])),Path(sys.argv[-1]))
