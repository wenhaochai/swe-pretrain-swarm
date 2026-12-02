"""Synthetic controls only: analytic factorial gains, drift, rounding and tail contamination."""
import copy
import json
import math
from pathlib import Path
from statistics import mean,median
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from job6_factorial import analyze


def fixture(n=53,max_steps=0,affine=False):
    seq=('d4_base','d4_base','d4_sconv','d4_sconv','d4_ce','d4_ce','d4_both','d4_both')
    seq=seq+seq[::-1]
    costs={'d4_base':4.,'d4_sconv':3.,'d4_ce':2.,'d4_both':1.}
    total=0;clock=[{'event':'init','world_size':8}];log=[];buckets={};pending=[]
    for i in range(n):
        a=seq[i%16]; dt=(1+i*.002345678 if affine else costs[a])
        if i>=48 and not affine: dt+=100  # unmatched tail should not enter the primary result
        total+=dt;pending.append(dt)
        clock.append(dict(step=i+1,dt=round(dt,6),total=round(total,6)))
        if i>=16 or max_steps:buckets.setdefault(a,[]).append(dt)
        if i<4 or (i+1)%10==0:
            log.append(dict(step=i+1,arm=a,clock_s=total,step_s=mean(pending)));pending=[]
    return clock,{'ar_ab':2,'max_steps':max_steps,'log_every':10},{'steps':n,'train_seconds':total},{a:[len(v),median(v),mean(v)] for a,v in buckets.items()},log


def main(path):
    x=fixture(); full=analyze(*x); m=full['median_within_cycle']
    assert (full['complete_cycles'],full['tail_excluded'],full['warmup_excluded'])==(2,5,16)
    for k,want in dict(sconv_without_ce=4/3,sconv_with_ce=2,ce_without_sconv=2,ce_with_sconv=3,combined=4,interaction=1.5).items():
        assert math.isclose(m[k],want,rel_tol=1e-12)
    raw_mean_ratio=x[3]['d4_base'][2]/x[3]['d4_both'][2]
    assert raw_mean_ratio!=m['combined']
    drift=analyze(*fixture(48,affine=True))
    assert all(abs(v-1)<1.1e-6 for v in drift['median_within_cycle'].values())
    early=analyze(*fixture(15));short=analyze(*fixture(5,5));assert early['warmup_excluded']==15 and short['warmup_excluded']==0
    assert early['median_within_cycle'] is short['median_within_cycle'] is None
    assert analyze(*fixture(16,16))['complete_cycles']==1
    errors={}
    for name,change in [('arm',lambda x:x[4][-1].update(arm='bad')),('interval_mean',lambda x:x[4][4].update(step_s=99)),
                        ('native_count',lambda x:x[3]['d4_ce'].__setitem__(0,100)),('native_median',lambda x:x[3]['d4_ce'].__setitem__(1,0)),
                        ('step',lambda x:x[0][7].update(step=100)),('clock_sum',lambda x:x[0][7].update(total=100))]:
        bad=copy.deepcopy(x);change(bad)
        try: analyze(*bad)
        except ValueError as e: errors[name]=str(e)
        else: raise AssertionError(name)
    report=dict(synthetic_only=True,known_contrasts=full,tail_polluted_native_mean_ratio=raw_mean_ratio,
                affine_null=drift,short_warmup=early,short_forced=short,errors=errors)
    with path.open('x') as f: json.dump(report,f,indent=1,allow_nan=False)
    print('PASS: factorial and interaction, affine drift, tail, short/max-step, six bad traces;',raw_mean_ratio,'vs',m['combined'])


if __name__=='__main__':
    if not __debug__: raise RuntimeError('assertions required')
    main(Path(sys.argv[1]))
