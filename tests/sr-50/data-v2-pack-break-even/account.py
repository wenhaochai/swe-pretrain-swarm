"""Exact symmetric count accounting on published aggregates. Not a causal decomposition."""
import hashlib,json,sys
from fractions import Fraction as F
from pathlib import Path
root=Path(__file__).resolve().parent.parent
arms=('native','two');report={}
for rank,slug,pin in [(2,'demand','d1c995214bcd86d1dd4de4f360b9bc3e24941503bc881343ed59607fb00fc30b'),(5,'rank5','f1097affab2d49f282906f367b37ded4c696e58e402e8d976f9ccb061f6617fe')]:
    raw=(root/f'data-v2-two-pack-{slug}'/'checked.json').read_bytes();assert hashlib.sha256(raw).hexdigest()==pin;r=json.loads(raw);result={}
    for role,idx in [('all',(6,7)),('synth',(6,)),('copy',(7,))]:
        summaries=[]
        for arm in arms:
            rows=[v for v in r['rows'] if v['arm']==arm];assert len(rows)==2;h=sum(v['hits'] for v in rows);m=2*r['requests']-h
            e=sum(v['extra'][i] for v in rows for i in idx);t=sum(v['combined'][i] for v in rows for i in idx);p=t-e;assert min(h,m)>0 and p>=0
            summaries.append((h,m,F(e,h),F(p,m),e,t))
        (h0,m0,e0,p0,x0,t0),(h1,m1,e1,p1,x1,t1)=summaries;assert h0+m0==h1+m1
        dense=(h1+h0)*(e1-e0)/2;fallback=(m1+m0)*(p1-p0)/2;mix=(h1-h0)*(e1+e0-p1-p0)/2;assert dense+fallback+mix==t1-t0
        dm=m1-m0;root_density=F(x0-x1,dm) if dm else None
        if dm:assert x1-x0+dm*root_density==0
        result[role]=dict(delta=t1-t0,extra_density=float(dense),fallback_density=float(fallback),hit_shift=float(mix),extra_total_delta=x1-x0,additional_misses=dm,common_fallback_break_even=float(root_density) if dm else None,observed_fallback_per_miss=[float(p0),float(p1)])
    report[rank]=result;print(rank,result['all'],flush=True)
with Path(sys.argv[1]).open('x') as f:json.dump(report,f,indent=2);f.write('\n')
