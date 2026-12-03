"""Check that adding the unit-mean arm replayed all four old arms exactly."""
from pathlib import Path
import json,sys,math
root=Path(__file__).resolve().parent; load=lambda p:json.loads((root/p).read_bytes()); assert not sys.flags.optimize
for panel,src,unit in [('six','result.json','unit6.json'),('twelve','transfer.json','unit12.json')]:
    a,b=load(src),load(unit)
    if panel=='six':
        den=a['repos']; pairs=[(seed,k,old,b['models'][seed][k]) for seed,scores in a['models'].items() for k,old in scores.items()]; assert a.keys()==b.keys() and len(den)==6
    else:
        den={v['repo']:v['den'] for v in a['repos']}; pairs=[(seed,old['repo'],s,new['scores'][seed]) for old,new in zip(a['repos'],b['repos'],strict=True) for seed,s in old['scores'].items()]; assert len(den)==12
    pooled={}; norm=[sum(v[k] for v in den.values()) for k in ('arg_bytes','nonarg_tokens')]
    for seed,k,old,new in pairs:
        assert set(new)==set(old)|{'unit_mean'} and all(new[arm]==v for arm,v in old.items()); v=new['unit_mean']; assert len(v)==2 and all(math.isfinite(x) and x>0 for x in v)
        for control in ('raw','full','token'):
            pooled.setdefault((seed,control),[]).append([v[i]-old[control][i] for i in (0,1)])
    for (seed,control),ds in pooled.items():
        assert len(ds)==len(den); a,n=zip(*ds); print(panel,seed,'unit minus',control,round(sum(a)/norm[0],6),round(sum(n)/norm[1],6),'wins',sum(x<0 for x in a),sum(x<0 for x in n),'total bits',round(sum(a)+sum(n),2))
