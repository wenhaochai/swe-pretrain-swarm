"""Leave one transfer repo out at a time; report sensitivity, not a confidence interval."""
import json
from pathlib import Path
root=Path(__file__).resolve().parent
for seed in (46211,46212):
    data={arm:json.loads((root/f'{seed}-{arm}.json').read_bytes()) for arm in ('unit','scaled','absent')}
    for left,right in [('unit','scaled'),('scaled','absent'),('unit','absent')]:
        a,b=(data[k] for k in (left,right)); assert a['seconds']>0 and b['seconds']>0 and a['transfer_repo_digest']==b['transfer_repo_digest']; ns=a['transfer_bytes']; assert ns==b['transfer_bytes'] and len(ns)==32
        ds=[x-y for x,y in zip(a['runs']['256']['transfer']['arg_bits'],b['runs']['256']['transfer']['arg_bits'])]; n=sum(ns); d=sum(ds)
        pooled=d/n; deleted=[(d-v)/(n-m) for m,v in zip(ns,ds)]; equal=sum(v/m for v,m in zip(ds,ns))/len(ns)
        print(seed,left,'minus',right,'pooled/equal-repo',round(pooled,7),round(equal,7),'leave-one-out range',round(min(deleted),7),round(max(deleted),7),'sign reversals',sum(x*pooled<0 for x in deleted),'of',len(deleted))
