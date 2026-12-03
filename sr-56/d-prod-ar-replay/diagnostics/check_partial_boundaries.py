"""Check coverage and finite measurements; report discrepancies without dropping failed cases."""
import json
import math
from pathlib import Path
import sys


def check(tile,cta):
    results={}
    for name,path,mid,depth,seed in [('tile',tile,8,1,67139),('cta',cta,128,4,90217)]:
        rows=list(map(json.loads,Path(path).read_text().splitlines())); results[name]=rows
        assert [r['n'] for r in rows]==[mid-1,mid,mid+1]
        for r in rows:
            n=r['n']; d=r['d']; assert (d,r['depth'],r['seed'],r['pool'],r['scale'])==(1024,depth,seed,mid+1,1.)
            counts=dict(rstd=n,prob=n*(depth+1),out=n*d,partial=n*d,query=d,**{f'history{i}':n*d for i in range(depth)})
            assert r['ordered'].keys()==counts.keys()
            for key,x in r['ordered'].items():
                assert x['count']==counts[key] and 0<=x['changed']<=x['count']
                assert all(math.isfinite(x[k]) and x[k]>=0 for k in ('max_abs','rel_l2'))
                assert (x['changed']==0)==(x['max_abs']==0)
    return results


if __name__=='__main__': print(json.dumps(check(*sys.argv[1:]),indent=1))
