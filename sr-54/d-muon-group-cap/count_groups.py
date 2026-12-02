"""Count exact stacked matrix batch sizes and algorithmic matrix products, not device launches."""
from collections import Counter
import json
from pathlib import Path
import sys

import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import check_cap as c


def inventory():
    with torch.device('meta'):
        m=c.check.M.Inkling2Mini(c.check.PRODUCTION)
        opt=c.check.train.MuonH(m)
    groups=opt.groups
    result=[]
    for cap in (None,8,4):
        opt.groups=groups
        if cap: c.cap_groups(opt,cap)
        signature=Counter()
        macs=0
        for idx in opt.groups.values():
            n,k=sorted(opt.muon[idx[0]].shape)
            batch=len(idx)
            signature[n,k,batch]+=1
            # Per iteration: X @ X.T; A @ A; B @ X.
            macs+=5*batch*(2*n*n*k+n**3)
        result.append(dict(cap=cap,group_calls=len(opt.groups),matrix_products=15*len(opt.groups),
                           scalar_macs=macs,batches=[dict(n=n,k=k,batch=b,count=count)
                            for (n,k,b),count in sorted(signature.items())]))
    assert len({r['scalar_macs'] for r in result})==1
    return result


if __name__=='__main__':
    if not __debug__: raise RuntimeError('requires assertions enabled')
    rows=inventory()
    with Path(sys.argv[1]).open('x') as f: json.dump(rows,f,indent=1)
    for r in rows: print(r['cap'],r['group_calls'],r['matrix_products'],r['scalar_macs'])
