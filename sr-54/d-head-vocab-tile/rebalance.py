"""Test whether rebalancing the last two tiles repairs the observed synthetic singleton failure."""
import json
from pathlib import Path
import sys
import torch


def ranges(v,tile):
    if tile<3: raise ValueError('tile must be at least three')
    bounds=list(range(0,v,tile))+[v]
    if len(bounds)>=3 and bounds[-1]-bounds[-2]==1:
        bounds[-2]-=1
    return list(zip(bounds[:-1],bounds[1:],strict=True))


def main(path):
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    for v in range(2,200):
        for tile in range(3,65):
            spans=ranges(v,tile)
            assert [j for a,b in spans for j in range(a,b)]==list(range(v))
            assert all(2<=b-a<=tile for a,b in spans)
    n,d=32768,512
    rows=[]
    for seed,v in [(55,513),(54,513),(56,257),(57,385)]:
        torch.manual_seed(seed)
        g=torch.randn(n,v,dtype=torch.bfloat16); h=torch.randn(n,d,dtype=torch.bfloat16)
        ref=g.T @ h
        for mode in ('regular','rebalance'):
            spans=ranges(v,128) if mode=='rebalance' else [(j,min(j+128,v)) for j in range(0,v,128)]
            out=torch.empty_like(ref)
            for a,b in spans: out[a:b].copy_(g[:,a:b].T @ h)
            assert torch.isfinite(out).all()
            idx=(out!=ref).nonzero()
            rows.append(dict(seed=seed,V=v,widths=[b-a for a,b in spans],mode=mode,
                             unequal=idx.size(0),first=idx[:3].tolist()))
            print(rows[-1],flush=True)
    with path.open('x') as f: json.dump(dict(torch=str(torch.__version__),N=n,D=d,rows=rows),f,indent=1)


if __name__=='__main__':
    if not __debug__: raise RuntimeError('requires assertions enabled')
    main(Path(sys.argv[1]))
