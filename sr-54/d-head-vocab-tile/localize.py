"""Localize any long-N discrepancies; vary output tile width on identical inputs."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_tiles import head,torch


def main(path):
    rows=[]
    for seed in (55,54):
        n,v,d=32768,513,512
        torch.manual_seed(seed)
        g=torch.randn(n,v,dtype=torch.bfloat16); h=torch.randn(n,d,dtype=torch.bfloat16)
        out=torch.empty(v,d)
        head(g,h,out,None); ref=out.clone()
        for width in (None,128,129,257,512):
            head(g,h,out,width)
            assert torch.isfinite(out).all()
            mask=out!=ref
            idx=mask.nonzero()
            first=[dict(row=r,col=c,stock=ref[r,c].item(),actual=out[r,c].item()) for r,c in idx[:4].tolist()]
            row=dict(seed=seed,tile=width,unequal=idx.size(0),max_abs=(out-ref).abs().max().item(),first=first)
            if width is None: assert not row['unequal']
            rows.append(row); print(row,flush=True)
    with path.open('x') as f: json.dump(rows,f,indent=1)


if __name__=='__main__':
    if not __debug__: raise RuntimeError('assertions required')
    main(Path(sys.argv[1]))
