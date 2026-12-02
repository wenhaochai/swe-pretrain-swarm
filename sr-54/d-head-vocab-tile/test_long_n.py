"""Production token reduction length with reduced V; detect hidden tile packing costs."""
import json
from pathlib import Path
import sys
import tempfile
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_tiles import head,profile_call,torch


def main(path):
    torch.manual_seed(55)
    n,v,d,tile=32768,513,512,128
    g=torch.randn(n,v,dtype=torch.bfloat16); h=torch.randn(n,d,dtype=torch.bfloat16)
    out=torch.empty(v,d); rows=[]
    with tempfile.TemporaryDirectory() as td:
        for k,width in enumerate((None,tile)):
            peak=profile_call(lambda:head(g,h,out,width),Path(td)/f'k{k}.json')
            if width is None: ref=out.clone()
            assert torch.isfinite(out).all()
            rows.append(dict(tile=width,unequal=(out!=ref).sum().item(),peak_bytes=peak))
    data=dict(N=n,V=v,D=d,arms=rows)
    print(data,flush=True)
    with path.open('x') as f: json.dump(data,f,indent=1)


if __name__=='__main__':
    if not __debug__: raise RuntimeError('assertions required')
    main(Path(sys.argv[1]))
