"""Hold a failing dot fixed while changing only its surrounding real output rows and layout."""
import json
from fractions import Fraction
from pathlib import Path
import sys

import torch


def main(path):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(55)
    n,v,d=32768,513,512
    g=torch.randn(n,v,dtype=torch.bfloat16)
    h=torch.randn(n,d,dtype=torch.bfloat16)
    ref=g.T @ h
    col=115
    rows=[]
    for width in (1,2,3,4,8,16,32,128,256,513):
        view=g[:,-width:].T
        for layout,x in [('strided',view),('contiguous',view.contiguous())]:
            y=x @ h
            assert torch.isfinite(y).all() and y.dtype==ref.dtype
            rows.append(dict(width=width,layout=layout,strides=list(x.stride()),
                        subset_mismatches=(y!=ref[-width:]).sum().item(),
                        last_row_mismatches=(y[-1]!=ref[-1]).sum().item(),value=y[-1,col].item()))
    # Every finite BF16 input converts exactly to a Python float; rational arithmetic below is exact.
    exact=sum((Fraction(x)*Fraction(y) for x,y in zip(g[:,-1].tolist(),h[:,col].tolist(),strict=True)),Fraction())
    stock=Fraction(ref[-1,col].item()); single=Fraction(rows[0]['value'])
    assert stock!=single and rows[-2]['subset_mismatches']==0
    lo,hi=sorted((stock,single))
    neighbor=torch.nextafter(torch.tensor(float(lo),dtype=torch.bfloat16),torch.tensor(float('inf'),dtype=torch.bfloat16)).item()
    assert Fraction(neighbor)==hi
    midpoint=(lo+hi)/2
    data=dict(torch=str(torch.__version__),seed=55,N=n,V=v,D=d,row=v-1,col=col,rows=rows,
              exact_rational=str(exact),exact_decimal=float(exact),bf16_midpoint=float(midpoint),
              exact_minus_midpoint=str(exact-midpoint),closer=('stock' if abs(exact-stock)<abs(exact-single) else
              'singleton' if abs(exact-single)<abs(exact-stock) else 'tie'))
    print(json.dumps(data),flush=True)
    with path.open('x') as f: json.dump(data,f,indent=1)


if __name__=='__main__':
    if not __debug__: raise RuntimeError('requires assertions enabled')
    main(Path(sys.argv[1]))
