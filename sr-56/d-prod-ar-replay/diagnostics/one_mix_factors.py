"""Cross saved row scales and mix probabilities, holding the alternate VJP fixed.
Actual interpreter outputs must be reconstructed exactly on every call before crossing.
Diagnostic only: does not define a production backward for the hybrid forward.
"""
import json
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from one_mix_swap import m,f,Route
import inkling_attnres as stock


class Capture:
    def save_for_backward(self,*xs): self.saved=xs


def run(mode):
    assert mode in ('stock-rstd','stock-prob')
    alt=f.ar.block_attn_res; counts=dict(calls=0,rstd_diff=0,prob_diff=0,forward_diff=0)
    def crossed(bs,p,q,eps):
        assert q.ndim==1
        with f.torch.no_grad():
            s=Capture(); a=Capture(); nb=len(bs)
            sy=stock._BlockAttnRes.forward(s,q,p,eps,*bs)[0]
            ay=f.ar._BlockAttnRes1Fn.forward(a,p,q,None,eps,f.torch.float32,*bs)
            sr,sp=s.saved[2:4]; ar,ap=a.saved[3:5]; sp=sp[:,:nb+1]
            def compose(r,prob):
                y=(p.float()*r[:,None])*prob[:,nb,None]
                for j,b in enumerate(bs): y=y+b.float()*prob[:,j,None]
                return y
            assert f.torch.equal(compose(sr,sp),sy) and f.torch.equal(compose(ar,ap),ay)
            counts['calls']+=1; counts['rstd_diff']+=int(not f.torch.equal(sr,ar)); counts['prob_diff']+=int(not f.torch.equal(sp,ap)); counts['forward_diff']+=int(not f.torch.equal(sy,ay))
            y=compose(sr,ap) if mode=='stock-rstd' else compose(ar,sp)
        return Route.apply(y,alt(bs,p,q,eps))
    with patch.object(f.ar,'block_attn_res',crossed): row=m.measure('one-only')
    assert counts['calls']==99
    return dict(row,treatment=mode,sites=counts)


if __name__=='__main__': print('[one-factors] '+json.dumps(run(sys.argv[1])),flush=True)
