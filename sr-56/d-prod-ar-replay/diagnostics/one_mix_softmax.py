"""Cross actual interpreter exp outputs and post-exp normalization on the existing fit."""
import json
import sys
from pathlib import Path
from unittest.mock import patch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from one_mix_factors import m,f,Route,Capture,stock
import triton.runtime.interpreter as it


def capture(fn):
    events=[]; orig=it.InterpreterBuilder.create_exp
    def tap(builder,arg):
        out=orig(builder,arg); events.append(out.data.copy()); return out
    with patch.object(it.InterpreterBuilder,'create_exp',tap): y=fn()
    return y,events


def normal(e,width,kind):
    if kind=='stock':
        # Stock reduces the valid columns followed by zero padding in one tile.
        den=np.pad(e,((0,0),(0,width-e.shape[1]))).sum(axis=1,keepdims=True)
        return e/den
    # Alternate starts from the partial, adds histories in order, then multiplies by reciprocal.
    den=e[:,-1:].copy()
    for i in range(e.shape[1]-1): den+=e[:,i:i+1]
    return e*(np.float32(1.)/den)


def run(mode):
    assert mode in ('stock-exp','stock-normal'); alt=f.ar.block_attn_res
    stats=dict(calls=0,exp_diff=0,prob_diff=0)
    def crossed(bs,p,q,eps):
        with f.torch.no_grad():
            n,d=p.shape; k=len(bs)+1; s=Capture(); a=Capture()
            sy,st=capture(lambda:stock._BlockAttnRes.forward(s,q,p,eps,*bs)[0]); ay,at=capture(lambda:f.ar._BlockAttnRes1Fn.forward(a,p,q,None,eps,f.torch.float32,*bs))
            sr,sp=s.saved[2:4]; ar,ap=a.saved[3:5]; width=sp.shape[1]; sp=sp[:,:k]
            se=np.concatenate(st,axis=0)[:n,:k]; ae=np.asarray(at).reshape(n,k); ae=np.concatenate((ae[:,1:],ae[:,:1]),axis=1)
            assert f.torch.equal(sr,ar) and np.array_equal(normal(se,width,'stock'),sp.numpy()) and np.array_equal(normal(ae,width,'alt'),ap.numpy())
            prob=f.torch.from_numpy(normal(se,width,'alt') if mode=='stock-exp' else normal(ae,width,'stock'))
            def mix(pr):
                out=(p.float()*ar[:,None])*pr[:,-1:]
                for j,b in enumerate(bs): out+=b.float()*pr[:,j:j+1]
                return out
            assert f.torch.equal(mix(sp),sy) and f.torch.equal(mix(ap),ay)
            y=mix(prob); stats['calls']+=1; stats['exp_diff']+=int(not np.array_equal(se,ae));stats['prob_diff']+=int(not f.torch.equal(sp,ap))
        return Route.apply(y,alt(bs,p,q,eps))
    with patch.object(f.ar,'block_attn_res',crossed): row=m.measure('one-only')
    assert stats['calls']==99
    return dict(row,treatment=mode,sites=stats)


if __name__=='__main__': print('[one-softmax] '+json.dumps(run(sys.argv[1])),flush=True)
