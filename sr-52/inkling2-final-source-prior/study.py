"""Fixed source prior on the final Block AttnRes read only."""
import argparse
import math
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'inkling2-static-temperature'))
from probe import S, bpb, targets, torch


def read(blocks,partial,q,eps,index,bias):
    assert q.ndim==1 and blocks
    states=[*blocks,S.M.unweighted_rms_norm_f32(partial,eps)]
    qf=q.float()*q.numel()**-.5
    scores=torch.stack([(s.float()*qf).sum(-1) for s in states],dim=-1)
    offset=scores.new_zeros(len(states)); offset[index]=bias
    probs=(scores+offset).softmax(-1)
    out=probs[:,0:1]*states[0].float()
    for k in range(1,len(states)):
        out=out+probs[:,k:k+1]*states[k].float()
    return out


def verify():
    g=torch.Generator().manual_seed(5261)
    a,b,p,q=[torch.randn(shape,generator=g,requires_grad=True) for shape in ((7,16),)*3+((16,),)]
    old=S.M._block_attn_res_impl([a,b],p,q,1e-6); new=read([a,b],p,q,1e-6,-1,0.)
    torch.testing.assert_close(old,new,rtol=0,atol=0)
    for x,y in zip(torch.autograd.grad(old.square().sum(),(a,b,p,q)),torch.autograd.grad(new.square().sum(),(a,b,p,q))):
        torch.testing.assert_close(x,y,rtol=0,atol=0)
    pn=S.M.unweighted_rms_norm_f32(p,1e-6)
    for ix,extra in ((0,a),(-1,pn)):
        torch.testing.assert_close(read([a,b],p,q*0,1e-6,ix,math.log(2)),(a+b+pn+extra)/4)
    print('zero-prior value/gradient parity and analytic source weights passed',flush=True)


def run(seed):
    verify(); data=S.build_windows(replication_panel=True)
    cls=S.ScreenedNextTInkling; hidden=cls.hidden; original=S.M._block_attn_res_impl
    for mode in ('stock','latest','earliest'):
        counts=[0,0]
        def wrapped(net,ids):
            def ar(blocks,p,q,eps):
                if q is net.base.final_input_query:
                    assert len(blocks)==4
                    counts[0]+=1
                    if mode!='stock': return read(blocks,p,q,eps,-1 if mode=='latest' else 0,math.log(2))
                return original(blocks,p,q,eps)
            counts[1]+=1
            with patch.object(S.M,'_block_attn_res_impl',ar): return hidden(net,ids)
        def report(net,data):
            net.eval(); z=targets(net,data['test'],data['pb_lens'])
            assert counts[0]==counts[1] and counts[0]>=108
            print(f'seed={seed} arm={mode} final_reads={counts[0]} rows={len(z[1])} bytes={z[2]} bpb={bpb(z,1):.8f}',flush=True)
        with patch.object(cls,'hidden',wrapped):
            S.run_arm(S.ARMS_12L[0]._replace(steps=108),seed,data,after_train=report)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seed',type=int,required=True,choices=(57,163))
    run(ap.parse_args().seed)
