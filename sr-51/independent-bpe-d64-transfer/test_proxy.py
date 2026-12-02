"""Synthetic parity checks, independent of TRAIN and any benchmark result."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch
import proxy as p


def main():
    torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.manual_seed(7)
    cfg = dict(p.CFG, vocab=96, hidden=16, inter=24, heads=2, head_dim=8, d_rel=4, sliding_window_size=4, rel_extent=4)
    net=p.fresh(0,cfg); assert p.state_hash(p.fresh(0,cfg))==p.state_hash(net)!=p.state_hash(p.fresh(1,cfg))
    # Compare full 24-layer path against the unchanged stock one-pass trunk.
    ref=p.IM.Inkling2Mini(cfg); ref.init_weights(0)
    x=torch.arange(20); cu=torch.tensor([0,9,20],dtype=torch.int32)
    h=net.hidden(x,cu); assert torch.equal(ref.hidden(x,cu),h)
    assert len(net.layers)==24 and [i+1 for i,b in enumerate(net.layers) if not b.is_sliding]==[6,12,18,24]
    alt=x.clone(); alt[:9]+=23; alt[17:]+=41
    assert torch.equal(h[9:17],net.hidden(alt,cu)[9:17])
    # Analytic gradient and actual asymmetric logits used by the training kernel.
    a=torch.randn(8,16).bfloat16(); w=torch.randn(96,16).bfloat16(); bias=torch.randn(96)
    y=torch.arange(8); m=torch.ones(8); m[-1]=0; out=torch.empty(8,96,dtype=torch.bfloat16)
    loss=p.ce_chunk(a,w,y,m,1/m.sum(),out,bias)
    raw=(a@w.t()).float().requires_grad_(); gold=(torch.nn.functional.cross_entropy(p.logits(raw,bias),y,reduction='none')*m).sum()
    torch.testing.assert_close(gold,loss); (gold/m.sum()).backward()
    torch.testing.assert_close(out.float(), raw.grad, atol=.0003,rtol=.004)
    # Test sparse readout against the judge, including overlaps and internal EOS boundary.
    ids=(np.arange(260)%95).astype(np.int64); ids[122]=95; mask=np.arange(len(ids))%5==2
    class Wrapper:
        context=128; bos_id=None
        def logits(self,x):
            x=x[0]; z=net.hidden(x,p.boundaries(x,95)); return p.logits(z@net.lm_head.weight.bfloat16().t(),bias)[None]
    expected=p.bpb.token_bits(Wrapper(),ids,'cpu',max_window=128)[mask].sum()
    [r]=p.evaluate(net,bias,95,[(4,ids,mask,99)])
    np.testing.assert_allclose(r['bits'],expected,rtol=2e-6); assert r['targets']==mask.sum()
    corpus=np.r_[np.arange(140),np.arange(160)+1000]; off=np.array([[0,140],[140,300]])
    rows=p.train_rows(corpus,off,0); assert rows.shape==(128,128) and (np.diff(rows)==1).all()
    assert np.array_equal(rows,p.train_rows(corpus,off,0)) and not np.array_equal(rows,p.train_rows(corpus,off,1))
    # One actual MuonH+AdamH update with the custom CE, rejecting disconnected weights.
    x=torch.arange(16); opt=p.IT.MuonH(net); gw=torch.zeros_like(net.lm_head.weight)
    p.IT._ce_chunk_c=lambda *args:p.ce_chunk(*args,bias)
    m=torch.ones(16); m[-1]=0
    z=net.hidden(x,p.boundaries(x,95)); loss=p.IT.ChunkedCE.apply(z,net.lm_head.weight,x.roll(-1),m,8,gw)
    init=p.state_hash(net); loss.backward(); net.lm_head.weight.grad=gw
    assert all(v.grad is not None for v in net.parameters()); opt.step(.01,.004); assert init!=p.state_hash(net)
    def arm(v): return dict(repos=[dict(doc=i,arg_bytes=int(i!=0),targets=int(i!=0),bits=v*int(i!=0)) for i in range(48)])
    pair=[dict(U0=arm(2.),U7=arm(1.)),dict(U0=arm(3.),U7=arm(2.))]; r=p.report(pair)
    assert r['positive_both_seeds'] and r['paired_repo_ci95']==[-1.,-1.] and r['zero_byte_repos']==1
    pair[1]['U7']=arm(3.); assert not p.report(pair)['positive_both_seeds']
    print('PROXY_OK: scratch initialization, 24-layer causal isolation, asymmetric CE/gradient, MuonH update, judge-reference masked bits, paired batches and decision')


if __name__=='__main__': main()
