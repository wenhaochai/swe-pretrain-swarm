"""CPU FP32 backward regression for tile-aligned, loss-masked extra padding."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent/'data-ref-v2-15m/recipe'));import train as t

def main():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);T=192;bos=0;eos=1;V=96;align=64
    m=t.M.Inkling2Mini(dict(vocab=V,bos_id=bos,eos_id=eos,hidden=32,inter=64,heads=4,kv_heads=2,head_dim=8,d_rel=4,rel_extent=32,sliding_window_size=32));m.train();rows=[]
    def run(ids,pos,corrupt):
        elig=np.arange(T)<pos;cats=(np.arange(T)%8).astype(np.uint8);y,cat,ok=t.build_dense_targets(ids[None,:],cats[None,:],elig[None,:],eos);cu,mx,_,_=t.M.doc_boundaries_and_pos_np(ids[None,:],eos);m.zero_grad(set_to_none=True);h=m.hidden(torch.from_numpy(ids),torch.from_numpy(cu),mx);logits=m.lm_head(h);pred=logits[torch.from_numpy(ok)];tar=torch.from_numpy(y[ok].copy());weight=torch.from_numpy(np.where(np.isin(cat[ok],[6,7]),2.,1.).astype(np.float32));
        if corrupt:tar[0]=(tar[0]+1)%V
        loss=(F.cross_entropy(pred,tar,reduction='none')*weight).sum()/weight.sum();loss.backward();grads={k:p.grad.clone() for k,p in m.named_parameters() if p.grad is not None};assert len(grads)>100 and all(torch.isfinite(g).all() for g in grads.values());return pred.detach(),loss.item(),grads
    for seed in (17,49):
        m.init_weights(seed);rng=np.random.default_rng(seed)
        for pos in (63,64,65,127,129):
            ids=rng.integers(2,V,size=T,dtype=np.int64);ids[0]=bos;ids[24]=eos;ids[25]=bos;ids[pos-1:]=eos;alt=ids.copy();alt[pos:]=bos;alt[pos//align*align+align-1::align]=eos
            a,la,ga=run(ids,pos,False);b,lb,gb=run(alt,pos,False);assert ga.keys()==gb.keys();err=max((ga[k]-gb[k]).abs().max().item() for k in ga);pe=(a-b).abs().max().item();torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-6)
            for k in ga:torch.testing.assert_close(ga[k],gb[k],rtol=1e-5,atol=1e-6)
            assert abs(la-lb)<1e-6;_,lc,gc=run(alt,pos,True);ctrl=(ga['lm_head.weight']-gc['lm_head.weight']).abs().max().item();assert abs(lc-la)>1e-6 and ctrl>1e-5;rows.append(dict(seed=seed,prefix=pos,valid=len(a),grad_tensors=len(ga),missing_grad_tensors=sum(1 for _ in m.parameters())-len(ga),logit_max=pe,loss_abs=abs(la-lb),grad_max=err,control_head_grad_max=ctrl))
    print(json.dumps(dict(rows=rows,scope='Synthetic short multi-document rows, reduced width and extent, all 12 CPU reference layers, no dropout. Diagnostic weighted masked CE, two fresh initializations. No trainer step, GPU, real-data gradient comparison, or Dev BPB.'),indent=2))

if __name__=='__main__':main()
