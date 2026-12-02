"""Fit four passes over the exact original TRAIN crops with a full 512-step schedule."""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
import torch


p=argparse.ArgumentParser(description=__doc__)
p.add_argument('recipe',type=Path); p.add_argument('seed',type=int); p.add_argument('out',type=Path)
p.add_argument('reference',type=Path); a=p.parse_args(); sys.path[:0]=[str(a.recipe.resolve()),str(Path(__file__).resolve().parent),'/task']
import model as M
import train as T





def main():
    torch.set_num_threads(1); torch.manual_seed(a.seed); root=a.out.resolve(); root.mkdir()
    n=128; cfg=dict(M.CONFIG,seq_len=n,hidden=32,inter=64,layers=2,heads=4,kv_heads=4,head_dim=8)
    net=M.Qwen3(cfg); net.init_weights(a.seed); opt=T.MuonH(net); head=net.lm_head.weight; gw=torch.empty_like(head)
    rng=np.random.default_rng(4900+a.seed); offsets=np.load('/data/train/offsets.npy',allow_pickle=False)[:512]; src=T.load_tokens('/data/train')
    docs=rng.choice(np.flatnonzero(np.diff(offsets,axis=1)[:,0]>=n),128,replace=False); digest=hashlib.sha256()
    co,si=M.rope_tables(n,8,cfg['rope_theta'],'cpu'); mask=torch.ones(n); mask[-1]=0; losses=[]
    crops=[]
    for i in docs:
        lo,hi=map(int,offsets[i]); at=int(rng.integers(lo,hi-n+1)); x=torch.from_numpy(np.array(src[at:at+n],dtype=np.int64)); digest.update(x.numpy().tobytes())
        crops.append(x)
    assert digest.hexdigest()==json.loads((a.reference/'stats.json').read_text())['digest']
    steps=4*len(crops)
    for step in range(steps):
        x=crops[step%len(crops)]
        cu,mx=M.doc_boundaries(x[None]); net.zero_grad(set_to_none=True); h=net.hidden(x,co,si,cu,mx)
        v=T.ChunkedCE.apply(h,head,x.roll(-1),mask,32,gw); assert v.isfinite(); v.backward(); head.grad=gw
        f=T.lr_factor(step,steps); opt.step(.01*f,.004*f); losses.append(float(v.detach()))
        if (step+1)%32==0: print(a.recipe,a.seed,step+1,np.mean(losses[-32:]),flush=True)
    st=dict(seed=a.seed,updates=steps,input_tokens=n*steps,digest=digest.hexdigest(),mean_ce_by_quarter=np.reshape(losses,(4,-1)).mean(1).tolist()); (root/'stats.json').write_text(json.dumps(st))
    torch.save(net.state_dict(),root/'model.pt')


if __name__=='__main__': main()
