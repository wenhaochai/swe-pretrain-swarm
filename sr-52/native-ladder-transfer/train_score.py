"""Equal-step CPU transfer check. Fit 64 unique native TRAIN windows; score disjoint TRAIN repositories."""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
import torch
from tokenizers import Tokenizer

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('recipe',type=Path); p.add_argument('seed',type=int); p.add_argument('out',type=Path)
p.add_argument('--arm',choices=('full','ladder'),required=True)
a=p.parse_args(); sys.path[:0]=[str(a.recipe.resolve()),str(Path(__file__).resolve().parent),'/task']
import model as M
import train as T
from native_panel import panel
from nanotb import bpb, score
from nanotb.appl import decode_offsets


def main():
    torch.set_num_threads(1); torch.manual_seed(a.seed); root=a.out.resolve(); root.mkdir()
    n=512; cfg=dict(M.CONFIG,seq_len=n,hidden=32,inter=64,layers=6,heads=4,kv_heads=4,head_dim=8)
    net=M.Qwen3(cfg); net.init_weights(a.seed)
    for blk in net.layers:
        blk.window=blk.window//64 if a.arm=='ladder' else 0
    widths=[blk.window for blk in net.layers]; assert widths==([32,24,12,8,4,0] if a.arm=='ladder' else [0]*6)
    init_sha=hashlib.sha256()
    for param in net.parameters():init_sha.update(param.detach().numpy().tobytes())
    opt=T.MuonH(net); head=net.lm_head.weight; gw=torch.empty_like(head)
    rng=np.random.default_rng(4900+a.seed); offsets=np.load('/data/train/offsets.npy',allow_pickle=False)[:512]; src=T.load_tokens('/data/train')
    docs=rng.choice(np.flatnonzero(np.diff(offsets,axis=1)[:,0]>=n),64,replace=False); digest=hashlib.sha256()
    co,si=M.rope_tables(n,8,cfg['rope_theta'],'cpu'); mask=torch.ones(n); mask[-1]=0; losses=[]
    for step,i in enumerate(docs):
        lo,hi=map(int,offsets[i]); at=int(rng.integers(lo,hi-n+1)); x=torch.from_numpy(np.array(src[at:at+n],dtype=np.int64)); digest.update(x.numpy().tobytes())
        cu,mx=M.doc_boundaries(x[None]); net.zero_grad(set_to_none=True); h=net.hidden(x,co,si,cu,mx)
        v=T.ChunkedCE.apply(h,head,x.roll(-1),mask,32,gw); assert v.isfinite(); v.backward(); head.grad=gw
        f=T.lr_factor(step,len(docs)); opt.step(.01*f,.004*f); losses.append(float(v.detach()))
        if (step+1)%32==0: print(a.recipe,a.seed,step+1,np.mean(losses[-32:]),flush=True)
    st=dict(seed=a.seed,widths=widths,init_sha=init_sha.hexdigest(),updates=len(docs),input_tokens=n*len(docs),digest=digest.hexdigest(),mean_ce_by_quarter=np.reshape(losses,(4,-1)).mean(1).tolist()); (root/'stats.json').write_text(json.dumps(st))
    torch.save(net.state_dict(),root/'model.pt'); net.eval(); tok=Tokenizer.from_file('/data/tokenizer/tokenizer.json'); m=M._M(net,tok,torch.device('cpu'),n); rows=[]; checked=False
    with torch.no_grad():
        w=head.bfloat16().T
        for text,spans,nb in panel(score):
            ids=m.tokenize(text); assert m.detokenize(ids)==text; off=decode_offsets(m,ids,text); pos=np.flatnonzero(score.model_output_mask(text,off,spans)); bits=0.; seen=0
            for lo,hi,start,pre in bpb.plan(len(ids),n,None,ids[0]):
                assert not pre; at=pos[(pos>=max(start,lo+1))&(pos<hi)]
                if not len(at): continue
                x=torch.tensor(ids[lo:hi]); j=torch.tensor(at-lo-1); cu,mx=M.doc_boundaries(x[None]); h=net.hidden(x,co[:len(x)],si[:len(x)],cu,mx); logits=(h[j]@w).float()
                if not checked:
                    torch.testing.assert_close(logits,m.logits(x[None])[0,j],rtol=0,atol=0); checked=True
                bits+=float(bpb._bits_of(logits,x[j+1]).sum()); seen+=len(at)
            assert seen==len(pos) and seen>0; rows.append([nb,seen,bits])
    assert checked and len(rows)==24 and sum(r[0] for r in rows)==151097
    (root/'rows.json').write_text(json.dumps(rows)); print('held TRAIN BPB',sum(r[2] for r in rows)/sum(r[0] for r in rows),flush=True)


if __name__=='__main__': main()
