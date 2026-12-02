"""Scaled native MuonH ablation. Args: full-vocab fixture, primary panel, NEW output."""
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from tokenizers import Tokenizer

here=Path(__file__).resolve().parent.parent/'native32k-directed'
sys.path[:0]=[str(here),str(here/'recipe'),'/task']
from smoke import SDPA
import model as M
from train import MuonH,ChunkedCE,lr_factor
from count_init import sample_pairs,factors,install
from nanotb import score,bpb
from nanotb.appl import decode_offsets


def scramble(fitted,pairs,vocab,special,seed):
    left,right,al,ar=fitted; l,r=np.divmod(pairs,vocab)
    freq=[np.floor(np.log2(np.maximum(1,np.bincount(v,minlength=vocab)))).astype(np.int32) for v in (l,r)]
    masks=np.stack([al.numpy(),ar.numpy()],axis=1); nz=np.stack([(x.norm(dim=1)>1e-8).numpy() for x in (left,right)],axis=1)
    valid=(masks.any(axis=1) & ((~masks)|nz).all(axis=1));valid[special]=False
    ids=np.flatnonzero(valid); bins=np.column_stack([masks[ids],freq[0][ids],freq[1][ids]])
    _,group=np.unique(bins,axis=0,return_inverse=True);perm=np.arange(vocab);rng=np.random.default_rng(seed+817)
    for g in range(group.max()+1):
        order=rng.permutation(ids[group==g]);perm[order]=np.roll(order,1)
    assert len(np.unique(perm))==vocab and np.array_equal(perm[special],special) and np.array_equal(masks[perm],masks)
    assert all(np.array_equal(f[perm],f) for f in freq); moved=int(np.sum(perm!=np.arange(vocab)));assert moved>len(ids)//2
    return (left[perm],right[perm],al,ar),dict(eligible=len(ids),moved=moved,groups=int(group.max()+1))


def fit(seed,directed,src,off,starts,c,rope,special):
    net=M.Qwen3(c); net.init_weights(seed); t=time.monotonic()
    audit={}
    if directed!='stock':
        pairs=sample_pairs(src,off,set(),c['vocab'],seed+8301)
        fitted=factors(pairs,c['vocab'],c['hidden']//4,seed+8301)
        if directed=='scrambled': fitted,audit=scramble(fitted,pairs,c['vocab'],special,seed)
        install(net.embed.weight,net.lm_head.weight,fitted,special)
    opt=MuonH(net); gw=torch.zeros_like(net.lm_head.weight); weights=torch.ones(128);weights[-1]=0
    cu=torch.tensor([0,128],dtype=torch.int32); sha=hashlib.sha256(); losses=[]
    for step,start in enumerate(starts):
        row=np.asarray(src[start:start+128],dtype=np.int64);assert M.EOS_ID not in row[:-1];sha.update(row.tobytes()); x=torch.from_numpy(row)
        h=net.hidden(x,*rope,cu,128); loss=ChunkedCE.apply(h,net.lm_head.weight,torch.roll(x,-1),weights,32,gw)
        loss.backward();net.lm_head.weight.grad=gw; factor=lr_factor(step,len(starts));opt.step(.01*factor,.004*factor);net.zero_grad(set_to_none=True);losses.append(float(loss.detach()))
        if (step+1)%32==0: print(seed,directed,step+1,round(np.mean(losses[-16:]),4),flush=True)
    assert np.isfinite(losses).all(); return net.eval(),dict(permutation=audit,batch_sha256=sha.hexdigest(),seconds=time.monotonic()-t,first16=float(np.mean(losses[:16])),last16=float(np.mean(losses[-16:])))


def main():
    fixture,panel,out=map(lambda x:Path(x).resolve(),sys.argv[1:]);out.mkdir();torch.set_num_threads(3);M._FA3=SDPA()
    off=np.load(fixture/'train/offsets.npy',allow_pickle=False); root=Path('/data/train');alloff=np.load(root/'offsets.npy',allow_pickle=False);src=np.memmap(root/'tokens.bin',mode='r',dtype=np.uint32)
    tf=fixture/'tokenizer/tokenizer.json';tok=Tokenizer.from_file(str(tf));special=[v['id'] for v in json.loads(tf.read_text())['added_tokens'] if v.get('special')]
    c=dict(M.CONFIG,hidden=64,head_dim=16,heads=4,kv_heads=4,inter=160,layers=2,seq_len=128);assert tok.get_vocab_size()<=c['vocab'];rope=M.rope_tables(128,16,c['rope_theta'],'cpu');offlens=np.maximum(0,off[:,1]-off[:,0]-127);ends=offlens.cumsum()
    from types import SimpleNamespace
    codec=SimpleNamespace(detokenize=lambda ids:tok.decode(ids,skip_special_tokens=False)); docs=[];rng=np.random.default_rng(527)
    for idx in np.load(panel/'eval_ids.npy',allow_pickle=False):
        lo,hi=alloff[idx]; assert not np.any(off[:,0]==lo); assert src[hi-1]==M.EOS_ID; text=codec.detokenize(src[lo:hi-1].tolist());ids=tok.encode(text,add_special_tokens=False).ids;assert codec.detokenize(ids)==text and M.EOS_ID not in ids
        spans=score.tool_args_spans(text,score.tool_call_spans(text,score.assistant_spans(text)));nb=score.span_bytes(text,spans);offsets=decode_offsets(codec,ids,text);assert offsets is not None
        pos=np.flatnonzero(score.model_output_mask(text,offsets,spans)); assert len(pos)>0 and pos[0]>0; at=np.sort(rng.choice(pos,min(len(pos),32),replace=False));docs.append((ids,nb,len(pos),at))
    for seed in (0,1):
        rng=np.random.default_rng(seed+481);g=rng.integers(ends[-1],size=128);ix=ends.searchsorted(g,side='right');starts=off[ix,0]+g-(ends[ix]-offlens[ix]);nets=[];stats=[]
        names=['stock','directed','scrambled']
        for directed in names:
            net,st=fit(seed,directed,src,off,starts,c,rope,special);nets.append(net);stats.append(st)
        assert len({a['batch_sha256'] for a in stats})==1;per=[]
        with torch.inference_mode():
            for ids,nb,npos,sel in docs:
                sums=np.zeros(3);seen=0
                for lo,hi,s,pre in bpb.plan(len(ids),128,None,ids[0]):
                    at=sel[(sel>=max(s,lo+1))&(sel<hi)];
                    if not len(at):continue
                    x=torch.tensor(ids[lo:at[-1]]);j=torch.tensor(at-lo-1);y=torch.tensor([ids[i] for i in at]);n=len(x);cu=torch.tensor([0,n],dtype=torch.int32);seen+=len(at)
                    for k,net in enumerate(nets):
                        h=net.hidden(x,rope[0][:n],rope[1][:n],cu,n);sums[k]+=bpb._bits_of((h[j]@net.lm_head.weight.bfloat16().T).float(),y).sum()
                assert seen==len(sel);per.append([nb,*(sums*npos/seen)])
        p=np.array(per);tot=p.sum(0);vals=tot[1:]/tot[0];boot=p[np.random.default_rng(52).integers(len(p),size=(10000,len(p)))].sum(1)
        ref=json.loads((Path(__file__).resolve().parent.parent/'native-init-pair/results.json').read_text())[seed];assert np.allclose(vals[:2],ref['bpb'],rtol=0,atol=1e-5) and ref['stats'][0]['batch_sha256']==stats[0]['batch_sha256']
        contrasts={}
        for i,j in [(1,2),(2,0),(1,0)]:
            d=(boot[:,i+1]-boot[:,j+1])/boot[:,0];contrasts[f'{names[i]}_minus_{names[j]}']=dict(delta=float(vals[i]-vals[j]),interval=np.quantile(d,[.025,.975]).tolist(),wins=int((p[:,i+1]<p[:,j+1]).sum()))
        result=dict(seed=seed,steps=128,order=names,stats=stats,bpb=vals.tolist(),contrasts=contrasts,bytes=int(tot[0]),repos=len(p),targets=sum(len(row[-1]) for row in docs));(out/f'{seed}.json').write_text(json.dumps(result,indent=2)+'\n');print(result,flush=True)

if __name__=='__main__':main()
