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


# Fixed marginal logit bias adapted from sr-50/qwen-unigram-head@7c2cd70b.
import train as trainer
from importlib.util import spec_from_file_location,module_from_spec
spec=spec_from_file_location('native_pair',here.parent/'native-init-pair/reproduce.py')
pair=module_from_spec(spec);spec.loader.exec_module(pair)


def biased_chunk(h,W,tgt,w,inv_n,out,bias):
    logits=(h@W.T).float()+bias;lse=torch.logsumexp(logits,-1);rows=torch.arange(len(tgt),device=tgt.device)
    loss=((lse-logits[rows,tgt])*w).sum();p=torch.exp(logits-lse[:,None]);p[rows,tgt]-=1
    out.copy_(p*(w*inv_n)[:,None]);return loss


def verify():
    rng=torch.Generator().manual_seed(51);h=torch.randn(8,6,generator=rng);W=torch.randn(17,6,generator=rng);y=torch.arange(8);w=torch.ones(8);w[0]=0;bias=torch.randn(17,generator=rng)
    raw=(h@W.T).requires_grad_();loss=(torch.nn.functional.cross_entropy(raw+bias,y,reduction='none')*w).sum();loss.backward();out=torch.empty_like(raw)
    val=biased_chunk(h,W,y,w,1./w.sum(),out,bias);torch.testing.assert_close(loss,val);torch.testing.assert_close(out,raw.grad/w.sum())


def main():
    verify();fixture,panel,out=map(lambda x:Path(x).resolve(),sys.argv[1:]);out.mkdir();torch.set_num_threads(3);M._FA3=SDPA()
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
        pairs=sample_pairs(src,off,set(),c['vocab'],seed+8301);counts=np.bincount(pairs%c['vocab'],minlength=c['vocab']);assert counts.sum()==len(pairs)==2**22
        bias=torch.from_numpy(np.log1p(counts)).float();bias-=bias.mean();assert torch.isfinite(bias).all()
        names=["none","score_only","train_only","train_and_score"]
        for k in range(2):
            trainer._ce_chunk_c=(lambda *args:biased_chunk(*args,bias)) if k else None
            net,st=pair.fit(seed,False,src,off,starts,c,rope,special);nets.append(net);stats.append(st)
        assert len({s['batch_sha256'] for s in stats})==1;per=[]
        with torch.inference_mode():
            for ids,nb,npos,sel in docs:
                sums=np.zeros(4);seen=0
                for lo,hi,s,pre in bpb.plan(len(ids),128,None,ids[0]):
                    at=sel[(sel>=max(s,lo+1))&(sel<hi)];
                    if not len(at):continue
                    x=torch.tensor(ids[lo:at[-1]]);j=torch.tensor(at-lo-1);y=torch.tensor([ids[i] for i in at]);n=len(x);cu=torch.tensor([0,n],dtype=torch.int32);seen+=len(at)
                    for k,net in enumerate(nets):
                        h=net.hidden(x,rope[0][:n],rope[1][:n],cu,n);raw=(h[j]@net.lm_head.weight.bfloat16().T).float();sums[2*k]+=bpb._bits_of(raw,y).sum();sums[2*k+1]+=bpb._bits_of(raw+bias,y).sum()
                assert seen==len(sel);per.append([nb,*(sums*npos/seen)])
        p=np.array(per);tot=p.sum(0);vals=tot[1:]/tot[0];boot=p[np.random.default_rng(52).integers(len(p),size=(10000,len(p)))].sum(1)
        ref=json.loads((here.parent/'native-marginal-head/results.json').read_text())[seed];assert np.allclose(vals[[0,3]],np.asarray(ref['bpb'])[[0,2]],rtol=0,atol=1e-5) and ref['stats'][0]['batch_sha256']==stats[0]['batch_sha256']
        contrasts={}
        for key,cfs in dict(posthoc=[-1,1,0,0],train_at_fixed_bias=[0,-1,0,1],remove_fitted_bias=[0,0,1,-1],train_at_plain=[-1,0,1,0],interaction=[1,-1,-1,1]).items():
            cf=np.array(cfs);d=(boot[:,1:]@cf)/boot[:,0];contrasts[key]=dict(delta=float(vals@cf),interval=np.quantile(d,[.025,.975]).tolist(),negative_repos=int(((p[:,1:]@cf)<0).sum()))
        result=dict(seed=seed,steps=128,pairs=len(pairs),observed_target_ids=int(np.count_nonzero(counts)),order=names,per_repo_bytes_and_bits=per,stats=stats,bpb=vals.tolist(),contrasts=contrasts,bytes=int(tot[0]),repos=len(p),targets=sum(len(row[-1]) for row in docs));(out/f'{seed}.json').write_text(json.dumps(result,indent=2)+'\n');print(result,flush=True)

if __name__=='__main__':main()
