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


def value_hidden(self,ids,cos,sin,cu,mx):
    x=self.embed(ids).bfloat16();assert len(self.layers)==2
    x=self.layers[0](x,cos,sin,cu,mx);b=self.layers[1]
    q,k,v=M._PRE(x,b.input_layernorm,b.q_proj.weight,b.k_proj.weight,b.v_proj.weight,b.q_norm,b.k_norm,cos,sin,b.H,b.KV,b.hd,b.eps)
    v=v+self.value_table.view(self.c['vocab'],b.hd)[ids,None,:].to(v.dtype)
    o=M.fa3().flash_attn_varlen_func(q,k,v,cu,cu,mx,mx,causal=True)
    x=M._POST(x,o,b.o_proj.weight,b.post_attn_layernorm,b.post_attention_layernorm,b.gate_proj.weight,b.up_proj.weight,b.down_proj.weight,b.post_mlp_layernorm,b.eps)
    return M.rms_norm(x,self.norm,self.c['eps'])


def augment(net):
    from types import MethodType
    # Flat storage routes the embedding to native Adam alongside the regular embedding and norms.
    net.value_table=torch.nn.Parameter(torch.zeros(net.c['vocab']*net.c['head_dim']))
    net.hidden=MethodType(value_hidden,net)


def fit(seed,value,src,off,starts,c,rope,special):
    net=M.Qwen3(c); net.init_weights(seed); t=time.monotonic()
    pairs=sample_pairs(src,off,set(),c['vocab'],seed+8301)
    install(net.embed.weight,net.lm_head.weight,factors(pairs,c['vocab'],c['hidden']//4,seed+8301),special)
    x0=torch.from_numpy(np.array(src[starts[0]:starts[0]+32],dtype=np.int64));cu0=torch.tensor([0,32],dtype=torch.int32)
    with torch.no_grad():
        def initial_logits():return net.hidden(x0,rope[0][:32],rope[1][:32],cu0,32)@net.lm_head.weight.bfloat16().T
        base=initial_logits()
        if value:augment(net)
        assert torch.equal(initial_logits(),base);del base
    opt=MuonH(net); gw=torch.zeros_like(net.lm_head.weight); weights=torch.ones(128);weights[-1]=0
    cu=torch.tensor([0,128],dtype=torch.int32); sha=hashlib.sha256(); losses=[]
    for step,start in enumerate(starts):
        row=np.asarray(src[start:start+128],dtype=np.int64);assert M.EOS_ID not in row[:-1];sha.update(row.tobytes()); x=torch.from_numpy(row)
        h=net.hidden(x,*rope,cu,128); loss=ChunkedCE.apply(h,net.lm_head.weight,torch.roll(x,-1),weights,32,gw)
        loss.backward();net.lm_head.weight.grad=gw; factor=lr_factor(step,len(starts));opt.step(.01*factor,.004*factor);net.zero_grad(set_to_none=True);losses.append(float(loss.detach()))
        if (step+1)%32==0: print(seed,value,step+1,round(np.mean(losses[-16:]),4),flush=True)
    audit={}
    if value:
        table=net.value_table.detach().view(c['vocab'],-1);active=(table!=0).any(1);unique=torch.unique(torch.from_numpy(np.concatenate([src[s:s+128] for s in starts]).astype(np.int64)))
        assert active.any() and not active.sum()>len(unique) and active.sum()==active[unique].sum()
        with torch.no_grad():
            def logits(row):return net.hidden(row,rope[0][:32],rope[1][:32],cu0,32)@net.lm_head.weight.bfloat16().T
            original=logits(x0);other=x0.clone();other[17:]=(other[17:]+1)%c['vocab'];assert torch.equal(original[:17],logits(other)[:17]) and torch.equal(original,logits(x0))
        audit=dict(parameters=table.numel(),trained_rows=int(active.sum()),seen_ids=len(unique),max_abs_value=float(table.abs().max()),prefix_and_replay=True)
    assert np.isfinite(losses).all(); return net.eval(),dict(value_audit=audit,batch_sha256=sha.hexdigest(),seconds=time.monotonic()-t,first16=float(np.mean(losses[:16])),last16=float(np.mean(losses[-16:])))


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
        for directed in (False,True):
            net,st=fit(seed,directed,src,off,starts,c,rope,special);nets.append(net);stats.append(st)
        assert stats[0]['batch_sha256']==stats[1]['batch_sha256'];per=[]
        with torch.inference_mode():
            for ids,nb,npos,sel in docs:
                sums=np.zeros(2);seen=0
                for lo,hi,s,pre in bpb.plan(len(ids),128,None,ids[0]):
                    at=sel[(sel>=max(s,lo+1))&(sel<hi)];
                    if not len(at):continue
                    x=torch.tensor(ids[lo:at[-1]]);j=torch.tensor(at-lo-1);y=torch.tensor([ids[i] for i in at]);n=len(x);cu=torch.tensor([0,n],dtype=torch.int32);seen+=len(at)
                    for k,net in enumerate(nets):
                        h=net.hidden(x,rope[0][:n],rope[1][:n],cu,n);sums[k]+=bpb._bits_of((h[j]@net.lm_head.weight.bfloat16().T).float(),y).sum()
                assert seen==len(sel);per.append([nb,*(sums*npos/seen)])
        p=np.array(per);tot=p.sum(0);vals=tot[1:]/tot[0];boot=p[np.random.default_rng(52).integers(len(p),size=(10000,len(p)))].sum(1);d=(boot[:,2]-boot[:,1])/boot[:,0]
        ref=json.loads((here.parent/'native-init-pair/results.json').read_text())[seed];assert abs(vals[0]-ref['bpb'][1])<1e-5 and stats[0]['batch_sha256']==ref['stats'][1]['batch_sha256']
        result=dict(seed=seed,steps=128,order=['directed','directed_shared_value'],stats=stats,bpb=vals.tolist(),delta=float(vals[1]-vals[0]),wins=int((p[:,2]<p[:,1]).sum()),interval=np.quantile(d,[.025,.975]).tolist(),bytes=int(tot[0]),repos=len(p),targets=sum(len(row[-1]) for row in docs));(out/f'{seed}.json').write_text(json.dumps(result,indent=2)+'\n');print(result,flush=True)

if __name__=='__main__':main()
