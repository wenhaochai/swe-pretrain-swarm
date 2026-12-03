"""Paired crop-label transfer test. CPU, /data/train only, no weights or examples saved."""
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'crop-local-copy-audit'))
from run import previous_starts, train

T, STEPS = 128, 64
SEEDS = (101,202,303)


def windows(tok, tag, src, offs, dec, docs, count):
    rows=[]
    for doc in docs:
        text,hb,he=dec.decode_body(src,*map(int,offs[doc]))
        ids=np.asarray(([tok.bos_id] if hb else [])+tok.encode(text)+([tok.eos_id] if he else []),dtype=np.int64)
        cats=tag.tag_session_slice(ids[:-1] if he else ids,0,len(ids)); prev=previous_starts(tag.canon_lut[ids]); arg=(cats==6)|(cats==7)
        assert np.array_equal(prev[arg]>=0,cats[arg]==7)
        rng=np.random.default_rng((4912,int(doc))); starts=rng.permutation(np.arange(0,len(ids)-T+1,T)); kept=0
        for start in starts:
            ix=np.arange(start,start+T); y=ix[1:]; valid=(ids[y]!=tok.eos_id)&(ids[y-1]!=tok.eos_id); mask=arg[y]&valid
            if mask.sum()<12: continue
            lost=(cats[y]==7)&(prev[y]<start)&valid
            rows.append((ids[ix],cats[y],valid,mask,lost,int(doc))); kept+=1
            if kept==count:break
    assert len({r[-1] for r in rows})>=len(docs)//2
    return rows


def main():
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    src,offs=train.load_source_tokens('/data/train'); dec=train.SourceDecoder('/data/tokenizer/tokenizer.json')
    docs=np.random.default_rng(4912).choice(len(offs),96,replace=False); fit,held=docs[:72],docs[72:]; assert not set(fit)&set(held)
    tok=train.fit_copy_tokenizer(src,offs[fit],dec,target_vocab=2048,fit_docs=72,seed=0,slice_toks=1024,system_macro=True);tag=train.ToolArgsTokenTagger(tok)
    data=windows(tok,tag,src,offs,dec,fit,8);panel=windows(tok,tag,src,offs,dec,held,4)
    def batch(rows):return [torch.from_numpy(np.stack(x)) for x in zip(*(r[:5] for r in rows))]
    def logits(model,x):
        cu,mx=train.M.doc_boundaries(x,eos_id=tok.eos_id); h=model.hidden(x.flatten(),cu,mx)
        return F.linear(h,model.lm_head.weight.to(h.dtype)).float().view(len(x),T,-1)[:,:-1]
    cfg=dict(vocab=tok.vocab_size,hidden=64,inter=192,layers=6,heads=4,kv_heads=2,head_dim=16,seq_len=T,sliding_window_size=32,d_rel=8,rel_extent=32,loop_start=3,loop_end=3,loop_num_passes=1,n_layers_per_attn_res_block=3,checkpoint_loop=False,xsa_mode='none',depth_heads=1,unit_sconv=False)
    def trial(seed,local,draws):
        torch.manual_seed(seed); m=train.M.Inkling2Mini(cfg);m.init_weights(seed); opt=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.01); touched=0; stream=hashlib.sha256();initial=hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in m.parameters())).hexdigest()
        for step,idx in enumerate(draws):
            x,c,v,mask,lost=batch([data[i] for i in idx]);stream.update(x.numpy().tobytes());touched+=int(lost.sum());wt=torch.tensor([.12,.04,.28,.20,.28,.36,1.24,.96,.42])[c.long()]*v
            if local: wt[lost]=1.24
            z=logits(m,x);nll=F.cross_entropy(z.reshape(-1,tok.vocab_size),x[:,1:].reshape(-1),reduction='none').reshape_as(c);loss=(wt*nll).sum()/wt.sum();assert torch.isfinite(loss);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.param_groups[0]['lr']=.003*min(1.,(step+1)/5)*(.2+.8*(1+math.cos(math.pi*step/(STEPS-1)))/2);opt.step()
        m.eval();by={}
        with torch.no_grad():
            for j in range(0,len(panel),4):
                rs=panel[j:j+4];x,_,_,mask,_=batch(rs);z=logits(m,x);n=F.cross_entropy(z.reshape(-1,tok.vocab_size),x[:,1:].reshape(-1),reduction='none').reshape_as(mask)
                for row,mk,ce in zip(rs,mask,n):
                    b=by.setdefault(row[-1],[0.,0]);b[0]+=float(ce[mk].double().sum());b[1]+=int(mk.sum())
        assert touched>0
        return dict(equal_session_nats=float(np.mean([n/k for n,k in by.values()])),pooled_nats=sum(n for n,k in by.values())/sum(k for n,k in by.values()),targets=sum(k for n,k in by.values()),sessions=len(by),affected_train_exposures=touched,initial=initial,stream=stream.hexdigest())
    out={};print('prepared train/panel windows',len(data),len(panel),flush=True)
    for seed in SEEDS:
        rng=np.random.default_rng(seed+91);draws=[rng.choice(len(data),4,replace=False) for _ in range(STEPS)]; pair={}
        for local in ((False,True) if seed!=202 else (True,False)):
            arm='local' if local else 'session';pair[arm]=trial(seed,local,draws);print(seed,arm,pair[arm],flush=True)
        a,b=pair['local'],pair['session'];assert all(a[k]==b[k] for k in ('initial','stream','targets','sessions','affected_train_exposures'));pair['delta']={k:a[k]-b[k] for k in ('equal_session_nats','pooled_nats')};out[seed]=pair
        (HERE/'results.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':main()
