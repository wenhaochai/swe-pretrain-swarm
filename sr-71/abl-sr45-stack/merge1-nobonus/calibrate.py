import math
import numpy as np
import torch
import torch.distributed as dist
import rendercopy as R
import model as M
from nanotb.score import assistant_spans, tool_call_spans, tool_args_spans, model_output_mask, span_bytes


def calibrate_dynamic_eval(model, ctok, head_fisher, holdout_texts, seq_len, dyn_chunk, device, rank, world, use_ddp, smoke_mode=False,pointer=None):
    wrap=M._M(model,ctok,device,seq_len); samples=[[],[]]; totals=np.zeros((2,2))
    if pointer is not None: wrap.pointer=pointer
    with torch.no_grad():
        for d in range(rank,len(holdout_texts),world):
            txt=holdout_texts[d]; ids=ctok.encode(txt)
            spans=tool_args_spans(txt,tool_call_spans(txt,assistant_spans(txt))); mask=model_output_mask(txt,np.asarray(ctok.token_offsets(txt)),spans)
            part=int(d%5==0); totals[part,1]+=span_bytes(txt,spans); prev=0
            for lo in range(0,len(ids),seq_len//2):
                hi=min(lo+seq_len,len(ids)); y=ids[lo:hi]; idx=np.nonzero(mask[lo+1:hi])[0]; idx=idx[idx+lo+1>=prev]; prev=hi
                if len(idx):
                    y_t=torch.as_tensor(y,device=device); logits=wrap.logits(y_t[None])[0]; p,c,f=R.candidates(y,ctok); sel=np.isin(p,idx); p,c,f=p[sel],c[sel],f[sel]
                    for i in range(0,len(idx),256):
                        z=torch.as_tensor(idx[i:i+256],device=device); lg=logits.index_select(0,z); totals[part,0]+=torch.nn.functional.cross_entropy(lg,y_t[z+1],reduction='sum').item()
                    for i in range(0,len(p),512):
                        z=torch.as_tensor(p[i:i+512],device=device); ck=torch.as_tensor(c[i:i+512],device=device); fk=torch.as_tensor(f[i:i+512],device=device)
                        lg=logits.index_select(0,z); g,lse,lp=R.enrich(lg,ck,fk); tgt=y_t[z+1,None]; ll=lg.gather(1,tgt)-lse; hit=(ck==tgt)&(fk[:,:,0]!=0)
                        samples[part].append((g.cpu(),ll.cpu(),hit.cpu()))
                    del logits
                if hi==len(ids):break
    def flatten(rows):
        if not rows:return None
        return tuple(torch.cat(v) for v in zip(*rows))
    local=(flatten(samples[0]),flatten(samples[1]),totals); allparts=[None]*world
    if use_ddp: dist.all_gather_object(allparts,local)
    else: allparts=[local]
    cfg={'enabled':False}; info={}
    if rank==0:
        train=flatten([s[0] for s in allparts if s[0] is not None]); val=flatten([s[1] for s in allparts if s[1] is not None]); raw=np.sum([s[2] for s in allparts],axis=0)
        if train is not None and val is not None:
            data=tuple(v.to(device) for v in train); valid=tuple(v.to(device) for v in val); net=R.Bonus().to(device); opt=torch.optim.AdamW(net.parameters(),lr=.007)
            def cost(features,ll,hit):
                b=net(features); return torch.log1p(torch.exp(b).sum(1))-torch.log1p((torch.exp((b-ll).clamp(max=50))*hit).sum(1))
            with torch.enable_grad():
                for it in range(400):
                    ind=torch.randint(len(data[0]),(512,),device=device); loss=cost(*(v[ind] for v in data)).mean(); opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad(): gain=-sum(cost(*(v[i:i+1024] for v in valid)).sum().item() for i in range(0,len(valid[0]),1024))
            info={'val_docs':sum(i%5==0 for i in range(len(holdout_texts))),'val_pointer_baseline_bpb':raw[1,0]/max(1,raw[1,1])/math.log(2),'val_gain_bpb':gain/max(1,raw[1,1])/math.log(2),'fit_positions':len(data[0]),'val_positions':len(valid[0])}; print('[rendercopy]',info,flush=True)
            if gain>0: cfg['bonus']={k:v.detach().cpu().tolist() for k,v in net.state_dict().items()}
    return cfg,info
