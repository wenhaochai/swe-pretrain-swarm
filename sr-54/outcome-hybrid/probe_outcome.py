"""Paired diagnostic only: never used to pick a checkpoint or control."""
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import model as M


@torch.no_grad()
def probe(model, tok, toks, cats, offs, docs, outcomes, device, rank, world):
    context = int(model.c['seq_len'])
    c,s = M.rope_tables(context,model.c['rope_dim'],model.c['rope_theta'],device)
    stats = torch.zeros((3,5), dtype=torch.float64, device=device)
    # Same center crop for each of the three controls. All records are from the
    # train split's reserved sessions, disaggregated by their recorded outcome.
    for doc in list(docs)[:48][rank::world]:
        lo,hi = map(int,offs[doc]); lo += max(0, hi-lo-context)//2; hi=min(hi,lo+context)
        y=np.asarray(toks[lo:hi],dtype=np.int64); cat=cats[lo+1:hi]
        row=np.flatnonzero((cat==6)|(cat==7)); label=int(outcomes[doc])
        if not len(row): continue
        x=torch.as_tensor(y,device=device); q=torch.as_tensor(row,device=device)
        cu,_,p,keep=M.doc_boundaries_and_pos(x[None],tok.eos_id)
        co,si=c[p],s[p]; lp=torch.log1p(p.float()/16); sink=(~keep)|(x==model.c['eot_id'])
        for i,u in enumerate((1.,0.,-1.)):
            h=model.hidden(x,co,si,keep,cu,len(x),log_pos=lp,sink_local=sink,outcome=u)
            W=model.lm_head.weight.to(h.dtype)
            for r in q.split(512):
                loss=F.cross_entropy((h[r]@W.T).float(),x[r+1],reduction='sum')
                stats[label,i]+=loss / np.log(2.)
        stats[label,3]+=float(tok.pb_lens[y[row+1]].sum()); stats[label,4]+=len(row)
    if world>1: dist.all_reduce(stats)
    if rank==0:
        for label,line in zip(('missing','failed','resolved'),stats.tolist()):
            if line[3]>0:
                print(f'[outcome_probe] {label} bytes={int(line[3])} targets={int(line[4])} ' +
                      ' '.join(f'{key}={value/line[3]:.7f}' for key,value in zip(('plus','zero','minus'),line[:3])),flush=True)
