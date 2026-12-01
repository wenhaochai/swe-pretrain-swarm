import os
import torch.nn.functional as F
import numpy as np
import torch
import torch.distributed as dist
import model as M
import plan
from pointer import SessionPointer, tables


def fit(model, ctok, toks, cats, offs, tagger, rank, world, seed, holdout, out):
    device = model.embed.weight.device
    dim = model.c['hidden']
    T = model.c['seq_len']
    head = SessionPointer(dim,*tables(ctok,tagger.canon_lut)).to(device)
    if world > 1:
        for p in head.parameters():
            dist.broadcast(p.data,src=0)
    optim = torch.optim.AdamW(head.parameters(), lr=.002, weight_decay=.005, fused=device.type=='cuda')
    rope = M.rope_tables(T, model.c['rope_dim'],model.c['rope_theta'],device)
    en = ctok.token_to_id('<tool_call>')
    ex = ctok.token_to_id('</tool_call>')
    et = ctok.token_to_id('<|eot_id|>')
    rng = np.random.default_rng((seed,4321,rank))
    val = list(holdout)[rank::world]
    train_docs = np.asarray(sorted(set(range(len(offs))) - set(holdout)))
    stats = torch.zeros(4,device=device)
    plan_stats=torch.zeros(3,device=device)
    for it in range(128 + len(val)):
        train = it < 128
        if train:
            doc = int(rng.choice(train_docs))
        else:
            doc = val[it-128]
        lo,hi = map(int,offs[doc]); lo += int(rng.integers(max(1,hi-lo-T+1))); hi=min(hi,lo+T)
        if hi-lo<2:
            lo,hi=map(int,offs[0]); hi=min(hi,lo+T)
        ids = torch.from_numpy(np.array(toks[lo:hi], dtype=np.int64)).to(device)
        tags = np.array(cats[lo+1:hi]); qi = np.flatnonzero((tags==6)|(tags==7))
        if not len(qi): qi = np.arange(len(ids)-1)
        with torch.no_grad():
            cu,_,pos,dk = M.doc_boundaries_and_pos(ids[None],ctok.eos_id)
            h = model.hidden(ids,rope[0][pos],rope[1][pos],dk,cu,len(ids),log_pos=torch.log1p(pos.float()/16.),sink_local=(~dk)|(ids==et)).detach()
            bare=h; h,_,_=plan.update(model.plan,h,ids,dk.reshape(-1),model.c)
            W = model.lm_head.weight.to(h.dtype)
        for rnd in range(3 if train else 5):
            ix=torch.tensor(rng.choice(qi,size=128,replace=len(qi)<128),device=device)
            lm=(h[ix]@W.T).float()
            tgt=ids[ix+1]
            with torch.set_grad_enabled(train):
                state=head.prepare(ids,h)
                nll,base=head(ids,h,ix,lm,state,tgt)
            if train:
                optim.zero_grad(set_to_none=True); nll.mean().backward()
                if world>1:
                    grad=torch.cat([p.grad.flatten() for p in head.parameters()]); dist.all_reduce(grad); grad.div_(world)
                    for p,g in zip(head.parameters(),grad.split([p.numel() for p in head.parameters()])): p.grad.copy_(g.view_as(p))
                torch.nn.utils.clip_grad_norm_(head.parameters(),2.)
                if it==96:
                    optim.param_groups[0]['lr']=.00065
                optim.step()
            else:
                off=F.cross_entropy((bare[ix]@W.T).float(),tgt,reduction='sum')
                plan_stats+=torch.stack((base.sum(),off,torch.as_tensor(ctok.pb_lens[tgt.cpu().numpy()].sum(),device=device)))
                stats += torch.stack((nll.sum(),base.sum(),torch.as_tensor(nll.numel(),device=device),torch.as_tensor(ctok.pb_lens[tgt.cpu().numpy()].sum(),device=device)))
        if it%32==0 and rank==0: print('[pointer] doc batch',it,'mean nll/base',float(nll.mean()),float(base.mean()),flush=True)
    if world>1:
        dist.all_reduce(stats); dist.all_reduce(plan_stats)
    if rank==0:
        print('[plan train-holdout] raw LM on/off nats + bytes',plan_stats.tolist(),flush=True)
        print('[pointer train-holdout sampled] nll/base/tokens/bytes',stats.tolist(),flush=True)
        torch.save(head.state_dict(),os.path.join(out,'pointer.pt'))

    return head.eval()
