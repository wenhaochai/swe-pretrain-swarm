import os
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import model as M
from topic import TopicAdapter


def fit_topic(model, ptr, tok, toks, cats, offs, holdout, rank, world, seed, out):
    device = model.embed.weight.device
    W = model.lm_head.weight.detach().to(torch.bfloat16 if device.type=='cuda' else torch.float32)
    V, dim = W.shape
    T = model.c['seq_len']
    train_docs = np.array(sorted(set(range(len(offs))) - set(holdout)))
    rng = np.random.default_rng((seed,816,rank))
    counts = np.full(V, 1., dtype=np.float64)
    for d in rng.choice(train_docs,size=min(512,len(train_docs)),replace=False):
        lo,hi=map(int,offs[d]); counts += np.bincount(toks[lo:hi:4],minlength=V)
    prior = torch.tensor(counts,device=device)
    if world>1: dist.all_reduce(prior)
    head = TopicAdapter(dim,prior/prior.sum()).to(device)
    if world>1:
        for p in head.parameters(): dist.broadcast(p.data,src=0)
    opt = torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.025,fused=device.type=='cuda')
    rope = M.rope_tables(T, model.c['rope_dim'],model.c['rope_theta'],device)
    marks = [tok.token_to_id(t) for t in ('<tool_call>','</tool_call>','<|eot_id|>')]
    stats = torch.zeros(6,device=device,dtype=torch.float64)
    scales = (0., .35, .7, 1.)
    val = list(holdout)[rank::world]
    for i in range(160+len(val)):
        train = i<160
        doc = int(rng.choice(train_docs)) if train else val[i-160]
        lo,hi=map(int,offs[doc]); lo+=int(rng.integers(max(1,hi-lo-T+1))); hi=min(hi,lo+T)
        ids = torch.tensor(np.array(toks[lo:hi],np.int64),device=device)
        tag = np.asarray(cats[lo+1:hi]); qi = np.flatnonzero((tag==6)|(tag==7))
        if not len(qi):
            if not train: continue
            qi=np.arange(len(ids)-1)
        with torch.no_grad():
            cu,_,pos,dk=M.doc_boundaries_and_pos(ids[None],tok.eos_id)
            h=model.hidden(ids,rope[0][pos],rope[1][pos],dk,cu,len(ids),log_pos=torch.log1p(pos.float()/16.),sink_local=(~dk)|(ids==marks[-1]))
            ps=ptr.prepare(ids,h)
        for rnd in range(3 if train else 5):
            ix=torch.tensor(rng.choice(qi,128,replace=len(qi)<128),device=device)
            with torch.no_grad():
                lp=ptr(ids,h,ix,(h[ix].to(W.dtype)@W.T).float(),ps)
                y=ids[ix+1]
            with torch.set_grad_enabled(train):
                state=head.prepare(ids,model.embed.weight,*marks)
                dlog=head(h,ix,lp,W,state)
                if train:
                    loss=F.cross_entropy(lp+dlog,y)
                    opt.zero_grad(set_to_none=True); loss.backward()
                    if world>1:
                        grad=torch.cat([p.grad.flatten() for p in head.parameters()]); dist.all_reduce(grad); grad.div_(world)
                        for p,g in zip(head.parameters(),grad.split([p.numel() for p in head.parameters()])): p.grad.copy_(g.view_as(p))
                    torch.nn.utils.clip_grad_norm_(head.parameters(),1.)
                    if i==120: opt.param_groups[0]['lr']=.0003
                    opt.step()
                else:
                    for j,s in enumerate(scales): stats[j]+=F.cross_entropy(lp+s*dlog,y,reduction='sum')
                    stats[4]+=len(y); stats[5]+=int(tok.pb_lens[y.cpu().numpy()].sum())
        if train and rank==0 and i%40==0: print('[topic] doc batch',i, 'nll',float(loss.detach()),flush=True)
    if world>1: dist.all_reduce(stats)
    if rank==0:
        values=stats.tolist(); best=int(stats[:4].argmin())
        print('[topic paired holdout] scales/nll/tokens/bytes',scales,values,flush=True)
        if best and values[0]-values[best]>.0003*values[4]:
            head.scale.fill_(scales[best]); torch.save(head.state_dict(),os.path.join(out,'topic.pt'))
            print('[topic] using scale',scales[best],flush=True)
        else: print('[topic] no reliable gain; using pointer only',flush=True)
