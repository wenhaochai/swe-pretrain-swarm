"""Fit the nonlinear proposal correction on windows from /data/train only."""
import math
import os
import numpy as np
import torch
import torch.distributed as dist
import model as M
from verifier import Verifier, call_rows, K


def fit(model, tok, tokens, cats, offs, holdout, seed, rank, world, out):
    device = model.embed.weight.device
    d, T = model.c['hidden'], model.c['seq_len']
    m = Verifier(d).to(device)
    if world > 1:
        for p in m.parameters(): dist.broadcast(p.data,src=0)
    opt = torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.01,fused=device.type=='cuda')
    enter, close, eot = [tok.token_to_id(x) for x in ('<tool_call>','</tool_call>','<|eot_id|>')]
    rng = np.random.default_rng((seed,rank,8492))
    split = np.array(holdout, dtype=np.int64)
    if len(split) < 2*world:
        if rank==0: print('[verifier] insufficient reserved sessions; skipped',flush=True)
        return {}
    rng_shared = np.random.default_rng((seed,486)); rng_shared.shuffle(split)
    val = split[:min(len(split)//3,64)][rank::world]
    train = split[min(len(split)//3,64):]
    W = model.lm_head.weight.detach().to(torch.bfloat16 if device.type=='cuda' else torch.float32)
    E = model.embed.weight.detach()
    rope = M.rope_tables(T,model.c['rope_dim'],model.c['rope_theta'],device)
    nfit = 128
    alphas = [0., .25, .5, 1.]
    stats = torch.zeros(len(alphas)+3, dtype=torch.float64, device=device)
    for it in range(nfit+len(val)):
        training = it<nfit
        doc = int(rng.choice(train)) if training else int(val[it-nfit])
        a,b = map(int,offs[doc]); a+=int(rng.integers(max(1,b-a-T+1))); b=min(b,a+T)
        ids=torch.as_tensor(np.array(tokens[a:b],dtype=np.int64),device=device)
        c=np.array(cats[a+1:b]); rows=np.flatnonzero((c==6)|(c==7))
        with torch.no_grad():
            eligible=call_rows(ids,enter,close,eot).cpu().numpy()
            rows=np.intersect1d(rows,eligible,assume_unique=True)
            if len(ids)<2: raise ValueError('reserved session shorter than two tokens')
            cu,_,p,dk=M.doc_boundaries_and_pos(ids[None],tok.eos_id)
            h=model.hidden(ids,rope[0][p],rope[1][p],dk,cu,len(ids),log_pos=torch.log1p(p.float()/16),sink_local=(~dk)|(ids==eot)).detach()
            state=m.prepare(ids,tok.eos_id)
        if training and it==nfit*3//4:
            for group in opt.param_groups: group['lr']*=.3
        # Three disjoint random subsets unless there are very few argument tokens.
        if training:
            ix=rng.choice(rows, size=384, replace=len(rows)<384) if len(rows) else np.zeros(384,dtype=np.int64)
        else:
            ix=rng.choice(rows,size=min(1024,len(rows)),replace=False)
        for arr in np.array_split(ix,3 if training else max(1,(len(ix)+127)//128)):
            if not len(arr):continue
            q=torch.as_tensor(arr,device=device)
            with torch.no_grad():
                logits=(h[q]@W.T).float(); base,cand=logits.topk(K,dim=-1); target=ids[q+1]; match=(cand==target[:,None]); lp=logits.gather(1,target[:,None]).flatten()-logits.logsumexp(-1)
            with torch.set_grad_enabled(training):
                z=m(ids,h,E,q,cand,base,state)
                delta=z-base
                if training:
                    loss=(-((delta*match).sum(-1)).mean()+.0003*delta.square().mean())*bool(len(rows))
                    opt.zero_grad(set_to_none=True);loss.backward()
                    if world>1:
                        flat=torch.cat([p.grad.flatten() for p in m.parameters()]);dist.all_reduce(flat);flat.div_(world)
                        for p,g in zip(m.parameters(),flat.split([p.numel() for p in m.parameters()])):p.grad.copy_(g.view_as(p))
                    torch.nn.utils.clip_grad_norm_(m.parameters(),2.);opt.step()
                else:
                    for k,al in enumerate(alphas):
                        z=base+al*delta; delta_k=(z-base)+(base.logsumexp(-1)-z.logsumexp(-1))[:,None]; stats[k]+=(-lp-(delta_k*match).sum(-1)).sum()
                    stats[-3]+=int(tok.pb_lens[target.cpu().numpy()].sum());stats[-2]+=len(q);stats[-1]+=match.sum()
        if rank==0 and it%32==0:print(f'[verifier] window {it}/{nfit+len(val)}',flush=True)
    if world>1:dist.all_reduce(stats)
    s=stats.tolist(); bits=[x/max(1.,s[-3])/math.log(2.) for x in s[:len(alphas)]]; idx=int(np.argmin(bits))
    result=dict(bpb=bits,alphas=alphas,chosen=alphas[idx],bytes=s[-3],tokens=s[-2],topk_hits=s[-1]);
    if rank==0:
        print('[verifier reserved-train paired]',result,flush=True)
        if idx:torch.save({'weights':m.state_dict(),'alpha':alphas[idx]},os.path.join(out,'verifier.pt'))
    return result
