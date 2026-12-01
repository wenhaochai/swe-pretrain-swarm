"""Fit and select a frozen-base top-K reranker using only reserved training sessions."""
import math
import os

import numpy as np
import torch
import torch.distributed as dist

import model as M
from verifier import K, ROWS, Verifier


@torch.enable_grad()
def fit(model, tok, tokens, cats, offs, holdout, seed, rank, world, out, pointer, dyn_cfg):
    device = model.embed.weight.device
    T = model.c['seq_len']
    checkpoint = os.path.join(out, 'verifier.pt')
    if rank == 0 and os.path.isfile(checkpoint):
        os.remove(checkpoint)  # A disabled/unsupported run must not load an earlier head.
    docs = np.unique(np.asarray(holdout, dtype=np.int64))
    docs = docs[offs[docs,1] - offs[docs,0] >= 2]
    if len(docs) < 3 or T < 2:
        return {'chosen': 0., 'skipped': 'need three distinct nontrivial sessions and context >= 2'}
    shared = np.random.default_rng((seed,486))
    shared.shuffle(docs)
    nval = max(1,len(docs)//5)
    select_docs, audit_docs, train_docs = np.split(docs,[nval,2*nval])
    rng = np.random.default_rng((seed,rank,8492))
    if world > 1:
        cfg_box = [dyn_cfg if rank == 0 else None]
        dist.broadcast_object_list(cfg_box,src=0)
        dyn_cfg = cfg_box[0]
    if dyn_cfg.get('enabled'):
        raise ValueError('verifier requires the static pointer/rendercopy scorer')
    runner = M._M(model,tok,device,T,dyn_cfg=dyn_cfg)
    runner.pointer = pointer
    m = Verifier(model.c['hidden']).to(device)
    if world > 1:
        for p in m.parameters():
            dist.broadcast(p.data,src=0)
    params = list(m.parameters())
    opt = torch.optim.AdamW(params,lr=.002,weight_decay=.01,fused=device.type=='cuda')
    words = model.embed.weight.detach()
    weight = None

    def windows(a,b,first_target):
        # Role labels select *scored targets* only; never pass them into logits.
        raw = np.asarray(tokens[a:b],dtype=np.int64)
        tags = np.asarray(cats[a+1:b])
        rows = np.flatnonzero((tags == 6) | (tags == 7))
        rows = rows[a+rows+1 >= first_target]
        if not len(rows):
            return
        nonlocal weight
        with torch.no_grad():
            ids = torch.as_tensor(raw,device=device)
            h = runner._hidden_static(ids[None])
            if weight is None:
                weight = model.lm_head.weight.detach().to(h.dtype)
        ends = [0, *(np.flatnonzero(raw[:-1] == runner.eos_id)+1), len(ids)]
        for i,j in zip(ends,ends[1:]):
            local = rows[(rows >= i) & (rows < j-1)] - i
            if len(local):
                with torch.no_grad():
                    win = M._ProposalWindow(runner,ids[i:j],raw[i:j],h[i:j],weight)
                yield win, local

    def batch(win, rows):
        with torch.no_grad():
            q = torch.as_tensor(rows,device=device)
            logits = win.logits(rows)
            base,cand = logits.topk(min(K, logits.size(1)),dim=-1)
            y = win.ids[q+1]
            nll = logits.logsumexp(-1) - logits.gather(1,y[:,None]).flatten()
        return q,base,cand,y,nll

    def step(loss):
        opt.zero_grad(set_to_none=True)
        if loss is not None:
            loss.backward()
        if world > 1:
            # An unsupported window does zero work, but participates in exactly
            # the same collective and Adam update as every other rank.
            flat = torch.cat([torch.zeros_like(p).flatten() if p.grad is None else p.grad.flatten()
                              for p in params] + [params[0].new_tensor([float(loss is not None)])])
            dist.all_reduce(flat)
            if flat[-1].item() == 0:
                return
            flat[:-1].div_(flat[-1].clone())
            for p,g in zip(params,flat[:-1].split([p.numel() for p in params])):
                p.grad = g.view_as(p)
        elif loss is None:
            return
        torch.nn.utils.clip_grad_norm_(params,2.)
        opt.step()

    for it in range(128):
        if it == 96:
            opt.param_groups[0]['lr'] *= .3
        a,b = map(int,offs[rng.choice(train_docs)])
        a += int(rng.integers(max(1,b-a-T+1)))
        items = []
        for win,rows in windows(a,min(b,a+T),a+1):
            eligible = rows[win.active[rows]]
            if len(eligible):
                items.append((win,eligible))
        if items:
            win,rows = items[rng.integers(len(items))]
            rows = rng.choice(rows,size=3*ROWS,replace=len(rows)<3*ROWS)
            state = m.prepare(win.ids,runner.eos_id)
        for k in range(3):
            loss = None
            if items:
                q,base,cand,y,_ = batch(win,rows[k*ROWS:(k+1)*ROWS])
                z = m(win.ids,win.h,words,q,cand,base,state)
                delta = z-base
                loss = -(delta*(cand==y[:,None])).sum(1).mean() + .0003*delta.square().mean()
            step(loss)
        if rank==0 and it%32==0:
            print('[verifier] fit window',it,flush=True)

    @torch.no_grad()
    def evaluate(docs, alphas):
        # Prefix-seen and unseen buckets; byte denominators include ALL tagged
        # targets, not just top-K hits or active call rows. Each target occurs
        # at most once across the half-overlap windows.
        stats = torch.zeros(2,5+len(alphas),dtype=torch.float64,device=device)
        for doc in docs[rank::world]:
            lo,hi = map(int,offs[doc]); first = lo+1
            for a in range(lo,hi,max(1,T//2)):
                b = min(a+T,hi)
                for win,rows in windows(a,b,first):
                    state = m.prepare(win.ids,runner.eos_id)
                    proj = m.project_history(win.h) if win.active[rows].any() else None
                    for start in range(0,len(rows),ROWS):
                        r = rows[start:start+ROWS]
                        q,base,cand,y,nll = batch(win,r)
                        key = y.long() << 32
                        seen = torch.searchsorted(state[0],key+q,right=True) > torch.searchsorted(state[0],key)
                        active = torch.as_tensor(win.active[r],device=device)
                        match = cand == y[:,None]
                        byte_counts = torch.as_tensor(tok.pb_lens[y.cpu().numpy()],device=device)
                        cols = [byte_counts,torch.ones_like(y),active,active & match.any(-1),nll]
                        local = np.flatnonzero(win.active[r]); ii = torch.as_tensor(local,device=device)
                        if len(local):
                            adj = m.adjustment(win.ids,win.h,words,q[ii],cand[ii],base[ii],state,proj)
                        for alpha in alphas:
                            gain = torch.zeros_like(nll)
                            if len(local) and alpha:
                                z = m.normalize_topk(base[ii],adj,alpha)
                                gain[ii] = ((z-base[ii])*match[ii]).sum(1)
                            cols.append(gain)
                        values = torch.stack(cols,dim=1).double()
                        for v,mask in enumerate((~seen,seen)):
                            stats[v] += (values*mask[:,None]).sum(0)
                if b == hi:
                    break
                first = b
        if world > 1:
            dist.all_reduce(stats)
        return stats.cpu().numpy()

    def summary(arr):
        by,tokens,active,hits,nll = arr[:5]
        scale = by*math.log(2.)
        return dict(bytes=int(by),tokens=int(tokens),eligible_tokens=int(active),topk_hits=int(hits),
                    base_bpb=nll/scale if by else None,
                    bpb=((nll-arr[5:])/scale).tolist() if by else None,
                    gain_bpb=(arr[5:]/scale).tolist() if by else None)

    m.eval()
    alphas = [0.,.25,.5,1.]
    select = summary(evaluate(select_docs,alphas).sum(0))
    chosen = alphas[int(np.argmax(select['gain_bpb']))] if select['bytes'] else 0.
    if rank == 0 and chosen:
        os.makedirs(out,exist_ok=True)
        torch.save({'weights':m.state_dict(),'alpha':chosen},checkpoint)
    # No fit, selection or checkpoint decision after touching this split.
    audit = evaluate(audit_docs,[chosen])
    result = dict(chosen=chosen,alphas=alphas,fit_docs=len(train_docs),selection_docs=len(select_docs),
                  audit_docs=len(audit_docs),selection=select,audit=summary(audit.sum(0)),
                  audit_seen=summary(audit[1]),audit_unseen=summary(audit[0]))
    if rank==0:
        print('[verifier reserved-train paired; positive gain favors verifier]',result,flush=True)
    return result
