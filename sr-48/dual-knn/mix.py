"""Conditional interpolation of a parametric LM and two causal retrieval models."""
import torch
import torch.nn as nn


def call_positions(ids, tok):
    opens = ids.eq(tok.token_to_id('<tool_call>'))
    closes = ids.eq(tok.token_to_id('</tool_call>')) | ids.eq(tok.eos_id) | ids.eq(tok.token_to_id('<|eot_id|>'))
    t = torch.arange(1, ids.numel() + 1, device=ids.device)
    return ((opens * t).cummax(0).values > (closes * t).cummax(0).values).nonzero().flatten()


def signals(lg, nids, scores, target=None):
    logp = lg.float().log_softmax(-1)
    # Compact enough to cache calibration examples, no dense vocabulary tensors.
    top, token = logp.max(-1)
    s = torch.stack(scores, 1)
    indices = torch.stack(nids, 1)
    lp_cand = logp.gather(-1, indices.flatten(1)).view_as(s)
    match_top = indices == token[:,None,None]
    # Agreement with each expert's highest-scoring token.
    agr = (indices == indices[:,:,:1])
    other_agr = (indices == indices.flip([1])[:,:,:1])
    return (top, s, lp_cand, match_top, agr, other_agr,
            None if target is None else (indices == target[:,None,None]),
            None if target is None else logp.gather(1,target[:,None]).squeeze(1))


class Blend(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(21,32),nn.Tanh(),nn.Linear(32,2))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, -1.8)
        self.log_precision = nn.Parameter(torch.tensor([3.6,3.6]))

    def parts(self, sig):
        top,s,lp,match,agr,other,_,_ = sig
        valid = torch.isfinite(s[:,:,0])
        peak = s[:,:,0].masked_fill(~valid,0.)
        gap = (peak[:,:,None]-s).clamp(0,1.)
        p = (s.masked_fill(~torch.isfinite(s),-100.)*self.log_precision.clamp(1.,6.).exp()[None,:,None]).softmax(-1)
        def mean(x): return (p*x).sum(-1)
        summary = torch.cat([(top/4.).clamp(-3.,0.)[:,None], (peak-.6)*4., gap[:,:,1]*12., gap[:,:,-1]*6.,
                             mean(lp.clamp(-20.,0.))/5., (lp[:,:,0]/5.).clamp(-4.,0.), mean(match), mean(agr), mean(other),
                             p[:,:,0], p.square().sum(-1)],dim=-1)
        lr = self.net(summary.float()).masked_fill(~valid,-90.)
        w = torch.cat([torch.zeros_like(lr[:,:1]),lr],1).softmax(1)
        return p,w

    def nll(self,sig):
        p,w = self.parts(sig)
        pk = (p*sig[-2]).sum(-1)
        pg = sig[-1].exp()
        return -(w[:,0]*pg+(w[:,1:]*pk).sum(-1)).clamp_min(1e-32).log()

    @torch.no_grad()
    def compose(self,lg, idx, s):
        sig=signals(lg,idx,s)
        p,w=self.parts(sig)
        # Relative logit correction applied only to tokens supported by either expert.
        # For numerical safety and auditability, compute directly in probability space.
        pr=lg.float().softmax(-1)*w[:,:1]
        for i,ix in enumerate(idx):
            pr.scatter_add_(1,ix,(p[:,i]*w[:,i+1:i+2]))
        return pr.clamp_min(1e-32).log()


def neighbors(store, local, h, ids, q):
    train_idx, train_sim = store.neighbors(h[q], k=32, nprobe=4)
    local_idx, local_sim = local.neighbors(h,ids,q)
    return [train_idx.long(),local_idx.long()],[train_sim,local_sim]


def fit_gate(records, device, seed):
    if not records: raise ValueError('no held-train argument tokens for interpolation calibration')
    torch.manual_seed(seed + 5637)
    split = max(1,len(records)*4//5)
    def cat(rows): return [torch.cat(v,0).to(device) for v in zip(*rows)]
    tr=cat(records[:split]); va=cat(records[split:] or records[:split]); g=Blend().to(device)
    opt=torch.optim.AdamW(g.parameters(),lr=.008,weight_decay=.006)
    best = None
    for step in range(321):
        if step%40==0:
            with torch.no_grad():
                loss=g.nll(va).mean().item()
                if best is None or loss < best[0]: best=(loss,{k:v.detach().clone() for k,v in g.state_dict().items()})
        if step==320: break
        ix=torch.randint(len(tr[0]),(min(2048,len(tr[0])),),device=device)
        loss=g.nll([v[ix] for v in tr]).mean(); opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    g.load_state_dict(best[1]); g.eval()
    with torch.no_grad():
        p,w=g.parts(va); pg=va[-1].exp(); pk=(p*va[-2]).sum(-1)
        stats={'base_nll':float(-va[-1].mean()),'blend_nll':best[0], 'train_rows':len(tr[0]),'check_rows':len(pg), 'avg_weights':w.mean(0).tolist(),'precision':g.log_precision.exp().tolist()}
        for i,name in enumerate(['train_knn','local_knn']):
            q=(w[:,0]*pg+w[:,i+1]*pk[:,i])/(w[:,0]+w[:,i+1]); stats[name+'_nll']=float(-q.clamp_min(1e-32).log().mean())
    return g,stats
