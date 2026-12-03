"""Exact reference for a K-label positive readout correction, without a dense V-label lookup.

Only the reference and tests are provided, not a production kernel. Empty slots use zero
bonus; all positive slots in each row must have distinct labels. As in the fused CE,
base logits and gradients are streamed over vocabulary; only K selected labels need
irregular accesses. Softcap derivatives are with respect to raw pre-cap logits.
"""
import torch


def row_ce(raw, bias, ids, bonus, target, conj, beta, weight):
    """Return per-row weighted loss and gradient w.r.t. raw. Assumes valid target IDs."""
    s = ((raw + 5) / 7.5).sigmoid()
    z = 23*s + bias
    logz = z.logsumexp(-1)
    z_k = z.gather(1, ids)
    p = (z-logz[:, None]).exp()
    delta = (z_k-logz[:, None]).exp()*bonus.expm1()
    # Z' / Z = 1 + sum_{k} p_k (exp(b_k)-1). Nonnegative summands.
    renorm = 1 + delta.sum(-1)
    logz1 = logz + delta.sum(-1).log1p()
    def stored(y):
        return z.gather(1, y[:,None]).flatten() + ((ids==y[:,None])*bonus).sum(-1)
    beta = torch.where((conj>=0)&(conj!=target), beta, 0.)
    conj = conj.clamp_min(0)
    loss = weight * (logz1 - ((1-beta)*stored(target)+beta*stored(conj)))
    # Dense pass writes p/renorm; sparse pass adds delta/renorm, not exp(b)/renorm.
    p.scatter_add_(1, ids, delta)
    p /= renorm[:,None]
    p.scatter_add_(1, target[:,None], (beta-1)[:,None])
    p.scatter_add_(1, conj[:,None], -beta[:,None])
    return loss, p*(weight[:,None] * (23/7.5)*s*(1-s))


def test(dtype):
    torch.manual_seed(8703)
    max_l=max_g=0.
    for v,k in [(32,1),(64,32),(8192,32)]:
        n=15; bias=torch.randn(v,dtype=dtype); ids=torch.stack([torch.randperm(v)[:k] for _ in range(n)])
        bonus=torch.rand(n,k,dtype=dtype)*3.;bonus[:3]=0; ids[:3]=0
        bonus[3:6,k//2:]=0;ids[3:6,k//2:]=0
        target=torch.randint(v,(n,)); target[3:8]=ids[3:8,0];conj=torch.cat([target[:3],ids[3:8,-1],torch.full((n-8,),-1)])
        beta=.1*torch.rand(n,dtype=dtype);weight=torch.rand(n,dtype=dtype);weight[1]=0
        for scale in [0.,1.,50.]:
            raw=(torch.randn(n,v,dtype=dtype)*scale).requires_grad_()
            z=23*((raw+5)/7.5).sigmoid()+bias
            z=z.scatter_add(1,ids,bonus);logs=z.log_softmax(-1);idx=torch.arange(n);b=torch.where((conj>=0)&(conj!=target),beta,0.)
            reference= -weight*((1-b)*logs[idx,target]+b*logs[idx,conj.clamp_min(0)])
            grad,=torch.autograd.grad(reference.sum(),raw)
            loss,g=row_ce(raw.detach(),bias,ids,bonus,target,conj,beta,weight)
            tol=5e-6 if dtype==torch.float32 else 1e-13
            torch.testing.assert_close(loss,reference,atol=tol,rtol=tol)
            torch.testing.assert_close(g,grad,atol=tol,rtol=tol)
            max_l=max(max_l,(loss-reference).detach().abs().max().item());max_g=max(max_g,(g-grad).abs().max().item())
    return max_l,max_g


if __name__=='__main__':
    torch.set_num_threads(1)
    for dtype in [torch.float64,torch.float32]:print(dtype,'max |loss diff|, |gradient diff|:',test(dtype))
