"""Exact two-level softmax; learned matrix rows stored as [singletons | gates | tail tokens]."""
import numpy as np
import torch
import torch.nn.functional as F

SHORT=4096
BLOCK=4096


def token_spellings(tokenizer,vocab):
    # Missing native IDs are allowed; group those by their original frequency rank on ties.
    return [tokenizer.id_to_token(i) or '' for i in range(vocab)]


def layout(counts,short=SHORT,block=BLOCK,spellings=None):
    # Stable sort preserves token id order on ties. Finite support includes unseen native tokens.
    mass=np.asarray(counts,dtype=np.float64)+.25
    order=np.argsort(-mass,kind='stable'); short=min(short,len(order)); tails=order[short:]
    if spellings is not None:
        assert len(spellings)==len(order)
        for i in range(0,len(tails),4*block):
            band=tails[i:i+4*block]
            band[:]=sorted(band,key=spellings.__getitem__)
    roots=np.add.reduceat(mass[tails],np.arange(0,len(tails),block)) if len(tails) else np.empty(0)
    bias=np.log(np.concatenate([mass[order[:short]],roots,mass[tails]]))
    ordinal=np.empty(len(order),np.int64); ordinal[order]=np.arange(len(order))
    return torch.from_numpy(ordinal),torch.from_numpy(bias).float(),len(roots)


def sample_counts(src,vocab,seed):
    rng=np.random.default_rng(seed+8921); width=min(4096,len(src)); out=np.zeros(vocab,np.int64)
    for start in rng.integers(0,len(src)-width+1,size=min(2048,max(1,len(src)//width))):
        out+=np.bincount(src[start:start+width],minlength=vocab)
    return out


def log_probs(h,w,bias,ordinal,short=SHORT,block=BLOCK):
    v=len(ordinal); short=min(short,v); ng=(v-short+block-1)//block; nr=short+ng
    root=F.log_softmax((h@w[:nr].to(h.dtype).T).float()+bias[:nr],dim=-1)
    out=torch.empty(len(h),v,device=h.device,dtype=torch.float32); out[:,:short]=root[:,:short]
    for g,lo in enumerate(range(nr,len(w),block)):
        hi=min(lo+block,len(w)); child=F.log_softmax((h@w[lo:hi].to(h.dtype).T).float()+bias[lo:hi],dim=-1)
        out[:,lo-ng:hi-ng]=root[:,short+g,None]+child
    return out.index_select(1,ordinal)


class RoutedCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx,h,w32,tgt,weights,chunk,gw,bias,ordinal,short,block):
        v=len(ordinal); short=min(short,v); ng=(v-short+block-1)//block; nr=short+ng
        pos=ordinal[tgt]; group=(pos-short).div(block,rounding_mode='floor').clamp_min(-1)
        root_id=torch.where(pos<short,pos,short+group)
        den=weights.sum().clamp_min(1.); loss=h.new_zeros((),dtype=torch.float32); gh=torch.zeros_like(h)
        w=w32.to(h.dtype); gw.zero_()
        def node(a,b,hx,target,mask,grad_h):
            for k in range(0,len(hx),chunk):
                x=hx[k:k+chunk]; y=target[k:k+chunk]; scale=mask[k:k+chunk]/den
                lg=(x@w[a:b].T).float()+bias[a:b]; norm=lg.logsumexp(-1)
                loss.add_(((norm-lg.gather(1,y[:,None]).squeeze(1))*scale).sum())
                prob=(lg-norm[:,None]).exp(); prob.scatter_add_(1,y[:,None],-torch.ones_like(y[:,None],dtype=prob.dtype))
                grad=(prob*scale[:,None]).to(h.dtype); gw[a:b].add_((grad.T@x).float()); grad_h[k:k+chunk]=grad@w[a:b]
        node(0,nr,h,root_id,weights,gh)
        perm=torch.argsort(group); sizes=torch.bincount(group+1,minlength=ng+1).tolist(); off=sizes[0]
        for g,n in enumerate(sizes[1:]):
            if not n: continue
            idx=perm[off:off+n]; off+=n; lo=nr+g*block; hi=min(lo+block,len(w))
            x=h.index_select(0,idx); dx=torch.empty_like(x); node(lo,hi,x,pos[idx]-(short+g*block),weights[idx],dx)
            gh.index_copy_(0,idx,gh.index_select(0,idx)+dx)
        ctx.save_for_backward(gh); return loss

    @staticmethod
    def backward(ctx,go):
        gh,=ctx.saved_tensors
        return gh*go.to(gh.dtype),None,None,None,None,None,None,None,None,None
