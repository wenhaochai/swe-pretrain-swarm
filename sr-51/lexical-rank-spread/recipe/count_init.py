"""Train-time only: low-rank factors of a sampled directed token PMI matrix."""
import numpy as np
import torch
import torch.nn.functional as F


def sample_pairs(toks, offsets, excluded, vocab, seed, limit=2**22, window=4096):
    # Equal inclusion probability per eligible start, proportional to document
    # length. Short documents contribute all pairs if selected; no cross-doc pair.
    rng = np.random.default_rng(seed)
    ids = np.array([i for i,(a,b) in enumerate(offsets) if i not in excluded and b-a > 1], dtype=np.int64)
    if not len(ids) or limit <= 0:
        return np.empty(0,dtype=np.int64)
    lens = offsets[ids,1] - offsets[ids,0] - 1
    full = int(lens.sum()) <= limit
    if full:
        order = ids
    else:
        # A circular block of pair *indices* has no boundary bias. Rotation
        # never creates a pair from the end of a document to the beginning.
        ends = np.cumsum(lens)
    out = np.empty(min(limit,int(lens.sum())),dtype=np.int64); used = 0; it = 0
    while used < len(out):
        if full:
            j = it; it += 1
        else:
            j = np.searchsorted(ends,rng.integers(int(ends[-1])),side='right')
        a = int(offsets[ids[j],0]); m = int(lens[j]); n = m if full else min(window,len(out)-used)
        if full:
            at = np.arange(m,dtype=np.int64)
        else:
            at = (rng.integers(m)+np.arange(n,dtype=np.int64)) % m
        x = toks[a+at].astype(np.int64); y = toks[a+at+1].astype(np.int64)
        if x.min()<0 or y.min()<0 or x.max()>=vocab or y.max()>=vocab:
            raise ValueError('token ID outside fitted vocabulary')
        out[used:used+n] = x*vocab+y; used += n
    return out


def factors(encoded, vocab, rank, seed, device='cpu'):
    """Count and decompose using O(observed pairs + vocab * rank) space."""
    if len(encoded) == 0:
        return None
    uniq,g = np.unique(encoded,return_counts=True); x,y = np.divmod(uniq,vocab)
    left = np.bincount(x,weights=g,minlength=vocab); right = np.bincount(y,weights=g,minlength=vocab)
    weight = (g/(4+g))*np.maximum(0.,np.log((g*float(len(encoded)))/(left[x]*right[y])))
    keep = weight>0
    if not np.any(keep):
        return None
    x,y,weight = x[keep],y[keep],weight[keep]; rank = min(rank,vocab); l = min(vocab,rank+16)
    def csr(a,b,w):
        ptr = np.r_[0,np.bincount(a,minlength=vocab).cumsum()]; return torch.sparse_csr_tensor(torch.as_tensor(ptr,device=device),torch.as_tensor(b,device=device),torch.as_tensor(w,dtype=torch.float32,device=device),size=(vocab,vocab),device=device)
    A = csr(x,y,weight); ix = np.lexsort((x,y)); AT = csr(y[ix],x[ix],weight[ix]); del ix
    gen = torch.Generator(device=device).manual_seed(seed); omega=torch.randn(vocab,l,generator=gen,device=device)
    q=torch.linalg.qr(A@omega).Q
    for _ in range(2):
        q=torch.linalg.qr(A@torch.linalg.qr(AT@q).Q).Q
    # Only decompose the thin (vocab, l) matrix; never instantiate vocab^2.
    v,s,ut=torch.linalg.svd(AT@q,full_matrices=False); root=s[:rank].sqrt()
    di=(q@ut[:rank,:].T)*root; do=v[:,:rank]*root
    active_l=torch.as_tensor(np.bincount(x,minlength=vocab)>0,device=device)
    active_r=torch.as_tensor(np.bincount(y,minlength=vocab)>0,device=device)
    return di,do,active_l,active_r


def spread_map(rank, width):
    gen = torch.Generator(device="cpu").manual_seed(51832)
    return torch.linalg.qr(torch.randn(width,rank,generator=gen,dtype=torch.float64)).Q.T.float()


@torch.no_grad()
def install(input_weight, output_weight, fitted, special_ids=()):
    if fitted is None:
        return
    di,do,al,ar=fitted
    proj=spread_map(di.shape[1],min(input_weight.shape[1],4*di.shape[1])).to(di)
    di,do=di@proj,do@proj
    for w,d,active in ((input_weight,di,al),(output_weight,do,ar)):
        wpart=w[:,:d.shape[1]]; active=active.clone(); active[list(special_ids)] = False
        active &= d.norm(dim=1)>1e-8
        wpart[active]=(F.normalize(d[active],dim=1)*wpart[active].float().norm(dim=1,keepdim=True)).to(w.dtype)
