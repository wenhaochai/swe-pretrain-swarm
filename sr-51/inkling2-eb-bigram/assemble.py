"""Build the static empirical-Bayes bigram table from rank-local TRAIN pairs.

Global counts, not local top-Ks, determine which continuations survive. Route
compact records to the owner of each predecessor row. No rank allocates V*V.
The assembly call is collective even for a rank that observed no pairs.
"""
import numpy as np
import torch
import torch.distributed as dist


def route_records(pairs, vocab, device, world):
    key, cnt = np.unique(pairs, return_counts=True)
    chunk = (vocab+world-1)//world
    owner = key//(vocab*chunk)
    # np.unique sorts keys, so destination records already form contiguous runs.
    sizes = np.bincount(owner, minlength=world)
    snd = torch.from_numpy(np.column_stack((key,cnt))).to(device)
    if world == 1:
        return snd.cpu().numpy()
    send_sizes = torch.as_tensor(sizes, device=device); recv_sizes = torch.empty_like(send_sizes)
    dist.all_to_all_single(recv_sizes,send_sizes)
    out_sizes = recv_sizes.cpu().tolist()
    recv = torch.empty((sum(out_sizes),2),dtype=torch.int64,device=device)
    dist.all_to_all_single(recv,snd,output_split_sizes=out_sizes,input_split_sizes=sizes.tolist())
    return recv.cpu().numpy()


def owned(records, marginal, start, span, vocab, k):
    labels = np.zeros((span,k),np.int32); values = np.zeros((span,k),np.float32)
    if not len(records): return labels,values
    key,inv = np.unique(records[:,0],return_inverse=True);counts=np.zeros(len(key),np.int64)
    np.add.at(counts,inv,records[:,1]); x,y=np.divmod(key,vocab);x-=start
    assert x.min()>=0 and x.max()<span
    mass = np.bincount(x,weights=counts,minlength=span)
    p_y = marginal[y]
    val = .5*np.clip(np.log((counts+64*p_y)/((mass[x]+64)*p_y)),0,6)
    i = np.flatnonzero((counts>=3)&(val>0))
    if len(i):
        i = i[np.lexsort((y[i],-counts[i],x[i]))]
        r=np.arange(len(i));r-=np.maximum.accumulate(np.where(np.r_[True,np.diff(x[i])!=0],r,0))
        ii=i[r<k]; rr=r[r<k];labels[x[ii],rr]=y[ii];values[x[ii],rr]=val[ii]
    return labels,values


def build(pairs, vocab, device, k=32):
    """pairs = flat int64 array of x*V+y (predecessor, argument target)."""
    rank,world=(dist.get_rank(),dist.get_world_size()) if dist.is_initialized() else (0,1)
    pairs=np.asarray(pairs,np.int64)
    if pairs.ndim!=1 or len(pairs) and (pairs.min()<0 or pairs.max()>=vocab*vocab):
        raise ValueError('invalid packed pair')
    counts=torch.from_numpy(np.bincount(pairs%vocab,minlength=vocab)).to(device)
    if world>1:dist.all_reduce(counts)
    smooth=counts.cpu().numpy().astype(np.float64)+8.; p=smooth/smooth.sum()
    if counts.sum().item()==0:raise ValueError('no argument targets on any rank')
    span=(vocab+world-1)//world
    rec=route_records(pairs,vocab,device,world)
    labels,vals=owned(rec,p,rank*span,span,vocab,k)
    def collect(arr):
        shard=torch.from_numpy(arr).to(device)
        if world==1:return shard
        out=torch.empty((world*span,k),dtype=shard.dtype,device=device)
        dist.all_gather_into_tensor(out,shard)
        return out[:vocab]
    return torch.from_numpy(np.log(p).astype(np.float32)).to(device),collect(labels),collect(vals)
