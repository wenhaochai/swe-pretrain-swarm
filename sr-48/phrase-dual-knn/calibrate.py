"""Build retrieval memory and calibrate interpolation, using only train sessions."""
import os
import time
import numpy as np
import torch
import torch.distributed as dist
from buildstore import build_shard
from datastore import KNNDataStore
from localexpert import LocalExpert
import mix


def fit_all(M,model,tok,toks,offs,cats,held,out,rank,world,seed,tmp,rope):
    start=time.monotonic()
    device=next(model.parameters()).device
    def barrier():
        if dist.is_initialized(): dist.barrier()
    here=os.path.join(tmp,'knn-work')
    os.makedirs(here,exist_ok=True)
    n=build_shard(model,toks,offs,cats,set(held),here,rank,world,seed=seed,seconds=60.)
    print(f'[retrieval] rank={rank} extracted {n} argument keys',flush=True)
    barrier()
    file=os.path.join(out,'datastore.pt')
    if rank==0:
        store=KNNDataStore.fit_shards(here,range(world),model.c['hidden'],device=device,max_entries=2**20)
        store.save(file)
    barrier()
    if rank!=0: store=KNNDataStore.load(file,device=device)
    canon=M.build_transducer_conjugate_tables(tok,tok.vocab_size)[2]
    local=LocalExpert(tok,canon,tok.eos_id)
    records=[]
    T=model.c['seq_len']
    rng=np.random.default_rng((seed,rank,8291))
    with torch.no_grad():
        for di in held[rank::world]:
            a,b=map(int,offs[di]); lo=int(rng.integers(max(1,b-a-T+1)))+a; hi=min(b,lo+T)
            x=torch.as_tensor(np.array(toks[lo:hi],dtype=np.int64),device=device)
            cat=torch.as_tensor(np.array(cats[lo:hi],dtype=np.int32),device=device)
            q=mix.call_positions(x,tok); q=q[q+1<x.numel()]; q=q[(cat[q+1]==6)|(cat[q+1]==7)]
            if q.numel()==0: continue
            if len(q)>3072: q=q[torch.from_numpy(np.sort(rng.choice(len(q),3072,replace=False))).to(device)]
            cu,_,pos,keep=M.doc_boundaries_and_pos(x[None],eos_id=tok.eos_id)
            h=model.hidden(x,rope[0][pos],rope[1][pos],keep,cu,x.numel(),log_pos=torch.log1p(pos.float()/16.),sink_local=~keep|x.eq(model.c['eot_id']))
            idx,s=mix.neighbors(store,local,h,x,q)
            W=model.lm_head.weight.to(h.dtype)
            parts=[]
            for j in range(0,len(q),512):
                sl=slice(j,j+512); qs=q[sl]; lg=(h[qs]@W.T).float()
                parts.append(mix.signals(lg,[v[sl] for v in idx],[v[sl] for v in s],x[qs+1]))
            records.append(tuple(torch.cat(v).cpu() for v in zip(*parts)))
    torch.save(records,os.path.join(here,f'cal.{rank}.pt'))
    barrier()
    stats={}
    if rank==0:
        all_records=[]
        for r in range(world):
            all_records.extend(torch.load(os.path.join(here,f'cal.{r}.pt'),map_location='cpu',weights_only=True))
        gate,stats=mix.fit_gate(all_records,device,seed)
        torch.save(gate.state_dict(),os.path.join(out,'blend.pt'))
        stats['retrieval_train_seconds']=round(time.monotonic()-start, 2)
        print(f'[retrieval calibration] {stats}',flush=True)
    barrier()
    return stats
