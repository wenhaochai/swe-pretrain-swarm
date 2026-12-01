import os
import time
import numpy as np
import torch
import torch.distributed as dist
import model as M
import retrieval as R


def calibrate(model, tok, toks, cats, offsets, docs, args, rank, world, device):
    """Fit mixture on held-out train trajectories; compute paired out-of-fit delta."""
    tm = time.monotonic()
    index = R.Retrieval(args.out, tok)
    net = M._M(model, tok, device, args.seq_len)
    train, valid = [], []
    total = [0,0]
    for j,d in enumerate(docs):
        if j % world != rank:
            continue
        start, end = map(int, offsets[d]); stride = args.seq_len // 2
        for lo in range(start,end,stride):
            hi = min(end,lo+args.seq_len)
            x = np.array(toks[lo:hi],dtype='int64'); cat = cats[lo:hi]
            row = index.rows(x); row = row[(row<len(x)-1) & (row >= (0 if lo==start else stride-1))]
            row = row[(cat[row+1]==6)|(cat[row+1]==7)]
            side = int(j % 4 == 0); total[side] += len(row)
            if len(row):
                with torch.no_grad():
                    lg = net.logits(torch.as_tensor(x,device=device)[None])[0]
                    y = torch.as_tensor(x,device=device)
                    for r,c,z,f,l in index.chunks(x,lg,row):
                        target = y[r+1]; p0 = (l.gather(1,target[:,None]).squeeze(1)-z).exp(); pexpert = (target[:,None,None]==c).float().mean(-1)
                        (valid if side else train).append(torch.cat([f,p0[:,None],pexpert],-1).cpu().numpy())
                    del lg
            if hi == end:
                break
    def joined(x):
        return np.concatenate(x) if x else np.empty((0,R.NF+3),np.float32)
    local = (joined(train),joined(valid),total)
    if world > 1:
        parts = [None]*world if rank==0 else None
        dist.gather_object(local,parts,dst=0)
    else:
        parts=[local]
    if rank==0:
        train = np.concatenate([a for a,_,_ in parts]); valid = np.concatenate([b for _,b,_ in parts]); n,m = np.sum([n for _,_,n in parts],axis=0)
        if len(train) and len(valid):
            params = R.fit_gate(train,device)
            z = torch.tensor(valid,device=device); w=R.gate(z[:,:R.NF],params); p=z[:,R.NF:]
            delta=((w*p).sum(-1).clamp_min(1e-30).log2()-p[:,0].clamp_min(1e-30).log2()).sum().item()/max(1,m)
            print(f'[retrieval] fit {len(train)}/{n}, independent check {len(valid)}/{m}, saved bits per arg token={delta:.5f}, mean weights={w.mean(0).tolist()}',flush=True)
            if delta>0:
                torch.save([a.cpu() for a in params],os.path.join(args.out,'retrieval_gate.pt'))
        print(f'[retrieval] calibration {time.monotonic()-tm:.2f}s',flush=True)
    if world>1:
        dist.barrier()


def edits_calibrate(model,tok,toks,cats,offsets,docs,args,rank,world,device):
    import edits as E
    tm=time.monotonic(); expert=E.Expert(args.out,tok); idx=R.Retrieval(args.out,tok)
    gp=os.path.join(args.out,'retrieval_gate.pt'); g=torch.load(gp,map_location=device) if os.path.isfile(gp) else None
    net=M._M(model,tok,device,args.seq_len); parts=[[],[]]; total=np.zeros(2,dtype='int64'); stride=args.seq_len//2
    for j,d in enumerate(docs):
        if j%world != rank: continue
        side=int(j%4==0); start,end=map(int,offsets[d]); lo=start
        while lo<end:
            hi=min(end,lo+args.seq_len);x=np.array(toks[lo:hi],dtype='int64'); cat=cats[lo:hi]; first=1 if lo==start else stride
            total[side]+=tok.pb_lens[x[first:][(cat[first:]==6)|(cat[first:]==7)]].sum()
            if any(kind=='start' for kind,p,v in expert.stream.events(x)):
                with torch.no_grad():
                    y=torch.as_tensor(x,device=device);lg=net.logits(y[None])[0]
                    if g is not None: idx.apply(x,lg,g)
                    for r,c,w,z,f,l in expert.chunks(x,lg):
                        t=r+1;mask=(t>=first)&(t<len(x));t=t.clamp_max(len(x)-1);cat_t=torch.as_tensor(np.array(cat),device=device)[t];mask &= (cat_t==6)|(cat_t==7); target=y[t]
                        p0=(l.gather(1,target[:,None])-z[:,None]).exp(); qe=(w*(c==target[:,None,None])).sum(-1)
                        parts[side].append(torch.cat([f,(w.sum(-1)>0).float(),p0,qe],1)[mask].cpu().numpy())
                    del lg
            if hi==end: break
            lo+=stride
    loc=([np.concatenate(a) if a else np.empty((0,E.NEF+5),np.float32) for a in parts],total)
    allparts=[loc]
    if world>1:
        allparts=[None]*world if rank==0 else None
        dist.gather_object(loc,allparts,dst=0)
    if rank==0:
        a,b=[np.concatenate([part[0][i] for part in allparts]) for i in range(2)];ab=sum(v[1][1] for v in allparts)
        if len(a) and len(b) and ab:
            pars=E.fit_gate(a,device);b=torch.as_tensor(b,device=device);p=b[:,E.NEF+2:];w=E.mixgate(b[:,:E.NEF],pars,b[:,E.NEF:E.NEF+2]>0)
            bits0=p[:,0].clamp_min(1e-30).log2(); bits=(w*p).sum(1).clamp_min(1e-30).log2(); d_bpb=(bits-bits0).sum().item()/ab
            q_norule=(w[:,1]*p[:,1]+(w[:,0]+w[:,2])*p[:,0]).clamp_min(1e-30);d_rule=(bits-q_norule.log2()).sum().item()/ab
            print(f'[edit] paired held-train delta: {d_bpb:.6f} BPB saved vs suffix; rule-only component {d_rule:.6f}. All-arg denominator {ab}B. {len(a)}/{len(b)} fit/check rows, weights {w.mean(0).tolist()}',flush=True)
            if d_bpb>0: torch.save([x.cpu() for x in pars],os.path.join(args.out,'edit_gate.pt'))
        print(f'[edit] calibration {time.monotonic()-tm:.1f}s',flush=True)
    if world>1: dist.barrier()
