"""CPU concurrency check; python3 -I concurrent.py OWNER_DIR feed|update."""
import hashlib
import math
import multiprocessing as mp
import os
from pathlib import Path
import queue
import statistics
import sys
import tempfile
import threading
import time

import numpy as np
import torch
import torch.distributed as dist

sys.path[:0] = [str(Path(__file__).resolve().parent), sys.argv[1], '/task']
import model as M
from active_rows import active_rows


def produce(q, toks, rank, world, steps, T, B, vocab, bitmap, block):
    # Follow Loader.window's seeded linear permutation. Each arm in a block
    # sees the same starts. Boundaries are derived before any toy-vocab map.
    n = len(toks)//T
    rng = np.random.default_rng(42)
    a = int(rng.integers(1,n))
    while math.gcd(a,n)!=1:
        a = int(rng.integers(1,n))
    b = int(rng.integers(0,n)); local = B//world
    for i in range(steps):
        first = (block*steps+i)*B
        starts = [((a*((first+j)%n)+b)%n)*T for j in range(B)]
        wins = [np.asarray(toks[s:s+T],dtype=np.int64) for s in starts]
        ids = torch.from_numpy(np.stack(wins[rank*local:(rank+1)*local]))
        cu,mx = M.doc_boundaries(ids)
        if vocab!=M.CONFIG['vocab']:
            wins = [w%vocab for w in wins]; ids.remainder_(vocab)
        rows = active_rows(wins,vocab) if bitmap else np.unique(np.concatenate(wins))
        q.put((ids.flatten(),cu,mx,torch.from_numpy(rows)))


def tick(m,opt,batch):
    import train as trainer
    ids,cu,mx,rows = batch
    m.zero_grad(set_to_none=True); w = torch.ones_like(ids,dtype=torch.float); w[-1]=0
    h = m.hidden(ids,cu,mx); g = torch.zeros_like(m.lm_head.weight)
    loss = trainer.ChunkedCE.apply(h,m.lm_head.weight,ids.roll(-1),w,128,g)
    loss.backward(); m.lm_head.weight.grad = g
    for p in m.parameters():
        if p.grad is None: continue
        if p is m.embed.weight:
            dense = p.grad.clone(); dist.all_reduce(dense); dense.div_(2)
            payload = p.grad.index_select(0,rows); dist.all_reduce(payload); payload.div_(2)
            p.grad.index_copy_(0,rows,payload); assert torch.equal(dense,p.grad)
        else:
            dist.all_reduce(p.grad); p.grad.div_(2)
    opt.step(.01,.004)
    return loss.item()


def signature(tensors):
    h = hashlib.sha256()
    for x in tensors:
        if isinstance(x, int): x = torch.tensor(x)
        h.update(x.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def child(rank,world,mode,barrier,out,store):
    torch.set_num_threads(1)
    if mode=='update':
        import train as trainer
        dist.init_process_group('gloo',init_method='file://'+store,rank=rank,world_size=world)
        c = dict(M.CONFIG,vocab=512,hidden=48,inter=96,heads=4,kv_heads=2,head_dim=12,layers=7,
                 loop_start=2,loop_end=6,loop_num_passes=2,n_layers_per_attn_res_block=2,
                 d_rel=8,rel_extent=32,sliding_window_size=32,log_scaling_n_floor=8,loop_gate_rank=8)
        T,B,v,steps = 64,2,c['vocab'],8
    else:
        T,B,v,steps = 32768,16,M.CONFIG['vocab'],16
    toks = np.memmap('/data/train/tokens.bin',mode='r',dtype=np.uint32)
    for block in range(4):
        # Untimed warm pass over the same input pages for both timed arms.
        if rank==0:
            warm = queue.Queue(); produce(warm,toks,rank,world,steps,T,B,v,True,block)
            del warm
        for arm in (block%2,1-block%2):
            if mode=='update':
                m = M.Inkling2Mini(c); m.init_weights(5460+block); opt = trainer.MuonH(m)
            q = queue.Queue(maxsize=4)
            th = threading.Thread(target=produce,args=(q,toks,rank,world,steps,T,B,v,arm,block),daemon=True)
            barrier.wait(timeout=150); start = time.perf_counter(); th.start()
            wait=0.; saved=[]; losses=[]
            for _ in range(steps):
                mark=time.perf_counter(); batch=q.get(timeout=90); wait+=time.perf_counter()-mark
                saved.append(batch)
                if mode=='update': losses.append(tick(m,opt,batch))
            th.join(); elapsed=time.perf_counter()-start
            sig=signature(x for batch in saved for x in batch)
            state=signature(m.state_dict().values()) if mode=='update' else None
            out.put((rank,block,arm,elapsed,wait,sig,state,losses)); del saved
    if mode=='update': dist.destroy_process_group()


def main(mode):
    assert mode in ('feed','update'); world = 8 if mode=='feed' else 2
    steps=16 if mode=='feed' else 8
    ctx=mp.get_context('fork'); barrier=ctx.Barrier(world); out=ctx.Queue(); rows={}
    with tempfile.TemporaryDirectory() as td:
        procs=[ctx.Process(target=child,args=(i,world,mode,barrier,out,td+'/store')) for i in range(world)]
        for p in procs:p.start()
        try:
            for _ in range(8*world):
                r,b,a,*data=out.get(timeout=180); rows[r,b,a]=data
            for p in procs:p.join(60); assert p.exitcode==0
        finally:
            for p in procs:
                if p.is_alive():p.terminate();p.join()
    spans=[[],[]]; waits=[[],[]]
    for b in range(4):
        for r in range(world):
            assert rows[r,b,0][2:]==rows[r,b,1][2:]
            if mode=='update': assert rows[r,b,0][3]==rows[0,b,0][3]
        for a in range(2):
            spans[a].append(max(rows[r,b,a][0] for r in range(world)))
            waits[a].append(statistics.mean(rows[r,b,a][1] for r in range(world))/steps)
    print(mode,'identical batches and assessments. Block makespans (s):',spans)
    print('median steps/s',*[steps/statistics.median(x) for x in spans],
          'paired ratios',[x/y for x,y in zip(*spans)],
          'median rank-mean get wait ms/batch',*[1000*statistics.median(x) for x in waits])


if __name__=='__main__': main(sys.argv[2])
