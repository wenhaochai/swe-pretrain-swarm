"""Eight CPU producer threads and a coordinated consumer. No pinned or CUDA memory."""
import hashlib, math, queue, statistics, sys, threading, time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from row_union import host_batch
sys.path.insert(0,sys.argv[1]); sys.path.append('/task')
import train as ref
torch.set_num_threads(1)
toks=ref.load_tokens('/data/train'); vocab=ref.M.CONFIG['vocab']


def loader(rank):
    x=object.__new__(ref.Loader); x.toks=toks; x.T=32768; x.B=16; x.bl=2; x.lo=2*rank; x.n=len(toks)//x.T
    rng=np.random.default_rng(42)
    while True:
        x.a=int(rng.integers(1,x.n))
        if math.gcd(x.a,x.n)==1: break
    x.b=int(rng.integers(0,x.n)); return x


def original(x,s):
    windows=[x.window(s*x.B+j) for j in range(x.B)]
    t=torch.from_numpy(np.stack(windows[x.lo:x.lo+x.bl])); rows=torch.from_numpy(np.unique(np.concatenate(windows)))
    cu,mx=ref.M.doc_boundaries(t); return t.flatten(),cu,mx,rows


def direct(x,s): return host_batch(x,s,vocab,ref.M.doc_boundaries)


def digest(batch):
    h=hashlib.sha256()
    for t in batch:
        if isinstance(t,int): t=np.array([t],np.int64)
        else: t=t.numpy()
        h.update(t.dtype.str.encode()); h.update(t.size.to_bytes(8,'little')); h.update(t.tobytes())
    return h.digest()


warm,steps=8,24
loaders=[loader(r) for r in range(8)]
for x in loaders:
    for s in range(warm+steps): assert digest(original(x,s))==digest(direct(x,s))
print('identical output hashes for all 256 rank-batches',flush=True)


def replay(batch,delay):
    qs=[queue.Queue(4) for x in loaders]; gate=threading.Barrier(9)
    def worker(x,q):
        gate.wait()
        for s in range(warm+steps): q.put(batch(x,s))
    threads=[threading.Thread(target=worker,args=(x,q)) for x,q in zip(loaders,qs)]
    for t in threads:t.start()
    gate.wait(); waits=[]
    for s in range(warm+steps):
        if s==warm: start=time.perf_counter()
        before=time.perf_counter()
        for q in qs: q.get()
        waits.append(time.perf_counter()-before)
        if delay: time.sleep(delay)
    elapsed=time.perf_counter()-start
    for t in threads:t.join()
    return round(steps/elapsed,3),round(1000*sum(waits[warm:])/steps,3)

for delay in (0,.04,.12):
    funcs=[original,direct] if int(sys.argv[2])==0 else [direct,original]
    for f in funcs: print(f.__name__,delay,'steps/s, mean dequeue ms',replay(f,delay),flush=True)
