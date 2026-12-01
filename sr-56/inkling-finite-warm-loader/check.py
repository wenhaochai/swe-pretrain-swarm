import argparse,copy,hashlib,json,queue,sys,threading
from pathlib import Path
from statistics import median
from time import perf_counter,sleep
from unittest.mock import patch
import numpy as np
import torch
from torch.nn import functional as F
p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('--seed',type=int,required=True);a=p.parse_args()
sys.path[:0]=[str(Path(__file__).resolve().parent),str(a.source.resolve())]
import train
from warm_loader import finite_warm_loader
M=train.M;torch.set_num_threads(1);torch.manual_seed(a.seed);toks=np.memmap('/data/train/tokens.bin',np.uint32,'r');cpu=torch.device('cpu')
class Stop(Exception):pass

def tracked(cls):
    class Tracked(cls):
        def __init__(self,*args,**kw):
            self.end=threading.Event();self.finished=threading.Event();self.calls=0
            super().__init__(*args,**kw)
        def window(self,i):
            if self.end.is_set():raise Stop
            self.calls+=1
            return super().window(i)
        def _run(self):
            try:super()._run()
            except Stop:pass
            finally:self.finished.set()
        def close(self):
            self.end.set()
            while not self.finished.wait(.001):
                try:self.q.get_nowait()
                except queue.Empty:pass
    return Tracked
Ref=tracked(train.Loader);Can=tracked(finite_warm_loader(train.Loader,M.doc_boundaries))
def start(cls,t=32768,start_step=0): return cls(toks,t,16,3,8,42+a.seed,start_step=start_step)
def payload(obj):
    with obj.q.mutex:
        return len(obj.q.queue),sum(t.nbytes for b in obj.q.queue for t in b if isinstance(t,torch.Tensor))
def sha(b,uniq):
    h=hashlib.sha256()
    for t in (*b,uniq):h.update(t.numpy().tobytes() if torch.is_tensor(t) else str(t).encode())
    return h.hexdigest()
def run(arm,saturate=False):
    tick=perf_counter();w=start((Ref,Can)[arm]);main=None
    try:
        warm=[]
        for _ in range(2):
            b=w.next(cpu);warm.append((b,w.uniq))
        if saturate:
            deadline=perf_counter()+60
            while (not w.finished.is_set() if arm else w.calls<7*16 or w.q.qsize()!=4):
                if perf_counter()>deadline:raise TimeoutError('warm producer failed to settle')
                sleep(.002)
        main=start(Ref);b=main.next(cpu);wall=perf_counter()-tick
        return dict(seconds=wall,hashes=[sha(x,u) for x,u in warm]+[sha(b,main.uniq)],completed=w.finished.is_set(),window_calls=w.calls,queue=payload(w))
    finally:
        w.close()
        if main is not None:main.close()

def replay():
    c=dict(M.CONFIG,vocab=256,hidden=48,inter=64,layers=6,heads=4,kv_heads=2,head_dim=16,d_rel=8,rel_extent=32,loop_start=2,loop_end=4,n_layers_per_attn_res_block=2)
    base=M.Inkling2Mini(c);base.init_weights(a.seed);recs=[];nets=[]
    for cls in (Ref,Can):
        net=copy.deepcopy(base);opt=train.MuonH(net);losses=[];hashes=[]
        for warm in (True,False):
            loader=start(cls if warm else Ref,t=32)
            try:
                for _ in range(2 if warm else 8):
                    ids,cu,mx=loader.next(cpu);hashes.append(sha((ids,cu,mx),loader.uniq)); ids=ids%256;net.zero_grad(set_to_none=True)
                    h=net.hidden(ids,cu,mx);lg=F.linear(h,net.lm_head.weight.bfloat16()).float();loss=F.cross_entropy(lg.view(2,32,-1)[:,:-1].reshape(-1,256),ids.view(2,32)[:,1:].reshape(-1));loss.backward();opt.step(0 if warm else .01,0 if warm else .004);losses.append(loss.item())
            finally:loader.close()
            if warm:net.load_state_dict(base.state_dict());opt=train.MuonH(net)
        recs.append((hashes,losses));nets.append(net)
    assert recs[0]==recs[1] and all(torch.equal(x,y) for x,y in zip(nets[0].parameters(),nets[1].parameters()));return recs[0][1]
with patch.object(torch.Tensor,'pin_memory',lambda self:self):
    sat=[run(k,True) for k in range(2)];assert sat[0]['hashes']==sat[1]['hashes'];assert not sat[0]['completed'] and sat[0]['queue'][0]==4 and sat[1]['completed'] and sat[1]['queue']==(0,0)
    rows=[]
    for i in range(6):
        row=[None,None]
        for k in ((0,1) if (i+a.seed)%2==0 else (1,0)):row[k]=run(k)
        assert row[0]['hashes']==row[1]['hashes'];rows.append([r['seconds'] for r in row])
    losses=replay()
print(json.dumps(dict(seed=a.seed,saturated=sat,pairs=rows,paired_ratio=median(x/y for x,y in rows),losses=losses)))
