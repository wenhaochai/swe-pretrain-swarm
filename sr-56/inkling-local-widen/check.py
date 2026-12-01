"""Isolate one real producer iteration; pin_memory is identity in this CPU fixture."""
import ast, hashlib, json, math, queue, sys
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch


def definition(path,name,sha,env):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==sha
    t=ast.parse(path.read_text());t.body=[x for x in t.body if getattr(x,'name',None)==name];assert len(t.body)==1
    exec(compile(t,str(path),'exec'),env);return env[name]


sys.path.insert(0,str(Path(__file__).resolve().parent))



class EndBatch(Exception):pass
class OneBatch:
    def put(self,item):self.item=item;raise EndBatch
    def get(self):return self.item


def one(loader,step):
    loader.step=step;loader.q=OneBatch()
    try:loader._run()
    except EndBatch:pass
    else:raise AssertionError('producer did not return a batch')
    return (*loader.next(torch.device('cpu')),loader.uniq)


def loaders(t,b,rank,world,start):
    # Suppress daemon start only; use the real constructor and window permutation.
    return [cls(src,t,b,rank,world,5656,start) for cls in (parent,candidate)]


def match(a,b):return all(torch.equal(x,y) if torch.is_tensor(x) else x==y for x,y in zip(a,b))


def replay(start):
    # Sequentially simulate two ranks. Mean their losses before the dense backward/update.
    groups=[loaders(256,4,r,2,start) for r in range(2)];models=[];opts=[]; losses=[]
    for k in range(2):
        torch.manual_seed(56);m=torch.nn.Sequential(torch.nn.Embedding(256,24),torch.nn.Linear(24,256));models.append(m);opts.append(torch.optim.AdamW(m.parameters(),lr=.002))
    for step in range(start,start+8):
        vals=[]
        for k,(m,opt) in enumerate(zip(models,opts)):
            opt.zero_grad();terms=[]
            for rank in range(2):
                ids,cu,mx,uniq=one(groups[rank][k],step);ids=ids%256;valid=torch.ones(len(ids)-1,dtype=torch.bool);valid[cu[1:-1].long()-1]=False
                terms.append(torch.nn.functional.cross_entropy(m(ids[:-1])[valid],ids[1:][valid]))
            loss=sum(terms)/2;loss.backward();opt.step();vals.append(loss.item())
        assert vals[0]==vals[1] and all(torch.equal(a,b) for a,b in zip(models[0].parameters(),models[1].parameters()));losses.append(vals[0])
    return losses


if __name__=='__main__':
    owner,baseline,patched,module,tok=map(Path,sys.argv[1:]);torch.set_num_threads(1);src=np.memmap(tok,np.uint32,'r')
    bounds=definition(owner/'model.py','doc_boundaries','e16d52665fa9e535025945dcc10e82c0b7e0216d7928faf3a431b7d26682e0bf',dict(torch=torch,EOS_ID=128001))
    active_rows=definition(module,'active_rows','fc8023e64d20bacd89d58b19aebade378bf485d47dcd057c56de06eb52e9ebcd',dict(np=np))
    env=dict(math=math,torch=torch,np=np,queue=queue,active_rows=active_rows,M=SimpleNamespace(doc_boundaries=bounds,EOS_ID=128001,CONFIG={'vocab':128256}),threading=SimpleNamespace(Thread=lambda **kw:SimpleNamespace(start=lambda:None)))
    parent,candidate=[definition(p,'Loader',h,env.copy()) for p,h in [(baseline,'ae9940ba985b0605fd30e61e785ea12883bb6fe03c6287656ed310da7bb5610a'),(patched,'a6294b327ebaf4ee1a37a812e124ce7b1a81fc904a4d1ee5588c9e047cb23b2d')]]
    a,b=loaders(32768,16,3,8,0);orig=a.window(0);view=b.window(0)
    assert orig.dtype==np.int64 and view.dtype==np.uint32 and np.shares_memory(view,src) and not np.shares_memory(orig,src)
    assert np.array_equal(orig,view)
    rows=[];n=0
    with patch.object(torch.Tensor,'pin_memory',lambda t:t):
        for step in (0,17,129):
            for rank in range(8):
                l=loaders(32768,16,rank,8,step);a,b=[one(z,z.step) for z in l];assert match(a,b) and all(a[i].dtype==b[i].dtype for i in (0,1,3));n+=1
        for rep in range(48):
            step=rep+37;l=loaders(32768,16,rep%8,8,step);one(l[0],step);one(l[1],step);pair=[None,None]
            for k in ((0,1) if rep%2==0 else (1,0)):
                before=perf_counter();one(l[k],step);pair[k]=perf_counter()-before
            rows.append(pair)
        loss=[replay(s) for s in (0,97)]
    print(json.dumps(dict(cases=n,loss=loss,pairs=rows,ratio=median(a/b for a,b in rows),saved_ms=median((a-b)*1000 for a,b in rows),wins=sum(a>b for a,b in rows),median_ms=[median(p[k]*1000 for p in rows) for k in (0,1)]),indent=2))
