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
from host_boundaries import host_boundaries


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
    owner,patched,tok=map(Path,sys.argv[1:]);torch.set_num_threads(1);src=np.memmap(tok,np.uint32,'r')
    bounds=definition(owner/'model.py','doc_boundaries','e16d52665fa9e535025945dcc10e82c0b7e0216d7928faf3a431b7d26682e0bf',dict(torch=torch,EOS_ID=128001))
    env=dict(math=math,torch=torch,np=np,queue=queue,host_boundaries=host_boundaries,M=SimpleNamespace(doc_boundaries=bounds,EOS_ID=128001),threading=SimpleNamespace(Thread=lambda **kw:SimpleNamespace(start=lambda:None)))
    parent,candidate=[definition(p,'Loader',h,env.copy()) for p,h in [(owner/'train.py','cbc8e4986c192e4c9a7693bd9343c6040dff942ffea0bf9e0b67fc82c33693d5'),(patched,'3261e1c27a23ca7d43aee19b573a3f5e65156e720cf696e8aa487aced1981541')]]
    rng=np.random.default_rng(56);edges=0
    for B in (1,2,7):
        for T in (1,2,31,1024):
            for prob in (0.,.01,.5,1.):
                r=np.where(rng.random((B,2*T))<prob,128001,0)[:,::2]
                cu,mx=host_boundaries(r,128001); ref,rmx=bounds(torch.from_numpy(r));assert cu.dtype==ref.dtype and torch.equal(cu,ref) and mx==rmx;edges+=1
    helper=[]
    for i in range(36):
        a=rng.integers(len(src)-65536);r=np.array(src[a:a+65536],np.int64).reshape(2,32768);t=torch.from_numpy(r);v=[None,None];pair=[None,None]
        for k in (i%2,1-i%2):
            before=perf_counter();v[k]=host_boundaries(r,128001) if k else bounds(t);pair[k]=perf_counter()-before
        assert torch.equal(v[0][0],v[1][0]) and v[0][1]==v[1][1]
        if i>=4:helper.append(pair)
    rows=[];n=0
    with patch.object(torch.Tensor,'pin_memory',lambda t:t):
        for step in (0,17,129):
            for rank in range(8):
                l=loaders(32768,16,rank,8,step);a,b=[one(z,z.step) for z in l];assert match(a,b);n+=1
        for rep in range(24):
            step=rep+37;l=loaders(32768,16,rep%8,8,step);one(l[0],step);one(l[1],step);pair=[None,None]
            for k in ((0,1) if rep%2==0 else (1,0)):
                before=perf_counter();one(l[k],step);pair[k]=perf_counter()-before
            rows.append(pair)
        loss=[replay(s) for s in (0,97)]
    print(json.dumps(dict(edge_cases=edges,helper=helper,helper_ratio=median(a/b for a,b in helper),helper_saved_us=median((a-b)*1e6 for a,b in helper),cases=n,loss=loss,pairs=rows,ratio=median(a/b for a,b in rows),saved_ms=median((a-b)*1000 for a,b in rows),wins=sum(a>b for a,b in rows),median_ms=[median(p[k]*1000 for p in rows) for k in (0,1)]),indent=2))
