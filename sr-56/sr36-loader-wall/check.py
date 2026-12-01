"""CPU stage handoff regression. Run outside exports, passing their paths."""
import ast
import hashlib
import json
import queue
import sys
import threading
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from types import SimpleNamespace
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import time
from loader_wall import LoaderWall


def extract(path, names, env, sha):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == sha
    tree = ast.parse(path.read_text())
    tree.body = [node for node in tree.body if getattr(node, 'name', None) in names]
    assert len(tree.body) == len(names)
    exec(compile(tree, str(path), 'exec'), env)
    return SimpleNamespace(**{name: env[name] for name in names})


def run(cls, measured, rank, steps, member):
    rng = np.random.default_rng(56+member)
    toks = rng.integers(0, 256, 32768, dtype=np.uint16)
    cats = rng.integers(0, 9, len(toks), dtype=np.uint8)
    def pack(t, ep):
        starts = (np.arange(33) * 17 + 331 * ep) % (len(toks) - t)
        bins = [[(i, int(s), int(s)+t-i%7, i%11)] for i,s in enumerate(starts)]
        return bins, [0,len(bins)], np.ones(len(bins))
    def loader(t, ep=0, frac=0.):
        return cls(toks,cats,t,8,rank,8,56,1,2,32,{},pack,start_ep=ep,start_frac=frac)
    torch.manual_seed(56+member)
    net = torch.nn.Sequential(torch.nn.Embedding(256,16), torch.nn.Linear(16,256))
    opt = torch.optim.AdamW(net.parameters(), lr=.001)
    cpu = torch.device('cpu'); rows = []; digest = hashlib.sha256(); losses = []
    ep, frac = 0, 0.
    for stage, count in enumerate(steps):
        l = loader(256 * (stage+1), ep, frac)
        try:
            first = l.next(cpu) if stage == 0 else None
            if measured: l.wall = LoaderWall()
            for j in range(count):
                ids,cu,mx,pos,dk,tgt,cat,val = first if j == 0 and stage == 0 else l.next(cpu)
                for v in (ids,cu,mx,pos,dk,tgt,cat,val):
                    digest.update(v.numpy().tobytes() if torch.is_tensor(v) else int(v).to_bytes(8,'little'))
                opt.zero_grad(); ce = torch.nn.functional.cross_entropy(net(ids),tgt,reduction='none'); w = val * (1. + cat / 9.)
                loss = (ce*w).sum()/w.sum().clamp_min(1.); loss.backward(); opt.step(); losses.append(loss.item())
            ep, frac = l.cursor_state(count)
            if measured: rows.append(l.wall.row(rank,stage,l))
        finally: l.stop()
    for p in net.parameters(): digest.update(p.detach().numpy().tobytes())
    if measured:
        assert all(r['recycle_calls']==0 and r['remaining_ns']>=0 and r['total_ns']==r['ready_ns']+r['remaining_ns'] for r in rows)
        assert [(r['rank'],r['stage'],r['calls']) for r in rows] == [(rank,i+1,k-(i==0)) for i,k in enumerate(steps)]
    return digest.hexdigest(), losses, rows


def synthetic(cls, mode, n, record):
    # Exercise the actual CUDA control-flow with fake transfers and a fake event.
    trace=[]
    def emit(x):
        if record: trace.append(x)
    class Tensor:
        def __init__(self,name): self.name=name
        def __getitem__(self,idx):return self
        def to(self,device,non_blocking):assert non_blocking;emit('to:'+self.name);return self.name
    class Event:
        def synchronize(self):emit('sync')
        def record(self,stream):assert stream=='s';emit('record')
    class Q:
        def get(self):emit('get');return 0,2,1
        def put(self,i):assert i==0;emit('free')
    slot={k:Tensor(k) for k in ('ids','cu','pos','dk','tgt','cat','val')};slot['evt']=Event()
    obj=SimpleNamespace(_in_flight_slot=None,free_q=Q(),q=Q(),_slots=[slot],T=1,B=1,wall=LoaderWall() if mode==2 else None)
    device=SimpleNamespace(type='cuda'); env=cls.next.__globals__.copy();env['torch']=SimpleNamespace(cuda=SimpleNamespace(current_stream=lambda device:'s'))
    import types
    nxt=types.MethodType(types.FunctionType(cls.next.__code__,env),obj);start=perf_counter_ns()
    for i in range(n):out=nxt(device)
    elapsed=(perf_counter_ns()-start)/n
    assert out==('ids','cu',1,'pos','dk','tgt','cat','val')
    if obj.wall:
        row=obj.wall.row(0,0,obj);assert row['calls']==n and row['recycle_calls']==n-1 and row['remaining_ns']>=0
    return trace,elapsed


def overhead(classes):
    traces=[synthetic(classes[int(mode!=0)],mode,4,True)[0] for mode in range(3)]
    body=['get',*('to:'+k for k in ('ids','cu','pos','dk','tgt','cat','val')),'record'];assert all(t==body+(['sync','free']+body)*3 for t in traces)
    triplets=[]
    for i in range(12):
        row=[None]*3
        for j in range(3):
            mode=((i+j) if i%2==0 else (i-j))%3
            row[mode]=synthetic(classes[int(mode!=0)],mode,10000,False)[1]
        triplets.append(row)
    return dict(raw_ns=triplets,disabled_added_ns=median(b-a for a,b,c in triplets),enabled_added_ns=median(c-a for a,b,c in triplets))


if __name__=='__main__':
    a,b,m=map(Path,sys.argv[1:]); torch.set_num_threads(1)
    model=extract(m,{'doc_boundaries_and_pos_np'},dict(np=np,EOS_ID=2),'d15f8d01ef6f2f54dfd97efe88ac224e3f82f4cb75b92f7cad2b4ca6e8fe8a77')
    names={'StageLoader','build_serpentine_workmatched_perm','_pad_tail_2048','assemble_and_tag_bin_fast','build_dense_targets'}
    classes=[extract(p,names,dict(M=model,np=np,torch=torch,queue=queue,threading=threading,time=time),h).StageLoader for p,h in [(a,'794b0c136a0a7ab40629486941484ea219c51393095a5058b5827060ab7a7b76'),(b,'fc36fa0f202061243b7f75060b3a444439d53be9a8459f7a8704e17a4f6b7646')]]
    cases=[]
    for rank in (0,7):
        for member,steps in enumerate(((1,), (7,5,3))):
            runs=[run(c,bool(i),rank,steps,member) for i,c in enumerate(classes)]; assert runs[0][:2]==runs[1][:2]
            cases.append(dict(member=member,rank=rank,steps=steps,digest=runs[1][0],losses=runs[1][1],rows=runs[1][2]))
    print(json.dumps(dict(cases=cases,overhead=overhead(classes)),indent=2))
