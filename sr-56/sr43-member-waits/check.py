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
from stage_waits import StageWaits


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
        return cls(toks,cats,t,8,rank,8,56,1,2,32,{},pack,start_ep=ep,start_frac=frac,bos_align=bool(member))
    torch.manual_seed(56+member)
    net = torch.nn.Sequential(torch.nn.Embedding(256,16), torch.nn.Linear(16,256))
    opt = torch.optim.AdamW(net.parameters(), lr=.001)
    cpu = torch.device('cpu'); waits = StageWaits(rank); digest = hashlib.sha256(); losses = []
    warm = loader(256)
    try: warm.next(cpu)
    finally: warm.stop()
    ep, frac = 0, 0.
    for stage, count in enumerate(steps):
        l = loader(256 * (stage+1), ep, frac)
        try:
            first = l.next(cpu) if stage == 0 else None
            if measured: waits.start(l,stage)
            for j in range(count):
                ids,cu,mx,pos,dk,tgt,cat,val = first if j == 0 and stage == 0 else l.next(cpu)
                for v in (ids,cu,mx,pos,dk,tgt,cat,val):
                    digest.update(v.numpy().tobytes() if torch.is_tensor(v) else int(v).to_bytes(8,'little'))
                opt.zero_grad(); ce = torch.nn.functional.cross_entropy(net(ids),tgt,reduction='none'); w = val * (1. + cat / 9.)
                loss = (ce*w).sum()/w.sum().clamp_min(1.); loss.backward(); opt.step(); losses.append(loss.item())
            ep, frac = l.cursor_state(count)
            if measured: waits.finish()
        finally: l.stop()
    for p in net.parameters(): digest.update(p.detach().numpy().tobytes())
    if measured:
        assert [(r['rank'],r['stage'],r['calls']) for r in waits.rows] == [(rank,i+1,k-(i==0)) for i,k in enumerate(steps)]
    return digest.hexdigest(), losses, waits.rows


def overhead():
    # Run the same bound callable interface as the integrated consumer.
    pairs=[]; n=10000
    for rep in range(10):
        pair=[None,None]
        for k in ((0,1) if rep%2==0 else (1,0)):
            q=queue.Queue(); l=SimpleNamespace(q=q, _ready_get=q.get, T=1, B=1); w=StageWaits(0)
            for _ in range(n): q.put(None)
            if k: w.start(l,0)
            start=perf_counter_ns()
            for _ in range(n): l._ready_get()
            pair[k]=(perf_counter_ns()-start)/n
            if k: w.finish(); assert w.rows[0]['calls']==n
        pairs.append(pair)
    return dict(paired_ns_per_call=pairs,median_added_ns=median(b-a for a,b in pairs))


if __name__=='__main__':
    a,b,m=map(Path,sys.argv[1:]); torch.set_num_threads(1)
    model=extract(m,{'doc_boundaries_and_pos_np'},dict(np=np,EOS_ID=2),'cdc28bedebc87e18eca4a315ea4bf53e95e15b89deff798fe2d46fd5a670f241')
    names={'StageLoader','build_serpentine_workmatched_perm','_pad_tail_2048','assemble_and_tag_bin_fast','build_dense_targets'}
    classes=[extract(p,names,dict(M=model,np=np,torch=torch,queue=queue,threading=threading),h).StageLoader for p,h in [(a,'950c325addbe7ac5fbbd893b8ce5d32f799f42750a996c27fac4acdb59293762'),(b,'199cdfcac97cfeb342357d730e5c7261cd431de176e9f6a18432e0cdbd39a646')]]
    cases=[]
    for rank in (0,7):
        for member,steps in enumerate(((1,), (7,5,3))):
            runs=[run(c,bool(i),rank,steps,member) for i,c in enumerate(classes)]; assert runs[0][:2]==runs[1][:2]
            cases.append(dict(member=member,rank=rank,steps=steps,digest=runs[1][0],losses=runs[1][1],rows=runs[1][2]))
    print(json.dumps(dict(cases=cases,overhead=overhead()),indent=2))
