"""Two-rank complete evaluator comparison on intact train crops of unequal lengths."""
import gzip
import itertools
import json
import sys
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'macro-static-trunk/recipe'))
import model as M
from train import ToolArgsTokenTagger
from trunk_eval import window_plan, eval_trunk_bpb as candidate
ns={}; exec(compile(subprocess.check_output(['git','-C',str(here),'show','e8590f06a:sr-53/macro-static-trunk/recipe/trunk_eval.py']),'parent_eval','exec'),ns);parent=ns['eval_trunk_bpb']
ckpt,fixture=map(Path,sys.argv[1:]); torch.set_num_threads(1);dist.init_process_group('gloo')
try:
    rank=dist.get_rank();world=dist.get_world_size();assert world==2
    tok=M.CopyTikTok.load(str(ckpt/'custom_tok.json'));tag=ToolArgsTokenTagger(tok);model=M.MHGAU(json.loads((ckpt/'config.json').read_text())['model']);model.load_state_dict(torch.load(ckpt/'model.pt',weights_only=True,map_location='cpu'));model.eval()
    toks=[];cats=[];offs=[]
    with gzip.open(fixture/'train/sessions.jsonl.gz','rt') as f:
        for line in itertools.islice(f,16):
            ids=tok.encode(json.loads(line)['text']);cs=tag.tag_session_slice(np.array(ids),0,len(ids));offs.append((len(toks),len(toks)+len(ids)+1));toks.extend(ids);toks.append(tok.eos_id);cats.extend(cs);cats.append(0)
    toks=np.array(toks);cats=np.array(cats);offs=np.array(offs);docs=list(range(len(offs)));T=model.c['seq_len']
    def run(fn,ds):return fn(model,tok,toks,cats,offs,ds,rank,world)
    def traced(fn,ds):
        sizes=[];hidden=model.hidden
        def trace(ids,*a,**kw):sizes.append(len(ids));return hidden(ids,*a,**kw)
        model.hidden=trace
        try:v=run(fn,ds)
        finally:del model.hidden
        by_rank=[None]*world;dist.all_gather_object(by_rank,sizes);return v,by_rank
    for ds in ([],[0],docs):
        (a,x),(b,y)=[traced(fn,ds) for fn in (parent,candidate)]
        assert a[1]==b[1] and abs(a[0]-b[0])<1e-10
        assert sorted(itertools.chain.from_iterable(x))==sorted(itertools.chain.from_iterable(y))
    assert b[1]>0 and max(map(sum,y)) <= max(map(sum,x))
    groups=window_plan(toks,cats,offs,docs,T,tok.eos_id,world)
    expected=[]
    for lo,end in offs:
        end-=int(toks[end-1]==tok.eos_id);prev=lo
        for left in range(lo,end,T//2):
            hi=min(end,left+T);start=max(left+1,prev);prev=hi
            ix=np.flatnonzero(np.isin(cats[start:hi],[6,7]))+start
            if len(ix):expected.append((left,start,min(hi,left+((ix[-1]-left+128)//128)*128)))
            if hi==end:break
    assert sorted(expected)==sorted(itertools.chain.from_iterable(groups))
    wall=np.zeros((6,3));arms=(parent,parent,candidate)
    for i,order in enumerate(itertools.permutations(range(3))):
        for j in order:
            dist.barrier();start=time.perf_counter();v=run(arms[j],docs);dt=time.perf_counter()-start; assert v==(b if j==2 else a)
            t=torch.tensor(dt,dtype=torch.float64);dist.all_reduce(t,op=dist.ReduceOp.MAX);wall[i,j]=float(t)
    if rank==0:print(json.dumps(dict(baseline=a,candidate=b,windows_per_rank=list(map(len,groups)),hidden_rows=[[sum(s) for s in q] for q in (x,y)],max_rank_s=wall.tolist(),B_over_A=wall[:,2].sum()/wall[:,0].sum(),A2_over_A=wall[:,1].sum()/wall[:,0].sum(),wins=int((wall[:,2]<wall[:,:2].min(axis=1)).sum()))),flush=True)
finally:dist.destroy_process_group()
