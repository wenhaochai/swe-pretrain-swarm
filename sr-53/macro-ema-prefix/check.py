"""Two-rank train-holdout test; compare identical weights, category arrays and ownership."""
import gzip
import itertools
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent/'macro-static-trunk/recipe'))
from train import ToolArgsTokenTagger
import model as M
from trunk_eval import eval_trunk_bpb as cropped

blob = subprocess.check_output(['git','-C',str(here),'show','b16c18d19:sr-53/macro-static-trunk/recipe/trunk_eval.py'])
ns = {}; exec(compile(blob,'parent_trunk_eval','exec'),ns); parent = ns['eval_trunk_bpb']
ckpt,fixture=map(Path,sys.argv[1:]); torch.set_num_threads(1); dist.init_process_group('gloo')
try:
    rank=dist.get_rank(); world=dist.get_world_size(); assert world==2
    tok=M.CopyTikTok.load(str(ckpt/'custom_tok.json')); tag=ToolArgsTokenTagger(tok)
    model=M.MHGAU(json.loads((ckpt/'config.json').read_text())['model']); model.load_state_dict(torch.load(ckpt/'model.pt',weights_only=True,map_location='cpu')); model.eval()
    toks=[]; cats=[]; offs=[]
    with gzip.open(fixture/'train/sessions.jsonl.gz','rt') as f:
        for line in itertools.islice(f,12):
            ids=tok.encode(json.loads(line)['text'])[:1536]; c=tag.tag_session_slice(np.array(ids),0,len(ids))
            offs.append((len(toks),len(toks)+len(ids)+1));toks.extend(ids);cats.extend(c);toks.append(tok.eos_id);cats.append(0)
    toks=np.array(toks);cats=np.array(cats);offs=np.array(offs);docs=list(range(len(offs)))
    def call(fn,cs,ds):return fn(model,tok,toks,cs,offs,ds,rank,world)
    def measure_rows(fn,cs,ds):
        hidden=model.hidden; sizes=[]
        def wrapped(ids,*a,**kw):sizes.append(len(ids));return hidden(ids,*a,**kw)
        model.hidden=wrapped
        try:r=call(fn,cs,ds)
        finally:del model.hidden
        all_sizes=[None]*world;dist.all_gather_object(all_sizes,sizes);return r,list(itertools.chain.from_iterable(all_sizes))
    def compare(cs,ds):
        (a,x),(b,y)=[measure_rows(fn,cs,ds) for fn in (parent,cropped)]
        assert a[1]==b[1] and abs(a[0]-b[0])<=1e-6, (a,b)
        assert len(x)==len(y) and all(0<j<=i for i,j in zip(x,y))
        return dict(parent=a,candidate=b,hidden_rows=[sum(x),sum(y)],windows=len(x),shorter=sum(j<i for i,j in zip(x,y)))
    real=compare(cats,docs); assert real['shorter']>0 and real['parent'][1]>0
    empty=compare(np.zeros_like(cats),docs);assert empty['parent']==(99.,0)
    # Target positions directly before/on/after tile edges and overlap ownership boundaries.
    edges={}
    for t in (1,127,128,129,255,256,257,511,512,513,767,768):
        cs=np.zeros_like(cats);cs[t]=6; z=compare(cs,[0]); assert z['windows']==1 and z['parent'][1]==int(tok.pb_lens[toks[t]])
        edges[t]=z['hidden_rows']
    arms=(parent,parent,cropped); wall=np.zeros((6,3))
    for i,order in enumerate(itertools.permutations(range(3))):
        for j in order:
            dist.barrier(); start=time.perf_counter(); r=call(arms[j],cats,docs); dt=time.perf_counter()-start
            assert r==real['candidate' if j==2 else 'parent']; v=torch.tensor(dt,dtype=torch.float64);dist.all_reduce(v,op=dist.ReduceOp.MAX);wall[i,j]=float(v)
    if rank==0:print(json.dumps(dict(real=real,edge_rows=edges,max_rank_wall_s=wall.tolist(),B_over_A=wall[:,2].sum()/wall[:,0].sum(),A2_over_A=wall[:,1].sum()/wall[:,0].sum(),wins_vs_both=int((wall[:,2]<wall[:,:2].min(axis=1)).sum()))),flush=True)
finally:dist.destroy_process_group()
