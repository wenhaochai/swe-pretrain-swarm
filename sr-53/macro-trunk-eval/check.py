"""Two CPU ranks compare full train-only evaluations, fresh head per call."""
import gzip,itertools,json,os,sys,time
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here),str(here.parent/'system-body-token')];sys.path.append('/task')
import model as M
from train import ToolArgsTokenTagger
from fit_pointer import eval_trunk_bpb as parent
from trunk_eval import eval_trunk_bpb as candidate

ckpt=Path(sys.argv[1]);torch.set_num_threads(1);dist.init_process_group('gloo');rank=dist.get_rank();world=dist.get_world_size();assert world==2
try:
    tok=M.CopyTikTok.load(str(ckpt/'custom_tok.json')); model=M.MHGAU(json.loads((ckpt/'config.json').read_text())['model']);model.load_state_dict(torch.load(ckpt/'model.pt',weights_only=True,map_location='cpu')); model.eval();model.c['seq_len']=128
    tag=ToolArgsTokenTagger(tok);toks=[];cats=[];offs=[]
    with gzip.open('/data/train/sessions.jsonl.gz','rb') as f:
        for line in itertools.islice(f,32):
            ids=np.asarray(tok.encode(json.loads(line)['text']),np.int32); cs=tag.tag_session_slice(ids,0,len(ids)); active=np.flatnonzero(np.isin(cs,[6,7]));
            if not len(active):continue
            lo=max(0,int(active[0])-40);hi=min(len(ids),lo+320);offs.append((len(toks),len(toks)+hi-lo+1));toks.extend(ids[lo:hi]);cats.extend(cs[lo:hi]);toks.append(tok.eos_id);cats.append(0)
            if len(offs)==4:break
    assert len(offs)==4;toks=np.array(toks);cats=np.array(cats);offs=np.array(offs)
    def call(fn,docs,cs=cats):return fn(model,tok,toks,cs,offs,docs,rank,world)
    for docs,cs in [([],cats),([0],cats),(list(range(4)),np.zeros_like(cats))]:
        a,b=[call(fn,docs,cs) for fn in (parent,candidate)];assert a==b and ((a==(99.,0))==(not docs or not cs.any()))
    docs=list(range(4));baseline=call(parent,docs);assert baseline[1]>0
    elapsed=np.zeros((6,3));arms=(parent,parent,candidate)
    for i,order in enumerate(itertools.permutations(range(3))):
        for j in order:
            dist.barrier();start=time.perf_counter();out=call(arms[j],docs);dt=time.perf_counter()-start;assert out==baseline
            t=torch.tensor(dt,dtype=torch.float64);dist.all_reduce(t,op=dist.ReduceOp.MAX);elapsed[i,j]=float(t)
    with torch.no_grad(): model.lm_head.weight.mul_(0.7)
    changed=call(parent,docs);assert changed[1]==baseline[1] and changed!=baseline and changed==call(candidate,docs)
    # Dense synthetic categories on a train-token stream: force multiple 512-row head chunks within one window.
    model.c['seq_len']=1024;joined=np.array([[0,len(toks)]]);extra=[fn(model,tok,toks,np.full_like(cats,6),joined,[0],rank,world) for fn in (parent,candidate)];assert extra[0]==extra[1] and extra[0][1]>0
    from torch.utils._python_dispatch import TorchDispatchMode
    class Count(TorchDispatchMode):
        def __init__(self):super().__init__();self.head_casts=self.scalar_reads=0
        def __torch_dispatch__(self,fn,types,args=(),kwargs=None):
            name=fn._schema.name
            if name=='aten::_to_copy' and args[0] is model.lm_head.weight:self.head_casts+=1
            if name=='aten::_local_scalar_dense':self.scalar_reads+=1
            return fn(*args,**(kwargs or {}))
    counts=[]
    for fn in (parent,candidate):
        with Count() as cnt:fn(model,tok,toks,np.full_like(cats,6),joined,[0],rank,world)
        counts.append([cnt.head_casts,cnt.scalar_reads])
    if rank==0:
        assert counts[0][1]>counts[1][1] and counts[1][0]<=counts[0][0]
        print(json.dumps(dict(initial=baseline,changed=changed,dense=extra[0],root_head_casts_and_scalar_reads=counts,maxrank_s=elapsed.tolist(),B_A=elapsed[:,2].sum()/elapsed[:,0].sum(),A2_A=elapsed[:,1].sum()/elapsed[:,0].sum())),flush=True)
finally:dist.destroy_process_group()
