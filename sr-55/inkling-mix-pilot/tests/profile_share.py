"""One-rank CPU attribution; python -I -B tests/profile_share.py. No GPU prediction."""
import json,statistics,sys,time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from train import M,TrainNet,MuonH
from torch.autograd.profiler import profile,record_function

torch.set_num_threads(1);torch.manual_seed(55)
c=dict(M.CONFIG,hidden=32,inter=64,heads=2,kv_heads=1,head_dim=32,d_rel=8,rel_extent=16,sliding_window_size=32,checkpoint_loop=False)
w=TrainNet(c);w.net.init_weights(55);opt=MuonH(w.net)
toks=np.memmap('/data/train/tokens.bin',dtype=np.uint32,mode='r');rng=np.random.default_rng(55)
ref=M.message_attn_res_all
def traced(*args):
    with record_function('sr55.mix'):return ref(*args)

def step():
    lo=int(rng.integers(len(toks)-32+1));ids=torch.tensor(toks[lo:lo+32].astype('int64')).view(1,-1);cu,mx=M.doc_boundaries(ids)
    w.zero_grad(set_to_none=True);loss=w(ids,cu,mx);loss.backward();opt.step(.006,.002);return loss.item()

baseline=[]
for _ in range(5):
    t=time.perf_counter();step();baseline.append(time.perf_counter()-t)
M.message_attn_res_all=traced
with profile(use_kineto=False) as prof:
    with record_function('sr55.step'):loss=step()
es=prof.function_events;scopes=[e for e in es if e.name=='sr55.mix'];assert len(scopes)==2
seq=set()
def children(e):
    for k in e.cpu_children:
        yield k
        yield from children(k)
for e in scopes:seq.update(v.sequence_nr for v in children(e) if v.sequence_nr>=0)
# Count only the engine's enclosing evaluate_function event once per matched node.
back=[e for e in es if e.name.startswith('autograd::engine::evaluate_function:') and any(k.scope==1 and k.sequence_nr in seq for k in e.cpu_children)]
assert len(back)>0 and len(seq)>0
fwd=sum(e.cpu_time_total for e in scopes);bwd=sum(e.cpu_time_total for e in back);total=next(e.cpu_time_total for e in es if e.name=='sr55.step')
print(json.dumps(dict(loss=loss,mix_calls=len(scopes),associated_sequences=len(seq),backward_nodes=len(back),forward_ms=fwd/1000,backward_ms=bwd/1000,profiled_step_ms=total/1000,baseline_step_ms=1000*statistics.median(baseline[1:]),profiled_fraction=(fwd+bwd)/total)))
