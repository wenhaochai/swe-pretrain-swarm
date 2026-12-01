"""python -I -B check.py /opt/start/arch/inkling_2_mini/model.py"""
import importlib.util,json,statistics,sys,time
from pathlib import Path
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
ordered = "--ordered" in sys.argv
if ordered:
    from ordered_mix import message_attn_res_all as candidate
else:
    from message_mix import message_attn_res_all as candidate
s=importlib.util.spec_from_file_location('inkling_reference',sys.argv[1]); M=importlib.util.module_from_spec(s); s.loader.exec_module(M)
ref=M.message_attn_res_all
torch.set_num_threads(1); torch.manual_seed(55)

def probe(fn,inp):
    args=[t.detach().requires_grad_() for t in inp]
    y=fn(args[:-2],args[-2],args[-1],1e-6)
    loss=y.float().square().mean(); loss.backward()
    return y.detach(),[t.grad for t in args]

for k in (1,2,3,5):
    inp=[torch.randn(127,64).bfloat16() for _ in range(k)]+[torch.randn(6,4,64)]
    a,g=probe(ref,inp); b,h=probe(candidate,inp)
    yd=(a.float()-b.float()).abs().max().item(); rel=[(x.float()-y.float()).norm().item()/max(x.float().norm().item(),1e-12) for x,y in zip(g,h)]
    if ordered: assert torch.equal(a,b) and all(torch.equal(x,y) for x,y in zip(g,h))
    assert yd<=.016 and max(rel)<.015,(yd,rel)
    print(json.dumps(dict(states=k,max_output_error=yd,max_grad_relative_l2=max(rel))),flush=True)

inputs=[torch.randn(2048,512).bfloat16() for _ in range(2)]+[torch.randn(6,4,512)]
for fn in (ref,candidate): probe(fn,inputs)
times={}
for i in range(6):
    for name,fn in ([('ref',ref),('candidate',candidate)] if i%2==0 else [('candidate',candidate),('ref',ref)]):
        t=time.perf_counter();probe(fn,inputs);times.setdefault(name,[]).append(time.perf_counter()-t)
print(json.dumps(dict(operator_seconds=times,operator_speedup=statistics.median(times['ref'])/statistics.median(times['candidate']))),flush=True)

cfg=dict(M.CONFIG,hidden=64,vocab=128,inter=96,heads=2,kv_heads=1,head_dim=32,d_rel=8,rel_extent=16,sliding_window_size=32,checkpoint_loop=False)
rows=torch.randint(0,128,(9,65));cu=torch.tensor([0,13,64],dtype=torch.int32)
def train(fn):
    torch.manual_seed(21); net=M.Inkling2Mini(cfg);net.init_weights(55)
    M.message_attn_res_all=fn
    opt=torch.optim.SGD(net.parameters(),lr=.003);losses=[];times=[]
    for ids in rows:
        t=time.perf_counter();opt.zero_grad(set_to_none=True);h=net.hidden(ids[:-1],cu,51)
        loss=F.cross_entropy(net.lm_head(h.float()),ids[1:]);loss.backward();opt.step();times.append(time.perf_counter()-t);losses.append(loss.item())
    return losses,times[1:]
runs=[train(fn) for fn in (ref,candidate,candidate,ref)]
a,b=runs[:2];err=max(abs(x-y) for x,y in zip(a[0],b[0]));print(json.dumps(dict(reference_losses=a[0],candidate_losses=b[0],max_loss_diff=err,reference_steps_s=1/statistics.median(a[1]+runs[3][1]),candidate_steps_s=1/statistics.median(b[1]+runs[2][1]))),flush=True)
if ordered: assert err == 0
assert err<.002 and runs[3][0]==a[0] and runs[2][0]==b[0]
