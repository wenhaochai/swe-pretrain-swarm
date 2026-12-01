"""python -I -B checkpoint_check.py /opt/start/arch/inkling_2_mini/model.py"""
import importlib.util,json,statistics,sys,time
from pathlib import Path
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
from checkpoint_mix import checkpoint_mix
s=importlib.util.spec_from_file_location('inkling',sys.argv[1]);M=importlib.util.module_from_spec(s);s.loader.exec_module(M)
torch.set_num_threads(1);torch.manual_seed(55);ref=M.message_attn_res_all;ck=checkpoint_mix(ref)
inputs=[torch.randn(2048,512).bfloat16() for _ in range(2)]+[torch.randn(6,4,512)]

def probe(fn):
    args=[x.detach().requires_grad_() for x in inputs];saved={}
    def pack(t):
        st=t.untyped_storage();saved[st.data_ptr()]=st.nbytes();return t.detach()
    with torch.autograd.graph.saved_tensors_hooks(pack,lambda x:x):
        out=fn(args[:-2],args[-2],args[-1],1e-6)
    # Report only storage not otherwise held by caller, including its returned output.
    for t in [*args,out]:saved.pop(t.untyped_storage().data_ptr(),None)
    out.float().square().mean().backward()
    return out.detach(),[x.grad for x in args],sum(saved.values())

x,g,a=probe(ref);y,h,b=probe(ck);assert torch.equal(x,y) and all(torch.equal(v,w) for v,w in zip(g,h))
c=dict(M.CONFIG,hidden=64,vocab=128,inter=96,heads=2,kv_heads=1,head_dim=32,d_rel=8,rel_extent=16,sliding_window_size=32,checkpoint_loop=True)
rows=torch.randint(0,128,(9,65));cu=torch.tensor([0,13,64],dtype=torch.int32)
def train(fn):
    net=M.Inkling2Mini(c);net.init_weights(55);M.message_attn_res_all=fn;opt=torch.optim.SGD(net.parameters(),lr=.003);times=[];losses=[]
    for ids in rows:
        t=time.perf_counter();opt.zero_grad(set_to_none=True);out=net.hidden(ids[:-1],cu,51);loss=F.cross_entropy(net.lm_head(out.float()),ids[1:]);loss.backward();opt.step();times.append(time.perf_counter()-t);losses.append(loss.item())
    return losses,times[1:],net.state_dict()
runs=[train(fn) for fn in (ref,ck,ck,ref)]
assert all(r[0]==runs[0][0] and all(torch.equal(v,r[2][k]) for k,v in runs[0][2].items()) for r in runs[1:])
print(json.dumps(dict(saved_extra_bytes=dict(reference=a,checkpoint=b),grad_exact=True,losses=runs[0][0],final_tensors=len(runs[0][2]),steps_s={k:1/statistics.median(runs[i][1]+runs[j][1]) for k,i,j in [('reference',0,3),('checkpoint',1,2)]})))
