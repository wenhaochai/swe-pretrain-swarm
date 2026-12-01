"""python -I -B retention.py /opt/start/arch/inkling_2_mini/model.py"""
import importlib.util,json,statistics,sys,time,weakref
from pathlib import Path
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
from checkpoint_mix import checkpoint_mix
spec=importlib.util.spec_from_file_location('owner',sys.argv[1]);M=importlib.util.module_from_spec(spec);spec.loader.exec_module(M)
torch.manual_seed(55);torch.set_num_threads(1)
c=dict(M.CONFIG,hidden=64,inter=96,vocab=256,heads=2,kv_heads=1,head_dim=32,d_rel=8,rel_extent=32,sliding_window_size=64)
net=M.Inkling2Mini(c);net.init_weights(55);ids=torch.randint(0,256,(257,));cu=torch.tensor([0,75,256],dtype=torch.int32)
ref=M.message_attn_res_all;ck=checkpoint_mix(ref)
ignore={t.untyped_storage().data_ptr() for t in [*net.parameters(),*net.buffers(),ids,cu]}

def loss_fn():
    return F.cross_entropy(net.lm_head(net.hidden(ids[:-1],cu,181).float()),ids[1:])

def setup(core,msg):
    net.zero_grad(set_to_none=True);net.c['checkpoint_loop']=bool(core);M.message_attn_res_all=ck if msg else ref
    if isinstance(core,str):
        from selective_ckpt import core_checkpoint
        M.grad_ckpt=core_checkpoint(core)

def retained():
    refs=[]
    def pack(x):
        y=x.detach();refs.append(weakref.ref(y));return y
    with torch.autograd.graph.saved_tensors_hooks(pack,lambda x:x):loss=loss_fn()
    live={}
    for r in refs:
        t=r()
        if t is not None:
            st=t.untyped_storage()
            if st.data_ptr() not in ignore: live[st.data_ptr()]=st.nbytes()
    loss.backward();return loss.item(),sum(live.values())

arms=[(False,False),(False,True),(True,False),(True,True)];rows={};grads=None
if sys.argv[2:]==['--selective']:
    arms=[(policy,False) for policy in ('none','full','sliding','all')]
else:assert len(sys.argv)==2
for core,msg in arms:
    setup(core,msg);loss,size=retained();gs={k:p.grad for k,p in net.named_parameters()};assert all(g is not None and torch.isfinite(g).all() for g in gs.values())
    if grads is None:grads={k:g.clone() for k,g in gs.items()};gold=loss
    assert loss==gold and all(torch.equal(g,grads[k]) for k,g in gs.items())
    rows[core,msg]=dict(core=core,message=msg,saved_bytes=size,times=[])
for _ in range(2):
    for core,msg in arms+arms[::-1]:
        setup(core,msg);t=time.perf_counter();loss=loss_fn();loss.backward();rows[core,msg]['times'].append(time.perf_counter()-t);assert loss.item()==gold
for row in rows.values():row['median_ms']=1000*statistics.median(row['times'])
print(json.dumps(dict(loss=gold,grads_exact=len(grads),rows=list(rows.values()))))
