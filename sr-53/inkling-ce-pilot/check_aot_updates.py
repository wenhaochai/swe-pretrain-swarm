"""AOT eager (not Inductor) regression for writes into ExplicitCE's gradient buffer."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent));from train import M,TrainNet,MuonH
from paired_ce import reference,ce_chunk

def digest(tree):
    h=hashlib.sha256()
    def visit(x):
        if torch.is_tensor(x):
            h.update(repr((str(x.dtype),tuple(x.shape))).encode());h.update(x.detach().reshape(-1).contiguous().view(torch.uint8).numpy().tobytes())
        elif isinstance(x,dict):
            for k,v in x.items():h.update(repr(k).encode());visit(v)
        elif isinstance(x,(tuple,list)):
            for v in x:visit(v)
        else:h.update(repr(x).encode())
    visit(tree);return h.hexdigest()

torch.set_num_threads(1);seed=5329;T=258;data=np.memmap('/data/train/tokens.bin',np.uint32,'r')
xs=[torch.from_numpy(data[i:i+T].astype(np.int64))[None] for i in np.random.default_rng(seed).integers(len(data)-T+1,size=6)]
c=dict(M.CONFIG,hidden=32,inter=64,heads=2,kv_heads=1,head_dim=32,d_rel=8,rel_extent=16,sliding_window_size=32,checkpoint_loop=False)

def run(fn,check):
    torch.manual_seed(seed);m=TrainNet(c);m.net.init_weights(seed);opt=MuonH(m.net);trace=[]
    for i,ids in enumerate(xs):
        m.fn=fn;m.check=check if i==0 else None;cu,mx=M.doc_boundaries(ids);m.zero_grad(set_to_none=True)
        loss=m(ids,cu,mx);loss.backward();trace.append((loss.item(),digest({n:p.grad for n,p in m.named_parameters()})));opt.step(.006,.002)
    return trace,digest(m.state_dict()),digest(opt.state_dict())

if sys.argv[1:]==['--reuse']:
    from reuse_ce import reuse_ce
    candidates=(reuse_ce,)
elif not sys.argv[1:]:candidates=(reference,ce_chunk)
else:raise SystemExit('usage: check_aot_updates.py [--reuse]')
control=run(reference,None);print('completed eager reference',flush=True)
for fn in candidates:
    candidate=torch.compile(fn,backend='aot_eager',fullgraph=True,dynamic=False)
    result=run(candidate,reference);assert result==control,fn.__name__;print('matched',fn.__name__,flush=True)
print(json.dumps(dict(torch_version=torch.__version__,losses=[v[0] for v in control[0]],model=control[1],optimizer=control[2])))
