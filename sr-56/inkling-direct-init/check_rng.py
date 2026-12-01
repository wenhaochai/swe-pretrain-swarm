"""Audit private generator draws in separate matched, untimed initialization calls."""
import argparse, hashlib, sys
from pathlib import Path
from unittest.mock import patch
import torch
p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('--seed',default=56,type=int);p.add_argument('--device',default='cpu',choices=('cuda','cpu'));a=p.parse_args()
sys.path.insert(0,str(Path(a.source).resolve())); import model as M
sys.path.insert(0,str(Path(__file__).resolve().parent)); from direct_init import init_weights
torch.set_num_threads(1); device=torch.device(a.device)
if device.type=='cuda' and not torch.cuda.is_available():sys.exit('CUDA unavailable')
c=dict(M.CONFIG,vocab=256,hidden=64,inter=96,layers=6,heads=4,kv_heads=2,head_dim=16,d_rel=8,rel_extent=32,loop_start=2,loop_end=4,n_layers_per_attn_res_block=2)
orig=torch.nn.init.trunc_normal_; states=[]; digests=[]
for fn in (M.Inkling2Mini.init_weights,init_weights):
    torch.manual_seed(a.seed); net=M.Inkling2Mini(c).to(device); trace=[]
    def capture(t,*args,**kw):
        v=orig(t,*args,**kw); trace.append((tuple(t.shape),hashlib.sha256(kw['generator'].get_state().cpu().numpy().tobytes()).hexdigest())); return v
    with patch.object(torch.nn.init,'trunc_normal_',capture): fn(net,a.seed)
    states.append(trace); h=hashlib.sha256()
    for v in net.state_dict().values():h.update(v.detach().cpu().contiguous().numpy().tobytes())
    digests.append(h.hexdigest())
assert states[0]==states[1] and digests[0]==digests[1]
print('exact draws',len(states[0]),'private_generator_sha256',states[0][-1][1],'device',device,'seed',a.seed)
