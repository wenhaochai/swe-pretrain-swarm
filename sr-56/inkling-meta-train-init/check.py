"""One fresh-process arm. Stop wall/RSS measurements before hashing state."""
import argparse, hashlib, json, resource, sys
from pathlib import Path
from time import perf_counter
import torch
p=argparse.ArgumentParser(); p.add_argument('source'); p.add_argument('arm',choices=('reference','meta','poison')); p.add_argument('--seed',type=int,default=56); p.add_argument('--small',action='store_true'); a=p.parse_args()
sys.path.insert(0,str(Path(a.source).resolve())); import model as M
sys.path.insert(0,str(Path(__file__).resolve().parent)); from meta_train_init import build,init_weights
c=dict(M.CONFIG)
if a.small: c.update(vocab=256,hidden=64,inter=96,layers=6,heads=4,kv_heads=2,head_dim=16,d_rel=8,rel_extent=32,loop_start=2,loop_end=4,n_layers_per_attn_res_block=2)
torch.set_num_threads(1); torch.manual_seed(a.seed); start_state=torch.get_rng_state(); t=perf_counter()
if a.arm=='reference': net=M.Inkling2Mini(c); init_weights(net,a.seed)
elif a.arm=='meta': net=build(M.Inkling2Mini,c,'cpu',a.seed)
else:
    with torch.device('meta'): net=M.Inkling2Mini(c)
    net.to_empty(device='cpu')
    with torch.no_grad():
        for v in net.state_dict().values(): v.fill_(float('nan'))
    init_weights(net,a.seed)
wall=perf_counter()-t; peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss; state=torch.get_rng_state(); h=hashlib.sha256()
for name,v in net.state_dict().items():
    h.update(name.encode()); h.update(memoryview(v.detach().numpy()).cast('B'))
    if a.arm=='poison': assert torch.isfinite(v).all(),name
row=dict(arm=a.arm,seed=a.seed,seconds=wall,peak_KiB=peak,weight_hash=h.hexdigest(),rng_changed=not torch.equal(state,start_state),rng_hash=hashlib.sha256(state.numpy().tobytes()).hexdigest())
if a.small:
    import numpy as np, torch.nn.functional as F, train
    opt=train.MuonH(net); offs=np.load('/data/train/offsets.npy'); tok=np.memmap('/data/train/tokens.bin',np.uint32,'r'); rng=np.random.default_rng(a.seed); cu=torch.tensor([0,64],dtype=torch.int32); losses=[]
    while len(losses)<8:
        u,v=offs[rng.integers(len(offs))];
        if v-u<65:continue
        i=rng.integers(u,v-64); ids=torch.from_numpy((tok[i:i+65]%256).astype(np.int64)); net.zero_grad(set_to_none=True); hid=net.hidden(ids[:-1],cu,64); ce=F.cross_entropy(F.linear(hid,net.lm_head.weight.bfloat16()).float(),ids[1:]);ce.backward();opt.step(.01,.004);losses.append(ce.item())
    h=hashlib.sha256()
    for name,v in net.state_dict().items(): h.update(name.encode());h.update(memoryview(v.detach().numpy()).cast('B'))
    row.update(losses=losses,final_hash=h.hexdigest())
print(json.dumps(row))
