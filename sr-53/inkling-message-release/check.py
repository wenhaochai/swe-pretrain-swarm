"""Observe underlying storage, not just lifetime of one Python tensor wrapper."""
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.multiprocessing.reductions import StorageWeakRef
sys.path.append('/task')
from nanotb.bpb import token_bits, causal_check

torch.set_num_threads(1)
torch.manual_seed(5393)
mods = []
for name, path, sha in zip(('parent', 'release'), sys.argv[1:], (
    'd2e8e2f7f5a28e9bbe06b18f04d1ade8c16ffca68045e754788f476e7e579ee6',
    '0c941a9c3b88c9ca43c51924e11a8de630ed918bf0ff3f00d23f27fa952af256'), strict=True):
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == sha
    spec=importlib.util.spec_from_file_location(name,path); mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod);mods.append(mod)
c = dict(mods[0].CONFIG, hidden=32, heads=2, kv_heads=1, head_dim=16, inter=64, d_rel=8, rel_extent=32, sliding_window_size=16, checkpoint_loop=True)
a,b = nets = [m.Inkling2Mini(c) for m in mods]; a.init_weights(5393)
with torch.no_grad(): a.message_queries.normal_(0,.125)
b.load_state_dict(a.state_dict()); scorers=[m._M(n,None,torch.device('cpu'),64) for m,n in zip(mods,nets)]
tok=np.memmap('/data/train/tokens.bin',dtype=np.uint32,mode='r'); rng=np.random.default_rng(5393); off=int(rng.integers(len(tok)-256)); ids=tok[off:off+97].astype(np.int64).tolist(); x=torch.tensor(ids[:64])[None]
for i,(m,n,sc) in enumerate(zip(mods,nets,scorers)):
    mix=m.message_attn_res_all; refs=[]; obs=[]
    def live(): return sum(size for ref,size in refs if not ref.expired())
    def traced(*args):
        obs.append(live()); y=mix(*args); s=y.untyped_storage(); refs.append((StorageWeakRef(s),s.nbytes())); return y
    hook=n.layers[c['loop_end']].register_forward_pre_hook(lambda *args: obs.append(live()))
    m.message_attn_res_all=traced
    try: sc.logits(x)
    finally: m.message_attn_res_all=mix;hook.remove()
    size=6*4*64*32*2
    assert [v for _,v in refs]==[size,size] and obs==([0,size,size] if not i else [0,0,0]) and live()==0
    print('storage bytes on mix1/mix2/postlude entry:',obs,flush=True)

# Identical complete scoring schedule with no tracing; input is longer than context.
ref=token_bits(scorers[0],ids,'cpu');assert np.isnan(ref[0]) and np.isfinite(ref[1:]).all()
for sc in scorers:
    before=sc.logits(x);sc.logits(torch.tensor(ids[-33:])[None]);assert torch.equal(before,sc.logits(x))
    assert causal_check(sc,ids,'cpu',max_window=64)['ok']
times=np.empty((6,3));arms=[*scorers[:1],*scorers]
for row,order in enumerate(itertools.permutations(range(3))):
    for k in order:
        start=time.monotonic();bits=token_bits(arms[k],ids,'cpu');times[row,k]=time.monotonic()-start
        np.testing.assert_array_equal(bits,ref)
# Test re-enabled backward on real tokens with core recomputation and full-vocab loss.
for m,n in zip(mods,nets):
    y=x[:,:17]; cu,mx=m.doc_boundaries(y); h=n.hidden(y.flatten(),cu,mx); loss=torch.nn.functional.cross_entropy((h[:-1]@n.lm_head.weight.bfloat16().T).float(),y.flatten()[1:]);loss.backward()
    if n is a: original=loss.detach()
    else: assert torch.equal(original,loss)
for (ka,pa),(kb,pb) in zip(a.named_parameters(),b.named_parameters(),strict=True):
    assert ka==kb and pa.grad is not None and torch.isfinite(pa.grad).all() and torch.equal(pa.grad,pb.grad)
print(json.dumps(dict(parameters=len(list(a.parameters())),rows=times.tolist(),B_A=times[:,2].sum()/times[:,0].sum(),A2_A=times[:,1].sum()/times[:,0].sum(),loss=float(original))))
