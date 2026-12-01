"""CPU-only 24-layer hourglass direct/normal fused BF16 gradient comparison.
Usage: python -I tests/sr-55/hourglass-pointer-24/hourglass_grad_smoke.py sr-55/hourglass-pointer-24
"""
import collections
import hashlib
import importlib.util
import os
from pathlib import Path
import sys
assert sys.flags.isolated
sys.dont_write_bytecode = True
os.environ.update(TRITON_INTERPRET='1', NANOTB_TRITON_CPU='1', NANOTB_CPU_BF16_TEST='1', CUDA_VISIBLE_DEVICES='')
import torch
import triton
root = Path(sys.argv[1]).resolve()
def load(name):
    path = root / (name + '.py')
    print(name, hashlib.sha256(path.read_bytes()).hexdigest(), flush=True)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod
if (root / "rendercopy.py").is_file(): load("rendercopy")
TK, M, O = (load(n) for n in ('triton_kernels', 'model', 'optim_zero1'))
assert not torch.cuda.is_available() and TK._TRITON_CPU and TK._HAS_TRITON
assert type(TK._gg_qk_rope_ssmax_fwd_kernel).__name__ == 'InterpretedFunction'
print('versions', torch.__version__, triton.__version__, flush=True)
torch.set_num_threads(1)
torch.manual_seed(2026)
c = dict(M.CONFIG, layers=24, heads=4, kv_heads=4, hidden=32, vocab=80, window_schedule=(1024,2048,4096,-1))
model = M.MHGAU(c)
opt = O.ShardedSplitMuonH(model)
pos = torch.cat([torch.arange(13), torch.arange(8)])
ids = torch.randperm(c['vocab'])[:len(pos)]
cu = torch.tensor([0, 13, 21], dtype=torch.int32)
cos, sin = (t[pos] for t in M.rope_tables(13, 32, c['rope_theta'], 'cpu'))
g = torch.randn(len(pos), c['hidden']) / len(pos)
trace = []
attn = M.gau_varlen_attn
def traced(q,k,v,cu,mx,window):
    trace.append((q.size(0),tuple(cu.tolist()),mx))
    return attn(q,k,v,cu,mx,window)
M.gau_varlen_attn = traced

def run(direct):
    trace.clear()
    opt.zero_grads()
    kw = dict(bf16_layer_views=opt.bf16_layer_views, w_ve_all_leaf=opt.w_ve_all_leaf) if direct else {}
    h = model.hidden(ids,cos,sin,pos!=0,cu,13,**kw)
    counts = collections.Counter(); seen = set(); todo = [h.grad_fn]
    while todo:
        fn = todo.pop()
        if fn is None or fn in seen: continue
        seen.add(fn); counts[type(fn).__name__] += 1
        todo.extend(x[0] for x in fn.next_functions)
    fused = {k:counts[k+'Backward'] for k in ('_VEAllProjFn','_GGPreFn','_GGPostPreFusedFn','_GGPostFinalNormFn')}
    print('direct',direct,'fused',fused,'attention',collections.Counter(trace),flush=True)
    assert list(fused.values()) == [3,24,21,3]
    assert trace == [(21,(0,13,21),13)]*6+[(6,(0,4,6),4)]*12+[(21,(0,13,21),13)]*6
    loss = (h.float()*g).sum(); loss.backward()
    print('direct',direct,'loss',loss.item(),flush=True)
    grads = {n:p.grad.detach().clone() for n,p in model.named_parameters() if p.grad is not None}
    if direct:
        assert all(p.grad is None for p in opt.muon_params)
        assert all(v.grad is not None and v.grad.dtype == torch.bfloat16 for _,_,_,v in opt.leaf_records)
        for i,b in enumerate(model.layers):
            a,o = opt.bf16_layer_views[i]; ve = opt.w_ve_all_leaf.grad[i*b.EKV:(i+1)*b.EKV]
            mats = [*a.grad.split([b.EU,b.EKV,b.EQ,b.EKV]), o.grad, ve]
            for name,t in zip(('u','v','q','k','o','ve'),mats):
                grads[f'layers.{i}.w_{name}.weight'] = t.float()
    else:
        assert all(v.grad is None for _,_,_,v in opt.leaf_records)
    assert set(grads) == {n for n,p in model.named_parameters()} - {'lm_head.weight'}
    assert all(torch.isfinite(t).all() for t in [h,*grads.values()])
    return h.detach(), grads

h0,g0 = run(False); h1,g1 = run(True)
assert torch.equal(h0,h1)
for start,end in [(0,6),(6,18),(18,24),(None,None)]:
    keys = [k for k in g0 if (start is None and not k.startswith('layers.')) or (start is not None and k.startswith('layers.') and start <= int(k.split('.')[1]) < end)]
    zeros = [k for k in keys if not torch.count_nonzero(g0[k])]
    maxdiff = max(float((g0[k]-g1[k]).abs().max()) for k in keys)
    print('tower',start,end,'parameters',len(keys),'elements',sum(g0[k].numel() for k in keys),'zero tensors',zeros,'max_abs_diff',maxdiff, flush=True)
    assert maxdiff == 0 and not zeros
print('PASS',len(g0),'gradient tensors;',sum(t.numel() for t in g0.values()),'elements;',len(opt.leaf_records),'BF16 leaf tensors; output max abs diff',float((h0-h1).abs().max()))
