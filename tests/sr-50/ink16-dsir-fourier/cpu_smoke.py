"""Single-thread CPU check, synthetic only; invoke with -I and absolute source path."""
import sys, pathlib, json, tempfile
sys.path.insert(0,str(pathlib.Path(sys.argv[1]).resolve()))
import torch
import torch.nn.functional as F
import inkling_trunk as T
import inkling_attn_fourier as D
import model as M
from unittest.mock import patch
from types import SimpleNamespace
torch.set_num_threads(1); torch.manual_seed(5016)
# Both custom split/merge and projected dense attention execute on CPU. Small extent
# in case two exercises FAR; first uses the actual 1024 extent, near=64, rank=32.
metrics=[]
for extent,sliding in ((1024, True),(128, False)):
    n=171;cu=torch.tensor([0,150,n],dtype=torch.int32); meta=(*T.build_doc_meta(cu,n,8192,.1),cu); meta[0]._split_band_pack={}
    r=[(torch.randn(*shape)*.25).requires_grad_() for shape in ((n,4,16),(n,2,16),(n,2,16),(n,4,16),(extent,16),(n,4))];q,k,v,rs,w,sinks=r
    b=SimpleNamespace(rel_proj=SimpleNamespace(weight=w),is_sliding=sliding,window=extent,rel_ext=extent,fourier_near=64,fourier_freqs=32)
    fn=lambda:T._ckpt_attn(b,q,k,v,rs,sinks,meta)
    dense=fn();
    with patch.object(T,'_use_triton_kernels',return_value=True): split=fn()
    e=(dense-split).abs().max().item(); do=torch.randn_like(split);g1=torch.autograd.grad(split,r,do);g2=torch.autograd.grad(dense,r,do); gs=[float((a-b).abs().max()) for a,b in zip(g1,g2)];assert e<2e-5 and max(gs)<3e-5,(e,gs);assert g1[-2][64:].norm().item()>0
    base=T.inkling_attn_ref(q,k,v,rs,w,sinks,cu,sliding,extent,extent);diff=(dense-base).abs().max().item();assert diff>1e-5
    metrics.append(dict(extent=extent,sliding=sliding,output_max_abs=e,grad_max_abs=max(gs),versus_unprojected=diff))
# Verify end-to-end trunk backprop and strict reload; untouched CU boundary + causality.
c=dict(T.INKLING_CONFIG,hidden=64,inter=96,heads=4,kv_heads=2,head_dim=16,layers=4,loop_start=1,loop_end=3,n_layers_per_attn_res_block=1,sliding_window_every_n=2,vocab=64,seq_len=160)
m=M.Inkling2Mini(c);ids=torch.randint(0,64,(160,));cu=torch.tensor([0,113,160],dtype=torch.int32)
def logits(m,ids):return m.lm_head(m.hidden(ids,cu))
l=F.cross_entropy(logits(m,ids)[:-1],ids[1:]);l.backward(); norms=[float(b.rel_proj.weight.grad[64:].norm()) for b in m.layers];assert all(x>0 for x in norms);opt=torch.optim.SGD(m.parameters(),lr=.001);opt.step()
with tempfile.TemporaryFile() as f:
 torch.save(m.state_dict(),f);f.seek(0);mm=M.Inkling2Mini(c,skip_init=True);mm.load_state_dict(torch.load(f,weights_only=True),strict=True)
m.eval();mm.eval()
with torch.no_grad():
 x=logits(m,ids);y=logits(mm,ids); ids2=ids.clone();ids2[76:113]=(ids2[76:113]+3)%64;z=logits(mm,ids2); iso=(y[113:]-z[113:]).abs().max().item();causal=(y[:76]-z[:76]).abs().max().item();eq=(x-y).abs().max().item();assert max(iso,causal,eq)==0
print(json.dumps(dict(cases=metrics,loss=float(l.detach()),reload=eq,causal=causal,doc_isolation=iso,mid_grad_norms=norms),indent=2))
