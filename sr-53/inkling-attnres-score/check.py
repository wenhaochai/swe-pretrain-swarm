"""Compare no-grad, re-enabled grad and fallback routes with the pinned fused parent."""
import hashlib,importlib.util,os,sys
from pathlib import Path
import torch
src=Path(__file__).resolve().parent;sys.path.insert(0,str(src));import inkling_attnres as B
path=src.parents[1]/'sr-71/d-inkling-attnres/inkling_attnres.py';assert hashlib.sha256(path.read_bytes()).hexdigest()=='37a465da6c0bc1cdfc3ebc5b0ac5db6ce343df0f9f9253501e9ad52aaf49014a';spec=importlib.util.spec_from_file_location('parent_ar',path);A=importlib.util.module_from_spec(spec);sys.modules[spec.name]=A;spec.loader.exec_module(A)
assert os.environ.get('TRITON_INTERPRET')=='1';torch.set_num_threads(1);torch.manual_seed(5384)
fn=B._ar_fwd_kernel;calls=[]
class Capture:
    def __getitem__(self,grid):
        def call(*a,**kw):
            out,r,p=a[3:6];save=kw['SAVE_STATS'];assert (out is r and out is p)==(not save);calls.append((save,out.shape[1],kw['W']));return fn[grid](*a,**kw)
        return call
B._ar_fwd_kernel=Capture()
for nb,nq,n,d in [(0,1,1,32),(0,3,13,65),(2,1,17,64),(4,3,19,96),(8,1,11,512),(3,3,23,64)]:
    mixed=(nb==3);xs=[torch.randn(n,d).to(torch.float16 if mixed and k==0 else torch.float32).requires_grad_() for k in range(nb)];p=torch.randn(n,d).requires_grad_();q=torch.randn((d,) if nq==1 else (nq,1,d)).requires_grad_();go=torch.randn(nq,n,d)
    def run(mod):
        y=mod.block_attn_res(xs,p,q,1e-6);y=y[None] if nq==1 else torch.stack(y);assert torch.isfinite(y).all();return y
    calls.clear()
    with torch.no_grad():
        ref=run(A);got=run(B);assert torch.equal(ref,got) and not got.requires_grad
        with torch.enable_grad():
            gs=[]
            for mod in (A,B):
                out=run(mod);assert torch.equal(out,ref);gs.append(torch.autograd.grad(out,(*xs,p,q),go))
            assert all(torch.equal(a,b) and torch.isfinite(a).all() for a,b in zip(*gs))
    assert [r[0] for r in calls]==([] if mixed else [False,True]);print(nb,nq,n,d,'matched',flush=True)
# Actual owner no-grad scoring wrapper, small dense trunk. No text-derived setup or dev access.
owner=Path('/opt/start/arch/inkling_2_mini/model.py');assert hashlib.sha256(owner.read_bytes()).hexdigest()=='e16d52665fa9e535025945dcc10e82c0b7e0216d7928faf3a431b7d26682e0bf';sp=importlib.util.spec_from_file_location('owner',owner);M=importlib.util.module_from_spec(sp);sys.modules[sp.name]=M;sp.loader.exec_module(M)
c=dict(M.CONFIG,hidden=32,inter=64,heads=2,kv_heads=1,head_dim=32,d_rel=8,rel_extent=16,sliding_window_size=16,vocab=257,checkpoint_loop=False);net=M.Inkling2Mini(c);net.init_weights(5384);scorer=M._M(net,None,torch.device('cpu'),64).eval();x=torch.randint(0,257,(1,19));z=x.clone();z[:,12:]=(z[:,12:]+49)%257
M._BLOCK_AR=A.block_attn_res;ref=scorer.logits(x);M._BLOCK_AR=B.block_attn_res;calls.clear();first=scorer.logits(x);forward=calls.copy();changed=scorer.logits(z);again=scorer.logits(x);assert torch.isfinite(first).all() and torch.equal(first,ref) and torch.equal(first,again) and torch.equal(first[:,:12],changed[:,:12]);assert forward and not any(s for s,n,w in calls);print('owner score',list(first.shape),'visits',len(forward),'saved bytes skipped',sum(4*n*(1+w) for _,n,w in forward),'32K same geometry',sum(4*32768*(1+w) for _,n,w in forward),flush=True)
