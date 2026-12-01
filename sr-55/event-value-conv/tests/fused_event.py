"""CPU-only, isolated synthetic 20-layer hybrid fused/packed backward + Muon step test.
python -I -B fused_grad.py SOURCE_DIR
"""
import collections, hashlib, importlib.util, os, sys
from pathlib import Path
assert sys.flags.isolated
sys.dont_write_bytecode = True
os.environ.update(CUDA_VISIBLE_DEVICES='', TRITON_INTERPRET='1', NANOTB_CPU_BF16_TEST='1', NANOTB_TRITON_CPU='1')
import torch, triton
torch.set_num_threads(1); torch.manual_seed(88319)
root = Path(sys.argv[1]).resolve()
def load(n):
    path = root/(n+'.py'); print(n,hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)
    sp = importlib.util.spec_from_file_location(n,path); mod = importlib.util.module_from_spec(sp); sys.modules[n]=mod; sp.loader.exec_module(mod); return mod
load('rendercopy'); TK,M,O=map(load,('triton_kernels','model','optim_zero1'))
assert not torch.cuda.is_available() and TK._TRITON_CPU and TK._HAS_TRITON
assert type(TK._silu_mul_bwd_kernel).__name__=='InterpretedFunction'
print('torch/triton',torch.__version__,triton.__version__,flush=True)
c=dict(M.CONFIG,layers=20,hidden=32,heads=4,kv_heads=4,mlp_dim=64,vocab=80,call_open_id=77,call_close_id=78,eot_id=79)
if '--middle-filter' in sys.argv: c['value_conv']='middle'
if '--gates' in sys.argv: c.update(use_ssmax=True,use_ptr_sink=True)
if '--merged' in sys.argv: c['mlp_dim']=512 # exercise same canonical optimizer bucket as w_u/w_o
lengths=(13,8); pos=torch.cat([torch.arange(n) for n in lengths]); cu=torch.tensor([0,13,21],dtype=torch.int32)
ids=torch.randperm(76)[:len(pos)]; ids[[1,14]]=77; ids[[5,17]]=78; target=torch.randperm(c['vocab'])[:len(pos)]
cos,sin=(t[pos] for t in M.rope_tables(13,c['rope_dim'],c['rope_theta'],'cpu'))
attn0=M.gau_varlen_attn; trace=[]
def attn(q,k,v,cu,mx,win):
    trace.append((len(q),tuple(cu.tolist()),mx)); return attn0(q,k,v,cu,mx,win)
M.gau_varlen_attn=attn
# Verify every call writes exactly its own dVE segment, using NaNs in place of
# uninitialized memory, and check the independent V-path derivative for each layer.
pre_bwd=TK._GGPreFn.backward; dve_trace=[]
def pre_checked(ctx,dproj,dq,dk,dv):
    s=ctx.saved_tensors; ve=s[2]; gv=s[-3]; sk=s[19]; n,cols=ve.shape; b=ctx.layer_idx; e=ctx.EKV; lo=b*e; hi=lo+e
    box=ctx.dve_all_box
    if box[0] is None: box[0]=torch.full_like(ve,float('nan'))
    buf=box[0]; before=buf.clone()
    assert before[:,lo:hi].isnan().all()
    out=pre_bwd(ctx,dproj,dq,dk,dv)
    torch.testing.assert_close(buf[:,:lo],before[:,:lo],rtol=0,atol=0,equal_nan=True)
    torch.testing.assert_close(buf[:,hi:],before[:,hi:],rtol=0,atol=0,equal_nan=True)
    part=buf[:,lo:hi].reshape(n,ctx.KV,64); assert part.isfinite().all() and part.count_nonzero()>0
    dvref=dv.float(); dvref=dvref.masked_fill(sk.view(n,1,1),0) if ctx.has_sink else dvref
    g=(2*gv.float().sigmoid()).bfloat16().float(); expect=(dvref*g.unsqueeze(-1)).bfloat16()
    # Holo's atom bridge adds a second derivative path on channels 32:64.
    full=32 if ctx.has_holo else 64; assert torch.equal(expect[:,:,:full],part[:,:,:full]),(b,full)
    if b==0: assert ctx.is_ve_owner and box[0] is None and out[1] is buf and buf.isfinite().all()
    else: assert not ctx.is_ve_owner and box[0] is buf and out[1] is None
    dve_trace.append((n,b)); return out
TK._GGPreFn.backward=staticmethod(pre_checked)

def nodes(h):
    q=[h.grad_fn]; seen=set()
    while q:
        f=q.pop()
        if f is None or f in seen: continue
        seen.add(f); q.extend(x for x,_ in f.next_functions)
    return collections.Counter(type(f).__name__ for f in seen)

def one(direct):
    torch.manual_seed(1429); m=M.MHGAU(c); opt=O.ShardedSplitMuonH(m)
    named=dict(m.named_parameters()); names={id(p):n for n,p in named.items()}
    grouped=opt.muon_params+opt.adam_params+[opt.head]; assert collections.Counter(map(id,grouped))==collections.Counter(map(id,named.values()))
    opt.zero_grads(); trace.clear(); dve_trace.clear()
    kw=dict(bf16_layer_views=opt.bf16_layer_views,w_ve_all_leaf=opt.w_ve_all_leaf) if direct else {}
    h=m.hidden(ids,cos,sin,pos!=0,cu,13,**kw); logits=torch.nn.functional.linear(h,m.lm_head.weight.bfloat16()); loss=torch.nn.functional.cross_entropy(logits.float(),target)
    f=nodes(h); expected={'_VEAllProjFn':3,'_GGPreFn':20,'_GGPostPreFusedFn':20,'_SwiGLUPostPreFusedFn':17,'_SwiGLUPostFinalNormFn':3}
    print('direct',direct,'fused',{k:f[k+'Backward'] for k in expected},'attn',collections.Counter(trace),flush=True)
    assert all(f[k+'Backward']==v for k,v in expected.items()); assert trace==[(21,(0,13,21),13)]*5+[(21,(0,7,12,21),13)]*10+[(21,(0,13,21),13)]*5
    loss.backward(); assert dve_trace==[(21,b) for b in reversed(range(5))]+[(21,b) for b in reversed(range(10))]+[(21,b) for b in reversed(range(5))]
    grads={n:p.grad.detach().clone() for n,p in named.items() if p.grad is not None}
    if direct:
        assert all(p.grad is None for p in opt.muon_params)
        assert all(t.is_leaf and t.grad is not None and t.grad.dtype==torch.bfloat16 for *_,t in opt.leaf_records)
        for i,b in enumerate(m.layers):
            a,o,gu,down=opt.bf16_layer_views[i]; v=opt.w_ve_all_leaf.grad[i*b.EKV:(i+1)*b.EKV]
            mats=[*a.grad.split([b.EU,b.EKV,b.EQ,b.EKV]),o.grad,*gu.grad.chunk(2),down.grad,v]
            for suffix,t in zip(('u','v','q','k','o','gate','up','down','ve'),mats): grads[f'layers.{i}.w_{suffix}.weight']=t.float().clone()
    else: assert all(t.grad is None for *_,t in opt.leaf_records)
    assert set(grads)==set(named),(set(named)-set(grads)); assert all(t.isfinite().all() for t in grads.values())
    zeros=[n for n,t in grads.items() if not t.count_nonzero()]; skips=[i for i,b in enumerate(m.layers) if b.skip_scale is not None]
    print('loss',loss.item(),'tensors',len(grads),'elements',sum(t.numel() for t in grads.values()),'leaves',len(opt.leaf_records),'zero tensors',zeros,'skip scales',skips,flush=True)
    assert not zeros,zeros; assert len(skips)==9
    # Check packing on a real update, including (gate,up) transposes, VE offsets,
    # all live leaf refreshes, Adam updates, and checkpoint master restoration.
    stats=opt.step(.014,.001,grads['lm_head.weight'],[]); opt.sync_fp32_to_model()
    if c.get('value_conv'):
        live = [i for i,b in enumerate(m.layers) if b.value_lags is not None]
        assert live == list(range(5,15))
        for i in live:
            p = m.layers[i].value_lags
            assert any(t is p for t in opt.adam_params) and p.count_nonzero() > 0
    for i,p in enumerate(opt.muon_params):
        n=names[id(p)]; k,j=opt.param_to_slot[i]; t=opt.g_tot_buf[k][j]; assert torch.equal(t.T if opt.is_transposed[i] else t,grads[n]),n
    assert all(t.isfinite().all() for t in stats.values()); assert all(p.isfinite().all() for p in m.parameters())
    with torch.no_grad(): h2=m.hidden(ids,cos,sin,pos!=0,cu,13,**kw)
    assert not torch.equal(h,h2)
    return h.detach(),logits.detach(),grads,m.state_dict(),h2,stats
ref=one(False); actual=one(True)
for label,ref_t,test_t in zip(('hidden','logits','grads','post_step_fp32','post_step_hidden','norms'),ref,actual):
    if isinstance(ref_t,dict):
        assert ref_t.keys()==test_t.keys(); bad=[k for k in ref_t if not torch.equal(ref_t[k],test_t[k])]; assert not bad,(label,bad)
    else: assert torch.equal(ref_t,test_t),label
    print('bitwise equal:',label,flush=True)
print('PASS',flush=True)
