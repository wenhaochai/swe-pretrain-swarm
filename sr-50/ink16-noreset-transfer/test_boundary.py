"""Float/BF16 CPU tests of local identity VJP, snapshot path and unmodified one-pass trunk."""
import sys, fcntl
from pathlib import Path
sys.dont_write_bytecode=True;sys.path.insert(0,str(Path(__file__).resolve().parent))
import screen as s

def check():
    _,T,carry=s.setup();import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(97)
    c=dict(T.INKLING_CONFIG,vocab=256,bos_id=254,eos_id=255,seq_len=192,hidden=32,inter=96,heads=2,kv_heads=1,head_dim=16,layers=16,loop_start=4,loop_end=12,loop_num_passes=1,sliding_window_every_n=4,n_layers_per_attn_res_block=4,fourier_near=64,fourier_freqs=32)
    m=T.Inkling2Mini(c);m.reset_parameters(97);reset=T._ckpt_post;assert m.message_queries is None
    boundaries=[b.layer_idx for b in m.layers if b.is_block_boundary];assert boundaries==[0,4,8,12];assert [b.layer_idx for b in m.layers if not b.is_sliding]==[3,7,11,15]
    n=16;cu=torch.tensor([0,7,n],dtype=torch.int32);meta=(*T.build_doc_meta(cu,n,int(c['log_scaling_n_floor']),float(c['log_scaling_alpha'])),cu)
    rnd=lambda *sz: torch.randn(*sz).bfloat16();x=rnd(n,32).requires_grad_();a=rnd(n,2,16);q=rnd(n,32);v=rnd(n,32);v2=rnd(n,32);prior=[];local=[]
    for b in m.layers:
        args=(b,a,q,x,prior,None,meta)
        y0,s0=reset(*args);y1,s1=carry(*args)
        if b.is_block_boundary:
            target=T.unweighted_rms_norm_f32(x,b.eps).to(x.dtype);assert torch.equal(s0,target) and torch.equal(s1,target)
            snapshot_vjp=torch.autograd.grad((s1*v2).sum(),x)[0];assert snapshot_vjp.isfinite().all() and snapshot_vjp.norm()>0
            assert not torch.equal(y0,y1)
            prior=[*prior,s0.detach()]
        else:
            assert s0 is s1 is None and torch.equal(y0,y1)
            assert torch.equal(torch.autograd.grad((y0*v).sum(),x)[0],torch.autograd.grad((y1*v).sum(),x)[0])
        # Null sublayer contributions to isolate direct path, not the snapshot or mixer path.
        b.attn_sub_scale=b.mlp_sub_scale=0.
        try:
            for fun in (reset,carry):
                y,_=fun(*args);identity=(fun is carry or not b.is_block_boundary)
                assert torch.equal(y,x if identity else torch.zeros_like(x));g=torch.autograd.grad((v*y).sum(),x)[0];assert torch.equal(g,v if identity else torch.zeros_like(v))
        finally:b.attn_sub_scale,b.mlp_sub_scale=2.,.5
        if b.is_block_boundary:local.append(dict(layer=b.layer_idx,reset_direct_vjp_norm=0.,carry_direct_vjp_norm=float(v.float().norm()),snapshot_vjp_norm=float(snapshot_vjp.float().norm())))
    ids=torch.randint(0,250,(n,));tracked={};visits=[];block_reads=[];orig_ar=T._BLOCK_AR
    def post(b,a,q,h,blocks,msg,meta,eager=False):
        visits.append(b.layer_idx);y,sn=carry(b,a,q,h,blocks,msg,meta,eager)
        if b.is_block_boundary:
            h.retain_grad();sn.retain_grad();tracked[b.layer_idx]=(h,sn)
        return y,sn
    def ar(blocks,partial,query,eps):
        if query is m.final_input_query:block_reads.append(len(blocks))
        return orig_ar(blocks,partial,query,eps)
    T._BLOCK_AR=ar;T._ckpt_post=post
    try:
        h=m.hidden(ids,cu,n);(h.float()*v.float()).mean().backward();assert visits==list(range(16)) and block_reads==[4]
        for rec in local:
            i=rec['layer'];h,sn=tracked[i]
            for name,t in [('input',h),('snapshot',sn),('mlp_query',m.layers[i].mlp_res_query),('attn_output_weight',m.layers[i].o_proj.weight)]:
                g=t.grad;assert g.isfinite().all() and g.norm()>0;rec[name+'_grad_norm']=float(g.float().norm())
    finally:T._ckpt_post=reset;T._BLOCK_AR=orig_ar
    return dict(boundaries=local,one_pass_visits=visits,full_layers=[3,7,11,15],final_snapshot_count=block_reads[0],nonboundary_forward_and_vjp_identical=12,zero_sublayer_identity_vjp_exact=True)
if __name__=='__main__':
    with open(s.LOCK,'a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);s.f.out(s.HERE/'boundary_checks.json',check())
