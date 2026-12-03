"""Independent sliding-pre partition study. Preserve the one-pass Q/K/V input alias;
exclude all five user outputs and all input storage from the saved-activation count.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent))
from probe import a,model,torch,config,FakeTensorMode


def sample(n,d,h,kv,dr,fake):
    hd=d//h; k=kv*hd; shapes=((n,d),(d,d),(d,),(k,d),(4,1,k),(k,d),(4,1,k),(h,d),(h*dr,d),(h*dr,)); xs=[]
    for j,s in enumerate(shapes):
        dt=torch.float32 if j else torch.bfloat16
        t=torch.empty(s,dtype=dt) if fake else torch.randn(s,dtype=dt)*(d**-.5 if j in (1,3,5,7,8) else 1.)
        xs.append(t.requires_grad_())
    seg=torch.arange(n)//7; masks=[(seg[i:]==seg[:-i]).float()[:,None] for i in (1,2,3)]
    def fn(x,*rest): return model._sliding_attn_pre(x,x,x,*rest,h,kv,hd,dr,2*hd**.5,2*dr**.5,1e-6)
    return fn,xs,masks


def run(case,detail=False):
    fn,xs,masks=case; stats={}
    def partition(joint,args,*,num_fwd_outputs,**kw):
        fw,bw=a.min_cut_rematerialization_partition(joint,args,compiler='inductor',num_fwd_outputs=num_fwd_outputs,**kw)
        assert num_fwd_outputs==5
        outs,=next(v.args for v in fw.graph.nodes if v.op=='output')
        storage=lambda v:v.meta['val'].untyped_storage(); key=lambda v:storage(v)._cdata
        excluded={key(v) for v in fw.graph.nodes if v.op=='placeholder'}|{key(v) for v in outs[:5]}
        live={key(v):storage(v).nbytes() for v in outs[5:] if key(v) not in excluded}
        def mm(g): return {v.name:(v.target,tuple(x.name for x in v.all_input_nodes)) for v in g.graph.nodes if v.target in (torch.ops.aten.mm.default,torch.ops.aten.bmm.default,torch.ops.aten.addmm.default)}
        f,b,orig=mm(fw),mm(bw),mm(joint); assert all(orig[k]==v for g in (f,b) for k,v in g.items())
        stats.update(noninput_saved_bytes=sum(live.values()),forward_mm=len(f),replay_mm=len(f.keys()&b.keys()),derivative_mm=len(b.keys()-f.keys()))
        if detail:
            stats['replay_shapes']=[[list(x.meta['val'].shape) for x in v.all_input_nodes] for v in bw.graph.nodes if v.name in f.keys()&b.keys()]
        return fw,bw
    def boxed(g,_): return a.make_boxed_func(g.forward)
    compiled=a.aot_function(fn,boxed,boxed,partition_fn=partition,decompositions=a.select_decomp_table(),dynamic=False)
    y=compiled(*xs,*masks); torch.manual_seed(57); grads=torch.autograd.grad(y,xs,[torch.randn_like(v) for v in y]);return (*y,*grads),stats


if __name__=='__main__':
    torch.set_num_threads(1); torch.manual_seed(5657); case=sample(39,64,4,2,8,False); ref=None
    for b in (1.,.875,.75,.625):
        with config.patch(activation_memory_budget=b):
            vals,_=run(case)
            if ref is None: ref=vals
            assert len(vals)==15 and all(torch.isfinite(x).all() and torch.equal(x,r) for x,r in zip(vals,ref,strict=True))
            for n in (32768,65536):
                with FakeTensorMode(): _,s=run(sample(n,1024,16,4,16,True))
                print(json.dumps(dict(n=n,budget=b,real_outputs=5,real_vjps=10,**s)),flush=True)
