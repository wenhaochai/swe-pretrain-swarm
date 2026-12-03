"""Conditional one-step sensitivity: inject only the three real full-layer query VJPs into a matched CPU optimizer update."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from check_cotangents import M,ar,torch,F,patch,ExitStack,enable_interpreter_rne,json
import optim_zero1 as OZ


def fixture():
    torch.manual_seed(5657)
    cfg=dict(M.CONFIG,vocab=128,hidden=32,inter=48,heads=2,kv_heads=1,head_dim=16,d_rel=4,rel_extent=16,sliding_window_size=16,seq_len=256)
    net=M.Inkling2Mini(cfg); net.init_weights(5657); opt=OZ.ShardedInklingMuonH(net,world=1,emb_wd=.04,head_row_eq=.15)
    ids=torch.randint(0,120,(138,)); cu=torch.tensor([0,52,137],dtype=torch.int32)
    def backward(ids):
        opt.zero_grads(); net.lm_head.weight.grad=None  # eager head stands in for the trainer's external CE buffer
        h=net.hidden(ids[:-1],cu,85); loss=F.cross_entropy(net.lm_head(h),ids[1:]); loss.backward()
    def update(): return opt.step(.002,.0008,net.lm_head.weight.grad,[])
    backward(ids); update(); hits={}; stock=M._BLOCK_AR
    names={id(b.attn_res_query):f'layers.{i}.attn_res_query' for i,b in enumerate(net.layers) if not b.is_sliding}
    def observe(bs,p,q,eps):
        y=stock(bs,p,q,eps); name=names.get(id(q))
        if name:
            assert name not in hits and q.abs().max()>0; dy=[None]*3
            hits[name]=([b.detach().clone() for b in bs],p.detach().clone(),q.detach().clone(),eps,dy)
            for j,lane in enumerate(y):
                def hook(g,j=j): dy[j]=g.detach().clone()
                lane.register_hook(hook)
        return y
    with patch.object(M,'_BLOCK_AR',observe): backward(ids.roll(7))
    assert len(hits)==3
    return net,opt,hits,update


def snapshot(net,opt):
    result={}
    for name,p in net.named_parameters():
        result['w:'+name]=p.detach().clone()
        if p.grad is not None: result['g:'+name]=p.grad.detach().clone()
        for k,v in opt.adam.state.get(p,{}).items(): result[k+':'+name]=v.clone()
    return result


def vjps(hits):
    grads={16:{},4:{}}
    with ExitStack() as stack:
        enable_interpreter_rne(stack)
        for name,(bs,p,q,eps,dy) in hits.items():
            bs=[b.bfloat16() for b in bs]; p=p.bfloat16(); q.requires_grad_(); g=torch.stack(dy)
            assert g.norm()>0 and torch.isfinite(g).all()
            for tiles,table in grads.items():
                with patch.object(ar,'BWD_TILES',tiles):
                    out=ar._BlockAttnRes.apply(q,p,eps,*bs); table[name],=torch.autograd.grad(out,q,g)
    return grads


def run():
    torch.set_num_threads(1)
    net,opt,hits,update=fixture(); initial=snapshot(net,opt); grads=vjps(hits)
    def finish(net,opt,update,t):
        for name,g in grads[t].items(): net.get_parameter(name).grad.copy_(g)
        stats=update(); assert opt.t==2
        return snapshot(net,opt),float(stats['gnorm_adam'])
    a,n1=finish(net,opt,update,16); net,opt,_,update=fixture(); repeated=snapshot(net,opt)
    assert initial.keys()==repeated.keys() and all(torch.equal(v,repeated[k]) for k,v in initial.items())
    b,n2=finish(net,opt,update,4); assert a.keys()==b.keys()
    changes={}
    for k,x in a.items():
        y=b[k]; assert torch.isfinite(x).all() and torch.isfinite(y).all(); diff=x!=y
        if diff.any():
            group,name=k.split(':',1); scope='query' if name in hits else 'other'; key=scope+':'+group
            n,err=changes.get(key,[0,0]); changes[key]=[n+int(diff.sum()),max(err,float((x-y).abs().max()))]
    assert any(k.endswith(':g') for k in changes)
    print(json.dumps(dict(identical_preupdate_tensors=len(initial),injected=list(hits),query_elements=sum(g.numel() for g in grads[4].values()),
        non2d_preclip_norm=[n1,n2],changed_count_max_abs=changes)),flush=True)


if __name__=='__main__': run()
