"""Test unpacked VJP pointers with checkpoint replay, absent grads, and strided grads."""
from contextlib import ExitStack
from importlib.util import spec_from_file_location, module_from_spec
from pathlib import Path
import sys
from unittest.mock import patch


def load(name, path):
    s = spec_from_file_location(name, path); m = module_from_spec(s); sys.modules[name] = m
    s.loader.exec_module(m); return m


root = Path(__file__).resolve().parent
f = load('fit_args', root.parent/'d-prod-ar-replay/diagnostics/fit_args.py')
stock = sys.modules['inkling_attnres']; new = load('ar_unpacked', root/'unpacked.py'); t = f.torch
t.set_num_threads(1)


def verify():
    from torch.utils.checkpoint import checkpoint
    from torch.autograd.profiler import profile
    t.manual_seed(5657); n, d = 41, 96
    for nq in (1,3):
        inputs = [t.randn(n,d,dtype=t.bfloat16) for _ in range(3)] + [t.randn((d,) if nq == 1 else (3,1,d))]
        dy = [t.randn(n,d*2)[:,::2] if j==1 else t.randn(n,d) for j in range(nq)]
        for use_ckpt,used in ([(False,nq),(True,nq),(True,1)] if nq==3 else [(False,1),(True,1)]):
            rows=[]; pointers=[]; stacks=[]
            for m in (stock,new):
                seen=[]; bwd=m._BlockAttnRes.backward
                def observer(ctx,*gout):
                    seen.append([g.data_ptr() for g in gout]); return bwd(ctx,*gout)
                def op(*args): return m.block_attn_res(args[:2],args[2],args[3],1e-6)
                leaves = tuple(x.detach().requires_grad_() for x in inputs)
                with ExitStack() as ctx:
                    f.enable_interpreter_rne(ctx)
                    ctx.enter_context(patch.object(m._BlockAttnRes,'backward',staticmethod(observer)))
                    y = checkpoint(op,*leaves,use_reentrant=False) if use_ckpt else op(*leaves)
                    y = (y,) if nq==1 else y
                    with profile() as prof:
                        grads = t.autograd.grad(y[:used], leaves, dy[:used])
                rows.append((*y,*grads)); pointers.append(seen)
                stacks.append(sum(evt.count for evt in prof.key_averages() if evt.key=='aten::stack'))
            assert all(t.equal(a,b) for a,b in zip(*rows)); assert len(pointers[1]) == 1
            assert pointers[1][0][:used] == [x.data_ptr() for x in dy[:used]]
            if nq==3 and used==3: assert stacks[0] > stacks[1], stacks
            print('NQ',nq,'ckpt',use_ckpt,'used',used,'stack calls',stacks,'exact output/all grads',flush=True)


def layout():
    # Exercise RMSNorm/projection consumers in the actual model rather than injecting dy.
    c=dict(f.M.CONFIG, loop_num_passes=1, hidden=32, inter=48, heads=2, kv_heads=1,
           head_dim=16, d_rel=4, rel_extent=16, sliding_window_size=16, vocab=256)
    t.manual_seed(5657); model=f.M.Inkling2Mini(c); model.init_weights(5657)
    original=new._BlockAttnRes.backward; layouts=[]
    def observed(ctx,*gs):
        if len(gs)==3:
            layouts.append([(g.is_contiguous(), tuple(g.stride()),g.dtype) for g in gs])
        return original(ctx,*gs)
    with ExitStack() as ctx:
        f.enable_interpreter_rne(ctx)
        ctx.enter_context(patch.object(f.M,'_BLOCK_AR',new.block_attn_res))
        ctx.enter_context(patch.object(new._BlockAttnRes,'backward',staticmethod(observed)))
        f.loss(model,(t.randint(256,(40,)),17)).backward()
    print('full-layer upstream layouts:',layouts,flush=True)
    assert len(layouts)==2 and all(x[0] and x[2]==t.float32 for g in layouts for x in g)


def wide():
    t.manual_seed(5657); n,d=137,1024
    for nb in (2,4):
        states=[t.randn(n,d,dtype=t.bfloat16) for _ in range(nb+1)]
        query=t.randn(3,1,d); dy=[t.randn(n,d) for _ in range(3)]; rows=[]
        with ExitStack() as ctx:
            f.enable_interpreter_rne(ctx)
            for m in (stock,new):
                leaves=[x.detach().requires_grad_() for x in (*states,query)]
                ys=m.block_attn_res(leaves[:nb],leaves[nb],leaves[-1],1e-6)
                rows.append((*ys,*t.autograd.grad(ys,leaves,dy)))
        assert all(t.equal(x,y) and t.isfinite(x).all() for x,y in zip(*rows))
        print('PASS D1024 N137 NB',nb,'all forward/VJPs exact',flush=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['wide']:
        wide()
    elif sys.argv[1:] == ['layout']:
        layout()
    elif sys.argv[1:] == ['fit']:
        items=f.windows('/data/train/sessions.jsonl.gz',40,9); rows=[]
        for m in (stock,new):
            with patch.object(f.M,'_fused_block_attn_res',m.block_attn_res): rows.append(f.run('stock',5657,items,3))
        assert rows[0]==rows[1]; print('three-update max delta 0',flush=True)
    else: verify()
