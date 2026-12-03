"""Count executed CPU matrix operations on a warmed stock 12-layer trunk.
Label replay by whether a block phase is entered during backward; count actual
aten events (not FX node estimates or checkpoint entries). No profiler timings.
"""
from collections import Counter
from contextlib import ExitStack
from functools import wraps
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from live_trunk import M, scoped, torch
from torch.profiler import profile, ProfilerActivity, record_function


def measure(budgets,policy,n=128,d=64,skip=None):
    assert policy in ('pre','pre+post','boundary')
    assert skip is None or (skip in (4,5) and policy=='pre+post')
    torch.manual_seed(5657)
    cfg=dict(M.CONFIG,loop_num_passes=1,hidden=d,inter=3*d,heads=4,kv_heads=2,head_dim=d//4,d_rel=8,
             rel_extent=32,sliding_window_size=32,vocab=256,checkpoint_loop=True,split_checkpoint_loop=True)
    net=M.Inkling2Mini(cfg); net.init_weights(5657)
    ids=torch.randint(0,256,(n,)); cu=torch.tensor([0,n//2,n],dtype=torch.int32); dy=torch.randn(n,d)
    old_ckpt=M.grad_ckpt; calls=[[] for _ in budgets]; replay=False; entries=Counter()
    def label(fn,phase):
        @wraps(fn)
        def run(*args):
            tag='phase:'+('replay:' if replay else 'forward:')+phase
            entries[tag]+=1
            with record_function(tag): return fn(*args)
        return run
    with ExitStack() as stack:
        for phase in ('pre','attn','post'):
            name='_block_'+phase; stack.enter_context(patch.object(M,name,label(getattr(M,name),phase)))
        def choose(fn,*args,use_reentrant):
            assert fn in (M._block_pre,M._block_post) and not use_reentrant
            if fn is M._block_pre and args[0].layer_idx==skip:
                assert not args[0].is_block_boundary and args[0].is_sliding==(skip==4)
                return fn(*args)
            if fn is M._block_post and (policy=='pre' or (policy=='boundary' and not args[0].is_block_boundary)): return fn(*args)
            return old_ckpt(fn,*args,use_reentrant=False)
        stack.enter_context(patch.object(M,'grad_ckpt',choose))
        ops=[('_MLP_POST',M._mlp_and_sconv),('_ATTN_POST',M._attn_out_and_sconv)]
        if len(budgets)==4: ops.extend([('_SLIDE_PRE',M._sliding_attn_pre),('_FULL_PRE',M._full_attn_pre)])
        assert len(ops)==len(budgets)
        for i,(name,fn) in enumerate(ops):
            stack.enter_context(patch.object(M,name,scoped.scoped(budgets[i],calls[i],'aot',fn)))
        def step():
            nonlocal replay
            replay=False
            h=net.hidden(ids,cu,n//2); replay=True
            h.backward(dy); return h
        step(); net.zero_grad(set_to_none=True); entries.clear()
        warmed=list(map(len,calls)); assert min(warmed)>0
        with profile(activities=[ProfilerActivity.CPU],record_shapes=True) as prof: h=step()
        assert warmed==list(map(len,calls)), 'compiled during the measured step'
    digest=hashlib.sha256(h.detach().float().numpy().tobytes()); active=0
    for name,p in net.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(); digest.update(name.encode()); digest.update(p.grad.contiguous().view(torch.uint8).numpy().tobytes()); active+=1
    assert active==263 and entries=={'phase:forward:pre':12,'phase:forward:attn':12,'phase:forward:post':12,'phase:replay:pre':6-int(skip is not None),**({} if policy=='pre' else {'phase:replay:post':2 if policy=='boundary' else 6})},entries
    # mm/bmm/addmm are leaf matrix ops here; skip outer linear/matmul wrappers.
    counts=Counter(); shapes=Counter(); post_macs=0
    for ev in prof.events():
        if ev.name not in ('aten::mm','aten::bmm','aten::addmm'): continue
        parent=ev.cpu_parent
        while parent and not parent.name.startswith('phase:'): parent=parent.cpu_parent
        phase=parent.name if parent else 'outside'; counts[phase]+=1
        if phase=='phase:replay:post':
            assert ev.name=='aten::mm'
            (m,k),(kk,v)=ev.input_shapes; assert k==kk; post_macs+=m*k*v
        if phase.startswith('phase:replay:'):
            shapes[phase+' '+ev.name+' '+str(ev.input_shapes)]+=1
    assert counts['phase:replay:pre']>0 and (counts['phase:replay:post']==0)==(policy=='pre')
    return dict(budgets=budgets,policy=policy,post_replay_macs=post_macs,entries=entries,matrix_calls=counts,
                replay_shapes=shapes,total=sum(counts.values()),output_gradient_digest=digest.hexdigest())


if __name__=='__main__':
    torch.set_num_threads(1); rows=[]
    for b in ((1.,1.),(.75,.875)):
        for policy in (('pre+post','boundary') if sys.argv[1:]==['boundary'] else ('pre+post','pre')):
            torch._dynamo.reset(); row=measure(b,policy); rows.append(row); print(json.dumps(row),flush=True)
    assert len({r['output_gradient_digest'] for r in rows})==1
