"""Matched 2x2 TRAIN fit with fresh AdamW, both operations compiled for all arms.
Hash all parameter values and Adam moments/steps after every update. Evaluation
uses one stock eager path outside the checkpoint/partition treatment.
"""
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from fit import M, nll, scoped, torch, windows


def state(net,opt):
    h=hashlib.sha256(); oh=h.copy(); active=0
    def add(digest,key,t):
        digest.update(json.dumps([key,list(t.shape),str(t.dtype)]).encode()+b'\0')
        digest.update(t.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    for name,p in net.named_parameters():
        add(h,name,p)
        if p in opt.state:
            active+=1
            assert set(opt.state[p])=={'step','exp_avg','exp_avg_sq'}
            for k,t in sorted(opt.state[p].items()): add(oh,[name,k],t)
    return dict(parameters=h.hexdigest(),adam=oh.hexdigest(),active=active)


def run(items,budgets,pre_only,d=32):
    torch.manual_seed(5657)
    cfg=dict(M.CONFIG,loop_num_passes=1,hidden=d,inter=48 if d==32 else 3*d,heads=2,kv_heads=1,head_dim=d//2,d_rel=4,
             rel_extent=16,sliding_window_size=16,vocab=256,checkpoint_loop=True,split_checkpoint_loop=True)
    net=M.Inkling2Mini(cfg); net.init_weights(5657)
    opt=torch.optim.AdamW(net.parameters(),lr=.001,foreach=False)
    probe=items[3:]; size=sum(len(ids)-start for ids,start in probe)
    def score():
        net.eval()
        with torch.no_grad(): val=sum(nll(net,i).item() for i in probe)/(math.log(2)*size)
        net.train(); return val
    assert len(budgets) in (2,4)
    names=('_MLP_POST','_ATTN_POST','_SLIDE_PRE','_FULL_PRE')[:len(budgets)]
    ops=(M._mlp_and_sconv,M._attn_out_and_sconv,M._sliding_attn_pre,M._full_attn_pre)[:len(budgets)]
    calls=[[] for _ in ops]; compiled=[]
    for i,fn in enumerate(ops):
        compiled.append(scoped.scoped(budgets[i],calls[i],'aot',fn))
    checkpoint=M.grad_ckpt; seen=Counter(); visits=Counter()
    def choose(fn,*args,use_reentrant):
        assert not use_reentrant and fn in (M._block_pre,M._block_post)
        seen[fn.__name__]+=1
        if pre_only and fn is M._block_post: return fn(*args)
        return checkpoint(fn,*args,use_reentrant=False)
    def watch(i):
        def invoke(*args):
            visits[i]+=1
            return compiled[i](*args)
        return invoke
    losses=[]; bpb=[score()]; states=[state(net,opt)]
    for item in items[:3]:
        seen.clear(); visits.clear()
        with ExitStack() as stack:
            stack.enter_context(patch.object(M,'grad_ckpt',choose))
            for i,name in enumerate(names):
                stack.enter_context(patch.object(M,name,watch(i)))
            loss=nll(net,item)/(len(item[0])-item[1]); loss.backward()
        assert seen=={'_block_pre':6,'_block_post':6} and list(visits[i] for i in (0,1))==[12 if pre_only else 18]*2
        if len(ops)==4: assert [visits[i] for i in (2,3)]==[15,3],visits
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.); opt.step(); opt.zero_grad(set_to_none=True)
        losses.append(loss.item()); bpb.append(score()); states.append(state(net,opt))
    assert all(calls[i] and set(calls[i])=={b} for i,b in enumerate(budgets))
    assert all(math.isfinite(x) for x in losses+bpb) and all(x['active']>0 for x in states[1:])
    return dict(budgets=budgets,policy='pre' if pre_only else 'pre+post',bytes=size,nll=losses,held_train_bpb=bpb,states=states)


if __name__=='__main__':
    torch.set_num_threads(1); items=windows(); rows=[]
    for b in ((1.,1.),(.75,.875)):
        for pre_only in (False,True):
            torch._dynamo.reset(); r=run(items,b,pre_only); rows.append(r); print(json.dumps(r),flush=True)
    for k in ('nll','held_train_bpb','states','bytes'):
        assert all(r[k]==rows[0][k] for r in rows), 'hold: '+k+' differs'
