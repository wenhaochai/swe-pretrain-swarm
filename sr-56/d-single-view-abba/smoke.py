"""Synthetic CPU checks: python -IB smoke.py [eager|interpret|policy]."""
import argparse
import copy
import os
from pathlib import Path
import sys
from types import SimpleNamespace

mode = argparse.ArgumentParser(description=__doc__)
mode.add_argument('mode', choices=('eager', 'interpret', 'policy'))
mode = mode.parse_args().mode
root = Path(__file__).resolve().parent
os.environ.update(CUDA_VISIBLE_DEVICES='', TRITON_INTERPRET='1' if mode == 'interpret' else '0',
                  TMPDIR=str(root), TRITON_CACHE_DIR=str(root/'.triton-cache'),
                  TORCHINDUCTOR_CACHE_DIR=str(root/'.inductor-cache'))
sys.path.insert(0, str(root/'job'))
import torch
import torch.distributed as dist
import model as M
import inkling_attnres as ar
import replay
import train_view as V
import view_preflight as pf

cpu = torch.device('cpu')
torch.manual_seed(5657)
torch.set_num_threads(1)
original = M._BLOCK_AR


def node(t):
    return type(t.grad_fn).__name__


def selector():
    # FP32 throughout in interpreter mode (no dependence on host bf16 emulation).
    n, d = 17, 1024
    p, b, q = [torch.randn(shape, requires_grad=True) for shape in ((n,d),(n,d),(d,))]
    dy = torch.randn_like(p)
    ref = None
    for view in (None, V.STOCK, V.SQUEEZE):
        with V.arm(view):
            y = M._BLOCK_AR([b],p,q,1e-6)
            if view is not None:
                assert node(y).startswith('SelectBackward' if view == V.STOCK else 'SqueezeBackward')
                parent = type(y.grad_fn.next_functions[0][0]).__name__
                assert parent == '_BlockAttnResBackward' if mode == 'interpret' else parent.startswith('UnsqueezeBackward')
            values = (y.detach(), *torch.autograd.grad(y, (q,p,b), dy))
            if ref is None:
                ref = values
            assert all(torch.isfinite(t).all() and torch.equal(t,r) for t,r in zip(values,ref,strict=True))
        assert M._BLOCK_AR is original
    q3 = torch.randn(3,1,d,requires_grad=True)
    for view in (None,V.STOCK,V.SQUEEZE):
        with V.arm(view):
            ys = M._BLOCK_AR([b],p,q3,1e-6)
            assert len(ys)==3 and all(node(y).startswith('UnbindBackward') for y in ys)
    assert M._BLOCK_AR is original and ar.BWD_TILES == 16
    print('PASS selector nodes, exact seeded gradients, 3-query unbind, restore:', mode)


def small_replay():
    m = M.Inkling2Mini(dict(layers=6, loop_start=3, loop_end=6, loop_num_passes=1,
                            hidden=32, inter=64, heads=2, kv_heads=1, head_dim=16,
                            vocab=64, seq_len=16, d_rel=4, rel_extent=16, sliding_window_size=16))
    m.init_weights(5657)
    initial = copy.deepcopy(m.state_dict())
    batches = torch.randint(0,63,(11,17))
    cu = torch.tensor([0,16],dtype=torch.int32)
    stats = [None]
    seen = []
    def reset():
        m.load_state_dict(initial)
        seen.append([])
    def step(batch,lr,adam_lr,af,mom,t_frac_cur):
        j = len(seen[-1]); view = V.ABBA[len(seen)-1]
        assert torch.equal(batch,batches[j]) and af == 1 and mom == 0 and t_frac_cur == .35
        assert lr == .03*((j+1)/30.) and adam_lr == .01*((j+1)/30.)
        example = M._BLOCK_AR([], m.embed.weight[:1], m.final_input_query, 1e-6)
        seen[-1].append(node(example))
        assert node(example).startswith('SelectBackward' if view == V.STOCK else 'SqueezeBackward')
        m.zero_grad(set_to_none=True)
        logits = m.lm_head(m.hidden(batch[:-1],cu,16))
        loss = torch.nn.functional.cross_entropy(logits,batch[1:])
        loss.backward()
        with torch.no_grad():
            for p in m.parameters():
                if p.grad is not None:
                    p.add_(p.grad,alpha=-lr)
        stats[0] = loss.detach()*16
        return loss,None
    rows = replay.replay(m,step,reset,batches,.03,.01,cpu,stats,11*16)
    summary = replay.summarize(rows,16)
    assert summary['max_loss_gap'] == summary['max_train_arg_bpb_gap'] == 0
    assert summary['parity_ok'] and M._BLOCK_AR is original and len(seen)==4
    assert all(len(ops)==11 for ops in seen) and len(set(rows[0]['losses']))>1
    for key in ('losses','train_arg_bpb'):
        bad = copy.deepcopy(rows)
        for i,delta in ((1,.004),(2,-.004)):
            if key == 'losses': bad[i][key][0] += delta
            else: bad[i][key] += delta
        assert not replay.summarize(bad,16)['parity_ok']
    print('PASS split-checkpoint synthetic six-layer replay; 44 updates; zero loss/BPB gap')


def admission():
    # Launch with two Gloo ranks to check that a remote-only rejection retries both arms.
    dist.init_process_group('gloo')
    try:
        assert dist.get_world_size()==2
        p = torch.randn(1,8,requires_grad=True); q = torch.randn(8,requires_grad=True)
        for paired in (True,False):
            args = SimpleNamespace(paired_replay=paired, checkpoint_loop=1, split_checkpoint_loop=1,
                                   loop_passes=1, try_no_ckpt=1)
            calls = []
            def probe():
                actual = node(M._BLOCK_AR([],p,q,1e-6))
                kind = ('stock' if actual.startswith('SelectBackward') else 'squeeze'
                        if actual.startswith('SqueezeBackward') else None)
                policy = (args.checkpoint_loop,args.split_checkpoint_loop)
                calls.append((policy,kind))
                if paired and not policy[0] and kind == 'squeeze' and dist.get_rank()==1:
                    return 62.1,63.
                return 62.,62.
            pf.select_policy(args,cpu,probe)
            expected = ([(pol,v) for pol in ((0,1),(1,1)) for v in (V.STOCK,V.SQUEEZE)]
                        if paired else [((0,1),None)])
            assert calls == expected and (args.checkpoint_loop,args.split_checkpoint_loop)==expected[-1][0]
            assert M._BLOCK_AR is original and ar.BWD_TILES == 16
        if dist.get_rank()==0: print('PASS shared admission after remote squeeze-only rejection and inactive fallback')
    finally:
        dist.destroy_process_group()


if mode == 'policy':
    admission()
else:
    selector()
    if mode == 'eager':
        pf.check(cpu,1024,5657)
        small_replay()
