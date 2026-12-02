"""Run with GLOO_SOCKET_IFNAME=lo and OMP_NUM_THREADS=1:
python -m torch.distributed.run --master-addr=127.0.0.1 --master-port=29487 --nproc-per-node=2 test_gloo_smoke.py

Reference: run both shards serially, without collectives, then average in FP32.
This isolates communication/update errors without changing BF16 matmul rounding.
"""
import copy
from datetime import timedelta
from pathlib import Path
import sys

import numpy as np
import torch
import torch.distributed as dist

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent / 'recipe'))
import model as M
from train import MuonH

A = M.A
T = 9
V = A.SHORT + A.BLOCK + 5  # two tail groups, second is partial


def smoke():
    rank = dist.get_rank()
    assert dist.get_world_size() == 2
    model = M.Qwen3(dict(M.CONFIG, vocab=V, hidden=8, inter=16, layers=1,
                          heads=1, kv_heads=1, head_dim=8))
    counts = np.random.default_rng(17).integers(0, 100, size=V)
    spellings = [f'tok{V-i:05d}' for i in range(V)]  # reverse ID order in this one band
    if rank == 0:
        model.configure(counts, spellings=spellings)
    else:
        model.ordinal.fill_(-1)
        model.bias.fill_(float('nan'))
    for buf in (model.ordinal, model.bias):
        dist.broadcast(buf, 0)
    ordinal, bias, _ = A.layout(counts, spellings=spellings)
    assert torch.equal(model.ordinal, ordinal) and torch.equal(model.bias, bias)
    token = model.ordinal.argsort()
    freq = sorted(range(V), key=lambda i: (-int(counts[i]), i))
    expected_order = freq[:A.SHORT] + sorted(freq[A.SHORT:], reverse=True)
    assert token.tolist() == expected_order
    assert set(expected_order[-5:]) != set(freq[-5:])  # lexical group membership really changed
    model.init_weights(23)
    ref = copy.deepcopy(model)
    opt, refopt = MuonH(model), MuonH(ref)
    groups = {'muon': opt.muon, 'adam': opt.adam_params, 'head': [opt.head]}
    pending = {k: [] for k in groups}
    side = torch.empty_like(opt.head)
    cos, sin = M.rope_tables(T, 8, model.c['rope_theta'], 'cpu')
    cuts = torch.tensor([0, T], dtype=torch.int32)
    mask = torch.ones(T); mask[-1] = 0

    def routed(net, ids, buf):
        h = net.hidden(ids, cos, sin, cuts, T)
        return A.RoutedCE.apply(h, net.lm_head.weight, ids.roll(-1), mask, 3, buf,
                                net.bias, net.ordinal, A.SHORT, A.BLOCK)

    def enqueue(group, grad):
        pending[group].append(dist.all_reduce(grad, op=dist.ReduceOp.AVG, async_op=True))

    def hook(group, p):
        nonlocal rows
        if p is model.embed.weight:
            rows = p.grad.index_select(0, active)
            enqueue(group, rows)
        else:
            enqueue(group, p.grad)

    for group in ('muon', 'adam'):
        for p in groups[group]:
            p.register_post_accumulate_grad_hook(lambda p, g=group: hook(g, p))

    for step in range(3):
        # Each rank sees head targets and a different tail group. Equal mask sums
        # make the mean of shard means exactly the global token-weighted objective.
        shards = [token[torch.tensor([1, 2, lo, 4, lo+1, 6, lo+2, 8, lo+3]) + step % 2]
                  for lo in (A.SHORT, A.SHORT + A.BLOCK)]
        active = torch.cat(shards).unique()
        rows = None
        expected = {n: torch.zeros_like(p) for n, p in ref.named_parameters()}
        losses = []
        for ids in shards:
            ref.zero_grad(set_to_none=True)
            gw = torch.empty_like(side)
            loss = routed(ref, ids, gw)
            losses.append(loss.detach())
            loss.backward()
            ref.lm_head.weight.grad = gw
            for n, p in ref.named_parameters():
                expected[n].add_(p.grad * 0.5)
        for n, p in ref.named_parameters():
            p.grad = expected[n].clone()  # optimizer clips gradients in place

        model.zero_grad(set_to_none=True)
        loss = routed(model, shards[rank], side)
        enqueue('head', side)
        loss.backward()
        opt.head.grad = side
        torch.testing.assert_close(loss.detach(), losses[rank])
        names = {p: n for n, p in model.named_parameters()}

        def wait(group):
            for work in pending[group]:
                work.wait()
            pending[group].clear()
            if group == 'adam':
                model.embed.weight.grad.index_copy_(0, active, rows)
            for p in groups[group]:
                torch.testing.assert_close(p.grad, expected[names[p]], rtol=1e-6, atol=1e-8)

        opt.step(0.01, 0.002, wait)
        refopt.step(0.01, 0.002)
        for p, q in zip(model.parameters(), ref.parameters()):
            torch.testing.assert_close(p, q, rtol=1e-6, atol=1e-8)
        replica = torch.nn.utils.parameters_to_vector(model.parameters()).detach()
        peer = replica.clone()
        dist.broadcast(peer, 0)
        assert torch.equal(replica, peer), f'replica mismatch after step {step+1}'
        if rank == 0:
            print(f'step {step+1}: mean loss {torch.stack(losses).mean():.6f}; gradients, updates and replicas match', flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    dist.init_process_group('gloo', timeout=timedelta(seconds=45))
    try:
        smoke()
    finally:
        dist.destroy_process_group()
