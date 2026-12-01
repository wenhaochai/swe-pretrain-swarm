"""Run from a neutral directory: python -I -B /absolute/path/to/test_swa.py"""
import math
import os
from pathlib import Path
import sys
import tempfile
from datetime import timedelta

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import CooldownSWA, SWA_MILESTONES, OZ, M


@torch.no_grad()
def check(rank, world, rendezvous):
    if world > 1:
        dist.init_process_group('gloo', rank=rank, world_size=world,
                                init_method='file://' + rendezvous, timeout=timedelta(seconds=30))
    torch.set_num_threads(1)
    torch.manual_seed(48)
    os.environ['NANOTB_CPU_BF16_TEST'] = '1'
    model = M.MHGAU(dict(M.CONFIG, vocab=33, layers=1, hidden=16, heads=2, kv_heads=2,
                          head_dim=8, rope_dim=4, mlp_dim=24))
    opt = OZ.ShardedSplitMuonH(model, rank=rank, world=world)
    model.register_buffer('mixed', torch.zeros(1, dtype=torch.bfloat16))
    model.register_buffer('integer', torch.tensor([2**55 + 3]))
    model.register_buffer('flag', torch.tensor(True))
    swa = CooldownSWA()
    assert SWA_MILESTONES[0] == 0.80 and SWA_MILESTONES[-1] == 0.985
    assert all(math.isclose(b-a, .185/7) for a,b in zip(SWA_MILESTONES, SWA_MILESTONES[1:]))
    expected_steps = [64, 67, 69, 71, 73, 75, 77, 79]
    oracle = {}
    for step in range(1, 81):
        if step < 80 and not swa.due(step / 80):
            continue
        # Deliberately stale live params; FP32 masters include values not exactly
        # representable by activation leaves. Odd head and MLP group force padding.
        names = {id(v): k for k,v in model.named_parameters()}
        sample = {}
        for i,p in enumerate(opt.muon_params):
            val = (torch.arange(p.numel()).view_as(p) + i*3 + step**2) / 8192
            sample[names[id(p)]] = val
            key, pos = opt.param_to_slot[i]
            per = len(opt.P_sh[key]); owner, local = divmod(pos, per)
            if owner == rank:
                opt.P_sh[key][local].copy_(val.T if opt.is_transposed[i] else val)
        h = torch.arange(opt.head.numel()).view_as(opt.head)/8192 + step
        sample[names[id(opt.head)]] = h
        opt.head_sh[:opt.head_valid_rows].copy_(h[opt.head_r0:opt.head_r1])
        for p in opt.adam_params:
            p.fill_(step**2 / 8192)
            sample[names[id(p)]] = p.clone()
        model.mixed.fill_(step/80)
        sample['mixed'] = model.mixed.float()
        for k,v in sample.items():
            oracle[k] = oracle.get(k, 0) + v.double()
        model.integer.add_(1); model.flag.logical_not_()
        if step == 80:
            break
        leaves = list(opt.w_act_tot.values()) + [opt.head_act, opt.w_ve_all_leaf]
        live = list(model.state_dict().values()) + leaves + list(opt.P_sh.values()) + [opt.head_sh]
        versions = [t._version for t in live]
        model._ws_dirty = False
        swa.snapshot(opt, step)
        assert not model._ws_dirty and versions == [t._version for t in live]
        assert rank == 0 or not swa.sums
    assert swa.steps == expected_steps
    opt.sync_fp32_to_model()
    if rank == 0:
        final = model.state_dict()
        out = swa.finish(final, 80)
        assert out.keys() == final.keys()
        for k,v in out.items():
            assert v.dtype == final[k].dtype
            ref = (oracle[k]/9).to(v.dtype) if k in oracle else final[k]
            torch.testing.assert_close(v, ref, rtol=0, atol=0, msg=k)
    if world > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        check(0, 1, '')
        mp.spawn(check, args=(2, os.path.join(tmp, 'gloo')), nprocs=2)
    print('OK: 1/2 ranks, 8 milestones + final, read-only masters, dtypes and independent mean')
