"""Run with two CPU/Gloo ranks: persistent bindings, rank-local failures, common policy."""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch._functorch import config

sys.path.insert(0, str(Path(__file__).resolve().parent/'job'))
import model
import remat_preflight as pf
import replay
from train_remat import ABBA, arm, compiled_arm


def main():
    dist.init_process_group('gloo')
    try:
        assert dist.get_world_size() == 2
        rank = dist.get_rank()
        dev = torch.device('cpu')
        orig, ar = model._MLP_POST, model._BLOCK_AR
        bindings = {b: compiled_arm(b,'cpu') for b in ABBA}
        assert bindings[1.] is not bindings[.75]
        assert config.activation_memory_budget == 1.
        # Verify shared compiled wrappers across the operator gate and policy probes.
        pf.check(dev, 64, 5657+rank)
        assert config.activation_memory_budget == 1. and model._MLP_POST is orig
        args = SimpleNamespace(checkpoint_loop=1, split_checkpoint_loop=1, loop_passes=1,
                               try_no_ckpt=1, paired_replay=1)
        probes = []
        def probe():
            ckpt, split = args.checkpoint_loop, args.split_checkpoint_loop
            b = next(b for b,f in bindings.items() if f is model._MLP_POST)
            assert model._BLOCK_AR is ar and config.activation_memory_budget == 1.
            probes.append((ckpt,split,b))
            if rank == 1 and b == .75:
                if not ckpt: return 62.01, 63.
                if split: raise torch.cuda.OutOfMemoryError('injected')
            return 62., 63.
        pf.select_policy(args, dev, probe)
        assert probes == [(c,s,b) for c,s in [(0,1),(1,1),(1,0)] for b in (1.,.75)]
        assert (args.checkpoint_loop, args.split_checkpoint_loop) == (1,0)
        assert model._MLP_POST is orig

        # Rank 1's B arm has a bad gradient only; outputs still match.
        from contextlib import contextmanager
        @contextmanager
        def poison(b, device):
            with arm(b, device):
                f = model._MLP_POST
                def wrapped(*xs):
                    y = f(*xs)
                    y.register_hook(lambda dy: dy * float('nan'))
                    return y
                with patch.object(model, '_MLP_POST', wrapped if (rank == 1 and b == .75) else f):
                    yield
        with patch.object(pf, 'arm', poison):
            try:
                pf.check(dev, 64, 5657+rank)
            except RuntimeError as exc:
                assert 'gate failed' in str(exc)
            else:
                raise AssertionError('rank-local NaN in VJP accepted')

        # Loss/BPB alone are insufficient: only rank 1 in the third block drifts.
        order = iter(range(4)); current = None
        def reset():
            nonlocal current
            current = next(order)
        def digest():
            return str(rank) + ('changed' if rank == 1 and current == 2 else '')
        rows = replay.replay(SimpleNamespace(c={'checkpoint_loop':1, 'split_checkpoint_loop':0}),
                             lambda *a, **k: (torch.tensor(2.), None), reset, range(11),
                             .01,.01,dev,[torch.tensor(1.)],32,digest)
        assert [r['state_match_ranks'] for r in rows] == [2,2,1,2]
        assert not replay.summarize(rows,32)['parity_ok']
        assert model._MLP_POST is orig and model._BLOCK_AR is ar
        if not rank: print('PASS scope restoration, common policy, remote VJP and state rejection')
    finally:
        dist.destroy_process_group()


if __name__ == '__main__': main()
