"""Two-rank Gloo test of admission decisions, without measuring GPU memory."""
from pathlib import Path
from types import SimpleNamespace
import sys
import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parent / 'job'))
import view_preflight as pf
import model
import inkling_attnres as ar


def main():
    dist.init_process_group('gloo')
    try:
        assert dist.get_world_size() == 2
        orig = model._BLOCK_AR
        p = torch.zeros(1,8,requires_grad=True); q = torch.zeros(8,requires_grad=True)
        for case, expected, count in [('boundary', (0,1), 2), ('short-margin', (1,1), 4),
                                      ('off-oom', (1,1), 3), ('whole', (1,0), 4),
                                      ('all-oom', 'headroom', 3), ('fatal', 'failed', 2)]:
            args = SimpleNamespace(paired_replay=1, checkpoint_loop=1, split_checkpoint_loop=1,
                                   loop_passes=1, try_no_ckpt=1)
            calls = []
            def probe():
                pol = (args.checkpoint_loop, args.split_checkpoint_loop)
                view = type(model._BLOCK_AR([], p, q, 1e-6).grad_fn).__name__
                assert view in ('SelectBackward0', 'SqueezeBackward1')
                calls.append((pol, view))
                if dist.get_rank() == 1:
                    if case == 'fatal' and view.startswith('Squeeze'): raise ValueError('injected compiler error')
                    if case == 'short-margin' and not pol[0] and view.startswith('Squeeze'): return 62.01, 63.
                    if (case == 'all-oom' or (case == 'off-oom' and not pol[0]) or
                        (case == 'whole' and pol != (1,0))): raise torch.cuda.OutOfMemoryError()
                return 62., 62.
            try:
                pf.select_policy(args, torch.device('cpu'), probe)
            except RuntimeError as e:
                assert isinstance(expected, str) and expected in str(e), (case, str(e))
            else:
                assert (args.checkpoint_loop, args.split_checkpoint_loop) == expected
                assert calls[-2:] == [(expected,'SelectBackward0'), (expected,'SqueezeBackward1')]
            assert len(calls) == count and ar.BWD_TILES == 16 and model._BLOCK_AR is orig
            peers = [None, None]; dist.all_gather_object(peers, calls); assert peers[0] == peers[1]
            if dist.get_rank() == 0: print('PASS',case,flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
