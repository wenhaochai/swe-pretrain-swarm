"""Two-rank Gloo test of admission decisions, without measuring GPU memory."""
from pathlib import Path
from types import SimpleNamespace
import sys
import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'job'))
import tile_preflight as pf


def main():
    dist.init_process_group('gloo')
    try:
        assert dist.get_world_size() == 2
        for case, expected, count in [('boundary', (0,1), 2), ('short-margin', (1,1), 4),
                                      ('off-oom', (1,1), 3), ('whole', (1,0), 4),
                                      ('all-oom', 'headroom', 3), ('fatal', 'failed', 2)]:
            args = SimpleNamespace(paired_replay=1, checkpoint_loop=1, split_checkpoint_loop=1,
                                   loop_passes=1, try_no_ckpt=1)
            calls = []
            def probe():
                pol = (args.checkpoint_loop, args.split_checkpoint_loop)
                tiles = pf.ar.BWD_TILES
                calls.append((pol, tiles))
                if dist.get_rank() == 1:
                    if case == 'fatal' and tiles == 4: raise ValueError('injected compiler error')
                    if case == 'short-margin' and not pol[0] and tiles == 4: return 62.01, 63.
                    if (case == 'all-oom' or (case == 'off-oom' and not pol[0]) or
                        (case == 'whole' and pol != (1,0))): raise torch.cuda.OutOfMemoryError()
                return 62., 62.
            try:
                pf.select_policy(args, torch.device('cpu'), probe)
            except RuntimeError as e:
                assert isinstance(expected, str) and expected in str(e), (case, str(e))
            else:
                assert (args.checkpoint_loop, args.split_checkpoint_loop) == expected
                assert calls[-2:] == [(expected,16), (expected,4)]
            assert len(calls) == count and pf.ar.BWD_TILES == 16
            peers = [None, None]; dist.all_gather_object(peers, calls); assert peers[0] == peers[1]
            if dist.get_rank() == 0: print('PASS',case,flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
