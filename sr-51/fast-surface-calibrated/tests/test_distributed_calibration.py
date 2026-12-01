"""CPU/Gloo two-rank calibration against the same synthetic sessions on one rank."""
import sys
import tempfile
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from copy_calibration import calibrate
from pointer import MultiScaleSessionPointer
from model import rope_tables


class Trunk(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(32, 8)
        self.lm_head = torch.nn.Linear(8, 32, bias=False)

    def hidden(self, ids, *args, **kwargs):
        h = self.embed(ids)
        return h, h


def run(rank, world, overweight):
    torch.manual_seed(321)
    torch.set_num_threads(1)
    model = Trunk()
    head = MultiScaleSessionPointer(8, torch.arange(32), torch.arange(32).repeat(5, 1), d_ptr=4)
    # Deliberately overweight copies to exercise the accepted broadcast, too.
    if overweight:
        head.mix[-1].bias.data[0] -= 5
    specials = {'<tool_call>': 0, '</tool_call>': 1, '<|eot_id|>': 2}
    tok = SimpleNamespace(eos_id=31, pb_lens=np.ones(32, dtype=int), token_to_id=specials.get)
    x = np.random.default_rng(7).integers(3, 31, size=(16, 65), dtype=np.int64)
    x[:, 0] = 0; x[:, -1] = 31; x[:, 25:-1] = 7
    docs = (list(range(0, 16, 2)), list(range(1, 16, 2)))
    rope = rope_tables(65, 2, 100., torch.device('cpu'))
    shift, info = calibrate(head, model, tok, x.ravel(), np.full(x.size, 6, np.uint8),
                            np.arange(16)[:, None]*65 + [0, 65], docs, rope, rank, world)
    info.pop('elapsed_s')
    return shift, info


def worker(rank, path, expected):
    dist.init_process_group('gloo', rank=rank, world_size=2, init_method=f'file://{path}', timeout=timedelta(seconds=30))
    try:
        actual = [run(rank, 2, bias) for bias in (False, True)]
        assert actual == expected, f'rank {rank} differs from serial'
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    expected = [run(0, 1, bias) for bias in (False, True)]
    assert [x[1]["status"] for x in expected] == ["no_paired_gain", "accepted"], expected
    with tempfile.TemporaryDirectory() as tmp:
        mp.start_processes(worker, args=(str(Path(tmp)/'group'), expected), nprocs=2, start_method='fork')
    print('Both ranks exactly match serial decision, counts, shifts and paired delta:', expected)
