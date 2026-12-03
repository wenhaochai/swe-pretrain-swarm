"""Inject a rank-1 NaN into the candidate to exercise the exact operator gate."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent/'job'))
import torch
import torch.distributed as dist
import view_preflight as pf


def main():
    dist.init_process_group('gloo')
    try:
        assert dist.get_world_size() == 2
        original = pf.arm
        @contextmanager
        def inject(view):
            with original(view):
                if dist.get_rank() == 1 and view == pf.SQUEEZE:
                    op = pf.model._BLOCK_AR
                    with patch.object(pf.model, '_BLOCK_AR', lambda *args: op(*args) * float('nan')):
                        yield
                else:
                    yield
        rejected = False
        with patch.object(pf, 'arm', inject):
            try:
                pf.check(torch.device('cpu'),32,5657)
            except RuntimeError as e:
                assert 'differs from stock' in str(e) and 'inf' in str(e), str(e)
                rejected = True
        vote = torch.tensor(int(rejected)); dist.all_reduce(vote)
        assert vote.item() == 2
        if dist.get_rank() == 0: print('PASS rank-1 nonfinite candidate rejected on both ranks')
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
