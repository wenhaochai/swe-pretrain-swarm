"""Two-rank Gloo test: an I/O error on one rank must reach both ranks."""
import sys
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import torch.distributed as dist
sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
from train import stage


dist.init_process_group('gloo', timeout=timedelta(seconds=30))
rank=dist.get_rank(); assert dist.get_world_size()==2
with TemporaryDirectory() as d:
    for writer in (None,0,1):
        caught=False
        try:
            with stage('test write','cpu'):
                if rank==writer: (Path(d)/'missing'/'test').write_text('x')
        except RuntimeError as e:
            assert str(e)=='distributed stage failed: test write'; caught=True
        assert caught==(writer is not None)
        dist.barrier()
if rank==0: print('PASS: normal stage and both single-rank I/O failures',flush=True)
dist.destroy_process_group()
