"""Check reader against the actual nanotb clock on CPU. Not a GPU timing benchmark."""
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0,str(Path(__file__).resolve().parent))
sys.path.append('/task')
from read_abba import crosscheck_clock
from nanotb import clock


def worker(rank,world,tmp):
    torch.set_num_threads(1)
    dist.init_process_group('gloo',rank=rank,world_size=world,init_method='file://'+str(Path(tmp)/'rdzv'))
    try:
        # Reuse the staged trainer's root-error broadcast around clock file creation.
        sys.path.insert(0,str(Path(__file__).resolve().parent/'job'))
        from train import rank0
        rank0(lambda: clock.init(tmp)); clock.init(tmp); rows=[]
        for i in range(32):
            dist.barrier(); before=clock.total(); clock.start()
            if rank==i%world: time.sleep(.002)
            assert clock.stop()
            ms=torch.tensor((clock.total()-before)*1000,dtype=torch.float64)
            dist.all_reduce(ms,op=dist.ReduceOp.MAX)
            rows.append(dict(step_ms=ms.item(),clock_s=clock.total()))
        if rank==0:
            events=[json.loads(line) for line in (Path(tmp)/'clock.jsonl').read_text().splitlines()]
            out=crosscheck_clock(rows,events)
            assert out['rank0_clocked_s']>0 and out['rank0_between_steps_s']>0
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    os.environ['CUDA_VISIBLE_DEVICES']=''
    with tempfile.TemporaryDirectory() as tmp:
        mp.start_processes(worker,args=(8,tmp),nprocs=8,start_method='fork')
    print('All 32 clock records passed using eight CPU Gloo ranks.')
