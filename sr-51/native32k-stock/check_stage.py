"""Launch with two local torchrun ranks; exercise success, failure and next collective."""
from datetime import timedelta
import os
from pathlib import Path
import sys
import torch.distributed as dist

sys.path.insert(0,str(Path(__file__).resolve().parent/'recipe'))
from train import rank_zero_stage


def main():
    rank=int(os.environ['RANK']);dist.init_process_group('gloo',timeout=timedelta(seconds=30))
    with rank_zero_stage(rank,'cpu','success') as write: assert write==(rank==0)
    try:
        with rank_zero_stage(rank,'cpu','injected') as write:
            if write: raise OSError('intentional test failure')
    except RuntimeError as e: assert str(e)=='rank zero failed during injected'
    else: raise AssertionError('rank did not receive the failure')
    dist.barrier();dist.destroy_process_group();print(f'rank {rank}: both paths passed',flush=True)

if __name__=='__main__':main()
