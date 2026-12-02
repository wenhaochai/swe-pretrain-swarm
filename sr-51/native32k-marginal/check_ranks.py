"""Two-rank Gloo fit/broadcast and error-path smoke; synthetic inputs only."""
from datetime import timedelta
import os
from pathlib import Path
import sys

import numpy as np
import torch
import torch.distributed as dist

sys.path.insert(0,str(Path(__file__).resolve().parent/'recipe'))
from marginal import fit_bias
from train import rank_zero_stage

if __name__=='__main__':
    rank=int(os.environ['RANK']);dist.init_process_group('gloo',timeout=timedelta(seconds=45));toks=np.array([2,2,3,6,1,2]);off=np.array([[0,3],[3,6]])
    for malformed in (False,True):
        bias=torch.zeros(16)
        try:
            with rank_zero_stage(rank,'cpu','marginal smoke') as write:
                if write:bias.copy_(fit_bias(toks,off[:0] if malformed else off,16,1))
            dist.broadcast(bias,src=0)
        except RuntimeError as e:assert malformed and str(e)=='rank zero failed during marginal smoke'
        else:assert not malformed and torch.equal(bias,fit_bias(toks,off,16,1))
        dist.barrier()
    dist.destroy_process_group();print(f'rank {rank}: valid and rejected fits passed',flush=True)
