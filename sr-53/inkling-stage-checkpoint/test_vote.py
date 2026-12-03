"""Exercise the policy's actual collective semantics on Gloo; no simulated HBM claims."""
import argparse
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist


def main(root):
    sys.path.insert(0,str(root))
    import stage_ckpt as s
    dist.init_process_group('gloo'); rank, world = dist.get_rank(), dist.get_world_size()
    args = SimpleNamespace(preflight=1,try_no_ckpt=1,loop_passes=1,checkpoint_loop=1,max_steps=0)
    shapes = [(128,2*world,0.2),(256,world,0.7),(256,2*world,2.0)]
    try:
        zeros, fork = torch.zeros, torch.random.fork_rng
        # Replace device operations only. All policy code and inter-rank votes run live.
        with patch.object(s.torch,'zeros',side_effect=lambda n,device: zeros(n)), \
             patch.object(s.torch.random,'fork_rng',side_effect=lambda devices:fork(devices=[])), \
             patch.object(s.torch.cuda,'empty_cache'):
            for fault in ('none','over','oom','nan','unexpected'):
                calls = []
                def peak(a,n,t,d,r,w,ddp):
                    assert a.checkpoint_loop==0 and args.checkpoint_loop==1 and w==world and r==rank
                    calls.append((t,n//t)); torch.rand(1)
                    if t==256 and rank==world-1:
                        if fault=='over': return 62.01,65.0
                        if fault=='oom': raise torch.cuda.OutOfMemoryError()
                        if fault=='nan': return float('nan'),70.0
                        if fault=='unexpected': raise ValueError('injected failure')
                    return 62.0,70.0
                state=torch.get_rng_state()
                try:
                    actual=s.certified_shapes(args,shapes,world,torch.device('cuda',0),rank,peak)
                except RuntimeError as exc:
                    assert fault=='unexpected' and 'non-memory preflight failure' in str(exc)
                else:
                    wanted={(128,2),(256,1)} if fault=='none' else {(128,2)}
                    assert fault!='unexpected' and actual==wanted,(actual,wanted)
                assert torch.equal(state,torch.get_rng_state())
                assert calls==[(128,2),(256,1)] and args.checkpoint_loop==1
            assert not s.certified_shapes(args,shapes,world,torch.device('cpu'),rank,lambda *_:1/0)
        dist.barrier()
        if rank==0: print(f'PASS: {world} ranks, 5 vote scenarios; RNG restored including exception path')
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);main(p.parse_args().root)
