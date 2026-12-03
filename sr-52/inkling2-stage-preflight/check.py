"""Exercise stage probes on two Gloo ranks with real CPU updates and injected OOM."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import sys

import torch
import torch.distributed as dist
import torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parent / 'recipe'))
import train as T


def worker(rank, path):
    torch.set_num_threads(1)
    dist.init_process_group('gloo',init_method='file://'+path,rank=rank,world_size=2)
    try:
        c=dict(T.M.CONFIG,hidden=32,inter=64,heads=4,kv_heads=2,head_dim=8,vocab=256,
               bos_id=254,eos_id=255,seq_len=96,d_rel=4,rel_extent=24,sliding_window_size=24,
               partial_ckpt_max_tokens=96)
        model=T.M.Inkling2Mini(c); model.init_weights(52)
        opt=torch.optim.SGD(model.parameters(),lr=.01)
        stages=[(48,4,.2),(96,2,.7),(96,4,2.)]
        for inject in (False,True):
            calls=[]
            def probe(args,n,t,device,r,w,ddp):
                calls.append((n,t)); ids=torch.randint(1,254,(n//t,t)); ids[:,32]=255
                if inject and rank==1 and t==96:
                    raise torch.cuda.OutOfMemoryError('injected rank-local probe failure')
                cu,mx=T.M.doc_boundaries(ids,eos_id=255)
                opt.zero_grad(set_to_none=True)
                with patch.object(T.M,'grad_ckpt',wraps=T.M.grad_ckpt) as ck:
                    h=model.hidden(ids.flatten(),cu,mx); z=model.lm_head(h).reshape(*ids.shape,-1)
                    keep=(ids[:,:-1]!=255)&(ids[:,1:]!=255)
                    loss=F.cross_entropy(z[:,:-1][keep],ids[:,1:][keep]);loss.backward();opt.step()
                    assert ck.call_count==(24 if n<=96 else 36) and torch.isfinite(loss)
                return float(len(calls)+rank),0.0  # synthetic memory signal for max reduction
            state=torch.get_rng_state().clone()
            with patch.object(T,'run_peak_gpu_preflight',probe):
                oom,peak=T.probe_stages(None,stages,torch.device('cpu'),rank,2,True)
            assert torch.equal(state,torch.get_rng_state()) and oom==inject
            expected=[(96,48),(96,96)] + ([] if inject else [(192,96)])
            assert calls==expected and peak==(2 if inject else 4),(rank,calls,peak)
            print(f'rank={rank} injected={inject} calls={calls} max_signal={peak} RNG preserved',flush=True)
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    plan=[(16384,16,.2),(32768,8,.7),(32768,16,2.)]
    assert T.preflight_shapes(plan+[plan[-1]],8)==[(32768,16384),(32768,32768),(65536,32768)]
    with TemporaryDirectory() as d:
        torch.multiprocessing.start_processes(worker,args=(str(Path(d)/'init'),),nprocs=2,start_method='fork')
