"""Exercise the shipped admission gate across two CPU/Gloo ranks, including a one-rank mismatch."""
from contextlib import ExitStack
from datetime import timedelta
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

here=Path(__file__).resolve().parent;os.environ['TRITON_INTERPRET']='1';sys.path[:0]=[str(here/'job'),str(Path(sys.argv[1]).resolve())]
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import state_gate
from check_parity import enable_interpreter_rne


def worker(rank,tmp):
    torch.set_num_threads(1);torch.manual_seed(5700+rank);ar=state_gate.ar;fn=ar._BlockAttnResNQFn;forward=fn.forward
    dist.init_process_group('gloo',init_method=(Path(tmp)/'rendezvous').as_uri(),rank=rank,world_size=2,timeout=timedelta(seconds=90))
    try:
        for inject,initial in [(False,False),(True,True),(False,True)]:
            triggers=[];cap=ar._NQ_SCRATCH_BYTES
            def wrapped(ctx,*args):
                y=forward(ctx,*args)
                if inject and rank==1 and torch.is_inference_mode_enabled():
                    y.flatten()[0]+=1;triggers.append(True)
                return y
            with ExitStack() as st:
                enable_interpreter_rne(st);st.enter_context(patch.object(fn,'forward',staticmethod(wrapped)));st.enter_context(patch.object(ar,'BATCH_STATE_SUM',initial));rng=torch.get_rng_state().clone()
                try:result=state_gate.check('cpu',32)
                except RuntimeError as exc:
                    if str(exc)!='v2 batched state reduction failed equality':raise
                    result={'equal':False}
                assert result['equal'] is (not inject) and ar.BATCH_STATE_SUM is initial and ar._NQ_SCRATCH_BYTES==cap and torch.equal(rng,torch.get_rng_state());assert len(triggers)==(2 if rank==1 and inject else 0)
            obs=[None,None];dist.all_gather_object(obs,dict(rank=rank,perturbations=len(triggers),**result))
            if rank==0:print(json.dumps(dict(backend='gloo-cpu',width=32,inject=inject,initial_batch=initial,ranks=obs)),flush=True)
    finally:dist.destroy_process_group()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as t:mp.spawn(worker,args=(t,),nprocs=2,join=True)
