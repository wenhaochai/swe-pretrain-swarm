"""Exercise rank-local failures through the trainer's actual outer retry policy."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import sys
import torch
import torch.distributed as dist
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent/'recipe'))
import train as T


def worker(rank,path):
    torch.set_num_threads(1)
    dist.init_process_group('gloo',init_method='file://'+path,rank=rank,world_size=2)
    try:
        stages=[(48,4,.2),(96,2,.7),(96,4,2.)]
        for case,expect in [('ok',1),('oom',2),('peak',2),('batch',4),('exhaust',4)]:
            args=SimpleNamespace(checkpoint_loop=1,split_checkpoint_loop=1,partial_ckpt_max_tokens=96)
            attempts=[]
            shapes=[]
            def probe(a,n,t,device,r,w,ddp):
                if t==48:
                    attempts.append((a.partial_ckpt_max_tokens,a.split_checkpoint_loop))
                    shapes.append([])
                shapes[-1].append((n,t))
                if rank==1 and case=='oom' and a.partial_ckpt_max_tokens and t==96:
                    raise torch.cuda.OutOfMemoryError('fixture')
                high=(case=='peak' and a.partial_ckpt_max_tokens and n==96) or (case=='batch' and n==192) or case=='exhaust'
                return (69. if high and rank==1 else 50.),0.
            state=torch.get_rng_state().clone()
            with patch.object(T,'run_peak_gpu_preflight',probe):
                try: selected=T.select_preflight_policy(args,stages,torch.device('cpu'),rank,2,True)
                except RuntimeError as err:
                    assert case=='exhaust' and 'no feasible preflight policy' in str(err)
                else:
                    assert case!='exhaust'
                    assert selected==(stages if case!='batch' else [*stages[:2],(96,2,2.)])
            assert attempts==[(96,1),(0,1),(0,0),(0,0)][:expect] and torch.equal(state,torch.get_rng_state())
            full=[(96,48),(96,96),(192,96)]
            expected_shapes=[full]*expect
            if case=='oom': expected_shapes[0]=full[:2]
            if case in ('batch','exhaust'): expected_shapes[-1]=full[:2]
            assert shapes==expected_shapes,(rank,case,shapes)
            if case!='exhaust':
                c=dict(T.M.CONFIG,hidden=32,inter=64,heads=4,kv_heads=2,head_dim=8,vocab=256,
                       bos_id=254,eos_id=255,seq_len=96,d_rel=4,rel_extent=24,sliding_window_size=24,
                       partial_ckpt_max_tokens=args.partial_ckpt_max_tokens,split_checkpoint_loop=args.split_checkpoint_loop)
                model=T.M.Inkling2Mini(c); model.init_weights(52); opt=torch.optim.SGD(model.parameters(),lr=.01)
                ids=torch.arange(96).reshape(1,-1); cu,mx=T.M.doc_boundaries(ids,eos_id=255)
                with patch.object(T.M,'grad_ckpt',wraps=T.M.grad_ckpt) as ck:
                    z=model.lm_head(model.hidden(ids.flatten(),cu,mx)); loss=F.cross_entropy(z[:-1],ids.flatten()[1:]);loss.backward();opt.step()
                    assert ck.call_count=={'ok':24,'oom':36,'peak':36,'batch':18}[case] and torch.isfinite(loss)
            print(f'rank={rank} case={case} attempts={attempts} PASS',flush=True)
    finally: dist.destroy_process_group()


if __name__=='__main__':
    with TemporaryDirectory() as d:
        torch.multiprocessing.start_processes(worker,args=(str(Path(d)/'init'),),nprocs=2,start_method='fork')
