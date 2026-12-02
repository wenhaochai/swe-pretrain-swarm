"""Exercise the same parity and error-agreement paths without CUDA timing."""
import multiprocessing as mp,os,socket,subprocess,sys,tempfile,time
from datetime import timedelta
from pathlib import Path
import torch
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here));import gate as g

def worker(rank,port,paths):
    os.environ['GLOO_SOCKET_IFNAME']='lo';torch.set_num_threads(1);g.dist.init_process_group('gloo',init_method=f'tcp://127.0.0.1:{port}',world_size=2,rank=rank,timeout=timedelta(seconds=45));device=torch.device('cpu')
    try:
        arms=g.models(paths)
        def scalar_range(*args):return range(*(v.handle.data.item() if hasattr(v,'handle') else v for v in args))
        for m in arms:
            for fn in (m._inkling_attn_fwd_kernel,m._inkling_attn_bwd_dkv_kernel):fn.fn.__globals__['range']=scalar_range
        cpu=tuple(x.half() if x.dtype==torch.bfloat16 else x for x in g.case(rank,259))
        for w in (0,65):
            _,pair=g.agreed(device,'parity',lambda:g.checked(arms,cpu,w,device));assert len(pair)==2
        for mode in ('launch exception','mismatch','unwritten'):
            def inject():
                if rank==0:return
                if mode=='launch exception':raise ValueError('injected nonroot launch error')
                other=[x.clone() for x in pair];other[1][0,0,0]=float('nan') if mode=='unwritten' else float(pair[1][0,0,0])+1.;g.require_equal((pair,other))
            try:g.agreed(device,mode,inject)
            except RuntimeError as exc:assert str(exc)==f'one or more ranks failed: {mode}'
            else:raise AssertionError(mode)
            g.dist.barrier()
        print(f'rank {rank}: two matched fixtures; three synchronized failures; final barrier returned',flush=True)
    finally:g.dist.destroy_process_group()

if __name__=='__main__':
    assert os.environ.get('TRITON_INTERPRET')=='1';owner=Path('/opt/start/arch/inkling_2_mini/model.py');ctx=mp.get_context('fork')
    with tempfile.TemporaryDirectory() as td:
        copy=Path(td)/'model.py';copy.write_bytes(owner.read_bytes());subprocess.run(['git','-C',td,'apply',str(here.parent/'inkling-dkv-fixed64/model.patch')],check=True)
        with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
        ps=[ctx.Process(target=worker,args=(i,port,(owner,copy))) for i in range(2)]
        try:
            for p in ps:p.start()
            end=time.monotonic()+120
            for p in ps:p.join(max(0,end-time.monotonic()))
            assert all(p.exitcode==0 for p in ps),[p.exitcode for p in ps]
        finally:
            for p in ps:
                if p.is_alive():p.kill();p.join()
