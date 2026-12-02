"""Two CPU ranks, one real optimizer step, synchronized faults, bounded join."""
import builtins,json,os,socket,sys,tempfile,time
from pathlib import Path
import torch
src=Path(__file__).resolve().parent

def worker(rank,mode,out,port,recipe):
    os.environ.update(RANK=str(rank),LOCAL_RANK=str(rank),WORLD_SIZE='2',MASTER_ADDR='127.0.0.1',MASTER_PORT=str(port),GLOO_SOCKET_IFNAME='lo',NANOTB_TRAIN_SECONDS='0')
    sys.path.insert(0,str(recipe));import train
    sys.argv=['train.py','--data','/data','--out',str(out),'--seed','5371','--cpu-smoke'];expected={'print':'rank zero failed: step report','save':'rank zero failed: save','clock':'clock stop I/O failed'}.get(mode)
    if rank==0:
        def fail(*args,**kw):raise OSError('injected '+mode)
        if mode=='print':train.print=fail
        if mode=='save':train.torch.save=fail
        if mode=='clock':
            old=train.clock._State._write
            def write(self,rec):
                if 'step' in rec:fail()
                return old(self,rec)
            train.clock._State._write=write
    try:
        train.main();assert expected is None
    except RuntimeError as e:
        assert expected and str(e)==expected,(rank,e,expected)
    finally:
        if train.dist.is_initialized():train.dist.destroy_process_group()
    (out/f'exit{rank}').write_text(str(expected))

if __name__=='__main__':
    import multiprocessing as mp
    ctx=mp.get_context('fork');parent=Path(sys.argv[1]).resolve();assert (parent/'train.py').read_bytes()!=(src/'train.py').read_bytes()
    with tempfile.TemporaryDirectory() as tmp:
        for mode in ('parent','ok','print','save','clock'):
            out=Path(tmp)/mode;out.mkdir()
            with socket.socket() as s:s.bind(('127.0.0.1',0));port=s.getsockname()[1]
            procs=[ctx.Process(target=worker,args=(i,mode,out,port,parent if mode=='parent' else src)) for i in range(2)]
            try:
                for p in procs:p.start()
                end=time.monotonic()+120
                for p in procs:p.join(max(0,end-time.monotonic()))
                assert all(p.exitcode==0 for p in procs),[p.exitcode for p in procs]
            finally:
                for p in procs:
                    if p.is_alive():p.kill();p.join()
            assert (out/'exit0').read_text()==(out/'exit1').read_text();print(mode,'both ranks returned',flush=True)
        dirs=[Path(tmp)/mode for mode in ('parent','ok')];a,b=[torch.load(d/'model.pt',weights_only=True) for d in dirs];assert a.keys()==b.keys() and all(torch.equal(a[k],b[k]) for k in a)
        losses=[json.loads((d/'dkv_timing.json').read_text())['steps'][0]['loss'] for d in dirs];assert losses[0]==losses[1];print('exact parent loss',losses[0],'and tensors',len(a))
