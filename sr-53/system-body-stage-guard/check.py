"""Two-rank stage-boundary fault injection; compare parent and guarded checkpoints."""
import hashlib,json,multiprocessing,os,socket,sys,tempfile,time
from pathlib import Path
import torch

here=Path(__file__).resolve().parent

def worker(rank,port,code,data,out,mode):
    os.environ.update(RANK=str(rank),LOCAL_RANK=str(rank),WORLD_SIZE='2',MASTER_ADDR='127.0.0.1',MASTER_PORT=str(port),GLOO_SOCKET_IFNAME='lo')
    with (out/f'rank{rank}.log').open('w',buffering=1) as log:
        os.dup2(log.fileno(),1);os.dup2(log.fileno(),2)
        sys.path.insert(0,str(code));import train
        join=train.AsyncMetadataScanner.try_join
        def poll(self,max_wait_s=0.,force_kill=False):
            if not force_kill and max_wait_s==.05:return None,.05,'running'
            if not force_kill and max_wait_s==.25:
                assert rank==0
                if mode=='exception':raise RuntimeError('forced stage metadata failure')
                return None,.25,'unavailable'
            return join(self,max_wait_s,force_kill)
        train.AsyncMetadataScanner.try_join=poll
        sys.argv=['train','--data',str(data),'--out',str(out),'--seed','5376','--max_steps','6','--batch','2','--seq_len','512','--hidden','64','--layers','2','--mlp_dim','128','--heads','2','--kv_heads','2','--head_dim','32','--target_vocab','1024','--tok_fit_docs','12','--tok_fit_slice_toks','256','--tok_fit_max_mb','4','--compile','0','--ce_chunk','256','--log_every','1','--ptr_enable','0','--dyn_eval','0','--ema_enable','0','--ctx_warmup','2','--orphan_prefix','64']
        train.main();print('worker returned',flush=True)

if __name__=='__main__':
    parent,data=map(lambda p:Path(p).resolve(),sys.argv[1:]);assert hashlib.sha256((parent/'train.py').read_bytes()).hexdigest()=='09e44b1bc4485d8cbe0ddd4cfd632ec912dd3b81985f77cf2fcbf6c1a7e3d9cf'
    ctx=multiprocessing.get_context('fork');arms=[]
    with tempfile.TemporaryDirectory() as td:
        for mode,code in [('unavailable',parent),('exception',here.parent/'system-body-token')]:
            out=Path(td)/mode;out.mkdir();arms.append(out)
            with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
            ps=[ctx.Process(target=worker,args=(r,port,code,data,out,mode)) for r in range(2)]
            try:
                for p in ps:p.start()
                end=time.monotonic()+160
                for p in ps:p.join(max(0,end-time.monotonic()))
                logs=[(out/f'rank{r}.log').read_text() for r in range(2)]
                if not all(p.exitcode==0 for p in ps):raise RuntimeError('\n'.join(s[-4000:] for s in logs))
                assert all('worker returned' in s for s in logs)
                assert ('RuntimeError: forced stage metadata failure' in logs[0])==(mode=='exception')
                assert logs[0].count('[meta_hotswap] kept_intrinsic')==1
                summary=json.loads((out/'config.json').read_text())['train_summary'];steps=[s['steps'] for s in summary['stages']];assert steps==[2,3,1] and summary['steps']==6
                print(mode,'stage steps',steps,'tokens',summary['total_tokens'],flush=True)
            finally:
                for p in ps:
                    if p.is_alive():p.kill();p.join()
        a,b=[torch.load(out/'model.pt',map_location='cpu',weights_only=True) for out in arms];assert a.keys()==b.keys() and all(torch.equal(a[k],b[k]) for k in a);assert (arms[0]/'custom_tok.json').read_bytes()==(arms[1]/'custom_tok.json').read_bytes();print('Exact model tensors:',len(a),'and tokenizer bytes')
