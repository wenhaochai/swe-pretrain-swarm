"""Exercise real Gloo collectives and compare checkpoints (no judge, no Dev)."""
import json,os,shutil,socket,subprocess,sys,tempfile
from pathlib import Path
import torch

here=Path(__file__).resolve().parent
if sys.argv[1]=='worker':
    code,mode=sys.argv[2:4];sys.argv=sys.argv[:1]+sys.argv[4:];sys.path.insert(0,code)
    import train
    join=train.AsyncMetadataScanner.try_join
    def test_join(self,max_wait_s=0.,force_kill=False):
        if not force_kill and max_wait_s==.05:return None,.05,'running'
        if not force_kill and max_wait_s==.25:
            if mode=='exception':raise RuntimeError('test boundary metadata exception')
            return None,.25,'test unavailable'
        return join(self,max_wait_s,force_kill)
    train.AsyncMetadataScanner.try_join=test_join;train.main();sys.exit(0)

fixture=Path(sys.argv[1]).resolve(); assert (fixture/'train'/'offsets.npy').is_file()
parent=here.parents[1]/'sr-12/exp04-a15m-qwen3-winner'
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',GLOO_SOCKET_IFNAME='lo',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',RAYON_NUM_THREADS='1')
with tempfile.TemporaryDirectory() as td:
    work=Path(td);code=work/'code';code.mkdir()
    for f in parent.glob('*.py'):shutil.copy(f,code)
    # Apply the two context-checked hunks without changing directory.
    target=code/'train.py';text=target.read_text();hunks=(here/'handoff.patch').read_text().split('\n@@ ')
    assert len(hunks)==3
    for h in hunks[1:]:
        lines=h.split(' @@',1)[1].split('\n',1)[1].splitlines(True)
        before=''.join(l[1:] for l in lines if l.startswith((' ','-'))).rstrip('\n')
        after=''.join(l[1:] for l in lines if l.startswith((' ','+'))).rstrip('\n')
        assert text.count(before)==1;text=text.replace(before,after)
    target.write_text(text)
    records={};state={};tok={}
    for mode in ('unavailable','exception'):
        out=work/mode
        with socket.socket() as s:s.bind(('127.0.0.1',0));port=s.getsockname()[1]
        cmd=[sys.executable,'-IB','-m','torch.distributed.run','--rdzv-backend=static','--master-addr=127.0.0.1',f'--master-port={port}','--nproc_per_node=2',str(here/'check.py'),'worker',str(code),mode,'--data',str(fixture),'--out',str(out),'--seed','0','--max_steps','8','--seq_len','512','--batch','2','--hidden','64','--inter','160','--layers','6','--heads','4','--kv_heads','2','--head_dim','16','--sliding_window_size','64','--target_vocab','1024','--tok_fit_docs','16','--tok_fit_slice_toks','512','--tok_fit_max_mb','4','--dir_pmi_rank','0','--val_docs','1','--mtp_cap','64','--compile','0','--smem_ce','0','--log_every','1']
        p=subprocess.run(cmd,env=env,capture_output=True,text=True,timeout=110);log=p.stdout+p.stderr
        if p.returncode:raise RuntimeError(log[-8000:])
        assert '[meta_hotswap] kept_intrinsic' in log and '[stage-> 2]' in log and '[done]' in log
        assert ('RuntimeError: test boundary metadata exception' in log)==(mode=='exception')
        summary=json.loads((out/'config.json').read_text())['train_summary'];assert summary['selection']['meta_pending_s1'] and summary['steps']==8 and [z['steps'] for z in summary['stages']]==[4,4]
        records[mode]=dict(steps=summary['steps'],tokens=summary['total_tokens'],stages=[z['T'] for z in summary['stages']],world=2)
        tok[mode]=(out/'custom_tok.json').read_bytes();state[mode]=torch.load(out/'model.pt',map_location='cpu',weights_only=True)
    a,b=state.values();assert a.keys()==b.keys() and all(torch.equal(a[k],b[k]) for k in a);assert tok['exception']==tok['unavailable'];records['identical_tensors']=len(a);print(json.dumps(records,indent=2))
