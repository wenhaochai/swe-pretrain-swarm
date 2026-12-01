"""Two fresh two-rank Gloo trainers, no imported checkpoint or change to optimizer."""
import os
from pathlib import Path
import re
import subprocess
import sys

import torch


def main(parent,out):
    out.mkdir(exist_ok=False)
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:6])
    flags='--data /data --seed 0 --max_steps 8 --batch 2 --seq_len 256 --hidden 64 --heads 4 --kv_heads 4 --layers 2 --mlp_dim 128 --target_vocab 1024 --tok_fit_docs 20 --tok_fit_slice_toks 512 --tok_fit_max_mb 1 --prog_3stage 0 --compile 0 --ctx_warmup 64 --window_schedule 128,-1 --ptr_enable 0 --ema_enable 0 --dyn_eval 0 --log_every 1'.split()
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',RAYON_NUM_THREADS='2',CUDA_VISIBLE_DEVICES='',GLOO_SOCKET_IFNAME='lo')
    ref=None
    for j,recipe in enumerate((parent,Path(__file__).resolve().parent/'recipe')):
        dest=out/str(j);log=out/f'{j}.log'
        import socket
        with socket.socket() as s:
            s.bind(('127.0.0.1',0)); port=s.getsockname()[1]
        with log.open('w') as f:
            subprocess.run([sys.executable,'-I','-m','torch.distributed.run','--nnodes=1','--node-rank=0','--master-addr=127.0.0.1','--master-port='+str(port),'--nproc-per-node=2','--no-python',sys.executable,'-I',str(recipe/'train.py'),'--out',str(dest),*flags],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
        rows=re.findall(r'^step=\s*(\d+).*?step_s=([.0-9]+)s .*?loss=([.0-9]+)',log.read_text(),re.M)
        assert len(rows)==8
        state=torch.load(dest/'model.pt',map_location='cpu',weights_only=True)
        key=((dest/'custom_tok.json').read_bytes(),[r[-1] for r in rows])
        print('arm',j,'rate',1/float(rows[-1][1]),'final loss',rows[-1][-1],flush=True)
        if ref is None:ref=(state,key)
        else:
            assert key==ref[1] and state.keys()==ref[0].keys() and all(torch.equal(v,ref[0][k]) for k,v in state.items())
            print('exact tokenizer, 8 logged losses and',len(state),'checkpoint tensors')


if __name__=='__main__':main(*map(Path,sys.argv[1:]))
