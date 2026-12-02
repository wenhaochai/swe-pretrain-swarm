"""Small equal-step train confirmation on eight Gloo ranks (separate from timed handoff)."""
import torch
import json
import multiprocessing as mp
import os
from pathlib import Path
import re
import socket
import sys


def rank(r,port,recipe,fixture,out):
    with (out/f'rank{r}.log').open('w') as f:
        os.dup2(f.fileno(),1); os.dup2(f.fileno(),2)
        os.environ.update(RANK=str(r),LOCAL_RANK=str(r),WORLD_SIZE='8',MASTER_ADDR='127.0.0.1',MASTER_PORT=str(port),GLOO_SOCKET_IFNAME='lo')
        sys.path.insert(0,str(recipe)); import train
        # Bound setup worker count and thread oversubscription in this CPU smoke.
        cpus=sorted(os.sched_getaffinity(0)); os.sched_setaffinity(0,cpus[:min(len(cpus),8)])
        sys.argv=['train.py','--data',str(fixture),'--out',str(out),*'--seed 5397 --max_steps 3 --seq_len 256 --batch 8 --hidden 64 --layers 2 --mlp_dim 128 --heads 2 --kv_heads 2 --head_dim 32 --target_vocab 1024 --tok_fit_docs 12 --tok_fit_slice_toks 256 --tok_fit_max_mb 4 --compile 0 --ce_chunk 256 --log_every 1 --ema_enable 0'.split()];train.main();sys.stdout.flush();sys.stderr.flush()


torch.set_num_threads(1)
base,new,fixture,work=map(Path,sys.argv[1:]);work.mkdir(exist_ok=False);ctx=mp.get_context('fork')
for arm,recipe in zip('AB',(base,new)):
    out=work/arm;out.mkdir();ps=[]
    with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    try:
        for r in range(8):
            p=ctx.Process(target=rank,args=(r,port,recipe,fixture,out));p.start();ps.append(p)
        for p in ps:p.join(240);assert p.exitcode==0,(arm,p.pid,p.exitcode)
    finally:
        for p in ps:
            if p.is_alive():p.kill();p.join()
import torch
u,v=[torch.load(work/k/'model.pt',map_location='cpu',weights_only=True) for k in 'AB'];assert u.keys()==v.keys() and all(torch.equal(u[k],v[k]) for k in u)
logs=[re.findall(r'loss=([^ ]+) args_nll=([^ ]+)',(work/k/'rank0.log').read_text()) for k in 'AB'];assert logs[0]==logs[1] and len(logs[0])==3
assert (work/'A/custom_tok.json').read_bytes()==(work/'B/custom_tok.json').read_bytes(); summary=[json.loads((work/k/'config.json').read_text())['train_summary'] for k in 'AB']; assert all(s['total_tokens']==6144 and s['steps']==3 for s in summary); print(json.dumps(dict(exits=[0]*16,steps=3,tokens=6144,tensors=len(u),loss_args=logs[0],codec_identical=True)))
