"""Nonempty EMA decision: build a local train-only diagnostic, then replay both trainers."""
import gzip
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

import numpy as np
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
root = Path(sys.argv[1]).resolve(); root.mkdir()
recipe_path='sr-53/macro-static-trunk/recipe'
arch=HERE.parents[1]/recipe_path; parent=root/'parent-source'; parent.mkdir()
ref='b16c18d1:'+recipe_path
names=subprocess.check_output(['git','-C',str(HERE),'ls-tree','--full-tree','--name-only',ref],text=True).splitlines()
assert len(names)==6 and all('/' not in n and n.endswith('.py') for n in names)
for name in names: (parent/name).write_bytes(subprocess.check_output(['git','-C',str(HERE),'show',ref+'/'+name]))
fixture = root/'fixture'; split = fixture/'train'; split.mkdir(parents=True)
(fixture/'tokenizer.json').symlink_to('/data/tokenizer/tokenizer.json')
tok = Tokenizer.from_file(str(fixture/'tokenizer.json')); edges=[]; end=0
with gzip.open('/data/train/sessions.jsonl.gz','rt') as src, gzip.open(split/'sessions.jsonl.gz','wt') as meta, (split/'tokens.bin').open('wb') as fp:
    for line in src:
        rec=json.loads(line); text=rec['text']; i=text.find('<tool_call>'); a=text.rfind('<|start_header_id|>assistant',0,i)
        if a<0 or i<0 or i-a>3000: continue
        part=text[a:a+8000]; ids=tok.encode(part,add_special_tokens=False).ids
        if len(ids)<600: continue
        np.array(ids,np.uint32).tofile(fp); edges.append((end,end+len(ids)));end+=len(ids)
        rec['text']=part; meta.write(json.dumps(rec)+'\n')
        if len(edges)==104: break
assert len(edges)==104; np.save(split/'offsets.npy',np.array(edges,np.int64))
flags='--seed 5397 --max_steps 6 --batch 2 --seq_len 512 --hidden 64 --layers 2 --mlp_dim 128 --heads 2 --kv_heads 2 --head_dim 32 --target_vocab 1024 --tok_fit_docs 12 --tok_fit_slice_toks 256 --tok_fit_max_mb 4 --compile 0 --ce_chunk 256 --log_every 1 --ema_enable 1 --ema_start 0 --ctx_warmup 2 --orphan_prefix 64'.split()
env=dict(os.environ, MKL_NUM_THREADS='1', NANOTB_MODE='speedrun', CUDA_VISIBLE_DEVICES='', TMPDIR='/tmp', OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',RAYON_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',GLOO_SOCKET_IFNAME='lo')
env.pop('NANOTB_TRAIN_SECONDS',None)
for name, recipe, extra in [('parent',parent,[]),('static',arch,[])]:
    trace=root/(name+'-trace'); trace.mkdir()
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0)); port=str(sock.getsockname()[1])
    with (root/f'{name}.log').open('w') as log:
        subprocess.run([sys.executable,'-IB','-m','torch.distributed.run','--nproc-per-node=2','--rdzv-backend=static','--master-addr=127.0.0.1',f'--master-port={port}',str(HERE/'probe.py'),str(recipe),str(trace),'--data',str(fixture),'--out',str(root/name),*flags,*extra],env=env,stdout=log,stderr=subprocess.STDOUT,timeout=600,check=True)
    summary=json.loads((root/name/'config.json').read_text())['train_summary']; ema=summary['ema']; assert summary['selection']['n_val_eval']>0 and ema['val_bytes']>0 and ema['raw_bpb']!=ema['ema_bpb']; print(name,ema,flush=True)
import re
import hashlib
import torch
outs = [root/n for n in ('parent','static')]
configs = [json.loads((o/'config.json').read_text()) for o in outs]
x,y = [c['train_summary'] for c in configs]
assert configs[0]['model']==configs[1]['model']
for key in ('steps','total_tokens','probe_counts','conj_stats'):
    assert x[key]==y[key], key
assert x['steps']==6 and [s['steps'] for s in x['stages']]==[s['steps'] for s in y['stages']]==[2,3,1]
for key in x['ema'].keys()-{'eval_s'}: assert x['ema'][key]==y['ema'][key],key
assert x['selection']['n_val_eval']==y['selection']['n_val_eval']>0
logs = [re.findall(r'^step=\s*(\d+).*? loss=([0-9.]+) args_nll=([0-9.]+)',(root/(o.name+'.log')).read_text(),re.M) for o in outs]
assert logs[0]==logs[1] and [int(r[0]) for r in logs[0]]==list(range(1,7)),logs
z = [(o/'custom_tok.json').read_bytes() for o in outs]; assert z[0]==z[1]
a_state,b_state = [torch.load(o/'model.pt',map_location='cpu',weights_only=True) for o in outs]
assert a_state.keys()==b_state.keys()
for k,v in a_state.items():
    other=b_state[k]; assert (v.shape,v.dtype)==(other.shape,other.dtype)
    assert torch.equal(v.contiguous().reshape(-1).view(torch.uint8),other.contiguous().reshape(-1).view(torch.uint8)),k
traces={arm:[json.loads((root/(arm+'-trace')/f'rank{i}.json').read_text()) for i in (0,1)] for arm in ('parent','static')}
for rank in (0,1):
    before=traces['parent'][rank]; after=traces['static'][rank]
    assert len(before)==len(after)>0
    for a,b in zip(before,after):
        assert a['ema']==b['ema'] and a['result']==[1024] and b['result'] is None
        assert a['gathers'][:-1]==b['gathers'] and a['gathers'][-1]==[[512],[1024]]
print(json.dumps(dict(traces=traces,tensors=len(a_state),tokenizer_sha256=hashlib.sha256(z[0]).hexdigest(),
    steps=x['steps'],stages=[s['steps'] for s in x['stages']],logged=logs[0],tokens=x['total_tokens'],
    n_val_eval=x['selection']['n_val_eval'],ema={k:v for k,v in x['ema'].items() if k!='eval_s'})),flush=True)
