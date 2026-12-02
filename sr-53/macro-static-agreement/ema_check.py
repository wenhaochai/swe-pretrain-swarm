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

parent, arch, archive, root = map(lambda s: Path(s).resolve(),sys.argv[1:]); root.mkdir()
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
env=dict(os.environ, CUDA_VISIBLE_DEVICES='', TMPDIR='/tmp', OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',RAYON_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',GLOO_SOCKET_IFNAME='lo')
for name, recipe, extra in [('parent',parent,['--ptr_enable','0','--dyn_eval','0']),('static',arch,[])]:
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0)); port=str(sock.getsockname()[1])
    with (root/f'{name}.log').open('w') as log:
        subprocess.run([sys.executable,'-IB','-m','torch.distributed.run','--nproc-per-node=2','--rdzv-backend=static','--master-addr=127.0.0.1',f'--master-port={port}',str(recipe/'train.py'),'--data',str(fixture),'--out',str(root/name),*flags,*extra],env=env,stdout=log,stderr=subprocess.STDOUT,timeout=240,check=True)
    summary=json.loads((root/name/'config.json').read_text())['train_summary']; ema=summary['ema']; assert summary['selection']['n_val_eval']>0 and ema['val_bytes']>0 and ema['raw_bpb']!=ema['ema_bpb']; print(name,ema,flush=True)
subprocess.run([sys.executable,'-IB',str(Path(__file__).resolve().parents[1]/'macro-static-trunk/check.py'),str(parent),str(arch),str(root/'parent'),str(root/'static'),str(archive)],env=env,check=True)
