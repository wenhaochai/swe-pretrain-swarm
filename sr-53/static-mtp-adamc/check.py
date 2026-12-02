"""Train-only matched MTP optimizer screen. All fitted artifacts stay in fresh scratch."""
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np


def eligible(row):
    return hashlib.sha1(row['repo_key'].encode()).hexdigest().endswith('0')


def fixture(src,work):
    split=work/'data/train'; split.mkdir(parents=True); (work/'data/tokenizer.json').symlink_to((src/'tokenizer.json').resolve())
    with gzip.open(src/'train/sessions.jsonl.gz','rt') as f: rows=[json.loads(line) for line in f]
    offs=np.load(src/'train/offsets.npy'); toks=np.memmap(src/'train/tokens.bin',dtype=np.uint32,mode='r'); assert len(rows)==len(offs)
    train=[i for i,r in enumerate(rows) if eligible(r)]; used={rows[i]['repo_key'] for i in train}; held=[]
    for i,r in enumerate(rows):
        if r['repo_key'] and r['repo_key'] not in used:
            held.append(i);used.add(r['repo_key'])
            if len(held)==16:break
    assert train and len(held)==16
    pos=0; bounds=[]
    with gzip.open(split/'sessions.jsonl.gz','wt') as f,(split/'tokens.bin').open('wb') as b:
        for i in train:
            lo,hi=offs[i]; b.write(toks[lo:hi].tobytes());f.write(json.dumps(rows[i])+'\n');bounds.append((pos,pos+int(hi-lo)));pos=bounds[-1][1]
    np.save(split/'offsets.npy',np.array(bounds,dtype=np.int64))
    with gzip.open(work/'held.jsonl.gz','wt') as f:
        for i in held:f.write(json.dumps(rows[i])+'\n')
    return dict(fit_sessions=len(train),source_positions=pos,held_repos=len(held))


if sys.argv[1]=='one':
    recipe,work,out=map(Path,sys.argv[2:5]);seed=int(sys.argv[5]);arm=sys.argv[6];out.mkdir()
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4]);sys.path.insert(0,str(recipe));import train
    import torch
    from nanotb.score import worker
    torch.set_num_threads(1); calls=[];orig=torch.optim.AdamW.step
    def record(opt,*a,**kw):
        if opt.defaults['weight_decay']==.01:
            lr=opt.param_groups[0]['lr'];wd=opt.param_groups[0]['weight_decay'];peak=.003*math.sqrt(512/64)
            assert math.isclose(wd,.01*(lr/peak if arm=='B' else 1.),rel_tol=1e-12)
            calls.append((lr,wd))
        return orig(opt,*a,**kw)
    torch.optim.AdamW.step=record
    sys.argv=['train.py','--data',str(work/'data'),'--out',str(out),'--seed',str(seed),*'--max_steps 64 --seq_len 256 --batch 2 --hidden 64 --layers 2 --mlp_dim 128 --heads 2 --kv_heads 2 --head_dim 32 --target_vocab 1024 --tok_fit_docs 12 --tok_fit_slice_toks 256 --tok_fit_max_mb 4 --compile 0 --ce_chunk 256 --log_every 1 --ema_enable 0 --warmup_steps 8'.split()];train.main();assert len(calls)==45
    r=worker(str(recipe),str(out),str(work/'held.jsonl.gz'),0,1,None,device=torch.device('cpu'),max_window=256,stateless=True);assert r['causal']['ok'] and r['stateless']['ok'] and not r['offset_failures'] and not r['roundtrip_failures'] and r['bytes_args']>0
    s=json.loads((out/'config.json').read_text())['train_summary'];assert s['steps']==64 and s['total_tokens']==32768
    (out/'metric.json').write_text(json.dumps(dict(bpb=r['bits_args']/r['bytes_args'],bits_args=r['bits_args'],bytes_args=r['bytes_args'],active_steps=len(calls),decay_product=math.prod(1-lr*wd for lr,wd in calls),tokens=s['total_tokens'],schedule=calls)))
else:
    a,b,src,work=map(Path,sys.argv[1:])
    if not work.exists():
        work.mkdir(exist_ok=False); meta=fixture(src,work); (work/'fixture.json').write_text(json.dumps(meta))
    else:
        offs=np.load(work/'data/train/offsets.npy')
        with gzip.open(work/'held.jsonl.gz','rt') as f: n_held=sum(1 for _ in f)
        meta=dict(fit_sessions=int(len(offs)),source_positions=int(offs[-1,1]),held_repos=n_held)
    result={'fixture':meta,'pairs':{}}
    for seed,order in [(5397,'ABA2'),(5398,'BA')]:
        rows={}
        for arm in (['A','B','A2'] if seed==5397 else ['B','A']):
            out=work/f'{seed}-{arm}'; log=work/f'{seed}-{arm}.log'
            if not (out/'metric.json').exists():
                if out.exists(): shutil.rmtree(out)
                with log.open('w') as f:subprocess.run([sys.executable,'-IB',__file__,'one',b if arm=='B' else a,work,out,str(seed),arm],check=True,stderr=subprocess.STDOUT,stdout=f)
            rows[arm]=json.loads((out/'metric.json').read_text()); print(seed,arm,rows[arm]['bpb'],flush=True)
        assert len({(work/f'{seed}-{arm}'/'custom_tok.json').read_bytes() for arm in rows})==1
        assert rows['A']['bytes_args']==rows['B']['bytes_args'] and [x[0] for x in rows['A']['schedule']]==[x[0] for x in rows['B']['schedule']];result['pairs'][str(seed)]=rows
    (work/'results.json').write_text(json.dumps(result,indent=2)+'\n')
