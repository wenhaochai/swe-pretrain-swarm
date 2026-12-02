"""Paired CPU trainer smoke. Temporary TRAIN fixture, outputs and fitted tokenizers are not payloads."""
import argparse
import gzip
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

p=argparse.ArgumentParser();p.add_argument('work',type=Path);a=p.parse_args();a.work.mkdir(exist_ok=False)
here=Path(__file__).resolve().parent
source=Path('/data/train');data=a.work/'input'; tr=data/'train';tr.mkdir(parents=True)
(data/'tokenizer.json').symlink_to('/data/tokenizer/tokenizer.json')
off=np.load(source/'offsets.npy',allow_pickle=False)[:32];np.save(tr/'offsets.npy',off)
np.memmap(source/'tokens.bin',dtype='uint32',mode='r')[:off[-1,1]].tofile(tr/'tokens.bin')
with gzip.open(source/'sessions.jsonl.gz','rb') as fi,gzip.open(tr/'sessions.jsonl.gz','wb') as fo:
    for _ in off:fo.write(next(fi))
    held=json.loads(next(fi))['text']
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',RAYON_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false')
torch.set_num_threads(1);stats={};weights={};toks={}
for label,r in [('ordinary',here.parents[1]/'sr-12/exp04-a15m-qwen3-winner'),('quarter',here/'recipe')]:
    out=a.work/label
    cmd=[sys.executable,'-IB',str(r/'train.py'),'--data',str(data),'--out',str(out),'--seed','0','--max_steps','8','--seq_len','512','--batch','2','--hidden','64','--inter','160','--layers','6','--heads','4','--kv_heads','2','--head_dim','16','--sliding_window_size','64','--target_vocab','1024','--tok_fit_docs','16','--tok_fit_max_mb','4','--tok_fit_slice_toks','512','--dir_pmi_rank','16','--dir_pmi_pairs','32768','--val_docs','1','--mtp_cap','64','--compile','0','--smem_ce','0','--log_every','1']
    print('starting '+label,flush=True)
    with (a.work/(label+'.log')).open('x') as f:subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    cfg=json.loads((out/'config.json').read_text());s=cfg['train_summary'];assert s['steps']==8 and [z['T'] for z in s['stages']]==[256,512]
    weights[label]=torch.load(out/'model.pt',map_location='cpu',weights_only=True)
    toks[label]=(out/'custom_tok.json').read_bytes();stats[label]=dict(steps=s['steps'],tokens=s['total_tokens'],stage_steps=[z['steps'] for z in s['stages']],swa=s['swa'])
assert toks['ordinary']==toks['quarter']
sys.path.insert(0,str(here/'recipe'));import model
m=model.load(str(a.work/'quarter'),'cpu');ids=m.tokenize(held);assert m.detokenize(ids)==held
x=torch.tensor(ids[:512])[None];z=m.logits(x);x2=x.clone();x2[:,337:]=7;assert torch.isfinite(z).all() and torch.equal(m.logits(x2)[:,:337],z[:,:337]) and torch.equal(m.logits(x),z)
names=[k for k in weights['ordinary'] if k.endswith('.o_proj.weight')];assert len(names)==6
ratios=[float(weights['quarter'][k].float().norm()/weights['ordinary'][k].float().norm()) for k in names]
assert max(abs(v-.25) for v in ratios)<.001
print(json.dumps(dict(arms=stats,final_O_frobenius_ratios=ratios),indent=2))
