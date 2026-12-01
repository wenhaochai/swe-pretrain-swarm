"""Separate the effect of the training rotary rule from the effect of the scoring rule."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from transfer import HALF,load,fixture,fit,evaluate


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--control',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args();torch.set_num_threads(2)
    assert hashlib.sha256((a.control/'model.py').read_bytes()).hexdigest()=='1cbcd985b06e8bfedab3af3bfdb36f915e1a99461a0936251615bca320fbffca'
    mods=[load('control',a.control/'model.py'),load('treatment',HALF/'model.py')];windows=load('gpu_data',HALF/'data.py').Windows;prior=json.loads((HERE/'transfer.json').read_text());out=[]
    for seed in (409,571):
        tok,conf,sizes,batches,full,half=fixture(seed,*mods,windows);total=sizes.sum();ff,hh=[fit(m,batches,tok,conf)[128] for m in (full,half)]
        ref=next(r for r in prior if r['seed']==seed and r['step']==128);assert ff.sum()/total==ref['full'] and hh.sum()/total==ref['half']
        # Buffers are nonpersistent, so exchanging parameter dictionaries changes only weights.
        assert set(dict(full.named_buffers()))=={'cos','sin'} and not {'cos','sin'}.intersection(full.state_dict());sf={k:v.clone() for k,v in full.state_dict().items()};full.load_state_dict(half.state_dict());half.load_state_dict(sf)
        fh=evaluate(half,tok,conf);hf=evaluate(full,tok,conf);ix=np.random.default_rng(317).integers(16,size=(10000,16))
        def stats(v):return dict(delta=v.sum()/total,improved=int((v<0).sum()),interval=np.quantile(v[ix].sum(1)/sizes[ix].sum(1),[.025,.975]).tolist())
        rec=dict(seed=seed,bytes=int(total),full_full=ff.sum()/total,full_half=fh.sum()/total,half_full=hf.sum()/total,half_half=hh.sum()/total,score_swap_on_full=stats(fh-ff),reverse_swap_on_half=stats(hf-hh),interaction=stats((hh-hf)-(fh-ff)),retention=float((fh-ff).sum()/(hh-ff).sum()) if ref['delta']<0 else None);out.append(rec);print(rec,flush=True)
    with a.report.open('x') as f:json.dump(out,f,indent=2,allow_nan=False);f.write('\n')


if __name__=='__main__':main()
