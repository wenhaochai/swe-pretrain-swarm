"""Repeat the registered 0.90 versus 1.00 test with two fresh seed pairs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from evaluate import AsyncMetadataScanner, build, run, select
from summarize import summarize


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report',required=True,type=Path)
    args = p.parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES='',NANOTB_TRITON_CPU='0',NANOTB_CPU_BF16_TEST='0',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',RAYON_NUM_THREADS='2',NANOTB_ROOT='/task',NANOTB_TRAIN_SECONDS='900',HF_HUB_OFFLINE='1')
    import torch
    torch.set_num_threads(2)
    src=Path('/data'); offsets=np.load(src/'train/offsets.npy',allow_pickle=False)
    meta,_,err=AsyncMetadataScanner(str(src/'train'),len(offsets),180).join(); assert err is None
    seeds=(73,101,137,173)
    plans={s:select(offsets,meta,s) for s in seeds}
    docs={s:set(ids[confirm].tolist()) for s,(ids,_,confirm,_) in plans.items()}
    repos={s:{meta[1][i] for i in v} for s,v in docs.items()}
    rows=[]
    for seed in seeds[2:]:
        ids,fit,confirm,desc=plans[seed]
        with tempfile.TemporaryDirectory(dir='/tmp',prefix='sr45-rate-rep-') as td:
            w=Path(td); data=w/'data'; build(src,data,offsets,meta,ids)
            with ThreadPoolExecutor(max_workers=2) as pool:
                x,y=pool.map(lambda arm:run(arm,seed,data,w/arm,fit,confirm),('temp-range','rate-transfer'))
            summary=summarize(x,y)
            overlap=lambda sets:{str(s):len(sets[s]&sets[seed]) for s in seeds if s!=seed}
            row=dict(seed=seed,summary=summary,confirmation_repo_overlap=overlap(repos),confirmation_doc_overlap=overlap(docs),split=desc['group_disjoint'],control=x,treatment=y)
            rows.append(row); print(seed,summary,flush=True)
    with args.report.open('x') as f: json.dump(rows,f,indent=2,allow_nan=False); f.write('\n')


if __name__=='__main__': main()
