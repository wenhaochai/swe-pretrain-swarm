"""Test the rate contrast at 4x model width on the identical seed-137 targets."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import sys
import tempfile

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from evaluate import AsyncMetadataScanner, build, run, select
from summarize import summarize


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--report',required=True,type=Path); args=ap.parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES='',NANOTB_TRITON_CPU='0',NANOTB_CPU_BF16_TEST='0',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',RAYON_NUM_THREADS='2',NANOTB_ROOT='/task',NANOTB_TRAIN_SECONDS='900',HF_HUB_OFFLINE='1')
    import torch
    torch.set_num_threads(2); seed=137
    narrow=next(row for row in json.loads((HERE/'replication.json').read_text()) if row['seed']==seed)
    src=Path('/data'); offsets=np.load(src/'train/offsets.npy',allow_pickle=False)
    meta,_,err=AsyncMetadataScanner(str(src/'train'),len(offsets),180).join(); assert err is None
    ids,fit,confirm,_=select(offsets,meta,seed)
    with tempfile.TemporaryDirectory(dir='/tmp',prefix='sr45-rate-wide-') as td:
        w=Path(td); data=w/'data'; build(src,data,offsets,meta,ids)
        def one(arm):
            v=run(arm,seed,data,w/arm,fit,confirm,extra_flags=('--hidden','256','--mlp_dim','512'))
            log=(w/arm/'train.log').read_text(); shape=re.search(r'L=2 D=256 mlp=512 params=[\d.]+M\(\+mtp=[\d.]+M\)',log)
            assert shape; return v,shape.group(0)
        with ThreadPoolExecutor(max_workers=2) as pool:
            (x,shape),(y,shape2)=pool.map(one,('temp-range','rate-transfer'))
    assert shape==shape2
    # summarize checks that tokenizers, session IDs, target counts, and byte partitions match.
    for arm,new in (('control',x),('treatment',y)): summarize(narrow[arm],new)
    wide=summarize(x,y); result=dict(seed=seed,shape=shape,narrow=narrow['summary'],wide=wide,control=x,treatment=y)
    with args.report.open('x') as f: json.dump(result,f,indent=2,allow_nan=False); f.write('\n')
    print(shape,wide,flush=True)


if __name__=='__main__': main()
