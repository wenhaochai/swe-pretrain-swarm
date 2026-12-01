"""Redistribute the third-horizon coefficient to the second horizon on the frozen group-disjoint control fixture."""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'sr-45-head-phase'))
from pair import AsyncMetadataScanner, build, run, select


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--report',required=True,type=Path); a=ap.parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES='',NANOTB_TRITON_CPU='0',NANOTB_CPU_BF16_TEST='0',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',RAYON_NUM_THREADS='2',NANOTB_ROOT='/task',NANOTB_TRAIN_SECONDS='900',HF_HUB_OFFLINE='1')
    import torch
    torch.set_num_threads(2); src=Path('/data'); off=np.load(src/'train/offsets.npy',allow_pickle=False);meta,_,err=AsyncMetadataScanner(str(src/'train'),len(off),180).join();assert err is None
    controls=json.loads((HERE.parent/'sr-45-head-phase/results.json').read_text())
    with tempfile.TemporaryDirectory(dir='/tmp',prefix='sr45-mtp3-') as td:
        def one(rec):
            seed=rec['seed']; w=Path(td)/str(seed);data=w/'data'; ids,fit,confirm,_=select(off,meta,seed);build(src,data,off,meta,ids)
            x=rec['control']; y=run('horizon-mass',seed,data,w/'treatment',fit,confirm)
            sig=lambda v:[(r['source_id'],r['targets'],r['bytes']) for r in v['rows']];assert sig(x)==sig(y) and x['tokenizer_sha']==y['tokenizer_sha']
            sums=lambda v:np.sum([r['bits'] for r in v['rows']],0);b=np.sum([r['bytes'] for r in y['rows']],0);d=sums(y)-sums(x)
            return dict(seed=seed,bytes=b.tolist(),delta_by_stratum=(d/b).tolist(),pooled_delta=float(d.sum()/b.sum()),treatment=y)
        with ThreadPoolExecutor(max_workers=2) as pool: results=list(pool.map(one,controls))
    with a.report.open('x') as f:json.dump(results,f,indent=2,allow_nan=False);f.write('\n')
    for r in results:print({k:v for k,v in r.items() if k!='treatment'})


if __name__=='__main__':main()
