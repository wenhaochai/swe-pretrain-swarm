"""Does the matched rate contrast survive the native, fit-selected temperature?"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from evaluate import AsyncMetadataScanner, build, run, select
from pair import ROOT, score_docs
from summarize import summarize


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--report',required=True,type=Path); args=ap.parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES='',NANOTB_TRITON_CPU='0',NANOTB_CPU_BF16_TEST='0',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',RAYON_NUM_THREADS='2',NANOTB_ROOT='/task',NANOTB_TRAIN_SECONDS='900',HF_HUB_OFFLINE='1')
    import torch
    from nanotb import score
    torch.set_num_threads(2); seed=137; baseline=json.loads((HERE/'width.json').read_text())
    src=Path('/data'); offsets=np.load(src/'train/offsets.npy',allow_pickle=False)
    meta,_,err=AsyncMetadataScanner(str(src/'train'),len(offsets),180).join(); assert err is None
    ids,fit,confirm,_=select(offsets,meta,seed)
    with tempfile.TemporaryDirectory(dir='/tmp',prefix='sr45-rate-cal-') as td:
        w=Path(td); data=w/'data'; build(src,data,offsets,meta,ids)
        def one(arm):
            control='control' if arm=='temp-range' else 'treatment'
            raw=run(arm,seed,data,w/arm,fit,confirm,extra_flags=('--hidden','256','--mlp_dim','512'))
            ref=baseline[control]; summarize(ref,raw)
            diff=np.array([r['bits'] for r in raw['rows']])-np.array([r['bits'] for r in ref['rows']]); err=float(np.abs(diff).max())
            assert err < 1e-3, (arm,err)
            out=w/arm/'out'; cfg=json.loads((out/'config.json').read_text()); fit_report=cfg['train_summary']['temperature_calibration']; temp=cfg['dyn_eval']['temperature']
            model=score.load_model(str(ROOT/'sr-45'/arm),str(out),torch.device('cpu')); assert model.pointer is not None and model.dyn_cfg['temperature']==temp
            native=score_docs(model,data,out,confirm)
            return dict(selected=fit_report['selected'],temp=temp,repeat_max_abs_bits=err,native=native,calibration_delta=summarize(raw,native))
        with ThreadPoolExecutor(max_workers=2) as pool: x,y=pool.map(one,('temp-range','rate-transfer'))
    res=dict(seed=seed,raw_rate_delta=baseline['wide'],native_rate_delta=summarize(x['native'],y['native']),control=x,treatment=y)
    with args.report.open('x') as f: json.dump(res,f,indent=2,allow_nan=False); f.write('\n')
    print(x['selected'],y['selected'],res['native_rate_delta'],flush=True)


if __name__=='__main__': main()
