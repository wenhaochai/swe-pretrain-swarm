"""Replicate first-block parallel vs serial on the 19/31 diagnostic panel."""
import argparse
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys

import torch
sys.path.append('/task')
from nanotb import score


def read(path):
    return json.loads(path.read_text())


def run(serial, parallel, baseline, full, fixture, out, upper_ref=None, stage_models=False):
    if stage_models:
        # Use the native-context control trainer, changing only the model source.
        staged = []
        for label,src in [('serial',serial),('parallel',parallel)]:
            dest = out/(label+'-code')
            dest.mkdir()
            for name in ('codec.py','data.py','train.py'):
                shutil.copyfile(baseline/'code'/name,dest/name)
            shutil.copyfile(src/'model.py',dest/'model.py')
            staged.append(dest)
        serial,parallel = staged
    for name in ('codec.py','data.py','train.py'):
        assert len({(p/name).read_bytes() for p in (serial,parallel,baseline/'code',full/'code')})==1
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    torch.set_num_threads(1)
    for seed in (19,31):
        ref = baseline/f'{seed}-1'
        scores = {}
        for label,dir_ in [('baseline',ref),('full',full/ref.name)]:
            r = read(dir_/'score.json')
            assert r['bytes_args']==26233
            scores[label] = r['bits_args']/r['bytes_args']
        arms = [('serial',serial),('parallel',parallel)]
        if upper_ref is not None:
            ref = upper_ref/f'{seed}-parallel'
            prev = read(ref/'score.json')
            assert prev['bytes_args']==26233 and prev['sessions']==4
            scores['parent'] = prev['bits_args']/prev['bytes_args']
            arms = [('combined',parallel)]
        for label,code in (arms if seed==19 else reversed(arms)):
            ck = out/f'{seed}-{label}'
            subprocess.run([sys.executable,'-IB',str(code/'train.py'),'--smoke','--steps','320','--seed',str(seed),'--data',str(fixture/'input'),'--out',str(ck)],env=env,check=True)
            for f in ('config.json','tokenizer.json'):
                assert (ck/f).read_bytes()==(ref/f).read_bytes()
            a,b = [read(d/'train_stats.json') for d in (ck,ref)]
            assert all(a[k]==b[k] for k in ('seed','steps','parameters','swa_steps','input_tokens'))
            assert a['steps']==320 and a['input_tokens']==81920
            r = score.worker(str(code),str(ck),str(fixture/'held.jsonl'),0,1,str(ck/'score.json'),device=torch.device('cpu'))
            assert r['bytes_args']==26233 and r['sessions']==4 and r['causal']['ok'] and not r['roundtrip_failures'] and not r['offset_failures']
            scores[label] = r['bits_args']/r['bytes_args']
        if upper_ref is not None:
            print(json.dumps(dict(seed=seed,**scores,vs_parent=scores['combined']-scores['parent'])),flush=True)
            continue
        print(json.dumps(dict(seed=seed,**scores,vs_serial=scores['parallel']-scores['serial'],vs_full=scores['parallel']-scores['full'])),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('serial','parallel','baseline','full','fixture','out'):
        p.add_argument(k,type=Path)
    p.add_argument('--upper-ref',type=Path,help='previous parallel fits; parallel argument now supplies the combined model code')
    p.add_argument('--stage-models',action='store_true',help='pair model sources with the native-context baseline trainer')
    run(**vars(p.parse_args()))
