"""Matched group-disjoint initialization screen (#e40c35a). Run with python -I -B."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(HERE.parent/'sr-45-temp-range'),str(ROOT/'sr-45/temp-range'),'/task']
from group_fixture import AsyncMetadataScanner, build, select
from preflight import FLAGS, variant
from copy_strata import partition


def run(arm,seed,data,w,fit,confirm,*,extra_flags=()):
    code=ROOT/'sr-45'/arm; out=w/'out'; w.mkdir()
    flags=list(FLAGS); flags[flags.index('--seed')+1]=str(seed)
    with (w/'train.log').open('x') as log:
        cmd=[sys.executable,'-I','-B',str(code/'train.py'),'--data',str(data),'--out',str(out),*flags,*extra_flags,'--max_steps','512']
        p=subprocess.run(cmd,cwd=w,env=dict(os.environ,TMPDIR=str(w)),stdout=log,stderr=subprocess.STDOUT,timeout=600)
    if p.returncode: raise RuntimeError((w/'train.log').read_text()[-2500:])
    import torch
    from nanotb import score
    cfg=json.loads((out/'config.json').read_text());s=cfg['train_summary'];tc=s['temperature_calibration']
    assert s['steps']==512 and s['total_tokens']==131072 and tc['fit']['source_ids']==fit and tc['confirmation']['source_ids']==confirm
    # Both score implementations are identical after load; initialization is overwritten by the checkpoint.
    m=score.load_model(str(ROOT/'sr-45/temp-range'),str(variant(out,w,'raw',cfg,None,False)),torch.device('cpu'));assert m.pointer is not None
    return score_docs(m,data,out,confirm)


def score_docs(m,data,out,confirm):
    from train import SourceDecoder
    from nanotb import bpb,score
    from nanotb.appl import decode_offsets
    dec=SourceDecoder(str(data/'tokenizer.json'));off=np.load(data/'train/offsets.npy',allow_pickle=False);src=np.memmap(data/'train/tokens.bin',mode='r',dtype=np.uint32); rows=[]
    for i in confirm:
        text=dec.decode_body(src,*map(int,off[i]))[0]; ids=list(m.tokenize(text)); o=decode_offsets(m,ids,text);assert o is not None
        spans=score.tool_args_spans(text,score.tool_call_spans(text,score.assistant_spans(text)));mask=score.model_output_mask(text,o,spans);flags,by,_=partition(text,o,spans,mask)
        bits=bpb.token_bits(m,ids,'cpu',max_window=256);assert np.isfinite(bits[mask]).all(); rows.append(dict(source_id=i,targets=int(mask.sum()),bytes=by.tolist(),bits=[float(bits[mask & (flags==c)].sum()) for c in (0,1)]))
    return dict(rows=rows,tokenizer_sha=hashlib.sha256((out/'custom_tok.json').read_bytes()).hexdigest())


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--report',type=Path,required=True);a=p.parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES='',NANOTB_TRITON_CPU='0',NANOTB_CPU_BF16_TEST='0',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',RAYON_NUM_THREADS='2',NANOTB_ROOT='/task',NANOTB_TRAIN_SECONDS='900',HF_HUB_OFFLINE='1')
    import torch
    torch.set_num_threads(2);src=Path('/data'); off=np.load(src/'train/offsets.npy',allow_pickle=False);meta,_,err=AsyncMetadataScanner(str(src/'train'),len(off),180).join();assert err is None
    reports=[]
    with tempfile.TemporaryDirectory(dir='/tmp',prefix='sr45-head-phase-') as tmp:
        for seed in (73,101):
            w=Path(tmp)/str(seed); data=w/'data';ids,fit,confirm,_=select(off,meta,seed);build(src,data,off,meta,ids)
            with ThreadPoolExecutor(max_workers=2) as pool:
                x,y=pool.map(lambda arm:run(arm,seed,data,w/arm,fit,confirm),('temp-range','head-phase'))
            sig=lambda v:[(r['source_id'],r['targets'],r['bytes']) for r in v['rows']];assert sig(x)==sig(y) and x['tokenizer_sha']==y['tokenizer_sha']
            b=np.sum([r['bytes'] for r in x['rows']],0); sums=lambda v:np.sum([r['bits'] for r in v['rows']],0); d=sums(y)-sums(x)
            result=dict(seed=seed,bytes=b.tolist(),delta_by_stratum=(d/b).tolist(),pooled_delta=float(d.sum()/b.sum()),control=x,treatment=y);reports.append(result);print(seed,b,d/b,result['pooled_delta'],flush=True)
    with a.report.open('x') as f:json.dump(reports,f,indent=2,allow_nan=False);f.write('\n')


if __name__=='__main__': main()
