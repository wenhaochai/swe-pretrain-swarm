"""Repository-disjoint TRAIN-only fixture; emits aggregate diagnostics, never a submission."""
import argparse
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

HERE=Path(__file__).resolve().parent
CODE=HERE.parents[1]/'sr-45/temp-range'
sys.path[:0]=[str(HERE),str(CODE),'/task']
from temp_fit import reserve_ids
from train import AsyncMetadataScanner
from preflight import FLAGS, test_reload


def describe(ids, meta, fit, confirm):
    train=sorted(set(range(len(ids)))-set(fit)-set(confirm)); out={}
    for name,keys in zip(('repo','instance'),meta[1:]):
        k=lambda positions:[keys[ids[i]] for i in positions]
        tr,ft,cf=map(k,(train,fit,confirm)); a,b,c=({x for x in v if x} for v in (tr,ft,cf))
        out[name]=dict(unique_train=len(a),unique_fit=len(b),unique_confirm=len(c),
                       fit_seen_in_train=sum(x in a for x in ft),confirm_seen_in_train=sum(x in a for x in cf),
                       confirm_seen_in_fit=sum(x in b for x in cf),unknown=sum(not x for x in tr+ft+cf))
    return out


def select(offsets,meta,seed):
    lengths=offsets[:,1]-offsets[:,0]; valid=np.flatnonzero((lengths>=1024)&(lengths<=16384))
    ordered=valid[np.argsort(lengths[valid],kind='stable')]; fit,confirm=reserve_ids(256,seed,16,16)
    base=describe(ordered[:256],meta,fit,confirm); repos=meta[1]
    pool=[i for i in ordered[:1024] if repos[i]]; groups={}
    for i in pool: groups.setdefault(repos[i],[]).append(i)
    rng=np.random.default_rng((1771,seed)); held=rng.choice(sorted(groups),32,replace=False).tolist()
    reserved=[rng.choice(groups[r]) for r in held]; forbidden=set(held)
    train=[i for i in pool if repos[i] not in forbidden][:224]; assert len(train)==224
    ids=np.full(256,-1,dtype=int); ids[fit+confirm]=reserved; ids[ids<0]=train; assert len(set(ids))==256
    out=describe(ids,meta,fit,confirm); r=out['repo']; assert (r['unique_fit'],r['unique_confirm'])==(16,16)
    assert not any(r[k] for k in ('fit_seen_in_train','confirm_seen_in_train','confirm_seen_in_fit','unknown'))
    return ids,fit,confirm,dict(original=base,group_disjoint=out)


def build(src,dst,offsets,meta,ids):
    (dst/'train').mkdir(parents=True); (dst/'tokenizer.json').symlink_to((src/'tokenizer/tokenizer.json').resolve(strict=True))
    toks=np.memmap(src/'train/tokens.bin',mode='r',dtype=np.uint32); ix=[]; pos=0
    with (dst/'train/tokens.bin').open('xb') as f,gzip.open(dst/'train/sessions.jsonl.gz','xt') as g:
        for i in ids:
            lo,hi=map(int,offsets[i]); toks[lo:hi].tofile(f); ix.append((pos,pos+hi-lo));pos+=hi-lo
            rv,r,k=meta[0][i],meta[1][i],meta[2][i];print(json.dumps(dict(repo_key=r,instance_id=k,resolved=None if rv<0 else int(rv))),file=g)
    np.save(dst/'train/offsets.npy',np.asarray(ix,np.int64))
    reread,_,err=AsyncMetadataScanner(str(dst/'train'),len(ids),30).join();assert err is None
    assert np.array_equal(reread[0],meta[0][ids]); assert all(reread[j]==[meta[j][i] for i in ids] for j in (1,2))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,default=Path('/data'));p.add_argument('--report',type=Path,required=True);a=p.parse_args()
    src=a.data.resolve(); off=np.load(src/'train/offsets.npy',allow_pickle=False,mmap_mode='r');meta,_,err=AsyncMetadataScanner(str(src/'train'),len(off),180).join();assert err is None
    os.environ.update(CUDA_VISIBLE_DEVICES='',NANOTB_TRITON_CPU='0',NANOTB_CPU_BF16_TEST='0',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',RAYON_NUM_THREADS='2',HF_HUB_OFFLINE='1',NANOTB_ROOT='/task'); reports=[]
    for seed in (73,101):
        ids,fit,confirm,rec=select(off,meta,seed)
        with tempfile.TemporaryDirectory(dir='/tmp',prefix='sr45-group-') as td:
            root=Path(td); data=root/'data';out=root/'out';build(src,data,off,meta,ids)
            flags=list(FLAGS);flags[flags.index('--seed')+1]=str(seed)
            cmd=[sys.executable,'-I','-B',str(CODE/'train.py'),'--data',str(data),'--out',str(out),*flags,'--max_steps','17'];subprocess.run(cmd,cwd=td,env=dict(os.environ,TMPDIR=td),check=True,timeout=420)
            test_reload(CODE,root,data,out,17,False)
            s=json.loads((out/'config.json').read_text())['train_summary']; tc=s['temperature_calibration'];assert tc['fit']['source_ids']==fit and tc['confirmation']['source_ids']==confirm
            assert s['selection']['use_repo'];rec.update(seed=seed,steps=s['steps'],fit_bytes=tc['fit']['args_bytes'],confirm_bytes=tc['confirmation']['args_bytes'],native_use_repo=True);reports.append(rec)
    print(json.dumps(reports,indent=2));
    with a.report.open('x') as f:json.dump(reports,f,indent=2);f.write('\n')


if __name__=='__main__':main()
