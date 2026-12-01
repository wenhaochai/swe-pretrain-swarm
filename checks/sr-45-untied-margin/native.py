"""Paired native fit, gate, save and reload of RenderCopy, TRAIN only."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
SEED=293
ARMS=('rival-margin','untied-margin')


def evaluate(code,data,out,conf):
    # Fresh interpreter per recipe, including its plain-name sibling imports.
    sys.path[:0]=[str(code),'/task']; from train import SourceDecoder
    from nanotb import score,bpb
    from nanotb.appl import decode_offsets
    import rendercopy
    assert Path(rendercopy.__file__).resolve().parent==code
    m=score.load_model(str(code),str(out),torch.device('cpu')); assert m.pointer is not None
    off=np.load(data/'train/offsets.npy');src=np.memmap(data/'train/tokens.bin',dtype=np.uint32,mode='r');dec=SourceDecoder(str(data/'tokenizer.json'));temp=m.dyn_cfg.get('temperature');rows=[]
    for i in conf:
        text=dec.decode_body(src,*map(int,off[i]))[0];ids=list(m.tokenize(text)); assert m.detokenize(ids)==text
        offsets=decode_offsets(m,ids,text); assert offsets is not None; spans=score.tool_args_spans(text,score.tool_call_spans(text,score.assistant_spans(text)));mask=score.model_output_mask(text,offsets,spans);row=dict(doc=i,targets=int(mask.sum()),bytes=score.span_bytes(text,spans),signature=hashlib.sha256(np.array(ids,dtype='<i4').tobytes()+mask.tobytes()).hexdigest())
        for label in ('saved','identity'):
            if label=='saved':m.dyn_cfg['temperature']=temp
            else:m.dyn_cfg.pop('temperature',None)
            bits=bpb.token_bits(m,ids,'cpu',max_window=1024)[mask]; assert np.isfinite(bits).all();row[label]=float(bits.sum())
        rows.append(row)
    return rows


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--report',required=True,type=Path);ap.add_argument('--eval',choices=ARMS);ap.add_argument('--root',type=Path);ap.add_argument('--conf');a=ap.parse_args();torch.set_num_threads(2)
    if a.eval:
        rows=evaluate(ROOT/'sr-45'/a.eval,a.root/'data',a.root/a.eval,json.loads(a.conf));a.report.write_text(json.dumps(rows));return
    sys.path.insert(0,str(HERE.parent/'sr-45-temp-range'));from group_fixture import select,build,AsyncMetadataScanner
    from preflight import FLAGS
    os.environ.update(CUDA_VISIBLE_DEVICES='',NANOTB_TRITON_CPU='0',NANOTB_CPU_BF16_TEST='0',NANOTB_ROOT='/task',NANOTB_TRAIN_SECONDS='900',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',RAYON_NUM_THREADS='2',HF_HUB_OFFLINE='1')
    src=Path('/data');off=np.load(src/'train/offsets.npy');meta,_,err=AsyncMetadataScanner(str(src/'train'),len(off),180).join();assert err is None;prior,_,prev_conf,_=select(off,meta,173)
    forbidden={meta[1][i] for i in prior[prev_conf]}; assert len(forbidden)==16
    filtered=off.copy();filtered[np.isin(np.asarray(meta[1]),list(forbidden))]=0
    ids,fit,conf,split=select(filtered,meta,SEED);assert not ({meta[1][i] for i in ids}&forbidden);records={}
    flags=list(FLAGS)
    for k,v in (('--seq_len','1024'),('--use_rendercopy','1'),('--dyn_holdout_docs','16'),('--seed',str(SEED))):flags[flags.index(k)+1]=v
    with tempfile.TemporaryDirectory(prefix='sr45-native-twenty-',dir='/tmp') as tmp:
        w=Path(tmp);data=w/'data';build(src,data,off,meta,ids);env=dict(os.environ,TMPDIR=tmp)
        for arm in ARMS:
            out=w/arm;code=ROOT/'sr-45'/arm
            subprocess.run([sys.executable,'-I','-B',str(code/'train.py'),'--data',str(data),'--out',str(out),*flags,'--max_steps','128','--prog_3stage','0'],check=True,env=env,cwd=w,timeout=540)
            s=json.loads((out/'config.json').read_text())['train_summary'];tc=s['temperature_calibration'];assert s['steps']==128 and s['total_tokens']==131072 and tc['fit']['source_ids']==fit and tc['confirmation']['source_ids']==conf and s['full_causal_max_diff']<=1e-4
            subprocess.run([sys.executable,'-I','-B',__file__,'--root',tmp,'--eval',arm,'--conf',json.dumps(conf),'--report',str(w/'eval.json')],check=True,env=env,cwd=w,timeout=420)
            coefficient=(json.loads((out/'config.json').read_text()).get('rendercopy_bonus') or {});coefficient={k:v for k,v in coefficient.items() if k in ('margin_weight','winner_weight','loser_weight')};records[arm]=dict(coefficient=coefficient,copy=s['rendercopy'],temperature=tc['selected'],causal_max_diff=s['full_causal_max_diff'],rows=json.loads((w/'eval.json').read_text())); (w/'eval.json').unlink()
        l,r=[w/arm for arm in ARMS];assert (l/'custom_tok.json').read_bytes()==(r/'custom_tok.json').read_bytes()
        for name in ('model.pt','pointer.pt'):
            x,y=[torch.load(o/name,weights_only=True,map_location='cpu') for o in (l,r)];assert x.keys()==y.keys() and all(torch.equal(x[k],y[k]) for k in x)
        left,right=[records[arm]['rows'] for arm in ARMS];sig=lambda row:[row[k] for k in ('doc','targets','bytes','signature')];assert list(map(sig,left))==list(map(sig,right));size=np.array([r['bytes'] for r in right]);boot=np.random.default_rng(SEED).integers(16,size=(10000,16));comp={}
        for setting in ('saved','identity'):
            x,y=[np.array([r[setting] for r in rows]) for rows in (left,right)];d=y-x;comp[setting]=dict(parent=x.sum()/size.sum(),untied=y.sum()/size.sum(),delta=d.sum()/size.sum(),better_docs=int((d<0).sum()),interval=np.quantile(d[boot].sum(1)/size[boot].sum(1),[.025,.975]).tolist())
        prior=json.loads((HERE.parent/'sr-45-rival-margin/native.json').read_text())['records']['rival-margin']['rows']; assert left==prior
        res=dict(seed=SEED,excluded_prior_repos=len(forbidden),overlap_prior_confirmation_repos=0,records=records,comparison=comp,bytes=int(size.sum()),split=split['group_disjoint'],tensors_exact=True);print(comp,flush=True)
        with a.report.open('x') as f:json.dump(res,f,indent=2,allow_nan=False);f.write('\n')


if __name__=='__main__':main()
