"""Compare fixed-mass priors on repo-held folds of the primary fit set only."""
import argparse
import base64
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

DONOR = Path(__file__).resolve().parents[1]/'independent-bpe-d64-transfer'
sys.path.insert(0, str(DONOR))
import bpe
import selection


def fold(repo):
    return int.from_bytes(hashlib.blake2b(repo.encode(),key=b'sr51-background-base-v1',digest_size=8).digest(),'big') % 4


def costs(a, b):
    v = len(a)
    assert a.shape == b.shape and np.all(b >= a) and a.sum() > 0 and b.sum() > 0
    u = a + 8.
    bg = a + (8.*v)*(b+1.)/(b.sum()+v)
    assert np.isclose(u.sum(),bg.sum(),rtol=1e-12)
    return -np.log2(u/u.sum()), -np.log2(bg/bg.sum())


def evaluate(repo_stats, all_by_fold):
    v = all_by_fold.shape[1]; args = np.zeros((4,v),np.int64)
    for key,(cnt,_) in repo_stats.items(): args[fold(key)] += cnt
    results = []; total_a = args.sum(axis=0); total_b = all_by_fold.sum(axis=0)
    for f in range(4):
        a = total_a - args[f]; b = total_b - all_by_fold[f]
        u,c = costs(a,b); diff = c-u; nb=0; wins=ties=n=0
        for key,(cnt,nbytes) in repo_stats.items():
            if fold(key) != f: continue
            nb += nbytes; d = float(cnt @ diff); wins += d<0; ties += d==0; n+=1
        assert nb>0 and args[f].sum()>0
        results.append(dict(fold=f,repos=n,wins=wins,ties=ties,bytes=nb,targets=int(args[f].sum()),
                            uniform_bpb=float(args[f]@u)/nb,background_bpb=float(args[f]@c)/nb,
                            delta_bpb=float(args[f]@diff)/nb,delta_by_fit_count=[float(args[f][m]@diff[m])/nb
                            for m in (a==0,(a>0)&(a<=8),a>8)]))
    den=sum(r['bytes'] for r in results)
    return dict(folds=results,every_fold_lower=all(r['delta_bpb']<0 for r in results),
                aggregate={k:sum(r['bytes']*r[k] for r in results)/den for k in ('uniform_bpb','background_bpb','delta_bpb')},
                arg_count_sha256=hashlib.sha256(total_a.astype('<i8').tobytes()).hexdigest())


def run(tokenizer, evaluator=evaluate):
    reference=json.loads((DONOR/'timeout-result.json').read_bytes()); digest=hashlib.sha256(tokenizer.read_bytes()).hexdigest()
    assert digest==reference['tokenizer_sha256']
    tok=bpe._extract('model',{'CopyTikTok'},dict(np=np,base64=base64,json=json,os=os)).CopyTikTok.load(str(tokenizer))
    root=Path('/data/train'); ids=set(selection.fit_ids(root)); last=max(ids); offsets=selection._offsets(root)
    src=np.memmap(root/'tokens.bin',mode='r',dtype=np.uint32)
    dec=bpe.source_decoder(); ar=bpe._recipe().args; byte=np.asarray(list(map(len,tok.pb))); char=np.asarray([len(s) if s and not s.endswith('�') else -1 for s in tok.ps]); v=tok.vocab_size
    all_counts=np.zeros((4,v),np.int64); repos={}; docs=0; tokens=0
    with gzip.open(root/'sessions.jsonl.gz','rb') as fh:
        for i,line in enumerate(fh):
            if i in ids:
                row=json.loads(line); key=row['repo_key']; text=row['text']; assert key and bpe.held_text(src,offsets[i],dec)==text
                seq=tok.encode(text); assert seq[0]==tok.bos_id and tok.decode(seq)==text
                all_counts[fold(key)]+=np.bincount(seq[1:]+[tok.eos_id],minlength=v)
                spans=ar.tool_args_spans(text,ar.tool_call_spans(text,ar.assistant_spans(text))); nb=bpe.score.span_bytes(text,spans)
                off=ar.piece_offsets(tok,seq,text,char,byte); assert off is not None
                counted=np.asarray(seq)[ar.model_output_mask(text,off,spans)]; assert tok.bos_id not in counted
                if key not in repos: repos[key]=[np.zeros(v,np.int64),0]
                repos[key][0]+=np.bincount(counted,minlength=v); repos[key][1]+=nb
                docs+=1; tokens+=len(seq)+1
                if docs%128==0: print('counted',docs,flush=True)
            if i==last: break
    assert docs==1024 and len(repos)==416 and tokens==reference['fit_tokens']
    result=evaluator(repos,all_counts); assert result['arg_count_sha256']==reference['fit_prior_stats']['args8']['count_sha256']
    return dict(docs=docs,repos=len(repos),vocab=v,fit_tokens=tokens,tokenizer_sha256=digest,**result)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('tokenizer',type=Path);ap.add_argument('out',type=Path); a=ap.parse_args()
    if a.out.exists(): raise SystemExit('refusing overwrite')
    r=run(a.tokenizer)
    with a.out.open('x') as f: json.dump(r,f,indent=2,allow_nan=False); f.write('\n')
    print(r['aggregate'],r['every_fold_lower'])
