"""Exact argument exposure by window length, conditional on long TRAIN trajectories."""
import gzip
import json
import re
from pathlib import Path
import sys
import time

import numpy as np
import torch
from tokenizers import Tokenizer
sys.path[:0]=[str(Path(__file__).resolve().parent/'recipe'),'/task']
import model as M
from nanotb import score
from nanotb.appl import decode_offsets


def exposure(mask,n):
    # Inclusive target indices [start+1,start+n-1]; the input at start has no predecessor.
    cs=np.r_[0,np.cumsum(mask,dtype=np.int64)]
    counts=cs[n:]-cs[1:len(mask)-n+2]
    ends=mask[n-1:]; assert len(counts)==len(ends)==len(mask)-n+1
    mean=counts.mean()/(n-1)
    return mean,(counts[ends].mean()/(n-1) if ends.any() else mean),int(ends.sum())


def marker_pairs(mask,off,left,text,rng,n=32768,pairs=4096):
    # Count complete markers inside each packed crop using its token-to-character boundaries.
    matches=list(re.finditer(re.escape('<tool_call>'),text)); starts=np.array([m.start() for m in matches]); ends=np.array([m.end() for m in matches])
    at=rng.integers(0,len(mask)-n+1,size=(2,pairs)); prefix=np.r_[0,np.cumsum(mask,dtype=np.int64)]
    args=(prefix[at+n]-prefix[at+1])/(n-1)
    edges=np.r_[off[:,0],len(text)]; lo=edges[np.clip(at-left,0,len(off))]; hi=edges[np.clip(at+n-left,0,len(off))]
    count=np.maximum(0,np.searchsorted(ends,hi,'right')-np.searchsorted(starts,lo,'left'))
    for k in range(4):
        assert count[0,k]==text[lo[0,k]:hi[0,k]].count('<tool_call>')
    proxy=np.where(count[1]>count[0],args[1],args[0]); oracle=args.max(0)
    assert (oracle>=proxy).all()
    return [args[0].mean(),proxy.mean(),oracle.mean(),(count[1]==count[0]).mean()]


def main(out):
    marker="--marker" in sys.argv[2:]; pair_rng=np.random.default_rng(616)
    rng=np.random.default_rng(615)
    for n in (2,5,13):
        for mask in (rng.random(17)<.4,np.zeros(17,dtype=bool),np.ones(17,dtype=bool)):
            uni,anch,num=exposure(mask,n); wins=[mask[i:i+n] for i in range(len(mask)-n+1)]; vals=[w[1:].mean() for w in wins]; sel=[v for v,w in zip(vals,wins) if w[-1]]
            assert np.isclose(uni,np.mean(vals)) and np.isclose(anch,np.mean(sel or vals)) and num==len(sel)
    torch.set_num_threads(1); lengths=[64,1024,4096,16384,32768]; seen=set(); rows=[]; start=time.perf_counter()
    ds=Path('/data/train'); src=np.memmap(ds/'tokens.bin',mode='r',dtype=np.uint32); bounds=np.load(ds/'offsets.npy'); tok=Tokenizer.from_file('/data/tokenizer/tokenizer.json')
    cfg=dict(M.CONFIG,hidden=16,inter=32,layers=1,heads=2,kv_heads=2,head_dim=8); scorer=M._M(M.Qwen3(cfg),tok,torch.device('cpu'),32768)
    with gzip.open(ds/'sessions.jsonl.gz','rt') as f:
        for i,line in enumerate(f):
            lo,hi=map(int,bounds[i]);
            if hi-lo<max(lengths): continue
            row=json.loads(line); key=row.get('repo_key')
            if not key or key in seen: continue
            seen.add(key); text=row['text']; ids=scorer.tokenize(text); packed=src[lo:hi]
            left=next((a for a,b in ((0,0),(1,1),(0,1),(1,0)) if np.array_equal(ids,packed[a:len(packed)-b])),None); assert left is not None
            off=decode_offsets(scorer,ids,text); a=score.assistant_spans(text); c=score.tool_call_spans(text,a); s=score.tool_args_spans(text,c)
            mask=np.zeros(len(packed),dtype=bool); mask[left:left+len(ids)]=np.logical_and.reduce([score.model_output_mask(text,off,v) for v in (a,c,s)])
            rows.append(marker_pairs(mask,off,left,text,pair_rng) if marker else [exposure(mask,n) for n in lengths]);
            if len(rows)==64: break
    assert len(rows)==64; v=np.asarray(rows); result={}
    if marker:
        base,proxy,oracle,ties=v.T; result=dict(repos=len(rows),pairs_per_repo=4096,window=32768,uniform=float(base.mean()),tie_fraction=float(ties.mean()))
        for name,arm in [('literal_marker',proxy),('oracle',oracle)]:
            delta=.25*(arm-base); bt=delta[rng.integers(len(rows),size=(10000,len(rows)))].mean(1)
            result[name]=dict(quarter_mix=float((base+delta).mean()),quarter_delta=float(delta.mean()),repos_positive=int((delta>0).sum()),paired_repo_interval=np.quantile(bt,[.025,.975]).tolist())
        with out.open('x') as f: json.dump(result,f,indent=2); f.write('\n')
        print(result,flush=True); return
    for j,n in enumerate(lengths):
        uniform,anchor,valid=v[:,j,:].T; delta=.25*(anchor-uniform); bt=delta[rng.integers(len(delta),size=(10000,len(delta)))].mean(1)
        result[n]=dict(uniform=float(uniform.mean()),anchored=float(anchor.mean()),quarter_mix=float((uniform+delta).mean()),delta=float(delta.mean()),repos_positive=int((delta>0).sum()),fallback_repos=int((valid==0).sum()),paired_repo_interval=np.quantile(bt,[.025,.975]).tolist())
    report=dict(repos=len(rows),train_sessions_scanned=i+1,elapsed_cpu_host_s=time.perf_counter()-start,expected_argument_target_fractions=result)
    with out.open('x') as f: json.dump(report,f,indent=2); f.write('\n')
    print(report,flush=True)


if __name__=='__main__': main(Path(sys.argv[1]))
