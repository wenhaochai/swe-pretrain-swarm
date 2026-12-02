"""Eight-rank planning proxy using the actual cropped-window planner, train only."""
import gzip
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'macro-static-trunk/recipe'))
from model import CopyTikTok
from train import ToolArgsTokenTagger, _compute_doc_hashes_arr, pick_unseen_holdout_docs
from trunk_eval import window_plan

tok=CopyTikTok.load(sys.argv[1]);tag=ToolArgsTokenTagger(tok);offs=[];seq=[];cs=[];repos=[];ph=[];end=0
with gzip.open('/data/train/sessions.jsonl.gz','rt') as f:
    for line in itertools.islice(f,128):
        rec=json.loads(line);ids=np.array(tok.encode(rec['text']),np.uint16);repos.append(rec.get('repo_key') or rec.get('repo') or '');ph.append(_compute_doc_hashes_arr(ids,tag)[0]);n=len(ids)-int(ids[-1]==tok.eos_id)
        cats=tag.tag_session_slice(ids[:n],0,n);seq.append(np.append(ids[:n],np.uint16(tok.eos_id)));cs.append(np.append(cats,np.uint8(0)));offs.append((end,end+n+1));end+=n+1
toks=np.concatenate(seq);cats=np.concatenate(cs);offs=np.array(offs);ph=np.array(ph);del seq,cs
results={}
for T in (16384,32768):
    maximum=[];walls=[]
    for seed in range(256):
        ds=pick_unseen_holdout_docs(offs,(None,repos,None),ph,16,seed,T);assert len(ds)==16
        prior=[window_plan(toks,cats,offs,ds[r::8],T,tok.eos_id,1)[0] for r in range(8)]
        st=time.perf_counter();candidate=window_plan(toks,cats,offs,ds,T,tok.eos_id,8);walls.append(time.perf_counter()-st)
        assert sorted(itertools.chain.from_iterable(prior))==sorted(itertools.chain.from_iterable(candidate))
        a,b=[max(sum(k-i for i,j,k in rank) for rank in plan) for plan in (prior,candidate)];assert 0<b<=a;maximum.append((a,b))
    a,b=np.array(maximum).T;results[T]=dict(sum_max_ratio=b.sum()/a.sum(),strict_wins=int((b<a).sum()),median_planner_ms=1000*np.median(walls),max_ratio=max(b/a),seeds=len(a))
print(json.dumps(results))
