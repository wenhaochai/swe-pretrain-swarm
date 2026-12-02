"""Offline row-count proxy for 8 ranks, 16 docs per subset. No hidden forwards."""
import gzip
import itertools
import json
from pathlib import Path
import sys

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'macro-static-trunk/recipe'))
from train import ToolArgsTokenTagger, _compute_doc_hashes_arr, pick_unseen_holdout_docs
from model import CopyTikTok
from trunk_eval import balanced_docs

tok=CopyTikTok.load(sys.argv[1]);tag=ToolArgsTokenTagger(tok);offs=[];costs={16384:[],32768:[]};end=0
scope=sys.argv[2] if len(sys.argv)>2 else 'uniform'; assert scope in ('uniform','picker'); repos=[]; ph=[]
with gzip.open('/data/train/sessions.jsonl.gz','rt') as f:
    for line in itertools.islice(f,128 if scope=='picker' else 64):
        rec=json.loads(line);ids=np.array(tok.encode(rec['text']),np.uint16);repos.append(rec.get('repo_key') or rec.get('repo') or '');ph.append(_compute_doc_hashes_arr(ids,tag)[0]);cats=tag.tag_session_slice(ids,0,len(ids));active=np.isin(cats,[6,7]);n=len(ids)-int(ids[-1]==tok.eos_id);offs.append((end,end+n+1));end+=n+1
        for T,rows in costs.items():
            total=prev=0
            for lo in range(0,n,T//2):
                hi=min(n,lo+T);start=max(lo+1,prev);pos=np.flatnonzero(active[start:hi]);prev=hi
                if len(pos):total+=min(hi-lo,((start+int(pos[-1])+1-lo+127)//128)*128)
                if hi==n:break
            rows.append(total)
offs=np.array(offs);rng=np.random.default_rng(5308);sets=[sorted(rng.choice(len(offs),16,replace=False).tolist()) for _ in range(256)]
report={}
for T,rows in costs.items():
    if scope=='picker':
        sets=[pick_unseen_holdout_docs(offs,(None,repos,None),np.array(ph,np.uint64),16,seed,T) for seed in range(256)]
        assert all(len(ds)==16 for ds in sets)
    ratios=[];moved=0; old_sum=new_sum=0
    for ds in sets:
        a=[ds[i::8] for i in range(8)];b=balanced_docs(ds,offs,T,8);assert sorted(itertools.chain.from_iterable(b))==ds;moved+=a!=b
        old,new=[max(sum(rows[d] for d in group) for group in plan) for plan in (a,b)];assert old>0
        ratios.append(new/old);old_sum+=old;new_sum+=new
    r=np.array(ratios);report[T]=dict(changed=moved,better=int((r<1).sum()),equal=int((r==1).sum()),worse=int((r>1).sum()),sum_max_rows_ratio=new_sum/old_sum,ratio_quantiles=np.quantile(r,[0,.1,.5,.9,1]).tolist())
print(json.dumps(report))
