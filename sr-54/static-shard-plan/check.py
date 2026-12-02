"""Real train subset, frozen fallback metadata, two rank-zero planning paths."""
import ast
import collections
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE=Path(__file__).resolve().parent
TRAIN='sr-53/macro-static-trunk/recipe/train.py'
sys.path.insert(0,str((HERE.parents[1]/TRAIN).parent))
import train as T


def original():
    code=subprocess.check_output(['git','-C',str(HERE),'show','b16c18d1:'+TRAIN],text=True)
    tree=ast.parse(code); tree.body=[node for node in tree.body if getattr(node,'name','')=='assign_shards_from_prompt_hashes']
    ns=dict(np=np,collections=collections); exec(compile(tree,TRAIN,'exec'),ns); return ns['assign_shards_from_prompt_hashes']


def main():
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:6])
    src,offs=T.load_source_tokens('/data/train'); dec=T.SourceDecoder('/data/tokenizer/tokenizer.json')
    held=set(np.random.default_rng((0,9911)).choice(len(offs),min(128,len(offs)//8),replace=False))
    tok=T.fit_copy_tokenizer(src,offs,dec,4096,96,0,exclude_src_set=held,slice_toks=1024,max_mb=4)
    idx=np.linspace(0,len(offs)-1,512,dtype=np.int64); bounds=np.linspace(0,len(idx),5,dtype=int)
    with tempfile.TemporaryDirectory() as tmp:
        T._FUSED_SETUP_CTX=(src,offs,dec,tok,T.ToolArgsTokenTagger(tok),idx,tmp)
        with multiprocessing.get_context('fork').Pool(4) as pool:
            result=pool.map(T._fused_worker_pass1,[(i,bounds[i],bounds[i+1]) for i in range(4)])
        T._FUSED_SETUP_CTX=None
    lengths,ph,sh=(np.concatenate([r[j] for r in result]) for j in (1,2,3)); repos=sum((r[4] for r in result),[])
    ends=lengths.cumsum(); offsets=np.column_stack((ends-lengths,ends)); meta=(np.full(len(ph),-1,np.int8),repos,['']*len(ph))
    funcs=(original(),T.assign_shards_from_prompt_hashes); _,counts=np.unique(ph,return_counts=True)
    def plan(fn,seed):
        shard,nprompts,eff=fn(ph,16,seed+1000)
        fit,val,excl=T.split_and_guard_holdout_docs(offsets,meta,ph,0,4,seed,32768)
        inc,rids,stats=T.compute_selection_plan(offsets,meta,ph,excl,32768,True,.75,.5,.16,.22)
        return shard,nprompts,eff,fit,val,sorted(excl),inc,rids,stats
    def key(payload):return tuple((x.dtype.str,x.shape,x.tobytes()) if isinstance(x,np.ndarray) else x for x in payload)
    rows=[]
    for kind,reps in [('assign',16),('plan',4)]:
        times=[]
        for k in range(8):
            row=[None,None]; out=[None,None]
            for j in (k%2,1-k%2):
                start=time.perf_counter(); cpu=time.process_time()
                for _ in range(reps): out[j]=funcs[j](ph,16,k+1000) if kind=='assign' else plan(funcs[j],k)
                row[j]=[(time.perf_counter()-start)/reps,(time.process_time()-cpu)/reps]
            assert key(out[0])==key(out[1]); times.append(row)
        rows.append(dict(kind=kind,seconds=times))
    for seed in (0,7):
        plans=[plan(f,seed) for f in funcs]; assert plans[0][4] and key(plans[0])==key(plans[1])
        for t,ep in [(16384,0),(32768,1)]:
            both=[]
            for shard,_,eff,_,_,excl,inc,rids,_ in plans:
                sam=T.GoldenEpochResampler(inc,rids,set(excl),seed+777)
                bins,bounds,cost=T.pack_epoch_sharded_bins(offsets,t,shard,eff,sam,sh,True,128,ep,[2048,-1]*6)
                perm=T.build_serpentine_workmatched_perm(bounds,cost,16,2,64,seed+1000,ep)
                both.append((sam.sample_mask(ep).tobytes(),bins,bounds,cost.tobytes(),perm.tobytes()))
            assert both[0]==both[1]
    print(json.dumps(dict(docs=len(idx),positions=int(ends[-1]),vocab=tok.vocab_size,system_symbols=len(tok.system_bodies),distinct_hashes=len(counts),singleton_groups=int((counts==1).sum()),largest_group=int(counts.max()),seed7_holdouts=len(plans[0][4]),rows=rows)),flush=True)


if __name__=='__main__':main()
