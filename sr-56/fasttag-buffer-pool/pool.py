"""Fresh train-only BPE, resident source inputs, real fused workers and metadata."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from time import perf_counter
from statistics import median
import numpy as np

root,patched,data=map(lambda s:Path(s).resolve(),sys.argv[1:]);here=Path(__file__).resolve().parent
for p,h in [(root/'train.py','3e79a1036fb01190cebedc9b10a7a74fd798e449db2aaf63e9c71e7bfeac15e8'),(root/'model.py','b65db467d555b39b5fd41880cc003651f614ee5ef19912fdba1a412d585f17eb'),(root/'atomic_tagger.py','d474c9a423792c007593fde80a4a6796e6296a5a5d8f2acba7c178aafa2eb432'),(patched,'d3146afbc035bcca657896a05d4eb4063b51db49728722cbe69d22765d9686d7')]:assert hashlib.sha256(p.read_bytes()).hexdigest()==h
sys.path[:0]=[str(root),str(here.parent/"fasttag-array-encode")];import train
spec=importlib.util.spec_from_file_location('candidate',patched);cand=importlib.util.module_from_spec(spec);sys.modules[spec.name]=cand;spec.loader.exec_module(cand)
assert 'encode_array' in cand._fused_worker_pass1.__code__.co_names and 'encode_array' not in train._fused_worker_pass1.__code__.co_names
src,off=train.load_source_tokens(data/'train');dec=train.SourceDecoder(str(data/'tokenizer/tokenizer.json'));tok=train.fit_copy_tokenizer(src,off,dec,4096,32,5657,slice_toks=1024,max_mb=4.);tag=train.ToolArgsTokenTagger(tok)
import os
from multiprocessing import get_context

# Parent binds _FUSED_SETUP_CTX before pool creation as in the actual trainer.
def block(mod,path,local,offsets):
    docs=np.arange(len(offsets));bounds=np.linspace(0,len(docs),3,dtype=int);mod._FUSED_SETUP_CTX=(local,offsets,dec,tok,tag,docs,str(path))
    tasks=[(w,int(bounds[w]),int(bounds[w+1])) for w in range(2)]
    t0=perf_counter();pool=get_context('fork').Pool(2)
    try:
        t1=perf_counter();res=pool.map(mod._fused_worker_pass1,tasks);t2=perf_counter();res.sort(key=lambda r:r[0]);lens=[int(r[1].sum()) for r in res];total=sum(lens)
        for name,sz in [('merged.u16',2),('merged_cats.u8',1)]:
            with (path/name).open('wb') as f:f.truncate(total*sz)
        pool.map(mod._fused_worker_merge,[(w,sum(lens[:w]),lens[w],str(path)) for w in range(2)])
    finally:
        pool.close();pool.join();mod._FUSED_SETUP_CTX=None
    end=perf_counter();sig=[]
    for name,sz in [('merged.u16',2),('merged_cats.u8',1)]:
        p=path/name;assert p.stat().st_size==total*sz;sig.append(hashlib.sha256(p.read_bytes()).hexdigest())
    assert sorted(p.name for p in path.iterdir())==['merged.u16','merged_cats.u8']
    sig.extend((r[0],*[v.tolist() for v in r[1:4]],r[4]) for r in res)
    return sig,dict(pool=end-t0,pass1=t2-t1,tokens=total)

rows=[]
for seed in (56,57):
    idx=np.sort(np.random.default_rng(seed).choice(len(off),64,replace=False));parts=[src[a:b] for a,b in off[idx]];local=np.concatenate(parts);edges=np.cumsum([0]+[len(p) for p in parts]);offsets=np.stack([edges[:-1],edges[1:]],1)
    baseline=None;pairs=[]
    for i in range(4):
        pair=[None,None]
        for k in ((seed+i)%2,(seed+i+1)%2):
            with tempfile.TemporaryDirectory(dir='/dev/shm') as tmp:
                sig,pair[k]=block((train,cand)[k],Path(tmp),local,offsets)
                if baseline is None:baseline=sig
                assert sig==baseline
        pairs.append(pair)
    rows.append(dict(seed=seed,docs=len(idx),source_tokens=len(local),samples=pairs,ratios={key:median(a[key]/b[key] for a,b in pairs) for key in ('pool','pass1')}));print('finished seed',seed,file=sys.stderr,flush=True)
print(json.dumps(dict(affinity_count=len(os.sched_getaffinity(0)),workers=2,rows=rows),indent=2))
