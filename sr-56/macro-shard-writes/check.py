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

from tempfile import TemporaryDirectory
import subprocess, os
repo,data=map(lambda s:Path(s).resolve(),sys.argv[1:]);here=Path(__file__).resolve().parent
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4]);wd=TemporaryDirectory();mods=[]
for arm in range(2):
    root=Path(wd.name)/str(arm);root.mkdir()
    for name in 'train model cuda_kernels triton_kernels fit_pointer pointer optim_zero1'.split():
        rev,path=('055e57dd','macro-native-pack') if name=='train' else ('d0609844','system-body-token')
        (root/(name+'.py')).write_bytes(subprocess.check_output(['git','-C',str(repo),'show',f'{rev}:sr-53/{path}/{name}.py']))
    if arm:subprocess.run(['git','apply',str(here/'train.patch')],cwd=root,check=True)
    trainer=root/'train.py'; raw=trainer.read_bytes();assert hashlib.sha256(raw).hexdigest()==('10d1d40eba4e72f1bcf928b0d532c5ee9ed6cc0a65365c51bf00f40164bfe784','1e605dec2b13775a858ec8443996d37d50eb59f072e7f314d6c2d27a4eee3f08')[arm]
    sys.path.insert(0,str(root));spec=importlib.util.spec_from_file_location(f'arm{arm}',trainer);mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod);mods.append(mod)
train,cand=mods
src,off=train.load_source_tokens(data/'train');dec=train.SourceDecoder(str(data/'tokenizer/tokenizer.json'));tok=train.fit_copy_tokenizer(src,off[:256],dec,4096,64,0,slice_toks=1024,max_mb=4.);tag=train.ToolArgsTokenTagger(tok)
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
    idx=np.sort(np.random.default_rng(seed).choice(np.arange(256,len(off)),32,replace=False));parts=[src[a:b] for a,b in off[idx]];local=np.concatenate(parts);edges=np.cumsum([0]+[len(p) for p in parts]);offsets=np.stack([edges[:-1],edges[1:]],1)
    hits=sum(bool(tok._split_system(dec.decode_body(src,int(a),int(b))[0])[0]) for a,b in off[idx]);assert hits>0
    baseline=None;pairs=[]; forced=None
    for i in range(4):
        pair=[None,None]
        for k in ((seed+i)%2,(seed+i+1)%2):
            with tempfile.TemporaryDirectory(dir='/dev/shm') as tmp:
                sig,pair[k]=block((train,cand)[k],Path(tmp),local,offsets)
                if baseline is None:baseline=sig
                assert sig==baseline
        pairs.append(pair)
    # Repeat once under a diagnostic threshold selected from actual worker lengths.
    per_worker=[r[1] for r in baseline[2:]]; threshold=max(min(sum(lens[:3]) for lens in per_worker),1)
    def flushes(lens):
        n=0; full=0
        for x in lens:
            n+=x
            if n>=threshold:full+=1;n=0
        return [full,int(n>0)]
    branches=[flushes(lens) for lens in per_worker];assert all(f for f,t in branches) and any(t for f,t in branches)
    saved=[]
    for mod in mods:
        import inspect
        original=mod._fused_worker_pass1; saved.append(original);body=inspect.getsource(original);assert body.count('buf_toks >= (4 << 20)')==1
        exec(body.replace('buf_toks >= (4 << 20)',f'buf_toks >= {threshold}'),vars(mod))
        with tempfile.TemporaryDirectory(dir='/dev/shm') as tmp:
            sig,_=block(mod,Path(tmp),local,offsets);assert sig==baseline
    for mod,f in zip(mods,saved):mod._fused_worker_pass1=f
    rows.append(dict(seed=seed,threshold=threshold,forced_full_tail=branches,docs=len(idx),macro_hits=hits,source_tokens=len(local),samples=pairs,ratios={key:median(a[key]/b[key] for a,b in pairs) for key in ('pool','pass1')}));print('finished seed',seed,file=sys.stderr,flush=True)
print(json.dumps(dict(affinity_count=len(os.sched_getaffinity(0)),workers=2,rows=rows),indent=2))
