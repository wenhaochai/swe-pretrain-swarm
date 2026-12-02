"""Matched concurrent timing on the check_macro_partition panel; no production changes."""
import json,multiprocessing,sys,tempfile,time
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent));import train as m
from work_split import token_bounds

src,off=m.load_source_tokens('/data/train');seed=5366;order=np.random.default_rng(seed).permutation(len(off));idx=np.sort(order[:48])
dec=m.SourceDecoder('/data/tokenizer/tokenizer.json');tok=m.fit_copy_tokenizer(src,off[order[48:1072]],dec,32768,512,seed,slice_toks=4096,max_mb=12);tag=m.ToolArgsTokenTagger(tok)
cuts=(np.linspace(0,len(idx),5,dtype=np.int64),token_bounds(off,idx,4));base=None;times=[[],[]]
assert sys.argv[1:] in ([],['--reverse'])
for arm in ((1,0,0,1) if sys.argv[1:] else (0,1,1,0)):
    with tempfile.TemporaryDirectory() as tmp:
        paths=[Path(tmp)/p for p in ('merged.u16','merged_cats.u8')];m._FUSED_SETUP_CTX=(src,off,dec,tok,tag,idx,tmp)
        tasks=[(i,int(a),int(b)) for i,(a,b) in enumerate(zip(cuts[arm],cuts[arm][1:]))]
        start=time.perf_counter();pool=multiprocessing.get_context('fork').Pool(4)
        try:
            rows=pool.map(m._fused_worker_pass1,tasks);rows.sort(key=lambda r:r[0]);sizes=[int(r[1].sum()) for r in rows];n=sum(sizes)
            for p,scale in zip(paths,(2,1)):
                with p.open('wb') as f:f.truncate(n*scale)
            pool.map(m._fused_worker_merge,[(i,sum(sizes[:i]),sizes[i],tmp) for i in range(4)])
        finally:
            pool.close();pool.join();m._FUSED_SETUP_CTX=None
        wall=time.perf_counter()-start;times[arm].append(wall)
        sig=([p.read_bytes() for p in paths],[np.concatenate([r[k] for r in rows]).tolist() for k in (1,2,3)],[s for r in rows for s in r[4]])
        assert [len(b) for b in sig[0]]==[2*n,n] and len(sig[-1])==len(idx);assert base is None or base==sig;base=sig
        print(json.dumps(dict(arm=arm,cuts=cuts[arm].tolist(),tokens=n,pool_wall=wall)),flush=True)
print(json.dumps(dict(seconds=times,balanced_over_equal=sum(times[1])/sum(times[0]))))
