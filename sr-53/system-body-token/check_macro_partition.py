"""Macro-worker integration of sr-54's ordered work splitter, not a timing test."""
import json,sys,tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent));import train as m
from work_split import token_bounds
src,off=m.load_source_tokens('/data/train')
for frac in (.55,.75,1.):
    ids=np.linspace(0,len(off)-1,round(len(off)*frac),dtype=np.int64);length=np.diff(off[ids].astype(np.int64),axis=1).ravel();mx=[]
    for cuts in (np.linspace(0,len(ids),65,dtype=np.int64),token_bounds(off,ids,64)):
        load=np.add.reduceat(length,cuts[:-1]);assert load.sum()==length.sum();mx.append(int(load.max()))
    print(json.dumps(dict(fraction=frac,max_source_tokens=mx,ratio=mx[1]/mx[0])),flush=True)
rng=np.random.default_rng(5366);order=rng.permutation(len(off));idx=np.sort(order[:48]);dec=m.SourceDecoder('/data/tokenizer/tokenizer.json');tok=m.fit_copy_tokenizer(src,off[order[48:1072]],dec,32768,512,5366,slice_toks=4096,max_mb=12);tag=m.ToolArgsTokenTagger(tok);base=None
for cuts in (np.linspace(0,len(idx),5,dtype=np.int64),token_bounds(off,idx,4)):
    with tempfile.TemporaryDirectory() as tmp:
        dest=Path(tmp);m._FUSED_SETUP_CTX=(src,off,dec,tok,tag,idx,tmp);rows=[m._fused_worker_pass1((i,int(a),int(b))) for i,(a,b) in enumerate(zip(cuts,cuts[1:]))];m._FUSED_SETUP_CTX=None
        sizes=[int(r[1].sum()) for r in rows];n=sum(sizes);paths=[dest/'merged.u16',dest/'merged_cats.u8']
        for p,scale in zip(paths,(2,1)):
            with p.open('wb') as f:f.truncate(n*scale)
        for i in range(4):m._fused_worker_merge((i,sum(sizes[:i]),sizes[i],tmp))
        sig=([p.read_bytes() for p in paths],[np.concatenate([r[k] for r in rows]).tolist() for k in (1,2,3)],[s for r in rows for s in r[4]]);assert base is None or sig==base;base=sig
        print('cuts',cuts.tolist(),'tokens',n,flush=True)
