"""Exercise the pinned selector statements rather than reimplementing top-k."""
import hashlib
import itertools
import json
from pathlib import Path
from statistics import median
import sys
import textwrap
import time

import numpy as np
import torch

base,alt,data=map(lambda s:Path(s).resolve(),sys.argv[1:4]);torch.set_num_threads(1)
sys.path[:0]=[str(base),'/task'];import train

def extract(path,digest):
    raw=path.read_bytes();assert hashlib.sha256(raw).hexdigest()==digest
    s=raw.decode().split('            mtp_active = use_mtp and ',1)[1].split('            w_stats = torch.stack',1)[0]
    s=textwrap.dedent('            mtp_active = use_mtp and '+s)
    ns={'torch':torch};exec('def select(cat_idx,valid,mtp_cat_lut,mtp_cap,lam2_cur,lam3_cur):\n    device=valid.device; use_mtp=True\n'+textwrap.indent(s,'    ')+'    return idx2,idx3,w2_sel,w3_sel,w2_sum,w3_sum\n',ns);return ns['select']

f=[extract(base/'train.py','3e79a1036fb01190cebedc9b10a7a74fd798e449db2aaf63e9c71e7bfeac15e8'),extract(alt,'2308641b69bb521e27d439fc84021bbd30d816809426098b2ba73bdac21d4363')]
lut=torch.tensor([0.,0.,0.,0.,0.,.5,1.,1.,0.,.42]);cases=0

def equal(a,b):
    assert all((x is None and y is None) or (x is not None and y is not None and x.dtype==y.dtype and torch.equal(x,y)) for x,y in zip(a,b,strict=True))
for n in range(7):
    for bits in itertools.product((False,True),repeat=n):
        for a,b in itertools.product((0.,1.),repeat=2):
            inp=(torch.arange(n).add(5)%10,torch.tensor(bits,dtype=torch.bool),lut,3,a,b)
            equal(f[0](*inp),f[1](*inp));cases+=1
src,offs=train.load_source_tokens(data/'train');dec=train.SourceDecoder(str(data/'tokenizer/tokenizer.json'))
tok=train.fit_copy_tokenizer(src,offs,dec,4096,32,5657,slice_toks=1024,max_mb=4.);tag=train.ToolArgsTokenTagger(tok);assert tag.enabled
rows=[]
for seed in (56,57):
    parts=[];cats=[]
    for j in np.random.default_rng(seed).choice(len(offs),24,replace=False):
        text,b,e=dec.decode_body(src,*map(int,offs[j]));ids=tok.encode(text);assert tok.decode(ids)==text
        x=np.asarray(([tok.bos_id] if b else [])+ids+([tok.eos_id] if e else []),np.uint16);parts.append(x);cats.append(tag.tag_session_slice(x,0,len(x)))
    edges=np.cumsum([0]+list(map(len,parts)));off=np.column_stack((edges[:-1],edges[1:]));tokens=np.concatenate(parts);labels=np.concatenate(cats)
    _,hashes,_,_,_=train.compute_prompt_hashes_and_shards(tokens,off,tag,1,seed)
    bins=train.build_eval_aligned_bins(off,32768,one_win_per_sess=True,sess_hashes=hashes,ctx_warmup=128,epoch=1)
    items=[train.assemble_and_tag_bin_fast(tokens,labels,s,32768,tok.bos_id,tok.eos_id) for s in bins];assert len(items)>=2
    for bl in (1,2):
        inputs=[];pairs=[]
        for j in range(0,len(items)-bl+1,bl):
            _,c,v=train.build_dense_targets(*map(np.stack,zip(*items[j:j+bl])),tok.eos_id)
            inputs.append((torch.from_numpy(c.astype(np.int64)),torch.from_numpy(v),lut,3072,1.,1.))
        for inp in inputs:equal(f[0](*inp),f[1](*inp))
        for i in range(14):
            walls=[None,None]
            for k in ((i+seed)%2,(i+seed+1)%2):
                start=time.perf_counter()
                for inp in inputs:f[k](*inp)
                walls[k]=time.perf_counter()-start
            if i>=2:pairs.append(walls)
        rows.append(dict(seed=seed,n=32768*bl,batches=len(inputs),pairs=pairs,paired_ratio=median(a/b for a,b in pairs)))
print(json.dumps(dict(edge_cases=cases,rows=rows),indent=2))
