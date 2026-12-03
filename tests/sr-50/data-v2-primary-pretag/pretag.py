"""One-process primary corpus pre-tag replay. Use a fresh temporary output parent per run."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import time

os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np
control,treatment,cache,scratch,out=map(Path,sys.argv[1:]);sha=lambda b:hashlib.sha256(b).hexdigest()
assert sha((control/'train.py').read_bytes())=='a6626f2d1b230f49934ea50c7da4825ca9371f8e0ea75699ac307c10e70d77f6'
assert sha((treatment/'train.py').read_bytes())=='3075ca5e2eafcb6cb1a456118b671c88bbdd9a94b00dd66925ec9d146feead31'
assert sha(cache.read_bytes())=='2aa59302a5ab2fb5a7c16fc770bbbdb09d28efb989302838a7c7d1aad1abf937'
sys.path.insert(0,str(control));import train as tr
spec=importlib.util.spec_from_file_location('treatment_train',treatment/'train.py');tt=importlib.util.module_from_spec(spec);sys.modules[spec.name]=tt;spec.loader.exec_module(tt)
tok=tr.M.CopyTikTok.load(str(cache));tags=[m.ToolArgsTokenTagger(tok) for m in (tr,tt)]
src,off=tr.load_source_tokens('/data/train');dec=tr.SourceDecoder('/data/tokenizer/tokenizer.json');docs=[];flags=[0,0]
for idx in np.linspace(0,len(off)-1,128,dtype=np.int64):
    text,bos,eos=dec.decode_body(src,*off[idx]);ids=tok.encode_to_numpy(text);z=np.empty(int(bos)+len(ids)+int(eos),np.uint16)
    if bos:z[0]=tok.bos_id
    z[int(bos):int(bos)+len(ids)]=ids
    if eos:z[-1]=tok.eos_id
    docs.append(z);flags[0]+=int(bos);flags[1]+=int(eos)
ends=np.cumsum(list(map(len,docs)));offs=np.column_stack((np.r_[0,ends[:-1]],ends));p=scratch/'panel.u16'
with p.open('xb') as f:np.concatenate(docs).tofile(f)
toks=np.memmap(p,dtype=np.uint16,mode='r');del docs
runs=[]; expected=None
for arm in (0,1,0,1,1,0): # warm each, then ABBA
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        w=time.monotonic(); c=time.process_time()
        cats,_=(tr,tt)[arm].pretag_corpus_parallel(toks,offs,tags[arm],tok.eos_id,tmp,0,1,False)
        cpu=time.process_time()-c;wall=time.monotonic()-w
        assert cats.dtype==np.uint8 and len(cats)==len(toks); digest=sha(cats);counts=np.bincount(cats,minlength=9).tolist(); del cats
        assert Path(tmp,'merged_cats.u8').stat().st_size==len(toks)
        if expected is None:expected=(digest,counts)
        assert (digest,counts)==expected
        runs.append(dict(arm=['control','bytejoin'][arm],cpu=cpu,wall=wall))
assert len(counts)==9 and min(counts)>0
with out.open('x') as f:json.dump(dict(sample='uniform primary train',docs=len(offs),bos_eos_counts=flags,positions=len(toks),counts=counts,sha256=digest,warmup=runs[:2],timed=runs[2:]),f,indent=2);f.write('\n')
