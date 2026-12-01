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
sys.path[:0]=[str(root),str(here)];import train
spec=importlib.util.spec_from_file_location('candidate',patched);cand=importlib.util.module_from_spec(spec);spec.loader.exec_module(cand)
assert 'encode_array' in cand._fused_worker_pass1.__code__.co_names and 'encode_array' not in train._fused_worker_pass1.__code__.co_names
src,off=train.load_source_tokens(data/'train');dec=train.SourceDecoder(str(data/'tokenizer/tokenizer.json'));tok=train.fit_copy_tokenizer(src,off,dec,4096,32,5657,slice_toks=1024,max_mb=4.);tag=train.ToolArgsTokenTagger(tok)
fixtures=['','🐈\n漢','\ud800','\udc00','𐀀',*tok.special_tokens,' '.join(tok.special_tokens)]
for text in fixtures:assert np.array_equal(tok.encode(text),cand.encode_array(tok,text))
assert isinstance(cand.encode_array(tok,'normal'),np.ndarray)
rows=[]
for seed in (56,57):
    idx=np.sort(np.random.default_rng(seed).choice(len(off),12,replace=False));parts=[np.array(src[lo:hi]) for lo,hi in off[idx]];edges=np.cumsum([0]+[len(x) for x in parts]);offs=np.stack([edges[:-1],edges[1:]],1);local=np.concatenate(parts);docs=np.arange(len(idx));texts=[dec.decode_body(local,int(lo),int(hi))[0] for lo,hi in offs]
    encoder=[];worker=[];baseline=None
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(5):
            e=[0,0];w=[0,0];encs=[None,None]
            for k in ((seed+i)%2,(seed+i+1)%2):
                mod=(train,cand)[k];t=perf_counter();encs[k]=[np.asarray(cand.encode_array(tok,s) if k else tok.encode(s),np.uint16) for s in texts];e[k]=perf_counter()-t
                out=Path(tmp)/f'{i}-{k}';out.mkdir();mod._FUSED_SETUP_CTX=(local,offs,dec,tok,tag,docs,str(out));t=perf_counter();wid,lens,ph,sh,repos=mod._fused_worker_pass1((0,0,len(docs)));w[k]=perf_counter()-t
                blobs=[(out/name).read_bytes() for name in ('tok_0.u16','cat_0.u8')];assert list(map(len,blobs))==[int(lens.sum())*2,int(lens.sum())];result=([hashlib.sha256(b).hexdigest() for b in blobs],wid,lens.tolist(),ph.tolist(),sh.tolist(),repos)
                if baseline is None:baseline=result
                assert baseline==result
            assert all(np.array_equal(a,b) for a,b in zip(*encs));
            if i:encoder.append(e);worker.append(w)
    rows.append(dict(seed=seed,docs=len(idx),tokens=sum(baseline[2]),encode=encoder,pass1=worker,encode_ratio=median(a/b for a,b in encoder),worker_ratio=median(a/b for a,b in worker)))
print(json.dumps(dict(fixtures=len(fixtures),rows=rows),indent=2))
