"""Check independent owning tag outputs, then measure the whole fork pool."""
import hashlib
import importlib.util
import json
from multiprocessing import get_context
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
from time import perf_counter

import numpy as np

here = Path(__file__).resolve().parent
src, data = (Path(x).resolve() for x in sys.argv[1:])
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
for f, sig in [('train.py','3e79a1036fb01190cebedc9b10a7a74fd798e449db2aaf63e9c71e7bfeac15e8'),('atomic_tagger.py','d474c9a423792c007593fde80a4a6796e6296a5a5d8f2acba7c178aafa2eb432'),('model.py','b65db467d555b39b5fd41880cc003651f614ee5ef19912fdba1a412d585f17eb')]: assert sha(src/f)==sig
sys.path[:0]=[str(src),'/task']; import train
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4]); source, off=train.load_source_tokens(str(data/'train')); dec=train.SourceDecoder(str(data/'tokenizer/tokenizer.json'))
tok=train.fit_copy_tokenizer(source,off,dec,4096,32,5657,slice_toks=1024,max_mb=4.)
parent=here.parent/'fasttag-buffer-pool/pool.py'; assert sha(parent)=='fc54a3388ddd2f4885815d7477f1c545f928f6bf6e6f41a6df0f58f58af48039'
code=parent.read_text(); exec(code[code.index('def block('):code.index('\nrows=[]')])

def check_case(ids, lo, hi):
    orig=ids.copy(); a,b=[tagger.tag_session_slice(ids,lo,hi) for tagger in tags]; assert a.dtype==b.dtype==np.uint8 and np.array_equal(a,b)
    assert a.flags.owndata and b.flags.owndata and b.flags.writeable and b.flags.c_contiguous and not np.shares_memory(ids,b)
    if b.size: b[0]^=255
    assert np.array_equal(orig,ids) and np.array_equal(tags[1].tag_session_slice(ids,lo,hi),a)

with tempfile.TemporaryDirectory() as tmp:
    path=Path(tmp)/'atomic_tagger.py'; path.write_bytes((src/path.name).read_bytes()); subprocess.run(['git','apply',str(here/'tagger.patch')],cwd=tmp,check=True)
    spec=importlib.util.spec_from_file_location('owned_tagger',path); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    class Candidate(mod.AtomicThinkMixin,train._ReferenceTagger): pass
    tags=[train.ToolArgsTokenTagger(tok),Candidate(tok)]
    texts=['','unstructured text','<|start_header_id|>user<|end_header_id|>\nhi<|eot_id|>', '<|start_header_id|>assistant<|end_header_id|>\n<think>x</think><tool_call>{"name":"f","arguments":{"x":2}}</tool_call><|eot_id|>','<|start_header_id|>assistant<|end_header_id|>\n<think>unfinished']
    edges=0
    for text in texts:
        ids=np.asarray(tok.encode(text),np.int64); n=len(ids)
        for lo,hi in [(0,0),(0,n),(0,n+1),(1,n),(max(0,n-2),n),(0,max(0,n-1))]: check_case(ids,lo,hi);edges+=1
    rows=[]
    for seed in (56,57):
        ix=np.sort(np.random.default_rng(seed).choice(len(off),16,replace=False)); parts=[source[a:b] for a,b in off[ix]]; local=np.concatenate(parts);e=np.cumsum([0]+[len(v) for v in parts]); offsets=np.column_stack((e[:-1],e[1:])); cases=[]
        for a,b in offsets:
            text,hb,he=dec.decode_body(local,int(a),int(b)); ids=np.asarray(([tok.bos_id] if hb else [])+tok.encode(text),np.int64); cases.append((ids,len(ids)+int(he))); check_case(ids,0,cases[-1][1]);check_case(ids,1,len(ids)//2)
        pairs=[]; ref=None
        for i in range(4):
            pair=[None,None]
            for k in ((seed+i)%2,1-(seed+i)%2):
                tag=tags[0 if os.getenv('SHAM')=='1' else k];t=perf_counter(); arr=[tag.tag_session_slice(ids,0,n) for ids,n in cases]; tag_s=perf_counter()-t;del arr
                with tempfile.TemporaryDirectory(dir='/dev/shm') as out: sig,stats=block(train,Path(out),local,offsets)
                if ref is None: ref=sig
                assert sig==ref;pair[k]=dict(**stats,tag=tag_s)
            pairs.append(pair)
        rows.append(dict(seed=seed,sessions=len(ix),pairs=pairs,medians={key:median(a[key]/b[key] for a,b in pairs) for key in ('tag','pass1','pool')},wins={key:sum(b[key]<a[key] for a,b in pairs) for key in ('tag','pass1','pool')}));print('checked',seed,file=sys.stderr,flush=True)
    print(json.dumps(dict(constructed=edges,candidate_sha=sha(path),rows=rows),indent=2))
