"""One fresh interpreter per arm. One warm-up panel then one measured serial panel."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

runtime, cache, out = map(Path, sys.argv[1:])
pin = hashlib.sha256((runtime/'train.py').read_bytes()).hexdigest()
assert pin in ('a6626f2d1b230f49934ea50c7da4825ca9371f8e0ea75699ac307c10e70d77f6','3075ca5e2eafcb6cb1a456118b671c88bbdd9a94b00dd66925ec9d146feead31')
assert hashlib.sha256(cache.read_bytes()).hexdigest() == '2aa59302a5ab2fb5a7c16fc770bbbdb09d28efb989302838a7c7d1aad1abf937'
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.path.insert(0,str(runtime))
import train as tr
import extra_stream as es

tok=tr.M.CopyTikTok.load(str(cache)); tag=tr.ToolArgsTokenTagger(tok)
info=es.auto_discover_subsets('/data/train')

def panel():
    labels=[]; seen=0
    for rank in (1,6):
        reader=es.ExtraWindowStream('/data/train',tok,tag,rank=rank,world=8,discovered_info=info,seed=31337)
        for source in sorted(k for k,_ in info['weights']):
            it=reader._iter_subset_docs(source)
            try:
                for _ in range(6):
                    ids=reader._encode_one(next(it))
                    if len(ids) and ids[-1]==tok.eos_id: ids=ids[:-1]
                    labels.append(tag.tag_session_slice(ids,0,len(ids)))
            finally: it.close()
        seen+=reader.docs_read
    return labels,seen

def verify(labels):
    h=hashlib.sha256(b''.join(hashlib.sha256(a).digest() for a in labels)).hexdigest()
    assert h=='d48d952a01c141fe3d4986bdb7ee9b3ba24e106f83f727bd4568d1fc0dbab415'
    return h

verify(panel()[0]); c=time.process_time(); w=time.perf_counter()
labels,seen=panel(); wall=time.perf_counter()-w; cpu=time.process_time()-c
record=dict(train_sha256=pin,wall=wall,cpu=cpu,docs_read=seen,accepted=len(labels),positions=sum(map(len,labels)),sha256=verify(labels))
with out.open('x') as f: json.dump(record,f); f.write('\n')
