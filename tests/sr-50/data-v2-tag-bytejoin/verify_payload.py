"""Direct, separate-process digest of staged runtime labels, independent of benchmark's source substitution."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

runtime,cache,results=map(Path,sys.argv[1:]); expected=json.loads(results.read_bytes());sys.path.insert(0,str(runtime));import train as tr
import extra_stream as es
assert Path(tr.__file__).resolve()==runtime.resolve()/'train.py';tok=tr.M.CopyTikTok.load(str(cache));tag=tr.ToolArgsTokenTagger(tok);assert tag.pb_obj.dtype==object
info=es.auto_discover_subsets('/data/train'); hashes=[];counts=np.zeros(9,dtype=np.int64)
for rank in [1,6]:
    stream=es.ExtraWindowStream('/data/train',tok,tag,rank=rank,world=8,discovered_info=info,seed=31337)
    for k in sorted(k for k,_ in info['weights']):
        it=stream._iter_subset_docs(k)
        try:
            for _ in range(6):
                ids=stream._encode_one(next(it));ids=ids[:-1] if len(ids) and ids[-1]==tok.eos_id else ids
                cats=tag.tag_session_slice(ids,0,len(ids));hashes.append(hashlib.sha256(cats).digest());counts+=np.bincount(cats,minlength=9)
        finally:it.close()
h=hashlib.sha256(b''.join(hashes)).hexdigest();assert h==expected['category_sha256'] and counts.tolist()==expected['category_counts'];print(h,len(hashes),int(counts.sum()))
