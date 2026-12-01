"""Execute only hash-checked preprocessing definitions. No model or judge execution."""
import ast, base64, collections, hashlib, json, os, re, shutil, sys, tempfile, time
from pathlib import Path
from statistics import median
from types import SimpleNamespace
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent));from thread_encoder import encode_array_batch
ref,alt,data=map(lambda x:Path(x).resolve(),sys.argv[1:]);os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:2])

def defs(path,sha,names,env):
    raw=path.read_bytes();assert hashlib.sha256(raw).hexdigest()==sha
    tree=ast.parse(raw);ns=set(names.split());nodes=[]
    for n in tree.body:
        keys=({n.name} if isinstance(n,(ast.FunctionDef,ast.ClassDef)) else {a.id for a in ast.walk(n.targets[0]) if isinstance(a,ast.Name)} if isinstance(n,ast.Assign) else set())
        if keys & ns:nodes.append(n);ns-=keys
    assert not ns;tree.body=nodes;exec(compile(tree,str(path),'exec'),env);return SimpleNamespace(**env)
M=defs(ref/'model.py','635fc9824035a909359bd4e866ac5114c01a0e883997902a88d500928bfd3bfb','BOS_ID EOS_ID ISO_HOMO_COPY_BPE_PAT CopyTikTok',dict(np=np,json=json,base64=base64));env=globals().copy()
names='CANONICAL_SPECIALS _RE_REPO_PATH_STR _bytes_to_unicode _hash64_nonzero _extract_repo_hash_str SourceDecoder fit_copy_tokenizer _pick_retok_dir retokenize_corpus_parallel load_source_tokens'
a=defs(ref/'train.py','e987c721061179f44f8eb676f4cf5830fa4f11d67c54eeafa97c4b6dcd5506ed',names,env.copy());b=defs(alt,'4a68bb8bc711a3fdc3154a49d61c590a0ec5acb8a410278bf901b52d37c7c410',names,env.copy());assert 'encode_array_batch' not in a.retokenize_corpus_parallel.__code__.co_names and 'encode_array_batch' in b.retokenize_corpus_parallel.__code__.co_names
src,off=a.load_source_tokens(data/'train');dec=a.SourceDecoder(str(data/'tokenizer/tokenizer.json'));tok=a.fit_copy_tokenizer(src,off,dec,4096,32,5657,slice_toks=1024,max_mb=4.)
texts=['','🐈\n漢','\ud800','\udc00',*tok.special_tokens,' '.join(tok.special_tokens)];assert all(np.array_equal(u,v) for u,v in zip(tok.encode_batch(texts,2),encode_array_batch(tok,texts,2),strict=True))
rows=[]
for seed in (56,57):
    idx=np.sort(np.random.default_rng(seed).choice(len(off),72,replace=False));parts=[src[l:h] for l,h in off[idx]];local=np.concatenate(parts);edges=np.cumsum([0]+list(map(len,parts)));offsets=np.stack([edges[:-1],edges[1:]],1);oracle=None;pairs=[]
    for i in range(4):
        pair=[None,None]
        for k in ((i+seed)%2,(i+seed+1)%2):
            args=SimpleNamespace(max_steps=1,seq_len=512,batch=1,out='/tmp');t=time.perf_counter();ids,ofs,indices,tmp,st=(a,b)[k].retokenize_corpus_parallel(local,offsets,dec,tok,args,0,1,False);pair[k]=time.perf_counter()-t
            assert st['threads_per_rank']==2 and np.array_equal(indices,np.arange(len(idx))) and int(ofs[-1,1])==len(ids);sig=(hashlib.sha256(ids).hexdigest(),ofs.tolist(),indices.tolist());total=len(ids)
            if oracle is None:oracle=sig
            assert sig==oracle;del ids
            path=Path(tmp);assert path.name.startswith('nanotb_retok_') and list(path.iterdir())==[path/'merged.u16'];(path/'merged.u16').unlink();path.rmdir()
        pairs.append(pair)
    rows.append(dict(seed=seed,docs=len(idx),tokens=total,seconds=pairs,ratio=median(u/v for u,v in pairs)));print('finished',seed,file=sys.stderr,flush=True)
print(json.dumps(dict(fixtures=len(texts),rows=rows),indent=2))
