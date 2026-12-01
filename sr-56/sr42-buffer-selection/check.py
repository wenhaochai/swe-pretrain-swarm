"""Execute only hash-checked preprocessing definitions. No model or judge execution."""
import ast, base64, collections, hashlib, json, os, re, shutil, sys, tempfile, time
from pathlib import Path
from statistics import median
from types import SimpleNamespace
import numpy as np
import torch.distributed as dist
from datetime import timedelta
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"sr42-batch-buffer"));from thread_encoder import encode_array_batch
ref,alt,data,shared=map(lambda x:Path(x).resolve(),sys.argv[1:]);rank=int(os.environ['RANK']); assert int(os.environ['WORLD_SIZE'])==2; cpus=sorted(os.sched_getaffinity(0));assert len(cpus)>=4;os.sched_setaffinity(0,cpus[rank*2:rank*2+2]);dist.init_process_group('gloo',init_method=(shared/'store').as_uri(),rank=rank,world_size=2,timeout=timedelta(minutes=3))

def defs(path,sha,names,env):
    raw=path.read_bytes();assert hashlib.sha256(raw).hexdigest()==sha
    tree=ast.parse(raw);ns=set(names.split());nodes=[]
    for n in tree.body:
        keys=({n.name} if isinstance(n,(ast.FunctionDef,ast.ClassDef)) else {a.id for a in ast.walk(n.targets[0]) if isinstance(a,ast.Name)} if isinstance(n,ast.Assign) else set())
        if keys & ns:nodes.append(n);ns-=keys
    assert not ns;tree.body=nodes;exec(compile(tree,str(path),'exec'),env);return SimpleNamespace(**env)
M=defs(ref/'model.py','635fc9824035a909359bd4e866ac5114c01a0e883997902a88d500928bfd3bfb','BOS_ID EOS_ID ISO_HOMO_COPY_BPE_PAT CopyTikTok',dict(np=np,json=json,base64=base64,os=os));env=globals().copy()
names='CANONICAL_SPECIALS _RE_REPO_PATH_STR _bytes_to_unicode _hash64_nonzero _extract_repo_hash_str SourceDecoder fit_copy_tokenizer _pick_retok_dir retokenize_corpus_parallel load_source_tokens'
a=defs(ref/'train.py','e987c721061179f44f8eb676f4cf5830fa4f11d67c54eeafa97c4b6dcd5506ed',names,env.copy());b=defs(alt,'4a68bb8bc711a3fdc3154a49d61c590a0ec5acb8a410278bf901b52d37c7c410',names,env.copy());assert 'encode_array_batch' not in a.retokenize_corpus_parallel.__code__.co_names and 'encode_array_batch' in b.retokenize_corpus_parallel.__code__.co_names
src,off=a.load_source_tokens(data/'train');dec=a.SourceDecoder(str(data/'tokenizer/tokenizer.json'));tokpath=shared/'fresh.json'
if rank==0:
    assert not tokpath.exists();tok=a.fit_copy_tokenizer(src,off,dec,4096,32,5657,slice_toks=1024,max_mb=4.);tok.save(str(tokpath))
dist.barrier()
if rank==1:tok=M.CopyTikTok.load(str(tokpath))
rows=[]
for seed in (56,57):
    rng=np.random.default_rng(seed)
    docs=rng.choice(len(off),256,replace=False)
    parts=[]
    for start,end in off[docs]:
        length=min(4096,end-start)
        lo=rng.integers(start,end-length+1)
        parts.append(src[lo:lo+length])
    local=np.concatenate(parts);edges=np.cumsum([0]+list(map(len,parts)))
    offsets=np.column_stack((edges[:-1],edges[1:]))
    for mode,budget in [('floor',0.),('all',1.e6)]:
        n=len(docs) if mode=='all' else round(0.55*len(docs))
        selected=np.linspace(0,len(docs)-1,n,dtype=np.int64)
        h=hashlib.sha256();expected=[0]
        for lo,hi in offsets[selected]:
            text,hb,he=dec.decode_body(local,int(lo),int(hi))
            ids=([tok.bos_id] if hb else [])+tok.encode(text)+([tok.eos_id] if he else [])
            h.update(np.asarray(ids,dtype=np.uint16));expected.append(expected[-1]+len(ids))
        oracle=h.digest();expofs=np.column_stack((expected[:-1],expected[1:]));pairs=[];rates=[]
        for i in range(3):
            pair=[None,None];cal=[None,None]
            for k in ((i+seed)%2,(i+seed+1)%2):
                args=SimpleNamespace(max_steps=0,retok_max_s=budget,out=str(shared))
                dist.barrier();t=time.perf_counter()
                ids,ofs,indices,tmp,st=(a,b)[k].retokenize_corpus_parallel(local,offsets,dec,tok,args,rank,2,True)
                wall=time.perf_counter()-t
                assert st['threads_per_rank']==2 and st['cal_mb_s_per_rank']>0 and st['n_docs']==n
                assert np.array_equal(indices,selected) and np.array_equal(ofs,expofs) and hashlib.sha256(ids).digest()==oracle
                del ids
                both=[None,None];dist.all_gather_object(both,(wall,tmp,st['cal_mb_s_per_rank']))
                assert both[0][1:]==both[1][1:];pair[k]=[v[0] for v in both];cal[k]=both[0][2]
                if rank==0:
                    path=Path(tmp);assert path.name.startswith('nanotb_retok_') and list(path.iterdir())==[path/'merged.u16'];(path/'merged.u16').unlink();path.rmdir()
            pairs.append(pair);rates.append(cal)
        rows.append(dict(seed=seed,mode=mode,docs=n,tokens=expected[-1],rank_seconds=pairs,cal_mb_s=rates,median_paired_ratio=median(max(x)/max(y) for x,y in pairs)))
if rank==0:
    out=shared/'results.json';assert not out.exists();out.write_text(json.dumps(dict(rows=rows),indent=2)+'\n')
dist.destroy_process_group()
