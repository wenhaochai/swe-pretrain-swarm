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
M=defs(ref/'model.py','635fc9824035a909359bd4e866ac5114c01a0e883997902a88d500928bfd3bfb','BOS_ID EOS_ID ISO_HOMO_COPY_BPE_PAT CopyTikTok _RE_GUTTER_BYTES rfc8259_escape_bytes build_transducer_conjugate_tables',dict(np=np,json=json,base64=base64,os=os,re=re));env=globals().copy()
names='CANONICAL_SPECIALS _RE_REPO_PATH_STR _bytes_to_unicode _hash64_nonzero _extract_repo_hash_str SourceDecoder fit_copy_tokenizer _pick_retok_dir retokenize_corpus_parallel load_source_tokens THINK_B TOOL_B ARGS_B ToolArgsTokenTagger pretag_corpus_parallel probe_corpus_adaptation _find_first_asst_pos compute_prompt_hashes_and_shards pick_unseen_holdout_docs compute_selection_plan'
a=defs(ref/'train.py','e987c721061179f44f8eb676f4cf5830fa4f11d67c54eeafa97c4b6dcd5506ed',names,env.copy());b=defs(alt,'4a68bb8bc711a3fdc3154a49d61c590a0ec5acb8a410278bf901b52d37c7c410',names,env.copy());assert 'encode_array_batch' not in a.retokenize_corpus_parallel.__code__.co_names and 'encode_array_batch' in b.retokenize_corpus_parallel.__code__.co_names
src,off=a.load_source_tokens(data/'train');dec=a.SourceDecoder(str(data/'tokenizer/tokenizer.json'))
args=SimpleNamespace(max_steps=0,retok_max_s=1e6,out=str(shared),w_tc_shell=.36,w_reply=.28,anneal_min=.15,w_args=1.)

def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()

rows=[]
for seed in (56,57):
    rng=np.random.default_rng(seed);selected=rng.choice(len(off),128,replace=False)
    parts=[src[lo:min(hi,lo+8192)] for lo,hi in off[selected]]
    local=np.concatenate(parts);edges=np.cumsum([0]+list(map(len,parts)));offsets=np.column_stack((edges[:-1],edges[1:]))
    oracle=None;pairs=[]
    for block in range(3):
        pair=[None,None]
        for k in ((seed+block)%2,(seed+block+1)%2):
            mod=(a,b)[k];path=shared/f'tok-{seed}-{block}-{k}.json';assert not path.exists() if rank==0 else True
            dist.barrier();start=time.perf_counter()
            if rank==0:
                tok=mod.fit_copy_tokenizer(local,offsets,dec,4096,32,seed,slice_toks=1024,max_mb=4.);tok.save(str(path))
            dist.barrier()
            if rank==1:tok=M.CopyTikTok.load(str(path))
            t1=time.perf_counter()
            ids,ofs,indices,tmp,st=mod.retokenize_corpus_parallel(local,offsets,dec,tok,args,rank,2,True)
            t2=time.perf_counter()
            tag=mod.ToolArgsTokenTagger(tok);cats,_=mod.pretag_corpus_parallel(ids,ofs,tag,tok.eos_id,tmp,rank,2,True)
            probe=mod.probe_corpus_adaptation(cats,ofs,args);t3=time.perf_counter()
            pkg=None
            if rank==0:
                ph,sh,shard,nprompt,nshard=mod.compute_prompt_hashes_and_shards(ids,ofs,tag,16,seed+1000)
                hold=mod.pick_unseen_holdout_docs(ofs,None,ph,6,seed,32768)
                pi,repos,sel=mod.compute_selection_plan(ofs,None,ph,set(hold),32768,True,.88,.5,.35,.30)
                pkg=(sh,shard,nprompt,nshard,hold,pi,repos,sel)
            box=[pkg];dist.broadcast_object_list(box,src=0);end=time.perf_counter();pkg=box[0]
            assert st['cal_mb_s_per_rank']>0 and np.array_equal(indices,np.arange(128)) and len(pkg[4])==6
            sig=(hashlib.sha256(path.read_bytes()).hexdigest(),digest(ids),digest(cats),digest(ofs),digest(indices),digest(probe[0]),probe[1:],*[digest(pkg[i]) for i in (0,1,5,6)],pkg[2:5],pkg[7])
            assert oracle is None or sig==oracle;oracle=sig
            timing=dict(total=end-start,fit=t1-start,retok=t2-t1,pretag_probe=t3-t2,plan=end-t3)
            both=[None,None];dist.all_gather_object(both,(timing,sig));assert both[0][1]==both[1][1];pair[k]=[x[0] for x in both];total=len(ids);del ids,cats
            if rank==0:
                root=Path(tmp);assert root.name.startswith('nanotb_retok_') and {x.name for x in root.iterdir()}=={'merged.u16','merged_cats.u8'}
                for name in ('merged.u16','merged_cats.u8'):(root/name).unlink()
                root.rmdir()
        pairs.append(pair)
    rows.append(dict(seed=seed,docs=len(selected),positions=total,rank_seconds=pairs,probe_counts=probe[0].tolist()))
if rank==0:(shared/'results.json').write_text(json.dumps(dict(rows=rows),indent=2)+'\n')
dist.destroy_process_group()
