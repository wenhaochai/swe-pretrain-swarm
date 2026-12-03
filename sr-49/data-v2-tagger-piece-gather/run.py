"""Exact category tagging with a TRAIN-tokenizer-built table of byte objects."""
import contextlib
import inspect
import json
from pathlib import Path
import sys
import textwrap
from time import perf_counter
from types import MethodType,SimpleNamespace
from unittest.mock import patch
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'data-ref-v2-15m/recipe'));import train as t

def gather(tag):
    start=perf_counter();tag.pieces=np.asarray(tag.pb,dtype=object);cost=perf_counter()-start
    assert all(a is b for a,b in zip(tag.pieces,tag.pb,strict=True))
    src=textwrap.dedent(inspect.getsource(type(tag).tag_session_slice));line='b"".join(pb[int(t)] for t in body_ids)';assert src.count(line)==1
    ns={};exec(compile(src.replace(line,'b"".join(self.pieces[body_ids].tolist())'),'<trusted tagger variant>','exec'),t.__dict__,ns)
    return MethodType(ns['tag_session_slice'],tag),cost

def main():
    root='/data/train';info=t.ES.auto_discover_subsets(root);ids,off=t.load_source_tokens(root);dec=t.SourceDecoder('/data/tokenizer/tokenizer.json')
    with contextlib.redirect_stdout(sys.stderr):tok=t.fit_copy_tokenizer(ids,off,dec,target_vocab=32768,fit_docs=2800,seed=0,max_mb=48,extra_gz_paths=list(info['paths'].values()))
    tag=t.ToolArgsTokenTagger(tok);fast,setup=gather(tag);s=t.ES.ExtraWindowStream(root,tok,tag,rank=0,world=8,discovered_info=info);sched={}
    def capture(*,args,**kwargs):
        w,subs=args;sched[w]=subs;return SimpleNamespace(start=lambda:None)
    with patch.object(t.ES.threading,'Thread',capture):assert s.start()
    docs=[]
    for w,subs in sorted(sched.items()):
        its={sub:s._iter_subset_docs(sub) for sub in set(subs)}
        for i in range(16):
            v=s._encode_one(next(its[subs[(i+w)%len(subs)]]));assert v[-1]==tok.eos_id;docs.append(v[:-1])
    assert len(docs)==32 and tag.enabled;rows=[];ref=None
    for name,fn in [('stock',tag.tag_session_slice),('gather',fast),('gather',fast),('stock',tag.tag_session_slice)]:
        start=perf_counter();out=[fn(v,0,len(v)) for v in docs];elapsed=perf_counter()-start
        if ref is None:ref=out
        else:assert all(np.array_equal(x,y) for x,y in zip(ref,out,strict=True))
        rows.append(dict(mode=name,seconds=elapsed))
    cats=sum((np.bincount(x,minlength=9) for x in ref),np.zeros(9,dtype=np.int64));assert cats[6] and cats[7] and cats[8];ratios=[rows[i]['seconds']/rows[j]['seconds'] for i,j in [(1,0),(2,3)]]
    print(json.dumps(dict(docs=len(docs),tokens=int(cats.sum()),categories=cats.tolist(),rows=rows,ratios=ratios,table_setup_s=setup,table_pointer_bytes=tag.pieces.nbytes,gate=max(ratios)<1,scope='Warm serial full-doc CPU tagger on rank-zero accepted extra TRAIN prefix. Excludes tokenizer fitting, encoding, retrieval, IPC and GPU. No archive changes.'),indent=2))

if __name__=='__main__':main()
