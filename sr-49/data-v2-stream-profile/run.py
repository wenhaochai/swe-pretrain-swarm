"""Attribute isolated v2 worker wall time, without timing target validation."""
from collections import Counter
import contextlib
import json
from pathlib import Path
import sys
from time import perf_counter,thread_time
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'data-ref-v2-15m/recipe'));import train as t

def profile(info,tok,tag,wid,ref=None,rank=0):
    T=32768;es=t.ES;s=es.ExtraWindowStream('/data/train',tok,tag,rank=rank,world=8,discovered_info=info,target_T=T,n_workers=2);schedules={}
    def capture(*,args,**kwargs):
        i,sched=args;schedules[i]=sched;return SimpleNamespace(start=lambda:None)
    with patch.object(es.threading,'Thread',capture):assert s.start()
    elapsed=Counter();windows=[];it=s._iter_subset_docs
    def timed_docs(sub):
        docs=it(sub)
        while True:
            start=perf_counter()
            try:text=next(docs)
            except StopIteration:return
            elapsed['retrieve']+=perf_counter()-start;yield text
    def timed(name,fn):
        def run(*args):
            start=perf_counter();value=fn(*args);elapsed[name]+=perf_counter()-start;return value
        return run
    class Sink:
        maxlen=40
        def __len__(self):return len(windows)
        def append(self,w):
            windows.append(w)
            if len(windows)==16:s._stop_evt.set()
    s._win_q=Sink();s._iter_subset_docs=timed_docs;s._encode_one=timed('encode',s._encode_one);s._tag_doc_slice=timed('tag',s._tag_doc_slice)
    cpu=thread_time();start=perf_counter();s._producer_loop(wid,schedules[wid]);total=perf_counter()-start;cpu=thread_time()-cpu;elapsed['other']=total-sum(elapsed.values());assert min(elapsed.values())>=0
    assert len(windows)==s.wins_produced==16
    if ref is not None:assert (s.docs_read,s.docs_kept)==(ref['docs_read'],ref['docs_kept'])
    args=0
    for ids,c,e in windows:
        _,ca,ok=t.build_dense_targets(ids[None,:],c[None,:],e[None,:],tok.eos_id);args+=int((ok&np.isin(ca,[6,7])).sum())
    if ref is not None:assert args==ref['args']
    return windows,dict(worker=wid,total_s=total,thread_cpu_s=cpu,stage_s=dict(elapsed),docs_read=s.docs_read,docs_kept=s.docs_kept,args=args)

def main():
    root='/data/train';info=t.ES.auto_discover_subsets(root);ids,off=t.load_source_tokens(root);dec=t.SourceDecoder('/data/tokenizer/tokenizer.json')
    with contextlib.redirect_stdout(sys.stderr):tok=t.fit_copy_tokenizer(ids,off,dec,target_vocab=32768,fit_docs=2800,seed=0,max_mb=48,extra_gz_paths=list(info['paths'].values()))
    tag=t.ToolArgsTokenTagger(tok);old=json.loads((HERE.parent/'data-extra-packed-density/results.json').read_text());rows=[];first={}
    for i,w in enumerate((0,1,1,0)):
        ref=next(r for r in old['rows'] if (r['rank'],r['worker'],r['T'])==(0,w,32768));windows,row=profile(info,tok,tag,w,ref)
        if i<2:first[w]=windows
        else:assert all(np.array_equal(x,y) for a,b in zip(windows,first[w],strict=True) for x,y in zip(a,b,strict=True))
        rows.append(row)
    total=sum(r['total_s'] for r in rows);share={k:sum(r['stage_s'][k] for r in rows)/total for k in rows[0]['stage_s']}
    print(json.dumps(dict(rows=rows,pooled_wall_share=share,scope='Serialized rank-zero CPU workers, in-memory sink, fixed prefixes replayed. No concurrent training, backpressure, startup tokenizer cost, or H100 step-time measurement.'),indent=2))

if __name__=='__main__':main()
