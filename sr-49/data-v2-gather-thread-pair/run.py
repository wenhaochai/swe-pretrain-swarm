"""Fixed-output two-thread wall time. Do not compare nondeterministic arrival order."""
from concurrent.futures import ThreadPoolExecutor
import contextlib
import importlib.util
import json
from pathlib import Path
import sys
import threading
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('producer',HERE.parent/'data-v2-gather-producer/run.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);t=m.t

def trial(info,tok,tag,rank,ref):
    sched={};T=32768
    def stream():return t.ES.ExtraWindowStream('/data/train',tok,tag,rank=rank,world=8,discovered_info=info,target_T=T,n_workers=2)
    def capture(*,args,**kwargs):
        i,subs=args;sched[i]=subs;return SimpleNamespace(start=lambda:None)
    with patch.object(threading,'Thread',capture):assert stream().start()
    workers=[stream(),stream()];windows=[[],[]];ready=threading.Barrier(3);go=threading.Event()
    def work(i):
        s=workers[i];out=windows[i]
        class Sink:
            maxlen=40
            def __len__(self):return len(out)
            def append(self,x):
                out.append(x)
                if len(out)==16:s._stop_evt.set()
        s._win_q=Sink();ready.wait(20);go.wait(20);s._producer_loop(i,sched[i]);return perf_counter()
    with ThreadPoolExecutor(2) as pool:
        futures=[pool.submit(work,i) for i in range(2)];ready.wait(20);start=perf_counter();go.set();end=max(f.result(timeout=90) for f in futures)
    for i,s in enumerate(workers):
        r=ref[rank,i];assert len(windows[i])==s.wins_produced==16 and (s.docs_read,s.docs_kept)==(r['docs_read'],r['docs_kept']);n=0
        for ids,c,e in windows[i]:
            _,cats,v=t.build_dense_targets(ids[None,:],c[None,:],e[None,:],tok.eos_id);n+=int((v&np.isin(cats,[6,7])).sum())
        assert n==r['args']
    return windows,end-start

def main():
    root='/data/train';info=t.ES.auto_discover_subsets(root);ids,off=t.load_source_tokens(root);dec=t.SourceDecoder('/data/tokenizer/tokenizer.json')
    with contextlib.redirect_stdout(sys.stderr):tok=t.fit_copy_tokenizer(ids,off,dec,target_vocab=32768,fit_docs=2800,seed=0,max_mb=48,extra_gz_paths=list(info['paths'].values()))
    tag=t.ToolArgsTokenTagger(tok);stock=tag.tag_session_slice;fast,_=m.g.gather(tag);old=json.loads((HERE.parent/'data-v2-gather-fresh-ranks/results.json').read_text());ref={(r['rank'],r['worker']):r['stock'] for r in old['rows']};baseline={};rows=[]
    for rank,first in ((2,'stock'),(3,'gather'),(3,'stock'),(2,'gather')):
        times={}
        for mode in (first,'stock' if first=='gather' else 'gather'):
            tag.tag_session_slice=stock if mode=='stock' else fast;wins,times[mode]=trial(info,tok,tag,rank,ref)
            if rank not in baseline:baseline[rank]=wins
            else:assert all(np.array_equal(x,y) for aa,bb in zip(baseline[rank],wins,strict=True) for a,b in zip(aa,bb,strict=True) for x,y in zip(a,b,strict=True))
        rows.append(dict(rank=rank,first=first,**times))
    sums={k:sum(r[k] for r in rows) for k in ('stock','gather')};n=sum(r['gather']<r['stock'] for r in rows);print(json.dumps(dict(rows=rows,sums=sums,wins=n,gate=n>=3 and sums['gather']<sums['stock'],scope='Two concurrent producer loops, shared tokenizer/tagger, independent sinks and stop events. Fixed per-worker quota, not a live queue, GPU step-time or Dev BPB.'),indent=2))

if __name__=='__main__':main()
