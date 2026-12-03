"""Capture deterministic producer prefixes; only aggregate counts leave memory."""
from collections import Counter
import contextlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'data-ref-v1-15m/recipe'));import train as t


def measure(info,tok,tag,rank,T,wid,on_window=None):
    es=t.ES;stream=es.ExtraWindowStream('/data/train',tok,tag,rank=rank,world=8,discovered_info=info,target_T=T,n_workers=2);sched={}
    def capture(*,args,**kwargs):
        i,s=args;sched[i]=s;return SimpleNamespace(start=lambda:None)
    with patch.object(es.threading,'Thread',capture):assert stream.start()
    counts=Counter();dens=[]
    class Sink:
        maxlen=40
        def __len__(self):return 0
        def append(self,w):
            ids,c,e=w;assert len(ids)==len(c)==len(e)==T
            _,cat,v=t.build_dense_targets(ids[None,:],c[None,:],e[None,:],tok.eos_id);args=v&np.isin(cat,[6,7]);nv=int(v.sum());na=int(args.sum());assert 0<=na<=nv<=int(e.sum())<=T
            counts.update(positions=T,eligible=int(e.sum()),valid=nv,args=na);dens.append(na/T)
            if on_window is not None:on_window(ids,c,e)
            if len(dens)==16:stream._stop_evt.set()
    stream._win_q=Sink();stream._producer_loop(wid,sched[wid]);assert stream.wins_produced==len(dens)==16
    return dict(rank=rank,T=T,worker=wid,docs_read=stream.docs_read,docs_kept=stream.docs_kept,**counts,args_per_position=counts['args']/counts['positions'],args_per_valid=counts['args']/counts['valid'],min_window=min(dens),max_window=max(dens))


def main():
    root='/data/train';info=t.ES.auto_discover_subsets(root);ids,offs=t.load_source_tokens(root);dec=t.SourceDecoder('/data/tokenizer/tokenizer.json')
    with contextlib.redirect_stdout(sys.stderr):tok=t.fit_copy_tokenizer(ids,offs,dec,target_vocab=32768,fit_docs=2800,seed=0,max_mb=48,extra_gz_paths=list(info['paths'].values()))
    tag=t.ToolArgsTokenTagger(tok);rows=[measure(info,tok,tag,rank,T,w) for T in (16384,32768) for rank in (0,1) for w in (0,1)]
    print(json.dumps(dict(rows=rows,scope='First 16 extra windows per isolated worker and length, ranks 0/1 of 8, seed-0 TRAIN BPE, no held repo exclusions. Valid means EOS/eligibility mask before category weights. Equal window counts are not realized loader exposure or BPB.'),indent=2))

if __name__=='__main__':main()
