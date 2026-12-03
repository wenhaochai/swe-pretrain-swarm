"""Counterbalanced adjacent producer pairs on previously untimed rank prefixes."""
import contextlib
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('producer',HERE.parent/'data-v2-gather-producer/run.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);t=m.t

def main():
    root='/data/train';info=t.ES.auto_discover_subsets(root);ids,off=t.load_source_tokens(root);dec=t.SourceDecoder('/data/tokenizer/tokenizer.json')
    with contextlib.redirect_stdout(sys.stderr):tok=t.fit_copy_tokenizer(ids,off,dec,target_vocab=32768,fit_docs=2800,seed=0,max_mb=48,extra_gz_paths=list(info['paths'].values()))
    tag=t.ToolArgsTokenTagger(tok);stock=tag.tag_session_slice;fast,_=m.g.gather(tag);rows=[]
    for rank,w in ((2,0),(2,1),(3,1),(3,0)):
        order=('stock','gather') if not len(rows)%2 else ('gather','stock');first=None;pair={};ref=None
        for mode in order:
            tag.tag_session_slice=stock if mode=='stock' else fast;win,row=m.p.profile(info,tok,tag,w,ref,rank)
            if first is None:first=win;ref=row
            else:assert all(np.array_equal(x,y) for a,b in zip(first,win,strict=True) for x,y in zip(a,b,strict=True))
            pair[mode]=row
        rows.append(dict(rank=rank,worker=w,first=order[0],**pair))
    totals={k:{field:sum(r[k][field] for r in rows) for field in ('total_s','thread_cpu_s')} for k in ('stock','gather')};wins=sum(r['gather']['total_s']<r['stock']['total_s'] for r in rows)
    print(json.dumps(dict(rows=rows,totals=totals,wins=wins,gate=wins>=3 and totals['gather']['total_s']<totals['stock']['total_s'],scope='Serial CPU workers on fresh rank 2/3 prefixes, exact packed arrays. Thread CPU excludes other threads. No GPU, backpressure, or dev score.'),indent=2))

if __name__=='__main__':main()
