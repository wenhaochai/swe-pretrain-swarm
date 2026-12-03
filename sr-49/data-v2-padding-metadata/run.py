"""Compare stock extra tails with native EOS stride on matched TRAIN windows."""
from collections import Counter
import contextlib
import importlib.util
import json
from pathlib import Path
import sys
from time import perf_counter_ns
import numpy as np

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('area',HERE.parent/'data-v2-row-area/run.py');area=importlib.util.module_from_spec(spec);spec.loader.exec_module(area);t=area.t

def main():
    measure=area.load('data-extra-packed-density').measure;root='/data/train';info=t.ES.auto_discover_subsets(root);ids,off=t.load_source_tokens(root);dec=t.SourceDecoder('/data/tokenizer/tokenizer.json')
    with contextlib.redirect_stdout(sys.stderr):tok=t.fit_copy_tokenizer(ids,off,dec,target_vocab=32768,fit_docs=2800,seed=0,max_mb=48,extra_gz_paths=list(info['paths'].values()))
    tag=t.ToolArgsTokenTagger(tok);T=32768;rows=[]
    for rank in (4,5,6,7):
        for worker in range(2):
            row=Counter()
            def record(v,c,e):
                row['windows']+=1;pos=int(np.flatnonzero(e)[-1])+1;alt=v.copy();padded=pos<T
                if padded:
                    assert v[pos-1]==tok.eos_id and (v[pos:]==tok.eos_id).all() and not e[pos:].any();alt[pos:]=tok.bos_id;t._pad_tail_2048(alt,pos,T,tok.eos_id);row['padded']+=1;row['tail_tokens']+=T-pos
                assert np.array_equal(alt[:pos],v[:pos]);pairs=[x[None,:] for x in (v,alt)];targets=[t.build_dense_targets(x,c[None,:],e[None,:],tok.eos_id) for x in pairs];(y,cat,ok),(z,cz,oz)=targets;assert np.array_equal(ok,oz) and np.array_equal(cat,cz) and np.array_equal(y[ok],z[ok]);row['valid']+=int(ok.sum());row['args']+=int((ok&np.isin(cat,[6,7])).sum())
                meta=lambda x:t.M.doc_boundaries_and_pos_np(x,eos_id=tok.eos_id);m,n=map(meta,pairs);assert np.array_equal(m[2][:pos],n[2][:pos]) and np.array_equal(m[3][:pos],n[3][:pos]) and np.array_equal(m[0][m[0]<pos],n[0][n[0]<pos]);row['stock_segments']+=len(m[0])-1;row['stride_segments']+=len(n[0])-1
                for i in ((0,1,1,0) if row['windows']%2 else (1,0,0,1)):
                    start=perf_counter_ns();meta(pairs[i]);row[('stock','stride')[i]+'_ns']+=perf_counter_ns()-start
            out=measure(info,tok,tag,rank,T,worker,record);assert out['args']==row['args'] and out['valid']==row['valid'];rows.append(dict(rank=rank,worker=worker,counts=dict(row)))
    total=sum((Counter(r['counts']) for r in rows),Counter());print(json.dumps(dict(rows=rows,totals=dict(total),segment_ratio=total['stride_segments']/total['stock_segments'],cpu_wall_ratio=total['stride_ns']/total['stock_ns'],scope='128 actual emitted 32K TRAIN extra rows, isolated ranks 4..7 worker prefixes. Native padding helper on identical real prefixes. Warm alternating CPU boundary metadata timings twice per variant/row; not a GPU varlen kernel benchmark, trainer wall time, gradient equivalence or BPB.'),indent=2))

if __name__=='__main__':main()
