"""Time exact category lookup alternatives; never retain TRAIN text or fitted state."""
import inspect
import json
from pathlib import Path
import statistics
import sys
import textwrap
from time import perf_counter_ns

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'data-v2-control15/recipe'))
import train as r


def candidate_fn():
    fn=textwrap.dedent(inspect.getsource(r.ToolArgsTokenTagger.tag_session_slice))
    start=fn.index('        arg_keys ='); end=fn.index('        cat_slice =',start)
    fn=fn[:start]+'''        _, first, groups, counts = np.unique(bg_canon, return_index=True, return_inverse=True, return_counts=True)
        groups = groups.reshape(-1)
        arg_groups = groups[i_arg]
        full_cat[arg_pos[first[arg_groups] < i_arg]] = 7
        last = np.full(len(first), -1, dtype=np.int64)
        np.maximum.at(last, arg_groups, i_arg)
        source = (np.arange(n_ids - 1) < last[groups]) & (counts[groups] <= 24)
        src_tok_mask = np.zeros(n_ids, dtype=bool)
        src_tok_mask[:-1] = source
        src_tok_mask[1:] |= source
'''+fn[end:]; ns={};exec(fn,r.__dict__,ns);return ns['tag_session_slice']


def run():
    toks,off=r.load_source_tokens('/data/train'); dec=r.SourceDecoder('/data/tokenizer/tokenizer.json'); sample=np.random.default_rng(5236).permutation(len(off))[:128]
    fit,docs=np.split(sample,[64]);tok=r.fit_copy_tokenizer(toks,off[fit],dec,8192,64,52,max_mb=4.);tag=r.ToolArgsTokenTagger(tok); assert tag.enabled
    funcs=[r.ToolArgsTokenTagger.tag_session_slice,candidate_fn()]
    for panel,indices in enumerate(np.split(docs,2)):
        totals=np.zeros(2);cats=np.zeros(9,dtype=np.int64);wins=0
        for j,i in enumerate(indices):
            text,bos,_=dec.decode_body(toks,*map(int,off[i]));ids=np.asarray(([tok.bos_id] if bos else [])+tok.encode(text),dtype=np.int64)
            original=funcs[0](tag,ids,0,len(ids));assert np.array_equal(original,funcs[1](tag,ids,0,len(ids)));cats+=np.bincount(original,minlength=9)
            times=[[],[]]
            for rep in range(3):
                for k in ((0,1) if (rep+j)%2==0 else (1,0)):
                    start=perf_counter_ns();arr=funcs[k](tag,ids,0,len(ids));times[k].append(perf_counter_ns()-start);assert np.array_equal(arr,original)
            med=np.array([statistics.median(t) for t in times]);totals+=med;wins+=int(med[1]<med[0])
        assert all(cats[k]>0 for k in (6,7,8));print(json.dumps(dict(panel=panel,docs=len(indices),tokens=int(cats.sum()),categories=cats.tolist(),faster_docs=wins,seconds=(totals/1e9).tolist(),ratio=totals[1]/totals[0])),flush=True)


if __name__=='__main__':run()
