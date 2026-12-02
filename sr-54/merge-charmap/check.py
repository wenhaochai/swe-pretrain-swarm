"""Capture actual BPE merges from a new fit; time reconstruction only."""
import inspect
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

here = Path(__file__).resolve().parent
sys.path[:0] = [str(here), str(here.parent/'system-role-worker/recipe'), '/task']
from merge_ranks import merge_ranks
import train as T


def main():
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:6])
    src = inspect.getsource(T.fit_copy_tokenizer)
    block = src[src.index('    mergeable_ranks ='):src.index('    special_map =')]
    ns = {}; exec('def baseline(merges,n_bpe,u2b):\n'+block.replace('rt["model"]["merges"]','merges')+'    return mergeable_ranks', ns)
    base = ns['baseline']; u2b = T._bytes_to_unicode()
    for cap in (256,257,260,32768):
        merges = [('a','b'),['a','b'],'ab c',['Ā','Ġ'],['Ġ','Ġ']]
        assert list(base(merges,cap,u2b).items())==list(merge_ranks(merges,cap,u2b).items())
    # Instrument only the local fit to retain the parsed merge list for repeated timings.
    g = dict(T.__dict__); exec(src.replace(block,block+'    capture.append((rt["model"]["merges"], n_bpe))\n'),g)
    g['capture']=[]
    toks,offs=T.load_source_tokens('/data/train'); dec=T.SourceDecoder('/data/tokenizer/tokenizer.json')
    hold=set(map(int,np.random.default_rng((0,9911)).choice(len(offs),size=min(128,len(offs)//8),replace=False)))
    codec=g['fit_copy_tokenizer'](toks,offs,dec,32768,2800,0,exclude_src_set=hold,slice_toks=4096,max_mb=48,tc_frac=.1)
    (merges,cap),=g['capture']; ref=list(codec.mergeable_ranks.items()); assert codec.vocab_size==32768 and codec.system_bodies
    for i in range(12):
        for j in (i%2,1-i%2):
            fn=(base,merge_ranks)[j]; w=time.perf_counter(); c=time.process_time(); result=fn(merges,cap,u2b)
            cpu=time.process_time()-c; wall=time.perf_counter()-w
            assert list(result.items())==ref
            del result
            print(json.dumps(dict(pair=i,arm=j,entries=len(ref),merges=len(merges),cpu=cpu,wall=wall)),flush=True)


if __name__=='__main__': main()
