"""Single-session Python-visible allocations at the BPE -> uint16 boundary (not worker RSS)."""
from pathlib import Path
import sys
import tracemalloc

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent/'recipe'), '/task']
import train as T
from bpe_buffer import worker_encoder


def main(root):
    toks,offs=T.load_source_tokens(root/'train')
    dec=T.SourceDecoder(root/'tokenizer/tokenizer.json')
    codec=T.fit_copy_tokenizer(toks,offs,dec,4096,32,5458,slice_toks=1024,max_mb=4)
    d=np.random.default_rng(5459).integers(len(offs))
    s,_,_=dec.decode_body(toks,*map(int,offs[d])); ref=None
    for fn in (codec.encode,worker_encoder(codec)):
        tracemalloc.start(); ids=fn(s); a=np.asarray(ids,dtype=np.uint16)
        peak=tracemalloc.get_traced_memory()[1]; tracemalloc.stop()
        if ref is None:ref=a.copy()
        assert np.array_equal(a,ref)
        print(type(ids).__name__,len(ids),'tokens, traced peak bytes',peak)


if __name__=='__main__': main(Path(sys.argv[1]))
