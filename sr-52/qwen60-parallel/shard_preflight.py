"""One real production-sized TRAIN shard, no training or persisted fitted artifacts."""
import argparse
import json
import os
from pathlib import Path
import resource
import sys
import tempfile
import time

import numpy as np


def run(data,cap,output):
    sys.path.insert(0,str(Path(__file__).resolve().parent/'recipe'))
    from codec import CopyTikTok
    from data import SourceDecoder,Windows,fit_copy_tokenizer,shard
    start=time.monotonic(); src=np.memmap(data/'train/tokens.bin',mode='r',dtype=np.uint32); off=np.load(data/'train/offsets.npy'); dec=SourceDecoder(str(data/'tokenizer/tokenizer.json'))
    t0=time.monotonic(); tok=fit_copy_tokenizer(src,off,dec,32768,1024,0,slice_toks=2048,max_mb=8)
    with tempfile.TemporaryDirectory(dir='/tmp',prefix='sr52-codec-') as d:
        f=str(Path(d)/'tokenizer.json'); tok.save(f); tok=CopyTikTok.load(f)
    t1=time.monotonic(); assert tok.vocab_size<=65536
    # Count source-token slices as the unmodified shard builder passes them to the decoder.
    class Counter:
        tokens=0
        def decode_body(self,tokens,lo,hi):
            self.tokens+=hi-lo
            return dec.decode_body(tokens,lo,hi)
    counter=Counter(); docs=shard(src,off,counter,tok,0,0,8,4096,cap); t2=time.monotonic()
    assert 0<=cap-counter.tokens<4099 and all(d.dtype==np.uint16 and d.size>=4099 and d.max()<tok.vocab_size for d in docs)
    windows=Windows(docs,tok,701); t3=time.monotonic()
    for _ in range(64):
        x,p=windows.batch(2,4096);assert x.shape==(2,4099) and p.shape==(2,1024) and p.min()>=0 and p.max()+3<x.shape[1] and all(len(np.unique(row))==1024 for row in p)
    result=dict(cap=cap,source_tokens=counter.tokens,rank=0,world_for_shard=8,active_processes=1,seed=0,segments=len(docs),vocab=tok.vocab_size,retokenized_ids=sum(map(len,docs)),array_bytes=sum(d.nbytes for d in docs),source_init_s=t0-start,fit_save_load_s=t1-t0,shard_s=t2-t1,validate_and_windows_s=t3-t2,batch64_s=time.monotonic()-t3,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,affinity=sorted(os.sched_getaffinity(0)))
    with output.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(result,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('data',type=Path);p.add_argument('cap',type=int,choices=(8388608,33554432));p.add_argument('output',type=Path);run(**vars(p.parse_args()))
