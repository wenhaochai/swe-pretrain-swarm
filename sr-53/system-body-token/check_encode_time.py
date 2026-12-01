"""Paired train-only encoding benchmark, not an end-to-end timing estimate."""
import sys,time,statistics
import numpy as np
sys.path.insert(0,sys.argv[1]); import train as tr
src,off=tr.load_source_tokens('/data/train'); d=tr.SourceDecoder('/data/tokenizer/tokenizer.json')
t=tr.fit_copy_tokenizer(src,off[:512],d,32768,256,0,max_mb=4.)
docs=[d.decode_body(src,*map(int,off[i]))[0] for i in np.random.default_rng(5303).choice(np.arange(576,len(off)),96,replace=False)]
base=lambda s:t._enc.encode(s,allowed_special='all'); macro=t.encode
for fn in (base,macro):
    for s in docs[:6]: fn(s)
times=[[],[]]; lens={}
for order in [(0,1),(1,0),(1,0),(0,1)]:
    for j in order:
        fn=(base,macro)[j]; start=time.perf_counter(); lens[j]=sum(len(fn(s)) for s in docs); times[j].append(round(time.perf_counter()-start,5))
print('bytes',sum(len(s.encode()) for s in docs),'tokens',lens,'seconds [base,macro]',times,'median time ratio',statistics.median(times[1])/statistics.median(times[0]))
