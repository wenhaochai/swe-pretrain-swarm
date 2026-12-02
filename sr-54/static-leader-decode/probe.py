"""External rank-local pre-CUDA setup observer; no new barriers or per-step I/O."""
import json
import os
from pathlib import Path
import sys
import time

recipe=Path(sys.argv.pop(1)); trace=Path(sys.argv.pop(1))
sys.path.insert(0,str(recipe)); import train
rows={'decoder':[],'setup':[]}


def observe(fn,key):
    def wrapped(*a,**kw):
        wall,cpu=time.perf_counter_ns(),time.process_time_ns(); value=fn(*a,**kw)
        rows[key].append([(time.perf_counter_ns()-wall)/1e6,(time.process_time_ns()-cpu)/1e6]); return value
    return wrapped


train.SourceDecoder.__init__=observe(train.SourceDecoder.__init__,'decoder')
train.run_pre_cuda_fused_setup=observe(train.run_pre_cuda_fused_setup,'setup')
train.main()
with (trace/('rank'+os.environ['RANK']+'.json')).open('x') as f: json.dump(rows,f)
