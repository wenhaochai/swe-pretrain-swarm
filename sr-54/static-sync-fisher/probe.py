"""Observe only collectives inside the optimizer's weight synchronization."""
import json
import os
from pathlib import Path
import sys
import time

recipe=Path(sys.argv.pop(1)); trace=Path(sys.argv.pop(1))
sys.path.insert(0,str(recipe)); import train
rows=[]
optim=train.OZ.ShardedSplitMuonH
sync=optim.sync_fp32_to_model


def observed(self,*args,**kwargs):
    gather=train.dist.all_gather_into_tensor; shapes=[]
    def counted(out,src,*a,**kw):
        shapes.append([list(src.shape),list(out.shape)])
        return gather(out,src,*a,**kw)
    train.dist.all_gather_into_tensor=counted
    wall=time.perf_counter_ns()
    try: value=sync(self,*args,**kwargs)
    finally: train.dist.all_gather_into_tensor=gather
    rows.append(dict(ema=kwargs.get('use_ema',False),gathers=shapes,
                     result=None if value is None else list(value.shape),wall_ms=(time.perf_counter_ns()-wall)/1e6))
    return value


optim.sync_fp32_to_model=observed
train.main()
with (trace/('rank'+os.environ['RANK']+'.json')).open('x') as f: json.dump(rows,f)
