"""Reduction-only length control: independent synthetic state contributions, not kernel VJPs."""
import sys
from pathlib import Path
import json
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from one_query_bwd import reduce_terms,errors,torch


if __name__=='__main__':
    torch.set_num_threads(1); rng=np.random.default_rng(5657)
    xs=[rng.standard_normal((513,1024),dtype=np.float32) for _ in range(5)]
    for n in (127,128,129,130,136,255,256,257,513):
        arms=reduce_terms([x[:n] for x in xs],np.float32(1024**-.5))
        print(json.dumps(dict(n=n,d=1024,states=5,flat_vs_grouped={order:errors(arms[order+'-grouped'],arms[order+'-flat']) for order in ('states-before-rows','rows-before-states')})),flush=True)
