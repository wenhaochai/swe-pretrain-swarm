"""Compare rotary pair masking at two scoring horizons after matched 1024-token training."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import pilot


def main():
    p=argparse.ArgumentParser();p.add_argument('--report',type=Path,required=True);a=p.parse_args();torch.set_num_threads(2)
    tok,crops,confirm=pilot.dataset(1024);pilot.Q.EOS_ID=tok.eos_id;sizes=np.array([r[2] for r in confirm]);assert sizes.tolist()==json.loads((HERE/'result.json').read_text())['bytes']
    full,half=[pilot.arm(tok,crops,confirm,v,context=1024,score_caps=(256,1024)) for v in (False,True)];ix=np.random.default_rng(317).integers(16,size=(10000,16))
    def stats(d):return dict(bpb=d.sum()/sizes.sum(),negative_sessions=int((d<0).sum()),interval=np.quantile(d[ix].sum(1)/sizes[ix].sum(1),[.025,.975]).tolist())
    out=[]
    for step in (64,128):
        def bits(arm,cap):return np.array(next(x['bits'] for x in arm if x['step']==step and x['score_cap']==cap))
        short=bits(half,256)-bits(full,256);long=bits(half,1024)-bits(full,1024)
        out.append(dict(step=step,delta256=stats(short),delta1024=stats(long),interaction=stats(long-short),full_context_effect=stats(bits(full,1024)-bits(full,256)),half_context_effect=stats(bits(half,1024)-bits(half,256))))
    r=dict(train_context=1024,tokens=128*1024,bytes=sizes.tolist(),full=full,half=half,contrasts=out)
    with a.report.open('x') as f:json.dump(r,f,indent=2,allow_nan=False);f.write('\n')


if __name__=='__main__':main()
