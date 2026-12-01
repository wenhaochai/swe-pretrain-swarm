"""Fit three matched residuals on the same frozen seed-173 TRAIN fixture."""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from compare import compact,diverse,twenty
from replicate import with_trunk,measure
import pair


def run(m,data,fit,conf):
    prior=json.loads((HERE.parent/'sr-45-copy-depth/replicate.json').read_text())['caps']['1024']
    comparisons={};pair.old=compact
    for name,module in [('plain20',twenty()),('diverse',diverse)]:
        pair.new=module
        v=measure(m,data,fit,conf,1024); comparisons[name]=v
        assert v['base_bpb']==prior['base_bpb']
        assert all(x['extra_nats_old']==y['extra_nats_new'] for x,y in zip(v['results'],prior['results']))
    full,alt=comparisons.values();den=math.log(2)*sum(d['bytes'] for d in alt['confirmation']);difference=[]
    for a,b in zip(full['results'],alt['results']):
        nats=np.array(b['extra_nats_new'])-a['extra_nats_new'];difference.append(dict(start=a['start'],delta=nats.sum()/den,better_sessions=int((nats<0).sum())))
    return dict(vs_plain10=comparisons,diverse_minus_plain20=difference)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--report',type=Path,required=True);a=p.parse_args();r,meta=with_trunk(run)
    with a.report.open('x') as f:json.dump(dict(results=r,fixture=meta),f,indent=2,allow_nan=False);f.write('\n')
