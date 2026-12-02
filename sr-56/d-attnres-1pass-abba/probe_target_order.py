"""Keep exactly the same windows and within-stream order; vary when targeting occurs."""
import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0,str(Path(__file__).parent))
from probe_native_windows import Codec, fit_model, measure, samples


def schedules(order):
    base=[(j,(1,0,0,2)[i%4]) for i,j in enumerate(order)]
    targeted=[p for p in base if p[1]]; natural=[p for p in base if not p[1]]
    arms=dict(interleaved=base,first=targeted+natural,last=natural+targeted)
    for a in arms.values():
        assert sorted(a)==sorted(base) and [p for p in a if p[1]]==targeted and [p for p in a if not p[1]]==natural
    return arms


def main():
    p=argparse.ArgumentParser(); p.add_argument('--seeds',nargs='+',type=int,default=[5605,5606,5607]); p.add_argument('--arms',nargs='+',choices=('interleaved','first','last'),default=['interleaved','first','last']); args=p.parse_args()
    torch.set_num_threads(1); codec=Codec(); session=[]
    fit,probe,nbytes,_=samples(codec,width=128,natural_probe=session)
    ntok=sum(len(x)-s for x,s in probe)
    print(json.dumps(dict(arg_bytes=nbytes,arg_tokens=ntok,session_tokens=sum(len(x)-s for x,s in session))),flush=True)
    for seed in args.seeds:
        order=torch.randperm(len(fit),generator=torch.Generator().manual_seed(seed)).tolist()
        for arm,seq in schedules(order).items():
            if arm not in args.arms: continue
            model=fit_model([fit[j][k] for j,k in seq],seed,1.,vocab=codec.tok.get_vocab_size())
            print(json.dumps(dict(seed=seed,arm=arm,arg_bpb=measure(model,probe)*ntok/nbytes,
                                  session_bpt=measure(model,session))),flush=True)
            del model


if __name__=='__main__': main()
