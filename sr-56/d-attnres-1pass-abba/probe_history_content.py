"""Separate older-prefix content from truncation at fixed targets, checkpoint and recent context."""
import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0,str(Path(__file__).parent))
from probe_native_windows import Codec, fit_model, measure, samples


def main():
    p=argparse.ArgumentParser(); p.add_argument('--seeds',type=int,nargs='+',default=[5605,5606,5607]); args=p.parse_args()
    torch.set_num_threads(1); codec=Codec(); fit,probe,nbytes,_=samples(codec,width=128)
    # Donors come from the repo-disjoint fitting pool (natural windows only).
    # Never copy any subsequent evaluation target into its prefix.
    short=[]; donor=[]
    for j,(ids,s) in enumerate(probe):
        assert s==64
        short.append((ids[32:],s-32))
        repl=ids.clone(); repl[:32]=fit[j%len(fit)][0][0][:32]; donor.append((repl,s))
        assert torch.equal(repl[32:],short[-1][0]) and torch.equal(ids[s:],short[-1][0][s-32:])
    ntok=sum(len(x)-s for x,s in probe)
    print(json.dumps(dict(tokens=ntok,arg_bytes=nbytes,probe_repos=16,fit_repos=len(fit))),flush=True)
    for seed in args.seeds:
        order=torch.randperm(len(fit),generator=torch.Generator().manual_seed(seed)).tolist()
        data=[fit[j][(1,0,0,2)[i%4]] for i,j in enumerate(order)]
        model=fit_model(data,seed,1.,vocab=codec.tok.get_vocab_size())
        print(json.dumps(dict(seed=seed,**{k:measure(model,v)*ntok/nbytes for k,v in
              [('original',probe),('truncated',short),('replaced',donor)]})),flush=True)


if __name__=='__main__': main()
