"""Hold optimizer batch and masks fixed; compare per-window and per-update normalization."""
import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0,str(Path(__file__).parent))
from probe_native_windows import Codec, fit_model, measure, samples


def scales(masks, weight, grouped):
    # Each microbatch initially returns sum(w*CE)/sum(w). Weight those means
    # by the fraction of the group denominator for the desired objective.
    mass = torch.tensor([m.numel()+(weight-1)*int(m.sum()) for m in masks],dtype=torch.float64).reshape(-1,4)
    s = mass/mass.sum(1,keepdim=True) if grouped else torch.full_like(mass,0.25)
    torch.testing.assert_close(s.sum(1),torch.ones_like(s[:,0]))
    return s.flatten().tolist()


def main():
    arms = {'uniform':(1.,False),'window':(1.5,False),'group':(1.5,True)}
    p = argparse.ArgumentParser()
    p.add_argument('--seeds',nargs='+',type=int,default=[5605,5606,5607]); p.add_argument('--arms',nargs='+',choices=arms,default=list(arms))
    p.add_argument('--fresh',action='store_true',help='exclude all 40 repos from the original fit and probe panel')
    args=p.parse_args(); torch.set_num_threads(1)
    codec=Codec(); masks,session=[],[]
    excluded=samples(codec,width=128)[3] if args.fresh else set()
    fit,probe,nbytes,seen=samples(codec,width=128,natural_probe=session,natural_masks=masks,exclude=excluded)
    assert seen.isdisjoint(excluded) and len(seen)==40
    ntok=sum(len(x)-s for x,s in probe)
    print(json.dumps(dict(excluded_repos=len(excluded),fit_windows=len(fit),updates=len(fit)//4,probe_repos=len(session),arg_bytes=nbytes)),flush=True)
    for seed in args.seeds:
        order=torch.randperm(len(fit),generator=torch.Generator().manual_seed(seed)).tolist()
        data=[fit[i][0] for i in order]; ordered=[masks[i] for i in order]
        for arm in args.arms:
            w,g=arms[arm]; s=scales(ordered,w,g)
            model=fit_model(data,seed,w,vocab=codec.tok.get_vocab_size(),target_masks=ordered,accumulate=4,window_scales=s)
            effective=sum(v*w*int(m.sum())/(m.numel()+(w-1)*int(m.sum())) for v,m in zip(s,ordered))/(len(fit)//4)
            print(json.dumps(dict(seed=seed,arm=arm,arg_bpb=measure(model,probe)*ntok/nbytes,
                                  session_bpt=measure(model,session),arg_weight_share=effective)),flush=True)
            del model


if __name__=='__main__':
    main()
