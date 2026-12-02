"""Same natural native-token windows and full-softmax Inkling fits; only target weights differ."""
import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0,str(Path(__file__).parent))
from probe_native_windows import Codec, fit_model, measure, samples


def main():
    arms = {'uniform':(1.,False), 'shifted':(1.5,True), 'args':(1.5,False)}
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', nargs='+', type=int, default=[5605,5606,5607])
    parser.add_argument('--arms', nargs='+', choices=arms, default=list(arms))
    args = parser.parse_args()
    torch.set_num_threads(1)
    codec = Codec(); masks, session = [], []
    fit, probe, nbytes, _ = samples(codec,width=128,natural_probe=session,natural_masks=masks)
    ntok = sum(len(x)-s for x,s in probe)
    print(json.dumps(dict(fit_repos=len(fit),probe_repos=len(session),fit_targets=sum(m.numel() for m in masks),
                          fit_arg_targets=sum(int(m.sum()) for m in masks),mixed_windows=sum(bool(m.any() and not m.all()) for m in masks),
                          probe_arg_tokens=ntok,probe_arg_bytes=nbytes,session_tokens=sum(len(x)-s for x,s in session))),flush=True)
    for seed in args.seeds:
        order = torch.randperm(len(fit),generator=torch.Generator().manual_seed(seed)).tolist()
        data = [fit[i][0] for i in order]; ordered_masks = [masks[i] for i in order]
        for arm in args.arms:
            weight,shift = arms[arm]
            model = fit_model(data,seed,weight,shift=shift,vocab=codec.tok.get_vocab_size(),target_masks=ordered_masks)
            print(json.dumps(dict(seed=seed,arm=arm,args_bpb=measure(model,probe)*ntok/nbytes,
                                  session_bpt=measure(model,session))),flush=True)
            del model


if __name__=='__main__':
    main()
