"""Paired context-length test: identical targets and 256-token eval for both training contexts."""
import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).parent))
from probe_native_windows import Codec, fit_model, measure, samples


def main():
    patterns = {'natural':(0,0,0,0), 'half':(1,0,0,2), 'full':(1,2,1,2)}
    parser = argparse.ArgumentParser()
    parser.add_argument('--arms', nargs='+', choices=patterns, default=list(patterns))
    parser.add_argument('--seeds', nargs='+', type=int, default=[5605,5606,5607])
    parser.add_argument('--contexts', nargs='+', type=int, choices=(128,256), default=[128,256])
    args = parser.parse_args()
    torch.set_num_threads(1)
    codec = Codec()
    session = []
    fit, probe, size, _ = samples(codec, width=256, natural_probe=session, byte_range=(1024,4096))
    ntok = sum(len(x)-s for x,s in probe)
    print(json.dumps(dict(repos=len(session), arg_tokens=ntok, arg_bytes=size,
                          session_tokens=sum(len(x)-s for x,s in session))), flush=True)
    for seed in args.seeds:
        order = torch.randperm(len(fit),generator=torch.Generator().manual_seed(seed)).tolist()
        for arm in args.arms:
            pattern = patterns[arm]
            data = [fit[j][pattern[i%4]] for i,j in enumerate(order)]
            for ctx in args.contexts:
                model = fit_model(data,seed,1.,vocab=codec.tok.get_vocab_size(),midpoint=128,reset=(ctx==128))
                print(json.dumps(dict(seed=seed,arm=arm,train_context=ctx,
                                      arg_bpb=measure(model,probe)*ntok/size,
                                      session_bpt=measure(model,session))), flush=True)
                del model


if __name__ == '__main__':
    main()
