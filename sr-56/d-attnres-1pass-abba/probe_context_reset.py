"""Paired context-length test: identical targets and 256-token eval for both training contexts."""
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).parent))
from probe_native_windows import Codec, fit_model, measure, samples


def main():
    torch.set_num_threads(1)
    codec = Codec()
    session = []
    fit, probe, size, _ = samples(codec, width=256, natural_probe=session, byte_range=(1024,4096))
    ntok = sum(len(x)-s for x,s in probe)
    print(json.dumps(dict(repos=len(session), arg_tokens=ntok, arg_bytes=size,
                          session_tokens=sum(len(x)-s for x,s in session))), flush=True)
    for seed in (5605,5606,5607):
        order = torch.randperm(len(fit),generator=torch.Generator().manual_seed(seed)).tolist()
        for arm, pattern in [('half',(1,0,0,2)), ('full',(1,2,1,2))]:
            data = [fit[j][pattern[i%4]] for i,j in enumerate(order)]
            for reset in (True,False):
                model = fit_model(data,seed,1.,vocab=codec.tok.get_vocab_size(),midpoint=128,reset=reset)
                print(json.dumps(dict(seed=seed,arm=arm,train_context=128 if reset else 256,
                                      arg_bpb=measure(model,probe)*ntok/size,
                                      session_bpt=measure(model,session))), flush=True)
                del model


if __name__ == '__main__':
    main()
