"""Vary targeted-window frequency at fixed 128-token update budget, train only."""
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
    fit, probe, nbytes, _ = samples(codec, width=128, natural_probe=session)
    ntok = sum(len(x)-s for x,s in probe)
    print(json.dumps(dict(train_repos=len(fit), probe_repos=len(session), arg_tokens=ntok,
                          arg_bytes=nbytes, session_tokens=sum(len(x)-s for x,s in session))),flush=True)
    # Every four updates, half replaces one opening and one interior at exactly
    # the same positions as full; the other two retain their natural window.
    for seed in (5605,5606,5607):
        order = torch.randperm(len(fit),generator=torch.Generator().manual_seed(seed)).tolist()
        for arm, pattern in [('natural',(0,0,0,0)), ('half',(1,0,0,2)), ('full',(1,2,1,2))]:
            data = [fit[j][pattern[i%4]] for i,j in enumerate(order)]
            assert len(data) == 24 and all(len(x)==128 for x,_ in data)
            model = fit_model(data,seed,1.,vocab=codec.tok.get_vocab_size())
            print(json.dumps(dict(seed=seed,arm=arm,arg_bpb=measure(model,probe)*ntok/nbytes,
                                  session_bits_per_token=measure(model,session))),flush=True)
            del model


if __name__ == '__main__':
    main()
