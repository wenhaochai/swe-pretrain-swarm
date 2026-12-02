"""Score final parameters vs a four-update tail average of the very same fit."""
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0,str(Path(__file__).parent))
from probe_native_windows import Codec, fit_model, measure, samples


def main():
    torch.set_num_threads(1)
    codec=Codec(); session=[]
    fit,probe,nbytes,_=samples(codec,width=128,natural_probe=session)
    ntok=sum(len(x)-s for x,s in probe)
    print(json.dumps(dict(probe_bytes=nbytes,arg_tokens=ntok,session_tokens=sum(len(x)-s for x,s in session))),flush=True)
    for seed in (5605,5606,5607):
        order=torch.randperm(len(fit),generator=torch.Generator().manual_seed(seed)).tolist()
        data=[fit[j][(1,0,0,2)[i%4]] for i,j in enumerate(order)]
        total={}; steps=[]
        @torch.no_grad()
        def collect(step,model):
            if step<=len(data)-4: return
            steps.append(step)
            for name,p in model.named_parameters():
                if name not in total: total[name]=p.detach().float().clone()
                else: total[name].add_(p.detach())
        model=fit_model(data,seed,1.,vocab=codec.tok.get_vocab_size(),after_update=collect)
        assert steps==[21,22,23,24]
        def score(): return dict(arg_bpb=measure(model,probe)*ntok/nbytes,session_bpt=measure(model,session))
        final=score()
        with torch.no_grad():
            for name,p in model.named_parameters(): p.copy_(total.pop(name).div_(len(steps)))
        assert not total
        print(json.dumps(dict(seed=seed,final=final,average=score())),flush=True)


if __name__=='__main__': main()
