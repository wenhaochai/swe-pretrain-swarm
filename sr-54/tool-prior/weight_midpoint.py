"""Local diagnostic only. Build an unfitted arithmetic midpoint of two aligned models.
Inputs share seed, tokenizer, configuration and training inputs; differ in loss weights.
Write to an empty scratch directory. Never package these checkpoints.
"""
import json
import shutil
import sys
from pathlib import Path

import torch


def main(a,b,out):
    assert out.is_dir() and not any(out.iterdir())
    assert (a/'custom_tok.json').read_bytes()==(b/'custom_tok.json').read_bytes()
    cfg=[json.loads((p/'config.json').read_text()) for p in (a,b)]
    assert cfg[0]['model']==cfg[1]['model'] and not cfg[0]['dyn_eval']['enabled'] and not cfg[1]['dyn_eval']['enabled']
    for name in ('config.json','custom_tok.json'): shutil.copyfile(a/name,out/name)
    torch.save({},out/'tool_prior.pt')  # Required by loader; no lexical correction in any arm.
    for name in ('model.pt','pointer.pt'):
        x,y=[torch.load(p/name,weights_only=True,map_location='cpu') for p in (a,b)]; assert x.keys()==y.keys()
        for k,v in x.items():
            assert v.shape==y[k].shape and v.dtype==y[k].dtype
            if v.is_floating_point(): x[k]=torch.lerp(v.float(),y[k].float(),.5).to(v.dtype)
            else: assert torch.equal(v,y[k])
        torch.save(x,out/name)


if __name__=='__main__': main(*map(Path,sys.argv[1:]))
