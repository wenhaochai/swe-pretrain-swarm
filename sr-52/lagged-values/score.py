"""Compare each checkpoint with its own model implementation. Static CPU arms only."""
import argparse
import importlib.util
from pathlib import Path
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'mean-discount'))
from compare import compare, model


def run(code,parent,shifted,data,panel):
    spec=importlib.util.spec_from_file_location('shift_model',code/'model.py')
    alt=importlib.util.module_from_spec(spec);spec.loader.exec_module(alt)
    v=torch.arange(40.).reshape(5,2,4);keep=torch.tensor([False,True,True,False,True]);out=alt.shift_half_values(v,keep)
    assert torch.equal(out[:,:,:2],v[:,:,:2]) and torch.equal(out[~keep],v[~keep]) and torch.equal(out[keep,:,2:],v[[0,1,3],:,2:])
    a=alt.load(str(shifted),torch.device('cpu')); x=torch.arange(64)[None,:]; y=x.clone();y[:,32:]+=40
    before=a.logits(x);other=a.logits(y);assert torch.equal(before[:,:32],other[:,:32]) and torch.equal(before,a.logits(x))
    print('boundary, causality and repeated-call checks passed',flush=True)
    compare(data,panel,[parent,shifted],192,loaders=[model.load,alt.load])


if __name__=='__main__':
    p=argparse.ArgumentParser();[p.add_argument(key,type=Path) for key in ('code','parent','shifted','data','panel')];run(**vars(p.parse_args()))
