"""Emit /399 model.py with strided packed K/V in no-grad execution only."""
import argparse
from hashlib import sha256
from pathlib import Path

MODEL='b15d1034add4823221888798cba2b762b56723cabd65a32c4a50bf6a08009ec1'
SCONV='733de4d92fa058593c57c40422f3617c5d69d8e9e45535f7f8d7ff1b5c71e4e2'


def render(model, sconv):
    if sha256(model).hexdigest()!=MODEL or sha256(sconv).hexdigest()!=SCONV:
        raise ValueError('requires the exact /399 model and stride-aware static convolution')
    src=model.decode(); anchor='            kv_raw = kv_raw.contiguous()'
    assert src.count(anchor)==1
    return src.replace(anchor,'            if torch.is_grad_enabled():\n    '+anchor)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('model',type=Path);p.add_argument('sconv',type=Path);p.add_argument('new_model',type=Path);a=p.parse_args()
    text=render(a.model.read_bytes(),a.sconv.read_bytes());compile(text,str(a.new_model),'exec')
    with a.new_model.open('x') as f:f.write(text)
