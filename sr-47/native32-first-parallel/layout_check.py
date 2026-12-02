"""Compare eager native blocks at identical initialization and input, outside submission."""
import argparse
import importlib.util
from pathlib import Path
import torch


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def run(parent):
    torch.set_num_threads(1)
    c=load(parent,'serial'); p=load(Path(__file__).parent/'recipe/model.py','treatment')
    cfg=dict(c.CONFIG,vocab=512,hidden=32,inter=96,heads=4,kv_heads=4,head_dim=8)
    a,b=c.Qwen3(cfg),p.Qwen3(cfg); a.init_weights(47); b.init_weights(47)
    ac,bc=a.state_dict(),b.state_dict()
    assert ac.keys()==bc.keys() and all(torch.equal(v,bc[k]) for k,v in ac.items())
    ids=torch.arange(32); x=a.embed(ids).detach().bfloat16(); cu=torch.tensor([0,13,32],dtype=torch.int32)
    co,si=c.rope_tables(32,8,cfg['rope_theta'],'cpu')
    delta=[]
    for serial,treatment in zip(a.layers,b.layers):
        y=serial(x,co,si,cu,19); z=treatment(x,co,si,cu,19)
        delta.append((y-z).abs().max().item()); x=y.detach()
    assert delta[0]>0 and delta[1:]==[0]*5
    print('Matched initialization:',len(ac),'tensors; max block differences at matched inputs:',delta)


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('parent',type=Path)
    run(parser.parse_args().parent)
