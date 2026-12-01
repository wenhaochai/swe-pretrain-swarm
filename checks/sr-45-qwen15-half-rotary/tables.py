"""Check exact parameter initialization and the production tables against the validated pilot mask."""
from importlib.util import module_from_spec,spec_from_file_location
from pathlib import Path
import sys
import torch


def load(name,path):
    spec=spec_from_file_location(name,path);mod=module_from_spec(spec);spec.loader.exec_module(mod);return mod


if __name__=='__main__':
    full,half,helper=map(Path,sys.argv[1:]);sys.path.insert(0,str(half));a=load('full',full/'model.py');b=load('half',half/'model.py');mask=load('mask',helper).fast_half_tables
    torch.set_num_threads(1);cfg=dict(dim=512,inter=1536,layers=8,vocab=32768,heads=8,context=32768)
    torch.manual_seed(0);x=a.Net(cfg);torch.manual_seed(0);y=b.Net(cfg)
    s,t=x.state_dict(),y.state_dict();assert s.keys()==t.keys() and all(torch.equal(v,t[k]) for k,v in s.items());assert sum(p.numel() for p in x.parameters())==61351424
    c,n=mask(x.cos[:,0,:],x.sin[:,0,:]);assert torch.equal(y.cos[:,0,:],c) and torch.equal(y.sin[:,0,:],n)
    assert torch.equal(x.cos[0],y.cos[0]) and not torch.equal(x.cos[-1],y.cos[-1]);print('All initial parameters and all 32768 table rows verified')
