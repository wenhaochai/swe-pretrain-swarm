"""Build CPU research arm from parallel recipe, then check cloned initialization."""
import argparse
import importlib.util
from pathlib import Path
import shutil
import sys
import torch


def build(base, out):
    out.mkdir()
    for f in ('train.py','codec.py','data.py'): shutil.copyfile(base/f,out/f)
    s=(base/'model.py').read_text()
    changes=[('import json, os','import copy\nimport json, os'),('    def forward(self,x,c,s):','    def forward(self,x,c,s,groups):'),('        branch = self.down(F.silu(g)*u)', '''        values = (F.silu(g)*u).flatten(0,1)
        left,right = groups
        outputs = torch.cat((self.down(values[left]),self.alt_down(values[right])),dim=0)
        branch = torch.empty_like(outputs).index_copy(0,torch.cat(groups),outputs).reshape(B,T,D)'''),('        nn.init.normal_(self.embed.weight,std=.02)','        nn.init.normal_(self.embed.weight,std=.02)\n        for layer in self.blocks: layer.alt_down=copy.deepcopy(layer.down)'),('        for layer in self.blocks: z=layer(z,self.cos[:x.shape[1]],self.sin[:x.shape[1]])','        route=x.flatten().remainder(2)\n        groups=tuple(torch.where(route==i)[0] for i in range(2))\n        for layer in self.blocks: z=layer(z,self.cos[:x.shape[1]],self.sin[:x.shape[1]],groups)')]
    for old,new in changes:
        assert s.count(old)==1; s=s.replace(old,new)
    (out/'model.py').write_text(s)


def verify(base,out):
    sys.path.insert(0,str(base)); torch.set_num_threads(1); nets=[]
    c=dict(vocab=128,dim=32,inter=64,context=96,layers=2,heads=4)
    for root in (base,out):
        spec=importlib.util.spec_from_file_location('m',root/'model.py'); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); torch.manual_seed(52); nets.append(m.Net(c))
    d,r=nets; ds,rs=[dict(m.named_parameters()) for m in nets]; assert all(torch.equal(v,rs[k]) for k,v in ds.items()); assert all(torch.equal(b.down.weight,b.alt_down.weight) for b in r.blocks)
    for shift in (0,1,2):
        ids=torch.arange(64).view(2,32); ids=ids if shift==2 else ids*2+shift
        dh,rh=[m.hidden(ids) for m in nets]; torch.testing.assert_close(dh,rh,rtol=1e-4,atol=1e-5); g=torch.randn_like(dh)
        for m,h in zip(nets,(dh,rh)): m.zero_grad(set_to_none=True); h.backward(g)
        for k,v in ds.items():
            if v.grad is None: continue
            grad=rs[k].grad
            if k.endswith('.down.weight'): grad=grad+rs[k.replace('.down.','.alt_down.')].grad
            torch.testing.assert_close(grad,v.grad,rtol=5e-4,atol=2e-4)
    # Make the two experts distinct; then test future perturbation and replay.
    with torch.no_grad():
        for b in r.blocks: b.alt_down.weight.neg_()
        x=torch.arange(60)[None]; y=r.hidden(x); xp=x.clone(); xp[:,25:]=91; yp=r.hidden(xp); torch.testing.assert_close(y[:,:25],yp[:,:25],rtol=0,atol=1e-5); assert torch.equal(y,r.hidden(x))
    print('initialization, single/mixed-route forward and gradient accounting, prefix and replay checks passed')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('base',type=Path);p.add_argument('out',type=Path);a=p.parse_args(); build(a.base,a.out);verify(a.base,a.out)
