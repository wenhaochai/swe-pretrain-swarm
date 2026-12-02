"""Static and gradient checks on fresh native weights, separate from the submission."""
import importlib.util
from pathlib import Path
import torch


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def main():
    torch.set_num_threads(1)
    d=Path(__file__).resolve().parent
    c=load(d.parents[1]/'sr-50/native32-muon/recipe/model.py','serial')
    p=load(d/'recipe/model.py','tap'); cfg=dict(p.CONFIG,vocab=512,hidden=32,inter=96,heads=4,kv_heads=4,head_dim=8)
    a,b=c.Qwen3(cfg),p.Qwen3(cfg); a.init_weights(11); b.init_weights(11)
    sa,sb=a.state_dict(),b.state_dict(); assert set(sb)-set(sa)=={'layers.0.value_lag'}
    assert all(torch.equal(v,sb[k]) for k,v in sa.items())
    cu=torch.tensor([0,7,16],dtype=torch.int32); rope=p.rope_tables(16,8,cfg['rope_theta'],'cpu'); x=torch.arange(16)
    def f(net,ids): return net.hidden(ids,*rope,cu,9)
    y=f(b,x); assert torch.equal(y,f(a,x)); y.float().sum().backward()
    tap=b.layers[0].value_lag; assert tap.grad.isfinite().all() and tap.grad.norm()>0
    with torch.no_grad():
        tap.fill_(0.5); y2=f(b,x); assert not torch.equal(y,y2)
        changed=x.clone(); changed[:7]+=80; assert torch.equal(y2[7:],f(b,changed)[7:])
        changed=x.clone(); changed[10:]+=90; assert torch.equal(y2[:10],f(b,changed)[:10])
    print('Zero-tap equivalence, nonzero response and document/suffix isolation passed; grad norm',tap.grad.norm().item())


if __name__=='__main__': main()
