"""Check full-size shared gate against per-head gates constrained to identical rows."""
import argparse, gc, importlib.util, json, sys
from pathlib import Path
import torch


def load(folder, name):
    spec=importlib.util.spec_from_file_location(name,folder/'model.py'); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    torch.manual_seed(49); return m.Net(dict(layers=8,dim=512,inter=1536,heads=8,vocab=32768,context=32768))


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('output',type=Path); a=p.parse_args()
    here=Path(__file__).resolve().parent; code=here/'recipe'; sys.path.insert(0,str(code)); torch.set_num_threads(2)
    shared=load(code,'shared'); full=load(here.parent/'qwen-head-gate','full'); rng=torch.Generator().manual_seed(51)
    rows=torch.randint(32768,(1,131),generator=rng); x=rows[:,:128]; picks=torch.randperm(128,generator=rng)[:32][None]
    for (n,w),(k,v) in zip(shared.named_parameters(),full.named_parameters(),strict=True):
        assert n==k and (n.endswith('head_gate') or torch.equal(w,v))
    def logits(net,x): return net.head(net.hidden(x))
    with torch.no_grad(),torch.autocast('cpu',dtype=torch.bfloat16):
        init=(logits(shared,x)-logits(full,x)).abs().max().item(); assert init==0
    with torch.no_grad():
        for s,f in zip(shared.blocks,full.blocks):
            s.head_gate.normal_(std=.01,generator=rng); f.head_gate.copy_(s.head_gate.expand_as(f.head_gate))
        ys=logits(shared,x); yf=logits(full,x); torch.testing.assert_close(ys,yf,rtol=2e-5,atol=3e-5); error=(ys-yf).abs().max().item()
    # Only gate gradients are needed for the constrained-reference check.
    def gradients(net):
        params=[b.head_gate for b in net.blocks]; return torch.autograd.grad(net(rows,picks),params)
    gs=gradients(shared); gf=gradients(full); maxgrad=0.
    for u,v in zip(gs,gf):
        target=v.sum(0,keepdim=True); torch.testing.assert_close(u,target,rtol=2e-4,atol=1e-6); maxgrad=max(maxgrad,(u-target).abs().max().item())
    params=sum(p.numel() for p in shared.parameters()); saved=sum(p.numel() for p in full.parameters())-params; assert saved==28672
    del full,ys,yf; gc.collect()
    with torch.no_grad():
        for b in shared.blocks: b.head_gate.zero_()
    with torch.autocast('cpu',dtype=torch.bfloat16): loss=shared(rows,picks)
    loss.backward(); torch.nn.utils.clip_grad_norm_(shared.parameters(),1.,error_if_nonfinite=True)
    opt=torch.optim.AdamW(shared.parameters(),lr=.001,betas=(.9,.95),weight_decay=.05,foreach=False); opt.step(); opt.zero_grad(set_to_none=True)
    with torch.no_grad(),torch.autocast('cpu',dtype=torch.bfloat16):
        assert all(b.head_gate.norm()>0 for b in shared.blocks)
        y=logits(shared,x); alt=x.clone(); alt[:,70:]=torch.randint(32768,alt[:,70:].shape,generator=rng)
        pref=(y[:,:70]-logits(shared,alt)[:,:70]).abs().max().item(); repeat=(y-logits(shared,x)).abs().max().item(); assert torch.isfinite(y).all() and pref==repeat==0
    out=dict(parameters=params,saved_vs_per_head=saved,tokens=128,initial_bf16_diff=init,tied_fp32_max_logit_diff=error,tied_fp32_max_gate_grad_diff=maxgrad,loss=float(loss.detach()),bf16_prefix_diff=pref,bf16_repeat_diff=repeat)
    with a.output.open('x') as f: json.dump(out,f,indent=2); f.write('\n')
    print(out)


if __name__=='__main__': main()
