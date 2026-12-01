"""Synthetic CPU BF16 test of the full-width gate, not a GPU speed or quality benchmark."""
import argparse, gc, importlib.util, json, subprocess, sys, tempfile
from pathlib import Path
import torch


def module(file):
    spec=importlib.util.spec_from_file_location(file.stem+str(id(file)),file)
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('output',type=Path); a=p.parse_args()
    here=Path(__file__).resolve().parent; sys.path.insert(0,str(here/'recipe'))
    torch.set_num_threads(2)
    cfg=dict(layers=8,dim=512,heads=8,inter=1536,vocab=32768,context=32768)
    # Reference is the peer's unmodified high-gain architecture, loaded from its pinned source.
    ref=subprocess.check_output(['git','-C',str(here),'show','361ae7f4d24ef89ad350f68aba387eecedbbe147:sr-45/input-gain-depth/recipe/model.py'])
    with tempfile.TemporaryDirectory() as td:
        refpath=Path(td)/'reference.py'; refpath.write_bytes(ref); peer=module(refpath)
    arm=module(here/'recipe/model.py'); gen=torch.Generator().manual_seed(4951)
    rows=torch.randint(cfg['vocab'],(1,131),generator=gen); picks=torch.randperm(128,generator=gen)[:32][None]
    def initial(mod):
        torch.manual_seed(0); return mod.Net(cfg)
    x=rows[:,:128]; base=initial(peer)
    with torch.no_grad(), torch.autocast('cpu',dtype=torch.bfloat16):
        z=base.head(base.hidden(x)); base_loss=float(base(rows,picks)); assert z.dtype==torch.bfloat16
    nbase=sum(p.numel() for p in base.parameters()); del base;gc.collect(); model=initial(arm)
    # Separate scopes: a no-grad BF16 weight cast must not be cached for the training forward.
    with torch.no_grad(),torch.autocast('cpu',dtype=torch.bfloat16):
        init_diff=(model.head(model.hidden(x))-z).abs().max().item()
    with torch.autocast('cpu',dtype=torch.bfloat16):
        loss=model(rows,picks)
    assert init_diff==0 and float(loss.detach())==base_loss and torch.isfinite(loss);loss.backward()
    grads=[float(b.head_gate.grad.norm()) for b in model.blocks]; assert all(g>0 for g in grads)
    clipped=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)); opt=torch.optim.AdamW(model.parameters(),lr=.001,betas=(.9,.95),weight_decay=.05,foreach=False)
    opt.step(); opt.zero_grad(set_to_none=True); del opt; gc.collect()
    norms=[float(b.head_gate.detach().norm()) for b in model.blocks]; assert all(n>0 for n in norms)
    with torch.no_grad(),torch.autocast('cpu',dtype=torch.bfloat16):
        y=model.head(model.hidden(x)); alt=x.clone(); alt[:,73:]=torch.randint(cfg['vocab'],alt[:,73:].shape,generator=gen)
        prefix=(y[:,:73]-model.head(model.hidden(alt))[:,:73]).abs().max().item()
        repeat=(y-model.head(model.hidden(x))).abs().max().item(); assert y.isfinite().all() and prefix==0 and repeat==0
    report=dict(config=cfg,tokens=128,loss=base_loss,initial_max_logit_diff=init_diff,parameters=sum(p.numel() for p in model.parameters()),added_parameters=sum(p.numel() for p in model.parameters())-nbase,gradient_norm_before_clip=clipped,gate_grad_norms=grads,updated_gate_norms=norms,prefix_max_diff=prefix,repeated_max_diff=repeat)
    with a.output.open('x') as f: json.dump(report,f,indent=2); f.write('\n')
    print(report,flush=True)


if __name__=='__main__': main()
