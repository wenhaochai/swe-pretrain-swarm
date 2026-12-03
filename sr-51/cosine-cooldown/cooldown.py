"""Matched cosine versus linear LR cooldown on held TRAIN repositories."""
import ast,importlib.util,math,sys
from pathlib import Path
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parent/'window-capped-count'));import capped as K
C=K.C
assert C.sha(Path(K.__file__))=='fbd27fc0628bdccec4dc3aa059c0c94efd9ca696e75635dd0c9043768ce77ee8'

def schedule(text):
    tree=ast.parse(text);node=next(n for n in tree.body if getattr(n,'name',None)=='clock_wsd_schedule');scope={'math':math};exec(compile(ast.Module([node],[]),'<schedule>','exec'),scope);return scope[node.name]

def prepare(out,ref):
    C.P.prepare(out,Path(C.load(ref/'prior.json')));C.save(out/'reference.json',str(ref));assert C.load(out/'panel.json')==C.load(ref/'panel.json')
    for s in C.R.seeds:
        src=ref/f'{s}-bridge';assert C.sha(src/'model.pt')==K.models[s] and C.sha(ref/f'pair{s}.json')==K.pairs[s] and (ref/f'matched{s}').is_file();(out/f'{s}-control').symlink_to(src,target_is_directory=True)
    p=out/'src'/'train.py';t=p.read_text();old='max(min_lr_frac, 1.0 - (1.0 - min_lr_frac) * cd_prog)';new='min_lr_frac + (1.0 - min_lr_frac) * (0.5 + 0.5 * math.cos(math.pi * cd_prog))';assert t.count(old)==1;v=t.replace(old,new);a,b=schedule(t),schedule(v)
    for i in range(101):
        x,y=[f(100,.22+.78*i/100,1.) for f in (a,b)];assert x[1:]==y[1:]
        if i in (0,50,100):assert math.isclose(x[0],y[0],abs_tol=1e-12)
        elif i<50:assert y[0]>x[0]
        else:assert y[0]<x[0]
    p.write_text(v)

def probe(out,s):
    import torch
    src=out/'src';sys.path[:0]=[str(src),'/task'];sp=importlib.util.spec_from_file_location('private_probe',src/'model.py');m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);torch.set_num_threads(1)
    with torch.inference_mode():
        net=m.load(str(out/f'{s}-bridge'),'cpu').eval();text='tool naïve λ 工具';ids=net.tokenize(text);assert net.detokenize(ids)==text;x=torch.tensor([ids]);y=net.logits(x);assert torch.isfinite(y).all() and torch.equal(y,net.logits(x));k=len(ids)//2;torch.testing.assert_close(net.logits(x[:,:k]),y[:,:k],rtol=1e-4,atol=1e-4)
    (out/f'probe{s}').touch(exist_ok=False)

if __name__=='__main__':
    cmd=sys.argv[1];out=Path(sys.argv[2]).resolve()
    if cmd=='prepare':prepare(out,Path(sys.argv[3]).resolve())
    elif cmd in ('fit','probe','pair'):
        s=int(sys.argv[3]);assert s in C.R.seeds
        if cmd=='fit':C.fit(out,s,'bridge')
        elif cmd=='probe':probe(out,s)
        else:K.pair(out,s)
    elif cmd=='report':
        assert all((out/f'{tag}{s}').is_file() for tag in ('probe','matched') for s in C.R.seeds);C.R.report(out)
    else:raise ValueError(cmd)
