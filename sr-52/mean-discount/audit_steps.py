"""Instrument a disposable parent trainer and check replay against a saved CPU run."""
import argparse
from pathlib import Path
import shutil
import numpy as np
import torch


def instrument(base,dst):
    dst.mkdir(exist_ok=False)
    for p in base.glob('*.py'):
        if p.name!='train.py': shutil.copyfile(p,dst/p.name)
    text=(base/'train.py').read_text()
    anchor='            if beta_conj_cur > 0.0:'
    assert text.count(anchor)==1
    text=text.replace(anchor,'''            if auditing:
                print('[exposure]', int(valid.sum()), int(a_mask.sum()), float((w_tot*a_mask).sum()), float(w_tot.sum()), flush=True)

'''+anchor)
    for anchor,extra in [('        def run_step(', '        auditing = False\n'),('        cur_stage_idx = 0','        auditing = True\n')]:
        assert text.count(anchor)==1; text=text.replace(anchor,extra+anchor)
    (dst/'train.py').write_text(text)


def verify(out,ref):
    assert (out/'custom_tok.json').read_bytes()==(ref/'custom_tok.json').read_bytes()
    a,b=[torch.load(d/'model.pt',map_location='cpu',weights_only=True) for d in (out,ref)]
    assert a.keys()==b.keys();diff=[k for k in a if not torch.equal(a[k],b[k])];assert not diff,diff
    rows=np.array([list(map(float,l.split()[1:])) for l in (out/'train.log').read_text().splitlines() if l.startswith('[exposure]')]);assert rows.shape==(384,4) and np.all(rows[:,3]>0)
    n,arg,aw,w=rows.T;share=aw/w
    print(out.name,'tensors bit-identical',len(a),'valid',int(n.sum()),'args',int(arg.sum()),'arg-free updates',int(sum(arg==0)), 'mean/median step arg-weight fraction',share.mean(),np.median(share),'pooled weight fraction',aw.sum()/w.sum(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('instrument','verify'));p.add_argument('a',type=Path);p.add_argument('b',type=Path);a=p.parse_args();{'instrument':instrument,'verify':verify}[a.action](a.a,a.b)
