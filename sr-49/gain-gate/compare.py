"""Test input gain 8 with and without head gating alongside the prior gain-1 diagnostics."""
import argparse, json, os, subprocess, sys
from pathlib import Path


def replace(s, old, new):
    assert s.count(old)==1,old
    return s.replace(old,new)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('fit','unit_run','output'): p.add_argument(k,type=Path)
    a=p.parse_args(); repo=Path(__file__).resolve().parents[2]; root=a.output.resolve(); root.mkdir()
    ck=root/'checkpoints'; ck.mkdir(); stats=[]
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',RAYON_NUM_THREADS='1')
    for arm,src in enumerate((repo/'sr-52/qwen15-parallel/recipe',repo/'sr-49/qwen-head-gate')):
        code=root/str(arm); code.mkdir()
        for name in ('codec','data','model','train'):
            file=name+'.py'; s=(src/file).read_text()
            if name=='train': s=replace(s,'layers=2 if tiny else 8','layers=8')
            assert s==(a.unit_run/str(arm)/file).read_text(),file
            if name=='model': s=replace(s,'z=self.embed(x)','z=8*self.embed(x)')
            (code/file).write_text(s)
    for seed in (0,1):
        pair=[]
        for arm in (0,1):
            d=ck/f'{seed}-{arm}'; prev=a.unit_run/'checkpoints'/d.name
            subprocess.run([sys.executable,'-IB',str(root/str(arm)/'train.py'),'--data',str(a.fit),'--out',str(d),'--smoke','--steps','384','--seed',str(seed)],env=env,check=True)
            assert (d/'tokenizer.json').read_bytes()==(prev/'tokenizer.json').read_bytes()
            st=json.loads((d/'train_stats.json').read_text()); old=json.loads((prev/'train_stats.json').read_text())
            for k in ('steps','seed','swa_steps','parameters','input_tokens'): assert st[k]==old[k]
            pair.append(st)
        stats.append(pair)
    (root/'stats.json').write_text(json.dumps(stats,indent=2)+'\n')
    ref=repo/'checks/sr-49-qwen-head-gate'; subprocess.run([sys.executable,'-IB',str(ref/'fresh_panel.py'),str(root/'0'),str(root/'1'),str(ck),str(root/'gain8.json')],env=env,check=True)
    unit=json.loads((ref/'depth-results.json').read_text()); high=json.loads((root/'gain8.json').read_text()); out=[]
    for base,test in zip(unit,high):
        for key in ('seed','targets','nbytes','repos'): assert base[key]==test[key]
        out.append(dict(seed=base['seed'],gate_effect_gain1=base['delta'],gate_effect_gain8=test['delta'],interaction=test['delta']-base['delta'],gain_effect_ungated=test['control']-base['control'],gain_effect_gated=test['gated']-base['gated']))
    (root/'contrasts.json').write_text(json.dumps(out,indent=2)+'\n'); print(out,flush=True)


if __name__=='__main__':main()
