"""Train one parameter per head rather than one gating vector per head, holding the recipe fixed."""
import argparse, json, os, subprocess, sys
from pathlib import Path
import torch


def replace(s,old,new):
    assert s.count(old)==1,old
    return s.replace(old,new)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('fit','gain_run','scratch'): p.add_argument(k,type=Path)
    a=p.parse_args(); repo=Path(__file__).resolve().parents[2]; prior=a.gain_run.resolve(); out=a.scratch.resolve(); out.mkdir()
    src=prior/'1'; dst=out/'static'; dst.mkdir(); ck=out/'checkpoints'; ck.mkdir(); stats=[]
    for file in ('codec.py','data.py','model.py','train.py'):
        s=(src/file).read_text()
        if file=='model.py':
            s=replace(s,'torch.zeros(h,d)','torch.zeros(h)')
            s=replace(s,'F.linear(normalized,self.head_gate).float()','self.head_gate.float()')
        (dst/file).write_text(s)
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',RAYON_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
    for seed in (0,1):
        ref=prior/'checkpoints'/f'{seed}-1'; d=ck/f'{seed}-1'; (ck/f'{seed}-0').symlink_to(ref,target_is_directory=True)
        subprocess.run([sys.executable,'-IB',str(dst/'train.py'),'--smoke','--steps','384','--data',str(a.fit),'--out',str(d),'--seed',str(seed)],env=env,check=True)
        st=json.loads((d/'train_stats.json').read_text()); old=json.loads((ref/'train_stats.json').read_text()); cfg=json.loads((d/'config.json').read_text())
        for k in ('steps','input_tokens','swa_steps','seed'): assert st[k]==old[k]
        assert st['parameters']+cfg['layers']*cfg['heads']*(cfg['dim']-1)==old['parameters']
        assert (d/'tokenizer.json').read_bytes()==(ref/'tokenizer.json').read_bytes()
        w=torch.load(d/'model.pt',weights_only=True,map_location='cpu'); gate=torch.stack([v for k,v in w.items() if k.endswith('head_gate')]); assert gate.shape==(8,4) and (gate!=0).all()
        st['min_gain']=float(2*gate.sigmoid().min()); st['max_gain']=float(2*gate.sigmoid().max()); stats.append(st)
    script=repo/'checks/sr-49-qwen-head-gate/fresh_panel.py'
    subprocess.run([sys.executable,'-IB',str(script),str(src),str(dst),str(ck),str(out/'raw.json')],env=env,check=True)
    rec=json.loads((out/'raw.json').read_text()); previous=json.loads((prior/'gain8.json').read_text())
    for r,prev in zip(rec,previous):
        r['static']=r.pop('gated'); r['dynamic']=r.pop('control'); assert abs(r['dynamic']-prev['gated'])<1e-8 and r['targets']==prev['targets']
        r['ungated']=prev['control'];r['static_minus_ungated']=r['static']-r['ungated']; r['static_wins_vs_dynamic']=r.pop('wins')
    (out/'results.json').write_text(json.dumps(rec,indent=2)+'\n'); (out/'stats.json').write_text(json.dumps(stats,indent=2)+'\n')


if __name__=='__main__':main()
