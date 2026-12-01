"""Compare shared vs. separate query gates at 768 matched updates on the 32-repository TRAIN panel."""
import argparse, importlib.util, json, os, subprocess, sys
from pathlib import Path


def load(name,file):
    spec=importlib.util.spec_from_file_location(name,file); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('fit','gain8','shared_run','long_run','scratch'): p.add_argument(key,type=Path)
    a=p.parse_args(); repo=Path(__file__).resolve().parents[2]; root=a.scratch.resolve(); root.mkdir(); ck=root/'checkpoints'; ck.mkdir()
    code=a.shared_run.resolve()/'shared'; full=a.gain8.resolve()/'1'; env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',RAYON_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
    for file in ('codec.py','data.py','train.py','model.py'):
        s=(full/file).read_text()
        if file=='model.py':
            assert 'z=8*self.embed(x)' in s and s.count('torch.zeros(h,d)')==1
            s=s.replace('torch.zeros(h,d)','torch.zeros(1,d)')
        assert (code/file).read_text()==s
    for seed in (0,1):
        ref=a.long_run.resolve()/'checkpoints'/f'{seed}-1'; dst=ck/f'{seed}-1'; (ck/f'{seed}-0').symlink_to(ref,target_is_directory=True)
        subprocess.run([sys.executable,'-IB',str(code/'train.py'),'--data',str(a.fit),'--out',str(dst),'--smoke','--seed',str(seed),'--steps','768'],env=env,check=True)
        st,old=[json.loads((d/'train_stats.json').read_text()) for d in (dst,ref)]
        for k in ('seed','steps','input_tokens','swa_steps'): assert st[k]==old[k]
        assert st['steps']==768 and st['input_tokens']==196608 and st['swa_steps']==[615,661,707,753,768]
        assert (dst/'tokenizer.json').read_bytes()==(ref/'tokenizer.json').read_bytes()
    score=load('paired',repo/'checks/sr-49-qwen-head-gate/fresh_panel.py'); score.panel=load('confirm',repo/'sr-49/static-head-scale/confirm.py').select
    sys.argv=[sys.argv[0],str(full),str(code),str(ck),str(root/'raw.json')]; score.main()
    out=json.loads((root/'raw.json').read_text()); refs=json.loads((repo/'sr-49/gate-horizon/results.json').read_text())
    for r,b in zip(out,refs,strict=True):
        for k in ('seed','repos','targets','nbytes'): assert r[k]==b[k]
        assert abs(r['control']-b['gated'])<1e-7
        r['per_head']=r.pop('control'); r['shared']=r.pop('gated'); r['shared_wins']=r.pop('wins'); r['ungated']=b['control']
    (root/'results.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__': main()
