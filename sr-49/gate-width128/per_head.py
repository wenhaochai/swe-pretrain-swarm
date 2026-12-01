"""Compare independently gated heads to a single shared gate within the D128 screen."""
import argparse, json, os, subprocess, sys
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('fit','width_run','scratch'): p.add_argument(k,type=Path)
    a=p.parse_args(); prior=a.width_run.resolve(); root=a.scratch.resolve(); root.mkdir(); ck=root/'checkpoints'; ck.mkdir(); code=root/'per_head'; code.mkdir()
    here=Path(__file__).resolve().parent; repo=here.parents[1]; shared=prior/'1'
    for name in ('codec.py','data.py','train.py','model.py'):
        s=(shared/name).read_text()
        if name=='model.py':
            assert s.count('torch.zeros(1,d)')==1; s=s.replace('torch.zeros(1,d)','torch.zeros(h,d)')
            assert s==(repo/'sr-49/qwen-head-gate/model.py').read_text()
        (code/name).write_text(s)
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',RAYON_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
    for seed in (0,1):
        ref=prior/'checkpoints'/f'{seed}-1'; path=ck/f'{seed}-1'; (ck/f'{seed}-0').symlink_to(ref,target_is_directory=True)
        subprocess.run([sys.executable,'-IB',str(code/'train.py'),'--smoke','--steps','384','--seed',str(seed),'--data',str(a.fit),'--out',str(path)],env=env,check=True)
        for name in ('tokenizer.json','config.json'): assert (path/name).read_bytes()==(ref/name).read_bytes()
        st,old=[json.loads((d/'train_stats.json').read_text()) for d in (path,ref)]
        for k in ('seed','steps','input_tokens','swa_steps'): assert st[k]==old[k]
        assert st['parameters']-old['parameters']==8*128*7 and st['steps']==384 and st['input_tokens']==98304
    subprocess.run([sys.executable,'-IB',str(repo/'checks/sr-49-qwen-head-gate/fresh_panel.py'),str(shared),str(code),str(ck),str(root/'raw.json')],env=env,check=True)
    out=json.loads((root/'raw.json').read_text()); refs=json.loads((here/'results.json').read_text())
    for r,b in zip(out,refs,strict=True):
        assert all(r[k]==b[k] for k in ('seed','targets','nbytes','repos')) and abs(r['control']-b['gated'])<1e-7
        r['shared']=r.pop('control'); r['per_head']=r.pop('gated'); r['per_head_wins']=r.pop('wins'); r['ungated']=b['control']
    (root/'results.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__': main()
