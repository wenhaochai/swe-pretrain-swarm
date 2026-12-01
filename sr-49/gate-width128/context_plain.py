"""Add an ungated control to the D128/T256 contiguous per-head run."""
import argparse, json, os, subprocess, sys
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('fit','contiguous','scratch'): p.add_argument(name,type=Path)
    a=p.parse_args(); here=Path(__file__).resolve().parent; repo=here.parents[1]; prior=a.contiguous.resolve()
    root=a.scratch.resolve(); root.mkdir(); ck=root/'checkpoints'; ck.mkdir(); plain=root/'plain'; plain.mkdir(); gated=prior/'1'
    assert (gated/'model.py').read_bytes()==(repo/'sr-49/qwen-head-gate/model.py').read_bytes()
    for file in ('codec.py','data.py','model.py','train.py'):
        src=repo/'sr-52/qwen15-parallel/recipe' if file=='model.py' else gated
        (plain/file).write_bytes((src/file).read_bytes())
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',RAYON_NUM_THREADS='1',CUDA_VISIBLE_DEVICES=''); stats=[]
    for seed in (0,1):
        d=ck/f'{seed}-0'; ref=prior/'checkpoints'/f'{seed}-1'; (ck/f'{seed}-1').symlink_to(ref,target_is_directory=True)
        subprocess.run([sys.executable,'-IB',str(plain/'train.py'),'--data',str(a.fit),'--out',str(d),'--smoke','--steps','384','--seed',str(seed)],env=env,check=True)
        st,old=[json.loads((path/'train_stats.json').read_text()) for path in (d,ref)]
        assert all(st[k]==old[k] for k in ('seed','steps','input_tokens','swa_steps','batch_digest'))
        assert old['parameters']-st['parameters']==8*8*128 and st['steps']==384 and st['input_tokens']==98304
        assert all((d/n).read_bytes()==(ref/n).read_bytes() for n in ('config.json','tokenizer.json')); stats.append(st)
    (root/'stats.json').write_text(json.dumps(stats,indent=2)+'\n')
    subprocess.run([sys.executable,'-IB',str(repo/'checks/sr-49-qwen-head-gate/fresh_panel.py'),str(plain),str(gated),str(ck),str(root/'raw.json')],env=env,check=True)
    out=json.loads((root/'raw.json').read_text()); refs=json.loads((here/'context256-results.json').read_text())
    for r,b in zip(out,refs,strict=True):
        assert all(r[k]==b[k] for k in ('seed','targets','nbytes','repos')) and abs(r['gated']-b['per_head'])<1e-7
        r['per_head']=r.pop('gated'); r['plain']=r.pop('control'); r['per_head_wins']=r.pop('wins')
    (root/'results.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__': main()
