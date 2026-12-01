"""Double width at fixed head dimension and FFN expansion. Compare gate vs no gate within width."""
import argparse, json, os, subprocess, sys
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('fit','scratch'): p.add_argument(k,type=Path)
    a=p.parse_args(); repo=Path(__file__).resolve().parents[2]; root=a.scratch.resolve(); root.mkdir(); ck=root/'checkpoints'; ck.mkdir()
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',RAYON_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
    for arm,src in enumerate((repo/'sr-52/qwen15-parallel/recipe',repo/'sr-49/qwen-head-gate')):
        d=root/str(arm); d.mkdir()
        for file in ('codec.py','data.py','model.py','train.py'):
            s=(src/file).read_text()
            if file=='train.py':
                for old,new in [('dim=64 if tiny','dim=128 if tiny'),('heads=4 if tiny','heads=8 if tiny'),('inter=192 if tiny','inter=384 if tiny'),('layers=2 if tiny else 8','layers=8')]:
                    assert s.count(old)==1; s=s.replace(old,new)
            if file=='model.py' and arm:
                assert s.count('torch.zeros(h,d)')==1; s=s.replace('torch.zeros(h,d)','torch.zeros(1,d)')
            (d/file).write_text(s)
    for file in ('codec.py','data.py','train.py'): assert (root/'0'/file).read_bytes()==(root/'1'/file).read_bytes()
    stats=[]
    for seed in (0,1):
        pair=[]
        for arm in (0,1):
            d=ck/f'{seed}-{arm}'
            subprocess.run([sys.executable,'-IB',str(root/str(arm)/'train.py'),'--data',str(a.fit),'--out',str(d),'--smoke','--steps','384','--seed',str(seed)],env=env,check=True)
            st=json.loads((d/'train_stats.json').read_text()); cfg=json.loads((d/'config.json').read_text()); pair.append(st)
            assert (cfg['dim'],cfg['heads'],cfg['inter'],cfg['layers'],cfg['context'])==(128,8,384,8,128)
            assert st['steps']==384 and st['input_tokens']==98304 and st['swa_steps']==[308,331,354,377,384]
        assert (ck/f'{seed}-0'/'tokenizer.json').read_bytes()==(ck/f'{seed}-1'/'tokenizer.json').read_bytes()
        assert pair[1]['parameters']-pair[0]['parameters']==1024; stats.append(pair)
    (root/'stats.json').write_text(json.dumps(stats,indent=2)+'\n')
    subprocess.run([sys.executable,'-IB',str(repo/'checks/sr-49-qwen-head-gate/fresh_panel.py'),str(root/'0'),str(root/'1'),str(ck),str(root/'results.json')],env=env,check=True)
    out=json.loads((root/'results.json').read_text()); prior=json.loads((repo/'sr-49/shared-query-gate/unit-results.json').read_text())
    for r,b in zip(out,prior,strict=True):
        assert all(r[k]==b[k] for k in ('seed','targets','repos','nbytes'))


if __name__=='__main__': main()
