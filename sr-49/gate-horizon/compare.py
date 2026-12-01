"""Double the matched gate training horizon; keep models, seed pairs and evaluation panel fixed."""
import argparse, importlib.util, json, os, subprocess, sys
from pathlib import Path


def load_script(name,path):
    spec=importlib.util.spec_from_file_location(name,path); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('fit','gain8','scratch'): p.add_argument(k,type=Path)
    a=p.parse_args(); here=Path(__file__).resolve().parent; repo=here.parents[1]; root=a.scratch.resolve(); root.mkdir(); ck=root/'checkpoints'; ck.mkdir()
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',RAYON_NUM_THREADS='1')
    stats=[]
    for seed in (0,1):
        pair=[]
        for arm in (0,1):
            d=ck/f'{seed}-{arm}'; old=a.gain8/'checkpoints'/d.name; trainer=a.gain8/str(arm)/'train.py'
            subprocess.run([sys.executable,'-IB',str(trainer),'--data',str(a.fit),'--out',str(d),'--seed',str(seed),'--smoke','--steps','768'],env=env,check=True)
            st=json.loads((d/'train_stats.json').read_text()); assert st['steps']==768 and st['input_tokens']==196608
            assert (d/'tokenizer.json').read_bytes()==(old/'tokenizer.json').read_bytes(); pair.append(st)
        assert pair[0]['swa_steps']==pair[1]['swa_steps']==[615,661,707,753,768]; stats.append(pair)
    (root/'stats.json').write_text(json.dumps(stats,indent=2)+'\n')
    conf=load_script('confirm',repo/'sr-49/static-head-scale/confirm.py'); score=load_script('paired',repo/'checks/sr-49-qwen-head-gate/fresh_panel.py'); score.panel=conf.select
    sys.argv=[sys.argv[0],str(a.gain8/'0'),str(a.gain8/'1'),str(ck),str(root/'scores.json')]; score.main()
    prior=json.loads((repo/'sr-49/static-head-scale/confirm-results.json').read_text()); out=json.loads((root/'scores.json').read_text())
    for i,r in enumerate(out):
        b=prior[i]; assert r['targets']==b['targets'] and r['nbytes']==b['argument_bytes'] and r['repos']==32
        r['gate_delta_384']=b['bpb']['dynamic']-b['bpb']['ungated']; r['delta_change']=r['delta']-r['gate_delta_384']; r['change_control']=r['control']-b['bpb']['ungated']; r['change_gated']=r['gated']-b['bpb']['dynamic']
    (root/'results.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__': main()
