"""Train and score the D128 shared-vs-independent comparison at T256 with matched rows."""
import argparse, json, os, subprocess, sys
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('fit','width_run','scratch'): p.add_argument(k,type=Path)
    p.add_argument('--segment-against',type=Path,help='reset training history after 128 tokens; verify rows and codec against this contiguous run')
    a=p.parse_args(); root=a.scratch.resolve(); root.mkdir(); ck=root/'checkpoints'; ck.mkdir(); here=Path(__file__).resolve().parent; repo=here.parents[1]
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',RAYON_NUM_THREADS='1',CUDA_VISIBLE_DEVICES=''); src=a.width_run.resolve()/'1'
    for arm in (0,1):
        code=root/str(arm); code.mkdir()
        for name in ('codec.py','data.py','train.py','model.py'):
            s=(src/name).read_text(); edits=[]
            if name=='model.py' and arm: edits=[('torch.zeros(1,d)','torch.zeros(h,d)')]
            if name=='train.py': edits=[('context=128 if tiny','context=256 if tiny'),('T,B=(128,2)','T,B=(256,1)'),('import time','import time, hashlib'),('    while True:', '    digest=hashlib.sha256()\n    while True:'),('        rows,picks=(torch.from_numpy(x).to(device) for x in data.batch(B,T))','        sample=data.batch(B,T)\n        for x in sample: digest.update(x.tobytes())\n        rows,picks=(torch.from_numpy(x).to(device) for x in sample)'),('stats=dict(seed=a.seed,','stats=dict(batch_digest=digest.hexdigest(),seed=a.seed,')]
            if name=='model.py' and a.segment_against:
                edits.append(('self.hidden(rows[:,:T])[batch,picks]','self.hidden(rows[:,:T].reshape(-1,128)).reshape(rows.size(0),T,-1)[batch,picks]'))
            for old,new in edits: assert s.count(old)==1,old; s=s.replace(old,new)
            (code/name).write_text(s)
    stats=[]
    for seed in (0,1):
        pair=[]
        for arm in (0,1):
            d=ck/f'{seed}-{arm}'
            subprocess.run([sys.executable,'-IB',str(root/str(arm)/'train.py'),'--data',str(a.fit),'--out',str(d),'--smoke','--steps','384','--seed',str(seed)],check=True,env=env)
            st=json.loads((d/'train_stats.json').read_text()); cfg=json.loads((d/'config.json').read_text()); pair.append(st)
            assert (cfg['context'],cfg['dim'],cfg['heads'],cfg['layers'])==(256,128,8,8) and st['steps']==384 and st['input_tokens']==98304 and st['swa_steps']==[308,331,354,377,384]
            if a.segment_against:
                ref=a.segment_against/'checkpoints'/d.name; old=json.loads((ref/'train_stats.json').read_text())
                assert all(st[k]==old[k] for k in ('seed','parameters','steps','input_tokens','swa_steps','batch_digest'))
                assert all((d/n).read_bytes()==(ref/n).read_bytes() for n in ('config.json','tokenizer.json'))
        assert pair[0]['batch_digest']==pair[1]['batch_digest'] and pair[1]['parameters']-pair[0]['parameters']==8*7*128
        assert (ck/f'{seed}-0'/'tokenizer.json').read_bytes()==(ck/f'{seed}-1'/'tokenizer.json').read_bytes(); stats.append(pair)
    (root/'stats.json').write_text(json.dumps(stats,indent=2)+'\n')
    subprocess.run([sys.executable,'-IB',str(repo/'checks/sr-49-qwen-head-gate/fresh_panel.py'),str(root/'0'),str(root/'1'),str(ck),str(root/'raw.json')],check=True,env=env)
    out=json.loads((root/'raw.json').read_text()); prior=json.loads((here/'per-head-results.json').read_text())
    for r,b in zip(out,prior,strict=True):
        assert all(r[k]==b[k] for k in ('seed','targets','nbytes','repos')); r['shared']=r.pop('control'); r['per_head']=r.pop('gated'); r['per_head_wins']=r.pop('wins')
    (root/'results.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__': main()
