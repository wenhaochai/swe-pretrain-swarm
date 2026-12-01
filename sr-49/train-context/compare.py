"""CPU-only paired training-context experiment. No weights or derived data in the branch."""
import argparse, json, os, subprocess, sys
from pathlib import Path


def replace(s, old, new):
    assert s.count(old)==1,old
    return s.replace(old,new)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fit',type=Path); parser.add_argument('out',type=Path); a=parser.parse_args()
    repo=Path(__file__).resolve().parents[2]; source=repo/'sr-49/qwen-head-gate'; root=a.out.resolve(); root.mkdir()
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',RAYON_NUM_THREADS='1')
    for arm in (0,1):
        dest=root/str(arm); dest.mkdir()
        for file in ('codec.py','data.py','model.py','train.py'):
            s=(source/file).read_text()
            if file=='train.py':
                s=replace(s,'layers=2 if tiny else 8,context=128 if tiny','layers=8,context=256 if tiny')
                s=replace(s,'(128,2) if tiny','(256,1) if tiny')
                s=replace(s,'avg=None; snaps=[]','import hashlib\n    input_hash=hashlib.sha256()\n    avg=None; snaps=[]')
                s=replace(s,'# Short fixed-step','input_hash.update(rows.numpy().tobytes()); input_hash.update(picks.numpy().tobytes())\n        # Short fixed-step')
                s=replace(s,'stats=dict(seed=a.seed','stats=dict(stream_sha=input_hash.hexdigest(),seed=a.seed')
            if file=='model.py' and arm==0:
                s=replace(s,'self.hidden(rows[:,:T])[batch,picks]','self.hidden(rows[:,:T].reshape(-1,128)).reshape(rows.size(0),T,-1)[batch,picks]')
            (dest/file).write_text(s)
    ck=root/'checkpoints'; ck.mkdir(); stats=[]
    for seed in (0,1):
        pair=[]
        for arm in (0,1):
            path=ck/f'{seed}-{arm}'
            subprocess.run([sys.executable,'-IB',str(root/str(arm)/'train.py'),'--data',str(a.fit),'--out',str(path),'--smoke','--steps','384','--seed',str(seed)],env=env,check=True)
            st=json.loads((path/'train_stats.json').read_text()); assert st['steps']==384 and st['input_tokens']==98304
            pair.append(st)
        for key in ('stream_sha','parameters','swa_steps'): assert pair[0][key]==pair[1][key],key
        assert (ck/f'{seed}-0/tokenizer.json').read_bytes()==(ck/f'{seed}-1/tokenizer.json').read_bytes()
        stats.append(pair)
    (root/'stats.json').write_text(json.dumps(stats,indent=2)+'\n')
    subprocess.run([sys.executable,'-IB',str(repo/'checks/sr-49-qwen-head-gate/fresh_panel.py'),str(root/'0'),str(root/'1'),str(ck),str(root/'raw.json')],env=env,check=True)
    results=json.loads((root/'raw.json').read_text())
    for r in results:
        r['train128']=r.pop('control'); r['train256']=r.pop('gated'); r['score_context']=256
    (root/'results.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':main()
