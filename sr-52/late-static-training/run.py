"""Train a static scalar per late layer vs a token-dependent gain from scratch."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    p=argparse.ArgumentParser()
    for field in ('fit','panel','out'):p.add_argument(field,type=Path)
    a=p.parse_args(); root=Path(__file__).resolve().parents[1]; code=root/'qwen15-late-gate/recipe'
    with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
        arms=[]
        for kind in ('dynamic','static'):
            arm=Path(tmp)/kind;arm.mkdir();arms.append(arm)
            for name in ('codec.py','data.py','train.py','model.py'):
                s=(code/name).read_text(); edits=[]
                if name=='train.py':edits=[('dim=64 if tiny','dim=128 if tiny'),('heads=4 if tiny','heads=2 if tiny'),('inter=192 if tiny','inter=384 if tiny'),('layers=2 if tiny','layers=8 if tiny'),('32768 if tiny else 8_388_608','524288 if tiny else 8_388_608')]
                if name=='model.py' and kind=='static':edits=[('torch.zeros(1,d)','torch.zeros(1)'),('F.linear(normalized,self.head_gate).float()','8*self.head_gate.float()')]
                for old,new in edits:assert s.count(old)==1;s=s.replace(old,new)
                (arm/name).write_text(s)
        subprocess.run([sys.executable,'-IB',str(root/'qwen15-parallel/pair.py'),*arms,a.fit,a.panel,a.out,'--steps','384'],check=True)
    rows=json.loads((a.out/'results.json').read_text());refs=json.loads((root/'late-gate-horizon/results.json').read_text());assert len(rows)==len(refs)==2
    for r,ref in zip(rows,refs):
        assert r['bpb'][0]==ref['bpb'][1] and all(r[k]==ref[k] for k in ('seed','steps','repos','draws','input_tokens','bytes'))
        dirs=[a.out/f"{r['seed']}-{i}" for i in (0,1)];assert (dirs[0]/'config.json').read_bytes()==(dirs[1]/'config.json').read_bytes()
        stats=[json.loads((d/'train_stats.json').read_text()) for d in dirs];assert stats[0]['parameters']-stats[1]['parameters']==7*127
        assert all(s['swa_steps']==ref['swa_steps'] for s in stats);r['ungated_trained_bpb']=ref['bpb'][0]
    (a.out/'checked.json').write_text(json.dumps(rows,indent=2)+'\n')


if __name__=='__main__':main()
