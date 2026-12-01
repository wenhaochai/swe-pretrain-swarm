"""Test late-gate transfer to doubled train and scoring context at equal tokens."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    p=argparse.ArgumentParser()
    for field in ('fit','panel','out','short'):p.add_argument(field,type=Path)
    a=p.parse_args(); root=Path(__file__).resolve().parents[1]; plain=root/'qwen15-parallel'; gated=root/'qwen15-late-gate'
    short=json.loads((root/'late-gate-horizon/results.json').read_text())
    with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
        arms=[]
        for exp in (plain,gated):
            arm=Path(tmp)/exp.name; arm.mkdir();arms.append(arm)
            for f in ('model.py','codec.py','data.py','train.py'):
                s=(exp/'recipe'/f).read_text()
                if f!='model.py': assert s==(plain/'recipe'/f).read_text()
                if f=='train.py':
                    for old,new in [('context=128 if tiny','context=256 if tiny'),('T,B=(128,2)','T,B=(256,1)'),('dim=64 if tiny','dim=128 if tiny'),('heads=4 if tiny','heads=2 if tiny'),('inter=192 if tiny','inter=384 if tiny'),('layers=2 if tiny','layers=8 if tiny'),('32768 if tiny else 8_388_608','524288 if tiny else 8_388_608')]:
                        assert s.count(old)==1; s=s.replace(old,new)
                (arm/f).write_text(s)
        subprocess.run([sys.executable,'-IB',str(plain/'pair.py'),*arms,a.fit,a.panel,a.out,'--steps','384'],check=True)
    rows=json.loads((a.out/'results.json').read_text()); assert len(rows)==len(short)==2
    for r,prior in zip(rows,short):
        assert all(r[k]==prior[k] for k in ('seed','bytes','draws','repos'))
        assert r['input_tokens']==prior['input_tokens']==98304 and r['steps']==prior['steps']==384
        stats=[]
        for i in (0,1):
            name=f"{r['seed']}-{i}"; d=a.out/name
            assert (d/'tokenizer.json').read_bytes()==(a.short/name/'tokenizer.json').read_bytes()
            cfg=json.loads((d/'config.json').read_text()); old=json.loads((a.short/name/'config.json').read_text())
            assert old['context']==128 and cfg==dict(old,context=256)
            stats.append(json.loads((d/'train_stats.json').read_text()))
        assert stats[0]['swa_steps']==stats[1]['swa_steps'] and stats[1]['parameters']-stats[0]['parameters']==7*128
        assert all(s['input_tokens']==98304 and s['steps']==384 for s in stats)
        r['T128_B2_delta']=prior['delta'];r['swa_steps']=stats[0]['swa_steps']
    (a.out/'checked.json').write_text(json.dumps(rows,indent=2)+'\n')


if __name__=='__main__':main()
