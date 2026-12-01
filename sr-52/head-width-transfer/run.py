"""Recheck residual layout with production head dimension but a smaller trunk."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    ap=argparse.ArgumentParser()
    for field in ('fit','panel','out'):ap.add_argument(field,type=Path)
    a=ap.parse_args(); q=Path(__file__).resolve().parents[1]/'qwen15-parallel'
    edits=[('dim=64 if tiny','dim=128 if tiny'),('heads=4 if tiny','heads=2 if tiny'),('inter=192 if tiny','inter=384 if tiny'),('layers=2 if tiny','layers=8 if tiny'),('32768 if tiny else 8_388_608','524288 if tiny else 8_388_608')]
    with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
        arms=[]
        for i in (0,1):
            arm=Path(tmp)/str(i);arm.mkdir();arms.append(arm)
            for name in ('train.py','model.py','codec.py','data.py'):
                s=(q/'recipe'/name).read_text() if i else subprocess.check_output(['git','-C',str(q),'show',f'844d60e:sr-48/qwen15-control/{name}'],text=True)
                if name=='train.py':
                    for old,new in edits:
                        assert s.count(old)==1;s=s.replace(old,new)
                (arm/name).write_text(s)
        subprocess.run([sys.executable,'-IB',str(q/'pair.py'),*arms,a.fit,a.panel,a.out,'--steps','128'],check=True)
    rows=json.loads((a.out/'results.json').read_text());assert len(rows)==2
    for row in rows:
        dirs=[a.out/f"{row['seed']}-{i}" for i in (0,1)]
        assert (dirs[0]/'tokenizer.json').read_bytes()==(dirs[1]/'tokenizer.json').read_bytes()
        configs=[json.loads((d/'config.json').read_text()) for d in dirs];assert configs[0]==configs[1];cfg=configs[0]
        assert (cfg['dim'],cfg['heads'],cfg['inter'],cfg['layers'],cfg['context'])==(128,2,384,8,128)
        stats=[json.loads((d/'train_stats.json').read_text()) for d in dirs]
        assert all(stats[0][k]==stats[1][k] for k in ('parameters','input_tokens','steps','swa_steps')) and stats[0]['input_tokens']==32768
        row.update(config=cfg,parameters=stats[0]['parameters'],swa_steps=stats[0]['swa_steps'])
    (a.out/'checked.json').write_text(json.dumps(rows,indent=2)+'\n')


if __name__=='__main__':main()
