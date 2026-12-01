"""Factor a fixed embedding gain against serial/parallel residual placement."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    ap=argparse.ArgumentParser()
    for field in ('fit','panel','out','unity'): ap.add_argument(field,type=Path)
    a=ap.parse_args(); base=Path(__file__).resolve().parents[1]; q=base/'qwen15-parallel'
    with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
        arms=[]
        for i in (0,1):
            arm=Path(tmp)/str(i);arm.mkdir();arms.append(arm)
            for name in ('codec.py','data.py','model.py','train.py'):
                s=(q/'recipe'/name).read_text() if i else subprocess.check_output(['git','-C',str(q),'show',f'844d60e:sr-48/qwen15-control/{name}'],text=True)
                edits={'train.py':[('layers=2 if tiny else 8','layers=8'),('32768 if tiny else 8_388_608','524288 if tiny else 8_388_608')], 'model.py':[('z=self.embed(x)','z=8*self.embed(x)')]}
                for old,new in edits.get(name,[]):
                    assert s.count(old)==1;s=s.replace(old,new)
                (arm/name).write_text(s)
        subprocess.run([sys.executable,'-IB',str(q/'pair.py'),*arms,a.fit,a.panel,a.out],check=True)
    load=lambda p:json.loads(p.read_text())
    baseline=load(base/'deep-broad-residual/factorial.json'); rows=load(a.out/'results.json')
    for row,prev in zip(rows,baseline):
        ref=prev['new_cell']; seed=row['seed']; assert all(row[k]==ref[k] for k in ('seed','draws','bytes','repos','steps','input_tokens'))
        for i in (0,1):
            old=a.unity/f'{seed}-{i}';new=a.out/f'{seed}-{i}';assert (old/'tokenizer.json').read_bytes()==(new/'tokenizer.json').read_bytes()
            assert load(old/'config.json')==load(new/'config.json') and all(load(old/'train_stats.json')[k]==load(new/'train_stats.json')[k] for k in ('steps','swa_steps','parameters','input_tokens'))
        row.update(unity_bpb=ref['bpb'],gain_effect_by_layout=[v-u for v,u in zip(row['bpb'],ref['bpb'])],layout_by_gain=row['delta']-ref['delta'])
    (a.out/'factorial.json').write_text(json.dumps(rows,indent=2)+'\n')


if __name__=='__main__': main()
