"""Factor the layout of the first block independently from all remaining blocks."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    ap=argparse.ArgumentParser()
    for k in ('fit','panel','out','endpoint'):ap.add_argument(k,type=Path)
    a=ap.parse_args();base=Path(__file__).resolve().parents[1];q=base/'qwen15-parallel';sys.path.insert(0,str(base/'residual-placement'))
    from study import mixed
    with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
        arms=[]
        for first in (True,False):
            arm=Path(tmp)/str(first);mixed(q/'recipe',arm,first,8);arms.append(arm)
            for name,old,new in [('model.py',str((first,)*4+(not first,)*4),str((first,)+(not first,)*7)),('train.py','32768 if tiny else 8_388_608','524288 if tiny else 8_388_608')]:
                p=arm/name;s=p.read_text();assert s.count(old)==1;p.write_text(s.replace(old,new))
        subprocess.run([sys.executable,'-IB',str(q/'pair.py'),*arms,a.fit,a.panel,a.out],check=True)
    load=lambda p:json.loads(p.read_text());summ=[]
    for r,prior in zip(load(a.out/'results.json'),load(base/'deep-broad-residual/factorial.json')):
        seed=r['seed'];ref=prior['new_cell'];assert all(r[k]==ref[k] for k in ('seed','steps','input_tokens','repos','draws','bytes'))
        for i in (0,1):
            dst=a.out/f'{seed}-{i}';old=a.endpoint/f'{seed}-{i}';assert (dst/'tokenizer.json').read_bytes()==(old/'tokenizer.json').read_bytes() and load(dst/'config.json')==load(old/'config.json');assert all(load(dst/'train_stats.json')[k]==load(old/'train_stats.json')[k] for k in ('swa_steps','parameters','steps','input_tokens'))
        ss,pp=ref['bpb'];ps,sp=r['bpb'];summ.append(dict(seed=seed,all_serial=ss,first_parallel=ps,rest_parallel=sp,all_parallel=pp,first_only_share=(ps-ss)/(pp-ss),rest_minus_first_interval=r['interval'],rest_wins=r['wins'],interaction=pp-ps-sp+ss))
    (a.out/'factorial.json').write_text(json.dumps(summ,indent=2)+'\n');print(summ)


if __name__=='__main__': main()
