"""Fill the eight-block, broad-shard cell of the matched residual-layout study."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    ap=argparse.ArgumentParser()
    for field in ('fit','panel','out','broad_reference'): ap.add_argument(field,type=Path)
    ap.add_argument("--steps",type=int,choices=(384,1536),default=384)
    a=ap.parse_args(); here=Path(__file__).resolve().parent; q=here.parent/'qwen15-parallel'
    with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
        arms=[]
        for i in (0,1):
            arm=Path(tmp)/str(i);arm.mkdir();arms.append(arm)
            for name in ('codec.py','data.py','model.py','train.py'):
                code=(q/'recipe'/name).read_text() if i else subprocess.check_output(['git','-C',str(q),'show',f'844d60e:sr-48/qwen15-control/{name}'],text=True)
                if name=='train.py':
                    for old,new in [('layers=2 if tiny else 8','layers=8'),('32768 if tiny else 8_388_608','524288 if tiny else 8_388_608')]:
                        assert code.count(old)==1;code=code.replace(old,new)
                (arm/name).write_text(code)
        subprocess.run([sys.executable,'-IB',str(q/'pair.py'),*arms,a.fit,a.panel,a.out,"--steps",str(a.steps)],check=True)
    def load(p): return json.loads(p.read_text())
    if a.steps==1536:
        long=load(a.out/'results.json'); shallow=load(here.parent/'coverage-transfer/long_results.json'); short=load(here/'factorial.json')
        rows=[]
        for seed,(r,sh,prev) in enumerate(zip(long,shallow,short)):
            assert r['steps']==sh['steps']==1536 and r['input_tokens']==sh['input_tokens']==393216
            for k in ('seed','repos','bytes','draws'): assert r[k]==sh[k]==prev['new_cell'][k]
            for i in (0,1):
                dst=a.out/f'{seed}-{i}'; ref=a.broad_reference/f'{seed}-{i}'
                assert (dst/'tokenizer.json').read_bytes()==(ref/'tokenizer.json').read_bytes()
                assert load(dst/'config.json')['layers']==8 and load(ref/'config.json')['layers']==2
                assert load(dst/'train_stats.json')['swa_steps']==load(ref/'train_stats.json')['swa_steps']
            rows.append(dict(new_cell=r,deep_minus_shallow=[a-b for a,b in zip(r['bpb'],sh['bpb'])],long_minus_short=[a-b for a,b in zip(r['bpb'],prev['new_cell']['bpb'])]))
        (a.out/'horizon.json').write_text(json.dumps(rows,indent=2)+'\n');return
    cells=[load(p) for p in [q/'results.json',q/'depth_results.json',here.parent/'coverage-transfer/results.json',a.out/'results.json']]
    rows=[]
    for seed in (0,1):
        stats=[]
        for i in (0,1):
            dst=a.out/f'{seed}-{i}';ref=a.broad_reference/f'{seed}-{i}'
            assert (ref/'tokenizer.json').read_bytes()==(dst/'tokenizer.json').read_bytes()
            cfg=load(dst/'config.json');assert cfg['layers']==8 and cfg['dim']==64 and cfg['context']==128
            stats.append(load(dst/'train_stats.json'))
        assert stats[0]['parameters']==stats[1]['parameters'] and stats[0]['swa_steps']==stats[1]['swa_steps']
        d=[]
        for cell in cells:
            r=cell[seed];assert (r['steps'],r['input_tokens'],r['bytes'],r['repos'],r['draws'],r['seed'])==(384,98304,704688,48,4608,seed); d.append(r['delta'])
        rows.append(dict(seed=seed,order='2-small,8-small,2-broad,8-broad',parallel_minus_serial=d,depth_x_coverage_change_in_layout_effect=(d[3]-d[2])-(d[1]-d[0]),new_cell=cells[-1][seed]))
    (a.out/'factorial.json').write_text(json.dumps(rows,indent=2)+'\n')


if __name__=='__main__': main()
