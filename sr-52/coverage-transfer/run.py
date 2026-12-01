"""Compare residual layouts using a less repetitive training shard, never dev."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile


def run(fit,panel,out,steps):
    here=Path(__file__).resolve().parent; parent=here.parent/'qwen15-parallel'
    with tempfile.TemporaryDirectory(dir='/tmp',prefix='sr52-coverage-') as t:
        arms=[]
        for key in ('serial','parallel'):
            arm=Path(t)/key;arm.mkdir();arms.append(arm)
            for name in ('model.py','train.py','data.py','codec.py'):
                s=(subprocess.check_output(['git','-C',str(here),'show',f'844d60e:sr-48/qwen15-control/{name}'],text=True) if key=='serial' else (parent/'recipe'/name).read_text())
                if name=='train.py':
                    anchor='32768 if tiny else 8_388_608'; assert s.count(anchor)==1;s=s.replace(anchor,'524288 if tiny else 8_388_608')
                if name=='data.py':
                    anchor='    return docs\n'; assert s.count(anchor)==1; s=s.replace(anchor,"    print('[shard]', seed,n,len(docs),sum(map(len,docs)),flush=True)\n"+anchor)
                (arm/name).write_text(s)
        log=subprocess.check_output([sys.executable,'-IB',str(parent/'pair.py'),*arms,fit,panel,out,'--steps',str(steps)],text=True); (out/'train.log').write_text(log)
    shards=[list(map(int,m)) for m in re.findall(r'^\[shard\] (\d+) (\d+) (\d+) (\d+)$',log,re.M)]; assert len(shards)==4
    rows=json.loads((out/'results.json').read_text()); ref_path=parent/'results.json' if steps==384 else here/'results.json'; refs=json.loads(ref_path.read_text())
    for row,ref in zip(rows,refs):
        i=row['seed']; assert shards[2*i]==shards[2*i+1] and shards[2*i][0]==i; _,source,docs,ids=shards[2*i];row.update(source_tokens=source,segments=docs,retokenized_ids=ids,reference=str(ref_path.parent.name+'/'+ref_path.name),reference_steps=ref['steps'],effect_minus_reference=row['delta']-ref['delta'],arm_changes=[b-a for a,b in zip(ref['bpb'],row['bpb'])]); print(row,flush=True)
    (out/'coverage.json').write_text(json.dumps(rows,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('fit','panel','out'):p.add_argument(k,type=Path)
    p.add_argument('--steps',type=int,choices=(384,1536),default=384)
    run(**vars(p.parse_args()))
