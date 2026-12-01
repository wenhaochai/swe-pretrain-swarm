"""Compare using the parallel layout only in block one versus in every block."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    ap=argparse.ArgumentParser()
    for field in ('first_only','all_parallel','panel','out'):ap.add_argument(field,type=Path)
    ap.add_argument("--seed",type=int,choices=(0,1))
    a=ap.parse_args();base=Path(__file__).resolve().parents[1];q=base/'qwen15-parallel';code=q/'recipe';sys.path.insert(0,str(base/'residual-placement'))
    from study import mixed
    with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
        root=Path(tmp);first=root/'first';mixed(code,first,True,8)
        p=first/'model.py';s=p.read_text();old=str((True,)*4+(False,)*4);assert s.count(old)==1;p.write_text(s.replace(old,str((True,)+(False,)*7)))
        seeds=(0,1) if a.seed is None else (a.seed,)
        for seed in seeds:
            paths=[a.first_only/f'{seed}-0',a.all_parallel/f'{seed}-1']; stats=[json.loads((d/'train_stats.json').read_text()) for d in paths]
            assert all(stats[0][k]==stats[1][k] for k in ('parameters','steps','input_tokens','swa_steps','seed')) and stats[0]['steps']==384
            assert (paths[0]/'config.json').read_bytes()==(paths[1]/'config.json').read_bytes()
            for i,path in enumerate(paths):(root/f'{seed}-{i}').symlink_to(path.resolve(),target_is_directory=True)
        pair=q/'pair.py'
        if a.seed is not None:
            src=pair.read_text();anchor='for seed in (0,1):';assert src.count(anchor)==1
            pair=root/'pair_one.py';pair.write_text(src.replace(anchor,f'for seed in {seeds}:'))
        subprocess.run([sys.executable,'-IB',str(pair),first,code,root,a.panel,a.out,'--frozen',root],check=True)
    rows=json.loads((a.out/'results.json').read_text());assert [r["seed"] for r in rows]==list(seeds) and all((r['repos'],r['draws'],r['bytes'])==(48,4608,769962) for r in rows)


if __name__=='__main__':main()
