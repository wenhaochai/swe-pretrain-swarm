"""Score the shallow and deep parallel checkpoints on exactly the same targets."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    ap=argparse.ArgumentParser()
    for key in ('shallow','deep','panel','out'): ap.add_argument(key,type=Path)
    a=ap.parse_args(); base=Path(__file__).resolve().parents[1]; parent=base/'qwen15-parallel'; code=parent/'recipe'
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        for seed in (0,1):
            for arm,source in enumerate((a.shallow,a.deep)):
                path=(source/f'{seed}-1').resolve(); c=json.loads((path/'config.json').read_text())
                assert c['layers']==(2,8)[arm] and c['dim']==64 and c['context']==128
                (root/f'{seed}-{arm}').symlink_to(path,target_is_directory=True)
        subprocess.run([sys.executable,'-IB',str(parent/'pair.py'),str(code),str(code),str(root),str(a.panel),str(a.out),'--steps','1536','--frozen',str(root)],check=True)
    prior=json.loads((base/'fresh-residual-panel/results.json').read_text()); result=json.loads((a.out/'results.json').read_text())
    assert len(prior)==len(result)==2
    for row,ref in zip(result,prior):
        assert row['bpb'][0]==ref['bpb'][1] and all(row[k]==ref[k] for k in ('draws','bytes','repos','seed','steps'))


if __name__=='__main__': main()
