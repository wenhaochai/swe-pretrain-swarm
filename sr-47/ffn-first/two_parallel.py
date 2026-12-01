"""Test parallel branches in blocks 1 and 2 versus block 1 alone."""
import argparse
from pathlib import Path
import shutil
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from parallel_replication import run


def compare(parent_code, parent_fits, baseline, full, fixture, out):
    code = out/'code'
    shutil.copytree(parent_code,code,ignore=shutil.ignore_patterns('__pycache__'))
    model = code/'model.py'
    text = model.read_text()
    old = 'FFNFirstBlock if j == 0 else Block'
    assert text.count(old)==1
    model.write_text(text.replace(old,'FFNFirstBlock if j < 2 else Block'))
    run(parent_code,code,baseline,full,fixture,out,upper_ref=parent_fits)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('parent_code','parent_fits','baseline','full','fixture','out'):
        p.add_argument(k,type=Path)
    compare(**vars(p.parse_args()))
