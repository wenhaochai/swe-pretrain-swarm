"""Repeat the three matched sliding-window fits on different seeds and test repositories."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'inkling2-window-decompose'))
from study import run

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seed',type=int,choices=(83,149),required=True)
    run(ap.parse_args().seed,independent_panel=True)
