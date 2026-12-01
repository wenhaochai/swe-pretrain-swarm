"""Evaluate nested window caps without extrapolating past a checkpoint's context."""
import argparse
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from compare import compare


def run(data,panel,short,long):
    common=compare(data,panel,[short,long],192,cap=256)
    native=compare(data,panel,[long],192,cap=1024)
    assert np.array_equal(common[:,0],native[:,0])
    delta=native[:,1]-common[:,2]; weights=common[:,0]
    ix=np.random.default_rng(52).integers(len(weights),size=(2000,len(weights)))
    print('same long checkpoint, 1024 minus 256 BPB, paired repo interval, wins',delta.sum()/weights.sum(),np.quantile(delta[ix].sum(1)/weights[ix].sum(1),[.025,.975]),sum(delta<0))


if __name__=='__main__':
    p=argparse.ArgumentParser();[p.add_argument(n,type=Path) for n in ('data','panel','short','long')];run(**vars(p.parse_args()))
