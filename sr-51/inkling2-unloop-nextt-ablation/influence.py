"""Sensitivity of the fixed U0 contrasts to any single held repository. Descriptive only."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from report import ARMS, load_pair, publish
import numpy as np


def calculate(rows):
    # Seeds share repositories; compute contributions in bits then divide by surviving bytes.
    b = rows[0,:,0]; assert np.array_equal(b, rows[1,:,0])
    total = b.sum(); den = total-b
    if not np.all(den > 0): raise ValueError('single repo contains entire denominator')
    delta = rows[:,:,2:]-rows[:,:,1,None]
    bits = delta.sum(axis=1); omitted = (bits[:,None,:]-delta)/den[None,:,None]
    large = int(np.argmax(b)); result = {}
    for j, arm in enumerate(ARMS[1:]):
        x = omitted[:,:,j]
        result[arm] = dict(full=(bits[:,j]/total).tolist(), min_drop_one=x.min(1).tolist(),
                           max_drop_one=x.max(1).tolist(), both_seeds_win_after_drop=int(np.all(x<0,axis=0).sum()),
                           drop_largest=x[:,large].tolist(), repo_wins_both=int(np.all(delta[:,:,j]<0,axis=0).sum()))
    return dict(repos=len(b), positive_byte_repos=int((b>0).sum()), total_bytes=int(total),
                largest_repo_byte_fraction=float(b[large]/total), effective_byte_weighted_repos=float(total**2/np.dot(b,b)),
                comparisons=result)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('folder',type=Path); p.add_argument('out',type=Path)
    a=p.parse_args(); _, rows, hashes = load_pair(a.folder)
    publish(a.out,dict(seed_files=hashes,**calculate(rows)))
