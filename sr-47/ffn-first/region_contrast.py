"""Partition paired held-TRAIN worker totals into disjoint scoring regions."""
import argparse
import json
import math
from pathlib import Path


def regions(r, field):
    vals = [r[field+s] for s in ('_args','_tool','','_all')]
    parts = [v-prev for v,prev in zip(vals,[0]+vals[:-1])]
    assert min(parts)>0 and math.isclose(sum(parts),vals[-1])
    return parts


def compare(root,seed):
    c,p = [json.loads((root/f'{seed}-{arm}'/'score.json').read_text()) for arm in ('control','parallel')]
    for r in (c,p):
        assert r['causal']['ok'] and not r['roundtrip_failures'] and not r['offset_failures']
    for key in ('tokens','scored_tokens','model_tokens','sessions'):
        assert c[key]==p[key]
    n = regions(c,'bytes'); assert n==regions(p,'bytes')
    parts = {}
    for label,b,x,y in zip(('args','shell','reply','remaining'),n,regions(c,'bits'),regions(p,'bits')):
        parts[label] = {'bytes':b,'delta':(y-x)/b}
    print(json.dumps(dict(seed=seed,regions=parts)))


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('root',type=Path); p.add_argument('seeds',type=int,nargs='+')
    args=p.parse_args()
    for seed in args.seeds: compare(args.root,seed)
