"""Leave out each held-TRAIN session in a frozen matched width-transfer screen."""
import argparse
import json
import math
from pathlib import Path
import sys

import torch
sys.path.append('/task')
from nanotb import score


def run(runs, held, seeds):
    torch.set_num_threads(1)
    assert held.name == 'held.jsonl'
    for seed in seeds:
        arms = []
        for arm in ('control','parallel'):
            ck = runs/f'{seed}-{arm}'
            original = json.loads((ck/'score.json').read_text())
            n = original['sessions']
            rows = {}
            for rank in range(n):
                r = score.worker(str(runs/arm),str(ck),str(held),rank,n,None,
                                 device=torch.device('cpu'),causal=False)
                assert r['sessions']==1 and not r['offset_failures'] and not r['roundtrip_failures']
                key = r['per_session'][0]['id']
                assert key not in rows
                rows[key] = (r['bits_args'],r['bytes_args'])
            assert sum(b for _,b in rows.values()) == original['bytes_args']
            assert math.isclose(sum(x for x,_ in rows.values()),original['bits_args'],rel_tol=1e-9)
            arms.append(rows)
        c,p = arms
        assert c.keys()==p.keys() and all(c[k][1]==p[k][1] for k in c)
        ds = [(p[k][0]-x,b) for k,(x,b) in c.items()]
        bits = sum(x for x,_ in ds); size = sum(b for _,b in ds)
        loo = [(bits-x)/(size-b) for x,b in ds]
        print(json.dumps(dict(seed=seed,bytes=size,delta=bits/size,sessions=len(ds),
                              positive_bytes=sum(b>0 for _,b in ds),
                              wins=sum(x<0 and b>0 for x,b in ds),loo=[min(loo),max(loo)])),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('runs',type=Path); p.add_argument('held',type=Path); p.add_argument('seeds',nargs='+',type=int)
    run(**vars(p.parse_args()))
