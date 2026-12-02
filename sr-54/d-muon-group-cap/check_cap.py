"""Change only the lists of independent matrices passed to stock MuonH.step."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'d-muon-update-scratch'))
import profile_phase as phase
from profile_list import check


def cap_groups(opt,cap):
    groups={}
    for shape,idx in opt.groups.items():
        for start in range(0,len(idx),cap):
            groups[shape,start]=idx[start:start+cap]
    assert [i for ids in groups.values() for i in ids]==[i for ids in opt.groups.values() for i in ids]
    opt.groups=groups


class Capped(check.train.MuonH):
    def __init__(self,model,cap):
        super().__init__(model)
        cap_groups(self,cap)


def phase_probe(path):
    rows=[]
    with tempfile.TemporaryDirectory() as td:
        for i,cap in enumerate([None,8,4,4,8,None]):
            ctor=check.train.MuonH
            if cap:
                class Arm(Capped):
                    def __init__(self,model): super().__init__(model,cap)
                ctor=Arm
            with patch.object(check.train,'MuonH',ctor):
                row=phase.measure('A',Path(td)/f'phase{i}.json')
            del row['arm']
            row.update(cap=cap,equal=row['digest']==(rows[0]['digest'] if rows else row['digest']))
            rows.append(row)
            print(row,flush=True)
    assert all(a['peak_bytes']==b['peak_bytes'] and a['digest']==b['digest'] for a,b in zip(rows,rows[::-1]))
    with path.open('x') as f: json.dump(rows,f,indent=1)


def trajectory_probe(path):
    # Reuse the parent two-model test. Only the second optimizer is regrouped.
    stock=check.train.MuonH
    rows=[]
    for cap in (4,8):
        torch.manual_seed(54)
        def capped_step(opt,*args,**kwargs):
            if not opt.t:
                cap_groups(opt,cap)
            return stock.step(opt,*args,**kwargs)
        with patch.object(check,'modified_step',lambda:capped_step):
            rows.append(dict(cap=cap,trajectory=check.trajectory()))
    print(rows,flush=True)
    with path.open('x') as f: json.dump(rows,f,indent=1)


if __name__=='__main__':
    if not __debug__: raise RuntimeError('requires assertions enabled')
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode',choices=['phase','trajectory'])
    ap.add_argument('path',type=Path)
    args=ap.parse_args()
    (phase_probe if args.mode=='phase' else trajectory_probe)(args.path)
