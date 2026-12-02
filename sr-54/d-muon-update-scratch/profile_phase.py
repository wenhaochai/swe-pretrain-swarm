"""Scope CPU tensor allocator events to the block-matrix portion of MuonH.step."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from profile_list import allocation_trace, check


class EndPhase(Exception): pass


def at_group(group):
    if group=='head': raise EndPhase
    assert group=='muon'


def measure(arm,trace):
    torch.manual_seed(54)
    model=check.M.Inkling2Mini(dict(check.PRODUCTION,vocab=64))
    model.init_weights(54)
    opt=check.train.MuonH(model)
    for p,b in zip(opt.muon,opt.buf,strict=True):
        p.grad=torch.randn_like(p)
        b.normal_()
    step=check.train.MuonH.step if arm=='A' else check.modified_step()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],profile_memory=True) as prof:
        try:
            step(opt,.02,.008,wait=at_group)
        except EndPhase:
            pass
        else:
            raise AssertionError('did not stop before head update')
    row=allocation_trace(prof,trace)
    digest=hashlib.sha256()
    for p,b in zip(opt.muon,opt.buf,strict=True):
        for x in (p,b,p.grad):
            assert torch.isfinite(x).all()
            digest.update(x.detach().numpy())
    return dict(arm=arm,matrices=len(opt.muon),digest=digest.hexdigest(),**row)


def main(path):
    rows=[]
    with tempfile.TemporaryDirectory() as td:
        for i,arm in enumerate('ABBA'):
            rows.append(measure(arm,Path(td)/f'phase{i}.json'))
            print(rows[-1],flush=True)
    assert len({r['digest'] for r in rows})==1
    assert rows[0]['peak_bytes']==rows[3]['peak_bytes'] and rows[1]['peak_bytes']==rows[2]['peak_bytes']
    with path.open('x') as f: json.dump(dict(torch=str(torch.__version__),rows=rows),f,indent=1)


if __name__=='__main__':
    if not __debug__: raise RuntimeError('assertions required')
    main(Path(sys.argv[1]))
