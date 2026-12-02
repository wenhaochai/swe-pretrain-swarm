"""Check the shipped gate reducer, actual trainer records and baseline checkpoints."""
import hashlib
import json
import sys
import tarfile
from pathlib import Path

import torch

w,reference=map(Path,sys.argv[1:]); here=Path(__file__).resolve().parent
sys.path.insert(0,str((w/'arch').resolve())); from ema_gate import compare
assert (here/'ema_gate.py').read_bytes()==(w/'arch/ema_gate.py').read_bytes()
with tarfile.open(w/'gate.tar.gz') as ar:
    assert len(ar.getmembers())==8 and all(m.isreg() and ar.extractfile(m).read()==(w/'src'/m.name).read_bytes()==(w/'arch'/m.name).read_bytes() for m in ar.getmembers())

def fake(scores,rev,size=64):
    order=(1,0,1,0,0,1) if rev else (0,1,0,1,1,0)
    return [(r,scores[r],size,100 if i<2 else 1+r) for i,r in enumerate(order)]

for rev in (0,1):
    for ema,choices,comparable in [((.9,.9),(True,True),True),((1.,1.),(False,False),True),
                                   ((1.-1.02e-5,1.-.98e-5),(True,False),False),
                                   ((.9,.90001),(True,True),False)]:
        raw=fake((1.,1.),rev); adapted=fake(ema,not rev)
        x,y,n,g=compare(raw,adapted,rev)
        assert (x,y,n)==(1.,ema[0],64) and (g['full_uses_ema'],g['prefix_uses_ema'])==choices and g['comparable']==comparable
        assert (g['warm_full_s'],g['warm_prefix_s'])==(4,8)
    raw=fake((99,99),rev,0); args=fake((99,99),not rev,0);assert not compare(raw,args,rev)[3]['comparable']
    raw=fake((1.,1.),rev); adapted=fake((.9,.9),not rev)
    for field,value in [(0,1-raw[0][0]),(1,float('nan')),(2,0),(2,-1),(3,0),(3,float('inf'))]:
        rows=[list(r) for r in raw];rows[0][field]=value
        try:compare(rows,adapted,rev)
        except ValueError:pass
        else:raise AssertionError((field,value))
    rows=[list(r) for r in raw];rows[-1][1]+=.001;assert not compare(rows,adapted,rev)[3]['comparable']

def summary(d): return json.loads((d/'config.json').read_text())['train_summary']
def weights(d): return torch.load(d/'model.pt',weights_only=True,map_location='cpu')
base=summary(reference); model=weights(reference); results={}
for arm in ('forward','reverse'):
    p=w/arm;s=summary(p);a=s['ema'];g=a['prefix_gate'];rp=compare(g['rows_raw'],g['rows_ema'],arm=='reverse')[3];assert rp==g and g['comparable']
    assert a['used_ema']==g['full_uses_ema']==base['ema']['used_ema'] and g['bytes']==a['val_bytes']==base['ema']['val_bytes']>0
    assert [a[k] for k in ('raw_bpb','ema_bpb')]==[base['ema'][k] for k in ('raw_bpb','ema_bpb')]
    assert s['steps']==base['steps']==6 and s['total_tokens']==base['total_tokens'] and [t['steps'] for t in s['stages']]==[2,3,1]
    q=weights(p);assert model.keys()==q.keys() and all(torch.equal(model[k],q[k]) for k in model)
    assert (p/'custom_tok.json').read_bytes()==(reference/'custom_tok.json').read_bytes();results[arm]=g
print(json.dumps(dict(gates=results,matched_weights=len(model),archive_sha256=hashlib.sha256((w/'gate.tar.gz').read_bytes()).hexdigest()),indent=2))
