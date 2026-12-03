"""Use the registered parent experiment unchanged except for the number of fresh fit windows."""
import hashlib
import json
from pathlib import Path
import sys
parent=Path(__file__).resolve().parent.parent/'inkling2-eb-bigram'
assert hashlib.sha256((parent/'screen.py').read_bytes()).hexdigest()=='b403c774e7cb644254687ed17da6d10c462c3b32b0fe645e3fa41ac2e45f8aed'
sys.path.insert(0,str(parent))
import screen as S
import numpy as np


def make(out,previous):
    original=S.proxy.train_rows
    def longer(tokens,offsets,seed):
        lens=np.maximum(0,offsets[:,1]-offsets[:,0]-127);ends=lens.cumsum()
        u=np.random.default_rng(seed+481).integers(ends[-1],size=1024);d=ends.searchsorted(u,side='right')
        a=offsets[d,0]+u-(ends[d]-lens[d]);assert np.all(a+128<=offsets[d,1])
        rows=np.stack([tokens[j:j+128] for j in a]).astype(np.int64)
        assert np.array_equal(rows[:128],original(tokens,offsets,seed));return rows
    S.proxy.train_rows=longer
    out.mkdir(exist_ok=False);S.make(out)
    old=json.loads(previous.read_text());new=json.loads((out/'inputs.json').read_text());assert new['layout']==old['layout'] and new['docs']==old['docs']
    ignore={'rows0','rows1'};h=new['hashes'];assert h.keys()==old['hashes'].keys() and all(h[k]==old['hashes'][k] for k in h.keys()-ignore)
    with np.load(out/'data.npz',allow_pickle=False) as data:
        for k in ignore:assert S.digest(data[k][:128])==old['hashes'][k]
    (out/'verified').touch(exist_ok=False)


if __name__=='__main__':
    S.torch.set_num_threads(1);S.torch.set_num_interop_threads(1);unit=sys.argv[1];out=Path(sys.argv[2])
    if unit=='make':make(out,Path(sys.argv[3]))
    elif unit=='arm':
        assert (out/'verified').exists();S.arm(out,*map(int,sys.argv[3:5]))
    elif unit=='report':S.report(out)
    else:raise ValueError(unit)
