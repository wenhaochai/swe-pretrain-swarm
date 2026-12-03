"""TRAIN-only v2 stock vs two-window paired screen; not included in recipe."""
import sys
from pathlib import Path
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parent/'dataref-window-transfer'));import study as S
assert S.sha(Path(S.__file__))=='fe542d90a8a8a8a66a370bd6cc795e9f1b8b4e609d75d9cb3af02c5da892474a'
ctrl=here.parent/'dataref-v2-control15';arms={'control':ctrl/'recipe','selector':here/'recipe'}
def verify():
    hashes=S.load(ctrl/'source-hashes.json');assert len(hashes)==13
    for a,src in arms.items():
        for n,h in hashes.items():assert S.sha(src/n)==('0da0b43a4813542071c2ab69571a69c74f97c14a244c378590c68794cc8ce08d' if a=='selector' and n=='train.py' else h)
        assert S.load(src/'budget.json')==dict(seconds=900,test_time_adaptation=False)
if __name__=='__main__':
    cmd=sys.argv[1];out=Path(sys.argv[2]).resolve();verify()
    if cmd=='prepare':S.prepare(out)  # inherited panel and fixture provenance checks, no training
    elif cmd=='work':
        s=int(sys.argv[3]);assert s in S.seeds;S.sources.update(arms)
        for a in S.arms:S.fit(out,s,a)
        S.pair(out,s)
    elif cmd=='report':S.report(out)
    else:raise ValueError(cmd)
