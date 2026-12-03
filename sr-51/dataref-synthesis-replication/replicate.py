"""Repeat the frozen novelty-weighted two-window rule on the disjoint panel."""
import sys
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parents[1];sys.path.insert(0,str(base/'dataref-synthesis-window'));import synthesis as Y
T=Y.R.T;S=T.S;trainer='bed1c7d5a691a8ef2ff1d77018156e587396bbdc71571b54a71a5fd6f63de3bc'
assert S.sha(Path(Y.__file__))=='e2d805dd62950dee61f6fd2ee4898a4e9a2b88ef0a8b5ed1d449ff98a09bdd4c'

def prepare(out):
    # Reuse the disjoint fixture and checkpoint gates, replacing only the patch and its oracle.
    def exact(text):
        import hashlib
        assert hashlib.sha256(text.encode()).hexdigest()==trainer
    T.old,T.new,T.validate=Y.old,Y.new,exact;T.prepare(out);assert S.sha(out/'src'/'train.py')==trainer

if __name__=='__main__':
    cmd=sys.argv[1];out=Path(sys.argv[2]).resolve()
    if cmd=='prepare':prepare(out)
    elif cmd in ('fit','pair'):
        s=int(sys.argv[3]);assert s in S.seeds and S.sha(out/'src'/'train.py')==trainer;S.data=T.ref/'data';S.sources['control']=S.sources['selector'];S.sources['selector']=out/'src'
        if cmd=='fit':S.fit(out,s,'selector')
        else:
            S.pair(out,s);a=np.array(S.load(out/f'pair{s}.json'));b=np.array(S.load(T.ref/f'pair{s}.json'));assert np.array_equal(a[:,:3],b[:,:3]) and np.allclose(a[:,3],b[:,4],rtol=1e-7,atol=1e-7);(out/f'matched{s}').touch(exist_ok=False)
    elif cmd=='report':
        assert all((out/f'matched{s}').is_file() for s in S.seeds);S.report(out)
    else:raise ValueError(cmd)
