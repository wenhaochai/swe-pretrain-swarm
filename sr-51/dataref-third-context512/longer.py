"""Test three vs two candidates under the frozen T512/B1 CPU protocol."""
import sys
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parents[1];sys.path[:0]=[str(base/'dataref-window-context512'),str(base/'dataref-third-replication')];import context as C,repeat as R
S=C.S;assert R.S is S and S.sha(Path(C.__file__))=='fbca9152935148b6f1d57cea719f5585a11d7d54210e4c21af93a833345e2283'
R.ref=Path('/tmp/sr51-ref-window-ctx512-v1');R.models={8:'87720f41285d0c7f94356a3ad4531f5a0484f60487b6e81f73025d0d1caaad35',9:'17f1bfb2084043fc82c27cae334cc4e427dd6d694c0e7e17a556e37b46e2833c'};R.scores={8:'277965eb9d7f5b30ab2df73718bdee62634f94f52da1462516ca808385d14b78',9:'11d200a0b4b3bbfb954e49965b65758958a9856a1ac965f699d307dca8ac5bfd'}

if __name__=='__main__':
    cmd=sys.argv[1];out=Path(sys.argv[2]).resolve()
    if cmd=='prepare':R.prepare(out)
    elif cmd in ('fit','pair'):
        s=int(sys.argv[3]);assert s in S.seeds and S.sha(out/'src'/'train.py')==R.trainer
        S.sources.update(control=S.sources['selector'],selector=out/'src');assert C.fit.__globals__['sources'] is S.sources and C.pair.__globals__['sources'] is S.sources
        if cmd=='fit':C.fit(out,s,'selector')
        else:
            C.pair(out,s);a=np.asarray(S.load(out/f'pair{s}.json'));b=np.asarray(S.load(R.ref/f'pair{s}.json'));assert np.array_equal(a[:,:3],b[:,:3]) and np.allclose(a[:,3],b[:,4],rtol=1e-7,atol=1e-7);(out/f'matched{s}').touch(exist_ok=False)
    elif cmd=='report':
        assert all((out/f'matched{s}').is_file() for s in S.seeds);S.report(out)
    else:raise ValueError(cmd)
