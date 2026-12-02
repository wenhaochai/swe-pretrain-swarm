"""Fresh-process cap=8 then stock replay; compare each completed row to the archived forward pass."""
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import check_cap as c


def main(path):
    forward=json.loads((HERE/'forward_pass.json').read_text())
    expected={r['cap']:r for r in forward}
    with path.open('x',buffering=1) as out, tempfile.TemporaryDirectory() as td:
        for i,cap in enumerate((8,None)):
            ctor=c.check.train.MuonH
            # measure resolves MuonH.step from the constructor, so use a class.
            if cap is not None:
                class Eight(c.Capped):
                    def __init__(self,model): super().__init__(model,8)
                ctor=Eight
            with patch.object(c.check.train,'MuonH',ctor):
                r=c.phase.measure('A',Path(td)/f'events{i}.json')
            del r['arm']
            r.update(cap=cap,equal=r['digest']==expected[None]['digest'])
            assert r==expected[cap],(r,expected[cap])
            print(json.dumps(r),file=out,flush=True)
            print(r,flush=True)


if __name__=='__main__':
    if not __debug__: raise RuntimeError('assertions required')
    main(Path(sys.argv[1]))
