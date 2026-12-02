"""Split only stock groups of large matrices; profile the same seeded block update."""
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import check_cap as c


class Selective(c.check.train.MuonH):
    def __init__(self,model):
        super().__init__(model)
        old=self.groups
        self.groups={}
        for shape,idx in old.items():
            width=8 if min(shape)>=384 else len(idx)
            for start in range(0,len(idx),width):
                self.groups[shape,start]=idx[start:start+width]
        assert [i for ids in self.groups.values() for i in ids]==[i for ids in old.values() for i in ids]
        self.phase_groups=len(self.groups)


def main(path):
    with c.torch.device('meta'):
        opt=Selective(c.check.M.Inkling2Mini(c.check.PRODUCTION))
    expected=json.loads((HERE/'forward_pass.json').read_text())[0]
    with tempfile.TemporaryDirectory() as td, patch.object(c.check.train,'MuonH',Selective):
        row=c.phase.measure('A',Path(td)/'selective.json')
    del row['arm']
    row.update(groups=opt.phase_groups,logical_matrix_products=15*opt.phase_groups,
               equal=row['digest']==expected['digest'])
    assert row['equal'] and row['retained_bytes']==0
    print(row,flush=True)
    with path.open('x') as f: json.dump(row,f,indent=1)


if __name__=='__main__':
    if not __debug__: raise RuntimeError('assertions required')
    main(Path(sys.argv[1]))
