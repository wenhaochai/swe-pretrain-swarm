"""Test eight-row scalar backward tiles, comparing state-first and row-first query sums."""
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from one_history_actual import ar,torch,patch,probe,_ar1_history_bwd


def treatment(state_tiles,partial_mode=0):
    original=ar._BlockAttnRes1Fn
    class Kernel:
        def __getitem__(self,grid):
            return lambda *a,**kw: _ar1_history_bwd[grid](*a,STATE_TILES=state_tiles,PARTIAL_MODE=partial_mode,**kw)
    class Tiled(original):
        @staticmethod
        def backward(ctx,dy):
            with patch.object(ar,'_rows_per_cta',lambda *a:8),patch.object(ar,'_ar1_bwd_kernel',Kernel()):
                return original.backward(ctx,dy)
    return patch.object(ar,'_BlockAttnRes1Fn',Tiled)


if __name__=='__main__':
    torch.set_num_threads(1)
    assert sys.argv[1] in ('states-first','rows-first')
    with treatment(sys.argv[1]=='rows-first'):
        for row in json.loads(Path(__file__).with_name('one_history_actual_results.json').read_text())['cases']:
            probe(row['depth'],[row['scale']],ordered=True)
