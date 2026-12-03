"""Interpreter check of production row grouping and scratch reuse on a ragged final tile.
Shrink only the test scratch budget so a small CPU input crosses three tile boundaries.
"""
import os
os.environ['TRITON_INTERPRET'] = '1'
from contextlib import ExitStack
from pathlib import Path
import sys
from unittest.mock import patch
import torch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'job')); sys.path.insert(0,str(root))
from check_parity import enable_interpreter_rne
import inkling_attnres_v2 as ar


def compare(d,k):
    n = 29
    rows = ar._rows_per_cta(32768,ar._pick_block_d(d),k,3)
    assert rows == 4
    cap = 2*((k+1)*rows+2)*3*d*4
    torch.manual_seed(1294+k)
    def random(shape,dtype):
        return torch.randn(shape).to(dtype).requires_grad_()
    p = random((n,d),torch.bfloat16)
    states = [random((n,d),torch.bfloat16) for _ in range(k)]
    q,w = [random((3,d),torch.float32) for _ in range(2)]
    dy = tuple(torch.randn(n,d).to(torch.bfloat16) for _ in range(3))
    def run():
        y = ar._BlockAttnResNQFn.apply(p,q,w,1e-6,torch.bfloat16,*states)
        return torch.autograd.grad(y,(p,q,w,*states),dy)
    with ExitStack() as stack:
        enable_interpreter_rne(stack)
        stack.enter_context(patch.object(ar,'_rows_per_cta',return_value=rows))
        oracle = run()
        stack.enter_context(patch.object(ar,'_NQ_SCRATCH_BYTES',cap))
        tile = ar._nq_tile_rows(n,d,k,3,rows); assert tile == 8
        actual = run()
    stats=[]
    for i,(a,b) in enumerate(zip(oracle,actual)):
        delta = (a.float()-b.float()).abs()
        rel = (delta.norm()/a.float().norm().clamp_min(1e-10)).item()
        stats.append(rel)
        if i not in (1,2): assert torch.equal(a,b), (i,rel)
        else: assert rel < 1e-6,(i,rel)
    print(f'D={d} states={k} rows/CTA={rows} tile={tile} last={n%tile} max_grad_relL2={max(stats):.6g}',flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    for d,k in [(67,2),(1024,2),(1024,4)]: compare(d,k)
