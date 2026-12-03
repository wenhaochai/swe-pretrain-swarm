"""Use stock compile_blocks and opaque CPU convolution; substitute FX execution for Inductor lowering."""
import sys
from pathlib import Path
here = Path(__file__).resolve().parent
sys.path[:0] = [str(here), str(here.parent / 'kernel-v2-control/job')]
import torch
import model as M
import inkling_static_sconv
from arms import make_arms, config
from gate import check

inkling_static_sconv.patch(M)
try:
    make_arms(M)
except ValueError as exc:
    assert 'compile_blocks' in str(exc)
else:
    raise AssertionError('accepted an uncompiled baseline')

seen = []
def execute(gm, inputs):
    seen.append(config.activation_memory_budget)
    return gm.forward

M.compile_blocks(backend=execute)
stock, fallback = M._MLP_POST_NORMED, M._MLP_POST
arms = make_arms(M, inner=execute)
assert not seen and arms['A'] is stock
print(check(arms['A'], arms['B'], 'cpu'))
assert M._MLP_POST_NORMED is stock and M._MLP_POST is fallback
assert config.activation_memory_budget == 1. and set(seen) == {1., .75}, seen
print('Observed backend budgets:', seen)
