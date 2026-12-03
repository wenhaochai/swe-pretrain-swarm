"""Procedure tests only: mocked clock, allocator, synchronization, rank MAX."""
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import time_update as t

old, arm = object(), object()
m = SimpleNamespace(_MLP_POST_NORMED=old)
order = []
def update():
    assert m._MLP_POST_NORMED is arm
    order.append('update')
    return 'loss'
def reduce(v, op):
    assert m._MLP_POST_NORMED is old and op == t.dist.ReduceOp.MAX
    order.append('max')
    v.copy_(v.maximum(v.new_tensor([2., 1.])))

def fail():
    raise RuntimeError('update failed')

with patch.object(t.torch.cuda, 'synchronize', side_effect=lambda d: order.append('sync')), \
     patch.object(t.torch.cuda, 'reset_peak_memory_stats', side_effect=lambda d: order.append('reset')), \
     patch.object(t.torch.cuda, 'max_memory_allocated', return_value=2*2**30), \
     patch.object(t.time, 'perf_counter', side_effect=[0., .001, 1.]), \
     patch.object(t.dist, 'is_initialized', return_value=True), patch.object(t.dist, 'all_reduce', side_effect=reduce):
    assert t.measure(m, arm, 'cpu', update) == ('loss', [2., 2.])
    assert order == ['sync','reset','update','sync','max']
    try:
        t.measure(m, arm, 'cpu', fail)
    except RuntimeError as exc:
        assert str(exc) == 'update failed'
    else:
        raise AssertionError('masked update failure')
    assert m._MLP_POST_NORMED is old and order[-2:] == ['sync','reset']
print('Pass: selected arm, timed boundary, independent rank maxima, restoration and failure propagation.')
