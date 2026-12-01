"""Patch the pinned owner's exact step body for matched CPU diagnostics only."""
import hashlib
import inspect
from pathlib import Path
import sys
import textwrap

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent/'inkling-nesterov'), str(HERE.parent/'inkling-ns-scratch')]
from nesterov import directions
from ns_scratch import newton_schulz
from group_directions import direction_stack


def optimizer(T, grouped):
    assert hashlib.sha256(Path(T.__file__).read_bytes()).hexdigest() == 'cbc8e4986c192e4c9a7693bd9343c6040dff942ffea0bf9e0b67fc82c33693d5'
    src = textwrap.dedent(inspect.getsource(T.MuonH.step))
    expr = 'upd = torch._foreach_add(g, torch._foreach_mul(self.buf, self.m))'
    stack = 'torch.stack([upd[i].mT if t else upd[i] for i, t in zip(idx, tr)])'
    assert src.count(expr) == src.count(stack) == 1
    src = src.replace(expr, '' if grouped else 'upd = directions(g, self.buf, self.m)')
    if grouped: src = src.replace(stack, 'direction_stack(g, self.buf, self.m, idx, tr)')
    ns = dict(vars(T), directions=directions, newton_schulz=newton_schulz, direction_stack=direction_stack)
    exec(src, ns)
    return type('PhaseOptimizer', (T.MuonH,), {'step': ns['step']})
