"""Test probe with a synthetic dispatcher; this does not exercise the CUDA block."""
import sys
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, str(Path(__file__).resolve().parent))
from route_probe import verify_route

old = lambda x: x + 1
fallback = lambda x: x + 2
arm = lambda x: x + 3
m = SimpleNamespace(_MLP_POST_NORMED=old, _MLP_POST=fallback)
for mode, exception in [('good', None), ('wrong', ValueError), ('skip', ValueError), ('error', RuntimeError)]:
    try:
        with verify_route(m, arm, 12):
            for i in range(12):
                if mode == 'error':
                    raise RuntimeError('forward interrupted')
                if i == 11 and mode == 'wrong':
                    assert m._MLP_POST(i) == i+2
                elif not (i == 11 and mode == 'skip'):
                    assert m._MLP_POST_NORMED(i) == i+3
    except (ValueError, RuntimeError) as exc:
        assert type(exc) is exception, (mode, exc)
    else:
        assert exception is None, mode
    assert m._MLP_POST is fallback and m._MLP_POST_NORMED is old
print('Pass: selected, fallback, missing call, interrupted; restored callables each time.')
