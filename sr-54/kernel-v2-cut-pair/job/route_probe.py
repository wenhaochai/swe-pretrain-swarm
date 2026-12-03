"""Check dispatch outside timed updates. Never leave counting wrappers on timed paths."""
from contextlib import contextmanager


@contextmanager
def verify_route(module, arm, expected):
    """Bracket a single untimed forward only (not backward/checkpoint replay)."""
    normalized, fallback = module._MLP_POST_NORMED, module._MLP_POST
    counts = [0, 0]
    def selected(*args, **kw):
        counts[0] += 1
        return arm(*args, **kw)
    def other(*args, **kw):
        counts[1] += 1
        return fallback(*args, **kw)
    module._MLP_POST_NORMED, module._MLP_POST = selected, other
    try:
        yield
        if counts != [expected, 0] or expected <= 0:
            raise ValueError(f'v2 route normalized/fallback counts {counts}; expected [{expected}, 0]')
    finally:
        module._MLP_POST_NORMED, module._MLP_POST = normalized, fallback
