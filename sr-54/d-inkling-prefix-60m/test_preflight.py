"""Exercise the submitted stage-plan loop with scripted worst-rank probe readings."""
import ast
from pathlib import Path
from types import SimpleNamespace as NS

source = Path(__file__).parent / 'job/train.py'
tree = ast.parse(source.read_bytes())
loop, = [n for n in ast.walk(tree) if isinstance(n, ast.For) and ast.unparse(n.target) == '(T, B, _)' and 'control did not fit' in ast.unparse(n)]
probe_loop = compile(ast.Module([loop], []), str(source), 'exec')


def test(peaks):
    plan, calls = {}, []
    args = NS(checkpoint_prefix=None)
    def probe(args, n, t, *rest):
        calls.append((t, n, args.checkpoint_prefix))
        v = next(vals)
        if v is None:
            raise MemoryError()
        return v, v
    vals = iter(peaks)
    torch = NS(cuda=NS(OutOfMemoryError=MemoryError, empty_cache=lambda: None), tensor=lambda v, device: NS(item=lambda: v))
    exec(probe_loop, dict(stages=[(16384,16,.2),(32768,8,.7),(32768,16,2)], core=6, world=8,
                          max_local_toks=65536, args=args, device=None, rank=1, use_ddp=False,
                          ckpt_plan=plan, torch=torch, run_peak_gpu_preflight=probe))
    return list(plan.values()), [c[-1] for c in calls]


if __name__ == '__main__':
    assert test([40,40,62]) == ([0,0,2], [0,0,2])
    assert test([40,40,62.001,42]) == ([0,0,6],[0,0,2,6])
    assert test([None,42,40,60]) == ([6,0,2],[0,6,0,2])
    try:
        test([40,40,None,63])
    except RuntimeError as exc:
        assert 'control did not fit' in str(exc)
    else:
        raise AssertionError('unsafe fallback was accepted')
    print('Accepted safe candidate, retried over-limit and OOM candidates, rejected unsafe fallback.')
