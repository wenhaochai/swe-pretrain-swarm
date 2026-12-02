"""Run with TRITON_INTERPRET=1 python test_post_equiv.py (no model data or GPU)."""
import importlib.util
import os
from pathlib import Path

# Set these before importing torch, Triton or NumPy. Pin the standalone run too.
for var in ('OMP_NUM_THREADS', 'OMP_THREAD_LIMIT', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
            'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS',
            'NUMEXPR_MAX_THREADS', 'TBB_NUM_THREADS', 'GOTO_NUM_THREADS'):
    os.environ[var] = '1'
if __name__ == '__main__':
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
os.environ['TRITON_INTERPRET'] = '1'

import torch
from unittest.mock import patch


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ref = load('inkling_post_reference', '/opt/start/arch/inkling_2_mini/model.py')
fused = load('inkling_sublayers', Path(__file__).with_name('inkling_sublayers.py'))
bf = torch.bfloat16


def compare(label, values, oracle, candidate, dy):
    # The second seed is not a scalar multiple of the first. A retained VJP
    # must not overwrite saved intermediates needed by subsequent traversals.
    dy2 = dy.roll(1, -1).contiguous()

    def evaluate(fn, repeat):
        args = [v.detach().clone().requires_grad_() for v in values.values()]
        y = fn(*args)
        if repeat:
            torch.autograd.grad(y, args, dy, retain_graph=True)
        return [y.detach(), *torch.autograd.grad(y, args, dy2)]

    repeat = dy.shape[0] == 1
    expected, actual = evaluate(oracle, False), evaluate(candidate, repeat)
    if repeat:
        fresh = evaluate(candidate, False)
        for key, reused, new in zip(values, actual[1:], fresh[1:]):
            torch.testing.assert_close(reused, new, rtol=0, atol=0, msg=f'{label}: retained VJP {key}')
    errors = []
    for key, want, got in zip(['output', *values], expected, actual):
        assert got.shape == want.shape and got.dtype == want.dtype, (label, key)
        diff = (got.float() - want.float()).abs()
        max_abs = diff.max().item()
        rel_l2 = (diff.norm() / want.float().norm().clamp_min(1e-12)).item()
        print(f'{label:29s} {key:9s}  max_abs={max_abs:.6g}  rel_l2={rel_l2:.6g}')
        # Check both vector error and worst absolute error scaled by tensor peak.
        peak_tol, l2_tol = 0.008, 0.001
        if not (rel_l2 <= l2_tol and max_abs <= 1e-6 + peak_tol * want.abs().max().item()):
            errors.append(f'{label}: {key}')
    return errors


def test_post_equiv():
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    assert fused._use_triton(torch.empty(1))
    from triton.runtime.interpreter import InterpretedFunction
    assert isinstance(fused._static_sconv_to_f32_fwd_kernel, InterpretedFunction)
    gen = torch.Generator().manual_seed(5402)

    def rand(*shape, scale=1, dtype=torch.float32):
        return (torch.randn(shape, generator=gen) * scale).to(dtype)

    failures = []
    for n, d, inter, heads, hd in [(1, 33, 35, 3, 9), (19, 512, 672, 6, 64)]:
        cu = [0, 1] if n == 1 else [0, 5, 6, 17, n]
        masks = ref.build_doc_meta(torch.tensor(cu), n, 8192, 0.1)[-3:]
        caps = (4.0, 25.0)
        dy = rand(n, d)
        mlp = dict(x=rand(n, d), ln=1 + rand(d, scale=.2), wg=rand(inter, d, scale=d**-.5),
                   wu=rand(inter, d, scale=d**-.5), wd=rand(d, inter, scale=inter**-.5), conv=rand(4, 1, d, scale=.2))
        for recompute in (False, True):
            suffix = f'n={n} recompute={int(recompute)}'
            with patch.object(fused, 'RECOMPUTE_GU_DEFAULT', recompute):
                failures += compare('mlp '+suffix, mlp, lambda *a: ref._mlp_and_sconv(*a, *masks, *caps, 1e-6),
                        lambda *a: fused.fused_mlp_and_sconv(*a, *masks, *caps, 1e-6), dy)
                # Compose reference RMSNorm with the split API to compare the same graph.
                def prenorm(x, ln, *a):
                    h = ref.rms_norm_f32(x, ln, 1e-6).to(bf)
                    return fused.mlp_post_prenormed(h, *a, *masks, *caps)
                failures += compare('prenorm '+suffix, mlp, lambda *a: ref._mlp_and_sconv(*a, *masks, *caps, 1e-6),
                        prenorm, dy)

        width = heads * hd
        attn = dict(a=rand(n, heads, hd, dtype=bf), q=rand(n, d, dtype=bf), wg=rand(width, d, scale=d**-.5),
                    wo=rand(d, width, scale=width**-.5), conv=rand(4, 1, d, scale=.2))
        def preprojected(a, q, wg, wo, conv):
            raw = torch.nn.functional.linear(q, wg.to(bf))
            return fused.attn_post_preprojected(a, raw, wo, conv, *masks)
        for name, fn in [('attn', lambda *a: fused.fused_attn_out_and_sconv(*a, *masks)), ('preproj', preprojected)]:
            failures += compare(f'{name} n={n}', attn, lambda *a: ref._attn_out_and_sconv(*a, *masks), fn, dy)

    assert not failures, "Post equivalence discrepancies: " + ", ".join(failures)


if __name__ == '__main__':
    # Comparison failures are collected so all metrics are visible in one run.
    test_post_equiv()
    print('All post comparisons passed.')
