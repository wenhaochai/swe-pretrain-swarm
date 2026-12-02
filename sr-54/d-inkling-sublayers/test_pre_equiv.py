"""CPU-only attention-pre equivalence check. Run: TRITON_INTERPRET=1 python test_pre_equiv.py"""
import importlib.util
import os
from pathlib import Path
import unittest
from unittest.mock import patch

# Configure before torch/numpy/triton are loaded; affinity also covers native
# libraries that don't honor the usual thread-count environment variables.
os.environ['TRITON_INTERPRET'] = '1'
for key in ('OMP_NUM_THREADS', 'OMP_THREAD_LIMIT', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
            'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'NUMEXPR_MAX_THREADS', 'VECLIB_MAXIMUM_THREADS',
            'GOTO_NUM_THREADS', 'TBB_NUM_THREADS'):
    os.environ[key] = '1'
if __name__ == '__main__':
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})

import torch
from triton.runtime.interpreter import InterpretedFunction


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ref = load('inkling_reference', '/opt/start/arch/inkling_2_mini/model.py')
fused = load('inkling_sublayers', Path(__file__).with_name('inkling_sublayers.py'))


class TestPreEquiv(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        if torch.get_num_interop_threads() != 1:
            torch.set_num_interop_threads(1)

    def run_case(self, mode, ends, exact_dx=False):
        full, shared = mode == 'full', mode == 'sliding_shared'
        gen = torch.Generator().manual_seed(5400 + ends[-1])
        n, d, h, kv, hd, dr = ends[-1], 512, 6, 2, 64, 16

        def normal(*shape):
            return torch.randn(shape, generator=gen)

        inputs = {}
        for key in (('q_in',) if shared else ('q_in', 'k_in', 'v_in')):
            # Vary row norms to hit active and inactive clip branches.
            inputs[key] = (normal(n, d) * torch.linspace(.2, 3.5, n)[:, None]).bfloat16()
        for key, rows in [('wq', h*hd), ('wk', kv*hd), ('wv', kv*hd), ('wrel', h*dr), ('wsink', h)]:
            inputs[key] = normal(rows, d) / d**.5
        inputs['q_scale'] = 1 + normal(h*hd) * .2
        inputs['rel_scale'] = 1 + normal(h*dr) * .2
        for prefix in ('k', 'v'):
            inputs[prefix + ('_static_w' if full else '_sconv_w')] = normal(4, 1, kv*hd) * .35
            if full:
                inputs[prefix + '_wproj'] = normal(kv*4, d) / d**.5

        ls, m1, m2, m3 = ref.build_doc_meta(torch.tensor([0, *ends], dtype=torch.int32), n, 2, .2)[2:]
        meta = dict(H=h, KV=kv, hd=hd, d_rel=dr, qk_clip=8., rel_clip=4., eps=1e-6,
                    same1=m1, same2=m2, same3=m3)
        if full:
            meta['log_scale'] = ls  # fixed per-document metadata, not a parameter
        self.assertEqual(fused._use_triton(inputs['q_in']), not exact_dx)

        def evaluate(fn):
            leaves = {k: v.clone().requires_grad_() for k, v in inputs.items()}
            args = dict(leaves)
            if shared:
                args['k_in'] = args['v_in'] = args['q_in']
            return fn(**args, **meta), leaves

        expected, a = evaluate(ref._full_attn_pre if full else ref._sliding_attn_pre)
        actual, b = evaluate(fused.fused_full_attn_pre if full else fused.fused_sliding_attn_pre)
        self.assertEqual(len(actual), 5)
        cot = [normal(*t.shape).to(t.dtype) for t in expected]
        grad_a = torch.autograd.grad(expected, tuple(a.values()), cot)
        grad_b = torch.autograd.grad(actual, tuple(b.values()), cot)
        for phase, keys, obs, targets in [('fwd', ('q', 'k', 'v', 'rel', 'sinks'), actual, expected),
                                           ('grad', inputs, grad_b, grad_a)]:
            stats = []
            for key, got, want in zip(keys, obs, targets, strict=True):
                with self.subTest(mode=mode, n=n, phase=phase, tensor=key):
                    self.assertEqual(got.shape, want.shape)
                    self.assertEqual(got.dtype, want.dtype)
                    x, y = got.detach().float(), want.detach().float()
                    err = (x - y).abs()
                    rel = (err.norm() / y.norm().clamp_min(1e-12)).item()
                    peak = err.max().item()
                    stats.append((rel, peak, key))
                    if exact_dx and phase == 'grad' and key.endswith('_in'):
                        self.assertTrue(torch.equal(got, want), f'{key}: {int((got != want).sum())} unequal')
                    if phase == 'grad':
                        self.assertLessEqual(rel, .0015)
                        torch.testing.assert_close(x, y, rtol=.008, atol=.001 * y.abs().max().item() + 1e-6)
                    else:
                        torch.testing.assert_close(x, y, rtol=.008, atol=1e-6)
                        self.assertLessEqual(rel, .001)
            r, _, rk = max(stats)
            p, pk = max((p, k) for _, p, k in stats)
            print(f'{mode} N={n} {phase}: max_abs={p:.6g} ({pk}), worst_rel_L2={r:.6g} ({rk})', flush=True)

    def test_eager_dx_order(self):
        # Isolate the projection backward from interpreter BF16 cast behavior.
        # A packed dX or forward-order sum fails bitwise on these same inputs.
        with patch.object(fused, '_use_triton', return_value=False):
            for mode in ('sliding_shared', 'sliding_distinct', 'full'):
                with self.subTest(mode=mode, backend='eager'):
                    self.run_case(mode, (1, 7, 19, 35), exact_dx=True)

    def test_pre(self):
        for kernel in (fused._qrel_sink_clip_fwd_kernel, fused._qrel_sink_clip_bwd_kernel,
                       fused._dual_kv_sconv_norm_fwd_kernel, fused._dual_kv_norm_bwd_recompute_kernel,
                       fused._dual_kv_sconv_bwd_kernel):
            self.assertIsInstance(kernel, InterpretedFunction)
        for mode in ('sliding_shared', 'sliding_distinct', 'full'):
            for ends in ((1,), (1, 7, 19, 35)):
                with self.subTest(mode=mode, ends=ends):
                    self.run_case(mode, ends)


if __name__ == '__main__':
    unittest.main()
