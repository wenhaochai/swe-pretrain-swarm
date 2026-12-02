import unittest

import torch

from temporal_write import KS, reference, recompute


class TemporalWriteTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)

    def test_forward_and_vjp(self):
        rng = torch.Generator().manual_seed(46)
        for lengths in ([1], [3], [1, 1, 1], [14, 1, 2, 1, 19]):
            ids = torch.repeat_interleave(torch.arange(len(lengths)), torch.tensor(lengths))
            n, d = len(ids), 7
            for zero in (False, True):
                with self.subTest(lengths=lengths, zero=zero):
                    x = torch.randn(d, n, generator=rng).T.requires_grad_()
                    ws = [torch.randn(k, 1, d, generator=rng).mul_(not zero).requires_grad_() for k in KS]
                    args = x, ids, *ws
                    y, ref = recompute(*args), reference(*args)
                    torch.testing.assert_close(y, ref, rtol=0, atol=0)
                    g = torch.randn(4, n, d, generator=rng).transpose(0, 1)
                    grads = torch.autograd.grad(y, (x, *ws), g)
                    expected = torch.autograd.grad(ref, (x, *ws), g)
                    for actual, want in zip(grads, expected):
                        torch.testing.assert_close(actual, want, rtol=2e-5, atol=4e-6)
                    if zero:
                        self.assertEqual(y[:, 1:].count_nonzero().item(), 0)
                        self.assertTrue(torch.equal(grads[0], g[:, 0]))
                        for dw in grads[1:]:
                            self.assertTrue(dw[:min(len(dw), max(lengths))].abs().sum((1, 2)).gt(0).all())

    def test_single_destination_support(self):
        # Last document starts at 15. Loss on its third token can only see lags 0..2.
        x = torch.arange(1., 20.).view(-1, 1).requires_grad_()
        ids = torch.tensor([0]*14 + [1] + [2]*4, dtype=torch.int32)
        ws = [torch.arange(1., k+1).view(k, 1).requires_grad_() for k in KS]
        y = recompute(x, ids, *ws)
        for branch in range(1, 4):
            scalar = y[17, branch, 0]
            self.assertEqual(scalar.item(), 18 + 2*17 + 3*16)
            dx, *dws = torch.autograd.grad(scalar, (x, *ws), retain_graph=True)
            expected = torch.zeros_like(x)
            expected[15:18, 0] = torch.tensor([3., 2., 1.])
            self.assertTrue(torch.equal(dx, expected))
            for b, dw in enumerate(dws, 1):
                expected = torch.zeros_like(dw)
                if b == branch:
                    expected[:3, 0] = torch.tensor([18., 17., 16.])
                self.assertTrue(torch.equal(dw, expected))


if __name__ == '__main__':
    unittest.main()
