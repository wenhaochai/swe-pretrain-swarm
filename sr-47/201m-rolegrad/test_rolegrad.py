"""CPU-only unit tests for the training role-gradient probe."""
import json
import unittest

import torch

from rolegrad import RoleGrad


class TestRoleGrad(unittest.TestCase):
    def setUp(self):
        self.probe = RoleGrad(2, 3, 'cpu', 11)
        self.W = torch.zeros(2, 3, requires_grad=True)
        self.w = torch.arange(1, 10, dtype=torch.float32)

    def batch(self, roles, targets, valid=None):
        n = len(roles)
        h = torch.ones(n, 3, requires_grad=True)
        self.probe.observe(h, self.W, torch.tensor(targets), torch.tensor(roles),
                           torch.ones(n, dtype=torch.bool) if valid is None else valid)
        self.assertIsNone(h.grad)
        self.assertIsNone(self.W.grad)

    def test_reference_lag_alignment_conflict_and_mass(self):
        # Past target is y=0. On the second call the current argument direction
        # flips, but alignment must still use the previous batch's reference.
        self.batch([6]*8 + [0]*8, [0]*16)
        self.assertEqual(self.probe.comparisons.tolist(), [0]*9)
        self.batch([0]*8 + [1]*8 + [7]*8, [0]*8 + [1]*16)
        self.assertGreater(self.probe.agree[0].item(), 0)
        self.assertLess(self.probe.agree[1].item(), 0)
        for _ in range(14):
            self.batch([6]*8 + [0]*8 + [1]*8 + [2], [0]*16 + [1]*9)
        out = self.probe.reweight(self.w)
        self.assertGreater(out[0], self.w[0])
        self.assertLess(out[1], self.w[1])
        self.assertTrue(torch.equal(out[2:], self.w[2:]))  # incl sparse, missing, and 6/7
        torch.testing.assert_close(out @ self.probe.count, self.w @ self.probe.count)
        self.assertEqual(json.loads(json.dumps(self.probe.report()))['comparisons'][2], 0)

    def test_invalid_rows_including_sentinels_and_nans(self):
        clean = RoleGrad(2, 3, 'cpu', 11)
        h = torch.arange(30, dtype=torch.float32).view(10, 3)
        y = torch.tensor([0, 1]*5)
        for role in (6, 0, 0, 0):
            c = torch.full((10,), role)
            clean.observe(h, self.W, y, c, torch.ones(10, dtype=torch.bool))
            self.probe.observe(torch.cat((h, torch.full((4, 3), float('nan')))), self.W,
                               torch.cat((y, torch.tensor([-100, 435, -8, 0]))),
                               torch.cat((c, torch.tensor([255, -1, role, 90]))),
                               torch.tensor([True]*10 + [False, False, True, True]))
        self.assertEqual(clean.report(), self.probe.report())
        torch.testing.assert_close(clean.ref, self.probe.ref)
        for n in (0, 20):
            self.probe.observe(torch.full((n, 3), float('nan')), self.W, torch.full((n,), -100),
                               torch.full((n,), 255), torch.zeros(n, dtype=torch.bool))
        self.assertEqual(self.probe.report()['sampled_valid'], clean.report()['sampled_valid'])
        torch.testing.assert_close(self.probe.ref, clean.ref)
        torch.testing.assert_close(self.probe.count, clean.count)
        torch.testing.assert_close(self.probe.agree, clean.agree)

    def test_head_gradient_against_autograd(self):
        g = torch.Generator().manual_seed(7)
        W = torch.randn((2, 3), generator=g, requires_grad=True)
        h = torch.randn((23, 3), generator=g)
        y = torch.randint(2, (23,), generator=g)
        c = torch.tensor([6]*12 + [7]*3 + [0]*8)
        self.probe.observe(h, W, y, c, torch.ones_like(y, dtype=torch.bool))
        loss = torch.nn.functional.cross_entropy(h[:15] @ W.T, y[:15], reduction='sum')
        grad, = torch.autograd.grad(loss, W)
        expected = .08 * (self.probe.U.T @ grad @ self.probe.V).flatten()
        torch.testing.assert_close(self.probe.ref, expected, atol=5e-7, rtol=2e-5)

    def test_no_argument_signal_and_sampling_cap(self):
        n = 3*self.probe.sample_cap
        for _ in range(8):
            self.batch([3]*n, [1]*n)
        self.assertEqual(self.probe.seen[3], self.probe.sample_cap*8)
        self.assertTrue(torch.equal(self.probe.reweight(self.w), self.w))
        self.assertEqual(self.probe.comparisons.sum(), 0)


if __name__ == '__main__':
    unittest.main()
