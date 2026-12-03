import unittest
from unittest.mock import patch

import numpy as np
import torch

import frozen_prior as fp


class CountTests(unittest.TestCase):
    def test_exact_smoothed_counts(self):
        # Only docs 0 and 2 count, once each, despite different p_inc. Poison
        # IDs in the other docs/gaps would fail if the fitter inspected them.
        toks = np.array([0, 1, 1, 2, 99, 99, 0, 3, 2, 99, 99, 99, 99, 99], np.uint32)
        cats = np.array([6, 7, 8, 5, 6, 6, 0, 7, 6, 6, 6, 6, 6, 6], np.uint8)
        offs = [(0, 4), (4, 5), (6, 9)] + [(i, i + 1) for i in range(9, 14)]
        p = [.01, 1., .85, np.inf, np.nan, -np.inf, -1., 0.]
        with patch.object(fp, '_COUNT_CHUNK', 2):
            result = fp.fit_log_ratio(toks, cats, offs, p, {1}, 5)
        want = np.log(np.array([2, 2, 2, 2, 1]) / 9) - np.log(np.array([3, 3, 3, 2, 1]) / 12)
        self.assertEqual(result.dtype, np.float32)
        np.testing.assert_allclose(result, want, rtol=1e-6)

    def test_empty_or_no_arguments(self):
        for cats, held in [([6], {0}), ([8], set())]:
            self.assertIsNone(fp.fit_log_ratio([0], cats, [(0, 1)], [1], held, 1))
        self.assertIsNone(fp.fit_log_ratio([], [], [], [], [], 4))

    def test_tag_fallback_is_background_only(self):
        # The first doc has a genuine all-6 prefix with a later non-6 tag;
        # the second is entirely fallback, including its final partial chunk.
        toks = [0, 0, 1, 1, 1, 1]
        with patch.object(fp, '_COUNT_CHUNK', 1):
            result = fp.fit_log_ratio(toks, [6, 6, 7, 6, 6, 6], [(0, 3), (3, 6)], [1, 1], [], 2)
            self.assertIsNone(fp.fit_log_ratio(toks, [6]*6, [(0, 6)], [1], [], 2))
        want = np.log(np.array([3, 2])/5) - np.log(np.array([3, 5])/8)
        np.testing.assert_allclose(result, want, rtol=1e-6)

    def test_whole_doc_budget_skips_oversize_and_holdout(self):
        # First eligible doc exceeds the entire budget; never read its tokens.
        # The held-out doc is in budget but also contains poison tokens.
        toks = [99, 99, 99, 99, 99, 1, 0, 0, 1]
        tags = [6, 6, 6, 0, 7, 7, 0, 6, 0]
        offs = [(0, 3), (3, 5), (5, 7), (7, 9)]
        def fit(cap):
            return fp.fit_log_ratio(toks, tags, offs, [1]*4, {1}, 3, max_tokens=cap)
        self.assertIsNone(fit(1))
        a = fit(2)
        b = fit(2)
        np.testing.assert_array_equal(a, b)
        expected = [fp.fit_log_ratio(toks, tags, [span], [1], [], 3) for span in offs[2:]]
        self.assertTrue(any(np.array_equal(a, result) for result in expected))

    def test_invalid_eligible_categories(self):
        for tag in (-1, 9, 6.5):
            with self.assertRaisesRegex(ValueError, 'category'):
                fp.fit_log_ratio([0], [tag], [(0, 1)], [1], [], 2)

    def test_bad_token_id(self):
        for token in (-1, 2**32 - 1):
            with self.assertRaises(ValueError):
                fp.fit_log_ratio([token], [6], [(0, 1)], [1], [], 2)


class CalibrationTests(unittest.TestCase):
    def test_matches_direct_probabilities(self):
        rows = torch.tensor([[1, 2, 3], [4, 0, 1], [-1, 1, 0], [3, 0, 4], [2, 2, 2]], dtype=torch.bfloat16)
        targets = torch.tensor([1, 0, 2, 2, 1])
        bias = torch.tensor([-.375, 1.5, .25], requires_grad=True)
        want = []
        for s in (0., .125, .25, .5, 1.):
            p = (rows.double() + s * bias.detach().double()).softmax(1)
            want.append(-p[torch.arange(5), targets].log().sum())
        before = rows.clone()
        for chunk in (1, 2, 9):
            got = fp.grid_nll(rows, targets, bias, chunk_rows=chunk)
            self.assertEqual(got.device, rows.device)
            self.assertFalse(got.requires_grad)
            torch.testing.assert_close(got, torch.stack(want), rtol=1e-6, atol=1e-7)
        self.assertTrue(torch.equal(before, rows))

    def test_empty_rows(self):
        got = fp.grid_nll(torch.empty(0, 3), torch.empty(0, dtype=torch.long), torch.ones(3))
        torch.testing.assert_close(got, torch.zeros(5, dtype=torch.float64))
        with self.assertRaises(ValueError):
            fp.grid_nll(torch.zeros(1, 3), torch.tensor([0]), torch.ones(3), chunk_rows=0)

    def test_selection_and_fallback(self):
        sums = torch.tensor([3., 2., 2., 4., 5.])
        self.assertIs(type(fp.select_scale(sums, 3)), float)
        self.assertEqual(fp.select_scale(sums, 3), .125)
        self.assertEqual(fp.select_scale([3, 4, 5, 6, 1], 2), 1.)
        for count in (0, -1, float('nan'), float('inf')):
            self.assertEqual(fp.select_scale(sums, count), 0.)
        for invalid in (0., -1., float('nan'), float('inf')):
            self.assertEqual(fp.select_scale([3., 1., 2., invalid, 4.], 2), 0.)


if __name__ == '__main__':
    unittest.main()
