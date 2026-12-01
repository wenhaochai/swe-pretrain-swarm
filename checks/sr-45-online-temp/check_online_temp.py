"""Independent CPU checks for exp07/online_temp.py. Run with python -B."""
import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'sr-45/online-temp'))
from online_temp import transform

ENTER, LEAVE, EOT, EOS = 8, 9, 10, 11
V = 12


def random_logits(n):
    return torch.randn(n, V, generator=torch.Generator().manual_seed(311))


def apply(ids, logits, adaptive=True, beta=1.0):
    result = logits.clone()
    original_ids = ids.clone()
    with torch.no_grad():
        returned = transform(ids, result, ENTER, LEAVE, EOT, EOS, beta, adaptive)
    if returned is not result:
        raise AssertionError('transform must return the input logits object')
    torch.testing.assert_close(ids, original_ids, rtol=0, atol=0)
    return result


def calibration(n=2048):
    # All predictions favor 0; it actually occurs three quarters of the time.
    ids = torch.zeros(n, dtype=torch.long)
    ids[1::4] = 1
    ids[0] = ENTER
    x = torch.zeros(n, V)
    x[:, 0] = 7
    return ids, x


class OnlineTempTest(unittest.TestCase):
    def test_fixed_rows_and_inplace(self):
        ids = torch.tensor([4, LEAVE, ENTER, 2, 3, LEAVE, 2, ENTER, EOT,
                            3, ENTER, 1, EOS, 0, ENTER])
        x = random_logits(len(ids))
        expected = x.clone()
        active = [2, 3, 4, 7, 10, 11, 14]
        expected[active] *= 0.75
        torch.testing.assert_close(apply(ids, x, False, .75), expected)
        outside = [i for i in range(len(ids)) if i not in active]
        torch.testing.assert_close(apply(ids, x, True, .75)[outside], x[outside], rtol=0, atol=0)

    def test_future_edits_and_truncation(self):
        ids, x = calibration(615)
        ids[263:267] = torch.tensor([LEAVE, EOS, 3, ENTER])
        baseline = apply(ids, x)
        for n in (1, 65, 193, 263, 265, 409):
            with self.subTest(prefix=n):
                # No future rows at all, or an adversarial continuation with new
                # delimiters, EOS at the first unseen token, and different logits.
                torch.testing.assert_close(apply(ids[:n], x[:n]), baseline[:n])
                future = ids.clone()
                future[n:] = 2
                future[n::31] = EOS
                future[n+1::31] = ENTER
                alt = x.clone()
                alt[n:] = 6 * random_logits(len(ids) - n)
                torch.testing.assert_close(apply(future, alt)[:n], baseline[:n])

    def test_reset_at_arbitrary_positions(self):
        suffix, sx = calibration(521)
        suffix[:4] = torch.tensor([EOS, 0, 0, ENTER])
        fresh = apply(suffix, sx)
        for n in (1, 79, 256, 387):
            with self.subTest(eos_index=n):
                past, px = calibration(n)
                past[1:] = 1  # strong evidence before EOS, including an open call
                full = apply(torch.cat((past, suffix)), torch.cat((px, sx)))
                torch.testing.assert_close(full[n:], fresh)
                torch.testing.assert_close(full[n:n+3], sx[:3], rtol=0, atol=0)

    def test_evidence_uses_only_call_predictions(self):
        ids, x = calibration(1024)
        ids[200], ids[601] = LEAVE, ENTER
        original = apply(ids, x)
        # Alter ordinary text and predictions only in the inactive span. This
        # must not change evidence used by the subsequent, identical call.
        changed_ids, changed_x = ids.clone(), x.clone()
        changed_ids[201:601] = 5
        changed_x[200:601] = 10 * random_logits(401)
        torch.testing.assert_close(apply(changed_ids, changed_x)[601:], original[601:])

    def test_next_token_alignment(self):
        n = 1024
        ids = torch.arange(n) % 4
        x = torch.zeros(n, V)
        x.scatter_(1, ((ids + 1) % 4)[:, None], 7.)
        ids[0] = ENTER
        # Success and failure streams have the same logits and outcome counts;
        # observed outcomes differ only by a phase shift. Scoring logit row t
        # against ids[t] instead of ids[t+1] cannot pass this comparison.
        wrong = ids.clone()
        wrong[1:] = (wrong[1:] + 1) % 4
        def sharpness(stream):
            late = apply(stream, x)[n//2:]
            return (late.amax(1) - late.amin(1)).mean().item()
        self.assertGreater(sharpness(ids), sharpness(wrong) + .001)

        # Uniform logits before row k supply no gradient or curvature. A single
        # informative row can affect row k+1, but not itself, even inside a tile.
        for k in (37, 127, 128):
            with self.subTest(evidence_row=k):
                stream = torch.zeros(260, dtype=torch.long)
                stream[0] = ENTER
                probe = torch.zeros(len(stream), V)
                probe[k:k+2, 0] = 7
                alt = stream.clone()
                alt[k+1] = 1
                a, b = apply(stream, probe), apply(alt, probe)
                torch.testing.assert_close(a[:k+1], b[:k+1])
                self.assertGreater(float(a[k+1, 0] - a[k+1, 1]),
                                   float(b[k+1, 0] - b[k+1, 1]) + 1e-5)

    def test_softmax_shift_invariance(self):
        ids, x = calibration(781)
        x += .1 * random_logits(len(ids))
        shifts = torch.randint(-30, 31, (len(ids), 1), generator=torch.Generator().manual_seed(18))
        for adaptive in (False, True):
            with self.subTest(adaptive=adaptive):
                a = apply(ids, x, adaptive, .94).log_softmax(-1)
                b = apply(ids, x + shifts, adaptive, .94).log_softmax(-1)
                torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-5)

    def test_overconfidence_and_evidence(self):
        ids, x = calibration()
        out = apply(ids, x)
        # Evaluate delayed predictions on strictly later realized tokens.
        late = slice(len(ids)//2, -1)
        target = ids[len(ids)//2+1:]
        before = F.cross_entropy(x[late], target).item()
        after = F.cross_entropy(out[late], target).item()
        self.assertTrue(torch.isfinite(out).all())
        self.assertLess(after, before - .001, f'future NLL {after} vs identity {before}')
        # Check effective inverse temperature via margins, not additive offsets.
        scale = (out[:, 0] - out[:, 1]) / 7
        self.assertTrue(((scale >= .8 - 1e-6) & (scale <= 1.2 + 1e-6)).all(),
                        'scale outside adaptive bounds [0.8, 1.2]')
        # With unchanged logits but every favored outcome realized, later
        # predictions should be sharper than under the overconfident history.
        good = ids.clone()
        good[1:] = 0
        confident = apply(good, x)
        self.assertGreater((confident[late, 0] - confident[late, 1]).mean().item(),
                           (out[late, 0] - out[late, 1]).mean().item() + .001)


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
