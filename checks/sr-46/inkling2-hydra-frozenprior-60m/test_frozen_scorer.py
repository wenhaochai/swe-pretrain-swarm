"""Small CPU round trips through the scorer's real load and logits APIs."""
import json
from pathlib import Path
import tempfile
import unittest

import torch

import model as M


class FrozenScorerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vocab = 258
        cls.cfg = dict(vocab=cls.vocab, hidden=8, layers=0, hydramem_mode='none',
                       seq_len=2051, bos_id=256, eos_id=257)
        cls.model = M.Inkling2Mini(cls.cfg).eval()
        cls.model.init_weights(46)
        cls.tok = M.CopyTikTok(r'.+', {bytes([i]): i for i in range(256)},
                               {'<bos>': 256, '<eos>': 257}, cls.vocab, 256, 257)
        cls.bias = .125 * torch.linspace(-2.34, 4.56, cls.vocab)

    def load(self, extra_cfg=None, extra_sd=None):
        with tempfile.TemporaryDirectory() as path:
            p = Path(path)
            self.tok.save(str(p / 'custom_tok.json'))
            (p / 'config.json').write_text(json.dumps({'model': self.cfg, **(extra_cfg or {})}))
            torch.save({**self.model.state_dict(), **(extra_sd or {})}, p / 'model.pt')
            return M.load(path, 'cpu').eval()

    @torch.no_grad()
    def test_all_rows_and_zero_identity(self):
        old = self.load()
        zero = self.load({'frozen_prior_strength': 0})
        pos = self.load({'frozen_prior_strength': .125}, {'frozen_logit_bias': self.bias})
        # Cross the scorer's 4096-row projection boundary and include EOS and padding-like IDs.
        ids = torch.arange(4102).remainder(self.vocab).reshape(2, 2051)
        cu, mx = M.doc_boundaries(ids, eos_id=257)
        h = self.model.hidden(ids.reshape(-1), cu, mx)
        w = self.model.lm_head.weight.to(h.dtype).t().contiguous()
        expected = torch.cat([(x @ w).float() for x in h.split(4096)]).view(2, 2051, -1)
        for wrapper in (old, zero):
            self.assertTrue(torch.equal(wrapper.logits(ids), expected))
        out = pos.logits(ids)
        self.assertEqual(out.dtype, torch.float32)
        self.assertTrue(torch.equal(out, expected + self.bias))
        self.assertEqual(pos.model.param_counts(), self.model.param_counts())
        self.assertEqual(set(pos.model.state_dict()), set(self.model.state_dict()))
        self.assertFalse(getattr(pos, 'test_time_adaptation', False))
        # Calibration must be able to project a subset to unadjusted logits, even on a biased wrapper.
        rows = torch.tensor([4095, 4096, 4097, 0])
        raw = torch.empty(len(rows), self.vocab)
        self.assertIs(pos._project_rows(h[rows], raw), raw)
        self.assertTrue(torch.equal(raw, h[rows] @ w))
        # No input, reset, or repeated call mutates the vector or affects future calls.
        changed = ids.clone(); changed[:, 500:] = 23
        self.assertTrue(torch.equal(pos.logits(changed)[:, :500], out[:, :500]))
        pos.reset()
        self.assertTrue(torch.equal(pos.logits(ids), out))
        for shape in ((0, 3), (1, 0)):
            self.assertEqual(pos.logits(torch.empty(shape, dtype=torch.long)).shape, (*shape, self.vocab))

    def test_invalid_artifacts_fail_closed(self):
        def check_zero(extra_cfg, extra_sd):
            wrapper = self.load(extra_cfg, extra_sd)
            self.assertIsNone(wrapper._frozen_logit_bias)
            self.assertTrue(torch.equal(wrapper.logits(ids), base))

        ids = torch.tensor([[0, 24, 46]])
        base = self.load().logits(ids)
        for bad in (-.1, .375, float('nan'), float('inf'), '1', True):
            with self.subTest(strength=bad):
                check_zero({'frozen_prior_strength': bad}, {'frozen_logit_bias': self.bias})
        for strength in ({}, {'frozen_prior_strength': 0}):
            with self.subTest(cfg=strength):
                check_zero(strength, {'frozen_logit_bias': self.bias})
        for bad in (None, 1, self.bias[1:], self.bias[None], self.bias.double(),
                    torch.full_like(self.bias, float('nan')), torch.full_like(self.bias, float('inf')),
                    torch.ones(2*self.vocab)[::2]):
            with self.subTest(value=type(bad)):
                check_zero({'frozen_prior_strength': .5}, {} if bad is None else {'frozen_logit_bias': bad})
        with self.assertRaisesRegex(RuntimeError, 'Unexpected key'):
            self.load({'frozen_prior_strength': .5}, {'frozen_logit_bias': self.bias, 'unexpected': self.bias})


if __name__ == '__main__':
    unittest.main()
