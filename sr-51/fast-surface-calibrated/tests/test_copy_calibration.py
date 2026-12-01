"""Run with python -B -I, passing the trusted baseline directory as sole argument."""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

assert sys.flags.isolated and not torch.cuda.is_available(), 'use -I and CUDA_VISIBLE_DEVICES=""'
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import copy_calibration as C
import fit_pointer as FP
import model as M
import pointer as P
import train

spec = importlib.util.spec_from_file_location('baseline_pointer', Path(sys.argv.pop(1)).resolve()/'pointer.py')
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)


def synthetic_parts(reverse=False):
    # High-agreement targets favor copy, low targets are mixed. Distinct from
    # training; designed to exercise both nonzero shifts in a short CPU test.
    rows = torch.zeros(128, 13)
    rows[:, 0] = 2.3
    rows[:, 6] = .01
    rows[:, 7:12] = .9
    rows[:64, 12] = 1
    rows[64:108, 6] = .99
    rows[64:108, 7:12] = .001
    if reverse:
        rows[:, 6] = .99
        rows[:, 7:12] = .001
    return [(rows.clone(), len(rows)) for _ in range(4)]


class Tests(unittest.TestCase):
    def setUp(self):
        self.V = V = 266
        self.d = d = 64
        em = torch.stack([(torch.arange(V)+i)%V for i in range(5)])
        def make(cls):
            torch.manual_seed(312)
            return cls(d, torch.arange(V)//2, em, d_ptr=8)
        self.old = make(old.MultiScaleSessionPointer)
        self.head = make(P.MultiScaleSessionPointer)
        self.ids = torch.tensor([3, 4, 265, 256, 5, 6, 5, 6, 5, 5, 5, 5, 5, 7])
        self.pos = torch.arange(len(self.ids)-1)
        self.hf, self.hm = torch.randn(2, len(self.ids), d)
        self.lm = torch.randn(len(self.pos), V)
        self.tgt = self.ids[1:]

    def apply(self, head, targets=None):
        state = head.prepare(self.ids, self.hf, self.hm, eos_id=265)
        return head(self.ids, self.pos, self.lm, state, targets)

    def test_disabled_seed_forward_gradients(self):
        for key, value in self.old.state_dict().items():
            self.assertTrue(torch.equal(value, self.head.state_dict()[key]))
        with patch.object(P, '_agreement', side_effect=AssertionError('unexpected agreement')):
            self.assertTrue(torch.equal(self.apply(self.old), self.apply(self.head)))
            a, b = self.apply(self.old, self.tgt), self.apply(self.head, self.tgt)
            for av, bv in zip(a, b):
                self.assertTrue(torch.equal(av, bv))
            a[0].mean().backward(); b[0].mean().backward()
            for p, q in zip(self.old.parameters(), self.head.parameters()):
                self.assertTrue(torch.equal(p.grad, q.grad))
            self.head.configure_copy_shift({'global': .5, 'residual': 0})
            self.apply(self.head, self.tgt)

    def test_agreement_odds_and_single_scatter(self):
        emit = torch.tensor([3, 4, 3])
        w = torch.tensor([[.3, .4, .3], [.05, .8, .15]])
        votes = torch.zeros(2, 8).scatter_add_(1, emit.expand_as(w), w)
        tokens, raw = P._grouped_votes(w, P._raw_groups(emit))
        self.assertTrue(torch.equal(raw, votes[:, tokens]))
        high = P._agreement(w, raw)
        self.assertEqual(high.tolist(), [True, False])
        with patch.object(P, '_grouped_votes', wraps=P._grouped_votes) as group:
            self.assertTrue(torch.equal(high, P._agreement(w, votes)))
            self.head.configure_copy_shift({'global': .5, 'residual': -.75})
            self.apply(self.head)
            group.assert_called_once()  # same raw emission used for expert and predicate
        logits = torch.randn(2, 6)
        shifted = P.shift_copy_logits(logits, .5, -.75, high)
        torch.testing.assert_close(shifted[:, 1:] - logits[:, 1:], torch.tensor([[-.25], [.5]]).expand(-1, 5))
        torch.testing.assert_close(logits[:, 1:].softmax(1), shifted[:, 1:].softmax(1))

    def test_prefix_normalization_target_and_grid(self):
        h = self.head
        st = h.prepare(self.ids, self.hf, self.hm, eos_id=265)
        logits, probs, high = h(self.ids, self.pos, self.lm, st, self.tgt, calibration_rows=True)
        rows = torch.cat([logits, probs, high[:, None]], 1)
        for g, r in ((-.5, 1.), (1., -1.5)):
            h.configure_copy_shift({'global': g, 'residual': r})
            lp = self.apply(h)
            nll, _ = self.apply(h, self.tgt)
            torch.testing.assert_close(lp.exp().sum(1), torch.ones(len(lp)))
            torch.testing.assert_close(nll, -lp[self.pos, self.tgt])
            self.assertEqual(C._nll(rows, g, r), nll.double().sum().item())
            for k in self.pos.tolist():
                cut = self.ids[:k+1]
                state = h.prepare(cut, self.hf[:k+1], self.hm[:k+1], eos_id=265)
                pred = h(cut, self.pos[k:k+1], self.lm[k:k+1], state)
                torch.testing.assert_close(lp[k:k+1], pred, atol=2e-5, rtol=0)

    def test_checkpoint_roundtrip_and_fallback(self):
        fit = synthetic_parts()
        config, info = C.select(fit, synthetic_parts())
        self.assertEqual(info['status'], 'accepted')
        self.assertTrue(config['global'] and config['residual'])
        rejected, info = C.select(fit, synthetic_parts(reverse=True))
        self.assertEqual(info['status'], 'no_paired_gain')
        self.assertIsNone(rejected)
        self.assertIsNone(C.select(fit[:1], fit)[0])
        few_high = [(x.clone(), b) for x, b in fit]
        for x, _ in few_high:
            x[:, -1] = 0
        self.assertIsNone(C.select(fit, few_high)[0])
        kw = dict(M.CONFIG, vocab=self.V, hidden=self.d, layers=2, heads=2, kv_heads=2, mlp_dim=64,
                  seq_len=32, bos_id=264, eos_id=265, eot_id=258)
        tok = M.CopyTikTok(M.ISO_HOMO_COPY_BPE_PAT, {bytes([i]):i for i in range(256)},
                           {'<tool_call>':256, '</tool_call>':257, '<|eot_id|>':258}, self.V, 264, 265)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            tok.save(str(p/'custom_tok.json'))
            torch.save(M.MHGAU(kw).state_dict(), p/'model.pt')
            torch.save(self.head.state_dict(), p/'pointer.pt')
            for cfg in (config, rejected):
                data = {'model': kw}
                if cfg is not None:
                    data['pointer_copy_shift'] = cfg
                (p/'config.json').write_text(json.dumps(data))
                reloaded = M.load(tmp, 'cpu').pointer
                self.head.configure_copy_shift(cfg)
                self.assertTrue(torch.equal(self.apply(reloaded), self.apply(self.head)))
                self.assertEqual(torch.equal(self.apply(reloaded), self.apply(self.old)), cfg is None)

    def test_session_disjoint_and_loader_tracking(self):
        prompts = np.arange(50); sessions = prompts.copy()
        prompts[1] = prompts[0]; sessions[3] = sessions[2]
        folds = C.calibration_folds({4, 5}, {6, 7}, prompts, sessions, 1)
        self.assertEqual(folds, C.calibration_folds({4, 5}, {6, 7}, prompts, sessions, 1))
        self.assertEqual(len(set(folds[0]+folds[1])), C.MAX_DOCS)
        self.assertTrue(set(folds[0]+folds[1]).isdisjoint(range(8)))
        self.assertEqual(C.calibration_folds({-1}, (), prompts, sessions, 0), ((), ()))
        bins = [[(17, 0, 32, 0)]]
        seen = set()
        loader = train.StageLoader(np.arange(32), np.zeros(32, np.uint8), 32, 1, 0, 1, 12, 30, 31, 1,
                                   {}, lambda *args: (bins, [0, 1], np.ones(1)), seen_docs=seen)
        try:
            self.assertFalse(seen)
            loader.next(torch.device('cpu'))
            self.assertEqual(seen, {17})
        finally:
            loader.stop()

    def test_fit_integration(self):
        # Real fit/evaluation/calibration code and saved weights; synthetic TRAIN
        # sessions, tiny deterministic frozen trunk, no disk input or dev scorer.
        V, d, n, T = 32, 8, 20, 65
        class Trunk(torch.nn.Module):
            def __init__(self):
                super().__init__(); self.embed = torch.nn.Embedding(V, d); self.lm_head = torch.nn.Linear(d, V, bias=False)
                self.c = dict(hidden=d, seq_len=T, head_dim=4, rope_dim=2, rope_theta=100.)
            def hidden(self, ids, *args, **kwargs):
                h = self.embed(ids)
                return h, h
        model = Trunk()
        specials = {'<tool_call>':0, '</tool_call>':1, '<|eot_id|>':2}
        tok = SimpleNamespace(eos_id=V-1, pb_lens=np.ones(V, dtype=int), vocab_size=V, token_to_id=specials.get)
        x = np.random.default_rng(112).integers(3, V-1, size=(n,T), dtype=np.int64)
        x[:, 0] = 0; x[:, -1] = V-1; x[:, 25:-1] = 7
        cats = np.full((n,T), 6, dtype=np.uint8)
        offsets = np.arange(n)[:,None]*T + np.array([0,T])
        with tempfile.TemporaryDirectory() as tmp:
            def run(folds):
                torch.manual_seed(60)
                return FP.fit(model, tok, x.ravel(), cats.ravel(), offsets, SimpleNamespace(canon_lut=np.arange(V)),
                              0, 1, 77, [0, 1], [2, 3], tmp, n_steps=2, force_save=True, calibration_folds=folds)
            orig, a = run(None)
            calibrated, b = run(lambda: (list(range(4,12)), list(range(12,20))))
            self.assertEqual(a['pointer_bpb'], b['pointer_bpb'])
            self.assertEqual(b['copy_calibration']['fit']['sessions'], 8)
            self.assertEqual(b['copy_calibration']['confirm']['sessions'], 8)
            self.assertIn(b['copy_calibration']['status'], ('accepted', 'no_paired_gain'))
            for key, value in torch.load(Path(tmp)/'pointer.pt', weights_only=True).items():
                self.assertTrue(torch.equal(value, orig.state_dict()[key]))


if __name__ == '__main__':
    unittest.main(verbosity=2)
