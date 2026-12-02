"""Synthetic CPU checks against the unchanged staged sibling; no dataset or trainer run."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from tokenizers import Tokenizer, models

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'recipe'))
import train as T

spec = importlib.util.spec_from_file_location('staged_control', HERE.parent /
    'inkling2-unloop24-xsa-mhar-60m/recipe/model.py')
control = importlib.util.module_from_spec(spec)
spec.loader.exec_module(control)


def cfg(embed=False, write=False):
    flags = (['--canon_embed'] if embed else []) + (['--canon_write'] if write else [])
    with patch.object(sys, 'argv', ['train', '--data', 'unused', '--out', 'unused', *flags]):
        a = T.parse()
    return T._build_inkling_cfg(a, a.target_vocab, 32757, 32758, a.seq_len)


def tiny(**kwargs):
    return dict(cfg(**kwargs), vocab=32, eos_id=31, seq_len=32, hidden=16, inter=24,
                heads=2, kv_heads=1, head_dim=8, d_rel=4, rel_extent=6, sliding_window_size=4)


def net(c, module=T.M):
    model = module.Inkling2Mini(c)
    model.init_weights(317)
    return model


IDS = torch.tensor([1, 7, 3, 31, 31, 6, 8, 11, 3, 16, 5, 1])
CU, MX = T.M.doc_boundaries(IDS[None], 31)
ARMS = [(False, False), (True, False), (False, True), (True, True)]


def taps(model):
    return {n: p for n, p in model.named_parameters() if n == 'emb_canon' or n.endswith('.write')}


def logits(model):
    return T.M._M(model, None, 'cpu', 32).logits(IDS[None])


class SourceCanon(unittest.TestCase):
    def test_config_sites_and_zero_identity(self):
        ref = net(tiny(), control)
        ref_state, ref_logits = ref.state_dict(), logits(ref)
        for e, w in ARMS:
            with self.subTest(embed=e, write=w):
                c = cfg(e, w)
                self.assertEqual((c['canon_embed'], c['canon_write']), (e, w))
                self.assertEqual((c['layers'], c['hidden'], c['loop_num_passes']), (24, 1024, 1))
                expected = ({'emb_canon'} if e else set()) | ({f'layers.{i}.write' for i in range(3, 22, 3)} if w else set())
                with torch.device('meta'):
                    full = T.M.Inkling2Mini(c)
                self.assertEqual(set(taps(full)), expected)
                self.assertEqual(sum(p.numel() for p in full.parameters()), 389283840 + len(expected)*4096)
                m = net(tiny(embed=e, write=w))
                self.assertEqual(set(m.state_dict()), set(ref_state) | expected)
                for n, p in m.state_dict().items():
                    self.assertTrue(torch.equal(p, ref_state[n]) if n in ref_state else torch.count_nonzero(p) == 0, n)
                self.assertTrue(torch.equal(logits(m), ref_logits))

    def test_gradients_and_packed_isolation(self):
        for e, w in ARMS[1:]:
            with self.subTest(embed=e, write=w):
                m = net(tiny(embed=e, write=w))
                h = m.hidden(IDS, CU, MX)  # production split checkpoint path
                scores = T.M.head_logits(m.lm_head(h), m.marginal_bias)
                loss = torch.nn.functional.cross_entropy(scores[:-1], IDS[1:])
                self.assertTrue(loss.isfinite())
                loss.backward()
                for n, p in m.named_parameters():
                    self.assertIsNotNone(p.grad, n)
                    self.assertTrue(p.grad.isfinite().all(), n)
                with torch.no_grad():
                    for n, p in taps(m).items():
                        self.assertTrue(p.grad.abs().sum((1, 2)).gt(0).all(), n)
                        p.copy_(torch.linspace(-.4, .4, p.numel()).reshape_as(p))
                    packed = m.hidden(IDS, CU, MX)
                    self.assertFalse(torch.equal(packed, h))  # nonzero arm actually changes the result
                    changed = IDS.clone(); changed[:3] += 10
                    self.assertTrue(torch.equal(m.hidden(changed, CU, MX)[4:], packed[4:]))
                    for lo, hi in zip(CU.tolist(), CU.tolist()[1:]):
                        n = hi-lo
                        solo = m.hidden(IDS[lo:hi], torch.tensor([0, n], dtype=torch.int32), n)
                        torch.testing.assert_close(solo, packed[lo:hi], rtol=2e-5, atol=2e-6)

    def test_scheduled_adam_updates(self):
        for wd in (0., .01):
            m = net(tiny(embed=True, write=True))
            opt = T.OZ.ShardedInklingMuonH(m, emb_wd=wd)
            opt.reset_from_model()  # trainer re-creates Adam after warmup
            tap_ids = {id(p) for p in taps(m).values()}
            grouped = [p for g in opt.adam.param_groups for p in g['params']]
            self.assertEqual(sorted(map(id, grouped)), sorted(map(id, opt.adam_params)))
            for rate in (.002, .0007):
                opt.zero_grads()
                for p in [m.final_input_query, *taps(m).values()]:
                    p.grad.fill_(.001)
                prev = {n: p.detach().clone() for n, p in taps(m).items()}
                old_q = m.final_input_query.detach().clone()
                opt.step(.0001, rate, None, [])
                for g in opt.adam.param_groups:
                    for p in g['params']:
                        is_tap = id(p) in tap_ids
                        self.assertEqual(g['lr'], rate * (3 if is_tap else 1))
                        self.assertEqual(g['weight_decay'], wd if p is m.embed.weight else 0.)
                delta = (m.final_input_query - old_q)[0].item()
                self.assertLess(delta, 0.)
                for n, p in taps(m).items():
                    torch.testing.assert_close(p-prev[n], torch.full_like(p, 3*delta), atol=1e-8, rtol=1e-6)

    def test_production_load(self):
        for e, w in ARMS:
            with self.subTest(embed=e, write=w), tempfile.TemporaryDirectory() as tmp:
                d = Path(tmp); c = tiny(embed=e, write=w); m = net(c)
                with torch.no_grad():
                    for i, p in enumerate(taps(m).values()):
                        p.fill_(.13*(i+1))
                Tokenizer(models.WordLevel({'x': 0})).save(str(d/'tokenizer.json'))
                torch.save(m.state_dict(), d/'model.pt')
                if not (e or w):  # legacy checkpoint without the new config fields
                    del c['canon_embed'], c['canon_write']
                (d/'config.json').write_text(json.dumps({'model': c}))
                loaded = T.M.load(tmp, 'cpu')
                self.assertEqual(set(taps(loaded.model)), set(taps(m)))
                self.assertTrue(torch.equal(loaded.logits(IDS[None]), logits(m)))


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    unittest.main(verbosity=2)
