"""Run: PYTHONDONTWRITEBYTECODE=1 python -I -B /workspace/inkling2-sysmacro-hashcanon46-tests/test_hashcanon.py -v

No data files, training jobs, compiled kernels, or GPU. The two reference models
run in fresh interpreters because the bundles use identical top-level import names.
"""
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
os.environ.update(CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1')
import torch

HERE = Path(__file__).resolve().parent
CANDIDATE = HERE.parent / 'inkling2-sysmacro-hashcanon46'
JOB5 = HERE.parent / 'inkling2-hydra-sysmacro46'
DONOR = HERE.parent / 'inkling2-canon-d-candidate'
REFERENCE = len(sys.argv) > 1 and sys.argv[1] == '--reference'
ROOT = {'job5': JOB5, 'donor': DONOR}[sys.argv[2]] if REFERENCE else CANDIDATE
sys.path.insert(0, str(ROOT))
import train as T

M = T.M
assert all(Path(mod.__file__).resolve().parent == ROOT for mod in (T, M, T.OZ))
torch.set_num_threads(1)

SEED = 946
BODY = '\n\nUse the synthetic café manual.'
EOS, MACRO = 257, 268
IDS = torch.tensor([[256, 97, MACRO, 98, EOS, EOS, 100, 101, 102, 103, 104, 105],
                    [31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42]])


def config(*options):
    with patch.object(sys, 'argv', ['train.py', '--data', '/unused', '--out', '/unused', *options]):
        return T._build_inkling_cfg(T.parse(), MACRO + 1, 256, EOS, 32)


def tiny(*options):
    # Seven blocks hit sliding/full attention AND the split-checkpointed interior.
    return config('--layers', '7', '--hidden', '32', '--mlp_dim', '64', '--heads', '2',
                  '--kv_heads', '1', '--head_dim', '16', '--d_rel', '8', '--rel_extent', '16',
                  '--sliding_window', '8', *options)


def model(*options):
    m = M.Inkling2Mini(tiny(*options))
    m.init_weights(SEED)
    return m


def tokenizer():
    return M.CopyTikTok(M.COPY_BPE_PAT, {bytes([i]): i for i in range(256)},
                        {s: 256+i for i, s in enumerate(T.CANONICAL_SPECIALS)}, MACRO+1,
                        256, EOS, {BODY: MACRO})


def logits(m, ids=IDS):
    return M._M(m, None, 'cpu', 32).eval().logits(ids)


def backward(m):
    cu, mx = M.doc_boundaries(IDS, EOS)
    h = m.hidden(IDS.flatten(), cu, mx)
    # Include the real vocab head, so every shared trainable parameter is covered.
    z = torch.nn.functional.linear(h.float(), m.lm_head.weight)
    upstream = torch.randn(z.shape, generator=torch.Generator().manual_seed(55))
    z.backward(upstream)
    return h.detach()


def taps(m):
    return {k: p for k, p in m.named_parameters() if '.canon_d_' in k}


@torch.no_grad()
def activate_taps(m):
    rng = torch.Generator().manual_seed(733)
    for p in taps(m).values():
        p.normal_(0., .23, generator=rng)


def save_ckpt(m, d):
    tokenizer().save(str(d / 'custom_tok.json'))
    (d / 'config.json').write_text(json.dumps({'model': m.c}))
    torch.save(m.state_dict(), d / 'model.pt')


def reference(kind, d):
    # Export detached tensors, never pickled model classes or a hand-built oracle.
    if kind == 'job5':
        with patch.object(sys, 'argv', ['train.py', '--data', '/unused', '--out', '/unused']):
            args = T.parse()
        cfg = T._build_inkling_cfg(args, args.target_vocab, 32757, 32758, args.seq_len)
        with torch.device('meta'):
            counts = M.Inkling2Mini(cfg).param_counts()
        (d / 'defaults.json').write_text(json.dumps([vars(args), cfg, counts]))
        m = model()
        save_ckpt(m, d)
    else:
        m = model()
        activate_taps(m)
    h = backward(m)
    torch.save(dict(state=m.state_dict(), hidden=h, logits=logits(m),
                    grads={n: p.grad for n, p in m.named_parameters()}), d / 'expected.pt')


class HashCanon(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scratch = tempfile.TemporaryDirectory(dir=HERE, prefix='unit-')
        cls.addClassCleanup(scratch.cleanup)
        cls.dirs, cls.ref = {}, {}
        for kind in ('job5', 'donor'):
            d = Path(scratch.name) / kind
            d.mkdir()
            cls.dirs[kind] = d
            subprocess.run([sys.executable, '-I', '-B', __file__, '--reference', kind, str(d)],
                           check=True, cwd=HERE)
            cls.ref[kind] = torch.load(d / 'expected.pt', weights_only=True, map_location='cpu')

    def exact(self, a, b, name='tensor'):
        self.assertEqual(a.dtype, b.dtype, name)
        self.assertTrue(torch.equal(a, b), name)

    def test_production_defaults(self):
        argv5, cfg5, counts5 = json.loads((self.dirs['job5'] / 'defaults.json').read_text())
        with patch.object(sys, 'argv', ['train.py', '--data', '/unused', '--out', '/unused']):
            args = T.parse()
        self.assertEqual(vars(args), dict(argv5, canon_d=1))
        cfg = T._build_inkling_cfg(args, args.target_vocab, 32757, 32758, args.seq_len)
        self.assertEqual(cfg, dict(cfg5, canon_d=True))
        with torch.device('meta'):
            counts = M.Inkling2Mini(cfg).param_counts()
        self.assertEqual(counts['total_params'] - counts5['total_params'], 294912)
        self.assertEqual(json.loads((CANDIDATE / 'budget.json').read_text()),
                         {'seconds': 3600, 'test_time_adaptation': False})
        c = config()
        self.assertEqual(c['hydramem_mode'], 'source')
        self.assertEqual((c['ngram_rows'], c['ngram_dim'], c['n_layers_per_attn_res_block']), (4096, 160, 3))
        self.assertIs(c['canon_d'], True)
        self.assertIs(M.CONFIG['canon_d'], True)
        self.assertEqual(tuple(map(len, M._HYDRA_MULT)), (2, 2, 3, 3))
        m = model()
        self.assertEqual([tuple(t.weight.shape) for t in m.memory.tables],
                         [(4093, 40), (4091, 40), (4079, 40), (4073, 40)])
        self.assertEqual(m.layers[0].attn_res_query.shape, (32,))

    def test_seeded_parity_with_actual_job5(self):
        r = self.ref['job5']
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                m = model('--canon_d', str(int(enabled)))
                self.assertIs(m.c['canon_d'], enabled)
                extra = taps(m)
                expected = {f'layers.{i}.canon_d_{side}' for i in range(7) for side in ('gate', 'up')} if enabled else set()
                self.assertEqual(set(extra), expected)
                self.assertEqual(set(m.state_dict()), r['state'].keys() | expected)
                for n, p in extra.items():
                    self.assertEqual(tuple(p.shape), (4, 1, 64), n)
                    self.assertEqual(p.count_nonzero().item(), 0, n)
                for n, p in r['state'].items():
                    self.exact(m.state_dict()[n], p, n)
                self.exact(logits(m), r['logits'], 'vocab logits')
                self.exact(backward(m), r['hidden'], 'hidden')
                for n, p in m.named_parameters():
                    self.assertIsNotNone(p.grad, n)
                    if n in expected:
                        self.assertTrue(torch.isfinite(p.grad).all(), n)
                        self.assertTrue((p.grad.abs().sum((1, 2)) > 0).all(), n)
                    else:
                        self.exact(p.grad, r['grads'][n], n)

    def test_active_donor_equivalence_without_hash_branch(self):
        # Only remove H2a to compare the port to its live original implementation.
        m = model('--hydramem_mode', 'none')
        activate_taps(m)
        r = self.ref['donor']
        self.assertEqual(set(m.state_dict()), set(r['state']))
        for n, p in m.state_dict().items():
            self.exact(p, r['state'][n], n)
        self.exact(logits(m), r['logits'])
        self.exact(backward(m), r['hidden'])
        for n, p in m.named_parameters():
            self.exact(p.grad, r['grads'][n], n)

    def test_active_causality(self):
        m = model()
        dormant = logits(m)
        with torch.no_grad():
            m.memory.ngram_proj.weight.normal_(0., .09, generator=torch.Generator().manual_seed(121))
        only_hash = logits(m)
        self.assertFalse(torch.equal(dormant, only_hash), 'inactive H2a')
        activate_taps(m)
        active = logits(m)
        self.assertFalse(torch.equal(active, only_hash), 'inactive Canon-D')
        for row, cut in ((0, 2), (0, 8), (1, 4)):
            edited = IDS.clone()
            edited[row, cut:] = torch.arange(IDS.size(1)-cut) + 150
            out = logits(m, edited)
            self.exact(out[row, :cut], active[row, :cut], 'future leak')
            self.exact(out[1-row], active[1-row], 'other row leak')
        edited = IDS.clone(); edited[0, :4] = torch.tensor([11, 12, 13, 14])
        self.exact(logits(m, edited)[0, 5:], active[0, 5:], 'cross-EOS leak')
        # Also start after a lone EOS (not just two adjacent EOS) and at a new window.
        for row, start, end in ((0, 0, 5), (0, 5, 6), (0, 6, 12), (1, 0, 12)):
            torch.testing.assert_close(logits(m, IDS[row:row+1, start:end])[0], active[row, start:end],
                                       rtol=1e-5, atol=2e-6)

    def test_on_off_and_legacy_reload(self):
        for option in ('legacy', 'off', 'on'):
            with self.subTest(option=option), tempfile.TemporaryDirectory(dir=HERE, prefix='unit-') as td:
                if option == 'legacy':
                    d = self.dirs['job5']
                    self.assertNotIn('canon_d', json.loads((d / 'config.json').read_text())['model'])
                    expected = self.ref['job5']['logits']
                else:
                    d = Path(td)
                    m = model('--canon_d', str(int(option == 'on')))
                    with torch.no_grad():
                        m.memory.ngram_proj.weight.normal_(generator=torch.Generator().manual_seed(113))
                    activate_taps(m)
                    expected = logits(m)
                    save_ckpt(m, d)
                loaded = M.load(str(d), 'cpu').eval()
                self.assertIs(loaded.model.c['canon_d'], option == 'on')
                self.exact(loaded.logits(IDS), expected, 'reloaded vocab logits')
                text = M.BOS_TEXT + M.SYSTEM_HEADER + BODY + M.EOT_TEXT + 'abc🙂'
                self.assertIn(MACRO, loaded.tokenize(text))
                self.assertEqual(loaded.tokenize(text), tokenizer().encode(text))
                self.assertEqual(loaded.detokenize(loaded.tokenize(text)), text)
                self.assertEqual(loaded.token_offsets(text), tokenizer().token_offsets(text))

    def test_optimizer_routes_flat_views_and_updates(self):
        for wd in (0., .1):
            with self.subTest(emb_wd=wd):
                m = model()
                opt = T.OZ.ShardedInklingMuonH(m, emb_wd=wd, max_grad_norm=1e9)
                groups = opt.adam.param_groups
                adam = [p for g in groups for p in g['params']]
                routes = list(map(id, opt.muon_params + [opt.head] + adam))
                self.assertCountEqual(routes, [id(p) for p in m.parameters() if p.requires_grad])
                self.assertIs(opt.head, m.lm_head.weight)
                self.assertEqual(set(map(id, opt.muon_params)), {id(p) for p in m.layers.parameters() if p.ndim == 2})
                tables = [t.weight for t in m.memory.tables]
                proj = m.memory.ngram_proj.weight
                lookup = [m.embed.weight, *tables]
                rest = [p for p in m.parameters() if p.ndim != 2]
                self.assertEqual(list(map(id, adam)), list(map(id, [*lookup, *rest, proj])))
                self.assertEqual(list(map(id, opt.adam_params)), list(map(id, adam)))
                group = {id(p): g for g in groups for p in g['params']}
                for p in adam:
                    self.assertEqual(group[id(p)]['lr_scale'], .5 / math.sqrt(160) if p is proj else 1.)
                    self.assertEqual(group[id(p)]['weight_decay'], wd if p is m.embed.weight else 0.)
                off = 0
                self.assertEqual(len(opt._adam_flat_views), len(adam))
                for p, v in zip(adam, opt._adam_flat_views):
                    self.assertIs(p.grad, v)
                    self.assertEqual(v.shape, p.shape)
                    self.assertEqual(v.data_ptr(), opt.adam_flat_buf[off:].data_ptr())
                    off += p.numel()
                self.assertEqual(off, opt.adam_flat_buf.numel())
                cut = sum(p.numel() for p in lookup)
                for sl, expected in zip(opt._adam_clip_slices, (opt.adam_flat_buf[:cut], opt.adam_flat_buf[cut:]), strict=True):
                    self.assertEqual((sl.data_ptr(), sl.shape), (expected.data_ptr(), expected.shape))
                backward(m)
                new = {**taps(m), 'memory.ngram_proj.weight': proj}
                # Step one from zero: check the real gradient, epsilon, and effective LR.
                lr = .001
                wanted = {}
                for n, p in new.items():
                    self.assertTrue(torch.isfinite(p.grad).all() and p.grad.count_nonzero() > 0, n)
                    scale = .5 / math.sqrt(160) if p is proj else 1.
                    wanted[n] = -lr * scale * p.grad / (p.grad.abs() + 1e-8)
                opt.step(0., lr, m.lm_head.weight.grad, [])
                for n, p in new.items():
                    torch.testing.assert_close(p, wanted[n], atol=2e-8, rtol=2e-5, msg=n)
                opt.zero_grads()
                self.assertEqual(opt.adam_flat_buf.count_nonzero().item(), 0)
                backward(m)
                before = [p.detach().clone() for p in tables]
                for p in tables:
                    self.assertTrue(torch.isfinite(p.grad).all() and p.grad.count_nonzero() > 0)
                opt.step(0., lr, m.lm_head.weight.grad, [])
                self.assertTrue(all(not torch.equal(p, b) for p, b in zip(tables, before)))


if __name__ == '__main__':
    if REFERENCE:
        reference(sys.argv[2], Path(sys.argv[3]))
    else:
        unittest.main()
