"""Small, no-torch, no-corpus tests of reporting, promotion and the U8 driver."""
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import report as r
import followup as u
import numpy as np


class PairTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        self.src = Path(tmp.name); self.out = self.src / 'out'; self.out.mkdir()
        shutil.copy(r.HERE / 'panel.json', self.src)
        p = patch.object(r, 'CONFIG_SHA', r.sha(b'{}')); p.start(); self.addCleanup(p.stop)

    def inputs(self, values, second=None):
        b = np.arange(48) % 11  # zero-target repos and duplicate denominators are legal
        self.stats = []
        for i, v in enumerate([values, values if second is None else second]):
            bits = b[:, None] * np.array(v)[None, :]
            rows = np.column_stack((b, bits)); totals = rows.sum(0)
            stats = dict(batch_sha256=r.BATCH[i], init_head_fro=3., init_o0_fro=1., init_d0_fro=2.)
            self.stats.append(stats)
            s = dict(order=r.ARMS, seed=i, steps=128, config={}, fit=dict.fromkeys(r.ARMS, stats),
                     args_marginal=r.MARG, panel_sha256=r.PANEL, eval_sha256=r.EVAL, baseline_counts_sha256=str(i)*64,
                     bpb=(totals[1:] / totals[0]).tolist(), per_repo_bytes_bits=rows.tolist())
            (self.src / f'{i}.json').write_text(json.dumps(s))
        return b

    def reuse(self, first, second, expected):
        self.inputs(first, second)
        u.run(self.src, None, None, self.out, get_backend=Mock(side_effect=AssertionError('must not train')))
        result = json.loads((self.out / 'U8-report.json').read_text())
        self.assertEqual(result['decision']['reuse_arm'], r.ARMS[expected]); self.assertEqual(result['bpb']['U8'], result['bpb'][r.ARMS[expected]])

    def test_zero(self):
        self.reuse([3,2,3,4,4,4,4,4], [3]*8, 0)  # seed tie is not a win

    def test_one_after_scope_conflict(self):
        self.reuse([3,2,1,3,3,3,3,3], [3,2,2,3,3,3,3,3], 2)

    def test_combo(self):
        b = self.inputs([5,3,2,1,1,5,5,4]); calls = []
        def worker(task):
            seed, factors, starts, bias, windows = task; calls.append(seed)
            self.assertEqual(factors, tuple(r.ARMS[i] for i in (2,3,7)))  # lower arm ID for exact G tie
            self.assertEqual((starts, bias), (seed+17, 'args'))
            return factors, b * 2, self.stats[seed]
        backend = SimpleNamespace(ARMS=r.ARMS, INKLING_D64_CFG={}, prepare=lambda *_: (
            [17,18], [(n,) for n in b], r.PANEL,r.EVAL,'args',r.MARG,None,None),
            baseline_prior=lambda _, __, seed: ('base',str(seed)*64), _train_arm_worker=worker)
        u.run(self.src, None, None, self.out, lambda: backend)
        self.assertEqual(calls, [0,1]); result = json.loads((self.out / 'U8-report.json').read_text())
        self.assertEqual(result['contrasts'][0]['ci95'], [-3.,-3.])
        self.assertEqual(json.loads((self.out / 'paired-report.json').read_text()), r.summarize(*r.load_pair(self.src)))
        # Drift in seed 1's prior must prevent even seed 0 from fitting.
        alt = self.src / 'alt'; alt.mkdir(); backend.baseline_prior=lambda *_: ('base', '0'*64)
        with self.assertRaisesRegex(ValueError, 'prior drift'):
            u.run(self.src, None, None, alt, lambda: backend)
        self.assertEqual(calls, [0,1])

    def test_cluster_pairing(self):
        # Repo-specific perturbations cancel only when both seeds share each draw.
        b = np.arange(48) % 11
        base = b * 60
        shift = b * np.arange(48)
        rows = np.stack([np.column_stack((b, base, base - b + sign * shift)) for sign in (-1, 1)])
        stats = r.paired(rows, ['base', 'arm'], [('arm', 'base')])
        self.assertEqual(stats['contrasts'][0]['ci95'], [-1., -1.])
        self.assertEqual(stats['contrasts'][0]['strict_seed_wins'], 1)

    def test_reject_bad_pair(self):
        self.inputs([3]*8); path = self.src / '1.json'; raw = path.read_text()
        for k, v in [('seed', 0), ('steps', 129), ('eval_sha256', 'x'), ('args_marginal', {}),
                     ('panel_sha256', 'x'), ('bpb', [0]*8), ('fit', {}), ('per_repo_bytes_bits', [[0]*9]*47)]:
            with self.subTest(field=k):
                s = json.loads(raw); s[k] = v; path.write_text(json.dumps(s))
                with self.assertRaises(ValueError): r.load_pair(self.src)
        s=json.loads(raw); s['per_repo_bytes_bits'].reverse(); path.write_text(json.dumps(s))
        with self.assertRaisesRegex(ValueError, 'ordered repo'): r.load_pair(self.src)
        path.unlink()
        with self.assertRaises(FileNotFoundError): r.load_pair(self.src)


if __name__ == '__main__':
    unittest.main()
