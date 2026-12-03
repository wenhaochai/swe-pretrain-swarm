"""CPU checks of the packed diagnostic, without importing the reference training driver."""
from pathlib import Path
import ast
import sys
import unittest
from types import SimpleNamespace

import torch

JOB = Path(__file__).resolve().parent / 'job'
sys.path.insert(0, str(JOB))
import gate
import model as M
import pair


def rows(stage, t, b, count):
    return [(stage, t, b, i, pair.ORDER[(i-1) % 8],
             12. if pair.ORDER[(i-1) % 8] == 'A' else 8., 1.) for i in range(1, count+1)]


class StagedTest(unittest.TestCase):
    def test_stage_shapes_and_partial_cycles(self):
        data = rows(1, 16, 8, 41) + rows(2, 32, 4, 23)
        data = [r for r in data if r[:4] != (1, 16, 8, 16)]
        s1, s2 = pair.summarize(data)
        self.assertEqual((s1['cycles'], s2['cycles']), (2, 1))
        self.assertEqual(s1['half_ratios'], [1.5, 1.5])
        self.assertEqual(s1['tokens_per_update'], s2['tokens_per_update'])
        self.assertNotEqual(s1['T'], s2['T'])
        with self.assertRaises(ValueError):
            pair.summarize(data + [data[0]])
        with self.assertRaises(ValueError):
            pair.summarize([(1, 16, 8, 1, 'B', 8., 1.)])
        self.assertNotIn('median_ms', pair.summarize(rows(1, 16, 8, 15))[0])

    def test_exclusions_match_driver(self):
        trainer = (JOB / 'train.py').read_text()
        ast.parse(trainer)
        self.assertIn('if stage_steps == 25 else None', trainer)
        self.assertIn('cut_arm = pair.ORDER[(stage_steps - 1) % 8]', trainer)
        self.assertIn('cut_rows.append((cur_stage_idx + 1, cur_T, cur_B, stage_steps, cut_arm', trainer)

    def test_gates(self):
        original = M.static_sconv
        self.addCleanup(setattr, M, 'static_sconv', original)
        M.static_sconv = M._static_sconv_ref
        f = M._mlp_and_sconv
        self.assertEqual(gate.check(f, f, 'cpu'), [0.]*9)
        def wrong_scale_gradient(*args):
            return f(*args[:-1], args[-1].detach()) + 0 * args[-1]
        with self.assertRaisesRegex(ValueError, 'relative-L2'):
            gate.check(f, wrong_scale_gradient, 'cpu')
        cfg = dict(M.CONFIG, vocab=256, bos_id=254, eos_id=255, hidden=32, inter=96,
                   heads=4, kv_heads=2, head_dim=8, layers=4, loop_start=1, loop_end=3,
                   d_rel=4, rel_extent=32, sliding_window_size=32, loop_gate_rank=8)
        m = M.Inkling2Mini(cfg)
        m.init_weights(54)
        tok = SimpleNamespace(eos_id=255)
        self.assertEqual(pair.logits_gate(M, m, tok, dict(A=f, B=f), 'cpu'), [0., 0.])
        def corrupt(*args):
            assert torch.is_inference_mode_enabled()
            return f(*args) * 0
        with self.assertRaisesRegex(ValueError, 'logits relative-L2'):
            pair.logits_gate(M, m, tok, dict(A=f, B=corrupt), 'cpu')
        self.assertTrue(m.training)
        self.assertIs(M._MLP_POST, f)


if __name__ == '__main__':
    unittest.main()
