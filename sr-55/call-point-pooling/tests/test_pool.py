"""CPU routing regression. Run: python -I -B /workspace/diagnostics55/test_event.py [-v]
Override EVENT_MODEL to test another model.py with the same sibling dependencies.
"""
import hashlib
import importlib.util
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

os.environ.update(CUDA_VISIBLE_DEVICES='', HIP_VISIBLE_DEVICES='', NANOTB_TRITON_CPU='0',
                  NANOTB_CPU_BF16_TEST='0', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
sys.dont_write_bytecode = True
import torch

ROOT = Path(__file__).resolve().parents[1]
MODEL = Path(os.environ.get('EVENT_MODEL', ROOT / 'model.py')).resolve()
# Use sibling source dependencies for the candidate, never import from /tmp for the baseline.
sys.path.insert(0, str(ROOT if MODEL == Path('/tmp/hourglass.py') else MODEL.parent))
spec = importlib.util.spec_from_file_location('hourglass_under_test', MODEL)
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
O, C, E, EOS = 77, 82, 73, 89


def routes(rows, open_id=O):
    """Scalar streaming oracle, returning per-document local right-edge positions."""
    docs = []
    for row in rows:
        start = True
        for token in row:
            if start:
                docs.append([])
                active, pos = False, 0
            if token == open_id:
                active = True
            elif token in (C, E):
                active = False
            if pos % 4 == 0 or active:
                docs[-1].append(pos)
            pos += 1
            start = token == EOS  # EOS still belongs to its preceding document
    return docs


class EventTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cfg = dict(M.CONFIG, layers=20, hidden=32, mlp_dim=64, heads=4, kv_heads=4,
                   head_dim=64, rope_dim=32, vocab=96, bos_id=88, eos_id=EOS,
                   call_open_id=O, call_close_id=C, eot_id=E, seq_len=384)
        cls.net = M.MHGAU(cfg).cpu().eval()
        cls.rope = M.rope_tables(384, 32, cfg['rope_theta'], 'cpu')
        print(f'CPU torch={torch.__version__} source={MODEL} sha256={hashlib.sha256(MODEL.read_bytes()).hexdigest()}', flush=True)

    @torch.inference_mode()
    def run_rows(self, rows, open_id=O):
        ids = torch.tensor(rows, dtype=torch.long, device='cpu')
        cu, mx, pos, keep = M.doc_boundaries_and_pos(ids, EOS)
        # Full-rate positions use the same document partition as the scalar oracle.
        fast_pos = []
        for row in rows:
            p = 0
            for t in row:
                fast_pos.append(p)
                p = 0 if t == EOS else p + 1
        full = [i for i, p in enumerate(fast_pos) if not p] + [ids.numel()]
        self.assertEqual(cu.tolist(), full)
        self.assertEqual(pos.tolist(), fast_pos)
        docs = routes(rows, open_id)
        slow_pos = [p for d in docs for p in d]
        slow = [0]
        for d in docs:
            slow.append(slow[-1] + len(d))
        checked = []

        def probe(i, a):
            trunk = 5 <= i < 15
            ps, bounds = (slow_pos, slow) if trunk else (fast_pos, full)
            detail = f'layer {i}, expected document-local positions {ps}, input {rows}'
            real = len(ps)
            total = min(ids.numel(), ((real + 255)//256)*256) if trunk and self.net.training else ids.numel()
            self.assertEqual(a[0].size(0), total, detail)
            actual_bounds = a[8].tolist()
            self.assertEqual(actual_bounds[:len(bounds)], bounds, detail)
            self.assertEqual(actual_bounds[-1], total, detail)
            # The real-document terminator must start the first dummy, never join it.
            for l, r in zip(actual_bounds[len(bounds)-1:], actual_bounds[len(bounds):]):
                self.assertTrue(0 < r-l <= min(mx, 128), (i, real, actual_bounds))
            bounds = actual_bounds
            self.assertGreaterEqual(int(a[9]), max(b-a for a, b in zip(bounds, bounds[1:])), detail)
            self.assertEqual(a[5].tolist(), [j not in bounds[:-1] for j in range(total)], detail)
            for actual, table in zip(a[3:5], self.rope):
                self.assertTrue(torch.equal(actual[:real], table[ps]), detail)
            checked.append(i)

        hooks = [b.register_forward_pre_hook(lambda _, a, i=i: probe(i, a)) for i, b in enumerate(self.net.layers)]
        try:
            h = self.net.hidden(ids.flatten(), *(t[pos] for t in self.rope), keep, cu, mx)
            if os.environ['NANOTB_CPU_BF16_TEST'] == '1':
                self.assertEqual(h.dtype, torch.bfloat16)
            logits = (h @ self.net.lm_head.weight.to(h.dtype).T).float().reshape(*ids.shape, -1)
        finally:
            for hook in hooks:
                hook.remove()
        self.assertEqual(checked, list(range(20)))
        self.assertEqual(tuple(logits.shape), (*ids.shape, 96))
        self.assertTrue(logits.isfinite().all())
        return logits

    def same(self, a, b):
        torch.testing.assert_close(a, b, atol=4e-5, rtol=0)

    def test_plain_stride(self):
        self.run_rows([[10, 11, EOS, EOS, 12, 13, 14, 15, 16, 17],
                       [C, E, 11, 12, 13, 14, 15, C, E, 16]])

    def test_latest_event(self):
        # Two opens then one close is inactive, two closes then one open is active.
        # Head and tail have equal emission counts without EOS but different right edges.
        head = [9, O, O, 9, 9, C, 9, 9, 9]
        tail = [9, C, C, 9, 9, O, 9, 9, 9]
        self.run_rows([head + [EOS] + tail, tail + [EOS] + head])
        self.run_rows([[O, 9, E, 9, 9, O, 9, C, O, 9, 9, 9]])

    def test_opening_changes_live_logits(self):
        # Same ids and weights: only the routing configuration changes. This catches a
        # trunk that emits extra tokens but never supplies them to the live decoder.
        row = [31, 32, O, 33, 34, C, 35, 36]
        active = self.run_rows([row])[0]
        with patch.dict(self.net.c, call_open_id=95):
            fixed = self.run_rows([row], open_id=95)[0]
        self.same(active[:2], fixed[:2])
        self.assertGreater((active[2] - fixed[2]).abs().max().item(), 1e-3)

    def test_pool_switch(self):
        row = [31, 32, O, 33, 34, C, 35, 36]
        simple = [[10, 11, 12, 13, 14, 15, 16, 17]]
        point = self.run_rows([row])[0]
        no_calls = self.run_rows(simple)
        with patch.dict(self.net.c, point_pool_calls=False):
            pooled = self.run_rows([row])[0]
            self.assertTrue(torch.equal(no_calls, self.run_rows(simple)))
        self.assertTrue(torch.equal(point[:2], pooled[:2]))
        self.assertGreater((point[2] - pooled[2]).abs().max().item(), 1e-3)

    def test_clipped_call(self):
        row = [21, O, 22, O, 23, 24, 25, 26, C, 27, E, 28]
        ref = self.run_rows([row])
        # Right truncation must not require a future close; left truncation must not
        # invent an unseen opening event. Compare logits only for common histories.
        for cut in (1, 2, 3, 5, 8, 9):
            with self.subTest(cut=cut):
                self.same(self.run_rows([row[:cut]]), ref[:, :cut])
        self.run_rows([row[4:]])

    def test_suffix_edits(self):
        row = [11, O, 12, 13, 14, C, 15, O, 16, E, 17, EOS, 18, 19, O, 20, 21]
        ref = self.run_rows([row])[0]
        for cut in (1, 2, 4, 5, 7, 9, 11, 12, 15, 16):
            # Same-shape, same-offset comparisons. Perturb both emission count and packing.
            for marker in (O, C, E, EOS):
                with self.subTest(cut=cut, marker=marker):
                    alt = row[:cut] + [marker] * (len(row)-cut)
                    actual = self.run_rows([alt])[0]
                    self.same(actual[:cut], ref[:cut])
                    self.assertGreater((actual[cut:] - ref[cut:]).abs().max().item(), 1e-3)

    def test_padding_tiles(self):
        # N=640: 160 real emissions -> 256 train or 640 eval (480 dummy rows).
        # A fully open row instead produces >256 real rows -> a second train tile.
        plain = [17] * 320
        for training in (False, True):
            self.net.train(training)
            try:
                for first in (plain, [O] + plain[1:]):
                    with self.subTest(training=training, first=first[0]):
                        self.run_rows([first, plain])
            finally:
                self.net.eval()

    def test_bf16_same_shape(self):
        # At equal flattened N vary the real emission count across the 256-row
        # tile boundary. BF16 comparisons use the same row offset and GEMM shape.
        prefix = [17, O, 18, C, 19, O] + [21]*27
        tail = 287
        with patch.dict(os.environ, NANOTB_CPU_BF16_TEST='1'):
            ref = self.run_rows([prefix + [17]*tail])[0]
            worst = 0.
            for marker in (O, C, E, EOS):
                # EOS at the cut changes attention document shape without creating
                # hundreds of one-token docs in the synthetic suffix.
                alt = self.run_rows([prefix + [marker] + [18]*(tail-1)])[0]
                err = (alt[:len(prefix)]-ref[:len(prefix)]).abs().max().item()
                worst = max(worst, err)
                self.assertEqual(err, 0., f'BF16 marker={marker}: prefix drift')
                self.assertGreater((alt[len(prefix):]-ref[len(prefix):]).abs().max().item(), 1e-3)
            print(f'BF16 CPU: 4 suffix edits, max prefix logit delta={worst:g}', flush=True)

    def test_packed_vs_standalone(self):
        doc = [31, 32, O, 33, 34, E, 35, 36, O, 37, C]
        solo = self.run_rows([doc])[0]
        for n in (4, 5, 6, 7):
            # A previous open call reaches EOS; row 0 also ends inside an open call.
            a = [O] + [13]*(n-1) + [EOS] + doc
            b = [C]*n + [EOS] + doc
            row0 = [O] + [19]*(len(a)-1)
            packed = self.run_rows([row0, a, b])
            self.same(packed[1, n+1:], solo)
            self.same(packed[2, n+1:], solo)
            self.same(packed[1], self.run_rows([a])[0])
            self.same(packed[2], self.run_rows([b])[0])
            # No open/close at row 1 start: row 0's final open must not carry across rows.
            self.same(self.run_rows([row0, doc + [33]*(n+1)])[1, :len(doc)], solo)


if __name__ == '__main__':
    unittest.main()
