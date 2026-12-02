"""Training-only loader and distributed failure-path checks. Run python -I -B test_extra_mixing.py."""
from datetime import timedelta
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, str(Path(__file__).resolve().parent / 'recipe'))
import train
import extra_slot


def _ddp_failures(rank, root):
    # Do not enter a training collective with only one healthy reader.
    dist.init_process_group('gloo', rank=rank, world_size=2,
                            init_method='file://' + root + '/store', timeout=timedelta(seconds=20))
    def build(outcome):
        assert rank == 0
        if outcome == 'unavailable':
            raise extra_slot.ExtraUnavailable('fixture_empty')
        if outcome == 'prepare_error':
            raise OSError('fixture_build_error')
        return {'rich_bins': {'128': 1}}
    try:
        for outcome, reason in [('unavailable', 'fixture_empty'), ('prepare_error', 'fixture_build_error'),
                                ('open_error', 'fixture_read_error')]:
            def read(_):
                if rank == 1:
                    raise OSError('fixture_read_error')
                return None, None, None
            with patch.object(extra_slot, 'open_pool', side_effect=read):
                try:
                    rows, summary = train._setup_extra(lambda: build(outcome), root, [], 0, rank, True)
                except RuntimeError as e:
                    assert outcome != 'unavailable' and reason in str(e), str(e)
                else:
                    assert outcome == 'unavailable' and rows is None and summary['reason'] == reason
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _corpus(tok, label):
    tagger = train.ToolArgsTokenTagger(tok)
    ids, cats, offs = [], [], []
    for j in range(5):
        text = (f'<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n{label} {j}<|eot_id|>'
                '<|start_header_id|>assistant<|end_header_id|>\n<think>act</think>'
                '<tool_call>{"name":"edit","arguments":{"path":"many_file_characters"}}</tool_call>'
                '<|eot_id|><|end_of_text|>')
        a = np.asarray(tok.encode(text))
        offs.append((len(ids), len(ids) + len(a)))
        ids.extend(a)
        cats.extend(tagger.tag_session_slice(a[:-1], 0, len(a)))
    return np.array(ids, np.uint16), np.array(cats, np.uint8), np.array(offs, np.int64)


class ExtraMixing(unittest.TestCase):
    def test_ddp_fallback_and_peer_failure(self):
        with tempfile.TemporaryDirectory() as root:
            mp.spawn(_ddp_failures, args=(root,), nprocs=2)

    def test_cumulative_consumption_and_native_semantics(self):
        specials = {s: 256 + i for i, s in enumerate(train.CANONICAL_SPECIALS)}
        bos, eos = specials['<|begin_of_text|>'], specials['<|end_of_text|>']
        tok = train.M.CopyTikTok(train.M.ISO_HOMO_COPY_BPE_PAT, {bytes([i]): i for i in range(256)},
                                specials, 300, bos, eos)
        native = _corpus(tok, 'native')
        extra = _corpus(tok, 'additional')
        Ts = [256, 384]
        allowed = set(map(tuple, extra[2]))
        with tempfile.TemporaryDirectory() as root:
            # Every component needs approval, and rich eligibility uses shifted,
            # non-EOS, eligible category 6/7 targets, not shell/role labels.
            self.assertFalse(any(train._write_extra_bins(root, extra, set(), Ts, bos, eos).values()))
            self.assertFalse(any(train._write_extra_bins(root, (extra[0], extra[1]*0+5, extra[2]),
                                                         allowed, Ts, bos, eos).values()))
            self.assertTrue(all(train._write_extra_bins(root, extra, allowed, Ts, bos, eos).values()))
            mixer = train.ExtraRows(extra, root, Ts, 7)
            self.assertIsInstance(mixer.indices[256][0], np.memmap)
            # Independent readers (as on distinct ranks) and different prefetch
            # histories must agree on the actual contents of replacement rows.
            replay = train.ExtraRows(extra, root, Ts, 7)
            expected = {g: mixer.row(Ts[g % 2], 16*g).copy() for g in range(20)}
            for g in reversed(range(20)):
                np.testing.assert_array_equal(replay.row(Ts[g % 2], 16*g), expected[g])
            total = np.zeros(len(train._MIX_FIELDS), dtype=np.int64)
            base = 0
            # Different global batches, partial final block, prefetch discarded
            # at handoff, and multiple loader epochs. Disabled is our native control.
            for T, B, steps in [(Ts[0], 4, 3), (Ts[1], 6, 4)]:
                def pack(t, ep):
                    rows = train.build_eval_aligned_bins(native[2], t, epoch=ep)
                    return rows, [0, len(rows)], train.compute_bin_costs(rows, t)
                for rank in range(2):
                    args = (*native[:2], T, B, rank, 2, 0, bos, eos, 64, {}, pack)
                    native_loader = train.StageLoader(*args)
                    mixed = train.StageLoader(*args, extra_rows=mixer, first_global_row=base)
                    try:
                        for step in range(steps):
                            def batch(loader):
                                ids, cu, mx, tgt, cat, valid = loader.next(torch.device('cpu'))
                                expected = train.M.doc_boundaries_and_pos_np(ids.numpy().reshape(-1,T), eos)
                                np.testing.assert_array_equal(cu, expected[0]); self.assertEqual(mx, expected[1])
                                return [a.numpy().reshape(-1, T) for a in (ids, tgt, cat, valid)]
                            control, treated = batch(native_loader), batch(mixed)
                            for j in range(B//2):
                                g = base + step*B + rank*(B//2) + j
                                if g % 16:
                                    for v, w in zip(control, treated):
                                        np.testing.assert_array_equal(v[j], w[j])
                                    continue
                                row = mixer.row(T, g)
                                ids, cat, elig = train.assemble_and_tag_bin_fast(*extra[:2], row, T, bos, eos)
                                tgt, cats, valid = train.build_dense_targets(ids[None], cat[None], elig[None], eos)
                                for actual, ref in zip(treated, (ids, tgt, cats, valid)):
                                    np.testing.assert_array_equal(actual[j], ref)
                                self.assertGreaterEqual(np.count_nonzero(valid & np.isin(cats, [6,7])), 8)
                                self.assertTrue(set((2,3,5,6)) <= set(cats[valid]))
                                self.assertFalse(valid[(ids == eos) | (tgt == eos)].any())
                                self.assertFalse(np.array_equal(ids, control[0][j]))
                    finally:
                        mixed.stop(); native_loader.stop()
                    total += mixed.consumed
                base += steps*B
            n = dict(zip(train._MIX_FIELDS, total))
            self.assertEqual((n['rows'], n['extra_rows'], n['extra_tokens']), (36, 3, 256+2*384))
            self.assertTrue(24 <= n['extra_arg_targets'] < n['extra_valid_targets'] < n['extra_tokens'])
            self.assertGreater(n['extra_padding'], 0)


if __name__ == '__main__':
    unittest.main()
