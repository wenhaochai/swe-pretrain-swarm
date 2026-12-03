"""CPU differential tests on in-memory, byte-tokenized TRAIN-style documents."""
import json
import os
import unittest
from numbers import Integral
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

import model
from nanotb import bpb, score
from nanotb.appl import decode_offsets
from prior_windows import calibrate_selected, exact_windows, score_windows


BOS, EOS, EOT, START, END = ('<|begin_of_text|>', '<|end_of_text|>', '<|eot_id|>',
                             '<|start_header_id|>', '<|end_header_id|>')
SPECIAL = {s: 256 + i for i, s in enumerate((BOS, EOS, EOT, START, END))}
VOCAB = 256 + len(SPECIAL)


def turn(role, body):
    return START + role + END + '\n' + body + EOT


def call(args):
    return '<tool_call>\n{"name": "lookup", "arguments": ' + args + '}\n</tool_call>'


DECOY = call('{"skip": true}')
MALFORMED = DECOY.replace('"arguments": ', '"arguments":')
LONG_ARGS = json.dumps({'text': '水é🙂0123456789' * 9, 'quoted': '"arguments": {x}'}, ensure_ascii=False)
# Judge masks are syntactic, not a JSON parser: a canonical call in a quoted
# assistant example counts; the same bytes in system/user/tool/leading think do not.
DOCUMENT = (BOS + turn('system', DECOY) + turn('user', 'Quoted sample: 水 ' + DECOY)
            + turn('assistant', '<think>' + DECOY + '</think>\n' + MALFORMED + '\n' + call(LONG_ARGS))
            + turn('tool', DECOY) + turn('assistant', 'Example: ```\n' + call('["é"]') + '\n```') + EOS)


class TinyLM(torch.nn.Module):
    """Position- and prefix-dependent rows: overlapping contexts need not give the same CE."""
    def __init__(self):
        super().__init__()
        self.c = {'vocab': VOCAB, 'eos_id': SPECIAL[EOS]}
        self.lm_head = torch.nn.Linear(3, VOCAB, bias=False)
        with torch.no_grad():
            v = torch.arange(VOCAB).float()
            self.lm_head.weight.copy_(torch.stack((v.cos(), v.sin(), v / VOCAB), dim=1))
        self.hidden_inputs = []

    def hidden(self, ids, cu_seqlens, max_seqlen=0):
        self.hidden_inputs.append(ids.detach().cpu().tolist())
        x = ids.reshape(-1).float()
        return torch.stack((x.sin(), x.cumsum(0).remainder(37) / 13,
                            torch.arange(len(x), device=x.device) / 40), dim=1)


def judge_reference(scorer, ids, text):
    """Mirror the public judge's preprocessing, not any calibration helpers."""
    offsets = decode_offsets(scorer, ids, text)
    assert offsets is not None
    assistant = score.assistant_spans(text)
    calls = score.tool_call_spans(text, assistant)
    args = score.tool_args_spans(text, calls)
    mask = np.logical_and.reduce([score.model_output_mask(text, offsets, spans)
                                  for spans in (assistant, calls, args)])
    rows = []
    plan = bpb.plan(len(ids), bpb.window_len(scorer), scorer.bos_id, ids[0])
    for lo, hi, first, bos in plan:
        first = max(first, lo + 1 - int(bos))
        selected = np.flatnonzero(mask[first:hi]) + first
        if len(selected):
            window = ([scorer.bos_id] if bos else []) + ids[lo:hi]
            rows.append((window, selected - lo + int(bos), selected))
    return mask, rows


class PriorWindowsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls.tok = model.CopyTikTok(r'(?s:.+)', {bytes([i]): i for i in range(256)}, SPECIAL,
                                   VOCAB, SPECIAL[BOS], SPECIAL[EOS])

    def setUp(self):
        self.scorer = model._M(TinyLM(), self.tok, 'cpu', context=101).eval()
        env = patch.dict(os.environ, NANOTB_MAX_WINDOW='79', NANOTB_MIN_WINDOW='0')
        env.start()
        self.addCleanup(env.stop)
        self.bias = torch.cos(torch.arange(VOCAB) * .37) * 2

    def exported(self, text):
        ids = self.scorer.tokenize(text)
        self.assertEqual(self.scorer.detokenize(ids), text)
        raw = np.asarray(ids + [self.scorer.eos_id], dtype=np.uint16)
        raw.setflags(write=False)
        return ids, raw

    def test_selected_windows_match_judge(self):
        ids, raw = self.exported(DOCUMENT)
        mask, reference = judge_reference(self.scorer, ids, DOCUMENT)
        # This tokenizer splits every UTF-8 character into bytes. All bytes of a
        # split character share its decoded span, not just the last byte.
        self.assertEqual(mask.sum(), len((LONG_ARGS + '["é"]').encode()))
        self.assertGreater(len(reference), 3)
        self.assertEqual(reference[-1][0][-1], self.scorer.eos_id)
        for limit in (0, 1, 3, len(reference) + 2):
            with self.subTest(limit=limit):
                got = list(exact_windows(self.scorer, raw, max_windows=limit))
                expected = reference[:limit]
                self.assertEqual(len(got), len(expected))
                absolute = []
                for (window, pos), (ref_window, ref_pos, ref_abs) in zip(got, expected):
                    for arr in (window, pos):
                        self.assertIsInstance(arr, np.ndarray)
                        self.assertIn(arr.dtype.kind, 'iu')
                    np.testing.assert_array_equal(window, ref_window)
                    np.testing.assert_array_equal(pos, ref_pos)
                    absolute.extend((pos.astype(np.int64) + ref_abs[0] - ref_pos[0]).tolist())
                self.assertEqual(len(absolute), len(set(absolute)))
                np.testing.assert_array_equal(absolute, np.flatnonzero(mask)[:len(absolute)])
                np.testing.assert_array_equal(raw, ids + [self.scorer.eos_id])

    def test_complete_document_without_export_eos(self):
        text = BOS + turn('assistant', call('"café"'))
        ids = self.scorer.tokenize(text)
        self.assertNotEqual(ids[-1], self.scorer.eos_id)
        mask, reference = judge_reference(self.scorer, ids, text)
        got = list(exact_windows(self.scorer, np.asarray(ids), 10))
        self.assertGreater(int(mask.sum()), 0)
        self.assertEqual(len(got), len(reference))
        for (window, pos), (expected_window, expected_pos, _) in zip(got, reference):
            np.testing.assert_array_equal(window, expected_window)
            np.testing.assert_array_equal(pos, expected_pos)

    def test_empty_selection(self):
        for text in ('', BOS + turn('assistant', '<think>' + DECOY + '</think>\n' + MALFORMED),
                     BOS + turn('user', DECOY) + START + 'assistant' + END + '\n' + DECOY):
            with self.subTest(text=text):
                _, raw = self.exported(text)
                windows = list(exact_windows(self.scorer, raw, max_windows=9))
                self.assertEqual(windows, [])
                sums, count = score_windows(self.scorer, windows, self.bias)
                torch.testing.assert_close(sums.cpu(), torch.zeros(5, dtype=torch.float64))
                self.assertIsInstance(count, Integral)
                self.assertEqual(count, 0)
                self.assertEqual(self.scorer.model.hidden_inputs, [])

    def test_train_holdout_to_frozen_vector(self):
        _, raw = self.exported(BOS + turn('assistant', call('"zzzzzzzzzzzzzzzzzzzz"')))
        train_ids = np.array([0] * 64 + [122] * 16, np.uint16)
        raw_ids = np.concatenate([train_ids, raw, [65535]]).astype(np.uint16)
        raw_ids.flags.writeable = False
        n, m = len(train_ids), len(train_ids) + len(raw)
        offsets = [(0, n), (n, m), (m, m + 1)]
        # Invalid categories poison the holdout and ineligible doc for fitting;
        # calibration must use judge masks and not touch those labels.
        tags = np.array([0]*64 + [6]*16 + [255]*(len(raw)+1), np.uint8)
        tags.flags.writeable = False
        lm = self.scorer.model
        lm.c['seq_len'] = self.scorer.context
        with torch.no_grad():
            lm.lm_head.weight.zero_()
        args = (lm, self.tok, raw_ids, tags, offsets, [1., 1., 0.], {1})
        strength, vector, count = calibrate_selected(*args, [1], 'cpu', float('inf'))
        self.assertEqual(strength, 1.)
        self.assertEqual(count, 22)  # includes both JSON string quotes
        total = np.bincount(train_ids, minlength=VOCAB)
        arg = np.bincount(train_ids[64:], minlength=VOCAB)
        expected = (np.log((arg + 1)/(sum(arg) + VOCAB)) - np.log((total + 1)/(n + VOCAB)))
        np.testing.assert_allclose(vector.numpy(), expected, atol=1e-6)
        self.assertEqual(calibrate_selected(*args, [], 'cpu', float('inf')), (0., None, 0))
        with self.assertRaisesRegex(ValueError, 'holdout'):
            calibrate_selected(*args, [0], 'cpu', float('inf'))
        with self.assertRaises(TimeoutError):
            calibrate_selected(*args, [1], 'cpu', 0.)

    @torch.no_grad()
    def test_losses_match_wrapper_and_token_bits(self):
        ids, raw = self.exported(DOCUMENT)
        before = raw.copy()
        mask, reference = judge_reference(self.scorer, ids, DOCUMENT)
        windows = exact_windows(self.scorer, raw, max_windows=len(ids))
        sums, count = score_windows(self.scorer, windows, self.bias, chunk_rows=7)
        self.assertEqual(self.scorer.model.hidden_inputs, [w for w, _, _ in reference])
        np.testing.assert_array_equal(raw, before)
        self.assertIsInstance(count, Integral)
        self.assertEqual(count, int(mask.sum()))
        self.assertIsInstance(sums, torch.Tensor)
        self.assertEqual(sums.dtype, torch.float64)
        expected = []
        for scale in (0., .125, .25, .5, 1.):
            wrapper = model._M(self.scorer.model, self.tok, 'cpu', self.scorer.context,
                               frozen_logit_bias=self.bias * scale if scale else None)
            losses = []
            for window, pos, _ in reference:
                x = torch.tensor(window)
                logits = wrapper.logits(x[None])[0]
                losses.append(F.cross_entropy(logits[pos - 1], x[pos], reduction='none'))
            expected.append(torch.cat(losses).double().sum())
        torch.testing.assert_close(sums.cpu(), torch.stack(expected), rtol=2e-7, atol=2e-6)
        bits = bpb.token_bits(self.scorer, ids, device='cpu')
        np.testing.assert_allclose(sums[0].item(), bits[mask].sum() * bpb.LN2, rtol=2e-7)


if __name__ == '__main__':
    unittest.main()
