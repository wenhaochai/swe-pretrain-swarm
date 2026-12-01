"""CPU-only regression. Run once per arm from outside the source directory:
python -I -B /path/to/check.py TRUSTED_PREPARED_SOURCE TRUSTED_TRAIN_SMOKE_CHECKPOINT
Requires an enabled SessionPointer in a reduced static checkpoint. Only synthetic
queries are used; the fresh one-step fit writes only to a temporary directory.
"""
import os
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

if not sys.flags.isolated or sys.flags.optimize:
    raise RuntimeError('run with python -I, without -O')
os.environ.update(CUDA_VISIBLE_DEVICES='', NANOTB_TRITON_CPU='0', TORCH_FORCE_WEIGHTS_ONLY_LOAD='1')
import numpy as np
import torch

source, checkpoint = map(Path, sys.argv[1:])
sys.path.insert(0, str(source.resolve(strict=True)))  # trusted code only, never checkpoint directory
import model
import pointer

torch.set_num_threads(1)
torch.manual_seed(48)
r = model.load(str(checkpoint), torch.device('cpu'))
assert r.pointer is not None and not r.dyn_cfg['enabled'] and getattr(r, 'bonus', None) is None
assert all(p.dtype == torch.float32 for p in r.pointer.parameters())
enter, leave = map(r.tok.token_to_id, ('<tool_call>', '</tool_call>'))
# Different examples, each with repeated targets to exercise the active copy path.
rows = [r.tokenize('<tool_call>' + (word + ' beta ') * 6 + '</tool_call>')
        for word in ('alpha', 'gamma', 'delta', 'theta')]
# Exercise a real second-stage emission ID in the phrase arm, not just base IDs.
if hasattr(r.tok, 'codec'):
    phrase_id = min(r.tok.codec.table)
    for row in rows:
        row[1:1] = [phrase_id, phrase_id]
assert all(2 < len(row) <= r.context and row[0] == enter and row[-1] == leave for row in rows)
ends = np.cumsum([len(row) for row in rows]); starts = np.r_[0, ends[:-1]]
tokens = np.concatenate(rows); cats = np.full(len(tokens), 6, dtype=np.uint8)
ids = torch.tensor([rows[0]])
active = pointer.call_positions(ids[0], enter, leave, r.eot_id, r.eos_id)
assert len(active) == ids.shape[1] - 1
counts = Counter()
prepare, forward = pointer.SessionPointer.prepare, pointer.SessionPointer.forward


def check_hidden(h):
    assert h.device.type == 'cpu' and h.dtype == expected, (phase, h.dtype, expected)


def traced_prepare(self, ids, h, *args, **kwargs):
    check_hidden(h)
    counts[phase, 'prepare'] += 1
    return prepare(self, ids, h, *args, **kwargs)


def traced_forward(self, ids, h, pos, lm, state, target=None):
    check_hidden(h)
    counts[phase, 'infer' if target is None else 'target'] += 1
    result = forward(self, ids, h, pos, lm, state, target)
    assert all(torch.isfinite(t).all() for t in ((result,) if target is None else result))
    return result


with patch.object(pointer.SessionPointer, 'prepare', traced_prepare), patch.object(pointer.SessionPointer, 'forward', traced_forward):
    phase, expected = 'fit', torch.bfloat16
    os.environ['NANOTB_CPU_BF16_TEST'] = '1'
    canon = model.build_transducer_conjugate_tables(r.tok, r.tok.vocab_size)[2]
    with TemporaryDirectory() as tmp:
        head, info = pointer.fit_session_pointer(r.model, r.tok, tokens, cats, np.column_stack([starts, ends]),
            SimpleNamespace(canon_lut=canon), 0, 1, 48, [3], tmp, n_steps=1)
    assert info['val_tokens'] > 0 and head is not None  # repeated targets should pass synthetic gate
    assert all(p.dtype == torch.float32 and p.grad is not None and p.grad.dtype == torch.float32
               and p.grad.isfinite().all() for p in head.parameters())
    assert any(p.grad.count_nonzero() for p in head.parameters())
    assert counts['fit', 'target'] >= 4 and counts['fit', 'prepare'] >= 4

    # Both scorer passes use the SAME reloaded pointer and weights, not two independent fits.
    phase, expected = 'reference', torch.float32
    os.environ['NANOTB_CPU_BF16_TEST'] = '0'
    ref = r.logits(ids)
    phase, expected = 'bf16', torch.bfloat16
    os.environ['NANOTB_CPU_BF16_TEST'] = '1'
    out = r.logits(ids)
    assert torch.isfinite(ref).all() and torch.isfinite(out).all()
    for cut in range(1, ids.shape[1]):
        changed = ids.clone()
        changed[:, cut:] = (changed[:, cut:] + 1) % r.tok.vocab_size
        candidate = r.logits(changed)
        assert torch.isfinite(candidate).all()
        torch.testing.assert_close(candidate[:, :cut], out[:, :cut], rtol=0, atol=0)
    for stage in ('reference', 'bf16'):
        assert counts[stage, 'infer'] and counts[stage, 'prepare']

delta = (out - ref).abs()[0, active]
print(f'{type(r.tok).__name__}: active={len(active)} exact_future_cuts={ids.shape[1]-1} '
      f'FP32_grad_tensors={len(list(head.parameters()))} active_BF16_vs_FP32_logp '
      f'max_abs={delta.max().item():.9g} mean_abs={delta.mean().item():.9g} calls={dict(counts)}')
