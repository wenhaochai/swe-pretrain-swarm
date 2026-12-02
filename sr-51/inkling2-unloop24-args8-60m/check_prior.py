"""Run directly or under torchrun --standalone --nproc_per_node=2 (CPU/Gloo)."""
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
import torch.distributed as dist

sys.path[:0] = [str(Path(__file__).resolve().parent / 'recipe'), '/task']
from args_prior import assemble_prior, count_args, distributed_prior, fit_documents


class ByteCodec:
    eos_id, vocab_size = 256, 257
    ps = [chr(i) if i < 128 else None for i in range(256)] + ['']

    def decode(self, ids):
        return bytes(ids).decode('utf-8', errors='replace')


def check():
    world = int(os.environ.get('WORLD_SIZE', 1))
    if world > 1:
        dist.init_process_group('gloo')
    rank = int(os.environ.get('RANK', 0)); tok = ByteCodec()
    def turn(role, text):
        return '<|start_header_id|>' + role + '<|end_header_id|>\n' + text + '<|eot_id|>'
    def call(value):
        return '<tool_call>\n{"name": "test", "arguments": ' + value + '}\n</tool_call>'
    arg = json.dumps({'é': ['甲', '🙂']}, ensure_ascii=False)
    docs = [turn('assistant', '<think>' + call('888') + '</think>\n' + call(arg)),
            turn('assistant', call('"EXCLUDED"')), turn('user', call('555')),
            turn('assistant', call('73')), turn('assistant', '{"arguments": 999}')]
    rows = [np.asarray([*s.encode(), tok.eos_id], dtype=np.uint16) for s in docs]
    ends = np.cumsum([0] + list(map(len, rows))); off = np.stack([ends[:-1], ends[1:]], axis=1); tokens=np.concatenate(rows)
    sample = fit_documents(len(rows), {1}, 0)
    expected = np.bincount([*arg.encode(), *b'73'], minlength=257)
    assert np.array_equal(expected, count_args(tokens, off, sample, tok))
    assert np.array_equal(fit_documents(3000, {7}, 1), fit_documents(3000, {7}, 1))
    assert len(set(fit_documents(3000, {7}, 1))) == 1024 and 7 not in fit_documents(3000, {7}, 1)
    got = distributed_prior(tokens, off, {1}, tok, 0, torch.device('cpu'), rank, world)
    assert torch.equal(got, assemble_prior(expected)) and abs(float(got.exp().sum()) - 1.) < 1e-6
    try:
        distributed_prior(tokens, off, set(range(len(rows))), tok, 0, torch.device('cpu'), rank, world)
    except ValueError as exc:
        assert 'no scored' in str(exc)
    else:
        raise AssertionError('empty fit must fail')
    if world > 1:
        dist.destroy_process_group()
    if rank == 0:
        print('PASS exact UTF-8 counts; assistant/think/shell/holdout exclusion; sample limit; normalized prior; empty-count guard; world=',world)


if __name__ == '__main__':
    check()
