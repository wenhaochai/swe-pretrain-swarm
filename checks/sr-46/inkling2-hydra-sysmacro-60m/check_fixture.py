"""Verify lossless compression and judge masks for the system-bearing smoke fixture."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, '/task')
from nanotb.appl import decode_offsets
from nanotb.score import assistant_spans, tool_call_spans, tool_args_spans, model_output_mask, load_model, span_bytes


def main(src, ckpt, sessions):
    m = load_model(src, ckpt, torch.device('cpu'))
    n = arg_bytes = arg_tokens = tokens = 0
    sys_lengths = []
    with gzip.open(sessions, 'rt') as f:
        for line in f:
            text = json.loads(line)['text']
            ids = m.tokenize(text)
            assert m.detokenize(ids) == text
            off = decode_offsets(m, ids, text)
            np.testing.assert_array_equal(off, m.token_offsets(text))
            args = tool_args_spans(text, tool_call_spans(text, assistant_spans(text)))
            mask = model_output_mask(text, off, args)
            assert args and mask.sum() > 0
            for a,b in args:
                hits = off[model_output_mask(text, off, [(a,b)])]
                assert len(hits) and np.all((a < hits[:,1]) & (hits[:,1] <= b)), 'missing or misaligned argument targets'
            end = text.index('<|eot_id|>')
            sys_lengths.append(int(np.sum(off[:,1] <= end)))
            tokens += len(ids)
            n += 1
            arg_bytes += span_bytes(text,args)
            arg_tokens += int(mask.sum())
    print(json.dumps(dict(docs=n, tokens=tokens, argument_bytes=arg_bytes, argument_tokens=arg_tokens,
                          system_prefix_tokens_min=min(sys_lengths),system_prefix_tokens_max=max(sys_lengths))))


if __name__=='__main__':
    main(*sys.argv[1:])
