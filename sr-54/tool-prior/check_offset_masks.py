"""Compare reduced-model train diagnostics with judge mask selection; not packaged."""
import gzip
import itertools
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path[:0] = [str(Path(__file__).resolve().parent/'recipe'), '/task']
import model
from nanotb.appl import decode_offsets
from nanotb.score import assistant_spans, model_output_mask, tool_args_spans, tool_call_spans, valid_offsets


def main(checkpoint, root, start, count):
    torch.set_num_threads(2)
    r = model.load(checkpoint, torch.device('cpu'))
    stats = Counter()
    with gzip.open(root/'train/sessions.jsonl.gz', 'rt') as f:
        for line in itertools.islice(f, start, start + count):
            text = json.loads(line)['text']; ids = r.tokenize(text)
            off = np.asarray(r.token_offsets(text)); derived = decode_offsets(r, ids, text)
            accepted = valid_offsets(off, ids, text, r)
            spans = assistant_spans(text); calls = tool_call_spans(text, spans); args = tool_args_spans(text, calls)
            def mask(o):
                return np.logical_and.reduce([model_output_mask(text, o, s) for s in (spans, calls, args)])
            diag = mask(off); stats['docs'] += 1; stats['tokens'] += len(ids); stats['diagnostic_targets'] += int(diag.sum())
            stats['accepted'] += int(accepted); stats['derived_failed'] += int(derived is None)
            dec = np.zeros(len(ids), bool) if derived is None else mask(derived)
            if derived is not None:
                stats['different_offset_rows'] += int((off != derived).any(1).sum())
                stats['different_derived_mask_rows'] += int((diag != dec).sum())
            official = diag if accepted else dec
            stats['diagnostic_only_targets'] += int((diag & ~official).sum()); stats['judge_only_targets'] += int((official & ~diag).sum())
    print(dict(stats))


if __name__ == '__main__': main(sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
