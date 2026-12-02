"""CPU short-context parity diagnostic on train-only UTF-8 bytes. No model or data is saved."""
import gzip
import json
import math
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent / 'job'))
import train as t
from nanotb.score import assistant_spans, tool_args_spans, tool_call_spans


def windows(text, context):
    # Extract one whole argument per window. Preserve its preceding context and
    # position within the session; do not concatenate disconnected segments.
    spans = tool_args_spans(text, tool_call_spans(text, assistant_spans(text)))
    for lo, hi in spans:
        arg = text[lo:hi].encode('utf-8')
        if not 0 < len(arg) < context:
            continue
        prefix = text[max(0, lo-context):lo].encode('utf-8')[-(context-len(arg)):]
        if prefix:
            yield torch.tensor(list(prefix + arg)), len(prefix)


def samples(context, count):
    examples = []
    with gzip.open('/data/train/sessions.jsonl.gz', 'rt', encoding='utf-8') as f:
        for line in f:
            # One example per input session to avoid within-session reuse.
            sample = next(windows(json.loads(line)['text'], context), None)
            if sample is not None:
                examples.append(sample)
            if len(examples) == count:
                return examples
    raise RuntimeError('not enough train sessions with complete argument spans')


def measure(model, items):
    bits, size = 0., 0
    with torch.no_grad():
        for ids, first in items:
            cu = torch.tensor([0, len(ids)], dtype=torch.int32)
            h = model.hidden(ids, cu)
            logits = model.lm_head(h[first-1:-1].float())
            bits += F.cross_entropy(logits, ids[first:], reduction='sum').item() / math.log(2)
            size += len(ids) - first
    return bits / size


def main():
    torch.set_num_threads(1)
    items = samples(128, 12)
    fits, probes = items[:4], items[4:]
    c = dict(t.M.CONFIG, loop_num_passes=1, checkpoint_loop=True, vocab=256, hidden=32, inter=48,
             layers=7, loop_start=3, loop_end=6, heads=2, kv_heads=1, head_dim=16, d_rel=4,
             rel_extent=64, sliding_window_size=64, seq_len=128)
    scores = []
    for arm in ('stock','fused'):
        model = t.M.Inkling2Mini(c); model.init_weights(5604); t.freeze_unused(model)
        opt = t.MuonH(model)
        with t.select_arm(t.M, arm):
            series = [measure(model, probes)]
            for ids, _ in fits:
                cu = torch.tensor([0, len(ids)], dtype=torch.int32)
                logits = model.lm_head(model.hidden(ids, cu).float())
                F.cross_entropy(logits[:-1], ids[1:]).backward(); opt.step(.01,.004)
                model.zero_grad(set_to_none=True)
                series.append(measure(model, probes))
            scores.append(series)
    assert all(math.isfinite(x) for row in scores for x in row) and scores[0] == scores[1], scores
    print(json.dumps(dict(train_updates=len(fits), train_probe_args=len(probes),
                          train_probe_arg_bytes=sum(len(ids)-start for ids,start in probes),
                          stock_args_bpb=scores[0], fused_args_bpb=scores[1], max_abs_delta=0.)))


if __name__ == '__main__':
    main()
