"""Window geometry only, no forward passes. Use same fixture as check_sampling.py."""
import sys
from pathlib import Path
import numpy as np
import torch

sys.path[:0] = [str(Path(__file__).resolve().parent / 'recipe'), '/task']
import model
import train
from confidence import call_ranges
from nanotb.bpb import plan
from nanotb.score import assistant_spans, tool_call_spans, tool_args_spans, model_output_mask


def counts(ids, mask, ctx, bos, enter, resets):
    targets = covered = work = rows = chunks = 0
    for lo, hi, s, prepend in plan(len(ids), ctx-int(bos is not None), bos, ids[0]):
        x = ([bos] if prepend else []) + ids[lo:hi]
        selected = np.zeros(len(x), bool)
        start = max(s, lo+1-int(prepend))
        a = start-lo+int(prepend)-1
        selected[a:a+hi-start] = mask[start:hi]
        rows += len(x)
        targets += selected.sum()
        for begin, end in call_ranges(x, enter, resets):
            covered += selected[begin:end].sum()
            work += end-begin
            chunks += (end-begin+63)//64
    return np.array([targets, covered, work, rows, chunks], np.int64)


def main(checkpoint, root):
    m = model.load(checkpoint, torch.device('cpu'))
    ts, offs = train.load_source_tokens(root/'train')
    src = train.SourceDecoder(root/'tokenizer/tokenizer.json')
    enter = m.tok.token_to_id('<tool_call>')
    resets = {m.tok.token_to_id('</tool_call>'), m.eot_id, m.eos_id}
    total = {w: np.zeros(5, np.int64) for w in [256, 4096, 32768]}
    for d in range(320,352):
        text = src.decode_body(ts,*map(int,offs[d]))[0]
        ids = list(m.tokenize(text)); off = np.array(m.token_offsets(text))
        spans = assistant_spans(text); calls = tool_call_spans(text, spans)
        mask = np.ones(len(ids), bool)
        for group in [spans, calls, tool_args_spans(text, calls)]:
            mask &= model_output_mask(text, off, group)
        for w in total:
            total[w] += counts(ids, mask, w, m.bos_id, enter, resets)
    for w, (targets, covered, work, rows, chunks) in total.items():
        print(f'{w=} {targets=} {covered=} {work=} {rows=} {chunks=}', flush=True)


if __name__ == '__main__':
    main(sys.argv[1], Path(sys.argv[2]))
