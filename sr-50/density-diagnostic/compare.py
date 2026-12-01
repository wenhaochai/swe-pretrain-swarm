"""Compare paired reduced-model checkpoints on train only; not a submission or judge."""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--code', type=Path, required=True, help='trusted hybrid recipe source')
    p.add_argument('--sessions', nargs=2, type=int, default=(256, 384), metavar=('START', 'STOP'),
                   help='half-open range of held-out training sessions (default: 256 384)')
    for arm in ('parent', 'density', 'placebo'):
        p.add_argument('--' + arm, type=Path, nargs=2, required=True, metavar=('SEED0', 'SEED1'))
    args = p.parse_args()
    sys.path.insert(0, str(args.code.resolve()))
    import train as tr
    from nanotb.score import assistant_spans, model_output_mask, span_bytes, tool_args_spans, tool_call_spans

    arms = (args.parent, args.density, args.placebo)
    tokenizers, models = [], []
    for seed in range(2):
        paths = [arm[seed] for arm in arms]
        assert len({(path / 'custom_tok.json').read_bytes() for path in paths}) == 1
        tokenizers.append(tr.M.CopyTikTok.load(str(paths[0] / 'custom_tok.json')))
        models.append([tr.M.load(str(path), torch.device('cpu')) for path in paths])

    tokens, offsets = tr.load_source_tokens('/data/train')
    decoder = tr.SourceDecoder('/data/tokenizer/tokenizer.json')
    bits = np.zeros((2, 3), dtype=np.float64)
    lower_than_parent = np.zeros((2, 3), dtype=np.int64)
    nbytes = count = 0
    first, stop = args.sessions
    if not 192 <= first < stop <= len(offsets):
        p.error('choose sessions after the 192 pilot fitting sessions and within /data/train')
    for lo, hi in offsets[first:stop]:
        text = decoder.decode_body(tokens, max(lo, hi - 2048), hi)[0]
        spans = tool_args_spans(text, tool_call_spans(text, assistant_spans(text)))
        if not spans:
            continue
        enc = [(np.array(tok.encode(text)), np.asarray(tok.token_offsets(text))) for tok in tokenizers]
        for span in reversed(spans):
            ixes = [np.flatnonzero(model_output_mask(text, off, [span])) for _, off in enc]
            if not all(len(ix) and ix[0] > 0 and ix[-1] - ix[0] < 192 for ix in ixes):
                continue
            for seed, ((seq, _), ix) in enumerate(zip(enc, ixes)):
                start = max(0, int(ix[-1]) - 255)
                x = torch.tensor(seq[start:ix[-1] + 1]); pos = torch.tensor(ix - start - 1)
                losses = np.array([torch.nn.functional.cross_entropy(m.logits(x[None])[0, pos], x[pos + 1], reduction='sum').item() / math.log(2) for m in models[seed]])
                bits[seed] += losses
                lower_than_parent[seed] += losses < losses[0]
            nbytes += span_bytes(text, [span]); count += 1
            break
    assert nbytes > 0
    print(f'{count} complete arguments; {nbytes} UTF-8 bytes; columns: parent, density, placebo')
    print(bits / nbytes)
    print('Counts lower than parent:', lower_than_parent.tolist())


if __name__ == '__main__':
    main()
