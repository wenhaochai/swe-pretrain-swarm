"""Frozen gated checkpoint versus itself with identity gates, on the paired TRAIN panel."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('recipe', 'fixture', 'output'):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    sys.path[:0] = [str(args.recipe), '/task']
    from model import load
    from data import SourceDecoder
    from nanotb import bpb, score
    from nanotb.appl import decode_offsets

    torch.set_num_threads(1)
    src = Path('/data/train')
    dec = SourceDecoder('/data/tokenizer/tokenizer.json')
    tokens = np.memmap(src/'tokens.bin', dtype=np.uint32, mode='r')
    offsets = np.load(src/'offsets.npy', allow_pickle=False)
    previous = json.loads((args.fixture/'results/results.json').read_text())
    records = []
    for seed in (0, 1):
        path = args.fixture/f'results/{seed}-1'
        trained, disabled = [load(path, 'cpu') for _ in range(2)]
        with torch.no_grad():
            for block in disabled.net.blocks:
                block.head_gate.zero_()
        rng = np.random.default_rng(527)
        rows = []
        for doc in np.load(args.fixture/'panel/eval_ids.npy', allow_pickle=False):
            lo, hi = offsets[doc]
            hi -= int(tokens[hi-1] == dec.eos_id)
            text = b''.join(map(dec.pb.__getitem__, tokens[lo:hi].tolist())).decode()
            ids = trained.tokenize(text)
            spans = score.tool_args_spans(text, score.tool_call_spans(text, score.assistant_spans(text)))
            pos = np.flatnonzero(score.model_output_mask(text, decode_offsets(trained, ids, text), spans))
            sel = np.sort(rng.choice(pos, min(len(pos), 96), replace=False))
            sums = np.zeros(2); seen = 0
            for lo, hi, start, pre in bpb.plan(len(ids), trained.context-1, trained.bos_id, ids[0]):
                at = sel[(sel >= max(start, lo+1-int(pre))) & (sel < hi)]
                if not len(at): continue
                x = torch.tensor(([trained.bos_id] if pre else []) + ids[lo:hi])[None]
                j = torch.tensor(at-lo+int(pre)-1)
                for k, net in enumerate((trained, disabled)):
                    sums[k] += bpb._bits_of(net.logits(x)[0,j], x[0,j+1]).sum()
                seen += len(at)
            assert seen == len(sel) and seen > 0
            rows.append([score.span_bytes(text, spans), *(sums*len(pos)/seen)])
        rows = np.array(rows); totals = rows.sum(0); scores = totals[1:]/totals[0]
        np.testing.assert_allclose(scores[0], previous[seed]['bpb'][1], atol=1e-8, rtol=0)
        boot = rows[np.random.default_rng(52).integers(len(rows), size=(2000,len(rows)))].sum(1)
        delta = (boot[:,2]-boot[:,1])/boot[:,0]
        records.append(dict(seed=seed, trained=float(scores[0]), disabled=float(scores[1]),
                            disabled_minus_trained=float(scores[1]-scores[0]),
                            interval=np.quantile(delta, [.025,.975]).tolist()))
        print(records[-1], flush=True)
    with args.output.open('x') as f:
        json.dump(records, f, indent=2); f.write('\n')


if __name__ == '__main__': main()
