"""TRAIN-only unigram diagnostic. Args: fit fixture, panel dir, new JSON output."""
import json
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from tokenizers import Tokenizer

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/'native32k-directed/recipe'), '/task']
from count_init import sample_pairs
from model import CONFIG, EOS_ID
from nanotb import score
from nanotb.appl import decode_offsets


def targets(src, off, seed, stride, limit=2**22, window=4096):
    lens = off[:, 1] - off[:, 0] - 1
    valid = lens > 0
    starts = off[valid, 0]
    ends = lens[valid].cumsum()
    rng = np.random.default_rng(seed)
    assert ends[-1] > limit and limit % window == window % stride == 0
    at = np.arange(0, window, stride)
    out = np.empty((limit//window, len(at)), dtype=np.int64)
    for row in out:
        i = ends.searchsorted(rng.integers(ends[-1]), side='right')
        size = ends[i] - (ends[i-1] if i else 0)
        row[:] = src[starts[i] + 1 + (rng.integers(size) + at) % size]
    return out.ravel()


def panel_rows(src, off, fit, panel, tok):
    codec = SimpleNamespace(detokenize=lambda x: tok.decode(x, skip_special_tokens=False))
    for i in np.load(panel/'eval_ids.npy', allow_pickle=False):
        a,b = off[i]
        assert not ((fit[:,0] < b) & (a < fit[:,1])).any() and src[b-1] == EOS_ID
        text = codec.detokenize(src[a:b-1].tolist())
        ids = tok.encode(text, add_special_tokens=False).ids
        assert codec.detokenize(ids) == text
        offsets = decode_offsets(codec, ids, text)
        assert offsets is not None
        spans = score.tool_args_spans(text, score.tool_call_spans(text, score.assistant_spans(text)))
        mask = score.model_output_mask(text, offsets, spans)
        assert not mask[0] and np.sum(mask) > 0
        yield score.span_bytes(text, spans), np.asarray(ids)[mask]


def main():
    fixture,panel,path = map(Path,sys.argv[1:])
    root = Path('/data/train')
    src = np.memmap(root/'tokens.bin', dtype=np.uint32, mode='r')
    off = np.load(root/'offsets.npy', allow_pickle=False)
    fit = np.load(fixture/'train/offsets.npy', allow_pickle=False)
    tok = Tokenizer.from_file(str(fixture/'tokenizer/tokenizer.json'))
    rows = list(panel_rows(src, off, fit, panel, tok))
    vocab = CONFIG['vocab']; results = []
    for seed in (0,1):
        def counts(method):
            if method == 'encoded':
                y = sample_pairs(src, fit, set(), vocab, seed+8301) % vocab
            else:
                y = targets(src, fit, seed+8301, int(method))
            return np.bincount(y, minlength=vocab)
        ref = sample_pairs(src, fit, set(), vocab, seed+8301) % vocab
        for stride in (1,16):
            assert np.array_equal(ref[::stride], targets(src,fit,seed+8301,stride))
        methods = ('encoded','1','16'); times = {m:[] for m in methods}; hist = {}
        for k in range(3):
            for m in methods[k:]+methods[:k]:
                t = perf_counter(); hist[m] = counts(m); times[m].append(perf_counter()-t)
        bits = []
        for c in (hist['1'],hist['16'],16*hist['16']):
            bits.append(np.log2(vocab+c.sum())-np.log2(1.+c))
        per = np.array([[n,*[v[y].sum() for v in bits]] for n,y in rows]); total = per.sum(0)
        results.append(dict(seed=seed, order=['full','thin','thin_rescaled'], bpb=(total[1:]/total[0]).tolist(), bytes=int(total[0]), targets=sum(len(y) for n,y in rows), supported=[int(np.count_nonzero(hist[m])) for m in ('1','16')], seconds=times, direct_targets_exact=True, per_repo_bytes_bits=per.tolist()))
    with path.open('x') as f: json.dump(results,f,indent=2); f.write('\n')
    for r in results: print({k:v for k,v in r.items() if k!='per_repo_bytes_bits'})


if __name__ == '__main__': main()
