"""CPU only: python -I /absolute/path/to/screen.py /data
Reads only train/{tokens.bin,offsets.npy} and tokenizer/tokenizer.json.
Runs the sibling frozen phrase worker as-is and times its shard-write context.
"""
import argparse
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import os
from pathlib import Path
import shutil
import statistics
import sys
import tempfile
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

os.environ.update(CUDA_VISIBLE_DEVICES='', TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='2')
os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'phrase-hybrid-scale'))
import numpy as np
import tiktoken
import tokenizers
import train


def checked_native(tok):
    base = tok.base
    assert type(base) is train.M.CopyTikTok and tok.codec.base_tok is base and tok.codec.table
    def native(texts, num_threads=4):
        with ThreadPoolExecutor(max_workers=max(1, int(num_threads))) as pool:
            return list(pool.map(partial(base._enc.encode_to_numpy, allowed_special='all'), texts))

    probes = ['', 'é🙂', *base.special_tokens, 'a' + ''.join(base.special_tokens) + 'z']
    listed = base.encode_batch(probes, num_threads=2)
    buffered = native(probes, num_threads=2)
    assert all(a.dtype == np.uint32 and a.tolist() == b for a, b in zip(buffered, listed, strict=True))
    assert listed[0] == [] and listed[2:-1] == [[i] for i in base.special_tokens.values()]
    expected_phrase = tok.encode_batch(probes, num_threads=2)
    with patch.object(base, 'encode_batch', native):
        assert tok.encode_batch(probes, num_threads=2) == expected_phrase
    return native


def measure(mode, toks, sample, decoder, tok, native, barrier=None):
    base = tok.base
    times = []
    @contextmanager
    def measured_shard(path, *args, **kwargs):
        if barrier is not None:
            barrier.wait()
        start = perf_counter()
        with open(path, *args, **kwargs) as f:
            yield f
        times.append((start, perf_counter()))
        if barrier is not None:
            barrier.wait()  # exclude merge and prevent overlap with peer timed work

    def worker_open(path, mode='r', **kwargs):
        if Path(path).name == 'shard_0.u16' and mode == 'wb':
            return measured_shard(path, mode, **kwargs)
        return open(path, mode, **kwargs)

    args = SimpleNamespace(max_steps=1, seq_len=512, batch=1, out=tempfile.gettempdir())
    with patch.object(train, 'open', worker_open, create=True), patch.object(
            base, 'encode_batch', native if mode == 'B' else base.encode_batch):
        ids, bounds, docs, tmp, meta = train.retokenize_corpus_parallel(
            toks, sample, decoder, tok, args, rank=0, world=1, use_ddp=False)
    try:
        assert np.array_equal(docs, np.arange(len(sample))) and meta['threads_per_rank'] == 2
        assert len(times) == 1 and ids.dtype == np.uint16
        return times[0], (ids.tobytes(), np.diff(bounds, axis=1).tobytes())
    finally:
        del ids
        shutil.rmtree(tmp)


def main(root):
    toks, offs = train.load_source_tokens(str(root / 'train'))
    decoder = train.SourceDecoder(root / 'tokenizer' / 'tokenizer.json')
    chosen = np.random.default_rng(48).choice(len(offs), 128, replace=False)
    fit_offs, sample = offs[chosen[:64]], offs[chosen[64:]].copy()
    sample[:, 1] = np.minimum(sample[:, 1], sample[:, 0] + 4096)
    tok = train.fit_copy_tokenizer(toks, fit_offs, decoder, target_vocab=8192,
                                   fit_docs=64, seed=48, slice_toks=1024, max_mb=4)
    native = checked_native(tok)
    base = tok.base
    print('versions', tiktoken.__version__, tokenizers.__version__, np.__version__,
          'cpus', sorted(os.sched_getaffinity(0)), 'source IDs', int(np.diff(sample).sum()),
          'specials', len(base.special_tokens), 'phrase rules', len(tok.codec.table), flush=True)

    def arm(mode):
        (start, end), result = measure(mode, toks, sample, decoder, tok, native)
        return end - start, result

    _, reference = arm('A')
    assert arm('B')[1] == reference
    ratios = []
    for order in ('AB', 'BA', 'AB', 'BA'):
        clocks = {}
        for mode in order:
            clocks[mode], result = arm(mode)
            assert result == reference, 'packed IDs or row lengths differ'
        ratios.append(clocks['B'] / clocks['A'])
        print(order, 'list/native seconds:', clocks['A'], clocks['B'], 'ratio:', ratios[-1], flush=True)
    print('packed IDs:', len(reference[0]) // 2, 'identical lengths:', len(sample),
          'median paired ratio:', statistics.median(ratios))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data_root', type=Path)
    main(parser.parse_args().data_root)
