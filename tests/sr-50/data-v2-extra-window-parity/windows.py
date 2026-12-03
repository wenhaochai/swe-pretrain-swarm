"""CPU-only finite native producer replay. Run: timeout 300s python -I windows.py PANEL_TOKENIZER OUTPUT_JSON"""
import copy
import hashlib
import itertools
import json
import os
import sys
import time
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

os.environ['CUDA_VISIBLE_DEVICES'] = ''
import numpy as np

REF = Path('/opt/start/data_ref')
TOKENIZER, OUTPUT = map(Path, sys.argv[1:])
PINS = {'extra_stream.py': 'afb09f76f98c7180cd93f31963a2f42610c2d694675984039b1e492ca67ce6b0',
        'train.py': '468cad8f85f04e5fd7aa5982c8df2695d2ca933d5b627c564c69afe6383a7b95',
        'model.py': '45ddb48bb88df1936218d9837157cab838a7b3ec556167609c84c1a614cb10fd'}
for file, digest in PINS.items():
    assert hashlib.sha256((REF / file).read_bytes()).hexdigest() == digest
tok_sha = hashlib.sha256(TOKENIZER.read_bytes()).hexdigest()
assert tok_sha == '2aa59302a5ab2fb5a7c16fc770bbbdb09d28efb989302838a7c7d1aad1abf937'
sys.path.insert(0, str(REF))
import extra_stream as es
import train as tr

START = time.monotonic()
WORLD, PREFIX = 8, 64
RANKS = (1, 6)
LENGTHS = (1024, 16384, 32768)
TRAIN = '/data/train'
open_native = es._open_gz_lines
tok = tr.M.CopyTikTok.load(str(TOKENIZER))
tag = tr.ToolArgsTokenTagger(tok)
assert tag.enabled
info = es.auto_discover_subsets(TRAIN)
assert info['weights']
# Cover opposite ends of the (stride, stub, subset) ordering, if distinct.
subsets = sorted(info['paths'], key=lambda s: (s in info['lang_sorted'], s in info['strip_stub'], s))
panel = list(dict.fromkeys([subsets[0], subsets[-1]]))
result = dict(pins=PINS, tokenizer_sha256=tok_sha, world=WORLD, prefix_lines=PREFIX, ranks=RANKS,
              lengths=LENGTHS, discovered=info['weights'], panel=panel, cases=[], status='partial')


def checkpoint():
    result['elapsed_after_imports_s'] = round(time.monotonic() - START, 3)
    temp = OUTPUT.with_suffix('.tmp')
    temp.write_text(json.dumps(result, indent=2) + '\n')
    temp.replace(OUTPUT)


def split(path, stride):
    # One scan of the bounded prefix yields the ordered lists indexed by pass and rank.
    buckets = [[[] for _ in range(WORLD)] for _ in range(stride)]
    with closing(open_native(path)) as lines:
        for i, raw in enumerate(itertools.islice(lines, PREFIX)):
            p, r = divmod(i % (WORLD * stride), WORLD)
            buckets[p][r].append(raw)
    assert sum(len(rank) for by_pass in buckets for rank in by_pass) == PREFIX
    return buckets


def arm(sub, stride, rank, T, routed):
    one = dict(info, weights=[(sub, 1)])
    producer = es.ExtraWindowStream(TRAIN, tok, tag, discovered_info=one, rank=rank, world=WORLD,
                                    target_T=T, n_workers=1, lang_sorted_stride=2)
    reader = producer
    if routed is not None:
        # Only the iterator gets identity routing. The actual producer retains its real rank
        # for crop phase and its native doc_seq, schedule, encoder, tagger, packer and queue.
        reader = copy.copy(producer)
        reader.rank, reader.world, reader._lang_sorted_subs = 0, 1, set()
        producer._iter_subset_docs = reader._iter_subset_docs
    opens = 0
    exhausted = False

    def source(path):
        nonlocal opens, exhausted
        assert path == info['paths'][sub]
        if opens == stride:
            exhausted = True
            producer._stop_evt.set()  # normal native EOF would otherwise repeat forever
            return
        p = opens
        opens += 1
        if routed is None:
            with closing(open_native(path)) as lines:
                yield from itertools.islice(lines, PREFIX)
        else:
            yield from routed[p][rank]

    records = []
    deadline = time.monotonic() + 55
    with patch.object(es, '_open_gz_lines', source):
        try:
            assert producer.start() and len(producer._threads) == 1
            worker, = producer._threads
            while True:
                assert time.monotonic() < deadline, 'worker/drain timed out'
                # Check liveness before the pop so the last append cannot race the exit test.
                alive = worker.is_alive()
                win = producer.try_pop_window(T)
                if win is None:
                    if not alive:
                        break
                    time.sleep(0.002)
                    continue
                ids, cats, elig = win
                assert all(a.shape == (T,) for a in win)
                assert (ids.dtype, cats.dtype, elig.dtype) == (np.int64, np.uint8, np.bool_)
                digests = tuple(hashlib.sha256(a.tobytes()).digest() for a in win)
                records.append((digests, int(elig.sum()), int((cats != 0).sum()), bool(elig[0]), bool(elig[-1])))
        finally:
            producer.stop()
    assert exhausted and opens == stride and not worker.is_alive()
    assert reader.docs_read == PREFIX // WORLD
    assert len(records) == producer.wins_produced == producer.wins_popped
    return records, [reader.docs_read, reader.docs_kept]


checkpoint()
for sub in panel:
    stride = 2 if sub in info['lang_sorted'] else 1
    routed = split(info['paths'][sub], stride)
    for T in LENGTHS:
        for rank in RANKS:
            native, na = arm(sub, stride, rank, T, None)
            lists, la = arm(sub, stride, rank, T, routed)
            def hashes(rows):
                return {label: hashlib.sha256(b''.join(rec[0][i] for rec in rows)).hexdigest()
                        for i, label in enumerate(('ids', 'categories', 'eligibility'))}
            passed = (native == lists and na == la)
            result['cases'].append(dict(subset=sub, stride=stride, strip_stub=sub in info['strip_stub'], rank=rank,
                T=T, native_read_kept=na, routed_read_kept=la, windows=len(native),
                warm_prefix_windows=sum(not r[3] for r in native), padded_tail_windows=sum(not r[4] for r in native),
                eligible_slots=sum(r[1] for r in native), nonzero_categories=sum(r[2] for r in native),
                native_sha256=hashes(native), routed_sha256=hashes(lists), per_window_match=passed))
            checkpoint()
            assert passed, 'window or filter mismatch'
for T in LENGTHS:
    assert sum(c['windows'] for c in result['cases'] if c['T'] == T) > 0
result['status'] = 'complete'
checkpoint()
