"""Compare the unmodified fitted tokenizer with Rust parallelism disabled/enabled."""
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent


def fit():
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:6])
    sys.path[:0] = [str(HERE.parent/'full-role-setup/recipe'), '/task']
    import train

    data = Path('/data')
    toks, offs = train.load_source_tokens(data/'train')
    dec = train.SourceDecoder(data/'tokenizer/tokenizer.json')
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp)/'custom_tok.json'
        start = time.perf_counter(); cpu = time.process_time()
        codec = train.fit_copy_tokenizer(toks, offs, dec, 32768, 2800, 0,
                                         slice_toks=4096, max_mb=48, tc_frac=.10)
        codec.save(str(dest))
        wall = time.perf_counter() - start; cpu = time.process_time() - cpu
        assert codec.vocab_size == 32768
        print('ROW ' + json.dumps(dict(wall=wall, cpu=cpu, affinity=len(os.sched_getaffinity(0)),
                                       sha=hashlib.sha256(dest.read_bytes()).hexdigest())), flush=True)


def pairs():
    ref = None; walls = [[], []]; cpus = [[], []]
    for pair in range(4):
        for arm in (pair % 2, 1 - pair % 2):
            env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', RAYON_NUM_THREADS='2',
                       TOKENIZERS_PARALLELISM=('false', 'true')[arm])
            log = subprocess.check_output([sys.executable, '-I', __file__, 'fit'], env=env, text=True)
            row = json.loads(next(s[4:] for s in log.splitlines() if s.startswith('ROW ')))
            print('pair', pair, 'arm', arm, row, flush=True)
            if ref is None: ref = row['sha']
            assert row['sha'] == ref, 'fitted tokenizer mismatch'
            walls[arm].append(row['wall']); cpus[arm].append(row['cpu'])
    ratios = [a/b for a, b in zip(*walls)]
    print('exact; wall medians', list(map(statistics.median, walls)), 'CPU medians',
          list(map(statistics.median, cpus)), 'median paired ratio', statistics.median(ratios),
          'wins', sum(r > 1 for r in ratios), flush=True)


if __name__ == '__main__':
    fit() if sys.argv[1:] == ['fit'] else pairs()
