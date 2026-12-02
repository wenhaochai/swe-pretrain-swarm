"""Bounded retained/released fit comparison; launch with python3 -IB bench.py."""
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
RECIPE = HERE.parent / 'system-role-worker/recipe'
BASE = '985e99e5'


def worker(recipe, arm, pair):
    sys.path[:0] = [str(recipe), str(RECIPE), '/task']
    import train
    import numpy as np
    import tokenizers

    assert Path(train.__file__).resolve() == recipe / 'train.py'
    toks, offs = train.load_source_tokens('/data/train')
    decoder = train.SourceDecoder('/data/tokenizer/tokenizer.json')
    hold = set(map(int,np.random.default_rng((0,9911)).choice(len(offs),size=min(128,len(offs)//8),replace=False)))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'fit.json'
        wall = time.perf_counter(); cpu = time.process_time()
        codec = train.fit_copy_tokenizer(toks, offs, decoder, 32768, 2800, 0,
                                         exclude_src_set=hold, slice_toks=4096, max_mb=48, tc_frac=.10)
        wall = time.perf_counter() - wall; cpu = time.process_time() - cpu
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        codec.save(str(path))
        if codec.vocab_size != 32768 or not codec.system_bodies:
            raise ValueError('incomplete vocabulary')
        print('ROW', json.dumps(dict(pair=pair, arm=arm, fit_wall_s=wall, fit_cpu_s=cpu,
                peak_rss_kib=rss, tokenizer_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                affinity=sorted(os.sched_getaffinity(0)), python=sys.version.split()[0],
                tokenizers=tokenizers.__version__)), flush=True)


def pairs():
    if sys.platform != 'linux':
        raise RuntimeError('ru_maxrss units here require Linux')
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:6])
    env = dict(os.environ, TOKENIZERS_PARALLELISM='false', RAYON_NUM_THREADS='2',
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    with tempfile.TemporaryDirectory() as tmp:
        # All sibling modules are unchanged from BASE ; only train.py differs.
        base = Path(tmp)
        (base / 'train.py').write_bytes(subprocess.check_output([
            'git', '-C', str(HERE), 'show', BASE + ':sr-54/system-role-worker/recipe/train.py']))
        digest = None
        for pair, order in enumerate((('retain','release'), ('release','retain')), 1):
            for arm in order:
                recipe = base if arm == 'retain' else RECIPE
                output = subprocess.check_output([sys.executable, '-IB', __file__, str(recipe), arm,
                                                  str(pair)], text=True, env=env, timeout=900)
                row, = [json.loads(s[4:]) for s in output.splitlines() if s.startswith('ROW ')]
                print(json.dumps(row), flush=True)
                digest = digest or row['tokenizer_sha256']
                if digest != row['tokenizer_sha256']:
                    raise ValueError('serialized tokenizer mismatch')


if __name__ == '__main__':
    if len(sys.argv) == 1:
        pairs()
    else:
        worker(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
