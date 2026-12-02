"""Time the unmodified strict TRAIN freeze, without tokenizer fitting, training or evaluation."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import resource
import sys
import time

os.environ['CUDA_VISIBLE_DEVICES'] = ''
for k in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'RAYON_NUM_THREADS'):
    os.environ[k] = '1'
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'inkling2-unloop24-xsa-mhar-60m/recipe'))
import primary_split as P
import train as T


def probe():
    train = Path('/data/train')
    toks, offs = T.load_source_tokens(str(train))
    decoder = T.SourceDecoder('/data/tokenizer/tokenizer.json')
    n = 0
    decode = decoder._packed.text
    start = time.perf_counter(); cpu = time.process_time()
    def counted(*args, **kwargs):
        nonlocal n
        text = decode(*args, **kwargs); n += 1
        if n == 128 or n % 4096 == 0:
            print(f'progress: {n} decoded; {time.perf_counter()-start:.2f} wall seconds', file=sys.stderr, flush=True)
        return text
    decoder._packed.text = counted
    result = dict(source_docs=len(offs), source_tokens=len(toks), seed=0, target_docs=48)
    try:
        split = P.freeze(train, toks, offs, decoder, 0, 48)
        counts = Counter(split.repos)
        result.update(ok=True, fit_docs=len(split.fit), held_repos=len(split.held_repos),
                      held_docs=sum(counts[r] for r in split.held_repos))
    except ValueError as exc:
        result.update(ok=False, error=str(exc))
    return dict(result, decoded_rows=n, process_seconds=time.process_time()-cpu,
                wall_seconds=time.perf_counter()-start, peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('result', type=Path)
    dest = ap.parse_args().result
    if dest.exists(): raise SystemExit('result already exists')
    result = probe()
    with dest.open('x') as f: json.dump(result, f, indent=2); f.write('\n')
    print(json.dumps(result), flush=True); sys.exit(0 if result['ok'] else 1)
