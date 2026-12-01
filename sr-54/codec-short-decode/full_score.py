"""Compare complete CPU scoring workers on two whole train sessions."""
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time


def score(recipe, checkpoint, result):
    sys.path.insert(0, '/task')
    import torch
    from nanotb.score import worker, aggregate

    torch.set_num_threads(1)
    start = time.perf_counter()
    part = worker(str(recipe), str(checkpoint), '/data/train/sessions.jsonl.gz',
                  0, 1, None, limit=2, device=torch.device('cpu'),
                  causal=True, stateless=True, max_window=256)
    totals = aggregate([part], 0, part['seconds'])
    seconds = time.perf_counter() - start
    assert totals['roundtrip_check'] and totals['offsets_check']
    assert totals['causal_check'] and totals['stateless_check'] and not part['stateless'].get('skipped')
    assert totals['sessions'] == 2 and totals['bytes_tool_args'] > 0
    # Causal probe seeds are drawn independently by the judge, not by the recipe.
    for key in ('seconds', 'worker_seconds', 'causal'):
        totals.pop(key)
    result.write_text(json.dumps(dict(seconds=seconds, totals=totals, sessions=part['per_session'])))


def compare(parent, checkpoint, out):
    out.mkdir(exist_ok=False)
    recipes = (parent, Path(__file__).resolve().parent / 'recipe')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    times = [[], []]
    expected = None
    for k in range(4):
        for arm in (k % 2, 1 - k % 2):
            result = out / f'{k}-{arm}.json'
            subprocess.run([sys.executable, '-I', __file__, 'one', recipes[arm], checkpoint, result],
                           env=env, check=True)
            row = json.loads(result.read_text())
            times[arm].append(row.pop('seconds'))
            if expected is None:
                expected = row
            assert row == expected
            print(k, arm, times[arm][-1], flush=True)
    t = expected['totals']
    print('tokens, arg bytes, arg bits', t['tokens'], t['bytes_tool_args'], t['bits_tool_args'])
    ratios = [a/b for a,b in zip(*times)]
    print('median seconds', *map(statistics.median, times), 'paired ratios', ratios,
          'median paired ratio', statistics.median(ratios))


if __name__ == '__main__':
    fn = score if sys.argv[1] == 'one' else compare
    fn(*map(Path, sys.argv[2:]))
