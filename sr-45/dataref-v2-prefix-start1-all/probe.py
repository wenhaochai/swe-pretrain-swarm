"""Train start=1 all-category prefix supervision on v2; compare to frozen native, late-half args, and start=1 args."""
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np

here = Path(__file__).resolve().parent
old_pair, old_s1, out, fit, scorer = map(Path, sys.argv[1:6]); seed = int(sys.argv[6]); out.mkdir(exist_ok=False)

def run(script, *args, **kw):
    subprocess.run([sys.executable, '-IBu', str(script), *map(str, args)], check=True, **kw)

os.environ.update(OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', RAYON_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='', NANOTB_TRAIN_SECONDS='8400')
src = out / 'src'
run(here.parent / 'dataref-v2-prefix-15m/build.py', '/opt/start/data_ref', src, 'partial')
f = src / 'train.py'
s1_traced = (old_s1 / 'src/train.py').read_text()
plain = f.read_text()
a = s1_traced.index('                if step_idx > 0:\n                    assert ids.device.type')
b = s1_traced.index('t_frac_cur])\n', a) + len('t_frac_cur])\n')
assert (s1_traced[:a] + s1_traced[b:]).replace('                start = 1\n', '                start = (sf + 1) // 2\n', 1) == plain
old_block = '''                args_mask = (tags == 6) | (tags == 7)
                elig_tgt[region] = args_mask
                np.copyto(cats[region], tags, where=args_mask)'''
new_block = '''                elig_tgt[region] = True
                cats[region] = tags'''
assert s1_traced.count(old_block) == 1
f.write_text(s1_traced.replace(old_block, new_block))

new = out / 'all_from1'
s1_args = old_s1 / 'early'
late = old_pair / 'partial'
native = old_pair / 'control'
with (out / 'train.log').open('x') as log:
    run(f, '--data', fit, '--out', new, '--seed', seed, *'--max_steps 32 --seq_len 256 --batch 2 --hidden 112 --mlp_dim 336 --heads 4 --kv_heads 2 --head_dim 32 --d_rel 8 --rel_extent 32 --sliding_window 32 --target_vocab 2048 --tok_fit_docs 24 --tok_fit_max_mb 1 --holdout_docs 4 --compile 0 --log_every 4'.split(), stdout=log, stderr=subprocess.STDOUT)

configs = [json.loads((p / 'config.json').read_text()) for p in (s1_args, new)]
assert configs[0]['model'] == configs[1]['model']
assert (s1_args / 'custom_tok.json').read_bytes() == (new / 'custom_tok.json').read_bytes()
for key in ('selection', 'probe_counts', 'conj_stats'):
    assert configs[0]['train_summary'][key] == configs[1]['train_summary'][key]
for c in configs:
    m, = c['train_summary']['members']
    assert (m['steps'], m['total_tokens']) == (32, 16384)
    assert [(s['T'], s['B'], s['steps']) for s in m['stages']] == [(256, 2, 32)]

counts = np.zeros(9, dtype=int); affected = 0
for i in range(1, 33):
    name = f'batch-{i:03d}.npz'
    with np.load(s1_args / name) as x, np.load(new / name) as y:
        assert x['digest'].item() == y['digest'].item() and np.array_equal(x['sched'], y['sched'])
        xv, yv = x['valid'].astype(bool), y['valid'].astype(bool)
        add = yv & ~xv
        assert not (xv & ~yv).any() and np.array_equal(x['cat'][xv], y['cat'][xv])
        counts += np.bincount(y['cat'][add], minlength=9)
        affected += int(add.any())
assert counts[6:8].sum() == 0 and counts.sum() > 0
(out / 'exposure.json').write_text(json.dumps(dict(added_nonargument_labels=int(counts.sum()), by_category=counts.tolist(), affected_updates=affected)) + '\n')
print('Added non-argument counts vs start=1 args-only:', counts.tolist(), 'sum=', int(counts.sum()), 'updates=', affected)

for panel in ('original', 'transfer'):
    ref = json.loads((old_s1 / (panel + '.json')).read_text())
    skip = ['--skip-middle-sha256', ref['skipped_panel_sha256']] if panel == 'transfer' else []
    dest = out / (panel + '.json')
    run(scorer, '--fit', fit, '--code', src, '--out', dest, '--fresh-middle', *skip, new, s1_args, late, native)
    result = json.loads(dest.read_text())
    assert result['arms'] == list(map(str, (new, s1_args, late, native)))
    assert [result['bpb'][1], result['bpb'][3], result['bpb'][2]] == ref['bpb']
    for k in ('arg_bytes', 'repos', 'panel_sha256') + (('skipped_panel_sha256', 'skipped_repos') if skip else ()):
        assert result[k] == ref[k]
print('All three frozen v2 comparators reproduced on both panels, seed', seed)
