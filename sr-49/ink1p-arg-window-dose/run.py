#!/usr/bin/env python3
"""Run python -IB run.py. Exclusive-create aggregate results; never serialize states."""
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
from statistics import fmean
import sys
import time

HERE = Path(__file__).resolve().parent
ABL = HERE.parent / 'inkling2-noloop-hc-xsa-60m' / 'ablation'
sys.path.insert(0, str(ABL))
os.environ.update(CUDA_VISIBLE_DEVICES='', RAYON_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false',
                  OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
import verify_stage7_balanced as h

stage = h.stage
torch = stage.torch
load = lambda path: json.loads(path.read_text())
plan = load(HERE / 'plan.json')
seeds, doses = plan['seeds'], plan['rich_draws']
metrics = ('equal_repo', 'pooled_byte')


def run(task):
    seed, k = task
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    ds, panel, _, coverage = h.dataset_and_panel(stage.load_repo_grouped_sessions(96, 3), seed)
    expected, = (r for r in load(ABL / 'stage7_balanced_coverage.json')['coverage'] if r['seed'] == seed)
    if coverage != expected:
        raise ValueError(f'Panel mismatch {task}')
    print(f'{task} verified panel; training', flush=True)
    rich = set(ds['rich_idx'].tolist())
    unique = set()
    any_rich = arg = valid = draws = updates = 0
    model = None

    def observe(idx, ids, wt):
        nonlocal any_rich, arg, valid, draws
        batch = idx.tolist()
        assert len(batch) == 6 and all(i in rich for i in batch[:k])
        unique.update(batch)
        any_rich += sum(i in rich for i in batch[k:])
        eligible = ids[:, :-1] != ds['eos_id']
        valid += int(eligible.sum())
        arg += int(((wt[:, 1:] > 1) & eligible).sum())
        draws += len(batch)

    def after_update(step, m):
        nonlocal model, updates
        updates += 1
        assert updates == step
        if step == plan['updates']:
            model = m

    row = stage.run_stage7_worker((h.CTRL, h.ARMS[h.CTRL], ds), after_update=after_update,
                                  rich_draws=k, observe_batch=observe)
    assert updates == 110 and draws == 660
    assert row['causal_diff'] == row['stateless_diff'] == 0
    ref, = (r for r in load(ABL / 'results_stage7_noloop_hc_xsa_4seed.json')['runs']
            if (r['arm'], r['seed']) == (h.CTRL, seed))
    assert row['phys_params'] == ref['phys_params'] and next(model.parameters()).device.type == 'cpu'
    vals = [stage.eval_tool_args_bpb(model, ws, ds['bos_id'], ds['eos_id']) for ws in panel.values()]
    weights = [sum(w[2] for w in ws) for ws in panel.values()]
    assert all(map(math.isfinite, vals))
    scores = dict(equal_repo=fmean(vals), pooled_byte=math.fsum(v*b for v,b in zip(vals, weights))/sum(weights))
    replay = None
    if k == 4:
        raw, = (r['proxy_bpb']['raw_final'] for r in load(ABL / 'swa_panel_results.json')['runs'] if r['seed'] == seed)
        replay = {key: abs(row[key]-ref[key]) for key in ('step0_loss','seen_bpb','unseen_bpb')}
        replay.update(equal_repo=abs(scores['equal_repo']-raw['equal_repo']), pooled_byte=abs(scores['pooled_byte']-raw['pooled']))
        if not all(d <= 1e-6 for d in replay.values()):
            raise ValueError(f'Raw replay mismatch {seed}: {replay}')
    print(f'{task} completed', flush=True)
    return dict(seed=seed, rich_draws=k, updates=updates, panel_sha256=coverage['panel_sha256'],
                panel_repos=len(panel), panel_bytes=sum(weights), bpb=scores, raw_abs_errors=replay,
                screen={key:row[key] for key in ('step0_loss','seen_bpb','unseen_bpb','phys_params','causal_diff','stateless_diff')},
                exposure=dict(draws=draws, unique_windows=len(unique), rich_pool=len(rich), all_pool=len(ds['all_idx']),
                              all_draws=(6-k)*updates, all_draws_rich=any_rich, actual_rich_draws=k*updates+any_rich,
                              arg_targets=arg, eligible_targets=valid, arg_target_fraction=arg/valid))


def summarize(rows):
    scores = {(r['rich_draws'], r['seed']):r['bpb'] for r in rows}
    means = {k:{m:fmean(scores[k,s][m] for s in seeds) for m in metrics} for k in doses}
    pairs = {}
    for a,b in ((2,4),(6,4),(6,2)):
        by_seed = {s:{m:scores[a,s][m]-scores[b,s][m] for m in metrics} for s in seeds}
        pairs[f'{a}_minus_{b}'] = dict(by_seed=by_seed, mean={m:fmean(v[m] for v in by_seed.values()) for m in metrics})
    return dict(seed_mean_bpb=means, paired_deltas=pairs)


def main():
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    out = HERE / 'results.json'
    if out.exists():
        raise FileExistsError(out)
    start = time.monotonic()
    # Keep aggregate rows, never model state. A stopped worker pool shouldn't erase completed trials.
    progress = HERE / 'aggregate_rows'
    progress.mkdir(exist_ok=True)
    rows = []
    try:
        with mp.get_context('spawn').Pool(2, maxtasksperchild=1) as pool:
            # No treatment is submitted until every raw replay has passed.
            for group in ([4], [2,6]):
                todo = []
                for k in group:
                    for s in seeds:
                        path = progress / f'{s}-{k}.json'
                        if not path.exists():
                            todo.append((s,k))
                            continue
                        row = load(path)
                        assert (row['seed'], row['rich_draws'], row['updates']) == (s,k,110)
                        if k == 4:
                            assert row['raw_abs_errors'] and max(row['raw_abs_errors'].values()) <= 1e-6
                        rows.append(row)
                for row in pool.imap_unordered(run, todo, chunksize=1):
                    path = progress / f"{row['seed']}-{row['rich_draws']}.json"
                    tmp = path.with_suffix('.tmp')
                    tmp.write_text(json.dumps(row, allow_nan=False) + '\n')
                    tmp.replace(path)
                    rows.append(row)
        summary = summarize(rows)
        status = 'complete'
    except BaseException:
        summary = {}
        status = 'partial; no contrasts'
        raise
    finally:
        with out.open('x') as f:
            print(json.dumps(dict(status=status, workers=2, wall_s=time.monotonic()-start, torch_version=str(torch.__version__),
                                  runs=sorted(rows,key=lambda r:(r['rich_draws'],r['seed'])), **summary),indent=2,allow_nan=False),file=f)


if __name__ == '__main__':
    main()
