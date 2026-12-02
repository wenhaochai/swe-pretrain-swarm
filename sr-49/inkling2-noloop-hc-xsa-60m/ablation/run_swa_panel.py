#!/usr/bin/env python3
"""Run with python -IB run_swa_panel.py. Writes only the completed aggregate JSON."""
import ast
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from statistics import fmean

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.update(CUDA_VISIBLE_DEVICES='', RAYON_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false')
import verify_stage7_balanced as harness

stage = harness.stage
torch = stage.torch
PLAN = json.loads((HERE / 'swa_panel_plan.json').read_text())
CONTRASTS = [('plain_swa', 'raw_final'), ('norm_swa', 'raw_final'), ('norm_swa', 'plain_swa')]


def norm_helper():
    # Load exactly the pure helper from our tracked recipe, not its GPU runtime.
    path = HERE.parent / 'recipe/train.py'
    fn, = [n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef)
           and n.name == '_build_norm_swa_state_dict']
    ns = {'torch': torch}
    exec(compile(ast.Module([fn], []), str(path), 'exec'), ns)
    return ns[fn.name]


def run(seed):
    t0 = time.monotonic()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    repos = stage.load_repo_grouped_sessions(max_repos=96, max_per_repo=3)
    ds, panel, _, coverage = harness.dataset_and_panel(repos, seed)
    frozen = json.loads((HERE / 'stage7_balanced_coverage.json').read_text())['coverage']
    if coverage != next(r for r in frozen if r['seed'] == seed):
        raise ValueError(f'Panel manifest mismatch for {seed}')
    print(f'Seed {seed}: verified panel, starting U0 training', flush=True)
    del repos
    model = None
    total = {}
    captured = []
    count = 0

    @torch.no_grad()
    def snapshot(step, m):
        nonlocal model, count
        count += 1
        assert count == step
        if step in PLAN['snapshot_steps_after_update']:
            for k, v in m.state_dict().items():
                assert v.device.type == 'cpu'
                if k not in total:
                    total[k] = v.float().clone()
                else:
                    total[k].add_(v.float())
            captured.append(step)
        if step == PLAN['updates']:
            model = m

    arm = PLAN['arm']
    row = stage.run_stage7_worker((arm, harness.ARMS[arm], ds), after_update=snapshot)
    assert count == PLAN['updates'] and captured == PLAN['snapshot_steps_after_update']
    screen = json.loads((HERE / 'results_stage7_noloop_hc_xsa_4seed.json').read_text())
    ref, = [r for r in screen['runs'] if (r['seed'], r['arm']) == (seed, arm)]
    for key in ('step0_loss', 'seen_bpb', 'unseen_bpb'):
        if not math.isclose(row[key], ref[key], abs_tol=1e-6, rel_tol=0):
            raise ValueError(f'Raw replay mismatch {seed} {key}: {row[key]} vs {ref[key]}')
    assert row['phys_params'] == ref['phys_params'] and row['stateless_diff'] == row['causal_diff'] == 0
    raw = {k: v.clone() for k, v in model.state_dict().items()}
    avg = {k: v / len(captured) for k, v in total.items()}
    states = dict(raw_final=raw, plain_swa=avg, norm_swa=norm_helper()(avg, raw))
    weights = [sum(w[2] for w in wins) for wins in panel.values()]
    scores = {}
    for name in PLAN['states']:
        model.load_state_dict(states[name], strict=True)
        vals = [stage.eval_tool_args_bpb(model, wins, ds['bos_id'], ds['eos_id']) for wins in panel.values()]
        assert all(map(math.isfinite, vals))
        scores[name] = dict(equal_repo=fmean(vals), pooled=math.fsum(x*w for x,w in zip(vals,weights))/sum(weights))
    deltas = {f'{a}_minus_{b}': {k: scores[a][k]-scores[b][k] for k in scores[a]} for a,b in CONTRASTS}
    result = dict(seed=seed, coverage=coverage, post_update_captures=captured, updates=count,
                  raw_replay=row, proxy_bpb=scores, paired_deltas=deltas, elapsed_s=time.monotonic()-t0)
    print(f'Seed {seed}: completed in {result["elapsed_s"]:.1f}s', flush=True)
    return result


def main():
    path = HERE / 'swa_panel_results.json'
    if path.exists():
        raise FileExistsError(path)
    t0 = time.monotonic()
    # Recycle each process after its seed to bound memory and initialize torch once.
    with mp.get_context('spawn').Pool(2, maxtasksperchild=1) as pool:
        rows = pool.map(run, PLAN['seeds'], chunksize=1)
    keys = ('equal_repo', 'pooled')
    scores = {s: {k: fmean(r['proxy_bpb'][s][k] for r in rows) for k in keys} for s in PLAN['states']}
    pairs = {p: {k: dict(mean=fmean(r['paired_deltas'][p][k] for r in rows),
                          improving_seeds=sum(r['paired_deltas'][p][k] < 0 for r in rows)) for k in keys}
             for p in rows[0]['paired_deltas']}
    out = dict(metric='train-only repo-disjoint supplemental tool_args proxy BPB; lower is better',
               seed_mean_bpb=scores, seed_paired_deltas=pairs, runs=rows, wall_s=time.monotonic()-t0,
               workers=2, torch_version=str(torch.__version__))
    with path.open('x') as f:
        print(json.dumps(out, indent=2, allow_nan=False), file=f)


if __name__ == '__main__':
    main()
