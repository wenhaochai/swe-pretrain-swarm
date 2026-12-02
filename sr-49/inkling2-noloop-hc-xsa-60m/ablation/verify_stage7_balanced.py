#!/usr/bin/env python3
"""Train-only, serial Stage-7 post-screen replay, no checkpoint or corpus writes.

    python -IB verify_stage7_balanced.py --coverage
    python -IB verify_stage7_balanced.py --screen results_stage7_noloop_hc_xsa_4seed.json

Optional --output NAME.json writes aggregate metrics (exclusive create, beside script).
Primary metric: seed-paired difference in equal-repository mean tool_args BPB.
The held-out folds match Stage 7; within a seed the two panels share no repos.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
import run_stage7_noloop_hc_xsa_4seed as stage
import run_x0_vres_ablation as base

SEEDS = (101, 202, 303, 404)
CTRL = stage.STAGE7_ARMS[0][0]
ARMS = dict(stage.STAGE7_ARMS)
T = 128
QUOTA = 4


def dataset_and_panel(repos, seed):
    # Capture the actual tokenizer and actual ordered list passed to the screen packer.
    raw_to_repo = {id(raw): name for name, raws in repos.items() for raw in raws}
    pack = base.pack_eval_windows
    observed = []

    def capture(trajs, tok, length, max_windows):
        if max_windows == 48:
            observed.append((trajs, tok))
        return pack(trajs, tok, length, max_windows)

    with patch.object(base, 'pack_eval_windows', capture):
        ds = stage.build_seed_dataset(repos, seed, T=T)
    (unseen, tok), = observed
    by_repo = {}
    for raw in unseen:
        by_repo.setdefault(raw_to_repo[id(raw)], []).append(raw)
    assert len(by_repo) == ds['n_unseen_repos']
    original = Counter()
    offset = 0
    for r, raws in by_repo.items():
        if offset == 48:
            break
        wins = pack(raws, tok, T, 48 - offset)
        for ids, mask, n in wins:
            ref_ids, ref_mask, ref_n = ds['unseen_windows'][offset]
            assert n == ref_n and ids.equal(ref_ids) and mask.equal(ref_mask)
            offset += 1
        if wins:
            original[r] = len(wins)
    assert offset == len(ds['unseen_windows']) == 48

    panel = {}
    manifest = hashlib.sha256()
    for r, raws in by_repo.items():
        if r in original:
            continue
        # Distinct RNG from both model initialization and minibatch selection.
        key = hashlib.sha256(f'stage7-panel-v1|{seed}|{r}'.encode()).digest()
        rng = base.np.random.default_rng(int.from_bytes(key[:8], 'big'))
        queues = []
        for raw in raws:
            wins = pack([raw], tok, T, sys.maxsize)
            # Every second eligible window is >= 2 strides from its neighbor,
            # even if some intervening grid windows failed the byte threshold.
            start = int(rng.integers(2)) if len(wins) > 1 else 0
            choices = list(range(start, len(wins), 2))
            rng.shuffle(choices)
            queues.append([wins[i] for i in choices])
        rng.shuffle(queues)
        chosen = []
        while len(chosen) < QUOTA and any(queues):
            for q in queues:
                if q and len(chosen) < QUOTA:
                    chosen.append(q.pop())
        if len(chosen) != QUOTA:
            raise ValueError(f'Quota not met for {r!r}: {len(chosen)}/{QUOTA}')
        panel[r] = chosen
        manifest.update(key)
        for ids, mask, n in chosen:
            manifest.update(ids.numpy().tobytes() + mask.numpy().tobytes() + n.to_bytes(8, 'big'))
    assert set(panel).isdisjoint(original) and len(panel) + len(original) == len(by_repo)
    info = dict(seed=seed, held_out=len(by_repo), original_active=len(original),
                original_windows=offset, original_windows_by_active_repo=list(original.values()),
                original_arg_bytes=ds['unseen_bytes'], balanced_active=len(panel),
                balanced_windows=len(panel)*QUOTA, windows_per_balanced_repo=QUOTA,
                balanced_arg_bytes=sum(w[2] for ws in panel.values() for w in ws),
                within_seed_repo_overlap=0, panel_sha256=manifest.hexdigest())
    return ds, panel, original, info


def replay(ds, panel, arm, screen_row):
    scores = []
    stock_eval = stage.eval_tool_args_bpb

    def also_score(model, windows, bos, eos):
        result = stock_eval(model, windows, bos, eos)
        if windows is ds['unseen_windows']:
            for wins in panel.values():
                scores.append(stock_eval(model, wins, bos, eos))
        return result

    # No copied training code: Stage 7 constructs and trains the model itself.
    with patch.object(stage, 'eval_tool_args_bpb', also_score):
        row = stage.run_stage7_worker((arm, ARMS[arm], ds))
    for k in ('step0_loss', 'seen_bpb', 'unseen_bpb', 'stateless_diff', 'causal_diff', 'phys_params'):
        if not math.isclose(row[k], screen_row[k], abs_tol=1e-6, rel_tol=0):
            raise ValueError(f"Replay mismatch {ds['seed']} {arm} {k}: {row[k]} vs {screen_row[k]}")
    if row['causal_diff'] != 0 or row['stateless_diff'] != 0:
        raise ValueError('Nonzero causal/stateless difference')
    assert len(scores) == len(panel) and all(map(math.isfinite, scores))
    weights = [sum(w[2] for w in ws) for ws in panel.values()]
    return dict(arm=arm, seed=ds['seed'], screen_replay_ok=True,
                original_bpb=row['unseen_bpb'], macro_bpb=sum(scores)/len(scores),
                pooled_bpb=sum(s*w for s,w in zip(scores, weights))/sum(weights), repo_bpb=scores)


def screen_gate(screen):
    """Predeclared retention policy; contrasts are descriptive and do not select."""
    runs = screen['runs']
    rows = {(r['seed'], r['arm']): r for r in runs}
    if len(rows) != len(runs) or set(rows) != {(s,a) for s in SEEDS for a in ARMS}:
        raise ValueError('Require exactly one completed screen row per seed x arm (40 total)')
    if not all(math.isfinite(r['unseen_bpb']) for r in runs):
        raise ValueError('Nonfinite screen BPB')

    def contrast(coeffs):
        vals = [math.fsum(c * rows[s,a]['unseen_bpb'] for a,c in coeffs.items()) for s in SEEDS]
        return dict(per_seed=dict(zip(SEEDS,vals)), mean=math.fsum(vals)/len(vals))

    eligible = {a:contrast({a:1, CTRL:-1}) for a,kw in ARMS.items()
                if a != CTRL and kw['res_mode'] in ('attnres', 'hc_attnres')}
    winners = [a for a,v in eligible.items() if all(d < 0 for d in v['per_seed'].values())]
    winner = min(winners, key=lambda a: (eligible[a]['mean'],a)) if winners else None
    b3h1, b3h4, b1h1, b1h4 = CTRL, 'U3_mhattnres_b3', 'U3b_full_ar_b1', 'U4_mhattnres_b1'
    contrasts = {
        'heads4_minus_heads1_at_b3': {b3h4:1,b3h1:-1},
        'heads4_minus_heads1_at_b1': {b1h4:1,b1h1:-1},
        'b1_minus_b3_at_heads1': {b1h1:1,b3h1:-1},
        'b1_minus_b3_at_heads4': {b1h4:1,b3h4:-1},
        'head_effect_at_b1_minus_at_b3': {b1h4:1,b1h1:-1,b3h4:-1,b3h1:1},
    }
    return rows, dict(winner=winner, eligible_screen_deltas=eligible,
                      screen_grouped_depth_factorial={k:contrast(v) for k,v in contrasts.items()})


def save(result, name):
    if name:
        with (HERE / name).open('x') as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write('\n')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    m = p.add_mutually_exclusive_group(required=True)
    m.add_argument('--coverage', action='store_true')
    m.add_argument('--screen', type=Path, help='completed Stage-7 screen JSON')
    p.add_argument('--output', help='new .json basename inside ablation (never overwrite)')
    args = p.parse_args()
    if args.output and (Path(args.output).name != args.output or not args.output.endswith('.json') or (HERE / args.output).exists()):
        p.error('--output must be a new .json basename')
    result = dict(coverage=[], paired=[], runs=[])
    if args.screen:
        # Freeze sampling before inspecting candidate results. Fail closed if a
        # tokenizer, input corpus, held-out assignment or panel selection drifts.
        with (HERE / 'stage7_balanced_coverage.json').open() as f:
            frozen = {r['seed']: r for r in json.load(f)['coverage']}
        with args.screen.open() as f:
            screen = json.load(f)
        rows, gate = screen_gate(screen)
        winner = gate['winner']
        result['screen_gate'] = gate
        print(json.dumps(gate), flush=True)
        if winner is None:
            save(result, args.output)
            return
    stage.torch.set_num_threads(1)
    repos = stage.load_repo_grouped_sessions(max_repos=96, max_per_repo=3)
    distinct_original, distinct_balanced = set(), set()
    for seed in SEEDS:
        ds, panel, original, info = dataset_and_panel(repos, seed)
        result['coverage'].append(info)
        distinct_original.update(original)
        distinct_balanced.update(panel)
        print(json.dumps(info), flush=True)
        if args.screen:
            if frozen.get(seed) != info:
                raise ValueError(f'Panel drift vs pre-screen coverage manifest for seed {seed}')
            ctrl, arm = [replay(ds, panel, a, rows[seed,a]) for a in (CTRL, winner)]
            result['runs'].extend([ctrl, arm])
            paired = dict(seed=seed, arm=winner, macro_delta=arm['macro_bpb']-ctrl['macro_bpb'],
                          pooled_delta=arm['pooled_bpb']-ctrl['pooled_bpb'],
                          repo_wins=sum(a<c for a,c in zip(arm['repo_bpb'], ctrl['repo_bpb'])))
            result['paired'].append(paired)
            print(json.dumps(paired), flush=True)
    result['distinct_original'] = len(distinct_original)
    result['distinct_balanced'] = len(distinct_balanced)
    if result['paired']:
        for key in ('macro_delta', 'pooled_delta'):
            dscores = [r[key] for r in result['paired']]
            result[key] = dict(mean=sum(dscores)/len(dscores), seed_wins=sum(d<0 for d in dscores))
    print(json.dumps({k:v for k,v in result.items() if k not in ('coverage','runs','paired')}), flush=True)
    save(result, args.output)


if __name__ == '__main__':
    main()
