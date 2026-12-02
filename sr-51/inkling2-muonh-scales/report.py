"""Summarize two completed reproduce.py outputs; never import or run training."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


BASE, KEY, OUT, DOWN, BAL, EMB, CONV, COMBO = ARMS = (
    'base_asym23_indep', 'k_rms_norm', 'o_proj_2x', 'down_proj_half',
    'sublayer_bal_2x_half', 'free_embed_xD', 'sconv_unit_gain', 'combo_krn_bal_free',
)
PAIRS = [(name, BASE) for name in ARMS[1:]] + [(COMBO, KEY), (COMBO, BAL), (KEY, CONV)]
BATCH_SHA = ('f1d5180ec3fc14be079d47535a3e09177bfc59e3efce85ae6d4edd62914019b0',
             '74398c659244efdcf6284e9360847241b53549ea784f1a9b9172bf96973c161a')
DRAWS, RNG_SEED = 10000, 52


def summarize(paths):
    rows, hashes, configs = [], [], []
    for seed, path in enumerate(paths):
        raw = path.read_bytes()
        s = json.loads(raw)
        if (s['seed'], s['steps'], s['input_positions'], tuple(s['order'])) != (seed, 128, 16384, ARMS):
            raise ValueError(f'{path}: wrong seed, training budget, or arm order')
        if any(s['fit'][a]['batch_sha256'] != BATCH_SHA[seed] for a in ARMS):
            raise ValueError(f'{path}: batch hash mismatch')
        p = np.array(s['per_repo_bytes_bits'], dtype=np.float64)
        if p.shape != (24, 9) or not np.isfinite(p).all() or (p <= 0).any():
            raise ValueError(f'{path}: invalid per-repo byte/bit rows')
        if len(set(p[:, 0])) != 24 or not np.array_equal(p[:, 0], p[:, 0].astype(int)):
            raise ValueError(f'{path}: panel byte counts must be distinct positive integers')
        if not np.allclose(p[:, 1:].sum(0) / p[:, 0].sum(), s['bpb'], rtol=0, atol=1e-12):
            raise ValueError(f'{path}: BPBs disagree with repo rows')
        rows.append(p)
        hashes.append(hashlib.sha256(raw).hexdigest())
        configs.append((s['config'], s['arms'], s['param_counts']))
    if configs[0] != configs[1] or not np.array_equal(rows[0][:, 0], rows[1][:, 0]):
        raise ValueError('seed configurations or ordered panel byte counts differ')

    # Both seeds use the same 24 repositories in eval_ids.npy order. Collapse
    # the seed axis first so each replicate samples entire paired repo clusters.
    bytes_ = rows[0][:, 0]
    bits = np.stack(rows)[:, :, 1:]
    bpb = bits.sum(axis=1) / bytes_.sum()
    idx = np.random.Generator(np.random.PCG64(RNG_SEED)).integers(24, size=(DRAWS, 24))
    boot = bits.mean(axis=0)[idx].sum(axis=1) / bytes_[idx].sum(axis=1)[:, None]
    contrasts = []
    for arm, ref in PAIRS:
        a, b = ARMS.index(arm), ARMS.index(ref)
        delta = bpb[:, a] - bpb[:, b]
        contrasts.append(dict(arm=arm, reference=ref, seed_delta=delta.tolist(),
                              mean_delta=float(delta.mean()), repo_wins_by_seed=(bits[:, :, a] < bits[:, :, b]).sum(1).tolist(),
                              ci95=np.quantile(boot[:, a] - boot[:, b], [.025, .975], method='linear').tolist()))
    return dict(seeds=[0, 1], seed_file_sha256=hashes, repositories=24, panel_bytes=int(bytes_.sum()),
                bootstrap=dict(unit='repository', draws=DRAWS, rng='PCG64', seed=RNG_SEED, interval='percentile'),
                bpb={a: dict(by_seed=v.tolist(), mean=float(v.mean())) for a, v in zip(ARMS, bpb.T)},
                contrasts=contrasts)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('seed0', type=Path)
    parser.add_argument('seed1', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    try:
        if args.output.resolve() in (args.seed0.resolve(), args.seed1.resolve()):
            raise ValueError('output would overwrite an input')
        result = summarize([args.seed0, args.seed1])
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    except (ValueError, KeyError, OSError) as e:
        parser.exit(1, f'No report generated: {e}\n')
