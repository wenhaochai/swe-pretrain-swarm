"""Validate the completed U0–U7 pair; report and freeze the U8 decision (no training)."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

os.environ['OPENBLAS_NUM_THREADS'] = os.environ['OMP_NUM_THREADS'] = '1'
import numpy as np

HERE = Path(__file__).resolve().parent
ARMS = ['U0_ctrl', 'U1_xsa_all', 'U2_xsa_full', 'U3_mhar_g4', 'U4_mhar_g8',
        'U5_canon_emb', 'U6_canon_write', 'U7_head_marg']
BATCH = ['f1d5180ec3fc14be079d47535a3e09177bfc59e3efce85ae6d4edd62914019b0',
         '74398c659244efdcf6284e9360847241b53549ea784f1a9b9172bf96973c161a']
PANEL = 'aa7c4cb94e186ad412da7df423f50ef55c1555bb07dd5746444707316f54ff7e'
EVAL = 'b4cf42fb247487eb99255e235af53252d3fa9f7e7c9bba270582ed7ceff58f36'
MARG = dict(targets=5240976, count_sha256='4110508ea93651d2cd5119486b123cc3fb7100edf46920127c258d0f38c692e9',
            mass_per_token=8., observed_ids=36065)
CONFIG_SHA = 'ac79092d94f3ac660686e9571ba6ca0e5879e8159cf388a59cc849e2bc4b83af'


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def publish(path, result):
    """Atomically publish complete JSON, never clobber an existing result."""
    with NamedTemporaryFile('w', dir=path.parent, delete=False) as f:
        try:
            json.dump(result, f, indent=2, allow_nan=False); f.write('\n'); f.close()
            os.link(f.name, path)
        finally:
            Path(f.name).unlink()


def load_pair(folder):
    check(sha((folder / 'panel.json').read_bytes()) == PANEL == sha((HERE / 'panel.json').read_bytes()), 'unexpected panel manifest')
    seeds, rows, hashes = [], [], []
    for seed in (0, 1):
        raw = (folder / f'{seed}.json').read_bytes(); s = json.loads(raw)
        check((s['seed'], s['order'], s['steps']) == (seed, ARMS, 128), 'wrong seed, arm order or budget')
        check(sha(json.dumps(s['config'], sort_keys=True).encode()) == CONFIG_SHA, 'wrong model config')
        check((s['panel_sha256'], s['eval_sha256'], s['args_marginal']) == (PANEL, EVAL, MARG), 'panel, eval or prior mismatch')
        check(re.fullmatch('[0-9a-f]{64}', s['baseline_counts_sha256']), 'missing baseline prior digest')
        check(set(s['fit']) == set(ARMS) and all(st['batch_sha256'] == BATCH[seed] for st in s['fit'].values()), 'unpaired training batches')
        p = np.asarray(s['per_repo_bytes_bits'], dtype=np.float64)
        check(p.shape == (48, 9) and np.isfinite(p).all() and (p >= 0).all(), 'invalid 48-repo scores')
        b = p[:, 0]
        check(np.equal(b, np.floor(b)).all() and b.sum() > 0 and not p[b == 0, 1:].any(), 'invalid argument bytes or empty-repo bits')
        for k in ('init_head_fro', 'init_o0_fro', 'init_d0_fro'):
            norms = [s['fit'][a][k] for a in ARMS]
            check(np.isfinite(norms).all() and norms[0] > 0 and len(set(norms)) == 1, f'unpaired init: {k}')
        vals = p.sum(0)[1:] / b.sum()
        check(np.shape(s['bpb']) == (8,) and np.array_equal(vals, s['bpb']), 'BPBs do not reproduce from repo rows')
        seeds.append(s); rows.append(p); hashes.append(sha(raw))
    check(np.array_equal(rows[0][:, 0], rows[1][:, 0]), 'ordered repo byte denominators differ')
    return seeds, np.stack(rows), hashes


def paired(rows, arms, pairs):
    b = rows[0, :, 0]; bits = rows[:, :, 1:]; vals = bits.sum(1) / b.sum()
    indices = np.random.Generator(np.random.PCG64(52)).integers(48, size=(10000, 48))
    den = b[indices].sum(1); valid = den > 0  # keep all repos; omit only undefined (zero-byte) draws
    boot = bits.mean(0)[indices[valid]].sum(1) / den[valid, None]
    contrasts = []
    for arm, ref in pairs:
        a, r = arms.index(arm), arms.index(ref); d = vals[:, a] - vals[:, r]
        contrasts.append(dict(arm=arm, reference=ref, by_seed=d.tolist(), mean_delta=float(d.mean()),
                              wins_by_seed=(bits[:, :, a] < bits[:, :, r]).sum(1).tolist(),
                              strict_seed_wins=int((d < 0).sum()),
                              ci95=np.quantile(boot[:, a]-boot[:, r], [.025, .975], method='linear').tolist()))
    return dict(repositories=48, seeds=[0, 1], panel_bytes=int(b.sum()), zero_byte_repos=int((b == 0).sum()),
                bootstrap=dict(unit='repo', rng='PCG64', seed=52, draws=10000, valid_draws=int(valid.sum())),
                bpb={a: dict(by_seed=v.tolist(), mean=float(v.mean())) for a, v in zip(arms, vals.T)}, contrasts=contrasts)


def decision(report):
    wins = [c['arm'] for c in report['contrasts'] if c['strict_seed_wins'] == 2]
    selected = set(wins)
    for family in (ARMS[1:3], ARMS[3:5]):
        eligible = selected.intersection(family)
        if eligible:
            best = min(eligible, key=lambda a: (report['bpb'][a]['mean'], ARMS.index(a)))
            selected -= eligible - {best}
    factors = [a for a in ARMS if a in selected]
    return dict(strict_winners=wins, factors=factors, action='train_U8' if len(factors) > 1 else 'reuse',
                reuse_arm=None if len(factors) > 1 else next(iter(factors), ARMS[0]))


def summarize(seeds, rows, hashes):
    result = paired(rows, ARMS, [(a, ARMS[0]) for a in ARMS[1:]])
    result.update(seed_file_sha256=hashes, panel_sha256=PANEL, eval_sha256=EVAL, args_marginal=MARG,
                  batch_sha256=BATCH, baseline_counts_sha256=[s['baseline_counts_sha256'] for s in seeds],
                  decision=decision(result))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('original', type=Path); parser.add_argument('output', type=Path)
    args = parser.parse_args()
    publish(args.output, summarize(*load_pair(args.original)))
