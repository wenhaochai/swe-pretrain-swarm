"""One local continuation: wait for original lock, validate pair, reuse or train only U8."""
import argparse
import fcntl
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from report import ARMS, BATCH, EVAL, PANEL, check, load_pair, paired, publish, sha, summarize
import numpy as np


def backend():
    root = Path('/opt/start/arch/inkling_2_mini')
    for file, digest in [('model.py', 'e16d52665fa9e535025945dcc10e82c0b7e0216d7928faf3a431b7d26682e0bf'),
                         ('train.py', 'cbc8e4986c192e4c9a7693bd9343c6040dff942ffea0bf9e0b67fc82c33693d5')]:
        check(sha((root / file).read_bytes()) == digest, f'changed upstream {file}')
    import reproduce
    reproduce.verify_composition()
    return reproduce


def run(original, fixture, panel, out, get_backend=backend):
    seeds, rows, hashes = load_pair(original)
    report = summarize(seeds, rows, hashes)
    plan = report['decision']; factors = tuple(plan['factors'])
    publish(out / 'paired-report.json', report)
    print('VALIDATED', hashes, plan, flush=True)
    if plan['action'] == 'reuse':
        bits = rows[:, :, 1 + ARMS.index(plan['reuse_arm'])]
    else:
        r = get_backend()
        check(ARMS == r.ARMS and r.INKLING_D64_CFG == seeds[0]['config'], 'runner configuration drift')
        starts, windows, panel_hash, eval_hash, args_bias, meta, src, off = r.prepare(fixture, panel, out)
        check(panel_hash == PANEL and eval_hash == EVAL and meta == seeds[0]['args_marginal'], 'U8 panel/eval/args prior drift')
        check(np.array_equal([w[0] for w in windows], rows[0, :, 0]), 'U8 repo byte/order mismatch')
        tasks = []
        for seed, s in enumerate(seeds):
            base, digest = r.baseline_prior(src, off, seed)
            check(digest == s['baseline_counts_sha256'], f'U8 seed {seed} baseline prior drift')
            tasks.append((seed, factors, starts[seed], args_bias if ARMS[7] in factors else base, windows))
        # Both seeds' inputs are checked BEFORE either fit. Serial, one CPU thread.
        bits = []
        for seed, task in enumerate(tasks):
            arm, values, stats = r._train_arm_worker(task)
            check(arm == factors and stats['batch_sha256'] == BATCH[seed], 'U8 training batch mismatch')
            for k in ('init_head_fro', 'init_o0_fro', 'init_d0_fro'):
                check(stats[k] == seeds[seed]['fit'][ARMS[0]][k], f'U8 seed {seed} init mismatch: {k}')
            v = np.asarray(values); b = rows[seed, :, 0]
            check(v.shape == (48,) and np.isfinite(v).all() and (v >= 0).all() and not v[b == 0].any(), 'invalid U8 bits')
            publish(out / f'U8-{seed}.json', dict(seed=seed, factors=factors, fit=stats, per_repo_bytes_bits=np.column_stack((b, v)).tolist(),
                    original_sha256=hashes[seed], baseline_counts_sha256=seeds[seed]['baseline_counts_sha256'],
                    args_marginal=meta, panel_sha256=panel_hash, eval_sha256=eval_hash))
            bits.append(v)
    extended = np.concatenate((rows, np.asarray(bits)[:, :, None]), axis=2)
    result = paired(extended, ARMS + ['U8'], [('U8', a) for a in (ARMS[0], *factors)])
    result.update(decision=plan, seed_file_sha256=hashes, panel_sha256=PANEL, eval_sha256=EVAL)
    publish(out / 'U8-report.json', result)
    print('U8_DONE', plan['action'], result['bpb']['U8'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('original', 'fixture', 'panel'):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error('validation requires Python assertions')
    os.nice(max(0, 19 - os.getpriority(os.PRIO_PROCESS, 0)))
    original = args.original.resolve(strict=True)
    out = original.with_name(original.name + '-followup')
    # Existing original launch.sh owns an exclusive flock from before fit until exit.
    # Directory creation is the one-shot reservation; no polling, overwrite or retry.
    with (original / '.lock').open('rb') as lock:
        out.mkdir()
        print('ARMED; waiting for original launcher lock:', original, flush=True)
        fcntl.flock(lock, fcntl.LOCK_SH)
        run(original, args.fixture, args.panel, out)
