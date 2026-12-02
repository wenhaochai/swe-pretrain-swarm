"""Follow-up 2x2: does DenseVE help on block-6 without key RMS, with or without sublayer scaling?"""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import multiprocessing as mp
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run as R

ARMS = [(False, False), (True, False), (False, True), (True, True)]  # (scale, VE)


def main(prior_run):
    if not (Path(prior_run) / 'final.json').is_file():
        raise SystemExit('Wait for the registered ladder to finish before starting this follow-up.')
    out = R.HERE / ('bridge-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    out.mkdir()
    R.save(out / 'protocol.json', dict(arms=ARMS, seeds=[0, 1, 2, 3], steps=100,
        metric='paired sphere-SWA tool-argument BPB; lower on every seed vs the matching no-VE arm',
        source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                       (Path(__file__), R.HERE/'run.py', R.RECIPE/'model.py', R.RECIPE/'optim_zero1.py', R.RECIPE/'train.py')}))
    ctok, lens, train, discovery, confirmation = R.build_repo_disjoint_dataset()
    deltas = {}
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context('spawn')) as pool:
        for seeds, panel in [((0, 1), discovery), ((2, 3), confirmation)]:
            rows = {}
            for scale, ve in ARMS:
                name = f'b6_scale{int(scale)}_ve{int(ve)}'
                cfg = dict(layers=24, loop_num_passes=1, loop_end=21, n_layers_per_attn_res_block=6,
                           sublayer_scale=scale, dense_ve=ve, k_rms_norm=False)
                jobs = [pool.submit(R.run_arm_seed, name, cfg, sd, ctok, lens, train, panel, 100) for sd in seeds]
                for sd, job in zip(seeds, jobs):
                    row = job.result()
                    rows[scale, ve, sd] = row['swa_arg']
                    R.save(out / f'{name}-{sd}.json', row)
            for scale in (False, True):
                deltas.setdefault(f've_given_scale{int(scale)}', []).extend(
                    rows[scale, True, sd] - rows[scale, False, sd] for sd in seeds)
    R.save(out/'final.json', dict(paired_deltas=deltas, four_of_four={k: all(x < 0 for x in ds) for k, ds in deltas.items()}))


if __name__ == '__main__':
    main(sys.argv[1])
