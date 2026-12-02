"""Equal-step VE placement on the scaled trunk, using train-only argument panels."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import multiprocessing as mp
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gain_plasticity import R, G, BASE

ARMS = {'none': {}, 'full': dict(dense_ve=True, ve_placement='full'),
        'pre_full': dict(dense_ve=True, ve_placement='pre_full')}


def main():
    out = R.HERE / ('placement-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')); out.mkdir()
    R.save(out/'protocol.json', dict(arms=ARMS, seeds=[12,13,14,15], steps=100,
        decision='Beat none on all four pairs. If both qualify, prefer a placement only if it also wins all four head-to-head pairs.',
        caveat='Same short-call panels as gain_factors; new seeds, not fresh holdout repositories.'))
    print(out, flush=True)
    spec, lens, train, panels, scales, audit = G.prepare(); R.save(out/'panel.json', audit)
    scores = {a:[] for a in ARMS}
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context('spawn')) as pool:
        for i, seeds in enumerate(((12,13),(14,15))):
            for arm, kw in ARMS.items():
                jobs = [pool.submit(R.run_arm_seed,arm,dict(BASE, **kw),sd,spec,lens,train,panels[i],100) for sd in seeds]
                for sd, job in zip(seeds, jobs):
                    row = job.result(); row['arg_span_bpb'] = row['swa_arg'] * scales[i]
                    scores[arm].append(row['arg_span_bpb']); R.save(out/f'{arm}-{sd}.json',row)
                    print(arm, sd, row['arg_span_bpb'], flush=True)
    R.save(out/'final.json', dict(scores=scores, deltas_vs_none={a:[v-c for v,c in zip(x,scores['none'])] for a,x in scores.items()}))


if __name__ == '__main__':
    main()
