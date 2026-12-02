"""Factorial test of gate/up activation caps (not logit caps) on the 24L scaled trunk."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import multiprocessing as mp
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gain_plasticity import R, G, BASE

ARMS = {'both': (4.,25.), 'gate_only': (4.,0.), 'up_only': (0.,25.), 'neither': (0.,0.)}


def main():
    out = R.HERE / ('caps-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')); out.mkdir()
    print(out, flush=True)
    R.save(out/'protocol.json', dict(arms=ARMS, seeds=[20,21,22,23], steps=100,
        metric='Complete short-call argument-span BPB on two train-only, repo-disjoint panels following the gain panels.',
        decision='Require all four paired wins vs both. If multiple qualify, prefer one only if it beats every other qualifier on all four seeds.'))
    spec, lens, train, panels, scales, audit = G.prepare(skip_panels=1); R.save(out/'panel.json',audit)
    print(audit, flush=True); scores = {a:[] for a in ARMS}
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context('spawn')) as pool:
        for i,seeds in enumerate(((20,21),(22,23))):
            for arm,(gate,up) in ARMS.items():
                cfg = dict(BASE, mlp_gate_softcap=gate, mlp_up_softcap=up)
                jobs = [pool.submit(R.run_arm_seed,arm,cfg,sd,spec,lens,train,panels[i],100) for sd in seeds]
                for sd,job in zip(seeds,jobs):
                    row = job.result(); row['arg_span_bpb'] = row['swa_arg'] * scales[i]
                    scores[arm].append(row['arg_span_bpb']); R.save(out/f'{arm}-{sd}.json',row)
                    print(arm, sd, row['arg_span_bpb'], flush=True)
    def delta(a,b):
        return [x-y for x,y in zip(scores[a],scores[b])]
    R.save(out/'final.json', dict(scores=scores, deltas_vs_both={a:delta(a,'both') for a in ARMS},
        interaction=[x-y for x,y in zip(delta('both','gate_only'),delta('up_only','neither'))]))


if __name__ == '__main__':
    main()
