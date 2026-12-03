"""Paired prefix warmup on the existing repo-disjoint Inkling CPU proxy."""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'inkling2-nextt-1pass-60m'))
import screen as base


class PrefixWarmup(base.ScreenedNextTInkling):
    warm_steps = 0

    def hidden(self, ids):
        if not self.training:
            return super().hidden(ids)
        self.updates = getattr(self, 'updates', 0) + 1
        cfg = self.base.c
        depth = cfg['layers']
        if self.updates <= self.warm_steps:
            cfg['layers'] = depth // 2
        try:
            return super().hidden(ids)
        finally:
            cfg['layers'] = depth


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, required=True)
    args = ap.parse_args()
    payload = base.build_windows()
    base.ScreenedNextTInkling = PrefixWarmup
    for warm, steps in ((0, 36), (12, 42), (0, 42)):
        PrefixWarmup.warm_steps = warm
        t0 = time.perf_counter()
        arm = base.ARMS_12L[0]._replace(steps=steps)
        initial, seen, unseen, params = base.run_arm(arm, args.seed, payload)
        print(f'seed={args.seed} warm={warm} steps={steps} visits={12*steps-6*warm} '
              f'params={params} initial={initial:.6f} seen={seen:.6f} unseen={unseen:.6f} '
              f'seconds={time.perf_counter()-t0:.2f}', flush=True)


if __name__ == '__main__':
    main()
