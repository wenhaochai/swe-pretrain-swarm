"""Fixed 10% output-feature dropout versus the existing zero-dropout control."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'inkling2-nextt-1pass-60m'))
import screen

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--seed', required=True, type=int)
p.add_argument('--steps', default=108, type=int)
a = p.parse_args()
data = screen.build_windows()
arm = screen.ARMS_12L[0]._replace(steps=a.steps)
for drop in (0., .1):
    initial, seen, unseen, params = screen.run_arm(arm, a.seed, data, head_drop=drop)
    print(f'seed={a.seed} steps={a.steps} drop={drop} params={params} initial={initial:.5f} seen={seen:.5f} unseen={unseen:.5f}', flush=True)
