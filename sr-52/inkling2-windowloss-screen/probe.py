"""Matched CPU training runs: vary only dependence on each window's role-weight mass."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'inkling2-nextt-1pass-60m'))
import screen

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--seed', required=True, type=int)
p.add_argument('--layers', default=12, type=int)
a = p.parse_args()
data = screen.build_windows()
arm = screen.ARMS_12L[0]._replace(layers=a.layers)
for power in (0., 0.5, 1.):
    initial, seen, unseen, params = screen.run_arm(arm, a.seed, data, window_power=power)
    print(f'seed={a.seed} layers={a.layers} power={power} params={params} initial={initial:.5f} seen={seen:.5f} unseen={unseen:.5f}', flush=True)
