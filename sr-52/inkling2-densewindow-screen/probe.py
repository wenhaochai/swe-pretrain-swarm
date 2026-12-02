"""Does amplifying role-dense windows improve repo-disjoint validation BPB?"""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'inkling2-nextt-1pass-60m'))
import screen

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--seed', required=True, type=int)
p.add_argument('--layers', type=int, default=12)
p.add_argument('--power', nargs='+', type=float, default=[0., -0.5])
a = p.parse_args()
windows = screen.build_windows()
arm = screen.ARMS_12L[0]._replace(layers=a.layers)
for power in a.power:
    initial, seen, unseen, params = screen.run_arm(arm, a.seed, windows, window_power=power)
    print(f'seed={a.seed} layers={a.layers} power={power} params={params} initial={initial:.5f} seen={seen:.5f} unseen={unseen:.5f}', flush=True)
