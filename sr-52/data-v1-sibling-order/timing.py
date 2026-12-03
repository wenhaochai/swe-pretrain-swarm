"""Move sibling draws earlier; hold each optimizer example's multiplicity fixed."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'data-v1-sibling-replication'))
from study import fixture, S, np


def plans(n, seed):
    rng = np.random.default_rng(seed + 900)
    task = rng.integers(n, size=(108, 4))
    slot = rng.integers(2, size=task.shape)
    uniform = rng.random(task.shape) < 1/3
    early = uniform.copy()
    for key in np.unique(2*task + slot):
        g = 2*task + slot == key
        early[g] = np.arange(g.sum()) < uniform[g].sum()
    a, b = [4*task + 2*flags + slot for flags in (uniform, early)]
    assert np.array_equal(np.sort(a.ravel()), np.sort(b.ravel()))
    assert np.array_equal(a//4, b//4) and np.array_equal(a%2, b%2)
    assert early[:54].sum() > uniform[:54].sum()
    return a, b


def run():
    data = fixture()
    for seed in (251, 367):
        for arm, plan in zip(('uniform', 'early'), plans(len(data['train_wins'])//4, seed)):
            _, _, bpb, _ = S.run_arm(S.ARMS_12L[0]._replace(steps=108), seed, dict(data, batch_plan=plan))
            flags = plan//2 % 2
            print('RESULT', json.dumps(dict(seed=seed, arm=arm, bpb=bpb, siblings=int(flags.sum()), first_half=int(flags[:54].sum()))), flush=True)


if __name__ == '__main__':
    run()
