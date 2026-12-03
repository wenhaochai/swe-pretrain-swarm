"""Complete the four-cell train-only comparison on the original paired streams."""
import importlib.util
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent/'residual-gain-decomposition'
spec = importlib.util.spec_from_file_location('gain_trial', BASE/'run.py')
g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)


def main():
    archive = json.loads((BASE/'results.json').read_text())
    trial,n = g.prepare_trials(); results = {}
    for seed in g.SEEDS:
        rng = np.random.default_rng(seed+91)
        draws = [rng.choice(n,4,replace=False) for _ in range(g.STEPS)]
        old = archive[str(seed)]
        if seed == g.SEEDS[0]:
            assert trial(seed,'fixed',draws)==old['fixed'], 'original fixed arm did not replay'
        row = trial(seed,'learned',draws,start=(1.,1.))
        for name in ('unit','fixed','learned'):
            for k in ('initial','stream','targets','sessions','affected_train_exposures'):
                assert row[k]==old[name][k]
        assert row['gain_drift']>0
        contrasts={}
        for k in ('equal_session_nats','pooled_nats'):
            unit_train = row[k]-old['unit'][k]
            ratio_train = old['learned'][k]-old['fixed'][k]
            init_fixed = old['fixed'][k]-old['unit'][k]
            init_learned = old['learned'][k]-row[k]
            interaction=ratio_train-unit_train
            assert abs(interaction-(init_learned-init_fixed))<1e-12
            contrasts[k] = dict(learning_at_unit=unit_train, learning_at_ratio=ratio_train,
                                ratio_at_fixed=init_fixed,ratio_at_learned=init_learned,interaction=interaction)
        results[seed]=dict(learned_unit=row,contrasts=contrasts);print(seed,contrasts,flush=True)
        (HERE/'results.json').write_text(json.dumps(results,indent=2)+'\n')

if __name__=='__main__': main()
