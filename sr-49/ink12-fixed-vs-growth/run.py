"""From this worktree run python -IB /absolute/path/run.py. CPU and train only."""
import importlib.util
import json
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent
BASE = HERE.parent/'ink18-depth-ceiling'
s = importlib.util.spec_from_file_location('depth_trial', BASE/'run.py')
d = importlib.util.module_from_spec(s); s.loader.exec_module(d)


def main():
    assert __debug__; d.torch.set_num_threads(1); d.torch.set_num_interop_threads(1)
    print('Loading train crops',flush=True)
    repos=d.stage.load_repo_grouped_sessions(96,3)
    arms=('fixed_data','fixed_visits'); metrics=('equal_repo','pooled_byte')
    deltas={a:{} for a in arms}; dst=HERE/'rows'; dst.mkdir(exist_ok=True)
    for i,seed in enumerate(d.SEEDS):
        print('Preparing fold',seed,flush=True)
        ds,panel,_,cov=d.h.dataset_and_panel(repos,seed)
        assert cov==next(c for c in d.load(d.ABL/'stage7_balanced_coverage.json')['coverage'] if c['seed']==seed)
        ref=d.load(BASE/'rows'/f'{seed}-progressive.json')
        for arm in (arms if i%2==0 else arms[::-1]):
            path=dst/f'{seed}-{arm}.json'; print('Trial',seed,arm,flush=True)
            row=d.load(path) if path.exists() else d.trial(ds,panel,cov,arm)
            assert (row['seed'],row['arm'],row['scored_depth'])==(seed,arm,12)
            assert row['causal_check'] and row['stateless_check']
            assert all(row[k]==ref[k] for k in ('initial','first110','panel')) and row['first122']==ref['stream']
            assert row['loss']['1']==ref['loss']['1']
            if arm=='fixed_data':
                assert all(row[k]==ref[k] for k in ('steps','tokens','stream','unique','arg_targets','eligible_targets'))
                assert abs(row['loss']['36']-ref['loss']['36'])<=1e-6
            else: assert all(row[k]==ref[k] for k in ('visits','global_visits'))
            if not path.exists():
                tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(row,indent=2)+'\n'); tmp.rename(path)
            deltas[arm][seed]={k:row['bpb'][k]-ref['bpb'][k] for k in metrics}
            print(seed,arm,'verified',flush=True)
    means={a:{k:fmean(r[k] for r in pairs.values()) for k in metrics} for a,pairs in deltas.items()}
    out=dict(delta_fixed_minus_growth=deltas,mean_delta=means,consistent_fixed_win={a:all(r['equal_repo']<0 for r in v.values()) and means[a]['pooled_byte']<=0 for a,v in deltas.items()})
    (HERE/'results.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__': main()
