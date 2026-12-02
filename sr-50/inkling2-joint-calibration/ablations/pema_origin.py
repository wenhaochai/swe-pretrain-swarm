"""Within-trajectory comparison of two power-average clocks under independent selection/scoring."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import multiprocessing as mp
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gain_plasticity import R, G, BASE

FIELDS = ('pema_count', 'pema_last_t', '_pema_P_sh', '_pema_head_sh', '_pema_adam')

def swap(opt, state):
    saved = tuple(getattr(opt, k) for k in FIELDS)
    for k,v in zip(FIELDS,state):
        setattr(opt,k,v)
    return saved


def select(scores, mode):
    best = 'live'
    for key in ('swa_0.75','swa_1.0', mode+'_0.75',mode+'_1.0'):
        if scores[key] < scores[best] - 1e-5:
            best = key
    return best


class Study:
    def __init__(self, panels, scales):
        self.panels, self.scales = panels, scales
        self.relative = (0,0.,None,None,None)
        self.origin = None

    def snapshot(self, s, opt):
        if s >= 86 and s % 8 == 0:
            opt.swa_update()
        if s >= 78 and s % 4 == 0:
            t = s/100.
            if self.origin is None:
                self.origin = t
            opt.pema_update(t,gamma=3.5)
            absolute = swap(opt,self.relative)
            opt.pema_update(max(1e-4,t-self.origin),gamma=3.5)
            self.relative = swap(opt,absolute)

    def evaluate(self, seed, train_s, m, opt, lens):
        assert (opt.swa_count,opt.pema_count,self.relative[0]) == (2,6,6)
        opt.sync_fp32_to_model()
        before = {k:v.detach().clone() for k,v in m.state_dict().items()}
        scores = [{},{}]
        def record(key):
            for j,panel in enumerate(self.panels):
                arg,_ = R.eval_tool_args_bpb(m,panel,lens,None,False)
                scores[j][key] = arg*self.scales[j]
        record('live'); backup = None
        for mode in ('swa','absolute','relative'):
            if mode == 'relative':
                absolute = swap(opt,self.relative)
            for a in (0.75,1.0):
                backup = opt.sync_avg_to_model('swa' if mode=='swa' else 'pema',a,backup)
                record(f'{mode}_{a}')
            if mode == 'relative':
                self.relative = swap(opt,absolute)
        opt.restore_live_model(backup)
        assert all(R.torch.equal(v,before[k]) for k,v in m.state_dict().items())
        picks = {mode:select(scores[0],mode) for mode in ('absolute','relative')}
        return dict(seed=seed,train_s=train_s,select_bpb=scores[0],assess_bpb=scores[1],picks=picks,
            delta_selected=scores[1][picks['relative']]-scores[1][picks['absolute']],
            delta_pure=scores[1]['relative_1.0']-scores[1]['absolute_1.0'])


def run_one(sd,spec,lens,train,panels,scales):
    return R.run_arm_seed('pema_clock',BASE,sd,spec,lens,train,None,100,Study(panels,scales))


def main():
    out = R.HERE / ('origin-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')); out.mkdir()
    R.save(out/'protocol.json',dict(seeds=[24,25,26,27],steps=100,gamma=3.5,
        swa_steps=[88,96],pema_steps=[80,84,88,92,96,100],relative_clock='max(0.0001, t-first_snapshot_t)',
        decision='Require strict improvement in both relative-vs-absolute pure PEMA and panel-A-selected menus on panel B across all four seeds. Ties fail.',
        caveat='Fresh, disjoint train-only selection and assessment panels; same panels across seeds. No extra-data phase, temperature fitting, or H100 timing.'))
    spec,lens,train,panels,scales,audit = G.prepare(skip_panels=2)
    R.save(out/'panel.json',audit); print(out,audit,flush=True)
    with ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context('spawn')) as pool:
        jobs=[pool.submit(run_one,sd,spec,lens,train,panels,scales) for sd in range(24,28)]
        rows=[]
        for job in jobs:
            row=job.result(); rows.append(row); R.save(out/f"seed-{row['seed']}.json",row)
            print(row['seed'],row['picks'],row['delta_pure'],row['delta_selected'],flush=True)
    R.save(out/'final.json',{k:[row[k] for row in rows] for k in ('seed','picks','delta_pure','delta_selected')})


if __name__ == '__main__':
    main()
