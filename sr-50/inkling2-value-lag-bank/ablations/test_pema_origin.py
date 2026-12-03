"""Check two accumulator banks against independent analytic snapshot masses."""
from pathlib import Path
from types import SimpleNamespace
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pema_origin import R, Study, select


def test_clocks():
    opt = SimpleNamespace(P_sh={0:torch.zeros(1)},head_sh=torch.zeros(1),adam_params=[torch.zeros(1)],
        pema_count=0,pema_last_t=0.,_pema_P_sh=None,_pema_head_sh=None,_pema_adam=None,swa_count=0,
        _swa_P_sh=None,_swa_head_sh=None,_swa_adam=None)
    opt.pema_update = lambda t,gamma: R.O.ShardedInklingMuonH.pema_update(opt,t,gamma)
    opt.swa_update = lambda: R.O.ShardedInklingMuonH.swa_update(opt)
    study=Study([],[])
    for s in range(1,101):
        for v in (opt.P_sh[0],opt.head_sh,opt.adam_params[0]):
            v.fill_(s==80)
        study.snapshot(s,opt)
    assert (opt.pema_count,study.relative[0],opt.swa_count)==(6,6,2)
    for v in (opt._pema_P_sh[0],opt._pema_head_sh,opt._pema_adam[0]):
        torch.testing.assert_close(v,torch.full_like(v,0.8**4.5))
    # Float32 may round a tiny old weight to zero at the first near-unit lerp.
    for v in (study.relative[2][0],study.relative[3],study.relative[4][0]):
        assert abs(v.item()-(1e-4/0.20)**4.5)<1e-12
    scores=dict(live=1.,swa_0=1.)
    scores.update({'swa_0.75':1.,'swa_1.0':1.,'relative_0.75':1.,'relative_1.0':1.})
    assert select(scores,'relative')=='live'
    scores['relative_0.75']=.9; assert select(scores,'relative')=='relative_0.75'


if __name__ == '__main__':
    test_clocks(); print('Both PEMA clocks, snapshot counts and selection tie-break passed.')
