"""Exercise raw/EMA/raw restoration and the public row-statistic default without a process group."""
from pathlib import Path
from types import SimpleNamespace
import sys

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'sr-53/macro-static-trunk/recipe'))
from optim_zero1 import ShardedSplitMuonH


def fixture():
    key=(2,3); p=torch.arange(12.).view(2,2,3); h=torch.arange(15.).view(5,3)
    return SimpleNamespace(world=1,model=SimpleNamespace(_ws_dirty=False),groups={key:[0,1]},
        P_sh={key:p},_ema_P_sh={key:p+100},head_sh=h,_ema_head_sh=h+100,_ema_steps=1,
        head_vocab=5,head=torch.empty_like(h),h_nu_sh=h.square(),adam_params=[torch.tensor([2.])],
        _ema_adam=[torch.tensor([7.])],_raw_adam_backup=None,is_transposed=[False,True],
        muon_params=[torch.empty(2,3),torch.empty(3,2)])


a,b=fixture(),fixture(); sync=ShardedSplitMuonH.sync_fp32_to_model
for ema in (False,True,False):
    a.model._ws_dirty=b.model._ws_dirty=False
    stats=sync(a,use_ema=ema); assert sync(b,use_ema=ema,return_row_nu=False) is None
    assert torch.equal(stats,a.h_nu_sh.mean(dim=-1)) and a.model._ws_dirty and b.model._ws_dirty
    for x,y in zip([a.head,*a.muon_params,*a.adam_params],[b.head,*b.muon_params,*b.adam_params]):
        assert torch.equal(x,y)
    assert a.adam_params[0].item()==(7 if ema else 2)
    stats.zero_(); assert torch.count_nonzero(a.h_nu_sh)>0
print('single-process default/opt-out raw/EMA/raw matched')
