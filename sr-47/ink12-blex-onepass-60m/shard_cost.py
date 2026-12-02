"""Exact ZeRO buffer shapes for a single rank; metadata only, no GPU or training data."""
import os
import sys
from pathlib import Path

for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['NANOTB_CPU_BF16_TEST'] = '1'
sys.path.insert(0, str(Path(__file__).resolve().parent/'recipe'))
import torch
import model as M
from optim_zero1 import ShardedInklingMuonH

torch.set_num_threads(1)

def layout(mode):
    cfg = dict(M.CONFIG, hidden=1024, inter=3072, vocab=32768, heads=16, kv_heads=4,
               head_dim=64, layers=12, loop_start=3, loop_end=9, loop_num_passes=1, lexmix_mode=mode)
    with torch.device('meta'):
        m = M.Inkling2Mini(cfg)
        opt = ShardedInklingMuonH(m, rank=0, world=8)
    assert opt.act_dtype==torch.bfloat16
    buffers = ['P_sh','buf_sh','v_bufs','valid_mask_sh','w_act_tot','g_tot_buf','g_sh_buf']
    return (sum(p.numel() for p in m.parameters()),
            {k:(len(v),len(opt.padded_idx[k])) for k,v in opt.groups.items()},
            {name:sum(v.numel()*v.element_size() for v in getattr(opt,name).values()) for name in buffers})

if __name__=='__main__':
    a,b = layout('none'),layout('boundary8')
    print('parameters control/treatment/delta:', a[0],b[0],b[0]-a[0]); assert a[1].keys()==b[1].keys()
    for k in a[1]:
        if a[1][k]!=b[1][k]: print('shape',k,'(real,padded slots) control/treatment',a[1][k],b[1][k])
    diff={k:b[2][k]-v for k,v in a[2].items()}; print('per-rank matrix buffer byte deltas:',diff,'sum',sum(diff.values()))
