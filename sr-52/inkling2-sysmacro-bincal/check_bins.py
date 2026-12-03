"""Dense oracle for exact shrunk NLL curves, lower median, DDP and row locality."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent/'recipe'))
import train as T


def row_check():
    for dtype in (torch.bfloat16, torch.float32):
        z = torch.randn(769, 41).to(dtype)
        z[0] = 0; z[0, 0] = 0.5  # exact boundary belongs to the low bin
        params = (0.5, .85, 1.15)
        reference = z.float().sort(dim=-1, descending=True).values
        above = reference[:,0] - reference[:,1] > params[0]
        expected = (z.float() * torch.where(above, params[2], params[1])[:,None]).to(dtype)
        tile = z.clone(); ptr = tile.data_ptr()
        actual = T.M.apply_frozen_bins_(tile, params)
        assert actual.data_ptr()==ptr and torch.equal(actual, expected)
        tile = z.clone(); tile[20:] *= 100
        assert torch.equal(T.M.apply_frozen_bins_(tile, params)[:20], expected[:20])
        assert torch.equal(T.M.apply_frozen_bins_(z.clone(), (3.,1.,1.)), z)


def check(rank, path):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method='file://'+path, rank=rank, world_size=2)
    try:
        rng = np.random.default_rng(9301); v = 17; n = 631
        head = torch.nn.Linear(v, v, bias=False); head.weight.data.copy_(torch.eye(v))
        h = torch.from_numpy(rng.normal(size=(n,v)).astype(np.float32))
        # Strong deliberate confidence miscalibration (opposite in the two bins).
        h[::2] *= .5; h[1::2] *= 2
        top = h.sort(descending=True).values; gap = top[:,0]-top[:,1]; hi = gap>gap.median()
        targets = torch.where(hi, torch.from_numpy(rng.integers(v,size=n)), h.argmax(1))
        ids = np.r_[1,targets[:-1].numpy()]; cats = np.where(np.arange(n)%7,6,0).astype(np.uint8)
        model = SimpleNamespace(c={'seq_len':n}, lm_head=head, hidden=lambda *_:h)
        tok = SimpleNamespace(pb_lens=np.ones(v),bos_id=0,eos_id=v-1)
        for bounds in ([(0,n)],[(0,n),(n,2*n-17),(2*n,3*n-21)]):
            fit=T.BinFit(); docs=list(range(len(bounds)))
            T.eval_static_val_bpb(model,tok,np.tile(ids,3),np.tile(cats,3),np.array(bounds),docs,n,
                                  torch.device('cpu'),rank,2,True,1,bin_fit=fit)
            out=fit.finish(torch.device('cpu'), True)
            samples=[np.flatnonzero(cats[1:b-a])+1 for a,b in bounds]
            z=torch.cat([h[rows-1] for rows in samples]); y=torch.from_numpy(np.concatenate([ids[rows] for rows in samples]))
            top=z.double().sort(descending=True).values; gap=top[:,0]-top[:,1]
            # FP32 subtraction used by both fit and score.
            gap=gap.float(); above=gap>gap.median(); grid=T.BIN_GRID
            losses=torch.stack([F.cross_entropy(z.double()*s,y,reduction='none') for s in grid]); total=losses.sum(1)
            expected=[grid[(losses[:,m].sum(1)+256*total/len(y)).argmin()] for m in (~above,above)]
            assert out['params']==[gap.median().item(),*expected] and expected[0]!=expected[1],out
            assert out['global_scale']==grid[total.argmin()] and out['high_targets']==above.sum() and out['targets']==len(y)
            if rank==0: print(f'Gloo oracle windows={len(bounds)} {out}')
        for nrows, bad in [(0,False),(255,False),(256,True)]:
            fit=T.BinFit()
            if rank==0 and nrows:
                fit.add(h[:nrows],targets[:nrows]);
                if bad: fit.losses[0][13,3] = torch.nan
            assert fit.finish(torch.device('cpu'), True)['params']==[0.,1.,1.]
    finally: dist.destroy_process_group()


if __name__=='__main__':
    row_check()
    with tempfile.TemporaryDirectory() as d:
        torch.multiprocessing.start_processes(check,args=(str(Path(d)/'init'),),nprocs=2,start_method='fork')
