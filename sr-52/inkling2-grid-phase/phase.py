"""Test the direct coarse estimator on fresh seeds and disjoint evaluation repos."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'inkling2-sparse-temp-fit'))
from fit import S, SCALES, rows, np, torch, F, curves


@torch.no_grad()
def report(net,data):
    net.eval()
    w = net.base.lm_head.weight.float()
    h,key,y = rows(net,data['cal'])
    z = F.linear(h,w).double()
    grids = [list(range(31)),list(range(0,31,5)),[0,7,12,17,22,27,30]]
    tables = []
    for grid in grids:
        costs = curves(z,key,y,grid)
        tables.append(torch.tensor(grid)[costs.argmin(0)])
    h,key,y = rows(net,data['test'])
    z = F.linear(h,w).double()
    nbytes = int(data['pb_lens'][y.numpy()].sum())
    for name,table in zip(('dense','coarse','shifted'),tables):
        chosen = table[key]
        scale = torch.from_numpy(SCALES)[chosen,None]
        score = F.cross_entropy(z*scale,y,reduction='sum').item()/(np.log(2)*nbytes)
        unique,counts = chosen.unique(return_counts=True)
        hist = dict(zip(SCALES[unique.numpy()].tolist(),counts.tolist()))
        print(f'{name} rows={len(key)} bytes={nbytes} bpb={score:.8f} histogram={hist}',flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seed',type=int,required=True,choices=(83,149))
    seed = ap.parse_args().seed
    data = S.build_windows(independent_panel=True)
    S.run_arm(S.ARMS_12L[0]._replace(steps=108),seed,data,after_train=report)
