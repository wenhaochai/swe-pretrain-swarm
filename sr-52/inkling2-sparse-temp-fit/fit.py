"""Choose one of 31 frozen scales from seven exact cross-entropy evaluations."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'inkling2-input-temperature'))
from screen_input import S, SCALES, rows, np, torch, F


def curves(z, key, y, indices):
    packet = []
    for i in indices:
        loss = F.cross_entropy(z*SCALES[i],y,reduction='none')
        c = (64*loss.mean()).expand(z.shape[1]).clone()
        packet.append(c.index_add_(0,key,loss))
    return torch.stack(packet)


def interpolate(samples):
    # Knot spacing is five dense-grid indices. Work in units of knot spacing.
    x = torch.arange(31,dtype=samples.dtype)/5
    mid = x.round().long().clamp(1,5)
    d = (x-mid)[:,None]
    return samples[mid-1]*d*(d-1)/2 + samples[mid]*(1-d*d) + samples[mid+1]*d*(d+1)/2


@torch.no_grad()
def report(net,data):
    net.eval()
    w = net.base.lm_head.weight.float()
    h,key,y = rows(net,data['cal'])
    z = F.linear(h,w).double()
    knots = range(0,31,5)
    sparse = curves(z,key,y,knots)
    approx = interpolate(sparse)
    torch.testing.assert_close(approx[::5],sparse,rtol=0,atol=0)
    dense = curves(z,key,y,range(31))
    torch.testing.assert_close(dense[::5],sparse,rtol=0,atol=0)
    tables = [dense.argmin(0), sparse.argmin(0)*5, approx.argmin(0)]
    h,key,y = rows(net,data['test'])
    z = F.linear(h,w).double()
    nbytes = int(data['pb_lens'][y.numpy()].sum())
    for name,table in zip(('dense','coarse','quadratic'),tables):
        choose = table[key]
        scale = torch.from_numpy(SCALES)[choose,None]
        bpb = F.cross_entropy(z*scale,y,reduction='sum').item()/(np.log(2)*nbytes)
        print(f'{name} rows={len(y)} bytes={nbytes} matching={int((choose==tables[0][key]).sum())} bpb={bpb:.8f}',flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,required=True,choices=(73,101,83,149))
    seed = p.parse_args().seed
    discovery = seed in (73,101)
    data = S.build_windows(replication_panel=discovery,independent_panel=not discovery)
    S.run_arm(S.ARMS_12L[0]._replace(steps=108),seed,data,after_train=report)
