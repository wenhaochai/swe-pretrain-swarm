"""Cap repeated observations within a calibration repo, not within a test window."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'inkling2-cal-lag-control'))
from study import S, panel, np, torch


def capped(key, repo, vocab):
    pair = repo*vocab + key
    count = pair.bincount()[pair]
    weights = (4 / count.double()).clamp(max=1)
    mass = torch.zeros(int(pair.max())+1, dtype=torch.float64).index_add_(0,pair,weights)
    torch.testing.assert_close(mass, pair.bincount().clamp(max=4).double())
    return weights


@torch.no_grad()
def report(net, data):
    net.eval()
    loss, (key,_), y = panel(net, data['cal'])
    repo, expected = [], []
    for i, windows in enumerate(data['cal_repos']):
        for ids, tags in windows:
            keep = np.isin(tags,[6,7]); keep[:16] = False
            expected.extend(ids[keep]); repo.extend([i]*int(keep.sum()))
    assert torch.equal(y,torch.tensor(expected))
    repo = torch.tensor(repo)
    vocab = net.base.lm_head.weight.shape[0]
    shuffled = repo[np.random.default_rng(5231).permutation(len(repo))]
    weights = [torch.ones_like(key,dtype=loss.dtype),capped(key,repo,vocab),capped(key,shuffled,vocab)]
    tables = []
    for weight in weights:
        curves = (64*loss.mean(1,keepdim=True)).expand(-1,vocab).clone()
        curves.index_add_(1,key,loss*weight)
        tables.append(curves.argmin(0))
    print('fit_rows',len(key),'effective', [round(w.sum().item(),2) for w in weights],flush=True)
    loss, (key,_), y = panel(net,data['test'])
    nbytes = int(data['pb_lens'][y.numpy()].sum())
    for name,table in zip(('stock','repo','shuffled'),tables):
        score = loss.gather(0,table[key][None]).sum().item() / (np.log(2)*nbytes)
        print(f'arm={name} targets={len(y)} bytes={nbytes} changed={int((table[key]!=tables[0][key]).sum())} bpb={score:.8f}',flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,choices=(73,101,83,149),required=True)
    seed = p.parse_args().seed
    discovery = seed in (73,101)
    data = S.build_windows(replication_panel=discovery,independent_panel=not discovery)
    S.run_arm(S.ARMS_12L[0]._replace(steps=108),seed,data,after_train=report)
