"""Fit a frozen scalar bias on candidate length, not observed target length."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'inkling2-static-temperature'))
from probe import S, targets, bpb, torch


def fit(base,feature,y,lo,hi):
    rows=torch.arange(len(y))
    observed=(feature[y] if feature.ndim==1 else feature[rows,y]).mean()
    for _ in range(28):
        mid=(lo+hi)/2
        grad=((base+mid*feature).softmax(-1)*feature).sum(-1).mean()-observed
        if grad>0: hi=mid
        else: lo=mid
    return (lo+hi)/2


def run(seed, *, independent_panel=False):
    data=S.build_windows(replication_panel=not independent_panel,independent_panel=independent_panel)
    def report(net,data):
        net.eval(); pb=data['pb_lens']
        x,y,n=targets(net,data['cal'],pb)
        scale=fit(0.,x,y,.5,2.)
        feature=torch.as_tensor(pb,dtype=torch.float64).log1p()
        assert feature.shape==(x.shape[1],)
        feature-=feature.mean(); feature/=feature.std(unbiased=False)
        shuffled=feature[torch.randperm(len(feature),generator=torch.Generator().manual_seed(5253))]
        torch.testing.assert_close(feature.sort().values,shuffled.sort().values)
        assert not torch.equal(feature,shuffled)
        base=x*scale
        fits=[('temp',0.,feature),('length',fit(base,feature,y,-1.,1.),feature),('shuffled',fit(base,shuffled,y,-1.,1.),shuffled)]
        cal0=bpb((base,y,n),1.)
        for _,s,f in fits: assert bpb((base+s*f,y,n),1.)<=cal0+1e-9
        # All coefficients are frozen before reading the evaluation windows.
        z,t,m=targets(net,data['test'],pb)
        for mode,s,f in fits:
            value=bpb((z*scale+s*f,t,m),1.)
            print(f'seed={seed} mode={mode} invtemp={scale:.8f} slope={s:.8f} cal_rows={len(y)} test_rows={len(t)} bytes={m} bpb={value:.8f}',flush=True)
    S.run_arm(S.ARMS_12L[0]._replace(steps=108),seed,data,after_train=report)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seed',type=int,choices=(57,163),required=True)
    run(ap.parse_args().seed)
