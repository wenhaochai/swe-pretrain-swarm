"""Reduce the relative loss mass of long contiguous argument runs within a crop."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'inkling2-static-temperature'))
from probe import S, targets, bpb, np


def rule(mode,stats,stream=5271):
    rng=np.random.default_rng(stream)
    def reweight(w,cats,valid,shape):
        original=w.reshape(shape)
        result=original.copy()
        roles=cats.reshape(shape)
        masks=valid.reshape(shape) & np.isin(roles,[6,7])
        for i,mask in enumerate(masks):
            edges=np.flatnonzero(np.diff(np.r_[False,mask,False]))
            if not len(edges): continue
            lengths=edges[1::2]-edges[::2]
            stats[0]+=int(mask.sum())
            if lengths.min()==lengths.max(): continue
            projected=original[i].copy()
            projected[mask]*=np.repeat(1/np.sqrt(lengths),lengths)
            projected[mask]*=original[i,mask].sum(dtype=np.float64)/projected[mask].sum(dtype=np.float64)
            result[i]=projected
            if mode=='shuffled':
                for role in (6,7):
                    ix=np.flatnonzero(mask & (roles[i]==role))
                    result[i,ix]=rng.permutation(projected[ix])
                    assert np.array_equal(np.sort(result[i,ix]),np.sort(projected[ix]))
            stats[1]+=int((original[i]!=result[i]).sum())
            stats[2]+=int((projected!=result[i]).sum())
        assert np.array_equal(original[~masks],result[~masks])
        np.testing.assert_allclose(result.sum(1,dtype=np.float64),original.sum(1,dtype=np.float64),atol=1e-6,rtol=1e-6)
        return result.ravel()
    return reweight


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,choices=(42,137),required=True)
    seed=p.parse_args().seed
    data=S.build_windows(replication_panel=True)
    for mode in ('plain','aligned','shuffled'):
        stats=[0,0,0]
        def report(net,data):
            net.eval()
            panel=targets(net,data['test'],data['pb_lens'])
            print(f'seed={seed} arm={mode} eligible_changed_permuted={stats} rows={len(panel[1])} bytes={panel[2]} bpb={bpb(panel,1):.8f}',flush=True)
        payload=dict(data)
        if mode!='plain': payload['weight_rule']=rule(mode,stats)
        S.run_arm(S.ARMS_12L[0]._replace(steps=108),seed,payload,after_train=report)
        if mode!='plain': assert stats[1]>0
        if mode=='shuffled': assert stats[2]>0
