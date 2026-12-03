"""Move context loss weight toward the transition into an argument span."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'inkling2-static-temperature'))
from probe import S, targets, bpb, np


def rule(mode,stats):
    rng = np.random.default_rng(5267)
    def reweight(w,cats,valid,shape):
        original = w.reshape(shape)
        result = original.copy()
        arg = np.isin(cats.reshape(shape),[6,7])
        valid = valid.reshape(shape)
        non = valid & ~arg
        for i,mask in enumerate(non):
            pre = np.zeros(shape[1],dtype=bool)
            pre[:-1] = mask[:-1] & valid[i,1:] & arg[i,1:]
            chosen = pre.copy()
            if mode == 'shuffled':
                for role in np.unique(cats.reshape(shape)[i,mask]):
                    ix = np.flatnonzero(mask & (cats.reshape(shape)[i]==role))
                    chosen[ix] = rng.permutation(pre[ix])
            assert np.array_equal(np.sort(original[i,pre]),np.sort(original[i,chosen]))
            if chosen.any():
                result[i,chosen] *= 2
                result[i,mask] *= original[i,mask].sum(dtype=np.float64)/result[i,mask].sum(dtype=np.float64)
            stats[0] += int(pre.sum()); stats[1] += int((result[i]!=original[i]).sum()); stats[2] += int((pre!=chosen).sum())
        np.testing.assert_allclose(result.sum(axis=1,dtype=np.float64),original.sum(axis=1,dtype=np.float64),rtol=1e-6,atol=1e-6)
        assert np.array_equal(result[~non],original[~non])
        return result.ravel()
    return reweight


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,required=True,choices=(42,137))
    seed=p.parse_args().seed
    data=S.build_windows(replication_panel=True)
    for mode in ('plain','aligned','shuffled'):
        stats=[0,0,0]
        def report(net,data):
            net.eval()
            panel=targets(net,data['test'],data['pb_lens'])
            print(f'seed={seed} arm={mode} pre_changed_moved={stats} rows={len(panel[1])} bytes={panel[2]} bpb={bpb(panel,1):.8f}',flush=True)
        payload=dict(data)
        if mode!='plain': payload['weight_rule']=rule(mode,stats)
        S.run_arm(S.ARMS_12L[0]._replace(steps=108),seed,payload,after_train=report)
        if mode!='plain': assert stats[0]>0 and stats[1]>0
        if mode=='shuffled': assert stats[2]>0
