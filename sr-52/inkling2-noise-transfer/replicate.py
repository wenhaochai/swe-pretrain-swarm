"""Replication with permutation stream 5297 and unchanged model and data seeds."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'inkling2-arg-span-mass'))
from study import S, bpb, np, rule, targets


def make_rule(mode,stats):
    shuffled=rule('shuffled',[0,0,0],stream=5297)
    def reweight(w,cats,valid,shape):
        draw=shuffled(w,cats,valid,shape).reshape(shape)
        mean=draw.copy()
        roles=cats.reshape(shape)
        for i in range(shape[0]):
            for role in (6,7):
                ix=np.flatnonzero(valid.reshape(shape)[i] & (roles[i]==role))
                if len(ix) and np.ptp(draw[i,ix])>0:
                    mean[i,ix]=draw[i,ix].mean(dtype=np.float64)
                    stats[0]+=len(ix)
                    np.testing.assert_allclose(mean[i,ix].sum(dtype=np.float64),draw[i,ix].sum(dtype=np.float64),rtol=1e-6)
        stats[1]+=int(np.count_nonzero(mean!=draw))
        return (draw if mode=='shuffled' else mean).ravel()
    return reweight


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seed',type=int,choices=(83,149),required=True)
    seed=ap.parse_args().seed
    data=S.build_windows(independent_panel=True)
    exposure=[]
    for mode in ('plain','mean','shuffled'):
        stats=[0,0]
        def report(net,data):
            net.eval()
            p=targets(net,data['test'],data['pb_lens'])
            print(f'seed={seed} arm={mode} variable_changed={stats} rows={len(p[1])} bytes={p[2]} bpb={bpb(p,1):.8f}',flush=True)
        payload=dict(data)
        if mode!='plain': payload['weight_rule']=make_rule(mode,stats)
        S.run_arm(S.ARMS_12L[0]._replace(steps=108),seed,payload,after_train=report)
        if mode!='plain':
            assert min(stats)>0
            exposure.append(stats)
    assert exposure[0]==exposure[1]
