"""Confirm deterministic role means without a stochastic training intervention."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'inkling2-arg-weight-noise'))
from probe_noise import S, targets, bpb, np, rule, make_rule


def direct(mode,stats):
    aligned=rule('aligned',[0,0,0])
    def apply(w,cats,valid,shape):
        y=aligned(w,cats,valid,shape).reshape(shape)
        orig=w.reshape(shape)
        for i,(role,keep) in enumerate(zip(cats.reshape(shape),valid.reshape(shape))):
            arg=keep & np.isin(role,[6,7])
            if not arg.any(): continue
            assert (orig[i,arg]==1).all()
            for r in (6,7):
                ix=arg & (role==r)
                if ix.any(): y[i,ix]=y[i,ix].mean(dtype=np.float64)
            if mode=='inverse':
                y[i,arg]=1/y[i,arg]
                y[i,arg]*=arg.sum()/y[i,arg].sum(dtype=np.float64)
            np.testing.assert_allclose(y[i,arg].sum(dtype=np.float64),arg.sum(),rtol=1e-6)
            assert np.array_equal(y[i,~arg],orig[i,~arg])
            stats[0]+=int(arg.sum()); stats[1]+=int((np.abs(y[i,arg]-1)>1e-6).sum())
        return y.ravel()
    return apply


def verify():
    cats=np.array([6,0,6,6,7,7,0,7,0,6,6,6]); w=np.where(cats==0,.11,1.).astype(np.float32)
    args=(w,cats,np.ones_like(cats,dtype=bool),(1,len(w)))
    old=make_rule('mean',[0,0])(*args)
    new=direct('mean',[0,0])(*args)
    np.testing.assert_array_equal(old,new)
    inv=direct('inverse',[0,0])(*args)
    assert (new[cats==6][0]-new[cats==7][0])*(inv[cats==6][0]-inv[cats==7][0])<0
    print('synthetic parity, inverse order and mass checks passed',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seed',type=int,choices=(57,163),required=True)
    seed=ap.parse_args().seed
    verify()
    data=S.build_windows(replication_panel=True)
    for mode in ('plain','mean','inverse'):
        stats=[0,0]
        def report(net,data):
            net.eval(); p=targets(net,data['test'],data['pb_lens'])
            print(f'seed={seed} arm={mode} eligible_changed={stats} rows={len(p[1])} bytes={p[2]} bpb={bpb(p,1):.8f}',flush=True)
        payload=dict(data)
        if mode!='plain': payload['weight_rule']=direct(mode,stats)
        S.run_arm(S.ARMS_12L[0]._replace(steps=108),seed,payload,after_train=report)
        if mode!='plain': assert stats[1]>0
