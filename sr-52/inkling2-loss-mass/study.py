"""Separate loss normalization from changes to batch composition."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'inkling2-static-temperature'))
from probe import S, targets, bpb
import numpy as np


def run(seed, arms, confirm):
    data = S.build_windows(replication_panel=not confirm, independent_panel=confirm)
    wins = data['train_wins']
    rng = np.random.default_rng(seed + 900)
    draws = np.stack([rng.integers(0,len(wins),size=4) for _ in range(108)])
    weights = np.array([.11,.04,.28,.20,.28,.36,1.,1.,.36],dtype=np.float32)
    masses = []
    for batch in draws:
        ids,tags = (np.stack([wins[i][j] for i in batch]) for j in (0,1))
        elig = np.ones_like(tags,dtype=bool)
        elig[:,:16] = False
        _,cats,valid = S.TR.build_dense_targets(ids,tags,elig,data['eos_id'])
        masses.append(float((weights[cats] * valid.astype(np.float32)).sum()))
    masses = np.array(masses)
    assert masses.min() > 0
    scale = masses / masses.mean()
    rng = np.random.default_rng(5223)
    shuffled = np.concatenate([rng.permutation(g) for g in scale.reshape(-1,4)])
    assert np.array_equal(np.sort(scale.reshape(-1,4),axis=1),np.sort(shuffled.reshape(-1,4),axis=1))
    print(f'seed={seed} role_mass_mean={masses.mean():.5f} scale_range={scale.min():.5f},{scale.max():.5f}',flush=True)
    for name,s in [('plain',np.ones_like(scale)),('aligned',scale),('permuted',shuffled)]:
        if name not in arms:
            continue
        def report(net, payload):
            net.eval()
            p = targets(net,payload['test'],payload['pb_lens'])
            print(f'seed={seed} arm={name} bpb={bpb(p,1):.8f} targets={len(p[1])} bytes={p[2]}',flush=True)
        S.run_arm(S.ARMS_12L[0]._replace(steps=108),seed,
                  dict(data,batch_schedule=draws,role_mass=masses,loss_scale=s),after_train=report)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--arms',nargs='+',choices=['plain','aligned','permuted'],default=['plain','aligned','permuted'])
    p.add_argument('--confirm',action='store_true')
    args=p.parse_args()
    run(args.seed,args.arms,args.confirm)
