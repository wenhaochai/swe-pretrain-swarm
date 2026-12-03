"""Rebatch the same window occurrences to stabilize per-update argument exposure."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'inkling2-static-temperature'))
from probe import S, targets, bpb
import numpy as np


def schedules(data, seed):
    ids, tags = [np.stack([w[i] for w in data['train_wins']]) for i in (0, 1)]
    elig = np.ones_like(tags, dtype=bool)
    elig[:, :16] = False
    y, cats, valid = S.TR.build_dense_targets(ids, tags, elig, data['eos_id'])
    arg = valid & np.isin(cats, (6, 7))
    count = arg.reshape(ids.shape).sum(1)
    nbytes = (arg * data['pb_lens'][y]).reshape(ids.shape).sum(1)
    rng = np.random.default_rng(seed + 900)
    plain = np.stack([rng.integers(0, len(count), size=4) for _ in range(108)])
    permuted = count[np.random.default_rng(5221).permutation(len(count))]
    for arm, labels in [('plain',None), ('balanced',count), ('shuffled',permuted)]:
        order = plain.copy()
        rng = np.random.default_rng(seed + 5222)
        for group in order.reshape(-1,4,4):
            if labels is None:
                continue
            draws = group.flatten()
            sorted_draws = draws[np.argsort(labels[draws],kind='stable')].reshape(4,4)
            sorted_draws[1::2] = sorted_draws[1::2,::-1].copy()
            group[:] = sorted_draws.T[rng.permutation(4)]
        assert np.array_equal(np.sort(order.reshape(-1,16),axis=1),np.sort(plain.reshape(-1,16),axis=1))
        assert nbytes[order].sum() == nbytes[plain].sum()
        print(f'arm={arm} train_args={count[order].sum()} bytes={nbytes[order].sum()} '
              f'batch_count_sd={count[order].sum(1).std():.4f}',flush=True)
        yield arm, order


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--arms',nargs='+',default=['plain','balanced','shuffled'])
    args = p.parse_args()
    data = S.build_windows(replication_panel=True)
    for arm, order in schedules(data,args.seed):
        if arm not in args.arms:
            continue
        def report(net, payload):
            net.eval()
            panel = targets(net,payload['test'],payload['pb_lens'])
            print(f'seed={args.seed} arm={arm} bpb={bpb(panel,1):.8f} targets={len(panel[1])} bytes={panel[2]}',flush=True)
        S.run_arm(S.ARMS_12L[0]._replace(steps=108),args.seed,dict(data,batch_schedule=order),after_train=report)
