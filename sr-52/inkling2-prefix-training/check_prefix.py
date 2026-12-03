"""Compare short and long input while matching every supervised training position."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'inkling2-gap-context'))
from study import S, matched
import numpy as np
import torch
from torch.nn import functional as F


def run(seed, confirm):
    data = S.build_windows(T=192, replication_panel=not confirm, independent_panel=confirm)
    dense = S.TR.build_dense_targets
    def supervised(ids, cats, eligible, eos):
        if ids.shape[1] == 96:
            return dense(ids, cats, eligible, eos)
        assert ids.shape[1] == 192
        mask = eligible.copy()
        mask[:, :112] = False
        y, tag, valid = dense(ids, cats, mask, eos)
        sy, stag, sv = dense(ids[:,96:], cats[:,96:], eligible[:,:96], eos)
        assert np.array_equal(valid.reshape(-1,192)[:,96:], sv.reshape(-1,96))
        assert np.array_equal(y[valid], sy[sv]) and np.array_equal(tag[valid], stag[sv])
        return y, tag, valid

    S.TR.build_dense_targets = supervised
    try:
        for length in (96,192):
            payload = dict(data, train_wins=[(ids[-length:], tags[-length:]) for ids,tags in data['train_wins']])
            @torch.no_grad()
            def report(net, payload):
                net.eval()
                for ctx, (x,y,nbytes) in zip((96,192), matched(net, payload['test'], payload['pb_lens'])):
                    score = F.cross_entropy(x, y, reduction='sum').item()/(np.log(2)*nbytes)
                    print(f'seed={seed} train_T={length} test_T={ctx} targets={len(y)} bytes={nbytes} bpb={score:.8f}', flush=True)
            S.run_arm(S.ARMS_12L[0]._replace(steps=108), seed, payload, after_train=report)
    finally:
        S.TR.build_dense_targets = dense


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--confirm', action='store_true')
    args = p.parse_args()
    run(args.seed, args.confirm)
