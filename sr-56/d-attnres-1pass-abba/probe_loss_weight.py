"""Train-only CPU pilot: does doubling argument-byte loss transfer to other repos?

Matched 1-pass Inkling models, windows and update counts. This is a short-byte-window
proxy, not the dev benchmark. Nothing from the dataset or fits is written to disk.
"""
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from check_train_args import windows, measure, t


def split_samples():
    groups = [[], []]
    repos = [set(), set()]
    # Partition by repo, rather than adjacent examples from the same repo.
    with gzip.open('/data/train/sessions.jsonl.gz', 'rt', encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            repo = row.get('repo_key') or row.get('repo')
            if not repo:
                continue
            h = hashlib.sha256(repo.encode()).digest()
            group = int(h[0] % 4 == 0)
            if len(groups[group]) >= (32, 24)[group]:
                continue
            item = next(windows(row['text'], 128), None)
            if item is not None:
                groups[group].append(item)
                repos[group].add(repo)
            if len(groups[0]) == 32 and len(groups[1]) == 24:
                break
    assert len(groups[0]) == 32 and len(groups[1]) == 24 and repos[0].isdisjoint(repos[1])
    return *groups, list(map(len, repos))


def fit_model(data, seed, weight, shift=False, vocab=256, midpoint=None, reset=False, target_masks=None,
              accumulate=1, window_scales=None, after_update=None):
    assert accumulate >= 1 and len(data) % accumulate == 0
    cfg = dict(t.M.CONFIG, loop_num_passes=1, checkpoint_loop=False, vocab=vocab, hidden=32, inter=48,
               layers=7, loop_start=3, loop_end=6, heads=2, kv_heads=1, head_dim=16, d_rel=4,
               rel_extent=64, sliding_window_size=64, seq_len=128 if midpoint is None else 2*midpoint)
    model = t.M.Inkling2Mini(cfg); model.init_weights(seed); t.freeze_unused(model)
    opt = t.MuonH(model)
    for i, (ids, start) in enumerate(data):
        cu = torch.tensor([0,midpoint,len(ids)] if reset else [0,len(ids)], dtype=torch.int32)
        z = model.lm_head(model.hidden(ids, cu).float())
        per_byte = F.cross_entropy(z[:-1], ids[1:], reduction='none')
        weights = torch.ones_like(per_byte)
        if target_masks is None:
            weights[start-1:] = weight
        else:
            mask = target_masks[i]
            assert mask.dtype == torch.bool and mask.shape == weights.shape
            weights[mask] = weight
        if shift:
            weights = weights.roll(len(weights)//2)
        if midpoint is not None:
            assert len(ids) == 2*midpoint
            weights[midpoint-1] = 0  # same excluded boundary target with or without reset
        loss = (weights * per_byte).sum() / weights.sum()
        if accumulate != 1 or window_scales is not None:
            loss = loss * (1./accumulate if window_scales is None else window_scales[i])
        loss.backward()
        if (i+1) % accumulate:
            continue
        # Linear decay over the final half of optimizer updates.
        factor = min(1., (len(data)-i-1+accumulate) / (len(data)/2))
        opt.step(.01*factor, .004*factor); model.zero_grad(set_to_none=True)
        if after_update is not None:
            after_update((i+1)//accumulate, model)
    return model


def fit(data, probe, seed, weight):
    return measure(fit_model(data, seed, weight), probe)


def main():
    torch.set_num_threads(1)
    data, probe, repo_counts = split_samples()
    paired = []
    for seed in (5605, 5606, 5607):
        order = torch.randperm(len(data), generator=torch.Generator().manual_seed(seed)).tolist()
        ordered = [data[i] for i in order]
        a, b = (fit(ordered, probe, seed, w) for w in (1., 2.))
        assert math.isfinite(a) and math.isfinite(b)
        paired.append(b-a)
        print(json.dumps(dict(seed=seed, uniform_bpb=a, double_arg_bpb=b, delta=b-a)), flush=True)
    print(json.dumps(dict(fit_sessions=len(data), probe_sessions=len(probe), repo_counts=repo_counts,
                          probe_bytes=sum(len(ids)-start for ids,start in probe), mean_paired_delta=sum(paired)/len(paired))))


if __name__ == '__main__':
    main()
