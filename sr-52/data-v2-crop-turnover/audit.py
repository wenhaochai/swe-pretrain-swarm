"""Audit exact >T crop repeat rates inside 15m and 60m v2 schedules under stock win_jitter=0 vs win_jitter=1."""
from collections import Counter
import importlib.util
import json
from pathlib import Path
import numpy as np

ref=Path(__file__).resolve().parents[1]/'data-v2-control15/recipe/train.py'
spec=importlib.util.spec_from_file_location('v2_train',ref)
tr=importlib.util.module_from_spec(spec); spec.loader.exec_module(tr)


def extra_prob(t_frac: float) -> float:
    if t_frac >= 0.76 or t_frac < 0.25:
        return 0.0
    if t_frac < 0.30:
        return 0.30 * (t_frac - 0.25) / 0.05
    if t_frac >= 0.58:
        return max(0.0, 0.30 * (1.0 - (t_frac - 0.58) / 0.18))
    return 0.30


def simulate(off, meta, seed: int, total_steps: int, jitter: bool):
    n = len(off)
    rng = np.random.default_rng(seed + 5208)
    ph = rng.integers(2**62, size=n)
    hv = rng.integers(2**62, size=n)
    shards = rng.integers(16, size=n)
    hold = set(tr.pick_unseen_holdout_docs(off, meta, ph, 160, seed, 32768, prefer_res1=True))
    p_inc, rid, st = tr.compute_selection_plan(off, meta, ph, hold, 32768, True, 0.75, 0.50, 0.16, 0.22)
    assert all(st[k] for k in ('use_inst', 'use_repo', 'use_res'))
    rs = tr.GoldenEpochResampler(p_inc, rid, hold, seed + 777, force_one_per_repo=True)
    layer_windows = [-1 if (li % 6) == 3 else 1024 for li in range(12)]
    cache = {}

    def pack_fn(T_s: int, ep: int):
        if (T_s, ep) not in cache:
            cache[(T_s, ep)] = tr.pack_epoch_sharded_bins(
                off, T_s, shards, 16, rs, hv,
                one_win_per_sess=True, ctx_warmup=min(8192, T_s // 4),
                epoch=ep, layer_windows=layer_windows, win_jitter=jitter, adaptive_multi_win=False,
            )
        return cache[(T_s, ep)]

    def perm_for(T_s: int, B_s: int, ep: int):
        _, bounds, costs = pack_fn(T_s, ep)
        return tr.build_serpentine_workmatched_perm(bounds, costs, B_s, B_s // 8, 64, seed + 1000, ep)

    stages = [(16384, 16, 0.12), (32768, 8, 0.65), (32768, 8, 2.0)]
    cur_idx = 0
    cur_T, cur_B, cur_end = stages[0]
    ep = 0
    perm = perm_for(cur_T, cur_B, ep)
    n_ep_steps = max(1, len(perm) // cur_B)
    pos = 0
    init_ep, init_pos, stage_steps = 0, 0, 0
    ex_rng = np.random.default_rng(seed + 4242)

    long_sess_visits = Counter()
    long_crop_visits = Counter()
    max_ep_seen = 0
    long_draws = 0
    extra_skipped = 0

    for step in range(1, total_steps + 1):
        stage_steps += 1
        t_frac = (step - 0.5) / float(total_steps)
        p_ex = extra_prob(t_frac)
        if pos >= n_ep_steps:
            ep += 1
            pos = 0
            perm = perm_for(cur_T, cur_B, ep)
            n_ep_steps = max(1, len(perm) // cur_B)
        max_ep_seen = max(max_ep_seen, ep)
        bins = pack_fn(cur_T, ep)[0]
        base = pos * cur_B
        for j in range(cur_B):
            if p_ex > 0.0 and ex_rng.random() < p_ex:
                extra_skipped += 1
                continue
            b_idx = int(perm[base + j])
            for s_idx, a_lo, a_hi, _ in bins[b_idx]:
                if s_idx >= 0 and (off[s_idx, 1] - off[s_idx, 0]) > cur_T:
                    long_draws += 1
                    long_sess_visits[(cur_T, s_idx)] += 1
                    long_crop_visits[(cur_T, s_idx, a_lo, a_hi)] += 1
        pos += 1
        t_next = step / float(total_steps)
        if cur_idx + 1 < len(stages) and t_next >= cur_end:
            rem = stage_steps
            c_ep, c_pos = init_ep, init_pos
            while rem > 0:
                n_b = len(pack_fn(cur_T, c_ep)[0])
                n_pad = ((max(cur_B, n_b) + cur_B - 1) // cur_B) * cur_B
                n_st = max(1, n_pad // cur_B)
                avail = n_st - c_pos
                if rem < avail:
                    c_pos += rem
                    frac_next = c_pos / float(n_st)
                    break
                rem -= avail
                c_ep += 1
                c_pos = 0
            else:
                n_b = len(pack_fn(cur_T, c_ep)[0])
                n_pad = ((max(cur_B, n_b) + cur_B - 1) // cur_B) * cur_B
                frac_next = 0.0
            cur_idx += 1
            cur_T, cur_B, cur_end = stages[cur_idx]
            ep = c_ep
            perm = perm_for(cur_T, cur_B, ep)
            n_ep_steps = max(1, len(perm) // cur_B)
            pos = min(n_ep_steps - 1, max(0, int(round(frac_next * n_ep_steps))))
            init_ep, init_pos, stage_steps = ep, pos, 0

    sess_repeat_draws = sum(v - 1 for v in long_sess_visits.values() if v > 1)
    exact_crop_repeat_draws = sum(v - 1 for v in long_crop_visits.values() if v > 1)
    return dict(
        max_epoch=max_ep_seen,
        long_draws=long_draws,
        extra_skipped=extra_skipped,
        sess_repeat_draws=sess_repeat_draws,
        exact_crop_repeat_draws=exact_crop_repeat_draws,
        sess_repeat_share=sess_repeat_draws / max(1, long_draws),
        exact_crop_repeat_share=exact_crop_repeat_draws / max(1, long_draws),
        ep0_bins_32k=len(pack_fn(32768, 0)[0]),
    )


def main():
    off = np.load('/data/train/offsets.npy', allow_pickle=False)
    meta, _, err = tr.AsyncMetadataScanner('/data/train', len(off), timeout_s=900.0).join()
    assert meta is not None, err
    for total_steps, label in ((1315, '15m_1315'), (6675, '60m_6675')):
        for seed in (0, 57, 149):
            a = simulate(off, meta, seed, total_steps, False)
            b = simulate(off, meta, seed, total_steps, True)
            assert a['max_epoch'] == b['max_epoch'] and a['ep0_bins_32k'] == b['ep0_bins_32k'] and a['long_draws'] == b['long_draws']
            rel_cut = 1.0 - (b['exact_crop_repeat_share'] / max(1e-12, a['exact_crop_repeat_share']))
            print(json.dumps(dict(horizon=label, seed=seed, stock=a, jitter=b, rel_repeat_reduction=rel_cut)), flush=True)


if __name__ == '__main__':
    main()
