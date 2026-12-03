"""Round-22 Exact-CRN 1-Pass Inkling Mechanism Decomposition & K2-Stacking Study on `ls_nonargs`.

Follows Round-21's turning-point discovery (`M2_ls30`: `-0.06452` MAP BPB vs `G1` `3/3`, `syn=2.5371`,
`cpy=3.1255`, `all=3.0481 < G1 3.0587`; `M3_ls45` turns up on `cpy` and `all`, loses `s=303` to `M2`).
Tests 7 arms x 3 seeds `[101, 202, 303]` (strictly `/data/train` + `/data/train/extra/*`, ZERO `/data/dev`):

  - N0_M2_ls30:         Round-21 winner (`ls_nonargs=0.30`, `ann_start=0.70, ann_min=0.55`)
  - N1_w_nonargs_70:    PURE WEIGHT-SCALING CONTROL (`eps=0`, multiply all non-arg weights `lut[:6]` by `0.70`)
                        -> isolates how much of `M2_ls30` is `(1-eps)` weight scaling vs `KL(Unif||p)` regularization
  - N2_ls15_k2:         `ls_nonargs=0.15` + `K2` (`ann_start=0.60, ann_min=0.25`)
  - N3_ls25_k2:         `ls_nonargs=0.25` + `K2` (`ann_start=0.60, ann_min=0.25`)
  - N4_ls30_k2:         `ls_nonargs=0.30` + `K2` (`ann_start=0.60, ann_min=0.25`)
  - N5_kl_unif_15_ce1:  DECOUPLED `1.0 * CE(z,y) + 0.15 * KL(Unif || p)` on non-args (`cat < 6`):
                        exact O(N*D) formula: `CE(z,y) + 0.15 * (logsumexp(z) - mean_v z_v)`
                        (tests pure logit-margin regularizer WITHOUT attenuating true-token CE gradient)
  - N6_ls_ramp_05_30:   Linearly ramp `ls_nonargs` `0.05 -> 0.30` with `frac` (`0 -> 1`) + `K2`
"""

import math
import multiprocessing as mp
import pickle
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/workspace/group_b_phase3")
import run_phase3_round4 as R4
from run_phase3_round5 import SWEET_W48
from run_phase3_round6 import _EpochDeck, _crop_doc_window
from run_phase3_round11 import _BiasedWrapper, _compute_train_prior
from run_phase3_round17 import _collect_doc_logits, _eval_cached, _combine_folds
from run_phase3_round18 import _fit_inv_tau_unclipped, _fit_joint_tau_db_l2


def _run_arm_seed(task):
    arm_name, cfg, seed = task
    ts = time.time()
    train_docs = R4._G_DATA["train"]
    val_docs = R4._G_DATA["val"]
    extra_docs = R4._G_DATA["pools"]["gold7_bal"]

    steps, B, T = 180, 1, 512
    base_lut = SWEET_W48.copy()
    base_lut[6] = 3.00
    base_lut[7] = 1.20
    nonarg_scale = float(cfg.get("nonarg_scale", 1.0))
    if nonarg_scale != 1.0:
        base_lut[:6] *= nonarg_scale

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 30000)
    deck_rng = np.random.default_rng(seed + 90000)
    train_deck = _EpochDeck(len(train_docs), deck_rng)
    extra_deck = _EpochDeck(len(extra_docs), deck_rng)

    base = R4.Inkling1PassMini(vocab=4096, d=96, n_layers=4, n_heads=4, win=64)
    init_b = _compute_train_prior(train_docs, 4096, mode="logodds", scale=0.50)
    model = _BiasedWrapper(base, init_b, learnable=True)
    opt = torch.optim.AdamW(
        [
            {"params": list(base.parameters()), "weight_decay": 0.05},
            {"params": [model.head_bias], "weight_decay": 0.0},
        ],
        lr=4e-3,
        betas=(0.9, 0.95),
    )

    ls_start = float(cfg.get("ls_start", cfg.get("ls_nonargs", 0.0)))
    ls_end = float(cfg.get("ls_end", ls_start))
    kl_unif = float(cfg.get("kl_unif", 0.0))
    ann_start = float(cfg.get("ann_start", 0.70))
    ann_min = float(cfg.get("ann_min", 0.55))

    for step in range(steps):
        frac = step / float(steps)
        if frac < 0.10:
            lr_m = (step + 1) / float(max(1, int(0.10 * steps)))
        elif frac < 0.70:
            lr_m = 1.0
        else:
            lr_m = max(0.05, 1.0 - 0.95 * (frac - 0.70) / 0.30)
        for pg in opt.param_groups:
            pg["lr"] = 4e-3 * lr_m

        if frac < 0.70:
            pe = 0.50
        elif frac < 0.85:
            pe = 0.50 * (1.0 - (frac - 0.70) / 0.15)
        else:
            pe = 0.0

        use_extra = (pe > 0.0 and rng.random() < pe)
        docs_cur = extra_docs if use_extra else train_docs
        deck_cur = extra_deck if use_extra else train_deck

        di = deck_cur.pop_one()
        best_sc = -1.0
        best_win = None
        for _ in range(3):
            s_c, c_c, dens = _crop_doc_window(docs_cur[di], rng, T)
            if dens > best_sc:
                best_sc = dens
                best_win = (s_c, c_c)
        seq, cat = best_win

        lut = base_lut.copy()
        if frac >= ann_start:
            span = max(1e-6, 1.0 - ann_start)
            a_m = 1.0 - (1.0 - ann_min) * min(1.0, (frac - ann_start) / span)
            lut[:6] *= a_m

        xb = torch.from_numpy(seq[:-1].astype(np.int64)).unsqueeze(0)
        yb = torch.from_numpy(seq[1:].astype(np.int64)).unsqueeze(0)
        cb = cat[1:][None, :]
        wb = torch.from_numpy(lut[np.minimum(cb, len(lut) - 1)].astype(np.float32))
        ls_mask = torch.from_numpy(cb < 6)

        ls_cur = ls_start + (ls_end - ls_start) * frac

        model.train()
        logits = model(xb)
        flat_z = logits.view(-1, logits.size(-1))
        flat_y = yb.view(-1)
        per_tok = F.cross_entropy(flat_z, flat_y, reduction="none").view(B, T)

        if ls_cur > 0.0:
            eps_m = torch.where(ls_mask, torch.full((B, T), ls_cur), torch.zeros((B, T)))
            z_y = flat_z.gather(1, flat_y[:, None]).view(B, T)
            z_mean = flat_z.mean(dim=-1).view(B, T)
            per_tok = per_tok + eps_m * (z_y - z_mean)

        if kl_unif > 0.0:
            kl_m = torch.where(ls_mask, torch.full((B, T), kl_unif), torch.zeros((B, T)))
            lse = torch.logsumexp(flat_z, dim=-1).view(B, T)
            z_mean = flat_z.mean(dim=-1).view(B, T)
            # KL(Unif || p) = logsumexp(z) - mean(z) - log(V) (const log(V) omitted)
            per_tok = per_tok + kl_m * (lse - z_mean)

        loss = (per_tok * wb).sum() / wb.sum().clamp(min=1.0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    c_val = _collect_doc_logits(model, val_docs, T=T)
    c_A, c_B = c_val[:30], c_val[30:]
    raw = _combine_folds(_eval_cached(c_B, 1.0, None), _eval_cached(c_A, 1.0, None))

    def _stack_args_logits(cs):
        zs, ys = [], []
        for lg, yb, cb, _ in cs:
            m = (cb == 6) | (cb == 7)
            if m.any():
                zs.append(lg[m])
                ys.append(yb[m])
        return torch.cat(zs, dim=0), torch.cat(ys, dim=0)

    ZA, YA = _stack_args_logits(c_A)
    ZB, YB = _stack_args_logits(c_B)
    tau_A = _fit_inv_tau_unclipped(ZA, YA)
    tau_B = _fit_inv_tau_unclipped(ZB, YB)
    cal_tau = _combine_folds(_eval_cached(c_B, tau_A, None), _eval_cached(c_A, tau_B, None))
    mA_b, mA_db = _fit_joint_tau_db_l2(ZA, YA, l2_sum_weight=2.0)
    mB_b, mB_db = _fit_joint_tau_db_l2(ZB, YB, l2_sum_weight=2.0)
    cal_map = _combine_folds(_eval_cached(c_B, mA_b, mA_db), _eval_cached(c_A, mB_b, mB_db))

    c_tr = _collect_doc_logits(model, train_docs[:30], T=T)
    tr_ev = _eval_cached(c_tr, 1.0, None)
    seen_args = (tr_ev["nll_args"] / math.log(2.0)) / max(1, tr_ev["b_args"])

    return {
        "arm": arm_name,
        "seed": seed,
        "raw": raw,
        "cal_tau": cal_tau,
        "cal_map": cal_map,
        "tau_mean": 0.5 * (tau_A + tau_B),
        "mem_gap": raw["args"] - seen_args,
        "wall": time.time() - ts,
    }


def main():
    arms = [
        ("N0_M2_ls30",        {"ls_nonargs": 0.30, "ann_start": 0.70, "ann_min": 0.55}),
        ("N1_w_nonargs_70",   {"ls_nonargs": 0.00, "nonarg_scale": 0.70, "ann_start": 0.70, "ann_min": 0.55}),
        ("N2_ls15_k2",        {"ls_nonargs": 0.15, "ann_start": 0.60, "ann_min": 0.25}),
        ("N3_ls25_k2",        {"ls_nonargs": 0.25, "ann_start": 0.60, "ann_min": 0.25}),
        ("N4_ls30_k2",        {"ls_nonargs": 0.30, "ann_start": 0.60, "ann_min": 0.25}),
        ("N5_kl_unif_15_ce1", {"ls_nonargs": 0.00, "kl_unif": 0.15, "ann_start": 0.70, "ann_min": 0.55}),
        ("N6_ls_ramp_05_30",  {"ls_start": 0.05, "ls_end": 0.30, "ann_start": 0.60, "ann_min": 0.25}),
    ]
    seeds = [101, 202, 303]
    tasks = [(name, cfg, s) for name, cfg in arms for s in seeds]
    print(f"Running Round-22 ({len(arms)} arms x 3 seeds = {len(tasks)} exact-CRN runs)...", flush=True)
    rows = []
    with mp.Pool(2, initializer=R4._init_worker) as pool:
        for r in pool.imap_unordered(_run_arm_seed, tasks):
            rows.append(r)
            print(
                f"  [{len(rows):2d}/{len(tasks)}] {r['arm']:20s} s={r['seed']} "
                f"raw={r['raw']['args']:.5f} tau={r['cal_tau']['args']:.5f} "
                f"map={r['cal_map']['args']:.5f} mg={r['mem_gap']:+.3f} ({r['wall']:.1f}s)",
                flush=True,
            )

    by_arm = {name: [] for name, _ in arms}
    for r in rows:
        by_arm[r["arm"]].append(r)
    for name in by_arm:
        by_arm[name].sort(key=lambda x: x["seed"])

    n0_raw = [x["raw"]["args"] for x in by_arm["N0_M2_ls30"]]
    n0_tau = [x["cal_tau"]["args"] for x in by_arm["N0_M2_ls30"]]
    n0_map = [x["cal_map"]["args"] for x in by_arm["N0_M2_ls30"]]

    print("\n=== ROUND-22 3-SEED SUMMARY (vs N0_M2_ls30 | RAW + 2-FOLD CV INV_TAU + 2-FOLD CV J8 MAP mu=2.0) ===", flush=True)
    for name, _ in arms:
        rs = by_arm[name]
        v_raw = [x["raw"]["args"] for x in rs]
        v_tau = [x["cal_tau"]["args"] for x in rs]
        v_map = [x["cal_map"]["args"] for x in rs]
        v_syn = [x["cal_map"]["syn"] for x in rs]
        v_cpy = [x["cal_map"]["cpy"] for x in rs]
        v_all = [x["cal_map"]["all"] for x in rs]
        v_mg = [x["mem_gap"] for x in rs]
        v_tm = [x["tau_mean"] for x in rs]
        dr = [v_raw[i] - n0_raw[i] for i in range(3)]
        dt = [v_tau[i] - n0_tau[i] for i in range(3)]
        dm = [v_map[i] - n0_map[i] for i in range(3)]
        print(
            f"  {name:20s} raw={np.mean(v_raw):.5f}({np.mean(dr):+.5f} {sum(x<0 for x in dr)}/3) "
            f"| tau={np.mean(v_tau):.5f}({np.mean(dt):+.5f} {sum(x<0 for x in dt)}/3) "
            f"| map={np.mean(v_map):.5f}({np.mean(dm):+.5f} {sum(x<0 for x in dm)}/3) "
            f"| syn={np.mean(v_syn):.4f} cpy={np.mean(v_cpy):.4f} all={np.mean(v_all):.4f} "
            f"tau*={np.mean(v_tm):.3f} mg={np.mean(v_mg):+.3f}",
            flush=True,
        )

    out_p = "/workspace/group_b_phase3/ablation_round22_results.pkl"
    with open(out_p, "wb") as f:
        pickle.dump(rows, f)


if __name__ == "__main__":
    main()
