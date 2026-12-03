"""Round-20 Exact-CRN 1-Pass Inkling Dose-Response + Mechanism + Stacking Study on K5 (`ls_nonargs`).

Following Round-19's massive breakthrough (`K5_G1_ls_nonargs05`: -0.11092 raw 3/3, -0.05952 tau 3/3,
-0.04387 AFTER exact J8 MAP CV 3/3!), maps the full dose-response, tests mechanism controls, and
checks stacking with `K2_ann25_s60` across 3 seeds [101, 202, 303] (strictly `/data/train` +
`/data/train/extra/*`, ZERO `/data/dev` reads, 0 repo overlap).

Arms:
  - L0_K5_ls05:          exact K5 (`eps=0.05` on non-args `cat<6` only, `G1` `ann55`)
  - L1_ls02:             gentler `eps=0.02` on non-args only
  - L2_ls10:             stronger `eps=0.10` on non-args only
  - L3_ls15:             strong `eps=0.15` on non-args only (check inverted-U turning point)
  - L4_ls05_alltok:      mechanism control: `eps=0.05` on ALL tokens (including `<tool_args>`)
  - L5_ls05_ann25_s60:   stacking test: `eps=0.05` on non-args + `K2` (`ann_start=0.60, ann_min=0.25`)
  - L6_ls10_ann25_s60:   stacking test: `eps=0.10` on non-args + `K2` (`ann_start=0.60, ann_min=0.25`)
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

    ann_start = cfg["ann_start"]
    ann_min = cfg["ann_min"]
    ls_nonargs = cfg["ls_nonargs"]
    ls_args = cfg["ls_args"]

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
        is_args = torch.from_numpy((cb == 6) | (cb == 7))

        model.train()
        logits = model(xb)
        flat_z = logits.view(-1, logits.size(-1))
        flat_y = yb.view(-1)
        per_tok = F.cross_entropy(flat_z, flat_y, reduction="none").view(B, T)

        if ls_nonargs > 0.0 or ls_args > 0.0:
            eps_m = torch.where(is_args, torch.full((B, T), float(ls_args)), torch.full((B, T), float(ls_nonargs)))
            z_mean = flat_z.mean(dim=-1).view(B, T)
            z_y = flat_z.gather(1, flat_y[:, None]).view(B, T)
            # Exact algebraic identity: (1-eps)*CE + eps*unif_nll == CE + eps*(z_y - z_mean)
            per_tok = per_tok + eps_m * (z_y - z_mean)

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
    base_cfg = {"ann_start": 0.70, "ann_min": 0.55, "ls_nonargs": 0.05, "ls_args": 0.0}
    arms = [
        ("L0_K5_ls05", dict(base_cfg)),
        ("L1_ls02", {**base_cfg, "ls_nonargs": 0.02}),
        ("L2_ls10", {**base_cfg, "ls_nonargs": 0.10}),
        ("L3_ls15", {**base_cfg, "ls_nonargs": 0.15}),
        ("L4_ls05_alltok", {**base_cfg, "ls_nonargs": 0.05, "ls_args": 0.05}),
        ("L5_ls05_ann25_s60", {**base_cfg, "ls_nonargs": 0.05, "ann_start": 0.60, "ann_min": 0.25}),
        ("L6_ls10_ann25_s60", {**base_cfg, "ls_nonargs": 0.10, "ann_start": 0.60, "ann_min": 0.25}),
    ]
    seeds = [101, 202, 303]
    tasks = [(name, cfg, s) for name, cfg in arms for s in seeds]
    print(f"Running Round-20 ({len(arms)} arms x 3 seeds = {len(tasks)} exact-CRN runs)...", flush=True)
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

    l0_raw = [x["raw"]["args"] for x in by_arm["L0_K5_ls05"]]
    l0_tau = [x["cal_tau"]["args"] for x in by_arm["L0_K5_ls05"]]
    l0_map = [x["cal_map"]["args"] for x in by_arm["L0_K5_ls05"]]

    print("\n=== ROUND-20 3-SEED SUMMARY (vs L0_K5_ls05 | RAW + 2-FOLD CV INV_TAU + 2-FOLD CV J8 MAP mu=2.0) ===", flush=True)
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
        dr = [v_raw[i] - l0_raw[i] for i in range(3)]
        dt = [v_tau[i] - l0_tau[i] for i in range(3)]
        dm = [v_map[i] - l0_map[i] for i in range(3)]
        print(
            f"  {name:20s} raw={np.mean(v_raw):.5f}({np.mean(dr):+.5f} {sum(x<0 for x in dr)}/3) "
            f"| tau={np.mean(v_tau):.5f}({np.mean(dt):+.5f} {sum(x<0 for x in dt)}/3) "
            f"| map={np.mean(v_map):.5f}({np.mean(dm):+.5f} {sum(x<0 for x in dm)}/3) "
            f"| syn={np.mean(v_syn):.4f} cpy={np.mean(v_cpy):.4f} all={np.mean(v_all):.4f} "
            f"tau*={np.mean(v_tm):.3f} mg={np.mean(v_mg):+.3f}",
            flush=True,
        )

    out_p = "/workspace/group_b_phase3/ablation_round20_results.pkl"
    with open(out_p, "wb") as f:
        pickle.dump(rows, f)


if __name__ == "__main__":
    main()
