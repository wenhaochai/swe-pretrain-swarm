"""Round-19 Exact-CRN 1-Pass Inkling Training-Time Discovery on top of G1 (K0..K6).

Tests 6 genuinely novel, zero-hardcoding Group B training-time hypotheses strictly ON TOP OF
our Round-16 all-time training champion G1 (`ArgsLogOdds-LSE0 s=0.50, w_syn=3.00, w_cpy=1.20,
ann55 [0.70->1.00], Z2 k=3`) across 3 seeds [101, 202, 303] (0 repo overlap, strictly `/data/train`
+ `/data/train/extra/*`, ZERO `/data/dev` reads).

CRITICAL SCIENTIFIC RIGOR: Evaluates EVERY arm BOTH raw (`unseen_args`, `syn`, `cpy`, `mem_gap`)
AND after zero-leakage 2-fold repo-disjoint CV calibration (`inv_tau + EB(0.50, 1.0)`) so we
immediately separate true representation gains from temperature-only shifts!

Arms:
  - K0_G1_ctrl:            exact G1 (s=0.50, ann_start=0.70, ann_min=0.55)
  - K1_G1_ann35:           stronger cooldown non-args anneal (0.70->1.00, min=0.35)
  - K2_G1_ann25_s60:       earlier + stronger cooldown non-args anneal (0.60->1.00, min=0.25)
  - K3_G1_focal25_args:    online detached focal reweighting (1 - p_t)^0.25 on <tool_args> (mean-1 norm)
  - K4_G1_zloss1e-4:       mild logit Z-loss 1e-4 * mean(lse(z)^2) to stop logit-norm drift
  - K5_G1_ls_nonargs05:    label smoothing eps=0.05 on non-args (cat<6) ONLY, exact CE on <tool_args>
  - K6_G1_logodds75:       stronger ArgsLogOdds-LSE0 init (scale=0.75 vs 0.50)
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


def _fit_inv_tau_wide(cached):
    inv_taus = np.linspace(0.55, 1.25, 71)
    best_t = 1.0
    best_nll = float("inf")
    for itau in inv_taus:
        tot = 0.0
        for logits, yb, cb, _ in cached:
            m = (cb == 6) | (cb == 7)
            if not m.any():
                continue
            tot += float(F.cross_entropy(logits[m] * float(itau), yb[m], reduction="sum").item())
        if tot < best_nll:
            best_nll = tot
            best_t = float(itau)
    return best_t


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
    init_b = _compute_train_prior(train_docs, 4096, mode="logodds", scale=cfg["logodds_scale"])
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
    focal_gamma = cfg["focal_gamma"]
    zloss_w = cfg["zloss_w"]
    ls_nonargs = cfg["ls_nonargs"]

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

        if ls_nonargs > 0.0:
            logp = F.log_softmax(flat_z, dim=-1)
            unif_nll = (-logp.mean(dim=-1)).view(B, T)
            non_m = (~is_args).float()
            per_tok = per_tok * (1.0 - ls_nonargs * non_m) + unif_nll * (ls_nonargs * non_m)

        if focal_gamma > 0.0 and bool(is_args.any()):
            with torch.no_grad():
                pt = torch.exp(-per_tok.detach()).clamp(0.0, 0.999)
                fm = ((1.0 - pt).clamp(min=0.05)) ** focal_gamma
                fm_args = fm[is_args]
                fm_norm = fm / fm_args.mean().clamp(min=1e-4)
                wb = torch.where(is_args, wb * fm_norm, wb)

        loss = (per_tok * wb).sum() / wb.sum().clamp(min=1.0)
        if zloss_w > 0.0:
            lse = torch.logsumexp(flat_z, dim=-1)
            loss = loss + float(zloss_w) * (lse * lse).mean()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    # Exact raw + 2-fold CV calibrated evaluation (exact unclipped inv_tau + Round-18 J8 exact MAP mu=2.0)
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

    # Seen train_docs mem_gap check (first 30 train docs for speed)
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
    base_cfg = {
        "logodds_scale": 0.50,
        "ann_start": 0.70,
        "ann_min": 0.55,
        "focal_gamma": 0.0,
        "zloss_w": 0.0,
        "ls_nonargs": 0.0,
    }
    arms = [
        ("K0_G1_ctrl", dict(base_cfg)),
        ("K1_G1_ann35", {**base_cfg, "ann_min": 0.35}),
        ("K2_G1_ann25_s60", {**base_cfg, "ann_start": 0.60, "ann_min": 0.25}),
        ("K3_G1_focal25_args", {**base_cfg, "focal_gamma": 0.25}),
        ("K4_G1_zloss1e-4", {**base_cfg, "zloss_w": 1e-4}),
        ("K5_G1_ls_nonargs05", {**base_cfg, "ls_nonargs": 0.05}),
        ("K6_G1_logodds75", {**base_cfg, "logodds_scale": 0.75}),
    ]
    seeds = [101, 202, 303]
    tasks = [(name, cfg, s) for name, cfg in arms for s in seeds]
    print(f"Running Round-19 ({len(arms)} arms x 3 seeds = {len(tasks)} exact-CRN runs)...", flush=True)
    rows = []
    with mp.Pool(2, initializer=R4._init_worker) as pool:
        for r in pool.imap_unordered(_run_arm_seed, tasks):
            rows.append(r)
            print(
                f"  [{len(rows):2d}/{len(tasks)}] {r['arm']:20s} s={r['seed']} "
                f"raw={r['raw']['args']:.5f} tau={r['cal_tau']['args']:.5f} "
                f"map={r['cal_map']['args']:.5f} ({r['wall']:.1f}s)",
                flush=True,
            )

    by_arm = {name: [] for name, _ in arms}
    for r in rows:
        by_arm[r["arm"]].append(r)
    for name in by_arm:
        by_arm[name].sort(key=lambda x: x["seed"])

    k0_raw = [x["raw"]["args"] for x in by_arm["K0_G1_ctrl"]]
    k0_tau = [x["cal_tau"]["args"] for x in by_arm["K0_G1_ctrl"]]
    k0_map = [x["cal_map"]["args"] for x in by_arm["K0_G1_ctrl"]]

    print("\n=== ROUND-19 3-SEED SUMMARY (RAW + 2-FOLD CV INV_TAU + 2-FOLD CV J8 MAP mu=2.0) ===", flush=True)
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
        dr = [v_raw[i] - k0_raw[i] for i in range(3)]
        dt = [v_tau[i] - k0_tau[i] for i in range(3)]
        dm = [v_map[i] - k0_map[i] for i in range(3)]
        print(
            f"  {name:20s} raw={np.mean(v_raw):.5f}({np.mean(dr):+.5f} {sum(x<0 for x in dr)}/3) "
            f"| tau={np.mean(v_tau):.5f}({np.mean(dt):+.5f} {sum(x<0 for x in dt)}/3) "
            f"| map={np.mean(v_map):.5f}({np.mean(dm):+.5f} {sum(x<0 for x in dm)}/3) "
            f"| syn={np.mean(v_syn):.4f} cpy={np.mean(v_cpy):.4f} all={np.mean(v_all):.4f} "
            f"tau*={np.mean(v_tm):.3f} mg={np.mean(v_mg):+.3f}",
            flush=True,
        )

    out_p = "/workspace/group_b_phase3/ablation_round19_results.pkl"
    with open(out_p, "wb") as f:
        pickle.dump(rows, f)


if __name__ == "__main__":
    main()
