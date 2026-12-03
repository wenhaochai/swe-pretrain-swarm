"""Round-23 Exact-CRN 1-Pass Inkling Head-Bias Gradient Masking & Category-Selective LS Study.

Tests 7 arms x 3 seeds `[101, 202, 303]` (strictly `/data/train` + `/data/train/extra/*`, ZERO `/data/dev`):
  - P0_ctrl_ls25_k2:      Control: `ls_nonargs=0.25` + `K2 (0.60, 0.25)` + `ArgsLogOdds-LSE0 (0.50)` (all-tok grad)
  - P1_aog_logodds50:     Same as P0 + `Args-Only-Grad head_bias` (mask non-arg grads into `head_bias`; 0.0s eval cost)
  - P2_aog_argsonly50:    `Args-Only-Grad head_bias` + `ArgsOnly-LSE0 (0.50 * log p_args)` init (tests #e718f12)
  - P3_aog_zero:          `Args-Only-Grad head_bias` + zero init (isolates grad-masking vs prior init)
  - P4_ls_bg_only:        Category-selective `ls_nonargs=0.25` on `cat < 5` only (exclude `tc_shell` `cat==5`)
  - P5_ls_plus_cpy05:     `ls_nonargs=0.25` (`cat < 6`) + `ls_copy=0.05` (`cat == 7`), `synth` (`cat == 6`) strictly `0.0`
  - P6_ls_plus_zloss_na:  `P0` + non-args-only `z_loss = 1e-4 * lse(z)^2` (`cat < 6`)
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
    prior_mode = str(cfg.get("prior_mode", "logodds"))
    prior_scale = float(cfg.get("prior_scale", 0.50))
    if prior_mode == "zero":
        init_b = torch.zeros(4096, dtype=torch.float32)
    else:
        init_b = _compute_train_prior(train_docs, 4096, mode=prior_mode, scale=prior_scale)
    model = _BiasedWrapper(base, init_b, learnable=True)
    opt = torch.optim.AdamW(
        [
            {"params": list(base.parameters()), "weight_decay": 0.05},
            {"params": [model.head_bias], "weight_decay": 0.0},
        ],
        lr=4e-3,
        betas=(0.9, 0.95),
    )

    ls_nonargs = float(cfg.get("ls_nonargs", 0.25))
    ls_max_cat = int(cfg.get("ls_max_cat", 6))
    ls_copy = float(cfg.get("ls_copy", 0.0))
    args_only_grad = bool(cfg.get("args_only_grad", False))
    zloss_nonargs = float(cfg.get("zloss_nonargs", 0.0))
    ann_start = float(cfg.get("ann_start", 0.60))
    ann_min = float(cfg.get("ann_min", 0.25))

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
        ls_mask = torch.from_numpy(cb < ls_max_cat)
        cpy_mask = torch.from_numpy(cb == 7)
        args_mask = torch.from_numpy(cb >= 6)

        model.train()
        if args_only_grad:
            base_logits = model.base(xb)
            bias_term = torch.where(args_mask[:, :, None], model.head_bias, model.head_bias.detach())
            logits = base_logits + bias_term
        else:
            logits = model(xb)

        flat_z = logits.view(-1, logits.size(-1))
        flat_y = yb.view(-1)
        per_tok = F.cross_entropy(flat_z, flat_y, reduction="none").view(B, T)

        if ls_nonargs > 0.0 or ls_copy > 0.0:
            eps_m = torch.zeros((B, T), dtype=per_tok.dtype)
            if ls_nonargs > 0.0:
                eps_m = torch.where(ls_mask, torch.full((B, T), ls_nonargs), eps_m)
            if ls_copy > 0.0:
                eps_m = torch.where(cpy_mask, torch.full((B, T), ls_copy), eps_m)
            z_y = flat_z.gather(1, flat_y[:, None]).view(B, T)
            z_mean = flat_z.mean(dim=-1).view(B, T)
            per_tok = per_tok + eps_m * (z_y - z_mean)

        if zloss_nonargs > 0.0:
            lse = torch.logsumexp(flat_z, dim=-1).view(B, T)
            zl_m = torch.where(ls_mask, torch.full((B, T), zloss_nonargs), torch.zeros((B, T)))
            per_tok = per_tok + zl_m * (lse * lse)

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
        ("P0_ctrl_ls25_k2",     {"ls_nonargs": 0.25}),
        ("P1_aog_logodds50",    {"ls_nonargs": 0.25, "args_only_grad": True}),
        ("P2_aog_argsonly50",   {"ls_nonargs": 0.25, "args_only_grad": True, "prior_mode": "args_only", "prior_scale": 0.50}),
        ("P3_aog_zero",         {"ls_nonargs": 0.25, "args_only_grad": True, "prior_mode": "zero"}),
        ("P4_ls_bg_only",       {"ls_nonargs": 0.25, "ls_max_cat": 5}),
        ("P5_ls_plus_cpy05",    {"ls_nonargs": 0.25, "ls_copy": 0.05}),
        ("P6_ls_plus_zloss_na", {"ls_nonargs": 0.25, "zloss_nonargs": 1e-4}),
    ]
    seeds = [101, 202, 303]
    tasks = [(name, cfg, s) for name, cfg in arms for s in seeds]
    print(f"Running Round-23 ({len(arms)} arms x 3 seeds = {len(tasks)} exact-CRN runs)...", flush=True)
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

    p0_raw = [x["raw"]["args"] for x in by_arm["P0_ctrl_ls25_k2"]]
    p0_tau = [x["cal_tau"]["args"] for x in by_arm["P0_ctrl_ls25_k2"]]
    p0_map = [x["cal_map"]["args"] for x in by_arm["P0_ctrl_ls25_k2"]]

    print("\n=== ROUND-23 3-SEED SUMMARY (vs P0_ctrl_ls25_k2 | RAW + 2-FOLD CV INV_TAU + 2-FOLD CV J8 MAP mu=2.0) ===", flush=True)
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
        dr = [v_raw[i] - p0_raw[i] for i in range(3)]
        dt = [v_tau[i] - p0_tau[i] for i in range(3)]
        dm = [v_map[i] - p0_map[i] for i in range(3)]
        print(
            f"  {name:20s} raw={np.mean(v_raw):.5f}({np.mean(dr):+.5f} {sum(x<0 for x in dr)}/3) "
            f"| tau={np.mean(v_tau):.5f}({np.mean(dt):+.5f} {sum(x<0 for x in dt)}/3) "
            f"| map={np.mean(v_map):.5f}({np.mean(dm):+.5f} {sum(x<0 for x in dm)}/3) "
            f"| syn={np.mean(v_syn):.4f} cpy={np.mean(v_cpy):.4f} all={np.mean(v_all):.4f} "
            f"tau*={np.mean(v_tm):.3f} mg={np.mean(v_mg):+.3f}",
            flush=True,
        )

    out_p = "/workspace/group_b_phase3/ablation_round23_results.pkl"
    with open(out_p, "wb") as f:
        pickle.dump(rows, f)


if __name__ == "__main__":
    main()
