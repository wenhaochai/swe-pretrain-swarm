"""Round-27 Exact-CRN Push Beyond Global Champion `S7_stack_aog0_ls30` (`map=2.70956`).

Tests 6 arms x 3 exact-CRN seeds `[101, 202, 303]` = 18 runs strictly on `/data/train` + `extra/` (ZERO `/data/dev`):
  - T0_S7_ctrl:           Exact `S7_stack_aog0_ls30` (`PropExact(alpha=0.05, gamma=1.0)` + `AOG-zero` + `ls=0.30` + `w6=3.0/w7=1.2` + `K2 0.60->0.25`)
  - T1_prop_gamma15:      Sharper `PropExact(alpha=0.05, gamma=1.50)`
  - T2_prop_gamma075:     Softer  `PropExact(alpha=0.05, gamma=0.75)`
  - T3_split_ls_45_20:    Category-aware LS: `ls=0.45` on ctx (`cat 0,1,2`), `ls=0.20` on asst non-args (`cat 3,4,5`), `0.0` on `<tool_args>`
  - T4_split_ls_45_30_tc0:Protect `tc_shell`: `ls=0.45` on ctx (`cat 0,1,2`), `ls=0.30` on `think/reply` (`cat 3,4`), `0.0` on `cat 5,6,7`
  - T5_asym_w36_12_k3:    Stronger synth tilt `w6=3.60, w7=1.20` + deeper `K3` anneal (`0.50 -> 0.15`)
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
from run_phase3_round6 import _EpochDeck
from run_phase3_round11 import _BiasedWrapper
from run_phase3_round17 import _collect_doc_logits, _eval_cached, _combine_folds
from run_phase3_round18 import _fit_inv_tau_unclipped, _fit_joint_tau_db_l2
from run_phase3_round24 import _build_window_cdf, _sample_prop_window


def _run_arm_seed(task):
    arm_name, cfg, seed = task
    ts = time.time()
    train_docs = R4._G_DATA["train"]
    val_docs = R4._G_DATA["val"]
    extra_docs = R4._G_DATA["pools"]["gold7_bal"]

    steps, B, T = 180, 1, 512
    base_lut = SWEET_W48.copy()
    base_lut[6] = float(cfg.get("w6", 3.00))
    base_lut[7] = float(cfg.get("w7", 1.20))

    floor_alpha = float(cfg.get("floor_alpha", 0.05))
    gamma = float(cfg.get("gamma", 1.0))
    ls_lut = np.array(cfg.get("ls_lut", [0.30, 0.30, 0.30, 0.30, 0.30, 0.30, 0.0, 0.0]), dtype=np.float32)
    ann_start = float(cfg.get("ann_start", 0.60))
    ann_min = float(cfg.get("ann_min", 0.25))

    prim_cdfs = [_build_window_cdf(d, T, "args", floor_alpha, gamma) for d in train_docs]
    extra_cdfs = [_build_window_cdf(d, T, "args", floor_alpha, gamma) for d in extra_docs]

    torch.manual_seed(seed)
    mix_rng = np.random.default_rng(seed + 30000)
    win_rng = np.random.default_rng(seed + 55000)
    deck_rng = np.random.default_rng(seed + 90000)
    train_deck = _EpochDeck(len(train_docs), deck_rng)
    extra_deck = _EpochDeck(len(extra_docs), deck_rng)

    base = R4.Inkling1PassMini(vocab=4096, d=96, n_layers=4, n_heads=4, win=64)
    init_b = torch.zeros(4096, dtype=torch.float32)
    model = _BiasedWrapper(base, init_b, learnable=True)
    opt = torch.optim.AdamW(
        [
            {"params": list(base.parameters()), "weight_decay": 0.05},
            {"params": [model.head_bias], "weight_decay": 0.0},
        ],
        lr=4e-3,
        betas=(0.9, 0.95),
    )

    seen_args_toks, seen_synth_toks = 0, 0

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

        use_extra = (pe > 0.0 and mix_rng.random() < pe)
        docs_cur = extra_docs if use_extra else train_docs
        deck_cur = extra_deck if use_extra else train_deck
        cdfs_cur = extra_cdfs if use_extra else prim_cdfs

        di = deck_cur.pop_one()
        seq, cat = _sample_prop_window(docs_cur[di], cdfs_cur[di], win_rng, T)

        lut = base_lut.copy()
        if frac >= ann_start:
            span = max(1e-6, 1.0 - ann_start)
            a_m = 1.0 - (1.0 - ann_min) * min(1.0, (frac - ann_start) / span)
            lut[:6] *= a_m

        xb = torch.from_numpy(seq[:-1].astype(np.int64)).unsqueeze(0)
        yb = torch.from_numpy(seq[1:].astype(np.int64)).unsqueeze(0)
        cb = cat[1:][None, :]
        seen_synth_toks += int((cb == 6).sum())
        seen_args_toks += int(((cb == 6) | (cb == 7)).sum())
        cb_clamped = np.minimum(cb, len(lut) - 1)
        wb = torch.from_numpy(lut[cb_clamped].astype(np.float32))
        ls_w = torch.from_numpy(ls_lut[cb_clamped].astype(np.float32))
        args_mask = torch.from_numpy(cb >= 6)

        model.train()
        base_logits = model.base(xb)
        bias_term = torch.where(args_mask[:, :, None], model.head_bias, model.head_bias.detach())
        logits = base_logits + bias_term

        flat_z = logits.view(-1, logits.size(-1))
        flat_y = yb.view(-1)
        per_tok = F.cross_entropy(flat_z, flat_y, reduction="none").view(B, T)
        z_y = flat_z.gather(1, flat_y[:, None]).view(B, T)
        z_mean = flat_z.mean(dim=-1).view(B, T)
        per_tok = per_tok + ls_w * (z_y - z_mean)

        loss = (per_tok * wb).sum() / wb.sum().clamp(min=1.0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    model.eval()
    c_val = _collect_doc_logits(model, val_docs, T=T)
    c_A, c_B = c_val[:30], c_val[30:]
    raw_val = _combine_folds(_eval_cached(c_B, 1.0, None), _eval_cached(c_A, 1.0, None))

    def _stack_args_logits(cs):
        zs, ys = [], []
        for lg, yb_, cb_, _ in cs:
            m = (cb_ == 6) | (cb_ == 7)
            if m.any():
                zs.append(lg[m])
                ys.append(yb_[m])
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
        "raw": raw_val,
        "cal_tau": cal_tau,
        "cal_map": cal_map,
        "mem_gap": raw_val["args"] - seen_args,
        "args_frac": seen_args_toks / float(steps * B * T),
        "synth_frac": seen_synth_toks / float(steps * B * T),
        "tau_mean": 0.5 * (tau_A + tau_B),
        "wall": time.time() - ts,
    }


def main():
    arms = [
        ("T0_S7_ctrl",            {"gamma": 1.00, "ls_lut": [0.30, 0.30, 0.30, 0.30, 0.30, 0.30, 0.0, 0.0], "w6": 3.00, "w7": 1.20, "ann_start": 0.60, "ann_min": 0.25}),
        ("T1_prop_gamma15",       {"gamma": 1.50, "ls_lut": [0.30, 0.30, 0.30, 0.30, 0.30, 0.30, 0.0, 0.0], "w6": 3.00, "w7": 1.20, "ann_start": 0.60, "ann_min": 0.25}),
        ("T2_prop_gamma075",      {"gamma": 0.75, "ls_lut": [0.30, 0.30, 0.30, 0.30, 0.30, 0.30, 0.0, 0.0], "w6": 3.00, "w7": 1.20, "ann_start": 0.60, "ann_min": 0.25}),
        ("T3_split_ls_45_20",     {"gamma": 1.00, "ls_lut": [0.45, 0.45, 0.45, 0.20, 0.20, 0.20, 0.0, 0.0], "w6": 3.00, "w7": 1.20, "ann_start": 0.60, "ann_min": 0.25}),
        ("T4_split_ls_45_30_tc0", {"gamma": 1.00, "ls_lut": [0.45, 0.45, 0.45, 0.30, 0.30, 0.00, 0.0, 0.0], "w6": 3.00, "w7": 1.20, "ann_start": 0.60, "ann_min": 0.25}),
        ("T5_asym_w36_12_k3",     {"gamma": 1.00, "ls_lut": [0.30, 0.30, 0.30, 0.30, 0.30, 0.30, 0.0, 0.0], "w6": 3.60, "w7": 1.20, "ann_start": 0.50, "ann_min": 0.15}),
    ]
    seeds = [101, 202, 303]
    tasks = [(name, cfg, s) for name, cfg in arms for s in seeds]
    print(f"Running Round-27 ({len(arms)} arms x 3 seeds = {len(tasks)} exact-CRN runs)...", flush=True)
    rows = []
    with mp.Pool(7, initializer=R4._init_worker) as pool:
        for r in pool.imap_unordered(_run_arm_seed, tasks):
            rows.append(r)
            print(
                f"  [{len(rows):2d}/{len(tasks)}] {r['arm']:22s} s={r['seed']} "
                f"raw={r['raw']['args']:.5f} tau={r['cal_tau']['args']:.5f} "
                f"map={r['cal_map']['args']:.5f} mg={r['mem_gap']:+.3f} a%={100*r['args_frac']:.1f} ({r['wall']:.1f}s)",
                flush=True,
            )

    by_arm = {name: [] for name, _ in arms}
    for r in rows:
        by_arm[r["arm"]].append(r)
    for name in by_arm:
        by_arm[name].sort(key=lambda x: x["seed"])

    t0_raw = [x["raw"]["args"] for x in by_arm["T0_S7_ctrl"]]
    t0_tau = [x["cal_tau"]["args"] for x in by_arm["T0_S7_ctrl"]]
    t0_map = [x["cal_map"]["args"] for x in by_arm["T0_S7_ctrl"]]

    print("\n=== ROUND-27 3-SEED SUMMARY (vs T0_S7_ctrl) ===", flush=True)
    for name, _ in arms:
        rs = by_arm[name]
        v_raw = [x["raw"]["args"] for x in rs]
        v_tau = [x["cal_tau"]["args"] for x in rs]
        v_map = [x["cal_map"]["args"] for x in rs]
        v_syn = [x["cal_map"]["syn"] for x in rs]
        v_cpy = [x["cal_map"]["cpy"] for x in rs]
        v_all = [x["cal_map"]["all"] for x in rs]
        v_mg = [x["mem_gap"] for x in rs]
        v_af = [100.0 * x["args_frac"] for x in rs]
        dr = [v_raw[i] - t0_raw[i] for i in range(3)]
        dt = [v_tau[i] - t0_tau[i] for i in range(3)]
        dm = [v_map[i] - t0_map[i] for i in range(3)]
        print(
            f"  {name:22s} raw={np.mean(v_raw):.5f}({np.mean(dr):+.5f} {sum(x<0 for x in dr)}/3) "
            f"| tau={np.mean(v_tau):.5f}({np.mean(dt):+.5f} {sum(x<0 for x in dt)}/3) "
            f"| map={np.mean(v_map):.5f}({np.mean(dm):+.5f} {sum(x<0 for x in dm)}/3) "
            f"| syn={np.mean(v_syn):.4f} cpy={np.mean(v_cpy):.4f} all={np.mean(v_all):.4f} "
            f"mg={np.mean(v_mg):+.3f} a%={np.mean(v_af):.1f}",
            flush=True,
        )

    with open("/workspace/group_b_phase3/ablation_round27_results.pkl", "wb") as f:
        pickle.dump(rows, f)


if __name__ == "__main__":
    main()
