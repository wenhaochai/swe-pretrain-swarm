"""Round-21 Exact-CRN 1-Pass Inkling Turning-Point + Target-Distribution + Masking Study on `ls_nonargs`.

Following Round-20's monotonic climb (`eps = 0.00 -> 0.02 -> 0.05 -> 0.10 -> 0.15` improving `3/3` at every
step, while `alltok` control proved smoothing `<tool_args>` HURTS by `+0.012..+0.028` MAP BPB!), maps the
upper turning point (`0.15..0.45`) and tests 3 structural refinements across 3 seeds [101, 202, 303]
(strictly `/data/train` + `/data/train/extra/*`, ZERO `/data/dev` reads, 0 repo overlap).

Arms:
  - M0_ls15:            baseline winner from Round-20 (`eps=0.15` on all non-args `cat < 6`, uniform target)
  - M1_ls22:            `eps=0.22` on all non-args `cat < 6`
  - M2_ls30:            `eps=0.30` on all non-args `cat < 6`
  - M3_ls45:            `eps=0.45` on all non-args `cat < 6` (find upper inverted-U turning point)
  - M4_ls15_nocopysrc:  exclude `copy_src` (`cat==1`) from non-args LS (smooth only `cat in {0,2,3,4,5}`)
  - M5_ls15_unigram:    smooth non-args toward corpus unigram distribution `p_u` instead of uniform `1/V`
                        (exact O(N*D) identity: `CE + eps * (z_y - sum_v p_u(v) z_v)`)
  - M6_ls15_cd0:        `eps=0.15` during main phase (`frac < 0.70`), linearly annealed to `0.0` in cooldown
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


def _compute_train_unigram(train_docs, vocab: int = 4096) -> torch.Tensor:
    cnt = np.ones(vocab, dtype=np.float64)  # Laplace +1 smoothing
    for d in train_docs:
        ids = d["ids"]
        cnt += np.bincount(ids[ids < vocab], minlength=vocab)
    p = cnt / cnt.sum()
    return torch.from_numpy(p.astype(np.float32))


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

    p_unigram = _compute_train_unigram(train_docs, 4096) if cfg.get("unigram", False) else None
    ls_base = float(cfg["ls_nonargs"])
    exclude_copysrc = bool(cfg.get("exclude_copysrc", False))
    cd_zero = bool(cfg.get("cd_zero", False))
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
        if exclude_copysrc:
            ls_mask = torch.from_numpy((cb < 6) & (cb != 1))
        else:
            ls_mask = torch.from_numpy(cb < 6)

        ls_cur = ls_base * max(0.0, 1.0 - max(0.0, frac - 0.70) / 0.30) if cd_zero else ls_base

        model.train()
        logits = model(xb)
        flat_z = logits.view(-1, logits.size(-1))
        flat_y = yb.view(-1)
        per_tok = F.cross_entropy(flat_z, flat_y, reduction="none").view(B, T)

        if ls_cur > 0.0:
            eps_m = torch.where(ls_mask, torch.full((B, T), ls_cur), torch.zeros((B, T)))
            z_y = flat_z.gather(1, flat_y[:, None]).view(B, T)
            if p_unigram is not None:
                z_tgt = (flat_z @ p_unigram).view(B, T)
            else:
                z_tgt = flat_z.mean(dim=-1).view(B, T)
            per_tok = per_tok + eps_m * (z_y - z_tgt)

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
    base_cfg = {"ls_nonargs": 0.15, "exclude_copysrc": False, "unigram": False, "cd_zero": False}
    arms = [
        ("M0_ls15", dict(base_cfg)),
        ("M1_ls22", {**base_cfg, "ls_nonargs": 0.22}),
        ("M2_ls30", {**base_cfg, "ls_nonargs": 0.30}),
        ("M3_ls45", {**base_cfg, "ls_nonargs": 0.45}),
        ("M4_ls15_nocopysrc", {**base_cfg, "exclude_copysrc": True}),
        ("M5_ls15_unigram", {**base_cfg, "unigram": True}),
        ("M6_ls15_cd0", {**base_cfg, "cd_zero": True}),
    ]
    seeds = [101, 202, 303]
    tasks = [(name, cfg, s) for name, cfg in arms for s in seeds]
    print(f"Running Round-21 ({len(arms)} arms x 3 seeds = {len(tasks)} exact-CRN runs)...", flush=True)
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

    m0_raw = [x["raw"]["args"] for x in by_arm["M0_ls15"]]
    m0_tau = [x["cal_tau"]["args"] for x in by_arm["M0_ls15"]]
    m0_map = [x["cal_map"]["args"] for x in by_arm["M0_ls15"]]

    print("\n=== ROUND-21 3-SEED SUMMARY (vs M0_ls15 | RAW + 2-FOLD CV INV_TAU + 2-FOLD CV J8 MAP mu=2.0) ===", flush=True)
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
        dr = [v_raw[i] - m0_raw[i] for i in range(3)]
        dt = [v_tau[i] - m0_tau[i] for i in range(3)]
        dm = [v_map[i] - m0_map[i] for i in range(3)]
        print(
            f"  {name:20s} raw={np.mean(v_raw):.5f}({np.mean(dr):+.5f} {sum(x<0 for x in dr)}/3) "
            f"| tau={np.mean(v_tau):.5f}({np.mean(dt):+.5f} {sum(x<0 for x in dt)}/3) "
            f"| map={np.mean(v_map):.5f}({np.mean(dm):+.5f} {sum(x<0 for x in dm)}/3) "
            f"| syn={np.mean(v_syn):.4f} cpy={np.mean(v_cpy):.4f} all={np.mean(v_all):.4f} "
            f"tau*={np.mean(v_tm):.3f} mg={np.mean(v_mg):+.3f}",
            flush=True,
        )

    out_p = "/workspace/group_b_phase3/ablation_round21_results.pkl"
    with open(out_p, "wb") as f:
        pickle.dump(rows, f)


if __name__ == "__main__":
    main()
