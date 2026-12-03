"""Round-14 Exact-CRN Confirmation of Asymmetric `w_args_synth > w_args_copy` + Stacking on C6 (2.96349):
  NOTE: Round-13 initialized an extra `b2_deck` on `deck_rng`, shifting the deck RNG stream relative to
  Round-12 `C6` (making D1..D7 exact-CRN with each other, where D7 `w_syn=2.15, w_cpy=1.65` beat D1
  `1.85/1.85` 3/3 seeds by -0.01087 and D6 `1.65/2.15` 3/3 seeds by -0.01335).
  Round-14 removes `b2_deck` so every arm E0..E5 shares the EXACT Round-12 CRN stream (`E0 == C6` bitwise):
  - E0_T512_c6_exact_ctrl     : Exact CRN reproduction of C6 (s=0.50, w_syn=1.85, w_cpy=1.85, const)
  - E1_T512_c6_syn215_cpy165  : C6 (s=0.50) + w_syn=2.15, w_cpy=1.65 (1.30x synth:copy)
  - E2_T512_c6_syn240_cpy150  : C6 (s=0.50) + w_syn=2.40, w_cpy=1.50 (1.60x synth:copy)
  - E3_T512_b6_syn215_cpy165  : B6 (s=0.25) + w_syn=2.15, w_cpy=1.65 (production s=0.25)
  - E4_T512_c6_syn215_ann55   : C6 (s=0.50) + w_syn=2.15, w_cpy=1.65 + WSD-tail anneal 1.0->0.55
  - E5_T512_c6_syn215_ctx2arg : C6 (s=0.50) + w_syn=2.15, w_cpy=1.65 + V1 ctx2args (<0.40 BASE -> >=0.40)

Strictly `/data/train` + `/data/train/extra/*` only (ZERO `/data/dev` reads; 0-repo-overlap val).
"""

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


def _run_e05(task):
    name, seed, prior_scale, sched_mode, w_syn, w_cpy = task
    ts = time.time()
    train_docs = R4._G_DATA["train"]
    val_docs = R4._G_DATA["val"]
    extra_docs = R4._G_DATA["pools"]["gold7_bal"]

    steps, B, T = 180, 1, 512
    base_lut = SWEET_W48.copy()
    base_lut[6] = float(w_syn)
    base_lut[7] = float(w_cpy)

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 30000)
    deck_rng = np.random.default_rng(seed + 90000)
    train_deck = _EpochDeck(len(train_docs), deck_rng)
    extra_deck = _EpochDeck(len(extra_docs), deck_rng)

    base = R4.Inkling1PassMini(vocab=4096, d=96, n_layers=4, n_heads=4, win=64)
    init_b = _compute_train_prior(train_docs, 4096, mode="logodds", scale=prior_scale)
    model = _BiasedWrapper(base, init_b, learnable=True)
    opt = torch.optim.AdamW(
        [
            {"params": list(base.parameters()), "weight_decay": 0.05},
            {"params": [model.head_bias], "weight_decay": 0.0},
        ],
        lr=4e-3,
        betas=(0.9, 0.95),
    )

    arg_toks = 0
    tot_toks = 0
    w67_sum = 0.0
    wtot_sum = 0.0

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

        if sched_mode == "ctx2args":
            lut = R4.BASE_CAT_W if frac < 0.40 else base_lut
        elif sched_mode == "anneal55":
            lut = base_lut.copy()
            if frac >= 0.70:
                a_m = 1.0 - (1.0 - 0.55) * min(1.0, (frac - 0.70) / 0.30)
                lut[:6] *= a_m
        else:
            lut = base_lut

        xb = torch.from_numpy(seq[:-1].astype(np.int64)).unsqueeze(0)
        yb = torch.from_numpy(seq[1:].astype(np.int64)).unsqueeze(0)
        cb = cat[1:][None, :]
        wb = torch.from_numpy(lut[np.minimum(cb, len(lut) - 1)].astype(np.float32))

        is_arg = (cb == 6) | (cb == 7)
        arg_toks += int(is_arg.sum())
        tot_toks += int(cb.size)
        wn = wb.numpy()
        w67_sum += float(wn[is_arg].sum())
        wtot_sum += float(wn.sum())

        model.train()
        logits = model(xb)
        per_tok = F.cross_entropy(logits.view(-1, logits.size(-1)), yb.view(-1), reduction="none").view(B, T)
        loss = (per_tok * wb).sum() / wb.sum().clamp(min=1.0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    val_m = R4.eval_bpb(model, val_docs, T=T)
    seen_m = R4.eval_bpb(model, train_docs[:24], T=T)
    return {
        "name": name,
        "seed": seed,
        "T": T,
        "unseen_args": val_m["args_bpb"],
        "unseen_synth": val_m["synth_bpb"],
        "unseen_copy": val_m["copy_bpb"],
        "unseen_all": val_m["all_bpb"],
        "seen_args": seen_m["args_bpb"],
        "mem_gap": val_m["args_bpb"] - seen_m["args_bpb"],
        "arg_pct": 100.0 * arg_toks / max(1, tot_toks),
        "w67_share": 100.0 * w67_sum / max(1e-6, wtot_sum),
        "wall": time.time() - ts,
    }


def main():
    seeds = [101, 202, 303]
    tasks = (
        [("E0_T512_c6_exact_ctrl", s, 0.50, "const", 1.85, 1.85) for s in seeds]
        + [("E1_T512_c6_syn215_cpy165", s, 0.50, "const", 2.15, 1.65) for s in seeds]
        + [("E2_T512_c6_syn240_cpy150", s, 0.50, "const", 2.40, 1.50) for s in seeds]
        + [("E3_T512_b6_syn215_cpy165", s, 0.25, "const", 2.15, 1.65) for s in seeds]
        + [("E4_T512_c6_syn215_ann55", s, 0.50, "anneal55", 2.15, 1.65) for s in seeds]
        + [("E5_T512_c6_syn215_ctx2arg", s, 0.50, "ctx2args", 2.15, 1.65) for s in seeds]
    )
    print(f"Running Round-14 Exact-CRN Synth>Copy & Stacking Ablations E0..E5 ({len(tasks)} runs, 6 workers)...", flush=True)
    with mp.Pool(6, initializer=R4._init_worker) as pool:
        res = list(pool.map(_run_e05, tasks))
    for r in res:
        print(
            f"  [s={r['seed']}] {r['name']:28s} args={r['unseen_args']:.5f} all={r['unseen_all']:.5f} "
            f"(syn={r['unseen_synth']:.4f} cpy={r['unseen_copy']:.4f}) "
            f"arg%={r['arg_pct']:4.1f}% w67={r['w67_share']:4.1f}% gap={r['mem_gap']:+.4f} [{r['wall']:.1f}s]",
            flush=True,
        )

    p = "/workspace/group_b_phase3/ablation_round4_results.pkl"
    with open(p, "rb") as f:
        d = pickle.load(f)
    names = [
        "E0_T512_c6_exact_ctrl",
        "E1_T512_c6_syn215_cpy165",
        "E2_T512_c6_syn240_cpy150",
        "E3_T512_b6_syn215_cpy165",
        "E4_T512_c6_syn215_ann55",
        "E5_T512_c6_syn215_ctx2arg",
    ]
    for nm in names:
        d[nm] = sorted([x for x in res if x["name"] == nm], key=lambda x: x["seed"])
    with open(p, "wb") as f:
        pickle.dump(d, f)

    c6 = d["C6_T512_z2_logodds50_learn"]
    b6 = d["B6_T512_z2_logodds25_learn"]
    z2 = d["Z2_T512_w3_k3_to_100"]
    print("\n=== ROUND-14 EXACT-CRN CONTRASTS (vs C6=2.96349, B6=2.96610, Z2=2.97520) ===", flush=True)
    for nm in ["Z2_T512_w3_k3_to_100", "B6_T512_z2_logodds25_learn", "C6_T512_z2_logodds50_learn"] + names:
        rs = d[nm]
        dc6 = [rs[i]["unseen_args"] - c6[i]["unseen_args"] for i in range(3)]
        db6 = [rs[i]["unseen_args"] - b6[i]["unseen_args"] for i in range(3)]
        dz2 = [rs[i]["unseen_args"] - z2[i]["unseen_args"] for i in range(3)]
        da = [rs[i]["unseen_all"] - c6[i]["unseen_all"] for i in range(3)]
        ds = [rs[i]["unseen_synth"] - c6[i]["unseen_synth"] for i in range(3)]
        dc = [rs[i]["unseen_copy"] - c6[i]["unseen_copy"] for i in range(3)]
        wc6 = sum(x < 0 for x in dc6)
        wb6 = sum(x < 0 for x in db6)
        wz2 = sum(x < 0 for x in dz2)
        print(
            f"  {nm:28s} args={np.mean([x['unseen_args'] for x in rs]):.5f} "
            f"(vs C6:{np.mean(dc6):+.5f} {wc6}/3 | vs B6:{np.mean(db6):+.5f} {wb6}/3 | vs Z2:{np.mean(dz2):+.5f} {wz2}/3) "
            f"all={np.mean([x['unseen_all'] for x in rs]):.5f}({np.mean(da):+.4f}) "
            f"syn={np.mean(ds):+.4f} cpy={np.mean(dc):+.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
