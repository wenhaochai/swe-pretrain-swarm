"""Round-13 Stacked Loss-Schedule, Prior-Scale, & Asymmetric Args-Weight Ablations on C6 (2.96349):
  - D1_T512_c6_logodds35    : Z2 + ArgsLogOdds-LSE0 scale=0.35 (pins curve between B6=0.25 and C6=0.50)
  - D2_T512_c6_ctx2args_curr: C6 (0.50) + V1 two-phase loss curriculum (BASE_CAT_W <0.40 -> SWEET_W48 >=0.40)
  - D3_T512_c6_anneal55     : C6 (0.50) + linear WSD-tail non-args anneal 1.0->0.55 over [0.70, 1.00]
  - D4_T512_c6_anneal35     : C6 (0.50) + sharper WSD-tail non-args anneal 1.0->0.35 over [0.70, 1.00]
  - D5_T512_c6_b2_tw10      : C6 (0.50) + 10% <think>-wrapped b2-only inside extra mix (no b5)
  - D6_T512_c6_copy_up      : C6 (0.50) + asymmetric args weights (w_args_synth=1.65, w_args_copy=2.15)
  - D7_T512_c6_synth_up     : C6 (0.50) + asymmetric args weights (w_args_synth=2.15, w_args_copy=1.65)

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

_TW_POOL = None


def _init_worker_r13():
    global _TW_POOL
    R4._init_worker()
    with open("/workspace/group_b_phase3/bench_cache/b2b5_thinkwrap_pool.pkl", "rb") as f:
        _TW_POOL = pickle.load(f)


def _run_d17(task):
    name, seed, prior_scale, sched_mode, b2_tw_prob, w_syn, w_cpy = task
    ts = time.time()
    train_docs = R4._G_DATA["train"]
    val_docs = R4._G_DATA["val"]
    gold7_docs = R4._G_DATA["pools"]["gold7_bal"]
    b2_tw_docs = _TW_POOL["b2"]

    steps, B, T = 180, 1, 512
    base_lut = SWEET_W48.copy()
    base_lut[6] = float(w_syn)
    base_lut[7] = float(w_cpy)

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 30000)
    deck_rng = np.random.default_rng(seed + 90000)
    train_deck = _EpochDeck(len(train_docs), deck_rng)
    extra_deck = _EpochDeck(len(gold7_docs), deck_rng)
    b2_deck = _EpochDeck(len(b2_tw_docs), deck_rng)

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
        if use_extra:
            if b2_tw_prob > 0.0 and rng.random() < b2_tw_prob:
                docs_cur = b2_tw_docs
                deck_cur = b2_deck
            else:
                docs_cur = gold7_docs
                deck_cur = extra_deck
        else:
            docs_cur = train_docs
            deck_cur = train_deck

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
        elif sched_mode == "anneal35":
            lut = base_lut.copy()
            if frac >= 0.70:
                a_m = 1.0 - (1.0 - 0.35) * min(1.0, (frac - 0.70) / 0.30)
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
        [("D1_T512_c6_logodds35", s, 0.35, "const", 0.0, 1.85, 1.85) for s in seeds]
        + [("D2_T512_c6_ctx2args_curr", s, 0.50, "ctx2args", 0.0, 1.85, 1.85) for s in seeds]
        + [("D3_T512_c6_anneal55", s, 0.50, "anneal55", 0.0, 1.85, 1.85) for s in seeds]
        + [("D4_T512_c6_anneal35", s, 0.50, "anneal35", 0.0, 1.85, 1.85) for s in seeds]
        + [("D5_T512_c6_b2_tw10", s, 0.50, "const", 0.10, 1.85, 1.85) for s in seeds]
        + [("D6_T512_c6_copy_up", s, 0.50, "const", 0.0, 1.65, 2.15) for s in seeds]
        + [("D7_T512_c6_synth_up", s, 0.50, "const", 0.0, 2.15, 1.65) for s in seeds]
    )
    print(f"Running Round-13 Stacked Loss/Prior/Asym-Args Ablations D1..D7 ({len(tasks)} runs, 6 workers)...", flush=True)
    with mp.Pool(6, initializer=_init_worker_r13) as pool:
        res = list(pool.map(_run_d17, tasks))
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
        "D1_T512_c6_logodds35",
        "D2_T512_c6_ctx2args_curr",
        "D3_T512_c6_anneal55",
        "D4_T512_c6_anneal35",
        "D5_T512_c6_b2_tw10",
        "D6_T512_c6_copy_up",
        "D7_T512_c6_synth_up",
    ]
    for nm in names:
        d[nm] = sorted([x for x in res if x["name"] == nm], key=lambda x: x["seed"])
    with open(p, "wb") as f:
        pickle.dump(d, f)

    c6 = d["C6_T512_z2_logodds50_learn"]
    z2 = d["Z2_T512_w3_k3_to_100"]
    print("\n=== ROUND-13 CONTRASTS (vs C6=2.96349 & Z2=2.97520) ===", flush=True)
    for nm in ["Z2_T512_w3_k3_to_100", "B6_T512_z2_logodds25_learn", "C6_T512_z2_logodds50_learn"] + names:
        rs = d[nm]
        dc6 = [rs[i]["unseen_args"] - c6[i]["unseen_args"] for i in range(3)]
        dz2 = [rs[i]["unseen_args"] - z2[i]["unseen_args"] for i in range(3)]
        da = [rs[i]["unseen_all"] - c6[i]["unseen_all"] for i in range(3)]
        ds = [rs[i]["unseen_synth"] - c6[i]["unseen_synth"] for i in range(3)]
        dc = [rs[i]["unseen_copy"] - c6[i]["unseen_copy"] for i in range(3)]
        wc6 = sum(x < 0 for x in dc6)
        wz2 = sum(x < 0 for x in dz2)
        print(
            f"  {nm:28s} args={np.mean([x['unseen_args'] for x in rs]):.5f} "
            f"(vs C6:{np.mean(dc6):+.5f} {wc6}/3 | vs Z2:{np.mean(dz2):+.5f} {wz2}/3) "
            f"all={np.mean([x['unseen_all'] for x in rs]):.5f}({np.mean(da):+.4f}) "
            f"syn={np.mean(ds):+.4f} cpy={np.mean(dc):+.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
