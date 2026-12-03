"""Round-16 Exact-CRN Peak Mapping (syn300+ann55, syn330+ann55) + Args-Only-Grad head_bias (G1..G6):
  Round-15 established:
    - F3 (`s=0.50, w_syn=2.40, w_cpy=1.50, anneal55`) = 2.94190 (-0.00325 vs E2 3/3, -0.02159 vs C6 3/3, best cpy -0.0062)
    - F2 (`s=0.50, w_syn=3.00, w_cpy=1.20, const`)    = 2.93990 (-0.00525 vs E2 2/3, -0.02358 vs C6 3/3, best gap +1.1312)
    - Prior scale peak strictly at s=0.50 (beats both s=0.25 F5=2.94838 and s=0.75 F6=2.94866).

  Round-16 tests on the EXACT bitwise Round-12/14/15 CRN stream (3 seeds [101, 202, 303]):
    - G1_T512_c6_syn300_cpy120_ann55 : F2 (s=0.50, 3.00/1.20) + anneal55 (stacks F2 & F3!)
    - G2_T512_c6_syn330_cpy105_ann55 : s=0.50, 3.30/1.05 + anneal55 (upper-edge check)
    - G3_T512_f3_arggrad_log50_lr100 : F3 + Args-Only-Grad head_bias (init=logodds 0.50, lr_scale=1.00)
    - G4_T512_f3_arggrad_log50_lr15  : F3 + Args-Only-Grad head_bias (init=logodds 0.50, lr_scale=0.15)
    - G5_T512_f3_arggrad_argpr_lr15  : F3 + Args-Only-Grad head_bias (init=args-only lse=0, lr_scale=0.15)
    - G6_T512_f3_arggrad_zero_lr50   : F3 + Args-Only-Grad head_bias (init=zeros, lr_scale=0.50)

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


def _run_g16(task):
    name, seed, prior_mode, prior_scale, w_syn, w_cpy, args_only_hb, hb_lr_scale = task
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
    if prior_mode == "zero":
        init_b = torch.zeros(4096, dtype=torch.float32)
    else:
        init_b = _compute_train_prior(train_docs, 4096, mode=prior_mode, scale=prior_scale)
    model = _BiasedWrapper(base, init_b, learnable=True)
    opt = torch.optim.AdamW(
        [
            {"params": list(base.parameters()), "weight_decay": 0.05, "lr_mult": 1.0},
            {"params": [model.head_bias], "weight_decay": 0.0, "lr_mult": float(hb_lr_scale)},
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
            pg["lr"] = 4e-3 * lr_m * pg["lr_mult"]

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
        if frac >= 0.70:
            a_m = 1.0 - (1.0 - 0.55) * min(1.0, (frac - 0.70) / 0.30)
            lut[:6] *= a_m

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
        if args_only_hb:
            base_logits = base(xb)
            hb_all = model.head_bias.view(1, 1, -1)
            arg_m_t = torch.from_numpy(is_arg.astype(np.float32)).unsqueeze(-1)
            logits = base_logits + hb_all * arg_m_t + hb_all.detach() * (1.0 - arg_m_t)
        else:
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
        [("G1_T512_c6_syn300_cpy120_ann55", s, "logodds", 0.50, 3.00, 1.20, False, 1.00) for s in seeds]
        + [("G2_T512_c6_syn330_cpy105_ann55", s, "logodds", 0.50, 3.30, 1.05, False, 1.00) for s in seeds]
        + [("G3_T512_f3_arggrad_log50_lr100", s, "logodds", 0.50, 2.40, 1.50, True, 1.00) for s in seeds]
        + [("G4_T512_f3_arggrad_log50_lr15", s, "logodds", 0.50, 2.40, 1.50, True, 0.15) for s in seeds]
        + [("G5_T512_f3_arggrad_argpr_lr15", s, "args", 1.00, 2.40, 1.50, True, 0.15) for s in seeds]
        + [("G6_T512_f3_arggrad_zero_lr50", s, "zero", 0.00, 2.40, 1.50, True, 0.50) for s in seeds]
    )
    print(f"Running Round-16 Exact-CRN Syn300+Ann55 & Args-Only-Grad HeadBias G1..G6 ({len(tasks)} runs, 6 workers)...", flush=True)
    with mp.Pool(6, initializer=R4._init_worker) as pool:
        res = list(pool.map(_run_g16, tasks))
    for r in res:
        print(
            f"  [s={r['seed']}] {r['name']:30s} args={r['unseen_args']:.5f} all={r['unseen_all']:.5f} "
            f"(syn={r['unseen_synth']:.4f} cpy={r['unseen_copy']:.4f}) "
            f"arg%={r['arg_pct']:4.1f}% w67={r['w67_share']:4.1f}% gap={r['mem_gap']:+.4f} [{r['wall']:.1f}s]",
            flush=True,
        )

    p = "/workspace/group_b_phase3/ablation_round4_results.pkl"
    with open(p, "rb") as f:
        d = pickle.load(f)
    names = [
        "G1_T512_c6_syn300_cpy120_ann55",
        "G2_T512_c6_syn330_cpy105_ann55",
        "G3_T512_f3_arggrad_log50_lr100",
        "G4_T512_f3_arggrad_log50_lr15",
        "G5_T512_f3_arggrad_argpr_lr15",
        "G6_T512_f3_arggrad_zero_lr50",
    ]
    for nm in names:
        d[nm] = sorted([x for x in res if x["name"] == nm], key=lambda x: x["seed"])
    with open(p, "wb") as f:
        pickle.dump(d, f)

    f3 = d["F3_T512_c6_syn240_cpy150_ann55"]
    f2 = d["F2_T512_c6_syn300_cpy120"]
    c6 = d["C6_T512_z2_logodds50_learn"]
    z2 = d["Z2_T512_w3_k3_to_100"]
    print("\n=== ROUND-16 EXACT-CRN CONTRASTS (vs F3=2.94190, F2=2.93990, C6=2.96349, Z2=2.97520) ===", flush=True)
    for nm in ["Z2_T512_w3_k3_to_100", "C6_T512_z2_logodds50_learn", "E2_T512_c6_syn240_cpy150", "F3_T512_c6_syn240_cpy150_ann55", "F2_T512_c6_syn300_cpy120"] + names:
        rs = d[nm]
        df3 = [rs[i]["unseen_args"] - f3[i]["unseen_args"] for i in range(3)]
        df2 = [rs[i]["unseen_args"] - f2[i]["unseen_args"] for i in range(3)]
        dc6 = [rs[i]["unseen_args"] - c6[i]["unseen_args"] for i in range(3)]
        dz2 = [rs[i]["unseen_args"] - z2[i]["unseen_args"] for i in range(3)]
        da = [rs[i]["unseen_all"] - c6[i]["unseen_all"] for i in range(3)]
        ds = [rs[i]["unseen_synth"] - c6[i]["unseen_synth"] for i in range(3)]
        dc = [rs[i]["unseen_copy"] - c6[i]["unseen_copy"] for i in range(3)]
        wf3 = sum(x < 0 for x in df3)
        wf2 = sum(x < 0 for x in df2)
        wc6 = sum(x < 0 for x in dc6)
        print(
            f"  {nm:30s} args={np.mean([x['unseen_args'] for x in rs]):.5f} "
            f"(vs F3:{np.mean(df3):+.5f} {wf3}/3 | vs F2:{np.mean(df2):+.5f} {wf2}/3 | vs C6:{np.mean(dc6):+.5f} {wc6}/3 | vs Z2:{np.mean(dz2):+.5f}) "
            f"all={np.mean([x['unseen_all'] for x in rs]):.5f}({np.mean(da):+.4f}) "
            f"syn={np.mean(ds):+.4f} cpy={np.mean(dc):+.4f} gap={np.mean([x['mem_gap'] for x in rs]):+.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
