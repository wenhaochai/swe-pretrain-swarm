"""Round-12 Native No-Think `<think>`-Wrap Expansion, Progressive `k=5->k=3`, & LogOdds Prior Controls on Z2 (2.97520):
  - C1_T512_z2_b5_thinkwrap     : Gold-7 + `<think>`-wrapped native OpenHands `b5` (`res1`, 0 val overlap) on Z2
  - C2_T512_z2_b2b5_thinkwrap   : Gold-7 + `<think>`-wrapped native OpenHands `b2+b5` (multilingual+py) on Z2
  - C3_T512_z2_k5_to_100        : Intra-doc `k=5` through `k_off=1.00` on Gold-7
  - C4_T512_z2_anneal_k5_to_k3  : Progressive intra-doc `k=5` body (`[0,0.70)`) -> `k=3` cooldown (`[0.70,1.00]`)
  - C5_T512_z2_zero_bias_learn  : Zero-init learnable head_bias control (isolates PMI init vs learnable bias param)
  - C6_T512_z2_logodds50_learn  : Stronger `0.50*(log p_args - log p_all)` LSE0 learnable head_bias (vs B6 0.25)

Strictly `/data/train` + `/data/train/extra/*` only (ZERO `/data/dev` reads; 0-repo-overlap val).
"""

import multiprocessing as mp
import pickle
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/workspace/group_b_phase3")
import run_phase3_round4 as R4
from run_phase3_round5 import SWEET_W48
from run_phase3_round6 import _EpochDeck, _crop_doc_window
from run_phase3_round11 import _BiasedWrapper, _compute_train_prior

_TW_POOL = None


def _init_worker_r12():
    global _TW_POOL
    R4._init_worker()
    with open("/workspace/group_b_phase3/bench_cache/b2b5_thinkwrap_pool.pkl", "rb") as f:
        _TW_POOL = pickle.load(f)


def _run_c16(task):
    name, seed, pool_mode, k_body, k_cool, prior_mode, prior_scale = task
    ts = time.time()
    train_docs = R4._G_DATA["train"]
    val_docs = R4._G_DATA["val"]
    gold7_docs = R4._G_DATA["pools"]["gold7_bal"]
    if pool_mode == "gold7_b5_tw":
        extra_docs = gold7_docs + _TW_POOL["b5"]
    elif pool_mode == "gold7_b2b5_tw":
        extra_docs = gold7_docs + _TW_POOL["b5"] + _TW_POOL["b2"]
    else:
        extra_docs = gold7_docs

    steps, B, T = 180, 1, 512
    lut = SWEET_W48

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 30000)
    deck_rng = np.random.default_rng(seed + 90000)
    train_deck = _EpochDeck(len(train_docs), deck_rng)
    extra_deck = _EpochDeck(len(extra_docs), deck_rng)

    base = R4.Inkling1PassMini(vocab=4096, d=96, n_layers=4, n_heads=4, win=64)
    if prior_mode == "zero":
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
    elif prior_mode == "logodds":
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
    else:
        model = base
        opt = torch.optim.AdamW(model.parameters(), lr=4e-3, betas=(0.9, 0.95), weight_decay=0.05)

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
        k_cur = k_body if frac < 0.70 else k_cool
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
        for _ in range(k_cur):
            s_c, c_c, dens = _crop_doc_window(docs_cur[di], rng, T)
            if dens > best_sc:
                best_sc = dens
                best_win = (s_c, c_c)
        seq, cat = best_win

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
        [("C1_T512_z2_b5_thinkwrap", s, "gold7_b5_tw", 3, 3, "none", 0.0) for s in seeds]
        + [("C2_T512_z2_b2b5_thinkwrap", s, "gold7_b2b5_tw", 3, 3, "none", 0.0) for s in seeds]
        + [("C3_T512_z2_k5_to_100", s, "gold7", 5, 5, "none", 0.0) for s in seeds]
        + [("C4_T512_z2_anneal_k5_to_k3", s, "gold7", 5, 3, "none", 0.0) for s in seeds]
        + [("C5_T512_z2_zero_bias_learn", s, "gold7", 3, 3, "zero", 0.0) for s in seeds]
        + [("C6_T512_z2_logodds50_learn", s, "gold7", 3, 3, "logodds", 0.50) for s in seeds]
    )
    print(f"Running Round-12 ThinkWrap, Progressive-K & LogOdds Controls C1..C6 ({len(tasks)} runs, 6 workers)...", flush=True)
    with mp.Pool(6, initializer=_init_worker_r12) as pool:
        res = list(pool.map(_run_c16, tasks))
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
        "C1_T512_z2_b5_thinkwrap",
        "C2_T512_z2_b2b5_thinkwrap",
        "C3_T512_z2_k5_to_100",
        "C4_T512_z2_anneal_k5_to_k3",
        "C5_T512_z2_zero_bias_learn",
        "C6_T512_z2_logodds50_learn",
    ]
    for nm in names:
        d[nm] = sorted([x for x in res if x["name"] == nm], key=lambda x: x["seed"])
    with open(p, "wb") as f:
        pickle.dump(d, f)

    z2 = d["Z2_T512_w3_k3_to_100"]
    print("\n=== ROUND-12 CONTRASTS (vs Z2_w3_k3_to_100 = 2.97520) ===", flush=True)
    for nm in ["Z2_T512_w3_k3_to_100", "B6_T512_z2_logodds25_learn"] + names:
        rs = d[nm]
        dz = [rs[i]["unseen_args"] - z2[i]["unseen_args"] for i in range(3)]
        da = [rs[i]["unseen_all"] - z2[i]["unseen_all"] for i in range(3)]
        ds = [rs[i]["unseen_synth"] - z2[i]["unseen_synth"] for i in range(3)]
        dc = [rs[i]["unseen_copy"] - z2[i]["unseen_copy"] for i in range(3)]
        wz = sum(x < 0 for x in dz)
        print(
            f"  {nm:28s} args={np.mean([x['unseen_args'] for x in rs]):.5f} "
            f"(vs Z2:{np.mean(dz):+.5f} {wz}/3) all={np.mean([x['unseen_all'] for x in rs]):.5f}({np.mean(da):+.4f}) "
            f"syn={np.mean(ds):+.4f} cpy={np.mean(dc):+.4f} gap={np.mean([x['mem_gap'] for x in rs]):+.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
