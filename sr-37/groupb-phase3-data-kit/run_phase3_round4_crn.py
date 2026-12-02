"""CRN-matched control (U0) + Production Bridge weights (U7) for Phase-3 Round-4 exact sign tests."""

import multiprocessing as mp
import pickle
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/workspace/group_b_phase3")
import run_phase3_round4 as R4

BRIDGE_W = np.array([0.05, 0.05, 0.25, 0.50, 0.50, 0.50, 3.00, 3.00], dtype=np.float32)


def _run_extra(task):
    name, seed, lut_arr = task
    ts = time.time()
    train_docs = R4._G_DATA["train"]
    val_docs = R4._G_DATA["val"]
    gold7_docs = R4._G_DATA["pools"]["gold7_bal"]
    steps, B, T = 180, 1, 512
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 30000)
    model = R4.Inkling1PassMini(vocab=4096, d=96, n_layers=4, n_heads=4, win=64)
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
        k_cur = 3 if frac < 0.70 else 1
        if frac < 0.70:
            pe = 0.50
        elif frac < 0.85:
            pe = 0.50 * (1.0 - (frac - 0.70) / 0.15)
        else:
            pe = 0.0
        docs_cur = gold7_docs if (pe > 0.0 and rng.random() < pe) else train_docs
        xb, yb, wb, cb, _ = R4.sample_batch_r4(
            docs_cur, rng, B=B, T=T, lut=lut_arr,
            best_of_k=k_cur, score_mode="all_args", src_cat8=False,
        )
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
        "src_pct": 0.0,
        "wall": time.time() - ts,
    }


def main():
    seeds = [101, 202, 303]
    tasks = [("U0_T512_crn_base", s, R4.BASE_CAT_W) for s in seeds] + [
        ("U7_T512_bridge_w3", s, BRIDGE_W) for s in seeds
    ]
    print(f"Running CRN control U0 + Bridge weights U7 ({len(tasks)} runs, 6 workers)...", flush=True)
    with mp.Pool(6, initializer=R4._init_worker) as pool:
        res = list(pool.map(_run_extra, tasks))
    for r in res:
        print(
            f"  [s={r['seed']}] {r['name']:22s} args={r['unseen_args']:.5f} all={r['unseen_all']:.5f} "
            f"(syn={r['unseen_synth']:.4f} cpy={r['unseen_copy']:.4f}) "
            f"arg%={r['arg_pct']:4.1f}% w67={r['w67_share']:4.1f}% gap={r['mem_gap']:+.4f} [{r['wall']:.1f}s]",
            flush=True,
        )

    p = "/workspace/group_b_phase3/ablation_round4_results.pkl"
    with open(p, "rb") as f:
        d = pickle.load(f)
    for nm in ("U0_T512_crn_base", "U7_T512_bridge_w3"):
        d[nm] = sorted([x for x in res if x["name"] == nm], key=lambda x: x["seed"])
    with open(p, "wb") as f:
        pickle.dump(d, f)

    u0 = d["U0_T512_crn_base"]
    u0_a = [x["unseen_args"] for x in u0]
    u0_l = [x["unseen_all"] for x in u0]
    u0_s = [x["unseen_synth"] for x in u0]
    u0_c = [x["unseen_copy"] for x in u0]
    u0_w = [x["w67_share"] for x in u0]
    print("\n=== TRUE 100% CRN-PAIRED CONTRASTS vs U0_T512_crn_base (IDENTICAL RNG STREAM) ===", flush=True)
    print(
        f"  U0_T512_crn_base      : args={np.mean(u0_a):.5f} (std={np.std(u0_a):.5f}) "
        f"all={np.mean(u0_l):.5f} syn={np.mean(u0_s):.5f} cpy={np.mean(u0_c):.5f} w67={np.mean(u0_w):.1f}%",
        flush=True,
    )
    order = [
        "U1_T512_copy_tilt",
        "U2_T512_src_cat8",
        "U3_T512_obs_ctrl",
        "U4_T512_uniform_loss",
        "U5_T512_copy_best3",
        "U6_T512_2tier_ab4",
        "U7_T512_bridge_w3",
    ]
    for nm in order:
        rs = d[nm]
        da = [rs[i]["unseen_args"] - u0[i]["unseen_args"] for i in range(3)]
        ds = [rs[i]["unseen_synth"] - u0[i]["unseen_synth"] for i in range(3)]
        dc = [rs[i]["unseen_copy"] - u0[i]["unseen_copy"] for i in range(3)]
        dl = [rs[i]["unseen_all"] - u0[i]["unseen_all"] for i in range(3)]
        wa = sum(x < 0 for x in da)
        wc = sum(x < 0 for x in dc)
        ws = sum(x < 0 for x in ds)
        print(
            f"  {nm:22s} vs U0: args={np.mean(da):+.5f} ({da[0]:+.4f}, {da[1]:+.4f}, {da[2]:+.4f}) wins={wa}/3 | "
            f"syn={np.mean(ds):+.4f}({ws}/3) cpy={np.mean(dc):+.4f}({wc}/3) | all={np.mean(dl):+.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
