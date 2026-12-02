"""Round-5 CRN-paired test on 1-pass Inkling 2 Mini (T=512):
  - V1_T512_ctx2args_curr : Two-phase loss-weight curriculum (BASE_CAT_W for frac<0.40 to form
                            clean copy/induction heads, SWEET_W50 for frac>=0.40 to focus args)
  - V2_T512_sweet_w48     : Static intermediate point (w67~48%) pinning the inverted-U peak between
                            U0 (33%), V2 (48%), U8 (58%), and U7 (76%).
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
from run_phase3_round4b import SWEET_W50

SWEET_W48 = np.array([0.25, 0.25, 0.35, 0.40, 0.40, 0.40, 1.85, 1.85], dtype=np.float32)


def _run_v12(task):
    name, seed, mode = task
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

        if mode == "ctx2args_curr":
            lut_cur = R4.BASE_CAT_W if frac < 0.40 else SWEET_W50
        else:
            lut_cur = SWEET_W48

        xb, yb, wb, cb, _ = R4.sample_batch_r4(
            docs_cur, rng, B=B, T=T, lut=lut_cur,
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
    tasks = [("V1_T512_ctx2args_curr", s, "ctx2args_curr") for s in seeds] + [
        ("V2_T512_sweet_w48", s, "sweet_w48") for s in seeds
    ]
    print(f"Running Round-5 CRN test V1 + V2 ({len(tasks)} runs, 6 workers)...", flush=True)
    with mp.Pool(6, initializer=R4._init_worker) as pool:
        res = list(pool.map(_run_v12, tasks))
    for r in res:
        print(
            f"  [s={r['seed']}] {r['name']:24s} args={r['unseen_args']:.5f} all={r['unseen_all']:.5f} "
            f"(syn={r['unseen_synth']:.4f} cpy={r['unseen_copy']:.4f}) "
            f"arg%={r['arg_pct']:4.1f}% w67={r['w67_share']:4.1f}% gap={r['mem_gap']:+.4f} [{r['wall']:.1f}s]",
            flush=True,
        )

    p = "/workspace/group_b_phase3/ablation_round4_results.pkl"
    with open(p, "rb") as f:
        d = pickle.load(f)
    for nm in ("V1_T512_ctx2args_curr", "V2_T512_sweet_w48"):
        d[nm] = sorted([x for x in res if x["name"] == nm], key=lambda x: x["seed"])
    with open(p, "wb") as f:
        pickle.dump(d, f)

    u0 = d["U0_T512_crn_base"]
    u8 = d["U8_T512_sweet_w50"]
    print("\n=== FULL INVERTED-U & CURRICULUM TABLE (CRN-PAIRED vs U0 & U8) ===", flush=True)
    for nm in ("U4_T512_uniform_loss", "U0_T512_crn_base", "V2_T512_sweet_w48", "V1_T512_ctx2args_curr", "U8_T512_sweet_w50", "U7_T512_bridge_w3"):
        rs = d[nm]
        da0 = [rs[i]["unseen_args"] - u0[i]["unseen_args"] for i in range(3)]
        da8 = [rs[i]["unseen_args"] - u8[i]["unseen_args"] for i in range(3)]
        ds0 = [rs[i]["unseen_synth"] - u0[i]["unseen_synth"] for i in range(3)]
        dc0 = [rs[i]["unseen_copy"] - u0[i]["unseen_copy"] for i in range(3)]
        w0 = sum(x < 0 for x in da0)
        w8 = sum(x < 0 for x in da8)
        print(
            f"  {nm:24s} args={np.mean([x['unseen_args'] for x in rs]):.5f} "
            f"(vs U0:{np.mean(da0):+.5f} {w0}/3 | vs U8:{np.mean(da8):+.5f} {w8}/3) "
            f"syn={np.mean([x['unseen_synth'] for x in rs]):.4f}({np.mean(ds0):+.4f}) "
            f"cpy={np.mean([x['unseen_copy'] for x in rs]):.4f}({np.mean(dc0):+.4f}) "
            f"all={np.mean([x['unseen_all'] for x in rs]):.4f} w67={np.mean([x['w67_share'] for x in rs]):.1f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
