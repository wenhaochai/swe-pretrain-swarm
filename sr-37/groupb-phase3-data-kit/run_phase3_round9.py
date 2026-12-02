"""Round-9 Boundary & Stacking Check on top of Y3_T512_w3_k3_to_85 (2.98745, 3/3 wins vs W3):
  - Z1_T512_w3_k5_to_85  : Stack Y2 (intra-doc best-of-5) + Y3 (k_off=0.85) on SWEET_W48
  - Z2_T512_w3_k3_to_100 : Boundary check — keep intra-doc best-of-3 all the way to frac=1.00 (no k=1 polish)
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


def _run_z12(task):
    name, seed, k_body, k_off_frac = task
    ts = time.time()
    train_docs = R4._G_DATA["train"]
    val_docs = R4._G_DATA["val"]
    gold7_docs = R4._G_DATA["pools"]["gold7_bal"]
    steps, B, T = 180, 1, 512
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 30000)
    deck_rng = np.random.default_rng(seed + 90000)
    train_deck = _EpochDeck(len(train_docs), deck_rng)
    extra_deck = _EpochDeck(len(gold7_docs), deck_rng)

    model = R4.Inkling1PassMini(vocab=4096, d=96, n_layers=4, n_heads=4, win=64)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-3, betas=(0.9, 0.95), weight_decay=0.05)

    arg_toks = 0
    tot_toks = 0
    w67_sum = 0.0
    wtot_sum = 0.0
    train_hits = np.zeros(len(train_docs), dtype=np.int32)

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
        k_cur = k_body if frac < k_off_frac else 1
        if frac < 0.70:
            pe = 0.50
        elif frac < 0.85:
            pe = 0.50 * (1.0 - (frac - 0.70) / 0.15)
        else:
            pe = 0.0
        use_extra = (pe > 0.0 and rng.random() < pe)
        docs_cur = gold7_docs if use_extra else train_docs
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
        if not use_extra:
            train_hits[di] += 1

        xb = torch.from_numpy(seq[:-1].astype(np.int64)).unsqueeze(0)
        yb = torch.from_numpy(seq[1:].astype(np.int64)).unsqueeze(0)
        cb = cat[1:][None, :]
        wb = torch.from_numpy(SWEET_W48[np.minimum(cb, len(SWEET_W48) - 1)].astype(np.float32))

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
        "train_cov": float((train_hits > 0).mean()),
        "train_max_hit": int(train_hits.max()),
        "wall": time.time() - ts,
    }


def main():
    seeds = [101, 202, 303]
    tasks = (
        [("Z1_T512_w3_k5_to_85", s, 5, 0.85) for s in seeds]
        + [("Z2_T512_w3_k3_to_100", s, 3, 1.01) for s in seeds]
    )
    print(f"Running Round-9 Boundary & Stacking Z1..Z2 ({len(tasks)} runs, 6 workers — 1 wave)...", flush=True)
    with mp.Pool(6, initializer=R4._init_worker) as pool:
        res = list(pool.map(_run_z12, tasks))
    for r in res:
        print(
            f"  [s={r['seed']}] {r['name']:24s} args={r['unseen_args']:.5f} all={r['unseen_all']:.5f} "
            f"(syn={r['unseen_synth']:.4f} cpy={r['unseen_copy']:.4f}) "
            f"arg%={r['arg_pct']:4.1f}% w67={r['w67_share']:4.1f}% cov={100*r['train_cov']:5.1f}%(max={r['train_max_hit']}) "
            f"gap={r['mem_gap']:+.4f} [{r['wall']:.1f}s]",
            flush=True,
        )

    p = "/workspace/group_b_phase3/ablation_round4_results.pkl"
    with open(p, "rb") as f:
        d = pickle.load(f)
    for nm in ("Z1_T512_w3_k5_to_85", "Z2_T512_w3_k3_to_100"):
        d[nm] = sorted([x for x in res if x["name"] == nm], key=lambda x: x["seed"])
    with open(p, "wb") as f:
        pickle.dump(d, f)

    y3 = d["Y3_T512_w3_k3_to_85"]
    w3 = d["W3_T512_intra_doc_best3"]
    print("\n=== ROUND-9 BOUNDARY & STACKING TABLE (vs Y3_w3_k3_to_85 & W3) ===", flush=True)
    for nm in (
        "W3_T512_intra_doc_best3",
        "Y2_T512_w3_intra_k5",
        "Y3_T512_w3_k3_to_85",
        "Z1_T512_w3_k5_to_85",
        "Z2_T512_w3_k3_to_100",
    ):
        rs = d[nm]
        dy = [rs[i]["unseen_args"] - y3[i]["unseen_args"] for i in range(3)]
        dw = [rs[i]["unseen_args"] - w3[i]["unseen_args"] for i in range(3)]
        ds = [rs[i]["unseen_synth"] - y3[i]["unseen_synth"] for i in range(3)]
        dc = [rs[i]["unseen_copy"] - y3[i]["unseen_copy"] for i in range(3)]
        wy = sum(x < 0 for x in dy)
        ww = sum(x < 0 for x in dw)
        print(
            f"  {nm:24s} args={np.mean([x['unseen_args'] for x in rs]):.5f} "
            f"(vs Y3:{np.mean(dy):+.5f} {wy}/3 | vs W3:{np.mean(dw):+.5f} {ww}/3) "
            f"syn={np.mean(ds):+.4f} cpy={np.mean(dc):+.4f} "
            f"arg%={np.mean([x['arg_pct'] for x in rs]):.1f}% w67={np.mean([x['w67_share'] for x in rs]):.1f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
