"""Round-7 Causal Decomposition of Round-6 W3_intra_doc_best3 (-0.03945 vs V2, 3/3 wins!):
  - X1_T512_deck_only_k1   : Pure without-replacement epoch deck (K=1, NO best-of-3)
  - X2_T512_intra_best3_wr : Intra-doc best-of-3 WITH replacement (NO epoch deck — eliminates cross-doc bias only)
  - X3_T512_w3_plus_v1_curr: W3 (epoch deck + intra-doc best-of-3) + V1_ctx2args_curr (BASE_CAT_W -> SWEET_W50 at 0.40)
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
from run_phase3_round5 import SWEET_W48
from run_phase3_round6 import _EpochDeck, _crop_doc_window


def _run_x123(task):
    name, seed, mode = task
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
        k_cur = 3 if frac < 0.70 else 1
        if frac < 0.70:
            pe = 0.50
        elif frac < 0.85:
            pe = 0.50 * (1.0 - (frac - 0.70) / 0.15)
        else:
            pe = 0.0
        use_extra = (pe > 0.0 and rng.random() < pe)
        docs_cur = gold7_docs if use_extra else train_docs
        deck_cur = extra_deck if use_extra else train_deck

        if mode == "deck_only_k1":
            di = deck_cur.pop_one()
            seq, cat, _ = _crop_doc_window(docs_cur[di], rng, T)
            if not use_extra:
                train_hits[di] += 1
            lut_cur = SWEET_W48
        elif mode == "intra_best3_wr":
            di = int(rng.integers(0, len(docs_cur)))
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
            lut_cur = SWEET_W48
        else:  # w3_plus_v1_curr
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
            lut_cur = R4.BASE_CAT_W if frac < 0.40 else SWEET_W50

        xb = torch.from_numpy(seq[:-1].astype(np.int64)).unsqueeze(0)
        yb = torch.from_numpy(seq[1:].astype(np.int64)).unsqueeze(0)
        cb = cat[1:][None, :]
        wb = torch.from_numpy(lut_cur[np.minimum(cb, len(lut_cur) - 1)].astype(np.float32))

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
        [("X1_T512_deck_only_k1", s, "deck_only_k1") for s in seeds]
        + [("X2_T512_intra_best3_wr", s, "intra_best3_wr") for s in seeds]
        + [("X3_T512_w3_plus_v1_curr", s, "w3_plus_v1_curr") for s in seeds]
    )
    print(f"Running Round-7 Causal Decomposition X1..X3 ({len(tasks)} runs, 6 workers)...", flush=True)
    with mp.Pool(6, initializer=R4._init_worker) as pool:
        res = list(pool.map(_run_x123, tasks))
    for r in res:
        print(
            f"  [s={r['seed']}] {r['name']:24s} args={r['unseen_args']:.5f} all={r['unseen_all']:.5f} "
            f"(syn={r['unseen_synth']:.4f} cpy={r['unseen_copy']:.4f}) "
            f"arg%={r['arg_pct']:4.1f}% cov={100*r['train_cov']:5.1f}%(max={r['train_max_hit']}) "
            f"gap={r['mem_gap']:+.4f} [{r['wall']:.1f}s]",
            flush=True,
        )

    p = "/workspace/group_b_phase3/ablation_round4_results.pkl"
    with open(p, "rb") as f:
        d = pickle.load(f)
    for nm in ("X1_T512_deck_only_k1", "X2_T512_intra_best3_wr", "X3_T512_w3_plus_v1_curr"):
        d[nm] = sorted([x for x in res if x["name"] == nm], key=lambda x: x["seed"])
    with open(p, "wb") as f:
        pickle.dump(d, f)

    v2 = d["V2_T512_sweet_w48"]
    w3 = d["W3_T512_intra_doc_best3"]
    print("\n=== ROUND-7 CAUSAL DECOMPOSITION TABLE (vs V2_sweet_w48 & W3_intra_doc_best3) ===", flush=True)
    for nm in (
        "V2_T512_sweet_w48",
        "X1_T512_deck_only_k1",
        "X2_T512_intra_best3_wr",
        "W2_T512_seen_decay",
        "W3_T512_intra_doc_best3",
        "X3_T512_w3_plus_v1_curr",
    ):
        rs = d[nm]
        dv = [rs[i]["unseen_args"] - v2[i]["unseen_args"] for i in range(3)]
        dw = [rs[i]["unseen_args"] - w3[i]["unseen_args"] for i in range(3)]
        ds = [rs[i]["unseen_synth"] - v2[i]["unseen_synth"] for i in range(3)]
        dc = [rs[i]["unseen_copy"] - v2[i]["unseen_copy"] for i in range(3)]
        wv = sum(x < 0 for x in dv)
        ww = sum(x < 0 for x in dw)
        print(
            f"  {nm:24s} args={np.mean([x['unseen_args'] for x in rs]):.5f} "
            f"(vs V2:{np.mean(dv):+.5f} {wv}/3 | vs W3:{np.mean(dw):+.5f} {ww}/3) "
            f"syn={np.mean(ds):+.4f} cpy={np.mean(dc):+.4f} "
            f"arg%={np.mean([x['arg_pct'] for x in rs]):.1f}% w67={np.mean([x['w67_share'] for x in rs]):.1f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
