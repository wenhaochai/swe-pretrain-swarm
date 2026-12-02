"""Round-10 Context-Backed Intra-Doc Window Selection & Orphan-Prefix Damping (CRN-paired on Y3 & Z2):
  - A1_T512_y3_prefix_damp    : Y3 + linear weight ramp (0.25->1.0) over first T//8 tokens when crop start lo > 0
  - A2_T512_y3_ctx_arg_score  : Y3 + intra-doc best-of-3 scored on context-backed tail `cat[1 + T//4 :]`
  - A3_T512_z2_ctx_arg_score  : Z2 (k_off=1.00) + intra-doc best-of-3 scored on context-backed tail `cat[1 + T//4 :]`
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
from run_phase3_round6 import _EpochDeck


def _crop_doc_window_ex(doc, rng, T: int, ctx_tail_only: bool = False):
    L = len(doc["ids"])
    s = int(rng.integers(0, max(1, L - T)))
    seq = doc["ids"][s : s + T + 1]
    cat = doc["cat"][s : s + T + 1]
    c_score = cat[1 + (T // 4) :] if ctx_tail_only else cat[1:]
    dens = float(((c_score == 6) | (c_score == 7)).mean())
    return seq, cat, dens, s


def _run_a123(task):
    name, seed, k_off_frac, prefix_damp, ctx_tail_only = task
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

    ramp = np.ones(T, dtype=np.float32)
    ramp[: T // 8] = np.linspace(0.25, 1.0, T // 8, dtype=np.float32)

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
        k_cur = 3 if frac < k_off_frac else 1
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
            s_c, c_c, dens, s_lo = _crop_doc_window_ex(docs_cur[di], rng, T, ctx_tail_only=ctx_tail_only)
            if dens > best_sc:
                best_sc = dens
                best_win = (s_c, c_c, s_lo)
        seq, cat, s_lo = best_win
        if not use_extra:
            train_hits[di] += 1

        xb = torch.from_numpy(seq[:-1].astype(np.int64)).unsqueeze(0)
        yb = torch.from_numpy(seq[1:].astype(np.int64)).unsqueeze(0)
        cb = cat[1:][None, :]
        w_np = SWEET_W48[np.minimum(cb, len(SWEET_W48) - 1)].astype(np.float32)
        if prefix_damp and s_lo > 0:
            w_np = w_np * ramp[None, :]
        wb = torch.from_numpy(w_np)

        is_arg = (cb == 6) | (cb == 7)
        arg_toks += int(is_arg.sum())
        tot_toks += int(cb.size)
        w67_sum += float(w_np[is_arg].sum())
        wtot_sum += float(w_np.sum())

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
        [("A1_T512_y3_prefix_damp", s, 0.85, True, False) for s in seeds]
        + [("A2_T512_y3_ctx_arg_score", s, 0.85, False, True) for s in seeds]
        + [("A3_T512_z2_ctx_arg_score", s, 1.01, False, True) for s in seeds]
    )
    print(f"Running Round-10 Context-Backed Scoring & Prefix Damp A1..A3 ({len(tasks)} runs, 6 workers)...", flush=True)
    with mp.Pool(6, initializer=R4._init_worker) as pool:
        res = list(pool.map(_run_a123, tasks))
    for r in res:
        print(
            f"  [s={r['seed']}] {r['name']:26s} args={r['unseen_args']:.5f} all={r['unseen_all']:.5f} "
            f"(syn={r['unseen_synth']:.4f} cpy={r['unseen_copy']:.4f}) "
            f"arg%={r['arg_pct']:4.1f}% w67={r['w67_share']:4.1f}% cov={100*r['train_cov']:5.1f}%(max={r['train_max_hit']}) "
            f"gap={r['mem_gap']:+.4f} [{r['wall']:.1f}s]",
            flush=True,
        )

    p = "/workspace/group_b_phase3/ablation_round4_results.pkl"
    with open(p, "rb") as f:
        d = pickle.load(f)
    for nm in ("A1_T512_y3_prefix_damp", "A2_T512_y3_ctx_arg_score", "A3_T512_z2_ctx_arg_score"):
        d[nm] = sorted([x for x in res if x["name"] == nm], key=lambda x: x["seed"])
    with open(p, "wb") as f:
        pickle.dump(d, f)

    y3 = d["Y3_T512_w3_k3_to_85"]
    z2 = d["Z2_T512_w3_k3_to_100"]
    print("\n=== ROUND-10 CONTRASTS (vs Y3_w3_k3_to_85 & Z2_w3_k3_to_100) ===", flush=True)
    for nm in (
        "Y3_T512_w3_k3_to_85",
        "A1_T512_y3_prefix_damp",
        "A2_T512_y3_ctx_arg_score",
        "Z2_T512_w3_k3_to_100",
        "A3_T512_z2_ctx_arg_score",
    ):
        rs = d[nm]
        dy = [rs[i]["unseen_args"] - y3[i]["unseen_args"] for i in range(3)]
        dz = [rs[i]["unseen_args"] - z2[i]["unseen_args"] for i in range(3)]
        ds = [rs[i]["unseen_synth"] - z2[i]["unseen_synth"] for i in range(3)]
        dc = [rs[i]["unseen_copy"] - z2[i]["unseen_copy"] for i in range(3)]
        wy = sum(x < 0 for x in dy)
        wz = sum(x < 0 for x in dz)
        print(
            f"  {nm:26s} args={np.mean([x['unseen_args'] for x in rs]):.5f} "
            f"(vs Y3:{np.mean(dy):+.5f} {wy}/3 | vs Z2:{np.mean(dz):+.5f} {wz}/3) "
            f"syn={np.mean(ds):+.4f} cpy={np.mean(dc):+.4f} "
            f"arg%={np.mean([x['arg_pct'] for x in rs]):.1f}% w67={np.mean([x['w67_share'] for x in rs]):.1f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
