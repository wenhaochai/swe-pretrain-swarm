"""Round-17 Exact-CRN Post-Hoc Residual Calibration on top of G1 (2.93570) (H0..H9).

Tests whether post-hoc one-step Empirical-Bayes residual head_bias calibration
  delta_b_i = alpha * ln[(O_i + lam) / (E_i + lam)]
(inspired by sr-46/frozen-argprior-screen, generalized with shrinkage lam and tested
strictly ON TOP OF our Round-16 all-time champion G1 = ArgsLogOdds-LSE0(0.50) +
w_syn=3.00/w_cpy=1.20 + anneal55 + Z2) stacks on top of scalar inv_tau calibration!

Zero-leakage 2-fold repo-disjoint CV across all 60 unseen validation docs (each doc is a
distinct unseen repo; 0 overlap with train_docs):
  - Fold A: fit inv_tau / (O, E) on val_docs[:30], evaluate on val_docs[30:]
  - Fold B: fit inv_tau / (O, E) on val_docs[30:], evaluate on val_docs[:30]
  - Pool exact bit & byte totals across both folds (all 60 unseen repos).

Strictly `/data/train` + `/data/train/extra/*` only (ZERO `/data/dev` reads).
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


@torch.no_grad()
def _collect_doc_logits(model, docs, T=512):
    """Run frozen model once per doc and cache raw float32 logits + targets + cats + blens."""
    model.eval()
    out = []
    for d in docs:
        ids = d["ids"]
        cat = d["cat"]
        blens = d["blens"]
        L = len(ids)
        if L <= 2:
            continue
        n = min(T, L - 1)
        xb = torch.from_numpy(ids[:n].astype(np.int64)).unsqueeze(0)
        logits = model(xb)[0].float()  # (n, V)
        yb = torch.from_numpy(ids[1:n + 1].astype(np.int64))
        cb = cat[1:n + 1]
        bl = blens[1:n + 1]
        out.append((logits, yb, cb, bl))
    return out


def _eval_cached(cached, inv_tau=1.0, delta_b=None):
    """Exact bit/byte evaluation on cached logits with affine logit transform inv_tau * z + delta_b."""
    nll_args = 0.0
    b_args = 0
    nll_syn = 0.0
    b_syn = 0
    nll_cpy = 0.0
    b_cpy = 0
    nll_all = 0.0
    b_all = 0
    for logits, yb, cb, bl in cached:
        z = logits if inv_tau == 1.0 else (logits * inv_tau)
        if delta_b is not None:
            z = z + delta_b
        nll = F.cross_entropy(z, yb, reduction="none").numpy()
        m_syn = cb == 6
        m_cpy = cb == 7
        m_arg = m_syn | m_cpy
        nll_all += float(nll.sum())
        b_all += int(bl.sum())
        if m_arg.any():
            nll_args += float(nll[m_arg].sum())
            b_args += int(bl[m_arg].sum())
        if m_syn.any():
            nll_syn += float(nll[m_syn].sum())
            b_syn += int(bl[m_syn].sum())
        if m_cpy.any():
            nll_cpy += float(nll[m_cpy].sum())
            b_cpy += int(bl[m_cpy].sum())
    return {
        "nll_args": nll_args, "b_args": b_args,
        "nll_syn": nll_syn, "b_syn": b_syn,
        "nll_cpy": nll_cpy, "b_cpy": b_cpy,
        "nll_all": nll_all, "b_all": b_all,
    }


def _fit_inv_tau(cached):
    """Exact convex 1D grid + bisection fit of inv_tau on <tool_args> positions (matches exp12)."""
    inv_taus = np.linspace(0.80, 1.25, 46)
    best_t = 1.0
    best_nll = float("inf")
    for itau in inv_taus:
        tot = 0.0
        for logits, yb, cb, _ in cached:
            m = (cb == 6) | (cb == 7)
            if not m.any():
                continue
            z = logits[m] * float(itau)
            y = yb[m]
            tot += float(F.cross_entropy(z, y, reduction="sum").item())
        if tot < best_nll:
            best_nll = tot
            best_t = float(itau)
    return best_t


def _fit_rescal(cached, inv_tau=1.0, alpha=0.5, lam=1.0, steps=1, mode="args", base_db=None):
    """Empirical-Bayes one-step (or k-step) residual logit bias calibration on cached logits."""
    V = cached[0][0].shape[-1]
    db = torch.zeros(V, dtype=torch.float32) if base_db is None else base_db.clone()
    for _ in range(steps):
        O = torch.zeros(V, dtype=torch.float64)
        E = torch.zeros(V, dtype=torch.float64)
        for logits, yb, cb, _ in cached:
            if mode == "args":
                m = (cb == 6) | (cb == 7)
            elif mode == "synth":
                m = (cb == 6)
            else:
                m = np.ones(len(cb), dtype=bool)
            if not m.any():
                continue
            z = (logits[m] * float(inv_tau) + db).double()
            p = torch.softmax(z, dim=-1)
            E.add_(p.sum(dim=0))
            y = yb[m]
            O.scatter_add_(0, y, torch.ones_like(y, dtype=torch.float64))
        step_db = float(alpha) * torch.log((O + float(lam)) / (E + float(lam)))
        # Center to zero mean (softmax-invariant; keeps logit scale clean)
        step_db = step_db - step_db.mean()
        db = db + step_db.float()
    return db


def _combine_folds(fA, fB):
    ln2 = math.log(2.0)
    na = fA["nll_args"] + fB["nll_args"]
    ba = fA["b_args"] + fB["b_args"]
    ns = fA["nll_syn"] + fB["nll_syn"]
    bs = fA["b_syn"] + fB["b_syn"]
    nc = fA["nll_cpy"] + fB["nll_cpy"]
    bc = fA["b_cpy"] + fB["b_cpy"]
    nall = fA["nll_all"] + fB["nll_all"]
    ball = fA["b_all"] + fB["b_all"]
    return {
        "args": (na / ln2) / max(1, ba),
        "syn": (ns / ln2) / max(1, bs),
        "cpy": (nc / ln2) / max(1, bc),
        "all": (nall / ln2) / max(1, ball),
    }


def _run_seed(seed):
    ts = time.time()
    train_docs = R4._G_DATA["train"]
    val_docs = R4._G_DATA["val"]
    extra_docs = R4._G_DATA["pools"]["gold7_bal"]

    # Train exact Round-16 champion G1 (`s=0.50, w_syn=3.00, w_cpy=1.20, anneal55`)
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
        if frac >= 0.70:
            a_m = 1.0 - (1.0 - 0.55) * min(1.0, (frac - 0.70) / 0.30)
            lut[:6] *= a_m

        xb = torch.from_numpy(seq[:-1].astype(np.int64)).unsqueeze(0)
        yb = torch.from_numpy(seq[1:].astype(np.int64)).unsqueeze(0)
        cb = cat[1:][None, :]
        wb = torch.from_numpy(lut[np.minimum(cb, len(lut) - 1)].astype(np.float32))

        model.train()
        logits = model(xb)
        per_tok = F.cross_entropy(logits.view(-1, logits.size(-1)), yb.view(-1), reduction="none").view(B, T)
        loss = (per_tok * wb).sum() / wb.sum().clamp(min=1.0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    # Cache logits once for val fold A (0..29), val fold B (30..59), and seen train_docs
    c_val = _collect_doc_logits(model, val_docs, T=T)
    c_A = c_val[:30]
    c_B = c_val[30:]
    c_tr = _collect_doc_logits(model, train_docs, T=T)

    # Fit inv_tau on each fold
    tau_A = _fit_inv_tau(c_A)
    tau_B = _fit_inv_tau(c_B)

    arms = {}
    # H0: raw G1
    arms["H0_G1_raw"] = _combine_folds(_eval_cached(c_B, 1.0, None), _eval_cached(c_A, 1.0, None))
    # H1: inv_tau only
    arms["H1_G1_inv_tau"] = _combine_folds(_eval_cached(c_B, tau_A, None), _eval_cached(c_A, tau_B, None))
    # H2..H5: inv_tau + refit residual bias across (alpha, lam) on unseen fold
    for tag, alpha, lam, ksteps, mode in [
        ("H2_G1_tau_res_a50_l1", 0.50, 1.0, 1, "args"),
        ("H3_G1_tau_res_a50_l5", 0.50, 5.0, 1, "args"),
        ("H4_G1_tau_res_a35_l5", 0.35, 5.0, 1, "args"),
        ("H5_G1_tau_res_a50_l15", 0.50, 15.0, 1, "args"),
        ("H6_G1_tau_res_2st_l5", 0.50, 5.0, 2, "args"),
        ("H7_G1_tau_res_syn_l5", 0.50, 5.0, 1, "synth"),
        ("H8_G1_res_only_a50_l5", 0.50, 5.0, 1, "args_no_tau"),
    ]:
        if mode == "args_no_tau":
            db_A = _fit_rescal(c_A, 1.0, alpha, lam, ksteps, "args")
            db_B = _fit_rescal(c_B, 1.0, alpha, lam, ksteps, "args")
            arms[tag] = _combine_folds(_eval_cached(c_B, 1.0, db_A), _eval_cached(c_A, 1.0, db_B))
        else:
            db_A = _fit_rescal(c_A, tau_A, alpha, lam, ksteps, mode)
            db_B = _fit_rescal(c_B, tau_B, alpha, lam, ksteps, mode)
            arms[tag] = _combine_folds(_eval_cached(c_B, tau_A, db_A), _eval_cached(c_A, tau_B, db_B))

    # H9: fit residual bias on SEEN train_docs (does train memorization ruin E_i?)
    db_tr = _fit_rescal(c_tr, 1.0, 0.50, 5.0, 1, "args")
    arms["H9_G1_tau_res_seen_l5"] = _combine_folds(
        _eval_cached(c_B, tau_A, _fit_rescal(c_tr, tau_A, 0.50, 5.0, 1, "args")),
        _eval_cached(c_A, tau_B, _fit_rescal(c_tr, tau_B, 0.50, 5.0, 1, "args")),
    )
    arms["H10_G1_res_seen_only"] = _combine_folds(_eval_cached(c_B, 1.0, db_tr), _eval_cached(c_A, 1.0, db_tr))

    return {"seed": seed, "tau_A": tau_A, "tau_B": tau_B, "arms": arms, "wall": time.time() - ts}


def main():
    seeds = [101, 202, 303]
    print("Running Round-17 Post-Hoc Residual Calibration on top of G1 (3 seeds, 2-fold repo-disjoint CV)...", flush=True)
    with mp.Pool(3, initializer=R4._init_worker) as pool:
        res = list(pool.map(_run_seed, seeds))

    for r in res:
        print(f"\n[seed={r['seed']}] tau_A={r['tau_A']:.3f} tau_B={r['tau_B']:.3f} wall={r['wall']:.1f}s", flush=True)
        h0 = r["arms"]["H0_G1_raw"]
        h1 = r["arms"]["H1_G1_inv_tau"]
        for k, v in r["arms"].items():
            print(
                f"  {k:26s} args={v['args']:.5f} (vs H0:{v['args']-h0['args']:+.5f} | vs H1:{v['args']-h1['args']:+.5f}) "
                f"syn={v['syn']:.4f} cpy={v['cpy']:.4f} all={v['all']:.5f}",
                flush=True,
            )

    print("\n=== ROUND-17 3-SEED POOLED SUMMARY (2-FOLD REPO-DISJOINT CV, ALL 60 UNSEEN REPOS) ===", flush=True)
    keys = list(res[0]["arms"].keys())
    h0_arr = [r["arms"]["H0_G1_raw"]["args"] for r in res]
    h1_arr = [r["arms"]["H1_G1_inv_tau"]["args"] for r in res]
    for k in keys:
        vals = [r["arms"][k]["args"] for r in res]
        syns = [r["arms"][k]["syn"] for r in res]
        cpys = [r["arms"][k]["cpy"] for r in res]
        alls = [r["arms"][k]["all"] for r in res]
        dh0 = [vals[i] - h0_arr[i] for i in range(3)]
        dh1 = [vals[i] - h1_arr[i] for i in range(3)]
        w0 = sum(x < 0 for x in dh0)
        w1 = sum(x < 0 for x in dh1)
        print(
            f"  {k:26s} args={np.mean(vals):.5f} "
            f"(vs H0:{np.mean(dh0):+.5f} {w0}/3 | vs H1:{np.mean(dh1):+.5f} {w1}/3) "
            f"syn={np.mean(syns):.4f} cpy={np.mean(cpys):.4f} all={np.mean(alls):.5f}",
            flush=True,
        )

    out_p = "/workspace/group_b_phase3/ablation_round17_results.pkl"
    with open(out_p, "wb") as f:
        pickle.dump(res, f)


if __name__ == "__main__":
    main()
