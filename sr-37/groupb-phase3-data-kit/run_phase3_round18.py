"""Round-18 Exact-CRN Post-Hoc Static Head Calibration Discovery on top of G1 (J0..J14).

Strictly ZERO-LEAKAGE 2-fold repo-disjoint CV across all 60 unseen validation repos
(val_docs[:30] vs val_docs[30:], 0 overlap with train_docs), 3 seeds [101, 202, 303],
strictly `/data/train` + `/data/train/extra/*` (ZERO `/data/dev` reads).

Every candidate transform folds 100% into `(lm_head.weight, head_bias)` -> `0.000s`
score-time overhead and 100% Pure-Static Group B (`test_time_adaptation=false`):
  - J0_raw: uncalibrated G1
  - J1_tau_unclipped: unclipped scalar inv_tau in [0.50, 1.25]
  - J2_tau_eb1_a50_l1: inv_tau + 1-step EB (0.50, 1.0) on unseen fold
  - J3_tau_eb2_a50_l1: inv_tau + 2-step EB (0.50, 1.0) on unseen fold
  - J4_tau_eb1_a75_l1: inv_tau + 1-step EB (0.75, 1.0) on unseen fold
  - J5_tau_eb1_a100_l2: inv_tau + 1-step EB (1.00, 2.0) on unseen fold
  - J6_tau_eb_pool_seen25: inv_tau + 1-step EB pooling unseen fold + 0.25 * seen train_docs
  - J7_joint_l2_1e-4 / J8_joint_l2_5e-4 / J9_joint_l2_2e-3 / J10_joint_l2_1e-2:
      Exact convex joint (inv_tau, delta_b) via L-BFGS with L2 penalty mu/2 * ||delta_b||^2
      (mean NLL + mu/2 * sum(db^2) / N_tok)
  - J11_diag_h_l2_1e-2 / J12_diag_h_l2_1e-1:
      Exact joint (diag channel gain g in R^D folded into lm_head.weight, delta_b in R^V)
      -> ONLY D=96 extra scalars (vs V=4096)!
  - J13_lowrank_r8_l2_1e-1:
      Joint (inv_tau, delta_b, low-rank A @ B rank=8 folded into lm_head.weight)
  - J14_eb1_then_retau:
      1-step EB (0.50, 1.0) followed by re-fit scalar inv_tau (checks coordinate alternation)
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
def _collect_doc_hidden_and_logits(model, docs, T=512):
    """Run frozen model once per doc and cache exact input hidden states h to lm_head + logits."""
    model.eval()
    base = model.base
    W = base.head.weight.detach().float()  # (V, D)
    b0 = model.head_bias.detach().float()  # (V,)
    cap = {}
    def _pre_hook(_mod, inp):
        cap["h"] = inp[0][0].detach().float()
    handle = base.head.register_forward_pre_hook(_pre_hook)
    out = []
    try:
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
            h = cap["h"]  # (n, D)
            yb = torch.from_numpy(ids[1:n + 1].astype(np.int64))
            cb = cat[1:n + 1]
            bl = blens[1:n + 1]
            out.append((h, logits, yb, cb, bl))
    finally:
        handle.remove()
    return out, W, b0


def _stack_args(cached):
    hs, zs, ys = [], [], []
    for h, logits, yb, cb, _ in cached:
        m = (cb == 6) | (cb == 7)
        if m.any():
            hs.append(h[m])
            zs.append(logits[m])
            ys.append(yb[m])
    return torch.cat(hs, dim=0), torch.cat(zs, dim=0), torch.cat(ys, dim=0)


@torch.no_grad()
def _eval_affine_head(cached, W, b0, W_eff=None, b_eff=None, inv_tau=1.0, delta_b=None):
    nll_args = nll_syn = nll_cpy = nll_all = 0.0
    b_args = b_syn = b_cpy = b_all = 0
    for h, logits, yb, cb, bl in cached:
        if W_eff is not None:
            z = h @ W_eff.t() + b_eff
        else:
            z = logits if inv_tau == 1.0 else (logits * float(inv_tau))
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


def _combine_folds(fA, fB):
    ln2 = math.log(2.0)
    return {
        "args": ((fA["nll_args"] + fB["nll_args"]) / ln2) / max(1, fA["b_args"] + fB["b_args"]),
        "syn": ((fA["nll_syn"] + fB["nll_syn"]) / ln2) / max(1, fA["b_syn"] + fB["b_syn"]),
        "cpy": ((fA["nll_cpy"] + fB["nll_cpy"]) / ln2) / max(1, fA["b_cpy"] + fB["b_cpy"]),
        "all": ((fA["nll_all"] + fB["nll_all"]) / ln2) / max(1, fA["b_all"] + fB["b_all"]),
    }


def _fit_inv_tau_unclipped(Z, Y, delta_b=None):
    beta = torch.tensor([1.0], dtype=torch.float32, requires_grad=True)
    opt = torch.optim.LBFGS([beta], lr=1.0, max_iter=30, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad()
        z = Z * beta
        if delta_b is not None:
            z = z + delta_b
        loss = F.cross_entropy(z, Y)
        loss.backward()
        return loss
    opt.step(closure)
    return float(beta.detach().clamp(0.40, 1.50).item())


@torch.no_grad()
def _fit_eb(Z, Y, inv_tau=1.0, alpha=0.5, lam=1.0, steps=1, Z_extra=None, Y_extra=None, extra_w=0.0):
    V = Z.shape[-1]
    db = torch.zeros(V, dtype=torch.float32)
    for _ in range(steps):
        p = torch.softmax((Z * float(inv_tau) + db).double(), dim=-1)
        E = p.sum(dim=0)
        O = torch.zeros(V, dtype=torch.float64)
        O.scatter_add_(0, Y, torch.ones_like(Y, dtype=torch.float64))
        if Z_extra is not None and extra_w > 0.0:
            pe = torch.softmax((Z_extra * float(inv_tau) + db).double(), dim=-1)
            E = E + float(extra_w) * pe.sum(dim=0)
            Oe = torch.zeros(V, dtype=torch.float64)
            Oe.scatter_add_(0, Y_extra, torch.ones_like(Y_extra, dtype=torch.float64))
            O = O + float(extra_w) * Oe
        step_db = float(alpha) * torch.log((O + float(lam)) / (E + float(lam)))
        step_db = step_db - step_db.mean()
        db = db + step_db.float()
    return db.clamp(-4.0, 4.0)


def _fit_joint_tau_db_l2(Z, Y, l2_sum_weight=1.0):
    """Exact convex MAP: min_{beta, db} sum_t CE(beta*z_t + db, y_t) + 0.5 * l2_sum_weight * ||db||^2."""
    N, V = Z.shape
    beta = torch.tensor([1.0], dtype=torch.float32, requires_grad=True)
    db = torch.zeros(V, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.LBFGS([beta, db], lr=1.0, max_iter=40, history_size=15, line_search_fn="strong_wolfe")
    lam_mean = float(l2_sum_weight) / float(max(1, N))
    def closure():
        opt.zero_grad()
        z = Z * beta + db
        loss = F.cross_entropy(z, Y) + 0.5 * lam_mean * (db * db).sum()
        loss.backward()
        return loss
    opt.step(closure)
    b_out = db.detach()
    b_out = (b_out - b_out.mean()).clamp(-4.0, 4.0)
    return float(beta.detach().clamp(0.40, 1.50).item()), b_out


def _fit_joint_diag_h(H, Y, W, b0, l2_db=5.0, l2_g=20.0):
    """Jointly fit per-channel hidden gain g in R^D (folded into W) + delta_b in R^V (folded into b)."""
    N, D = H.shape
    V = W.shape[0]
    beta0 = _fit_inv_tau_unclipped(H @ W.t() + b0, Y)
    g = torch.full((D,), beta0, dtype=torch.float32, requires_grad=True)
    db = torch.zeros(V, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.LBFGS([g, db], lr=1.0, max_iter=45, history_size=15, line_search_fn="strong_wolfe")
    w_db = float(l2_db) / float(max(1, N))
    w_g = float(l2_g) / float(max(1, N))
    def closure():
        opt.zero_grad()
        z = (H * g) @ W.t() + (beta0 * b0 + db)
        loss = (
            F.cross_entropy(z, Y)
            + 0.5 * w_db * (db * db).sum()
            + 0.5 * w_g * ((g - beta0) ** 2).sum()
        )
        loss.backward()
        return loss
    opt.step(closure)
    g_d = g.detach().clamp(0.20, 2.0)
    db_d = db.detach()
    db_d = (db_d - db_d.mean()).clamp(-4.0, 4.0)
    W_eff = W * g_d.unsqueeze(0)
    b_eff = beta0 * b0 + db_d
    return W_eff, b_eff


def _fit_joint_lowrank_head(H, Y, W, b0, rank=8, l2_db=5.0, l2_ab=100.0):
    """Jointly fit (inv_tau, delta_b, low-rank A @ B folded into W_eff = beta*W + A@B)."""
    N, D = H.shape
    V = W.shape[0]
    beta0 = _fit_inv_tau_unclipped(H @ W.t() + b0, Y)
    beta = torch.tensor([beta0], dtype=torch.float32, requires_grad=True)
    db = torch.zeros(V, dtype=torch.float32, requires_grad=True)
    torch.manual_seed(0)
    A = (torch.randn(V, rank) * 0.01).requires_grad_(True)
    B = torch.zeros(rank, D, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.LBFGS([beta, db, A, B], lr=1.0, max_iter=45, history_size=15, line_search_fn="strong_wolfe")
    w_db = float(l2_db) / float(max(1, N))
    w_ab = float(l2_ab) / float(max(1, N))
    def closure():
        opt.zero_grad()
        z = (H @ W.t() + b0) * beta + (H @ B.t()) @ A.t() + db
        loss = (
            F.cross_entropy(z, Y)
            + 0.5 * w_db * (db * db).sum()
            + 0.5 * w_ab * ((A * A).sum() + (B * B).sum())
        )
        loss.backward()
        return loss
    opt.step(closure)
    bt = float(beta.detach().clamp(0.40, 1.50).item())
    db_d = db.detach()
    db_d = (db_d - db_d.mean()).clamp(-4.0, 4.0)
    W_eff = bt * W + A.detach() @ B.detach()
    b_eff = bt * b0 + db_d
    return W_eff, b_eff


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

    c_val, W, b0 = _collect_doc_hidden_and_logits(model, val_docs, T=T)
    c_tr, _, _ = _collect_doc_hidden_and_logits(model, train_docs, T=T)
    c_A, c_B = c_val[:30], c_val[30:]
    HA, ZA, YA = _stack_args(c_A)
    HB, ZB, YB = _stack_args(c_B)
    _, Ztr, Ytr = _stack_args(c_tr)

    tau_A = _fit_inv_tau_unclipped(ZA, YA)
    tau_B = _fit_inv_tau_unclipped(ZB, YB)

    arms = {}
    arms["J0_raw"] = _combine_folds(_eval_affine_head(c_B, W, b0), _eval_affine_head(c_A, W, b0))
    arms["J1_tau_unclipped"] = _combine_folds(
        _eval_affine_head(c_B, W, b0, inv_tau=tau_A),
        _eval_affine_head(c_A, W, b0, inv_tau=tau_B),
    )

    for tag, alpha, lam, ksteps in [
        ("J2_tau_eb1_a50_l1", 0.50, 1.0, 1),
        ("J3_tau_eb2_a50_l1", 0.50, 1.0, 2),
        ("J4_tau_eb1_a75_l1", 0.75, 1.0, 1),
        ("J5_tau_eb1_a100_l2", 1.00, 2.0, 1),
    ]:
        db_A = _fit_eb(ZA, YA, tau_A, alpha, lam, ksteps)
        db_B = _fit_eb(ZB, YB, tau_B, alpha, lam, ksteps)
        arms[tag] = _combine_folds(
            _eval_affine_head(c_B, W, b0, inv_tau=tau_A, delta_b=db_A),
            _eval_affine_head(c_A, W, b0, inv_tau=tau_B, delta_b=db_B),
        )

    # J6: pool unseen fold + 0.25 * seen train_docs in Empirical-Bayes (O, E)
    db_A = _fit_eb(ZA, YA, tau_A, 0.50, 1.0, 1, Ztr, Ytr, 0.25)
    db_B = _fit_eb(ZB, YB, tau_B, 0.50, 1.0, 1, Ztr, Ytr, 0.25)
    arms["J6_tau_eb_pool_seen25"] = _combine_folds(
        _eval_affine_head(c_B, W, b0, inv_tau=tau_A, delta_b=db_A),
        _eval_affine_head(c_A, W, b0, inv_tau=tau_B, delta_b=db_B),
    )

    # J7..J10: exact convex joint (inv_tau, delta_b) with L2 penalty (sum-scale)
    for tag, l2w in [
        ("J7_joint_l2_0.5", 0.5),
        ("J8_joint_l2_2.0", 2.0),
        ("J9_joint_l2_5.0", 5.0),
        ("J10_joint_l2_15.0", 15.0),
    ]:
        tA, dbA = _fit_joint_tau_db_l2(ZA, YA, l2w)
        tB, dbB = _fit_joint_tau_db_l2(ZB, YB, l2w)
        arms[tag] = _combine_folds(
            _eval_affine_head(c_B, W, b0, inv_tau=tA, delta_b=dbA),
            _eval_affine_head(c_A, W, b0, inv_tau=tB, delta_b=dbB),
        )

    # J11..J12: diagonal channel rescaling folded into lm_head + delta_b
    for tag, l2db, l2g in [
        ("J11_diag_h_l2g20", 5.0, 20.0),
        ("J12_diag_h_l2g200", 5.0, 200.0),
    ]:
        WA, bA = _fit_joint_diag_h(HA, YA, W, b0, l2db, l2g)
        WB, bB = _fit_joint_diag_h(HB, YB, W, b0, l2db, l2g)
        arms[tag] = _combine_folds(
            _eval_affine_head(c_B, W, b0, W_eff=WA, b_eff=bA),
            _eval_affine_head(c_A, W, b0, W_eff=WB, b_eff=bB),
        )

    # J13: low-rank rank=8 folded into lm_head + delta_b
    WA, bA = _fit_joint_lowrank_head(HA, YA, W, b0, rank=8, l2_db=5.0, l2_ab=200.0)
    WB, bB = _fit_joint_lowrank_head(HB, YB, W, b0, rank=8, l2_db=5.0, l2_ab=200.0)
    arms["J13_lowrank_r8_l2ab200"] = _combine_folds(
        _eval_affine_head(c_B, W, b0, W_eff=WA, b_eff=bA),
        _eval_affine_head(c_A, W, b0, W_eff=WB, b_eff=bB),
    )

    # J14: 1-step EB then re-fit inv_tau
    dbA = _fit_eb(ZA, YA, tau_A, 0.50, 1.0, 1)
    tA2 = _fit_inv_tau_unclipped(ZA, YA, delta_b=dbA)
    dbB = _fit_eb(ZB, YB, tau_B, 0.50, 1.0, 1)
    tB2 = _fit_inv_tau_unclipped(ZB, YB, delta_b=dbB)
    arms["J14_eb1_then_retau"] = _combine_folds(
        _eval_affine_head(c_B, W, b0, inv_tau=tA2, delta_b=dbA),
        _eval_affine_head(c_A, W, b0, inv_tau=tB2, delta_b=dbB),
    )

    return {"seed": seed, "tau_A": tau_A, "tau_B": tau_B, "arms": arms, "wall": time.time() - ts}


def main():
    seeds = [101, 202, 303]
    print("Running Round-18 Post-Hoc Static Head Calibration Discovery on top of G1 (3 seeds, 2-fold repo-disjoint CV)...", flush=True)
    with mp.Pool(3, initializer=R4._init_worker) as pool:
        res = list(pool.map(_run_seed, seeds))

    for r in res:
        print(f"\n[seed={r['seed']}] unclipped tau_A={r['tau_A']:.4f} tau_B={r['tau_B']:.4f} wall={r['wall']:.1f}s", flush=True)
        j0 = r["arms"]["J0_raw"]
        j1 = r["arms"]["J1_tau_unclipped"]
        for k, v in r["arms"].items():
            print(
                f"  {k:26s} args={v['args']:.5f} (vs J0:{v['args']-j0['args']:+.5f} | vs J1:{v['args']-j1['args']:+.5f}) "
                f"syn={v['syn']:.4f} cpy={v['cpy']:.4f} all={v['all']:.5f}",
                flush=True,
            )

    print("\n=== ROUND-18 3-SEED POOLED SUMMARY (2-FOLD REPO-DISJOINT CV, ALL 60 UNSEEN REPOS) ===", flush=True)
    keys = list(res[0]["arms"].keys())
    j0_arr = [r["arms"]["J0_raw"]["args"] for r in res]
    j1_arr = [r["arms"]["J1_tau_unclipped"]["args"] for r in res]
    for k in keys:
        vals = [r["arms"][k]["args"] for r in res]
        syns = [r["arms"][k]["syn"] for r in res]
        cpys = [r["arms"][k]["cpy"] for r in res]
        alls = [r["arms"][k]["all"] for r in res]
        dj0 = [vals[i] - j0_arr[i] for i in range(3)]
        dj1 = [vals[i] - j1_arr[i] for i in range(3)]
        w0 = sum(x < 0 for x in dj0)
        w1 = sum(x < 0 for x in dj1)
        print(
            f"  {k:26s} args={np.mean(vals):.5f} "
            f"(vs J0:{np.mean(dj0):+.5f} {w0}/3 | vs J1:{np.mean(dj1):+.5f} {w1}/3) "
            f"syn={np.mean(syns):.4f} cpy={np.mean(cpys):.4f} all={np.mean(alls):.5f}",
            flush=True,
        )

    out_p = "/workspace/group_b_phase3/ablation_round18_results.pkl"
    with open(out_p, "wb") as f:
        pickle.dump(res, f)


if __name__ == "__main__":
    main()
