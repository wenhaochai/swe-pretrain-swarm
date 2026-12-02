"""Round-11 Asymmetric Args Weights & ArgsOnly-LSE0 Logit Prior on Z2_w3_k3_to_100 (2.97520):
  - B1_T512_z2_copy_heavy     : SWEET_W48 tilted copy>synth (cat6=1.45, cat7=2.25) on Z2
  - B2_T512_z2_synth_heavy    : SWEET_W48 tilted synth>copy (cat6=2.25, cat7=1.45) on Z2
  - B3_T512_z2_lse0_learn10   : Learnable ArgsOnly-LSE0 head_bias (scale=1.0, log p_args, lse=0) on Z2
  - B4_T512_z2_lse0_learn25   : Learnable ArgsOnly-LSE0 head_bias (scale=0.25, lse=0) on Z2
  - B5_T512_z2_lse0_fix10     : Frozen ArgsOnly-LSE0 head_bias (scale=1.0, log p_args, lse=0) on Z2
  - B6_T512_z2_logodds25_learn: Learnable 0.25*(log p_args - log p_all) shifted to lse=0 on Z2

Strictly /data/train + /data/train/extra/* only (ZERO /data/dev reads; 0-repo-overlap val).
Prior statistics are computed strictly from train_docs (zero val_docs leakage).
"""

import multiprocessing as mp
import pickle
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/workspace/group_b_phase3")
import run_phase3_round4 as R4
from run_phase3_round5 import SWEET_W48
from run_phase3_round6 import _EpochDeck, _crop_doc_window


COPY_HEAVY_W = np.array([0.25, 0.25, 0.35, 0.40, 0.40, 0.40, 1.45, 2.25], dtype=np.float32)
SYNTH_HEAVY_W = np.array([0.25, 0.25, 0.35, 0.40, 0.40, 0.40, 2.25, 1.45], dtype=np.float32)


class _BiasedWrapper(nn.Module):
    def __init__(self, base: nn.Module, init_bias: torch.Tensor, learnable: bool):
        super().__init__()
        self.base = base
        if learnable:
            self.head_bias = nn.Parameter(init_bias.clone())
        else:
            self.register_buffer("head_bias", init_bias.clone())

    def forward(self, ids):
        return self.base(ids) + self.head_bias


def _compute_train_prior(train_docs, vocab: int, mode: str, scale: float) -> torch.Tensor:
    cnt_args = np.zeros(vocab, dtype=np.float64)
    cnt_all = np.zeros(vocab, dtype=np.float64)
    for d in train_docs:
        ids = d["ids"][1:]
        cat = d["cat"][1:]
        valid = (ids >= 0) & (ids < vocab)
        ids_v = ids[valid]
        cat_v = cat[valid]
        np.add.at(cnt_all, ids_v, 1.0)
        m_args = (cat_v == 6) | (cat_v == 7)
        if m_args.any():
            np.add.at(cnt_args, ids_v[m_args], 1.0)
    alpha = 1.0
    p_args = (cnt_args + alpha) / (cnt_args.sum() + alpha * vocab)
    log_p_args = np.log(p_args)
    if mode == "logodds":
        p_all = (cnt_all + alpha) / (cnt_all.sum() + alpha * vocab)
        raw = scale * (log_p_args - np.log(p_all))
    else:
        raw = scale * log_p_args
    # Exact logsumexp == 0.0
    m = float(np.max(raw))
    lse = m + float(np.log(np.sum(np.exp(raw - m))))
    b = (raw - lse).astype(np.float32)
    return torch.from_numpy(b)


def _run_b16(task):
    name, seed, lut_kind, prior_kind, prior_scale, prior_learn = task
    ts = time.time()
    train_docs = R4._G_DATA["train"]
    val_docs = R4._G_DATA["val"]
    gold7_docs = R4._G_DATA["pools"]["gold7_bal"]
    steps, B, T = 180, 1, 512

    if lut_kind == "copy_heavy":
        lut = COPY_HEAVY_W
    elif lut_kind == "synth_heavy":
        lut = SYNTH_HEAVY_W
    else:
        lut = SWEET_W48

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 30000)
    deck_rng = np.random.default_rng(seed + 90000)
    train_deck = _EpochDeck(len(train_docs), deck_rng)
    extra_deck = _EpochDeck(len(gold7_docs), deck_rng)

    base = R4.Inkling1PassMini(vocab=4096, d=96, n_layers=4, n_heads=4, win=64)
    if prior_kind != "none":
        init_b = _compute_train_prior(train_docs, 4096, mode=prior_kind, scale=prior_scale)
        model = _BiasedWrapper(base, init_b, learnable=prior_learn)
        param_groups = [
            {"params": list(base.parameters()), "weight_decay": 0.05},
        ]
        if prior_learn:
            param_groups.append({"params": [model.head_bias], "weight_decay": 0.0})
        opt = torch.optim.AdamW(param_groups, lr=4e-3, betas=(0.9, 0.95))
    else:
        model = base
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
        k_cur = 3  # Z2: k_off=1.00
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
        "train_cov": float((train_hits > 0).mean()),
        "train_max_hit": int(train_hits.max()),
        "wall": time.time() - ts,
    }


def main():
    seeds = [101, 202, 303]
    tasks = (
        [("B1_T512_z2_copy_heavy", s, "copy_heavy", "none", 0.0, False) for s in seeds]
        + [("B2_T512_z2_synth_heavy", s, "synth_heavy", "none", 0.0, False) for s in seeds]
        + [("B3_T512_z2_lse0_learn10", s, "sweet", "args", 1.0, True) for s in seeds]
        + [("B4_T512_z2_lse0_learn25", s, "sweet", "args", 0.25, True) for s in seeds]
        + [("B5_T512_z2_lse0_fix10", s, "sweet", "args", 1.0, False) for s in seeds]
        + [("B6_T512_z2_logodds25_learn", s, "sweet", "logodds", 0.25, True) for s in seeds]
    )
    print(f"Running Round-11 Asymmetric Args & ArgsOnly-LSE0 B1..B6 ({len(tasks)} runs, 6 workers)...", flush=True)
    with mp.Pool(6, initializer=R4._init_worker) as pool:
        res = list(pool.map(_run_b16, tasks))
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
        "B1_T512_z2_copy_heavy",
        "B2_T512_z2_synth_heavy",
        "B3_T512_z2_lse0_learn10",
        "B4_T512_z2_lse0_learn25",
        "B5_T512_z2_lse0_fix10",
        "B6_T512_z2_logodds25_learn",
    ]
    for nm in names:
        d[nm] = sorted([x for x in res if x["name"] == nm], key=lambda x: x["seed"])
    with open(p, "wb") as f:
        pickle.dump(d, f)

    z2 = d["Z2_T512_w3_k3_to_100"]
    print("\n=== ROUND-11 CONTRASTS (vs Z2_w3_k3_to_100 = 2.97520) ===", flush=True)
    for nm in ["Z2_T512_w3_k3_to_100"] + names:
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
