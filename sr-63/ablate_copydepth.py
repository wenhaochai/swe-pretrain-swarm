#!/usr/bin/env python3
"""2-seed unseen-repo CRN neural ablation for CopyDepth-3Tier & N-gram <tool_args> supervision on Inkling2Mini.

Strictly reads ONLY `/data/train/sessions.jsonl.gz` (never `/data/dev`).
Uses exact `data_ref v2` Inkling2Mini trunk (`model.py` unmodified), `LRInt-PureCool` LR-integral
annealing to stationary `w_args=1.0` cooldown (`[0.76, 1.00]`), and exact collision-free uint64 4-gram
/ SplitMix64 6-gram prequential canonicalized matching inside `ToolArgsTokenTagger`.
"""
import collections
import gzip
import json
import math
import os
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/opt/start/data_ref")
sys.path.insert(1, "/workspace")
import model as M
import train as T_ref
import lexical as LEX
from data_track_ablate import fit_custom_tokenizer, build_proxy_model


def wsd_lr_integral_frac(t_frac: float, wsd_decay: float = 0.78, min_lr_frac: float = 0.0) -> float:
    t = max(0.0, min(1.0, float(t_frac)))
    d = max(0.01, min(0.99, float(wsd_decay)))
    m = max(0.0, min(1.0, float(min_lr_frac)))
    tot = d + 0.5 * (1.0 - d) * (1.0 + m)
    if t <= d:
        num = t
    else:
        u = (t - d) / (1.0 - d)
        num = d + (1.0 - d) * (u - 0.5 * (1.0 - m) * u * u)
    return num / max(1e-12, tot)


def tag_with_copydepth(tagger: T_ref.ToolArgsTokenTagger, ids: np.ndarray, mode: str = "2g") -> np.ndarray:
    """Returns uint8 categories:
      0..5, 8: identical to data_ref v2 (or 4-gram filtered cat 8 when mode=='3tier_4gsrc')
      6: args_synth (Tier 1: novel, not seen as n-gram)
      7: args_copy  (Tier 3: deep verbatim copy)
      9: args_mid   (Tier 2 in 3tier: seen as 2-gram, NOT seen as 4-gram)
    """
    cats = tagger.tag_session_slice(ids, 0, len(ids)).copy()
    if mode == "2g":
        return cats

    n_ids = len(ids)
    arg_pos = np.flatnonzero((cats == 6) | (cats == 7))
    if len(arg_pos) == 0 or n_ids < 6:
        return cats

    canon = tagger.canon_lut[ids.astype(np.int64)].astype(np.uint64)

    def _preq_seen(keys: np.ndarray, k_len: int) -> np.ndarray:
        """Exact prequential presence of k-gram ending at each `arg_pos` (zero future leakage)."""
        res = np.zeros(len(arg_pos), dtype=bool)
        valid_mask = arg_pos >= (k_len - 1)
        if not np.any(valid_mask):
            return res
        i_arg = arg_pos[valid_mask] - (k_len - 1)
        arg_keys = keys[i_arg]
        uniq_keys, inv_arg = np.unique(arg_keys, return_inverse=True)
        U = len(uniq_keys)
        idx_c = np.searchsorted(uniq_keys, keys)
        hit_c = (idx_c < U) & (uniq_keys[np.minimum(idx_c, U - 1)] == keys)
        q_c = np.flatnonzero(hit_c)
        u_c = idx_c[q_c]
        first_q = np.full(U, n_ids + 1, dtype=np.int64)
        if len(q_c) > 0:
            np.minimum.at(first_q, u_c, q_c)
        res[valid_mask] = first_q[inv_arg] < i_arg
        return res

    # Exact collision-free uint64 4-gram (4 x 16 = 64 bits)
    q4 = (canon[:-3] << np.uint64(48)) | (canon[1:-2] << np.uint64(32)) | (canon[2:-1] << np.uint64(16)) | canon[3:]
    seen4 = _preq_seen(q4, 4)

    if mode == "4g":
        cats[arg_pos] = np.where(seen4, 7, 6).astype(np.uint8)
        return cats

    if mode == "6g":
        # 64-bit SplitMix64 mixing of exact 6-gram
        h = (canon[:-5] << np.uint64(48)) | (canon[1:-4] << np.uint64(32)) | (canon[2:-3] << np.uint64(16)) | canon[3:-2]
        h = (h ^ (h >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        h ^= (canon[4:-1] << np.uint64(16)) | canon[5:]
        h = (h ^ (h >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        h = h ^ (h >> np.uint64(31))
        seen6 = _preq_seen(h, 6)
        cats[arg_pos] = np.where(seen6, 7, 6).astype(np.uint8)
        return cats

    if mode in ("3tier", "3tier_4gsrc"):
        # cats currently has 6 (novel 2-gram) and 7 (seen 2-gram)
        seen2 = (cats[arg_pos] == 7)
        # Tier 1: !seen2 -> 6; Tier 2: seen2 & !seen4 -> 9; Tier 3: seen4 -> 7
        tier = np.where(seen4, 7, np.where(seen2, 9, 6)).astype(np.uint8)
        cats[arg_pos] = tier
        if mode == "3tier_4gsrc":
            # Replace cat 8 (2-gram copy_src) with strict 4-gram antecedent spans
            # Revert existing cat 8 to tool_dead(0) / think_dead(3) approximately -> tool_dead(0)
            # (Better: mark 4-gram antecedents inside existing cat 8, demote non-4g cat 8 to 0)
            i_arg4 = arg_pos[arg_pos >= 3] - 3
            if len(i_arg4) > 0:
                ak4 = q4[i_arg4]
                uk4, inv4 = np.unique(ak4, return_inverse=True)
                U4 = len(uk4)
                last_i4 = np.full(U4, -1, dtype=np.int64)
                np.maximum.at(last_i4, inv4, i_arg4)
                idx4 = np.searchsorted(uk4, q4)
                hit4 = (idx4 < U4) & (uk4[np.minimum(idx4, U4 - 1)] == q4)
                qc4 = np.flatnonzero(hit4)
                uc4 = idx4[qc4]
                src4 = np.zeros(n_ids, dtype=bool)
                if len(qc4) > 0:
                    valid4 = qc4[qc4 < last_i4[uc4]]
                    for off in range(4):
                        src4[valid4 + off] = True
                demote = (cats == 8) & (~src4)
                cats[demote] = 0
        return cats

    raise ValueError(mode)


def load_data(n_fit_repos=100, n_val_repos=32):
    by_repo = collections.defaultdict(list)
    with gzip.open("/data/train/sessions.jsonl.gz", "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            obj = json.loads(line)
            if obj.get("resolved") not in (1, True):
                continue
            r = str(obj.get("repo") or "")
            txt = obj.get("text") or ""
            if not r or not txt or "<tool_call>" not in txt:
                continue
            if len(by_repo[r]) < 2:
                by_repo[r].append(txt)
            if len(by_repo) >= n_fit_repos + n_val_repos:
                break
    repos = sorted(by_repo.keys())
    train_texts = [t for r in repos[:n_fit_repos] for t in by_repo[r]]
    val_texts = [by_repo[r][0] for r in repos[n_fit_repos:n_fit_repos + n_val_repos]]
    return train_texts, val_texts


def build_windows(docs, T=512, max_wins=320):
    wins = []
    for ids, cats in docs:
        n = len(ids)
        if n < T + 1:
            continue
        # Sample windows that contain <tool_args>
        arg_pos = np.flatnonzero((cats == 6) | (cats == 7) | (cats == 9))
        if len(arg_pos) == 0:
            continue
        # Up to 3 windows per doc anchored around tool_args
        for k in np.linspace(0, len(arg_pos) - 1, min(3, len(arg_pos)), dtype=int):
            p = int(arg_pos[k])
            lo = max(0, min(n - T - 1, p - (3 * T) // 4))
            x = ids[lo:lo + T]
            y = ids[lo + 1:lo + T + 1]
            c = cats[lo + 1:lo + T + 1]
            wins.append((x, y, c))
            if len(wins) >= max_wins:
                return wins
    return wins


def run_arm(name, train_wins, val_wins, val_tiers, V, ctok, tagger, w_t1, w_t2, w_t3, steps=80, bs=4, seeds=(101, 202)):
    t0 = time.time()
    pb_lens = torch.tensor([len(b) for b in ctok.pb[:V]], dtype=torch.float32)
    bpb_seeds = []
    t1_seeds, t2_seeds, t3_seeds = [], [], []
    T_len = len(train_wins[0][0])

    for sd in seeds:
        torch.manual_seed(sd)
        mdl, srows = build_proxy_model(ctok, tagger, seq_len=T_len, seed=sd)
        opt = torch.optim.AdamW(mdl.parameters(), lr=3.5e-3, weight_decay=0.02, betas=(0.9, 0.95))
        rng = np.random.default_rng(sd + 777)
        mdl.train()

        # Precompute LR-integral progress for LRInt-PureCool
        s0 = wsd_lr_integral_frac(0.35, 0.78, 0.05)
        s1 = wsd_lr_integral_frac(0.76, 0.78, 0.05)
        sp0 = wsd_lr_integral_frac(0.45, 0.78, 0.05)
        cu_bs = torch.arange(0, (bs + 1) * T_len, T_len, dtype=torch.int32)

        for st in range(steps):
            tf = st / max(1, steps - 1)
            # WSD LR
            if tf < 0.08:
                lrm = (tf + 1e-4) / 0.08
            elif tf <= 0.78:
                lrm = 1.0
            else:
                lrm = max(0.05, 1.0 - (1.0 - 0.05) * (tf - 0.78) / 0.22)
            for pg in opt.param_groups:
                pg["lr"] = 3.5e-3 * lrm

            # LRInt-PureCool schedule
            s = wsd_lr_integral_frac(tf, 0.78, 0.05)
            u_af = max(0.0, min(1.0, (s - s0) / max(1e-6, s1 - s0)))
            af = 0.03 + (1.0 - 0.03) * 0.5 * (1.0 + math.cos(math.pi * u_af))
            af_dead = 0.01 + (1.0 - 0.01) * 0.5 * (1.0 + math.cos(math.pi * u_af))
            af_src = 0.06 + (1.0 - 0.06) * 0.5 * (1.0 + math.cos(math.pi * u_af))
            p_cal = max(0.0, min(1.0, (s - sp0) / max(1e-6, s1 - sp0)))

            # Weight LUT for categories 0..9
            wt = torch.tensor([
                0.11 * af_dead,          # 0: tool_dead
                0.04 * af,               # 1: sys
                0.28 * af,               # 2: user
                0.20 * af_dead,          # 3: think_dead
                0.28 * af,               # 4: reply
                0.36 * af,               # 5: tc_shell
                (1.0 - p_cal) * w_t1 + p_cal * 1.0,  # 6: args Tier 1
                (1.0 - p_cal) * w_t3 + p_cal * 1.0,  # 7: args Tier 3
                0.42 * af_src,           # 8: copy_src
                (1.0 - p_cal) * w_t2 + p_cal * 1.0,  # 9: args Tier 2
            ], dtype=torch.float32)

            idxs = rng.integers(0, len(train_wins), size=bs)
            x = torch.tensor(np.concatenate([train_wins[i][0] for i in idxs]), dtype=torch.long)
            y = torch.tensor(np.concatenate([train_wins[i][1] for i in idxs]), dtype=torch.long)
            c = torch.tensor(np.concatenate([train_wins[i][2] for i in idxs]), dtype=torch.long)

            opt.zero_grad(set_to_none=True)
            h = mdl.hidden(x, cu_bs, T_len)
            W_head = LEX.compose_vocab(mdl.lm_head.weight, mdl.head_surface_rows)
            logits = h @ W_head.t()
            per_tok = F.cross_entropy(logits, y, reduction="none")
            w = wt[c]
            loss = (per_tok * w).sum() / w.sum().clamp_min(1e-6)
            loss.backward()
            LEX.zero_non_owner_(mdl.embed.weight.grad, srows)
            LEX.zero_non_owner_(mdl.lm_head.weight.grad, srows)
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            opt.step()

        # Eval on unseen repos with exact byte-weighted BPB overall & per CopyDepth tier
        mdl.eval()
        tot_nats, tot_bytes = 0.0, 0.0
        tier_nats = [0.0, 0.0, 0.0]
        tier_bytes = [0.0, 0.0, 0.0]
        with torch.inference_mode():
            W_head = LEX.compose_vocab(mdl.lm_head.weight, mdl.head_surface_rows)
            for i0 in range(0, len(val_wins), 8):
                batch = val_wins[i0:i0 + 8]
                tb = val_tiers[i0:i0 + 8]
                nb = len(batch)
                cu_ev = torch.arange(0, (nb + 1) * T_len, T_len, dtype=torch.int32)
                x = torch.tensor(np.concatenate([b[0] for b in batch]), dtype=torch.long)
                y = torch.tensor(np.concatenate([b[1] for b in batch]), dtype=torch.long)
                t_cat = torch.tensor(np.concatenate(tb), dtype=torch.long)
                h = mdl.hidden(x, cu_ev, T_len)
                logits = h @ W_head.t()
                nll = F.cross_entropy(logits, y, reduction="none")
                by = pb_lens[y]
                m_all = (t_cat == 6) | (t_cat == 9) | (t_cat == 7)
                tot_nats += float(nll[m_all].sum())
                tot_bytes += float(by[m_all].sum())
                for ti, cid in enumerate((6, 9, 7)):
                    m = (t_cat == cid)
                    tier_nats[ti] += float(nll[m].sum())
                    tier_bytes[ti] += float(by[m].sum())
        ln2 = math.log(2.0)
        bpb_seeds.append((tot_nats / max(1.0, tot_bytes)) / ln2)
        t1_seeds.append((tier_nats[0] / max(1.0, tier_bytes[0])) / ln2)
        t2_seeds.append((tier_nats[1] / max(1.0, tier_bytes[1])) / ln2)
        t3_seeds.append((tier_nats[2] / max(1.0, tier_bytes[2])) / ln2)

    dt = time.time() - t0
    return {
        "name": name,
        "bpb": float(np.mean(bpb_seeds)),
        "seeds": bpb_seeds,
        "t1": float(np.mean(t1_seeds)),
        "t2": float(np.mean(t2_seeds)),
        "t3": float(np.mean(t3_seeds)),
        "dt": dt,
    }


def main():
    torch.set_num_threads(2)
    print("Loading repo-disjoint /data/train split...", flush=True)
    train_texts, val_texts = load_data(n_fit_repos=72, n_val_repos=24)
    V = 8192
    ctok = fit_custom_tokenizer(train_texts[:100], V, M.ISO_HOMO_COPY_BPE_PAT, 0.10, True)
    tagger = T_ref.ToolArgsTokenTagger(ctok)

    print("Encoding train & val docs...", flush=True)
    tr_ids = [np.asarray(ctok.encode(t), dtype=np.int64) for t in train_texts]
    va_ids = [np.asarray(ctok.encode(t), dtype=np.int64) for t in val_texts]

    # Reference 3-tier tags on val for breakdown
    va_docs_3t = [(ids, tag_with_copydepth(tagger, ids, "3tier")) for ids in va_ids]
    val_wins = build_windows(va_docs_3t, T=512, max_wins=72)
    val_tiers = [w[2] for w in val_wins]

    # Build mode-tagged train windows with identical window slices (exact CRN!)
    tr_docs_2g = [(ids, tag_with_copydepth(tagger, ids, "2g")) for ids in tr_ids]
    tr_docs_4g = [(ids, tag_with_copydepth(tagger, ids, "4g")) for ids in tr_ids]
    tr_docs_3t = [(ids, tag_with_copydepth(tagger, ids, "3tier")) for ids in tr_ids]

    tw_2g = build_windows(tr_docs_2g, T=512, max_wins=180)
    tw_4g = build_windows(tr_docs_4g, T=512, max_wins=180)
    tw_3t = build_windows(tr_docs_3t, T=512, max_wins=180)
    print(f"Prepared train_wins={len(tw_2g)}, val_wins={len(val_wins)} (exact CRN slices)", flush=True)

    arms = [
        ("C0_ctrl_2g_136_096",    tw_2g,   1.36, 0.96, 0.96),
        ("C1_4g_160_080",         tw_4g,   1.60, 0.80, 0.80),
        ("C2_3tier_160_125_085",  tw_3t,   1.60, 1.25, 0.85),
        ("C3_3tier_185_135_075",  tw_3t,   1.85, 1.35, 0.75),
    ]

    ctrl = None
    for nm, tw, w1, w2, w3 in arms:
        r = run_arm(nm, tw, val_wins, val_tiers, V, ctok, tagger, w1, w2, w3, steps=60, bs=2, seeds=(101, 202))
        if ctrl is None:
            ctrl = r
        d = r["bpb"] - ctrl["bpb"]
        wins = sum(a < b for a, b in zip(r["seeds"], ctrl["seeds"]))
        print(
            f"{nm:24s} | val_bpb={r['bpb']:.5f} (d={d:+.5f}, {wins}/2W) "
            f"| T1(nov2g)={r['t1']:.4f} T2(2g!4g)={r['t2']:.4f} T3(4g_cpy)={r['t3']:.4f} | {r['dt']:.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
