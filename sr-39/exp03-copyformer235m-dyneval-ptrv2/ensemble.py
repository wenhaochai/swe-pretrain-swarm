"""Diverse Multi-Model Probability-Space Ensemble presets, holdout simplex weight fitting, and causality gating.

All members share one `CopyTikTok` tokenizer (fitted once inside the timed run) and one unseen
`/data/train` singleton-repo holdout set (`holdout_docs`). Each member runs its own full
3-stage stack (CopyFormer + Tail SWA -> Zero-Stale Last-MLP & 3TS DynEval -> SessionPointerV2).
Ensemble weights `w` in the probability simplex are optimized via convex minimization of
holdout `AgenticBPB` for `log(sum_k w_k * p_k(y_t | x_{<=t}))` — strictly causal (`0.0` diff).
"""
import gc
import json
import math
import os
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import model as M


ENSEMBLE_PRESETS = {
    "smoke2": [
        {
            "name": "m0_relu2",
            "layers": 4,
            "hidden": 256,
            "heads": 4,
            "kv_heads": 4,
            "head_dim": 64,
            "rope_dim": 32,
            "inter": 512,
            "mlp_type": "relu2",
            "window_schedule": "64,128,256,-1",
            "seed_offset": 0,
            "time_frac": 0.50,
        },
        {
            "name": "m1_swiglu",
            "layers": 4,
            "hidden": 256,
            "heads": 4,
            "kv_heads": 4,
            "head_dim": 64,
            "rope_dim": 32,
            "inter": 384,
            "mlp_type": "swiglu",
            "window_schedule": "32,128,256,-1",
            "seed_offset": 101,
            "time_frac": 0.50,
        },
    ],
    "diverse2_235m": [
        {
            "name": "m0_relu2_d1024_l16",
            "layers": 16,
            "hidden": 1024,
            "heads": 16,
            "kv_heads": 16,
            "head_dim": 64,
            "rope_dim": 32,
            "inter": 2560,
            "mlp_type": "relu2",
            "window_schedule": "1024,2048,4096,-1",
            "seed_offset": 0,
            "time_frac": 0.50,
        },
        {
            "name": "m1_swiglu_d1024_l16",
            "layers": 16,
            "hidden": 1024,
            "heads": 16,
            "kv_heads": 16,
            "head_dim": 64,
            "rope_dim": 32,
            "inter": 1728,
            "mlp_type": "swiglu",
            "window_schedule": "512,2048,8192,-1",
            "seed_offset": 101,
            "time_frac": 0.50,
        },
    ],
    "diverse2_470m": [
        {
            "name": "m0_deep_relu2_d1280_l24",
            "layers": 24,
            "hidden": 1280,
            "heads": 20,
            "kv_heads": 20,
            "head_dim": 64,
            "rope_dim": 32,
            "inter": 3072,
            "mlp_type": "relu2",
            "window_schedule": "1024,2048,4096,-1",
            "batch": 8,
            "seed_offset": 0,
            "time_frac": 0.50,
        },
        {
            "name": "m1_wide_swiglu_d1536_l16",
            "layers": 16,
            "hidden": 1536,
            "heads": 24,
            "kv_heads": 24,
            "head_dim": 64,
            "rope_dim": 32,
            "inter": 2560,
            "mlp_type": "swiglu",
            "window_schedule": "512,2048,8192,-1",
            "batch": 8,
            "seed_offset": 101,
            "time_frac": 0.50,
        },
    ],
    "diverse3_470m": [
        {
            "name": "m0_deep_relu2_d1280_l24",
            "layers": 24,
            "hidden": 1280,
            "heads": 20,
            "kv_heads": 20,
            "head_dim": 64,
            "rope_dim": 32,
            "inter": 3072,
            "mlp_type": "relu2",
            "window_schedule": "1024,2048,4096,-1",
            "batch": 8,
            "seed_offset": 0,
            "time_frac": 0.35,
        },
        {
            "name": "m1_wide_swiglu_d1536_l16",
            "layers": 16,
            "hidden": 1536,
            "heads": 24,
            "kv_heads": 24,
            "head_dim": 64,
            "rope_dim": 32,
            "inter": 2560,
            "mlp_type": "swiglu",
            "window_schedule": "512,2048,8192,-1",
            "batch": 8,
            "seed_offset": 101,
            "time_frac": 0.35,
        },
        {
            "name": "m2_deep_swiglu_d1280_l24",
            "layers": 24,
            "hidden": 1280,
            "heads": 20,
            "kv_heads": 20,
            "head_dim": 64,
            "rope_dim": 32,
            "inter": 2048,
            "mlp_type": "swiglu",
            "window_schedule": "512,1024,4096,-1",
            "batch": 8,
            "seed_offset": 202,
            "time_frac": 0.30,
        },
    ],
}


def resolve_ensemble_spec(spec_str: str):
    """Parse `--ensemble_spec` (empty -> None, preset name -> list[dict], or JSON list[dict])."""
    s = (spec_str or "").strip()
    if not s:
        return None
    if s in ENSEMBLE_PRESETS:
        return [dict(x) for x in ENSEMBLE_PRESETS[s]]
    parsed = json.loads(s)
    if not isinstance(parsed, list) or len(parsed) == 0:
        raise ValueError(f"Invalid --ensemble_spec: expected preset name or non-empty JSON list, got {s!r}")
    return [dict(x) for x in parsed]


def _optimize_simplex_weights(lp_mat: np.ndarray, total_bytes: float):
    """Convex minimization of holdout BPB for linear probability mixture `log(sum_k w_k * exp(lp_k))`.

    `lp_mat`: float64/float32 array of shape `[N_toks, K]` containing target log-probs.
    Returns `(weights_list, ens_bpb, single_bpbs)`.
    """
    ln2 = math.log(2.0)
    lp = torch.from_numpy(np.asarray(lp_mat, dtype=np.float64))
    N, K = lp.shape
    denom = max(1.0, float(total_bytes)) * ln2
    single_bpbs = [float(-lp[:, k].sum().item() / denom) for k in range(K)]
    if K == 1 or N == 0:
        return [1.0] + [0.0] * (K - 1), single_bpbs[0], single_bpbs

    z = torch.zeros(K, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([z], lr=0.1)
    for _ in range(150):
        opt.zero_grad()
        log_w = F.log_softmax(z, dim=0)
        mix_lp = torch.logsumexp(lp + log_w.unsqueeze(0), dim=1)
        loss = -mix_lp.sum() / denom
        loss.backward()
        opt.step()

    lbfgs = torch.optim.LBFGS([z], lr=0.5, max_iter=50, line_search_fn="strong_wolfe")

    def closure():
        lbfgs.zero_grad()
        log_w = F.log_softmax(z, dim=0)
        mix_lp = torch.logsumexp(lp + log_w.unsqueeze(0), dim=1)
        loss = -mix_lp.sum() / denom
        loss.backward()
        return loss

    lbfgs.step(closure)

    with torch.no_grad():
        w = F.softmax(z, dim=0)
        log_w = F.log_softmax(z, dim=0)
        ens_bpb = float(-torch.logsumexp(lp + log_w.unsqueeze(0), dim=1).sum().item() / denom)
        w_list = [float(x) for x in w.tolist()]

    best_k = int(np.argmin(single_bpbs))
    if ens_bpb > single_bpbs[best_k] - 1e-5:
        w_list = [1.0 if k == best_k else 0.0 for k in range(K)]
        ens_bpb = single_bpbs[best_k]
    return w_list, ens_bpb, single_bpbs


def fit_ensemble_weights(
    out_dir: str,
    member_subdirs: list,
    ctok: M.CopyTikTok,
    toks,
    cats,
    offs,
    holdout_docs: list,
    seq_len: int,
    device: torch.device,
    rank: int,
    world: int,
):
    """Evaluate all members on unseen `holdout_docs`, fit optimal convex mixture weights, verify causality, save `ensemble.json`."""
    t0 = time.perf_counter()
    K = len(member_subdirs)
    pb_lens = ctok.pb_lens
    val_docs = list(holdout_docs)[rank::world]

    # Pre-extract all scored windows for this rank's holdout docs so every member evaluates the exact same tokens
    windows = []
    local_bytes = 0.0
    S = max(1, int(seq_len) // 2)
    for doc in val_docs:
        lo_d, hi_d = int(offs[doc, 0]), int(offs[doc, 1])
        n_doc = hi_d - lo_d
        if n_doc < 4:
            continue
        lo, prev = 0, 0
        while lo < n_doc:
            hi = min(lo + seq_len, n_doc)
            sf = max(1, prev - lo)
            w_lo, w_hi = lo_d + lo, lo_d + hi
            tags_w = np.asarray(cats[w_lo:w_hi])
            arg_mask = (tags_w == 6) | (tags_w == 7)
            if (hi - lo) > sf and bool(arg_mask[sf:].any()):
                ids_np = np.asarray(toks[w_lo:w_hi], dtype=np.int64)
                sel_np = arg_mask[sf : hi - lo]
                tgt_sel_np = ids_np[sf : hi - lo][sel_np]
                local_bytes += float(pb_lens[tgt_sel_np].sum())
                windows.append((ids_np, sf, sel_np))
            if hi == n_doc:
                break
            prev = hi
            lo += S

    # Evaluate one member at a time to keep peak GPU memory tiny
    member_lps = []
    for k, sub in enumerate(member_subdirs):
        m_dir = os.path.join(out_dir, sub)
        mem = M._load_single(m_dir, device, shared_tok=ctok)
        mem.eval()
        chunks_k = []
        with torch.no_grad():
            for ids_np, sf, sel_np in windows:
                ids_2d = torch.from_numpy(ids_np).unsqueeze(0).to(device)
                logits = mem.logits(ids_2d)[0]
                T_w = ids_np.shape[0]
                tgt = ids_2d[0, sf:T_w]
                lp_full = F.log_softmax(logits[sf - 1 : T_w - 1].float(), dim=-1)
                lp_tgt = lp_full.gather(1, tgt.unsqueeze(1)).squeeze(1)
                sel_t = torch.from_numpy(sel_np).to(device=device, dtype=torch.bool)
                chunks_k.append(lp_tgt[sel_t].cpu().numpy().astype(np.float32))
        del mem
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if chunks_k:
            member_lps.append(np.concatenate(chunks_k, axis=0))
        else:
            member_lps.append(np.zeros((0,), dtype=np.float32))

    local_mat = np.stack(member_lps, axis=1) if (len(member_lps) > 0 and member_lps[0].shape[0] > 0) else np.zeros((0, K), dtype=np.float32)

    if world > 1:
        gathered = [None for _ in range(world)]
        dist.all_gather_object(gathered, (local_mat, local_bytes))
    else:
        gathered = [(local_mat, local_bytes)]

    info = {}
    if rank == 0:
        all_mats = [g[0] for g in gathered if g[0].shape[0] > 0]
        total_bytes = sum(float(g[1]) for g in gathered)
        if all_mats and total_bytes > 0.0:
            full_mat = np.concatenate(all_mats, axis=0)
            weights, ens_bpb, single_bpbs = _optimize_simplex_weights(full_mat, total_bytes)
        else:
            weights = [1.0 / K] * K
            ens_bpb = 0.0
            single_bpbs = [0.0] * K

        # Save ensemble.json
        ens_cfg = {
            "context": int(seq_len),
            "members": [
                {"subdir": sub, "weight": round(float(w), 6), "holdout_bpb": round(float(b), 6)}
                for sub, w, b in zip(member_subdirs, weights, single_bpbs)
            ],
            "ensemble_holdout_bpb": round(float(ens_bpb), 6),
            "best_single_holdout_bpb": round(float(min(single_bpbs)), 6) if single_bpbs else 0.0,
            "ensemble_gain_bpb": round(float(min(single_bpbs) - ens_bpb), 6) if single_bpbs else 0.0,
            "n_holdout_bytes": int(round(total_bytes)),
            "n_holdout_tokens": int(sum(m.shape[0] for m in all_mats)),
        }
        ens_path = os.path.join(out_dir, "ensemble.json")
        with open(ens_path, "w", encoding="utf-8") as f:
            json.dump(ens_cfg, f, indent=2)

        # Strict prefix-perturbation causality check on the loaded _EnsembleM
        cau_diff = 0.0
        doc0 = int(holdout_docs[0]) if len(holdout_docs) > 0 else 0
        lo0, hi0 = int(offs[doc0, 0]), min(int(offs[doc0, 1]), int(offs[doc0, 0]) + min(seq_len, 512))
        seq_np = np.asarray(toks[lo0:hi0], dtype=np.int64)
        if len(seq_np) >= 64:
            ens_m = M.load(out_dir, device)
            ens_m.eval()
            cut = len(seq_np) // 2
            a = torch.from_numpy(seq_np).unsqueeze(0).to(device)
            b = a.clone()
            b[0, cut:] = (b[0, cut:] + 17) % int(ctok.vocab_size)
            la = ens_m.logits(a)[0, :cut]
            lb = ens_m.logits(b)[0, :cut]
            cau_diff = float((la - lb).abs().max().item())
            del ens_m
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        ens_cfg["causal_max_diff"] = float(cau_diff)
        ens_cfg["fit_s"] = round(time.perf_counter() - t0, 2)
        with open(ens_path, "w", encoding="utf-8") as f:
            json.dump(ens_cfg, f, indent=2)
        info = ens_cfg
        print(f"[ensemble holdout] {info}", flush=True)

    if world > 1:
        dist.barrier()
    return info
