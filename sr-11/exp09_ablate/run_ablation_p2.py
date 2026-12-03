"""Phase-2 Paired Multi-Seed `/data/train`-Only CPU Ablation for `sr-11/exp09` (`Inkling 2 Mini`).

Completes all remaining `seed=101` cells (`A7_softcap`, `A8_ar_reset1`, `A6a..A6d` stacks) using the
exact already-measured `seed=101` baselines from Phase 1 (`bwdvya34b`), plus full `seed=202` replication
across all 11 cells (`4` unseen-repo holdout panels = `2` seeds x `Panel_A`/`Panel_B`, `0` `/data/dev` reads).
"""

from __future__ import annotations

import json
import math
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/workspace/exp09")
import run_ablation as RA
import lexical as LEX
import model as M
import optim_zero1 as OZ
import train as TR


@torch.no_grad()
def eval_panel_bpb_sc(
    model, toks, cats, offs, pb_lens, doc_ids, T_win: int, bos_id: int, eos_id: int, use_softcap: bool = False
) -> float:
    model.eval()
    S = T_win // 2
    warm = 24
    tot_nll = 0.0
    tot_bytes = 0
    W_comp = (
        LEX.compose_vocab(model.lm_head.weight, model.head_surface_rows)
        if model.head_surface_rows is not None
        else model.lm_head.weight
    )
    W_t = W_comp.float().t().contiguous()
    bias_f = model.effective_bias()
    if bias_f is not None:
        bias_f = bias_f.float()

    win_pads = []
    win_meta = []
    for d_i in doc_ids:
        slo, shi = int(offs[d_i, 0]), int(offs[d_i, 1])
        n = shi - slo
        if n < 8:
            continue
        lo = 0
        while lo < n:
            hi = min(n, lo + T_win)
            L = hi - lo
            sf = 0 if lo == 0 else min(warm, L // 2)
            seg_ids = toks[slo + lo : slo + hi].astype(np.int64)
            seg_cats = cats[slo + lo : slo + hi]
            q_lo = max(0, sf - 1)
            q_hi = L - 1
            if q_hi > q_lo:
                tgt_slice = seg_ids[q_lo + 1 : q_hi + 1]
                cat_slice = seg_cats[q_lo + 1 : q_hi + 1]
                mask = (cat_slice == 6) | (cat_slice == 7)
                if np.any(mask):
                    pad_ids = np.full(T_win, bos_id, dtype=np.int64)
                    pad_ids[:L] = seg_ids
                    if L < T_win:
                        pad_ids[L] = eos_id
                    win_pads.append(pad_ids)
                    win_meta.append((np.flatnonzero(mask) + q_lo, tgt_slice[mask]))
            if hi >= n:
                break
            lo += S

    B_eval = 32
    for b0 in range(0, len(win_pads), B_eval):
        b1 = min(len(win_pads), b0 + B_eval)
        batch_np = np.stack(win_pads[b0:b1], axis=0)
        cu_np, mx, _, _ = M.doc_boundaries_and_pos_np(batch_np, eos_id=eos_id)
        h = model.hidden(torch.from_numpy(batch_np.reshape(-1)), torch.from_numpy(cu_np), max_seqlen=mx)
        q_idx_list = []
        tgt_list = []
        for w_i, (q_pos, tgts) in enumerate(win_meta[b0:b1]):
            q_idx_list.append(q_pos + w_i * T_win)
            tgt_list.append(tgts)
        q_all = np.concatenate(q_idx_list)
        tgt_all = np.concatenate(tgt_list)
        hq = h.index_select(0, torch.from_numpy(q_all).long()).float()
        raw = hq @ W_t
        if use_softcap:
            logits = 23.0 * torch.sigmoid(((raw + 5.0) * (1.0 / 7.5)).clamp(-80.0, 80.0))
        else:
            logits = raw
        if bias_f is not None:
            logits = logits + bias_f
        tgt_t = torch.from_numpy(tgt_all).long()
        lse = torch.logsumexp(logits, dim=-1)
        nll = lse - logits.gather(1, tgt_t[:, None])[:, 0]
        b_cnt = int(pb_lens[tgt_all].sum())
        if b_cnt > 0:
            tot_nll += float(nll.sum().item())
            tot_bytes += b_cnt
    return tot_nll / max(1.0, float(tot_bytes) * math.log(2.0))


def run_cell_p2(
    cell_name: str,
    overrides: dict,
    seed: int,
    data_bundle,
    T_win: int = 160,
    B_win: int = 4,
    steps: int = 56,
):
    ctok, tagger, toks, cats, offs, sh, pb_lens, train_docs, panel_a_docs, panel_b_docs, surf_rows, hp_f32 = data_bundle
    torch.manual_seed(seed)
    np.random.seed(seed)

    sw = int(overrides.get("sliding_window", 80))
    rext = int(overrides.get("rel_extent", 80))
    near = min(16, rext // 2)
    freqs = min(8, (rext - near) // 2)
    use_sc = str(overrides.get("softcap_mode", "none")) == "asym_23"

    cfg = dict(
        M.CONFIG,
        vocab=ctok.vocab_size,
        bos_id=ctok.bos_id,
        eos_id=ctok.eos_id,
        hidden=64,
        inter=192,
        mlp_dim=192,
        layers=6,
        heads=4,
        kv_heads=2,
        head_dim=16,
        d_rel=8,
        seq_len=T_win,
        sliding_window_size=sw,
        rel_extent=rext,
        sconv_kernel_size=4,
        loop_num_passes=1,
        loop_start=2,
        loop_end=4,
        n_layers_per_attn_res_block=int(overrides.get("n_layers_per_attn_res_block", 3)),
        full_attn_every=3,
        full_attn_offset=1,
        ar_reset_boundary=bool(overrides.get("ar_reset_boundary", False)),
        fourier_rel_near=near,
        fourier_rel_freqs=freqs,
        qk_l2_clip_threshold=2.0 * math.sqrt(20.0),
        rel_l2_clip_threshold=2.0 * math.sqrt(8.0),
        emb_sqrtD=True,
        use_smear=True,
        use_sublayer_scale=True,
        attn_scale_init=2.0,
        mlp_scale_init=0.5,
        use_pack_gemm=True,
        use_holo_dual=bool(overrides.get("use_holo_dual", True)),
        use_canon_d=bool(overrides.get("use_canon_d", False)),
        use_x0_mlp_anchor=bool(overrides.get("use_x0_mlp_anchor", False)),
        x0_mlp_init=float(overrides.get("x0_mlp_init", 0.08)),
        use_dense_ve=bool(overrides.get("use_dense_ve", False)),
        use_blexmixv=bool(overrides.get("use_blexmixv", False)),
        head_bias=True,
        disp_mode="pos_excess",
    )

    model = M.Inkling2Mini(cfg)
    model.reset_parameters(seed)

    model.surface_rows = surf_rows.clone()
    LEX.zero_non_owner_(model.embed.weight.data, model.surface_rows)
    model.head_surface_rows = surf_rows.clone()
    LEX.zero_non_owner_(model.lm_head.weight.data, model.head_surface_rows)
    model.head_prior = hp_f32.clone()

    opt = OZ.ShardedInklingMuonH(
        model, rank=0, world=1, horizon_b2=True, mom_warm_steps=20,
        head_row_eq=0.15, head_bias_lr_scale=1.0, head_bias_wd=0.02,
        wd_emb=0.04, fast_adam_lr_scale=2.0, adapter_lr_scale=3.0,
    )

    w_lut = torch.tensor([0.11, 0.04, 0.28, 0.20, 0.28, 0.36, 1.24, 0.96, 0.42, 0.40], dtype=torch.float32)

    arg_gamma = float(overrides.get("arg_win_gamma", 0.0))
    arg_alpha = float(overrides.get("arg_win_alpha", 0.02))
    train_idx_np = np.asarray(train_docs, dtype=np.int64)

    rng_perm = np.random.default_rng(seed + 900)
    ep = 0
    bins = []
    ptr = 0

    peak_lr = 0.02 * ((512.0 / 80.0) ** 0.5) * 0.65
    peak_adam_lr = 0.008 * ((512.0 / 80.0) ** 0.5) * 0.65

    pema_state = None
    pema_k = 0
    model.train()
    for step in range(steps):
        t_frac = float(step) / float(max(1, steps))
        if step < 8:
            mult = float(step + 1) / 8.0
        elif t_frac <= 0.22:
            mult = 1.0
        else:
            p = (t_frac - 0.22) / 0.78
            mult = 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * p))
        lr_cur = peak_lr * mult
        adam_lr_cur = peak_adam_lr * mult
        mom_cd = max(0.0, (t_frac - 0.78) / 0.22)

        ids_2d = np.empty((B_win, T_win), dtype=np.uint16)
        cats_2d = np.empty((B_win, T_win), dtype=np.uint8)
        elig_2d = np.empty((B_win, T_win), dtype=np.uint8)
        for j in range(B_win):
            if ptr >= len(bins):
                bins = TR.build_eval_aligned_bins(
                    offs, T_win, sess_indices=train_idx_np, one_win_per_sess=True,
                    sess_hashes=sh, ctx_warmup=24, epoch=ep,
                    cats_mmap=cats if arg_gamma > 0.0 else None,
                    arg_win_gamma=arg_gamma, arg_win_alpha=arg_alpha,
                )
                perm = rng_perm.permutation(len(bins))
                bins = [bins[int(k)] for k in perm]
                ptr = 0
                ep += 1
            b_segs = bins[ptr]
            ptr += 1
            ids_1d, cats_1d, elig_1d = TR.assemble_and_tag_bin_fast(
                toks, cats, b_segs, T_win, ctok.bos_id, ctok.eos_id,
                orphan_damp=True, orphan_prefix=48,
            )
            ids_2d[j] = ids_1d
            cats_2d[j] = cats_1d
            elig_2d[j] = elig_1d

        tgt_flat, cat_tgt_flat, valid_flat = TR.build_dense_targets(ids_2d, cats_2d, elig_2d, ctok.eos_id)
        cu_np, mx, _, _ = M.doc_boundaries_and_pos_np(ids_2d, eos_id=ctok.eos_id)

        ids_t = torch.from_numpy(ids_2d.reshape(-1).astype(np.int64))
        cu_t = torch.from_numpy(cu_np)
        tgt_t = torch.from_numpy(tgt_flat.astype(np.int64))
        w_t = w_lut.index_select(0, torch.from_numpy(cat_tgt_flat.astype(np.int64))) * torch.from_numpy(valid_flat.astype(np.float32))

        opt.zero_grads()
        h = model.hidden(ids_t, cu_t, max_seqlen=mx)
        W_eff = (
            LEX.compose_vocab(model.lm_head.weight, model.head_surface_rows)
            if model.head_surface_rows is not None
            else model.lm_head.weight
        )
        b_eff = model.effective_bias()
        if use_sc:
            raw = F.linear(h.float(), W_eff.detach().float())
            s_cap = torch.sigmoid(((raw + 5.0) * (1.0 / 7.5)).clamp(-80.0, 80.0))
            logits = 23.0 * s_cap
            if b_eff is not None:
                logits = logits + b_eff.detach().float()
        else:
            s_cap = None
            logits = F.linear(h.float(), W_eff.detach().float(), b_eff.detach().float() if b_eff is not None else None)
        ce = F.cross_entropy(logits, tgt_t, reduction="none")
        loss = (ce * w_t).sum() / w_t.sum().clamp_min(1.0)
        loss.backward()

        with torch.no_grad():
            dlogits = (F.softmax(logits.detach(), dim=-1) - F.one_hot(tgt_t, ctok.vocab_size).float()) * (
                w_t / w_t.sum().clamp_min(1.0)
            ).unsqueeze(-1)
            if use_sc:
                dc = (23.0 / 7.5) * s_cap.detach() * (1.0 - s_cap.detach())
                d_raw = dlogits * dc
            else:
                d_raw = dlogits
            gW = d_raw.t() @ h.detach().float()
            if model.head_surface_rows is not None:
                LEX.scatter_surface_grad_(gW, model.head_surface_rows)
            if model.lm_head.bias is not None:
                gb = dlogits.sum(dim=0)
                if model.disp_gate is not None:
                    gb = gb * model.disp_gate.float()
                model.lm_head.bias.grad = gb

        opt.step(lr_cur, adam_lr_cur, gW, [], mom_cd_frac=mom_cd)
        if t_frac >= 0.78 and (step % 2 == 0):
            if pema_state is None:
                pema_state = [p.detach().float().clone() for p in model.parameters()]
                pema_k = 1
            else:
                pema_k += 1
                alpha_p = (3.5 + 1.0) / float(pema_k + 3.5)
                for buf, p in zip(pema_state, model.parameters()):
                    buf.lerp_(p.detach().float(), alpha_p)

    if pema_state is not None:
        with torch.no_grad():
            for buf, p in zip(pema_state, model.parameters()):
                p.copy_(buf.to(p.dtype))
    bpb_a = eval_panel_bpb_sc(model, toks, cats, offs, pb_lens, panel_a_docs, T_win, ctok.bos_id, ctok.eos_id, use_softcap=use_sc)
    bpb_b = eval_panel_bpb_sc(model, toks, cats, offs, pb_lens, panel_b_docs, T_win, ctok.bos_id, ctok.eos_id, use_softcap=use_sc)
    return bpb_a, bpb_b


def main():
    T_win = 160
    M.inkling_attn_ref = RA.make_batched_cpu_attn(T_win)
    M.holo_ema_bank = RA.fast_holo_cpu

    data_bundle = RA.build_train_only_dataset(train_dir="/data/train", target_vocab=2048, max_docs=260, slice_toks=1100)

    # Exact Phase-1 seed=101 measurements from bwdvya34b (identical dataset, seed=101, steps=56):
    seed101_done = {
        "A0_base": (3.24451, 3.24474),
        "A1_swa_half": (3.24684, 3.23800),
        "A2_canond": (3.24516, 3.24532),
        "A3_x0_mlp": (3.24327, 3.24427),
        "A4a_dense_ve8": (3.24337, 3.24203),
        "A4b_blex8": (3.24438, 3.24505),
        "A5_win_qmc2": (3.09469, 3.09790),
    }

    cells = [
        ("A0_base", {}),
        ("A1_swa_half", {"sliding_window": 40, "rel_extent": 40}),
        ("A3_x0_mlp", {"use_x0_mlp_anchor": True, "x0_mlp_init": 0.08}),
        ("A4a_dense_ve8", {"use_dense_ve": True}),
        ("A5_win_qmc2", {"arg_win_gamma": 2.0, "arg_win_alpha": 0.02}),
        ("A7_softcap", {"softcap_mode": "asym_23"}),
        ("A8_ar_reset1", {"ar_reset_boundary": True}),
        ("A6a_stack_ar0", {"sliding_window": 40, "rel_extent": 40, "use_x0_mlp_anchor": True, "use_dense_ve": True, "arg_win_gamma": 2.0}),
        ("A6b_stack_ar1", {"sliding_window": 40, "rel_extent": 40, "ar_reset_boundary": True, "use_x0_mlp_anchor": True, "use_dense_ve": True, "arg_win_gamma": 2.0}),
        ("A6c_stack_sc", {"sliding_window": 40, "rel_extent": 40, "ar_reset_boundary": True, "use_x0_mlp_anchor": True, "use_dense_ve": True, "arg_win_gamma": 2.0, "softcap_mode": "asym_23"}),
        ("A6d_stack_cd", {"sliding_window": 40, "rel_extent": 40, "ar_reset_boundary": True, "use_canon_d": True, "use_x0_mlp_anchor": True, "use_dense_ve": True, "arg_win_gamma": 2.0, "softcap_mode": "asym_23"}),
    ]
    seeds = [101, 202]

    results = {name: [] for name, _ in cells}
    t_all = time.perf_counter()
    for seed in seeds:
        for name, ov in cells:
            if seed == 101 and name in seed101_done:
                bpb_a, bpb_b = seed101_done[name]
                results[name].extend([bpb_a, bpb_b])
                print(
                    f"[seed={seed} {name:15s}] panelA={bpb_a:.5f} panelB={bpb_b:.5f} mean={(bpb_a+bpb_b)*0.5:.5f} (cached)",
                    flush=True,
                )
                continue
            t_c = time.perf_counter()
            bpb_a, bpb_b = run_cell_p2(name, ov, seed, data_bundle, T_win=T_win, B_win=4, steps=56)
            dt = time.perf_counter() - t_c
            results[name].extend([bpb_a, bpb_b])
            print(
                f"[seed={seed} {name:15s}] panelA={bpb_a:.5f} panelB={bpb_b:.5f} mean={(bpb_a+bpb_b)*0.5:.5f} ({dt:.1f}s)",
                flush=True,
            )

    base_arr = np.asarray(results["A0_base"], dtype=np.float64)
    print("\n=== PAIRED 4-PANEL ABLATION SUMMARY (2 seeds x 2 unseen-repo panels vs A0_base, /data/train-only) ===", flush=True)
    summary = {}
    for name, _ in cells:
        arr = np.asarray(results[name], dtype=np.float64)
        diff = arr - base_arr
        mean_bpb = float(arr.mean())
        mean_d = float(diff.mean())
        se_d = float(diff.std(ddof=1) / math.sqrt(len(diff))) if len(diff) > 1 else 0.0
        wins = int(np.sum(diff < -1e-6))
        losses = int(np.sum(diff > 1e-6))
        summary[name] = {
            "mean_bpb": round(mean_bpb, 6),
            "delta_vs_base": round(mean_d, 6),
            "se_delta": round(se_d, 6),
            "wins": wins,
            "losses": losses,
            "panels": [round(float(x), 6) for x in arr],
        }
        print(
            f"{name:16s}: mean={mean_bpb:.5f}  delta={mean_d:+.5f} ± {se_d:.5f}  W-L={wins}-{losses}",
            flush=True,
        )
    os.makedirs("/workspace/exp09_ablate", exist_ok=True)
    with open("/workspace/exp09_ablate/results.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "elapsed_s": round(time.perf_counter() - t_all, 1),
                "seed101_dropped_cells": {"A2_canond": [3.24516, 3.24532], "A4b_blex8": [3.24438, 3.24505]},
                "summary": summary,
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
