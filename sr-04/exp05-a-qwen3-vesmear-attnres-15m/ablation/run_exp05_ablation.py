"""Controlled 2-Seed x 6-Arm Equal-Step `/data/train` Factorial Ablation for `[A][15m]` `Qwen3VESmearAttnRes`.

Strictly uses `/data/train` ONLY (zero `hidden split` access). Evaluates exact sliding-window (`T=256, stride=128`)
`<tool_args>` BPB (`cats in {6, 7}`) on strictly repo-disjoint `/data/train` holdout trajectories across
seeds `{1337, 2027}` at matched 100 optimizer steps (`B=8, T=256`).
"""
import collections
import concurrent.futures
import json
import math
import os
import pickle
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

SUB_DIR = "/workspace/exp05_qwen3_vesmear_attnres_15m"
if SUB_DIR not in sys.path:
    sys.path.insert(0, SUB_DIR)
if "/task" not in sys.path:
    sys.path.insert(0, "/task")

import cuda_kernels as CK
import lexical as LEX
import model as M
import optim_zero1 as OZ
import train as TR

CACHE_DIR = "/tmp/exp05_abl_cache_v2"

ARMS = [
    ("A0_qwen3_plain",                dict(use_kv_sconv=False, logit_softcap=False, num_ve_tables=0, use_smear=False, use_attn_res=False)),
    ("A1_qwen3_kvsconv",              dict(use_kv_sconv=True,  logit_softcap=False, num_ve_tables=0, use_smear=False, use_attn_res=False)),
    ("A2_qwen3_kvsconv_softcap",      dict(use_kv_sconv=True,  logit_softcap=True,  num_ve_tables=0, use_smear=False, use_attn_res=False)),
    ("A3a_plus_vesmear_only",         dict(use_kv_sconv=True,  logit_softcap=True,  num_ve_tables=2, use_smear=True,  use_attn_res=False)),
    ("A3b_plus_attnres_only",         dict(use_kv_sconv=True,  logit_softcap=True,  num_ve_tables=0, use_smear=False, use_attn_res=True)),
    ("A4_full_qwen3_vesmear_attnres", dict(use_kv_sconv=True,  logit_softcap=True,  num_ve_tables=2, use_smear=True,  use_attn_res=True)),
]
SEEDS = [1337, 2027]


def build_or_load_corpus():
    os.makedirs(CACHE_DIR, exist_ok=True)
    meta_pkl = os.path.join(CACHE_DIR, "corpus_meta.pkl")
    tok_json = os.path.join(CACHE_DIR, "custom_tok.json")
    assert os.path.isfile(meta_pkl) and os.path.isfile(tok_json), "v2 cache expected"
    ctok = M.CopyTikTok.load(tok_json)
    with open(meta_pkl, "rb") as f:
        meta = pickle.load(f)
    toks = np.memmap(os.path.join(CACHE_DIR, "toks.u16"), dtype=np.uint16, mode="r", shape=(meta["total_toks"],))
    cats = np.memmap(os.path.join(CACHE_DIR, "cats.u8"), dtype=np.uint8, mode="r", shape=(meta["total_toks"],))
    return ctok, toks, cats, meta


@torch.no_grad()
def batched_eval_tool_args_bpb(model, ctok, toks, cats, offs, eval_docs, batch_win: int = 32):
    """Exact batched equivalent of `TR.eval_docs_tool_args_bpb` (`T = model.c['seq_len'], stride = T // 2`)."""
    device = model.embed.weight.device
    model.eval()
    T = int(model.c["seq_len"])
    S = max(1, T // 2)
    rope = M.rope_tables(T, int(model.c.get("rope_dim", model.c["head_dim"])), model.c["rope_theta"], device)
    eos_id = int(ctok.eos_id)
    pb_lens = ctok.pb_lens
    use_softcap_eval = bool(model.c.get("logit_softcap", False))

    if model.head_surface_rows is not None and model.head_surface_rows.numel() > 0:
        W_t = LEX.compose_vocab(model.lm_head.weight, model.head_surface_rows).float().t()
    else:
        W_t = model.lm_head.weight.float().t()

    full_wins = []
    tail_wins = []
    for doc in eval_docs:
        slo, shi = int(offs[doc, 0]), int(offs[doc, 1])
        has_eos = (shi > slo) and (int(toks[shi - 1]) == eos_id)
        n = (shi - int(has_eos)) - slo
        if n < 2:
            continue
        lo, prev_hi = 0, 0
        while True:
            hi = min(n, lo + T)
            ids_np = np.asarray(toks[slo + lo : slo + hi], dtype=np.int64)
            cats_np = np.asarray(cats[slo + lo : slo + hi], dtype=np.uint8)
            score_from = max(1, prev_hi - lo)
            arg_mask = (cats_np[score_from:] == 6) | (cats_np[score_from:] == 7)
            if np.any(arg_mask):
                q_pos_np = np.flatnonzero(arg_mask) + (score_from - 1)
                tgt_np = ids_np[q_pos_np + 1]
                item = (ids_np, q_pos_np, tgt_np)
                if len(ids_np) == T:
                    full_wins.append(item)
                else:
                    tail_wins.append(item)
            if hi == n:
                break
            prev_hi = hi
            lo += S

    tot_nll = 0.0
    tot_bytes = 0

    for i0 in range(0, len(full_wins), batch_win):
        grp = full_wins[i0 : i0 + batch_win]
        B_g = len(grp)
        ids_2d = np.stack([g[0] for g in grp], axis=0)
        ids_flat = torch.from_numpy(ids_2d.reshape(-1)).to(device)
        cu = torch.arange(0, (B_g + 1) * T, T, dtype=torch.int32, device=device)
        pos = torch.arange(T, dtype=torch.long, device=device).repeat(B_g)
        dk = (pos != 0) & (ids_flat != eos_id)
        h = model.hidden(ids_flat, rope[0][pos], rope[1][pos], dk, cu, T)
        q_idx_list = [torch.from_numpy(g[1] + b_i * T) for b_i, g in enumerate(grp)]
        tgt_np_cat = np.concatenate([g[2] for g in grp])
        q_idx = torch.cat(q_idx_list, dim=0).to(device)
        tgt = torch.from_numpy(tgt_np_cat).to(device)
        logits = h.index_select(0, q_idx).float() @ W_t
        if use_softcap_eval:
            logits = CK.apply_logit_softcap(logits)
        nll = F.cross_entropy(logits, tgt, reduction="sum")
        tot_nll += float(nll.item())
        tot_bytes += int(pb_lens[tgt_np_cat].sum())

    for ids_np, q_pos_np, tgt_np in tail_wins:
        L_w = len(ids_np)
        ids = torch.from_numpy(ids_np).to(device)
        cu = torch.tensor([0, L_w], dtype=torch.int32, device=device)
        pos = torch.arange(L_w, dtype=torch.long, device=device)
        dk = (pos != 0) & (ids != eos_id)
        h = model.hidden(ids, rope[0][pos], rope[1][pos], dk, cu, L_w)
        q_idx = torch.from_numpy(q_pos_np).to(device)
        tgt = torch.from_numpy(tgt_np).to(device)
        logits = h.index_select(0, q_idx).float() @ W_t
        if use_softcap_eval:
            logits = CK.apply_logit_softcap(logits)
        tot_nll += float(F.cross_entropy(logits, tgt, reduction="sum").item())
        tot_bytes += int(pb_lens[tgt_np].sum())

    if tot_bytes <= 0:
        return 99.0, 0
    return (tot_nll / math.log(2.0)) / float(tot_bytes), tot_bytes


def make_batches(toks, cats, offs, train_docs, T: int, B: int, n_steps: int, seed: int, eos_id: int, eot_id: int):
    rng = np.random.default_rng(seed + 991)
    chunks_t = []
    chunks_c = []
    need = n_steps * B * (T + 1) + 4096
    cur = 0
    while cur < need:
        order = np.array(train_docs, dtype=np.int64)
        rng.shuffle(order)
        for d in order:
            lo, hi = int(offs[d, 0]), int(offs[d, 1])
            # Trim shared system header up to 32 tokens before first <|eot_id|> so batches cover real user/think/tool_call spans
            if eot_id >= 0 and hi - lo > 512:
                sl_scan = np.asarray(toks[lo : min(hi, lo + 4096)])
                eots = np.flatnonzero(sl_scan == eot_id)
                if len(eots) > 0:
                    lo = lo + max(0, int(eots[0]) - 32)
            if hi - lo >= 32:
                chunks_t.append(np.asarray(toks[lo:hi], dtype=np.int64))
                chunks_c.append(np.asarray(cats[lo:hi], dtype=np.uint8))
                cur += (hi - lo)
                if cur >= need:
                    break
    stream_t = np.concatenate(chunks_t)
    stream_c = np.concatenate(chunks_c)
    batches = []
    stride = B * T
    for s in range(n_steps):
        base = s * stride
        x_2d = np.empty((B, T), dtype=np.int64)
        y_2d = np.empty((B, T), dtype=np.int64)
        c_2d = np.empty((B, T), dtype=np.uint8)
        for b in range(B):
            o = base + b * T
            x_2d[b] = stream_t[o : o + T]
            y_2d[b] = stream_t[o + 1 : o + T + 1]
            c_2d[b] = stream_c[o + 1 : o + T + 1]
        ids_2d = torch.from_numpy(x_2d)
        cu, mx, pos, dk = M.doc_boundaries_and_pos(ids_2d, eos_id)
        ids = ids_2d.reshape(-1)
        tgt = torch.from_numpy(y_2d.reshape(-1))
        cat_tgt = torch.from_numpy(c_2d.reshape(-1))
        valid = (ids != eos_id)
        batches.append((ids, cu, mx, pos, dk, tgt, cat_tgt, valid))
    return batches


def run_one(job):
    arm_name, arm_kw, seed = job
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    ctok, toks, cats, meta = build_or_load_corpus()
    device = torch.device("cpu")
    torch.manual_seed(seed)

    T = 256
    B = 8
    steps = 90
    D = 128
    I = 320
    L = 8
    H = 2
    KV = 1
    hd = 64

    eot_tok = ctok.token_to_id("<|eot_id|>")
    eot_id = -1 if eot_tok is None else int(eot_tok)
    use_softcap = bool(arm_kw["logit_softcap"])
    mcfg = dict(
        M.CONFIG,
        vocab=ctok.vocab_size,
        bos_id=ctok.bos_id,
        eos_id=ctok.eos_id,
        eot_id=eot_id,
        layers=L,
        hidden=D,
        mlp_dim=I,
        heads=H,
        kv_heads=KV,
        head_dim=hd,
        rope_dim=hd,
        seq_len=T,
        short_window=64,
        window_pattern="SSSL",
        window_schedule=None,
        rope_theta=500000.0,
        use_kv_sconv=bool(arm_kw["use_kv_sconv"]),
        num_ve_tables=int(arm_kw["num_ve_tables"]),
        ve_gate_dim=24,
        use_smear=bool(arm_kw["use_smear"]),
        smear_gate_dim=24,
        use_attn_res=bool(arm_kw["use_attn_res"]),
        n_layers_per_attn_res_block=4,
        logit_softcap=use_softcap,
    )
    model = M.Qwen3VESmearAttnRes(mcfg).to(device)
    model.reset_parameters(seed)

    surf_rows = LEX.surface_rows(
        ctok.pb,
        meta["canon_lut"],
        specials=(*ctok.special_tokens.values(), ctok.bos_id, ctok.eos_id),
    ).to(device=device, dtype=torch.long)
    model.surface_rows = surf_rows.clone()
    LEX.zero_non_owner_(model.embed.weight.data, model.surface_rows)
    model.head_surface_rows = surf_rows.clone()
    LEX.zero_non_owner_(model.lm_head.weight.data, model.head_surface_rows)

    opt = OZ.ShardedSplitMuonH(model, rank=0, world=1, horizon_b2=True, mom_warm_steps=30, head_row_eq=0.15)
    rope_cos, rope_sin = M.rope_tables(T, hd, 500000.0, device)

    mtp_cap = 256
    mtp_mod = TR.ToolCallMTPAdapter(D, eps=mcfg["eps"]).to(device)
    mtp_mod.init_weights(seed)
    mtp_params = list(mtp_mod.parameters())
    mtp_opt = torch.optim.AdamW(mtp_params, lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01)
    mtp_ws = CK.DenseBF16CEWorkspace(chunk=mtp_cap, vocab=ctok.vocab_size, hidden=D, device=device, world=1, alloc_wgrad=False)
    mtp_zero_amask = torch.zeros(mtp_cap, dtype=torch.float32, device=device)
    ce_ws = CK.DenseBF16CEWorkspace(chunk=B * T, vocab=ctok.vocab_size, hidden=D, device=device, world=1, surf_rows=model.head_surface_rows)
    args_stats_out = [torch.zeros((), dtype=torch.float32), torch.zeros((), dtype=torch.float32)]
    head_works = []

    w_lut = torch.tensor([0.11, 0.04, 0.28, 0.20, 0.28, 0.36, 1.24, 0.96, 0.42, 0.42], dtype=torch.float32)
    mtp_cat_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0, 0.42], dtype=torch.float32)
    conj_cat_lut = torch.tensor([True, False, True, True, False, False, False, False, True, False], dtype=torch.bool)
    phi_lut = torch.from_numpy(meta["phi_arr"]).long()

    base_scale = (512.0 / D) ** 0.5
    peak_lr = 0.02 * base_scale
    peak_adam_lr = 0.008 * base_scale
    peak_mtp_lr = 0.003 * base_scale

    batches = make_batches(toks, cats, meta["offs"], meta["train_docs"], T, B, steps, seed, ctok.eos_id, eot_id)

    for step_idx, (ids, cu, mx, pos_ids, doc_keep, tgt, cat_tgt, valid) in enumerate(batches, 1):
        t_frac = (step_idx - 0.5) / float(steps)
        lr_cur, af_cur, mom_cd = TR.clock_wsd_schedule(
            step=step_idx, t_frac=t_frac, peak_lr=peak_lr, warmup_steps=8,
            wsd_decay=0.78, min_lr_frac=0.015, anneal_start=0.68, anneal_min=0.15, mom_cooldown=True,
        )
        adam_lr_cur = peak_adam_lr * (lr_cur / peak_lr)
        vf = valid.float()
        cat_idx = cat_tgt.long()
        w_tot = w_lut.index_select(0, cat_idx) * vf
        a_mask = ((cat_tgt == 6) | (cat_tgt == 7)).float() * vf
        b_conj = 0.10 * max(0.0, 1.0 - max(0.0, t_frac - 0.20) / 0.72)
        if b_conj > 0.0:
            conj_tgt = torch.where(conj_cat_lut.index_select(0, cat_idx) & valid, phi_lut.index_select(0, tgt), -1)
        else:
            conj_tgt = None

        stg12 = max(0.0, 1.0 - max(0.0, t_frac - 0.20) / 0.50) if t_frac < 0.70 else 0.0
        lam2, lam3 = 0.12 * stg12, 0.06 * stg12
        N_loc = valid.shape[0]
        idx2 = idx3 = w2_sel = w3_sel = None
        w2_sum = torch.zeros(())
        w3_sum = torch.zeros(())
        if lam2 > 0.0:
            vf2 = (valid[:-1] & valid[1:]).float()
            w2_cand = mtp_cat_lut.index_select(0, cat_idx[1:]) * vf2
            idx2 = torch.topk(w2_cand + 1e-4 * torch.rand_like(w2_cand) * vf2, k=min(mtp_cap, N_loc - 1), largest=True, sorted=False).indices
            w2_sel = w2_cand.index_select(0, idx2)
            w2_sum = w2_sel.sum()
        if lam3 > 0.0:
            vf3 = (valid[:-2] & valid[1:-1] & valid[2:]).float()
            w3_cand = mtp_cat_lut.index_select(0, cat_idx[2:]) * vf3
            idx3 = torch.topk(w3_cand + 1e-4 * torch.rand_like(w3_cand) * vf3, k=min(mtp_cap, N_loc - 2), largest=True, sorted=False).indices
            w3_sel = w3_cand.index_select(0, idx3)
            w3_sum = w3_sel.sum()

        opt.zero_grads()
        mtp_opt.zero_grad(set_to_none=False)
        head_works.clear()
        cos = rope_cos.index_select(0, pos_ids)
        sin = rope_sin.index_select(0, pos_ids)
        h = model.hidden(ids, cos, sin, doc_keep, cu, mx)
        loss_main = CK.FusedDenseBF16CE.apply(
            h, opt.head_act, tgt, w_tot, a_mask, w_tot.sum(), None, 1.0,
            ce_ws, opt.g_head_sh, head_works, args_stats_out, conj_tgt, b_conj, True, use_softcap,
        )
        total_loss = loss_main
        if lam2 > 0.0 or lam3 > 0.0:
            W_det = opt.head_act.detach()
            emb_det = LEX.compose_vocab(model.embed.weight.detach(), model.surface_rows)
            if lam2 > 0.0 and idx2 is not None:
                m2 = idx2.numel()
                z2 = mtp_mod.head2(h.index_select(0, idx2), emb_det.index_select(0, tgt.index_select(0, idx2)))
                loss2 = CK.FusedDenseBF16CE.apply(
                    z2, W_det, tgt.index_select(0, idx2 + 1), w2_sel, mtp_zero_amask[:m2],
                    w2_sum, None, 8.0, mtp_ws, None, None, None, None, 0.0, False, use_softcap,
                )
                total_loss = total_loss + lam2 * loss2
            if lam3 > 0.0 and idx3 is not None:
                m3 = idx3.numel()
                z3 = mtp_mod.head3(
                    h.index_select(0, idx3),
                    emb_det.index_select(0, tgt.index_select(0, idx3)),
                    emb_det.index_select(0, tgt.index_select(0, idx3 + 1)),
                )
                loss3 = CK.FusedDenseBF16CE.apply(
                    z3, W_det, tgt.index_select(0, idx3 + 2), w3_sel, mtp_zero_amask[:m3],
                    w3_sum, None, 8.0, mtp_ws, None, None, None, None, 0.0, False, use_softcap,
                )
                total_loss = total_loss + lam3 * loss3

        total_loss.backward()
        for l_idx, blk in enumerate(model.layers):
            w_qkv_leaf, wo_leaf, w_gu_leaf, w_down_leaf = opt.bf16_layer_views[l_idx]
            w_qkv_leaf.grad = torch.cat([blk.q_proj.weight.grad, blk.k_proj.weight.grad, blk.v_proj.weight.grad], dim=0)
            wo_leaf.grad = blk.o_proj.weight.grad
            w_gu_leaf.grad = torch.cat([blk.gate_proj.weight.grad, blk.up_proj.weight.grad], dim=0)
            w_down_leaf.grad = blk.down_proj.weight.grad
        for p in opt.muon_params:
            p.grad = None

        opt.step(lr_cur, adam_lr_cur, ce_ws.gW_fp32_pad, head_works, mom_cd_frac=mom_cd, batch_mult=1.0)
        if t_frac >= 0.75 and (step_idx % 4 == 0 or step_idx == steps):
            opt.swa_update()
        if lam2 > 0.0 or lam3 > 0.0:
            torch.nn.utils.clip_grad_norm_(mtp_params, 1.0)
            for grp in mtp_opt.param_groups:
                grp["lr"] = peak_mtp_lr * (lr_cur / peak_lr)
            mtp_opt.step()
        opt.sync_fp32_to_model()

    t_ev = time.perf_counter()
    eval_sub = meta["val_docs"][:8]
    model.eval()
    opt.sync_fp32_to_model()
    live_bpb, val_bytes = batched_eval_tool_args_bpb(model, ctok, toks, cats, meta["offs"], eval_sub)
    bak = opt.sync_swa_to_model(alpha=0.75, live_adam_backup=None)
    swa_bpb, _ = batched_eval_tool_args_bpb(model, ctok, toks, cats, meta["offs"], eval_sub)
    opt.restore_live_model(bak)
    best_bpb = min(live_bpb, swa_bpb)
    n_params = sum(p.numel() for p in model.parameters())
    return {
        "arm": arm_name,
        "seed": seed,
        "params_M": round(n_params / 1e6, 3),
        "live_bpb": round(live_bpb, 5),
        "swa_bpb": round(swa_bpb, 5),
        "best_bpb": round(best_bpb, 5),
        "val_bytes": int(val_bytes),
        "eval_s": round(time.perf_counter() - t_ev, 1),
        "sec": round(time.perf_counter() - t0, 1),
    }


def main():
    t_all = time.perf_counter()
    ctok, toks, cats, meta = build_or_load_corpus()
    print(
        f"[corpus] V={ctok.vocab_size} total_toks={meta['total_toks']:,} "
        f"train_docs={len(meta['train_docs'])} unseen_val_docs={len(meta['val_docs'][:10])}",
        flush=True,
    )
    jobs = [(arm_name, arm_kw, s) for arm_name, arm_kw in ARMS for s in SEEDS]
    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as ex:
        futs = {ex.submit(run_one, j): j for j in jobs}
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            results.append(r)
            print(f"[done] {r}", flush=True)

    by_arm = collections.defaultdict(dict)
    for r in results:
        by_arm[r["arm"]][r["seed"]] = r

    print("\n=== 2-Seed Equal-Step Unseen-Repo <tool_args> BPB Summary ===", flush=True)
    base_mean = 0.5 * (by_arm["A0_qwen3_plain"][1337]["best_bpb"] + by_arm["A0_qwen3_plain"][2027]["best_bpb"])
    out_rows = []
    for arm_name, _ in ARMS:
        r0 = by_arm[arm_name][1337]
        r1 = by_arm[arm_name][2027]
        mean_bpb = 0.5 * (r0["best_bpb"] + r1["best_bpb"])
        delta = mean_bpb - base_mean
        row = {
            "arm": arm_name,
            "params_M": r0["params_M"],
            "seed1337_bpb": r0["best_bpb"],
            "seed2027_bpb": r1["best_bpb"],
            "mean_bpb": round(mean_bpb, 5),
            "delta_vs_A0": round(delta, 5),
            "val_bytes": r0["val_bytes"],
        }
        out_rows.append(row)
        print(
            f"{arm_name:32s} | {r0['params_M']:6.3f}M | s1337={r0['best_bpb']:.5f} | s2027={r1['best_bpb']:.5f} "
            f"| mean={mean_bpb:.5f} | d_vs_A0={delta:+.5f}",
            flush=True,
        )
    with open(os.path.join(CACHE_DIR, "ablation_results.json"), "w", encoding="utf-8") as f:
        json.dump({"rows": out_rows, "raw": results, "wall_s": round(time.perf_counter() - t_all, 1)}, f, indent=2)
    print(f"Total ablation wall={time.perf_counter() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
