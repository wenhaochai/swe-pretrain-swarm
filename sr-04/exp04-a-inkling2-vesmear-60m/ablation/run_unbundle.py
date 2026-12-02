"""Surgical 2-Seed Unbundling (`o_proj in {0.50, 0.25}` x `PMI-only` vs `FBall-only`) on `Inkling-2-VESmear` (`#2c7fad6`).

Isolates the exact sub-component drivers behind `(1,0)` (`1.72762`, `-0.02200`) and `(1,1)` (`1.72048`, `-0.02914`)
on the identical 2-seed (`17, 29`) repo-disjoint `/data/train` panel:
  1. `o0.25_plain`   : `attn_out_init_scale=0.25, pmi_rank=0,  fball_final=1.00` (quarter-scale `o_proj` alone)
  2. `o0.50_pmi`     : `attn_out_init_scale=0.50, pmi_rank=24, fball_final=1.00` (half-scale + Directed `+1` PMI SVD, constant sphere)
  3. `o0.50_fball`   : `attn_out_init_scale=0.50, pmi_rank=0,  fball_final=0.85` (half-scale + FBall-0.85, no PMI)
  4. `o0.25_pmi`     : `attn_out_init_scale=0.25, pmi_rank=24, fball_final=1.00` (quarter-scale + Directed `+1` PMI SVD, constant sphere)
"""
import json
import multiprocessing as mp
import os
import sys
import time

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["TORCHDYNAMO_DISABLE"] = "1"

import torch
import torch.nn.functional as F

torch.set_num_threads(1)

sys.path.insert(0, "/workspace/ablation_vesmear_pmi_oinit")
sys.path.insert(0, "/workspace/exp04_vesmear_60m")
sys.path.append("/task")

import model as M
import optim_zero1 as OZ
import train as TR
from run_2x2 import build_seed_panel, interp_at_budget


def run_spec_worker(args_tuple):
    panel, name, o_scale, pmi_rank, fball_final = args_tuple
    torch.set_num_threads(1)
    device = torch.device("cpu")
    seed = int(panel["seed"])
    V_raw = int(panel["vocab"])
    V_pad = ((V_raw + 63) // 64) * 64
    eos_id = int(panel["eos_id"])
    D = 96

    cfg = M.Inkling2VESmear.default_cfg(
        vocab=V_raw,
        padded_vocab=V_pad,
        hidden=D,
        inter=256,
        layers=6,
        heads=4,
        kv_heads=2,
        head_dim=24,
        d_rel=16,
        rel_extent=128,
        sliding_window_size=64,
        loop_start=1,
        loop_end=5,
        loop_num_passes=3,
        n_layers_per_attn_res_block=1,
        loop_gate_rank=12,
        eos_id=eos_id,
        use_ve=True,
        use_smear=True,
        smear_dim=24,
        use_surface_embed=True,
        surface_folded=False,
        attn_out_init_scale=float(o_scale),
        checkpoint_loop=False,
    )
    model = M.Inkling2VESmear(cfg).to(device)
    model.init_weights(seed=seed)
    model.set_surface_rows(torch.from_numpy(panel["surf_rows"]))
    model.act_dtype = torch.float32

    cum_cpu = 0.0
    cum_wall = 0.0
    pmi_wall_s = 0.0
    if pmi_rank > 0:
        w_pmi0 = time.perf_counter()
        p_pmi0 = time.process_time()
        pairs = M.sample_directed_pairs_from_corpus(
            panel["train_toks_flat"], panel["train_offs_arr"], set(),
            V_raw, eos_id, seed=seed + 8301, limit=2**18,
        )
        fitted, _ = M.compute_pmi_svd_factors(pairs, V_raw, pmi_rank, seed=seed + 8301)
        M.install_pmi_init(
            model.embed.weight.data, model.lm_head.weight.data,
            fitted, special_ids=panel["special_ids"],
        )
        cum_cpu += time.process_time() - p_pmi0
        pmi_wall_s = time.perf_counter() - w_pmi0
        cum_wall += pmi_wall_s

    opt = OZ.ShardedInklingMuonH(model, None, rank=0, world=1, embed_wd=0.0)
    w_lut = torch.tensor(TR.W_CAT_BASE, dtype=torch.float32)

    n_steps = len(panel["batches"])
    eval_milestones = {36, 42, 44, 48}
    swa_steps = {33, 37, 41, 45, 48}
    cpu_curve = []
    wall_curve = []
    unseen_raw_48 = seen_raw_48 = unseen_swa_48 = seen_swa_48 = None

    for step_idx, (x_np, y_np, c_np, val_np, cu_list) in enumerate(panel["batches"], start=1):
        t_frac = step_idx / float(n_steps)
        lr_muon, _, _, cd_prog = TR.clock_wsd_schedule(
            step_idx, t_frac, peak_lr=0.014, warmup_steps=6, wsd_decay=0.30
        )
        lr_adam, _, _, _ = TR.clock_wsd_schedule(
            step_idx, t_frac, peak_lr=0.005, warmup_steps=6, wsd_decay=0.30
        )
        fball_cur = TR.fball_wsd_scale(
            t_frac, final_scale=fball_final, warmup_frac=6.0 / n_steps, wsd_decay=0.30, min_lr_frac=0.02
        )

        ids_b = torch.from_numpy(x_np)
        tgt_b = torch.from_numpy(y_np)
        cat_b = torch.from_numpy(c_np).clamp(0, len(TR.W_CAT_BASE) - 1)
        val_b = torch.from_numpy(val_np)
        cu_b = torch.tensor(cu_list, dtype=torch.int32)
        w_tok = torch.where(val_b, w_lut[cat_b], torch.zeros(1))
        w_sum = w_tok.sum().clamp_min(1e-6)

        w0 = time.perf_counter()
        p0 = time.process_time()
        opt.zero_grads()
        h = model.hidden(ids_b, cu_b, 192)
        W_leaf = opt.head_act[:V_raw].detach().float().requires_grad_(True)
        lg = F.linear(h.float(), W_leaf)
        ce = F.cross_entropy(lg, tgt_b, reduction="none")
        loss = (ce * w_tok).sum() / w_sum
        loss.backward()
        opt.g_head_sh[:V_raw].copy_(W_leaf.grad.float())
        opt.step(lr_muon, lr_adam, mom_cd_frac=cd_prog, fball_scale=fball_cur)
        if step_idx in swa_steps:
            opt.swa_accumulate(is_tail=(step_idx >= 41))
        cum_cpu += time.process_time() - p0
        cum_wall += time.perf_counter() - w0

        if step_idx in eval_milestones:
            opt.sync_fp32_to_model()
            res_u = TR.eval_docs_agentic_bpb(model, model.lm_head.weight, panel["unseen_eval"], device, False)
            u_bpb = float(res_u["tool_args_bpb"])
            cpu_curve.append((cum_cpu, u_bpb))
            wall_curve.append((cum_wall, u_bpb))
            if step_idx == n_steps:
                res_s = TR.eval_docs_agentic_bpb(model, model.lm_head.weight, panel["seen_eval"], device, False)
                unseen_raw_48 = u_bpb
                seen_raw_48 = float(res_s["tool_args_bpb"])
                if opt.swa_apply(reproject_sphere=True, use_tail=False, blend_final=0.0):
                    res_u_swa = TR.eval_docs_agentic_bpb(model, model.lm_head.weight, panel["unseen_eval"], device, False)
                    res_s_swa = TR.eval_docs_agentic_bpb(model, model.lm_head.weight, panel["seen_eval"], device, False)
                    unseen_swa_48 = float(res_u_swa["tool_args_bpb"])
                    seen_swa_48 = float(res_s_swa["tool_args_bpb"])
                else:
                    unseen_swa_48, seen_swa_48 = unseen_raw_48, seen_raw_48

    x0, _, _, _, cu0 = panel["batches"][0]
    model.eval()
    with torch.no_grad():
        pre_fold = model.lm_head(model.hidden(torch.from_numpy(x0), torch.tensor(cu0, dtype=torch.int32), 192)).float()
        model.fold_surface_rows()
        post_fold = model.lm_head(model.hidden(torch.from_numpy(x0), torch.tensor(cu0, dtype=torch.int32), 192)).float()
        fold_diff = float((pre_fold - post_fold).abs().max().item())

    return {
        "name": name,
        "o_scale": o_scale,
        "pmi_rank": pmi_rank,
        "fball_final": fball_final,
        "pmi_wall_s": round(pmi_wall_s, 3),
        "fold_diff": fold_diff,
        "unseen_raw_48": unseen_raw_48,
        "seen_raw_48": seen_raw_48,
        "gap_raw_48": unseen_raw_48 - seen_raw_48,
        "unseen_swa_48": unseen_swa_48,
        "seen_swa_48": seen_swa_48,
        "gap_swa_48": unseen_swa_48 - seen_swa_48,
        "cpu_s_48": cum_cpu,
        "wall_s_48": cum_wall,
        "cpu_curve": cpu_curve,
        "wall_curve": wall_curve,
    }


def main():
    base_2x2 = json.load(open("/workspace/ablation_vesmear_pmi_oinit/results_2x2.json"))
    ctx = mp.get_context("spawn")
    specs = [
        ("o0.25_plain", 0.25, 0, 1.00),
        ("o0.50_pmi", 0.50, 24, 1.00),
        ("o0.50_fball", 0.50, 0, 0.85),
        ("o0.25_pmi", 0.25, 24, 1.00),
    ]
    out = {}
    t0 = time.perf_counter()
    for seed in (17, 29):
        panel = build_seed_panel(seed)
        ctrl = next(x for x in base_2x2[str(seed)] if x["cell"] == "(0,0)")
        with ctx.Pool(processes=4) as pool:
            rows = pool.map(run_spec_worker, [(panel, *sp) for sp in specs])
        # Match against each arm's own step-44 fraction (44/48 of ctrl wall_s_48)
        ctrl_wall_44 = ctrl["wall_s_48"] * (44.0 / 48.0)
        for r in rows:
            r["unseen_eq_wall"] = interp_at_budget(r["wall_curve"], ctrl_wall_44)
            print(
                f"[seed={seed}] {r['name']:12s}: raw48={r['unseen_raw_48']:.5f} ({r['unseen_raw_48']-ctrl['unseen_raw_48']:+.5f}) "
                f"| swa48={r['unseen_swa_48']:.5f} ({r['unseen_swa_48']-ctrl['unseen_swa_48']:+.5f}) "
                f"| gap_swa={r['gap_swa_48']:+.5f} | fold={r['fold_diff']:.1e}",
                flush=True,
            )
        out[str(seed)] = rows

    print("\n=== UNBUNDLED 2-SEED MEAN SUMMARY vs (0,0) CONTROL ===", flush=True)
    b17 = next(x for x in base_2x2["17"] if x["cell"] == "(0,0)")
    b29 = next(x for x in base_2x2["29"] if x["cell"] == "(0,0)")
    b_raw = 0.5 * (b17["unseen_raw_48"] + b29["unseen_raw_48"])
    b_swa = 0.5 * (b17["unseen_swa_48"] + b29["unseen_swa_48"])
    for name, _, _, _ in specs:
        r17 = next(x for x in out["17"] if x["name"] == name)
        r29 = next(x for x in out["29"] if x["name"] == name)
        m_raw = 0.5 * (r17["unseen_raw_48"] + r29["unseen_raw_48"])
        m_swa = 0.5 * (r17["unseen_swa_48"] + r29["unseen_swa_48"])
        m_gap = 0.5 * (r17["gap_swa_48"] + r29["gap_swa_48"])
        w_raw = int(r17["unseen_raw_48"] < b17["unseen_raw_48"]) + int(r29["unseen_raw_48"] < b29["unseen_raw_48"])
        w_swa = int(r17["unseen_swa_48"] < b17["unseen_swa_48"]) + int(r29["unseen_swa_48"] < b29["unseen_swa_48"])
        print(
            f"  {name:12s}: mean_raw48={m_raw:.5f} ({m_raw-b_raw:+.5f}, {w_raw}/2) "
            f"| mean_swa48={m_swa:.5f} ({m_swa-b_swa:+.5f}, {w_swa}/2) | mean_gap_swa={m_gap:+.5f}",
            flush=True,
        )
    with open("/workspace/ablation_vesmear_pmi_oinit/results_unbundle.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"[done] unbundle finished in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
