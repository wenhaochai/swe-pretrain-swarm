"""Wave-6 3-seed unseen-repo ablation isolating wincopy_mode={none, args_only, full} & warm_div at eval_iso_bos=False.
Imports ablate_exp13_wave5 directly for 100% bit-exact parity with Wave-5 E1_nodump_ge2 (raw=1.99454, cal=1.95736).
"""
import collections
import multiprocessing as mp
import sys
import time
import numpy as np

sys.path.insert(0, "/workspace/exp12")
sys.path.insert(0, "/workspace/scripts")

import ablate_exp13_wave5 as W5

_W6_B = None
_W6_ARMS = None


def run_wave6_arm(name: str, seed: int, cfg: dict, bundle: dict):
    import torch
    import torch.nn.functional as F
    import lexical as LEX
    import model as M
    import train as T
    import ablate_exp12_data_tok as P1

    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    T_seq = P1.T_SEQ_ABL
    B_batch = 3
    steps = 32
    ctok = bundle["ctok"]
    tagger = bundle["tagger"]
    tr_ids = bundle["tr_ids"]
    tr_cats = bundle["tr_cats"]
    tr_bcats = bundle["tr_bcats"]

    specials = (*ctok.special_tokens.values(), *ctok.system_bodies.values(), ctok.bos_id, ctok.eos_id)
    surf_rows = LEX.surface_rows(ctok.pb, tagger.canon_lut, specials=specials).to(dtype=torch.long)

    m_cfg = dict(M.CONFIG)
    m_cfg.update(
        vocab=ctok.vocab_size,
        bos_id=ctok.bos_id,
        eos_id=ctok.eos_id,
        hidden=128,
        inter=320,
        layers=3,
        heads=4,
        kv_heads=1,
        head_dim=32,
        loop_num_passes=1,
        loop_start=1,
        loop_end=2,
        full_attn_every=3,
        full_attn_offset=2,
        sliding_window_size=64,
        seq_len=T_seq,
        checkpoint_loop=False,
    )
    device = torch.device("cpu")
    model = M.Inkling2Mini(m_cfg).to(device=device, dtype=torch.float32)
    model.init_weights(seed)
    model.surface_rows = surf_rows
    model.head_surface_rows = surf_rows
    LEX.zero_non_owner_(model.embed.weight.data, model.surface_rows)
    LEX.zero_non_owner_(model.lm_head.weight.data, model.head_surface_rows)

    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, betas=(0.9, 0.95), weight_decay=0.05)

    repo_cnt = collections.Counter(bundle["train_repos"])
    doc_probs = np.empty(len(tr_ids), dtype=np.float64)
    for i in range(len(tr_ids)):
        rw = (max(1, repo_cnt[bundle["train_repos"][i]])) ** (-0.35)
        doc_probs[i] = rw * (1.0 if bundle["train_res"][i] == 1 else 0.16)
    doc_probs /= doc_probs.sum()

    prim_order = rng.choice(len(tr_ids), size=steps * B_batch * 2, replace=True, p=doc_probs)
    prim_cursor = 0

    warm = int(cfg.get("warm", 16))
    extra_mode = cfg.get("extra_mode", "v3_clean")
    eval_iso_bos = cfg.get("eval_iso_bos", False)
    wincopy_mode = cfg.get("wincopy_mode", "none")
    prim_crop = cfg.get("prim_crop", "nodump_ge2")
    ex_wins = W5.build_extra_windows_w5(
        bundle, extra_mode, eval_iso_bos, wincopy_mode, T_seq, warm, seed, max_wins=96
    )
    ex_cursor = 0

    anneal_start = cfg.get("anneal_start", 0.55)
    anneal_min = cfg.get("anneal_min", 0.02)
    anneal_min_dead = cfg.get("anneal_min_dead", 0.01)
    anneal_min_src = cfg.get("anneal_min_src", 0.04)

    w_tool, w_think, w_copy_src = 0.04, 0.08, 0.50
    w_synth, w_copy = 1.24, 0.96

    model.train()
    for st in range(steps):
        t_frac = st / float(max(1, steps))
        if t_frac < 0.04:
            lr_mult = (st + 1) / max(1.0, 0.04 * steps)
        elif t_frac <= 0.22:
            lr_mult = 1.0
        else:
            cd = (t_frac - 0.22) / 0.78
            lr_mult = max(0.05, 1.0 - 0.95 * cd)
        for pg in opt.param_groups:
            pg["lr"] = 2.4e-3 * lr_mult

        if t_frac < 0.25 or t_frac >= 0.76 or not ex_wins:
            p_ex = 0.0
        elif t_frac <= 0.58:
            p_ex = 0.30
        else:
            p_ex = 0.30 * (1.0 - (t_frac - 0.58) / 0.18)

        ids_2d = np.empty((B_batch, T_seq), dtype=np.int64)
        cats_2d = np.empty((B_batch, T_seq), dtype=np.uint8)
        elig_2d = np.empty((B_batch, T_seq), dtype=bool)

        for j in range(B_batch):
            use_ex = (p_ex > 0.0) and (rng.random() < p_ex)
            u_qmc = ((seed * 0.137 + (st * B_batch + j) * W5._GOLDEN) % 1.0)
            if use_ex:
                wi, wc, we = ex_wins[ex_cursor % len(ex_wins)]
                ex_cursor += 1
                ids_2d[j], cats_2d[j], elig_2d[j] = wi, wc, we
            else:
                d_idx = int(prim_order[prim_cursor % len(prim_order)])
                prim_cursor += 1
                ids_2d[j], cats_2d[j], elig_2d[j] = W5.slice_primary_doc_w5(
                    tr_ids[d_idx], tr_cats[d_idx], tr_bcats[d_idx], T_seq, u_qmc,
                    warm=warm, bos_id=ctok.bos_id, eos_id=ctok.eos_id,
                    canon_lut=tagger.canon_lut, eval_iso_bos=eval_iso_bos,
                    wincopy_mode=wincopy_mode, prim_crop=prim_crop,
                )

        tgt_flat, cat_flat, val_flat = T.build_dense_targets(ids_2d, cats_2d, elig_2d, ctok.eos_id)

        if t_frac <= anneal_start:
            af_gen, af_dead, af_src = 1.0, 1.0, 1.0
        else:
            a_prog = (t_frac - anneal_start) / max(1e-6, 1.0 - anneal_start)
            af_gen = 1.0 - (1.0 - anneal_min) * a_prog
            af_dead = 1.0 - (1.0 - anneal_min_dead) * a_prog
            af_src = 1.0 - (1.0 - anneal_min_src) * a_prog

        p_cal = min(1.0, max(0.0, (t_frac - 0.72) / 0.20))
        w6 = (1.0 - p_cal) * w_synth + p_cal * 1.0
        w7 = (1.0 - p_cal) * w_copy + p_cal * 1.0

        w_lut = torch.tensor(
            [af_dead * w_tool, 0.0, af_gen * 0.15, af_dead * w_think, af_gen * 0.35, af_gen * 0.45, w6, w7, af_src * w_copy_src],
            dtype=torch.float32,
            device=device,
        )

        tgt_t = torch.from_numpy(tgt_flat).long()
        cat_t = torch.from_numpy(cat_flat).long()
        val_t = torch.from_numpy(val_flat)

        w_tot = w_lut.index_select(0, cat_t) * val_t.float()
        act_idx = torch.nonzero(w_tot > 0.0, as_tuple=False).squeeze(-1)
        if act_idx.numel() == 0:
            continue
        opt.zero_grad(set_to_none=True)
        cu_np, mx, _, _ = M.doc_boundaries_and_pos_np(ids_2d, eos_id=ctok.eos_id)
        ids_flat = torch.from_numpy(ids_2d.reshape(-1)).long()
        cu_t = torch.from_numpy(cu_np).to(dtype=torch.int32)
        h = model.hidden(ids_flat, cu_t, int(mx))
        W_comp = LEX.compose_vocab(model.lm_head.weight, model.head_surface_rows)
        logits = F.linear(h.index_select(0, act_idx), W_comp)
        ce = F.cross_entropy(logits, tgt_t.index_select(0, act_idx), reduction="none")
        w_act = w_tot.index_select(0, act_idx)
        loss = (ce * w_act).sum() / w_act.sum().clamp_min(1.0)
        loss.backward()
        LEX.zero_non_owner_(model.embed.weight.grad, model.surface_rows)
        LEX.zero_non_owner_(model.lm_head.weight.grad, model.head_surface_rows)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    t_grid = (0.85, 0.92, 0.96, 1.00, 1.04, 1.08, 1.15)
    p_bpbs = P1.score_packed_multi_temp(model, bundle["pr_pack"], temps=t_grid)
    best_tau = t_grid[int(np.argmin(p_bpbs))]
    raw_bpb, cal_bpb = P1.score_packed_multi_temp(model, bundle["va_pack"], temps=(1.0, best_tau))
    dt = time.perf_counter() - t0
    print(f"seed={seed} {name:<24} raw={raw_bpb:.5f} cal={cal_bpb:.5f} tau={best_tau:.2f} ({dt:.1f}s)", flush=True)
    return raw_bpb, cal_bpb


def _worker_w6(seed: int):
    import torch
    torch.set_num_threads(1)
    out = []
    for name, cfg in _W6_ARMS:
        out.append((name, run_wave6_arm(name, seed, cfg, _W6_B)))
    return seed, out


def main():
    global _W6_B, _W6_ARMS
    _W6_B = W5.build_wave5_bundle()
    base = dict(
        extra_mode="v3_clean",
        prim_crop="nodump_ge2",
        eval_iso_bos=False,
        anneal_start=0.55,
        anneal_min=0.02,
        anneal_min_dead=0.01,
        anneal_min_src=0.04,
        warm=16,
    )
    _W6_ARMS = [
        ("F0_w5_ctrl", {**base, "wincopy_mode": "none"}),
        ("F1_wincopy_full", {**base, "wincopy_mode": "full"}),
        ("F2_wincopy_args", {**base, "wincopy_mode": "args_only"}),
        ("F3_wcfull_warm_half", {**base, "wincopy_mode": "full", "warm": 8}),
    ]
    seeds = [1337, 2027, 3141]
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=3) as pool:
        seed_outs = pool.map(_worker_w6, seeds)

    by_arm = collections.defaultdict(dict)
    for seed, res_list in seed_outs:
        for name, (r_b, c_b) in res_list:
            by_arm[name][seed] = (r_b, c_b)

    print("\n=== WAVE-6 3-SEED UNSEEN-REPO SUMMARY (nanotb/bpb.py-exact eval, vs F0_w5_ctrl) ===", flush=True)
    c_raws = [by_arm["F0_w5_ctrl"][s][0] for s in seeds]
    c_cals = [by_arm["F0_w5_ctrl"][s][1] for s in seeds]
    cm_r, cm_c = float(np.mean(c_raws)), float(np.mean(c_cals))
    for name, _ in _W6_ARMS:
        rs = [by_arm[name][s][0] for s in seeds]
        cs = [by_arm[name][s][1] for s in seeds]
        mr, mc = float(np.mean(rs)), float(np.mean(cs))
        rw = sum(1 for r, cr in zip(rs, c_raws) if r < cr - 1e-7)
        cw = sum(1 for c, cc in zip(cs, c_cals) if c < cc - 1e-7)
        print(
            f"{name:<24} raw={mr:.5f} (d_raw={mr-cm_r:+.5f}, rwins={rw}/3) "
            f"cal={mc:.5f} (d_cal={mc-cm_c:+.5f}, cwins={cw}/3) "
            f"per_seed_raw={[round(x, 5) for x in rs]}",
            flush=True,
        )


if __name__ == "__main__":
    main()
