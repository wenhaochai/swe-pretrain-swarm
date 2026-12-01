"""Pre-registered 2-seed repo-disjoint /data/train paired equal-step/token CPU ablation for #7455bfe (`sr-05/exp05`).

Strictly `/data/train` ONLY (`0` `/data/dev` reads). Compares on identical trunk init + identical batch order:
  - Arm 0 (`control`): static `MHGAU` (`use_rel_lag=False, use_virt_sink=False`)
  - Arm 1 (`rellag_only`): `MHGAU` + Inkling Input-Conditioned Relative Lag Bias (`d_rel=16, rel_extent=192, P_init=0`)
  - Arm 2 (`rellag_virtsink`): `MHGAU` + `RelLag` + low-init Per-Token Virtual Sink (`virt_sink_bias_init=-4.0`)
"""
import collections
import hashlib
import json
import math
import os
import sys
import time

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OMP_WAIT_POLICY"] = "PASSIVE"

import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(2)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

sys.path.insert(0, "/workspace/exp05")
import model as M
import optim_zero1 as OZ
import train as TR

LN2 = math.log(2.0)


def prepare_repo_disjoint_data():
    t0 = time.perf_counter()
    tok_src_path = M.resolve_tokenizer_path(os.path.join("/data", "tokenizer.json"), "/data")
    src_toks, src_offs = TR.load_source_tokens("/data/train")
    src_dec = TR.SourceDecoder(tok_src_path)

    n_total = len(src_offs)
    cand_indices = np.linspace(0, n_total - 1, 720, dtype=np.int64)
    docs = []
    eot_src = src_dec.eot_id
    for di in cand_indices:
        slo, shi = int(src_offs[di, 0]), int(src_offs[di, 1])
        L = shi - slo
        if L < 512:
            continue
        head_txt, _, _ = src_dec.decode_body(src_toks, slo, min(shi, slo + 6144))
        rh = TR._extract_repo_hash_str(head_txt)
        if eot_src is not None:
            eots_h = np.flatnonzero(src_toks[slo : min(shi, slo + 8192)] == eot_src)
            sys_skip = (int(eots_h[0]) + 1) if len(eots_h) > 0 else 0
        else:
            sys_skip = 0
        a = slo + min(sys_skip, max(0, L - 512))
        b = min(shi, a + 3072)
        s_txt, _, _ = src_dec.decode_body(src_toks, a, b)
        tc_pos = s_txt.find("<tool_call>")
        if tc_pos < 0 and shi > b:
            a2 = min(shi - 512, b - 256)
            s_txt, _, _ = src_dec.decode_body(src_toks, a2, min(shi, a2 + 3072))
            tc_pos = s_txt.find("<tool_call>")
        if tc_pos < 0:
            continue
        sh_anchor = s_txt.rfind("<|start_header_id|>", 0, max(1, tc_pos - 1200))
        if sh_anchor < 0:
            sh_anchor = s_txt.find("<|start_header_id|>")
        if sh_anchor > 0:
            s_txt = s_txt[sh_anchor:]
        if "<tool_call>" not in s_txt[:5000]:
            continue
        repo_key = (
            rh
            if rh != 0
            else int.from_bytes(hashlib.blake2b(head_txt[:1024].encode("utf-8", "ignore"), digest_size=8).digest(), "little")
        )
        docs.append((int(di), repo_key, True, s_txt))

    by_repo = collections.defaultdict(list)
    for rec in docs:
        by_repo[rec[1]].append(rec)

    rng_split = np.random.default_rng(20261201)
    repo_keys = sorted(by_repo.keys())
    rng_split.shuffle(repo_keys)

    # Fit CopyTikTok strictly on non-val repositories!
    val_repo_cands = set(repo_keys[:105])
    excl_src = {rec[0] for rk in val_repo_cands for rec in by_repo[rk]}
    ctok = TR.fit_copy_tokenizer(
        src_toks, src_offs, src_dec,
        target_vocab=4096, fit_docs=256, seed=0, exclude_src_set=excl_src, max_mb=5.0,
    )
    tagger = TR.ToolArgsTokenTagger(ctok)
    pb_lens = np.asarray(ctok.pb_lens, dtype=np.int64)

    val_sessions = []
    used_val_repos = set()
    for rk in repo_keys[:105]:
        rec = by_repo[rk][0]
        _, _, hb, s_txt = rec
        ids = np.asarray(([ctok.bos_id] if hb else []) + ctok.encode(s_txt), dtype=np.int64)
        if len(ids) < 128:
            continue
        ids = ids[:768]
        cats = tagger.tag_session_slice(ids, 0, len(ids))
        tgt_cats = cats[1:]
        tgt_bytes = pb_lens[ids[1:]]
        args_bytes = int(tgt_bytes[(tgt_cats == 6) | (tgt_cats == 7)].sum())
        if args_bytes >= 48:
            val_sessions.append({
                "src_idx": rec[0],
                "repo_key": int(rk),
                "ids": ids,
                "cats": cats,
                "args_bytes": args_bytes,
                "c6_bytes": int(tgt_bytes[tgt_cats == 6].sum()),
                "c7_bytes": int(tgt_bytes[tgt_cats == 7].sum()),
            })
            used_val_repos.add(rk)
            if len(val_sessions) >= 48:
                break

    train_sessions = []
    train_repos = set()
    for rk in repo_keys:
        if rk in used_val_repos:
            continue
        for rec in by_repo[rk][:2]:
            _, _, hb, s_txt = rec
            ids = np.asarray(([ctok.bos_id] if hb else []) + ctok.encode(s_txt) + [ctok.eos_id], dtype=np.int64)
            if len(ids) < 96:
                continue
            cats = np.zeros(len(ids), dtype=np.uint8)
            cats[:-1] = tagger.tag_session_slice(ids[:-1], 0, len(ids) - 1)
            train_sessions.append((ids, cats))
            train_repos.add(rk)
            if len(train_sessions) >= 320:
                break
        if len(train_sessions) >= 320:
            break

    assert len(used_val_repos & train_repos) == 0, "Repo leakage detected!"
    print(
        f"[data] ready in {time.perf_counter() - t0:.2f}s: V={ctok.vocab_size} "
        f"train_sessions={len(train_sessions)} ({len(train_repos)} repos) "
        f"val_sessions={len(val_sessions)} ({len(used_val_repos)} strictly unseen repos, "
        f"args_bytes={sum(v['args_bytes'] for v in val_sessions):,}, "
        f"c6_bytes={sum(v['c6_bytes'] for v in val_sessions):,}, "
        f"c7_bytes={sum(v['c7_bytes'] for v in val_sessions):,})",
        flush=True,
    )
    return ctok, pb_lens, train_sessions, val_sessions


def build_packed_bins(train_sessions, T: int, bos_id: int, eos_id: int, seed: int):
    rng = np.random.default_rng((seed, 7717))
    order = rng.permutation(len(train_sessions))
    flat_ids = np.concatenate([train_sessions[i][0] for i in order])
    flat_cats = np.concatenate([train_sessions[i][1] for i in order])
    n_bins = len(flat_ids) // T
    ids_bins = flat_ids[: n_bins * T].reshape(n_bins, T).copy()
    cats_bins = flat_cats[: n_bins * T].reshape(n_bins, T).copy()
    elig_bins = np.ones_like(cats_bins, dtype=bool)
    return ids_bins, cats_bins, elig_bins


@torch.no_grad()
def eval_unseen_repos(model, ctok, pb_lens: np.ndarray, val_sessions, cos_tab, sin_tab, T_win: int = 256):
    """Exact varlen-packed stateless window evaluation (`max_diff == 0` vs unbatched `B=1` window scoring)."""
    model.eval()
    eos_id = int(model.c["eos_id"])
    nll_per_sess = [np.zeros(len(vs["ids"]) - 1, dtype=np.float64) for vs in val_sessions]

    # Collect all stateless windows across unseen-repo sessions
    win_jobs = []
    stride = T_win // 2
    for si, vs in enumerate(val_sessions):
        ids = vs["ids"]
        L = len(ids)
        pos_cur = 0
        while pos_cur < L - 1:
            w_lo = 0 if pos_cur == 0 else max(0, pos_cur - (T_win - stride))
            w_hi = min(L, w_lo + T_win)
            win_jobs.append((si, pos_cur, w_lo, w_hi, ids[w_lo:w_hi]))
            if w_hi == L:
                break
            pos_cur = w_hi - 1

    # Score in varlen multi-document packs of 24 windows (strictly isolated via cu_seqlens + doc_keep)
    B_EVAL = 24
    for b0 in range(0, len(win_jobs), B_EVAL):
        batch = win_jobs[b0 : b0 + B_EVAL]
        cu_list = [0]
        pos_parts = []
        dk_parts = []
        ids_parts = []
        mx = 0
        for _, _, _, _, w_ids in batch:
            sub_2d = torch.from_numpy(w_ids).unsqueeze(0)
            cu_i, mx_i, pos_i, dk_i = M.doc_boundaries_and_pos(sub_2d, eos_id)
            base = cu_list[-1]
            for c_val in cu_i[1:].tolist():
                cu_list.append(base + int(c_val))
            mx = max(mx, int(mx_i))
            pos_parts.append(pos_i)
            dk_parts.append(dk_i)
            ids_parts.append(sub_2d.reshape(-1))

        ids_1d = torch.cat(ids_parts, dim=0)
        pos_t = torch.cat(pos_parts, dim=0)
        dk_t = torch.cat(dk_parts, dim=0)
        cu_t = torch.tensor(cu_list, dtype=torch.int32)

        h = model.hidden(ids_1d, cos_tab[pos_t], sin_tab[pos_t], dk_t, cu_t, mx)
        logits = (h @ model.lm_head.weight.t()).float()

        off = 0
        for si, pos_cur, w_lo, w_hi, w_ids in batch:
            w_len = len(w_ids)
            w_logits = logits[off : off + w_len - 1]
            targets = torch.from_numpy(w_ids[1:])
            ce = F.cross_entropy(w_logits, targets, reduction="none").numpy()
            score_from = pos_cur - w_lo
            nll_per_sess[si][pos_cur : w_hi - 1] = ce[score_from:]
            off += w_len

    per_sess = []
    tot_args_bits = 0.0
    tot_args_bytes = 0
    tot_c6_bits = 0.0
    tot_c6_bytes = 0
    tot_c7_bits = 0.0
    tot_c7_bytes = 0
    tot_asst_bits = 0.0
    tot_asst_bytes = 0

    for si, vs in enumerate(val_sessions):
        ids = vs["ids"]
        cats = vs["cats"]
        bits_tok = nll_per_sess[si] / LN2
        t_cats = cats[1:]
        t_bytes = pb_lens[ids[1:]]

        m_args = (t_cats == 6) | (t_cats == 7)
        m_c6 = t_cats == 6
        m_c7 = t_cats == 7
        m_asst = (t_cats >= 3) & (t_cats <= 7)

        s_args_bits = float(bits_tok[m_args].sum())
        s_args_bytes = int(t_bytes[m_args].sum())
        tot_args_bits += s_args_bits
        tot_args_bytes += s_args_bytes

        tot_c6_bits += float(bits_tok[m_c6].sum())
        tot_c6_bytes += int(t_bytes[m_c6].sum())
        tot_c7_bits += float(bits_tok[m_c7].sum())
        tot_c7_bytes += int(t_bytes[m_c7].sum())
        tot_asst_bits += float(bits_tok[m_asst].sum())
        tot_asst_bytes += int(t_bytes[m_asst].sum())

        per_sess.append({
            "src_idx": vs["src_idx"],
            "bits": s_args_bits,
            "bytes": s_args_bytes,
            "bpb": s_args_bits / max(1, s_args_bytes),
        })

    model.train()
    return {
        "args_bpb": tot_args_bits / max(1, tot_args_bytes),
        "c6_bpb": tot_c6_bits / max(1, tot_c6_bytes),
        "c7_bpb": tot_c7_bits / max(1, tot_c7_bytes),
        "asst_bpb": tot_asst_bits / max(1, tot_asst_bytes),
        "args_bytes": tot_args_bytes,
        "c6_bytes": tot_c6_bytes,
        "c7_bytes": tot_c7_bytes,
        "per_sess": per_sess,
    }


def run_arm(arm_name: str, arm_overrides: dict, seed: int, ctok, pb_lens, bins_pack, val_sessions):
    T, B, STEPS = 256, 2, 60
    ids_bins, cats_bins, elig_bins = bins_pack
    n_bins = len(ids_bins)
    eot_tok = ctok.token_to_id("<|eot_id|>")
    eot_id = -1 if eot_tok is None else int(eot_tok)

    mcfg = dict(
        M.CONFIG,
        vocab=ctok.vocab_size,
        bos_id=ctok.bos_id,
        eos_id=ctok.eos_id,
        eot_id=eot_id,
        layers=4,
        hidden=96,
        mlp_dim=192,
        heads=4,
        kv_heads=4,
        head_dim=64,
        rope_dim=32,
        seq_len=T,
        window_schedule=(64, 128, 256, -1),
        num_passes=1,
        **arm_overrides,
    )
    torch.manual_seed(1000 + seed)
    model = M.MHGAU(mcfg)
    model.reset_parameters(1000 + seed)
    opt = OZ.ShardedSplitMuonH(model, rank=0, world=1)

    mtp = TR.ToolCallMTPAdapter(96)
    mtp.init_weights(1000 + seed)
    mtp_opt = torch.optim.AdamW(mtp.parameters(), lr=3e-3, betas=(0.9, 0.95), weight_decay=0.01)

    cos_tab, sin_tab = M.rope_tables(T, 32, 1e6, torch.device("cpu"))
    base_lut = torch.tensor([0.25, 0.05, 0.25, 0.65, 1.40, 2.20, 5.50, 3.00, 1.50, 1.20], dtype=torch.float32)
    swa_steps_grid = {44, 48, 52, 56, 60}

    rng_b = np.random.default_rng((seed, 424242))
    perm = np.concatenate([rng_b.permutation(n_bins) for _ in range((STEPS * B // n_bins) + 2)])

    t0 = time.perf_counter()
    step0_loss = None
    curve = {}

    for step in range(1, STEPS + 1):
        b_idx = perm[(step - 1) * B : step * B]
        ids_2d = ids_bins[b_idx]
        cats_2d = cats_bins[b_idx]
        elig_2d = elig_bins[b_idx]
        tgt_flat, cat_flat, val_flat = TR.build_dense_targets(ids_2d, cats_2d, elig_2d, ctok.eos_id)

        ids_t = torch.from_numpy(ids_2d)
        cu, mx, pos_t, dk_t = M.doc_boundaries_and_pos(ids_t, ctok.eos_id)
        ids_1d = ids_t.reshape(-1)
        tgt_t = torch.from_numpy(tgt_flat)
        cat_t = torch.from_numpy(cat_flat).long()
        val_t = torch.from_numpy(val_flat)

        t_frac = (step - 0.5) / float(STEPS)
        lr_cur, af_cur, mom_cd = TR.clock_wsd_schedule(
            step=step, t_frac=t_frac, peak_lr=0.022, warmup_steps=8,
            wsd_decay=0.78, min_lr_frac=0.02, anneal_start=0.68, anneal_min=0.30,
        )
        adam_lr_cur = 0.003 * (lr_cur / 0.022)
        for pg in mtp_opt.param_groups:
            pg["lr"] = adam_lr_cur

        opt.zero_grads()
        mtp_opt.zero_grad(set_to_none=True)

        h = model.hidden(ids_1d, cos_tab[pos_t], sin_tab[pos_t], dk_t, cu, mx)
        logits = (h @ model.lm_head.weight.t()).float()

        w_lut = torch.ones_like(base_lut) + af_cur * (base_lut - 1.0)
        w_lut[6] = base_lut[6]
        w_lut[7] = base_lut[7]
        tok_w = torch.where(val_t, w_lut[cat_t], torch.zeros_like(cat_t, dtype=torch.float32))
        ce_vec = F.cross_entropy(logits, tgt_t, reduction="none")
        main_loss = (ce_vec * tok_w).sum() / tok_w.sum().clamp(min=1.0)

        mtp_scale = 0.25 * max(0.0, 1.0 - t_frac)
        if mtp_scale > 1e-4:
            tc_mask = val_t[:-2] & val_t[1:-1] & ((cat_t[1:-1] == 5) | (cat_t[1:-1] == 6) | (cat_t[1:-1] == 7))
            tc_idx = torch.nonzero(tc_mask, as_tuple=False).squeeze(-1)
            if tc_idx.numel() > 0:
                if tc_idx.numel() > 128:
                    tc_idx = tc_idx[:128]
                e1 = model.embed(ids_1d[tc_idx + 1]).detach()
                h2 = mtp.head2(h[tc_idx], e1)
                w_det = model.lm_head.weight.detach()
                loss_m2 = F.cross_entropy(h2 @ w_det.t(), ids_1d[tc_idx + 2])
                tc3 = tc_idx[tc_idx + 3 < ids_1d.numel()]
                if tc3.numel() > 0:
                    e1_3 = model.embed(ids_1d[tc3 + 1]).detach()
                    e2_3 = model.embed(ids_1d[tc3 + 2]).detach()
                    h3 = mtp.head3(h[tc3], e1_3, e2_3)
                    loss_m3 = F.cross_entropy(h3 @ w_det.t(), ids_1d[tc3 + 3])
                    mtp_loss = 0.65 * loss_m2 + 0.35 * loss_m3
                else:
                    mtp_loss = loss_m2
                tot_loss = main_loss + mtp_scale * mtp_loss
            else:
                tot_loss = main_loss
        else:
            tot_loss = main_loss

        if step == 1:
            step0_loss = float(main_loss.item())

        tot_loss.backward()
        opt.g_head_sh[:opt.head_valid_rows].copy_(model.lm_head.weight.grad)
        opt.step(lr_cur, adam_lr_cur, model.lm_head.weight.grad, [], mom_cd_frac=mom_cd)
        mtp_opt.step()

        if step in swa_steps_grid:
            opt.update_swa()

        if step == 30:
            opt.sync_fp32_to_model(mode="raw")
            ev30 = eval_unseen_repos(model, ctok, pb_lens, val_sessions, cos_tab, sin_tab, T_win=T)
            curve["step30_raw"] = {k: round(ev30[k], 6) for k in ("args_bpb", "c6_bpb", "c7_bpb", "asst_bpb")}

    wall_s = time.perf_counter() - t0
    opt.sync_fp32_to_model(mode="raw")
    ev_raw = eval_unseen_repos(model, ctok, pb_lens, val_sessions, cos_tab, sin_tab, T_win=T)
    opt.sync_fp32_to_model(mode="swa_euc")
    ev_swa = eval_unseen_repos(model, ctok, pb_lens, val_sessions, cos_tab, sin_tab, T_win=T)

    rel_diag = []
    sink_diag = []
    for li, blk in enumerate(model.layers):
        if blk.use_rel_lag:
            pw = blk.rel_proj.weight.detach().float()
            rel_diag.append({
                "layer": li,
                "win": blk.window,
                "p_frob": round(float(pw.norm().item()), 4),
                "p_max": round(float(pw.abs().max().item()), 4),
                "lag0_norm": round(float(pw[0].norm().item()), 4),
                "lag1_8_norm": round(float(pw[1:9].norm().item()), 4),
                "lag9_64_norm": round(float(pw[9:65].norm().item()), 4),
            })
        if blk.use_virt_sink:
            sb = blk.sink_bias.detach().float()
            sink_diag.append({
                "layer": li,
                "sink_bias_mean": round(float(sb.mean().item()), 4),
                "sink_bias_max": round(float(sb.max().item()), 4),
            })

    best_mode = "swa_euc" if ev_swa["args_bpb"] <= ev_raw["args_bpb"] else "raw"
    ev_best = ev_swa if best_mode == "swa_euc" else ev_raw
    n_params = sum(p.numel() for p in model.parameters())

    print(
        f"[{arm_name:18s} | seed={seed}] params={n_params/1e6:.3f}M wall={wall_s:.1f}s "
        f"step0_loss={step0_loss:.6f} step30_raw={curve['step30_raw']['args_bpb']:.5f} "
        f"step60_raw={ev_raw['args_bpb']:.5f} step60_swa={ev_swa['args_bpb']:.5f} "
        f"(c6={ev_swa['c6_bpb']:.5f}, c7={ev_swa['c7_bpb']:.5f}, asst={ev_swa['asst_bpb']:.5f})",
        flush=True,
    )
    return {
        "arm": arm_name,
        "seed": seed,
        "n_params": n_params,
        "wall_s": round(wall_s, 2),
        "step0_loss": round(step0_loss, 7),
        "step30_raw": curve["step30_raw"],
        "step60_raw": {k: round(ev_raw[k], 6) for k in ("args_bpb", "c6_bpb", "c7_bpb", "asst_bpb")},
        "step60_swa": {k: round(ev_swa[k], 6) for k in ("args_bpb", "c6_bpb", "c7_bpb", "asst_bpb")},
        "best_mode": best_mode,
        "best_args_bpb": round(ev_best["args_bpb"], 6),
        "per_sess_swa": ev_swa["per_sess"],
        "rel_diag": rel_diag,
        "sink_diag": sink_diag,
    }


def paired_bootstrap_ci(sess_ctrl, sess_cand, n_boot: int = 10000, seed: int = 999):
    """Exact byte-weighted paired bootstrap over N = 96 (seed x unseen-repo) eval sessions."""
    assert len(sess_ctrl) == len(sess_cand)
    n = len(sess_ctrl)
    b_ctrl = np.array([s["bits"] for s in sess_ctrl], dtype=np.float64)
    b_cand = np.array([s["bits"] for s in sess_cand], dtype=np.float64)
    by = np.array([s["bytes"] for s in sess_ctrl], dtype=np.float64)
    obs_ctrl = float(b_ctrl.sum() / by.sum())
    obs_cand = float(b_cand.sum() / by.sum())
    obs_delta = obs_cand - obs_ctrl
    wins = int(np.sum((b_cand / np.maximum(1.0, by)) < (b_ctrl / np.maximum(1.0, by))))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    by_s = np.maximum(1.0, by[idx].sum(axis=1))
    deltas = (b_cand[idx].sum(axis=1) - b_ctrl[idx].sum(axis=1)) / by_s
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    p_pos = float(np.mean(deltas >= 0.0))
    return {
        "n_paired_sessions": n,
        "ctrl_bpb": round(obs_ctrl, 6),
        "cand_bpb": round(obs_cand, 6),
        "delta_bpb": round(obs_delta, 6),
        "rel_pct": round(100.0 * obs_delta / max(1e-9, obs_ctrl), 3),
        "ci95": [round(float(lo), 6), round(float(hi), 6)],
        "p_one_sided": round(p_pos, 5),
        "sess_wins": f"{wins}/{n}",
    }


def main():
    ctok, pb_lens, train_sessions, val_sessions = prepare_repo_disjoint_data()
    arms = [
        ("control", {"use_rel_lag": False, "use_virt_sink": False}),
        ("rellag_only", {"use_rel_lag": True, "d_rel": 16, "rel_extent": 192, "rel_proj_init_std": 0.0, "use_virt_sink": False}),
        ("rellag_virtsink", {"use_rel_lag": True, "d_rel": 16, "rel_extent": 192, "rel_proj_init_std": 0.0, "use_virt_sink": True, "virt_sink_bias_init": -4.0}),
    ]
    all_runs = {nm: [] for nm, _ in arms}

    for seed in (0, 1):
        bins_pack = build_packed_bins(train_sessions, T=256, bos_id=ctok.bos_id, eos_id=ctok.eos_id, seed=seed)
        for nm, ov in arms:
            res = run_arm(nm, ov, seed, ctok, pb_lens, bins_pack, val_sessions)
            all_runs[nm].append(res)
        s0_diff = abs(all_runs["control"][-1]["step0_loss"] - all_runs["rellag_only"][-1]["step0_loss"])
        print(f"[seed={seed}] step0_loss parity |control - rellag_only| = {s0_diff:.2e}", flush=True)
        assert s0_diff < 5e-5, f"Step-0 parity violated: {s0_diff}"

    ctrl_sess = [s for r in all_runs["control"] for s in r["per_sess_swa"]]
    rel_sess = [s for r in all_runs["rellag_only"] for s in r["per_sess_swa"]]
    both_sess = [s for r in all_runs["rellag_virtsink"] for s in r["per_sess_swa"]]

    stats_rel_vs_ctrl = paired_bootstrap_ci(ctrl_sess, rel_sess)
    stats_both_vs_ctrl = paired_bootstrap_ci(ctrl_sess, both_sess)
    stats_both_vs_rel = paired_bootstrap_ci(rel_sess, both_sess)

    summary = {
        "protocol": {
            "split": "strictly_repo_disjoint_/data/train_only (0 /data/dev reads)",
            "n_train_sessions": len(train_sessions),
            "n_val_sessions": len(val_sessions),
            "seeds": [0, 1],
            "steps_per_seed": 60,
            "tokens_per_seed": 30720,
            "model": "MHGAU L=4 D=96 mlp=192 H=KV=4 hd=64 r_dim=32 windows=(64,128,256,-1) + Holo-PPM* + IsoCTW + NorMuonH + MTP-{2,3} + Cooldown-SWA",
        },
        "runs": {
            nm: [{k: v for k, v in r.items() if k != "per_sess_swa"} for r in rs]
            for nm, rs in all_runs.items()
        },
        "paired_bootstrap": {
            "rellag_only_vs_control": stats_rel_vs_ctrl,
            "rellag_virtsink_vs_control": stats_both_vs_ctrl,
            "rellag_virtsink_vs_rellag_only": stats_both_vs_rel,
        },
    }
    out_path = "/workspace/ablation_exp05_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("\n=== PAIRED 2-SEED BOOTSTRAP SUMMARY ===", flush=True)
    print(json.dumps(summary["paired_bootstrap"], indent=2), flush=True)


if __name__ == "__main__":
    main()
