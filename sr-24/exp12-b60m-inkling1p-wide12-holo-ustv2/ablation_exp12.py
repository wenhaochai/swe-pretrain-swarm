"""Paired 2-seed unseen-repo `/data/train` Inkling 2 Mini CPU ablation for `/workspace/exp12`.

Strictly reads `/data/train` ONLY (zero eval-split access).
Shares one retokenized + pretagged 400-session uniform-stride `/data/train` slice across arms,
holding out strictly unseen-repo sessions (`holdout_repo_overlap == 0`) completely untouched
by training, with `unseen_docs` completely untouched by SWA selection or `id_inv_tau` gating.
"""
import math
import multiprocessing as mp
import os

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, "/workspace/exp12")

import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
torch.set_num_interop_threads(1)

import cuda_kernels as CK
import data_utils as DU
import model as M
import optim_zero1 as OZ
import train as TR

_META_CACHE = "/tmp/sr24_ablation_meta_v1.npz"
_PREP_GLOBAL = None


def _load_or_scan_meta(split_dir: str, n_tot: int):
    if os.path.isfile(_META_CACHE):
        z = np.load(_META_CACHE, allow_pickle=False)
        if len(z["res"]) == n_tot:
            return (
                z["res"],
                z["repos"].tolist(),
                z["inst"].tolist(),
                z["langs"].tolist(),
                z["srcs"].tolist(),
            ), 0.0
    scanner = DU.AsyncMetadataScanner(split_dir, expected_n=n_tot, timeout_s=360.0)
    meta_full, meta_dt, meta_err = scanner.join()
    assert meta_full is not None, f"AsyncMetadataScanner failed: {meta_err} ({meta_dt:.1f}s)"
    res_f, repos_f, inst_f, langs_f, srcs_f = meta_full
    np.savez(
        _META_CACHE,
        res=np.asarray(res_f, dtype=np.int8),
        repos=np.asarray(repos_f, dtype="U80"),
        inst=np.asarray(inst_f, dtype="U96"),
        langs=np.asarray(langs_f, dtype="U24"),
        srcs=np.asarray(srcs_f, dtype="U32"),
    )
    return meta_full, meta_dt


def _cap_doc_slices(docs, max_toks: int = 768):
    out = []
    for ids_d, cats_d in docs:
        if len(ids_d) > max_toks:
            out.append((ids_d[:max_toks], cats_d[:max_toks]))
        else:
            out.append((ids_d, cats_d))
    return out


def prepare_slice(data_root: str = "/data/train", n_docs_pick: int = 400, target_vocab: int = 4096):
    t0 = time.perf_counter()
    split_dir = DU.resolve_train_split_dir(data_root)
    src_toks, src_offs = DU.load_source_tokens(split_dir)
    n_tot = len(src_offs)
    meta_full, meta_dt = _load_or_scan_meta(split_dir, n_tot)

    tok_path = M.resolve_tokenizer_path(
        os.path.join(split_dir, "tokenizer.json"),
        os.path.join(os.path.dirname(split_dir), "tokenizer", "tokenizer.json"),
    )
    dec = DU.SourceDecoder(tok_path)

    lens_f = src_offs[:, 1] - src_offs[:, 0]
    elig = [i for i in range(n_tot) if 2048 <= int(lens_f[i]) <= 10240]
    step = max(1, len(elig) // n_docs_pick)
    picked = elig[::step][:n_docs_pick]

    sub_offs_src = src_offs[picked]
    ctok = DU.fit_copy_tokenizer(
        src_toks, sub_offs_src, dec,
        target_vocab=target_vocab, fit_docs=200, seed=42, slice_toks=1024, max_mb=3.0, tc_frac=0.10,
        compress_system_body=True,
    )
    tagger = DU.ToolArgsTokenTagger(ctok, ibd_mask=True)
    eos_id = int(ctok.eos_id)

    tok_chunks = []
    offs = np.zeros((len(picked), 2), dtype=np.int64)
    cur = 0
    for idx_out, orig_i in enumerate(picked):
        s0, s1 = int(src_offs[orig_i, 0]), int(src_offs[orig_i, 1])
        txt = dec.decode_body(src_toks, s0, s1)[0]
        ids = ctok.encode(txt)
        if not ids or ids[-1] != eos_id:
            ids.append(eos_id)
        arr = np.asarray(ids, dtype=np.uint16)
        tok_chunks.append(arr)
        offs[idx_out] = (cur, cur + len(arr))
        cur += len(arr)
    toks = np.concatenate(tok_chunks)
    cats = np.zeros(len(toks), dtype=np.uint8)
    for i in range(len(picked)):
        lo, hi = int(offs[i, 0]), int(offs[i, 1])
        no_eos = toks[lo : hi - 1] if (hi > lo and int(toks[hi - 1]) == eos_id) else toks[lo:hi]
        c = tagger.tag_session_slice(no_eos, 0, len(no_eos))
        cats[lo : lo + len(c)] = c

    res_f, repos_f, inst_f, langs_f, srcs_f = meta_full
    meta = (
        np.asarray([res_f[i] for i in picked], dtype=np.int8),
        [repos_f[i] for i in picked],
        [inst_f[i] for i in picked],
        [langs_f[i] for i in picked],
        [srcs_f[i] for i in picked],
    )
    arg_cs = DU.build_arg_cumsum(cats, block=32)
    print(
        f"[prep] {len(picked)} docs ({len(toks):,} toks, V={ctok.vocab_size}) in {time.perf_counter()-t0:.2f}s "
        f"(meta={meta_dt:.1f}s) | res1={int((meta[0]==1).sum())} res0={int((meta[0]==0).sum())} "
        f"langs={len(set(x for x in meta[3] if x))}",
        flush=True,
    )
    return ctok, tagger, toks, cats, offs, meta, arg_cs


def _worker_entry(job):
    torch.set_num_threads(8)
    name, seed, cfg_ov = job
    return name, seed, run_arm(name, seed, cfg_ov, _PREP_GLOBAL)


def run_arm(name: str, seed: int, cfg_ov: dict, prep):
    t0 = time.perf_counter()
    ctok, tagger, toks, cats, offs, meta, arg_cs = prep
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cpu")
    V = int(ctok.vocab_size)
    bos_id, eos_id = int(ctok.bos_id), int(ctok.eos_id)
    eot_raw = ctok.token_to_id("<|eot_id|>")
    eot_id = int(eot_raw) if eot_raw is not None else -1

    T = 256
    T_eval = 384
    B = 2
    STEPS = 80

    prompt_hashes, sess_hashes, shard_of, _, eff_shards = DU.compute_prompt_hashes_and_shards(
        toks, offs, tagger, n_shards=8, seed=seed
    )
    # Hold out 44 strictly unseen-repo sessions: 8 val_sel, 16 unseen_eval, 20 oos_idtau_fit
    hold_idx = DU.pick_unseen_holdout_docs(
        offs, meta, prompt_hashes, k_holdout=44, seed=seed, seq_len=T, prefer_resolved=False
    )
    assert len(hold_idx) == 44, f"Expected 44 holdout docs, got {len(hold_idx)}"
    rng_h = np.random.default_rng((seed, 7717))
    hold_perm = list(hold_idx)
    rng_h.shuffle(hold_perm)
    val_sel_idx = sorted(hold_perm[:8])
    unseen_idx = sorted(hold_perm[8:24])
    oos_fit_idx = sorted(hold_perm[24:44])
    holdout_set = set(hold_idx)
    hold_repos = set(meta[1][i] for i in holdout_set if meta[1][i])

    one_win = bool(cfg_ov.get("one_win", 1))
    tier_a = float(cfg_ov.get("tier_a_frac", 0.50))
    res0_rel = float(cfg_ov.get("res0_rel", 0.12))
    cool_tier_a = float(cfg_ov.get("cool_tier_a_frac", 0.48))
    cool_res0 = float(cfg_ov.get("cool_res0_rel", 0.10))
    win_mode = str(cfg_ov.get("win_mode", "prop_exact"))
    argdense_k = int(cfg_ov.get("argdense_k", 3))
    cool_k = int(cfg_ov.get("cool_k", 2))
    wsd_decay = float(cfg_ov.get("wsd_decay", 0.78))
    cool_start = float(cfg_ov.get("cool_start", 0.76))
    pema_start = float(cfg_ov.get("pema_start", 0.78))
    swa_period = int(cfg_ov.get("swa_period", 6))
    full_off = int(cfg_ov.get("full_off", 3))
    res_blk = int(cfg_ov.get("res_blk", 3))
    dve_mode = str(cfg_ov.get("dense_ve_mode", "b3"))
    ar_reset = bool(cfg_ov.get("ar_reset", 1))
    id_tau_mode = str(cfg_ov.get("id_tau_mode", "off"))  # "off" | "seen_hier" | "oos_hier"
    rsqrt_mode = str(cfg_ov.get("rsqrt_mode", "unweighted"))  # "raw" | "plan_weighted" | "unweighted"
    ngram_inject = str(cfg_ov.get("ngram_inject", "none"))
    xsa_full = bool(cfg_ov.get("xsa_full", 1))
    mpt = float(cfg_ov.get("mpt", 8.0))
    retag_c7 = bool(cfg_ov.get("retag_c7", 1))
    z_loss = float(cfg_ov.get("z_loss", 0.0))
    drop = float(cfg_ov.get("drop", 0.0))
    use_holo = bool(cfg_ov.get("use_holo_dual", 0))
    emb_sqrtD = bool(cfg_ov.get("emb_sqrtD", 0))
    repo_alpha = float(cfg_ov.get("repo_alpha", 0.25))
    dup_rel = float(cfg_ov.get("dup_rel", 0.35))
    hidden_d = int(cfg_ov.get("hidden", 64))
    inter_d = int(cfg_ov.get("inter", 192))
    layers_n = int(cfg_ov.get("layers", 12))
    heads_n = int(cfg_ov.get("heads", 4))

    p_inc_main, repo_ids_main, _ = DU.compute_selection_plan(
        offs, meta, prompt_hashes, holdout_set, T=T,
        one_win_per_sess=one_win, tier_a_frac=tier_a, repo_alpha=repo_alpha,
        res0_rel=res0_rel, dup_rel=dup_rel, sampler_mode="tmsars", res1_dup_rel=0.90,
    )
    p_inc_cool, repo_ids_cool, _ = DU.compute_selection_plan(
        offs, meta, prompt_hashes, holdout_set, T=T,
        one_win_per_sess=one_win, tier_a_frac=cool_tier_a, repo_alpha=max(repo_alpha, 0.35),
        res0_rel=cool_res0, dup_rel=min(dup_rel, 0.15), sampler_mode="tmsars", res1_dup_rel=0.85,
    )
    train_repos = set(
        meta[1][i] for i in range(len(offs))
        if (i not in holdout_set) and p_inc_main[i] > 0 and meta[1][i]
    )
    assert len(hold_repos & train_repos) == 0, "Holdout repo leak!"

    seen_cands = [
        i for i in range(len(offs))
        if (i not in holdout_set) and int(meta[0][i]) == 1 and p_inc_main[i] >= 0.90
    ]
    if len(seen_cands) < 20:
        seen_cands = [i for i in range(len(offs)) if (i not in holdout_set) and p_inc_main[i] > 0.0]
    rng_fit = np.random.default_rng((seed, 4141))
    rng_fit.shuffle(seen_cands)
    seen_fit_idx = sorted(int(x) for x in seen_cands[:20])

    res_main = DU.GoldenEpochResampler(p_inc_main, repo_ids_main, holdout_set, seed=seed)
    res_cool = DU.GoldenEpochResampler(p_inc_cool, repo_ids_cool, holdout_set, seed=seed + 909)

    use_id_tau = (id_tau_mode != "off")
    mcfg = dict(
        vocab=V, bos_id=bos_id, eos_id=eos_id, eot_id=eot_id,
        hidden=hidden_d, inter=inter_d, layers=layers_n, heads=heads_n, kv_heads=2, head_dim=16,
        sliding_window_size=128, swa_period=swa_period, full_attn_offset=full_off,
        d_rel=8, rel_extent=128, fourier_near=16, fourier_nfreq=8,
        sconv_kernel_size=4, n_layers_per_attn_res_block=res_blk,
        loop_start=min(6, layers_n // 2), loop_end=layers_n, loop_num_passes=1, loop_ckpt_mode="none",
        use_smear=True, sublayer_scale=True, attn_scale_init=2.0, mlp_scale_init=0.5,
        mlp_down_radius_scale=(1.0 if use_holo else 0.408248290463863),
        head_bias_mode="fixed_lse0", use_xsa_full=xsa_full,
        ngram_inject=ngram_inject, ngram_rows=1024, ngram_dim=16, ngram_heads=2, ngram_drop=0.10,
        indep_head=True, emb_sqrtD=emb_sqrtD, dense_ve_mode=dve_mode,
        ar_reset_boundary=ar_reset, use_holo_dual=use_holo, use_pack_gemm=True,
        use_id_inv_tau=use_id_tau, id_inv_tau_mode="post_logit",
        seq_len=T_eval,
    )
    model = M.Inkling2Mini(mcfg, init_weights=True, seed=seed).to(device)
    owners_np, is_owner_np = DU.build_surface_owner_luts(ctok, tagger.canon_lut)
    owners_t = torch.from_numpy(owners_np).long()
    is_owner_t = torch.from_numpy(is_owner_np).bool()
    model.set_surface_owners(owners_t, owners_t)
    if model.hydra_ngram is not None and model.hydra_ngram.canon_lut is not None:
        model.set_ngram_canon_lut_(torch.from_numpy(owners_np[1].astype(np.int32)))

    # Head bias: raw alpha=0.5 vs plan-weighted RepoSqrt vs unweighted non-val RepoSqrt
    use_rsqrt = (rsqrt_mode in ("plan_weighted", "unweighted"))
    counts_args = np.zeros(V, dtype=np.float64) if use_rsqrt else np.full(V, 0.5, dtype=np.float64)
    n_rep = int(repo_ids_main.max()) + 1 if len(repo_ids_main) else 1
    if rsqrt_mode == "unweighted":
        valid_m = np.array([i not in holdout_set for i in range(len(offs))], dtype=bool)
    else:
        valid_m = np.array([(i not in holdout_set) and (p_inc_main[i] > 0.0) for i in range(len(offs))], dtype=bool)
    repo_cnt = np.bincount(repo_ids_main[valid_m], minlength=n_rep) if np.any(valid_m) else np.ones(n_rep, dtype=np.int64)
    for i_d in range(len(offs)):
        if not valid_m[i_d]:
            continue
        lo_i, hi_i = int(offs[i_d, 0]), int(offs[i_d, 1])
        t_sl = toks[lo_i + 1 : hi_i]
        c_sl = cats[lo_i + 1 : hi_i]
        m = (c_sl == 6) | (c_sl == 7)
        if np.any(m):
            tv = t_sl[m]
            if rsqrt_mode == "unweighted":
                w_d = 1.0 / math.sqrt(max(1.0, float(repo_cnt[int(repo_ids_main[i_d])])))
                counts_args += w_d * np.bincount(tv, minlength=V)
            elif rsqrt_mode == "plan_weighted":
                w_d = float(p_inc_main[i_d]) / math.sqrt(max(1.0, float(repo_cnt[int(repo_cnt_idx := int(repo_ids_main[i_d]))])))
                counts_args += w_d * np.bincount(tv, minlength=V)
            else:
                counts_args += np.bincount(tv, minlength=V)
    if use_rsqrt:
        q_arg = counts_args / max(1e-12, float(counts_args.sum()))
        probs = (mpt * q_arg + (1.0 / float(V))) / (mpt + 1.0)
        probs /= probs.sum()
    else:
        probs = counts_args / counts_args.sum()
    model.set_head_bias_(torch.from_numpy(np.log(probs).astype(np.float32)))

    opt = OZ.ShardedInklingMuonH(
        model, rank=0, world=1, momentum=0.95, beta1=0.90, beta2=0.98, muon_beta2=0.95,
        horizon_b2=True, eps=1e-20, max_grad_norm=1.0, mom_warm_steps=12,
        emb_wd=0.02, hydra_wd=0.06, cooldown_b2=0.992, cooldown_muon_b2=0.985, head_row_eq=0.15,
    )
    opt.set_surface_owner_masks(is_owner_t, is_owner_t)
    opt.sync_fp32_to_model()

    peak_lr = 0.02 * math.sqrt(512.0 / float(hidden_d))
    ce_ws = CK.DenseBF16CEWorkspace(chunk=2048, vocab=V, hidden=hidden_d, device=device, world=1, alloc_wgrad=True)
    head_works = []
    args_stats_out = torch.zeros(2, dtype=torch.float32, device=device)
    layer_wins = [int(blk.window) if blk.is_sliding else -1 for blk in model.layers]
    canon_lut_l = tagger.canon_lut if retag_c7 else None
    ep_cache_m, ep_cache_c = {}, {}

    def pack_m(T_r, ep):
        return DU.pack_epoch_sharded_bins(
            offs, T_r, shard_of, eff_shards, res_main, sess_hashes,
            one_win_per_sess=one_win, ctx_warmup=32, epoch=ep, layer_windows=layer_wins,
            window_jitter=True, arg_cs=arg_cs, arg_cs_block=32,
            argdense_k=argdense_k, win_sample_mode=win_mode, win_prop_alpha=0.15,
        )

    def pack_c(T_r, ep):
        return DU.pack_epoch_sharded_bins(
            offs, T_r, shard_of, eff_shards, res_cool, sess_hashes,
            one_win_per_sess=one_win, ctx_warmup=32, epoch=ep, layer_windows=layer_wins,
            window_jitter=False, arg_cs=arg_cs, arg_cs_block=32,
            argdense_k=cool_k, win_sample_mode=win_mode, win_prop_alpha=0.15,
        )

    loader = DU.StageLoader(
        toks, cats, T, B, 0, 1, data_seed=seed, bos_id=bos_id, eos_id=eos_id,
        work_match_block=16, epoch_cache=ep_cache_m, pack_fn=pack_m,
        start_ep=0, start_frac=0.0, autostart=True, canon_lut=canon_lut_l,
    )
    in_cool = False
    w_lut = torch.tensor([0.11, 0.04, 0.28, 0.20, 0.28, 0.36, 1.24, 0.96, 0.42, 0.02], dtype=torch.float32)

    model.train()
    for step in range(1, STEPS + 1):
        tf = (step - 0.5) / float(STEPS)
        if (not in_cool) and tf >= cool_start:
            loader.stop()
            in_cool = True
            loader = DU.StageLoader(
                toks, cats, T, B, 0, 1, data_seed=seed + 9000, bos_id=bos_id, eos_id=eos_id,
                work_match_block=16, epoch_cache=ep_cache_c, pack_fn=pack_c,
                start_ep=0, start_frac=0.0, autostart=True, canon_lut=canon_lut_l,
            )
        lr_cur, af_cur, mom_cd, b2_cd = DU.clock_wsd_schedule(
            step=step, t_frac=tf, peak_lr=peak_lr, warmup_steps=4, wsd_decay=wsd_decay,
            min_lr_frac=0.015, anneal_start=0.68, anneal_min=0.25, mom_cooldown=True,
        )
        ids_b, cu_b, mx_b, _, _, tgt_b, cat_b, val_b, _, _ = loader.next(device)
        opt.zero_grads()
        head_works.clear()
        h = model.hidden(
            ids_b, cu_b, mx_b,
            neftune_eta=(0.03 if tf < 0.65 else 0.0),
            emb_drop_p=(drop if tf < 0.65 else 0.0),
        )
        h_ce = F.dropout(h, p=drop, training=True) if (drop > 0.0 and tf < 0.65) else h
        vf = val_b.to(torch.float32)
        w_tok = w_lut.index_select(0, cat_b.long()) * vf
        a_mask = ((cat_b == 6) | (cat_b == 7)).to(torch.float32) * vf
        w_sum = w_tok.sum()
        bias_t = model.head_bias.detach().to(opt.head_act.dtype).contiguous()
        loss = CK.FusedDenseBF16CE.apply(
            h_ce, opt.head_act, tgt_b, w_tok, a_mask,
            w_sum, None, 1.0,
            ce_ws, opt.g_head_sh, head_works, args_stats_out,
            None, 0.0, True, (z_loss if tf < 0.65 else 0.0), None, owners_t,
            1.0, False, True,
            bias_t, opt.head_bias_grad_buf,
        )
        loss.backward()
        opt.step(
            lr=lr_cur, adam_lr=lr_cur * 0.40,
            gW_full_or_pad=ce_ws.gW_fp32_pad,
            head_works_list=head_works,
            mom_cd_frac=mom_cd, batch_mult=1.0, b2_cd_frac=b2_cd,
        )
        if tf >= 0.80:
            opt.update_swa("wide")
        if tf >= 0.90:
            opt.update_swa("tight")
        if tf >= pema_start:
            opt.update_pema(tf, gamma=6.94, bank="pema", t_origin=pema_start)
            opt.update_pema(tf, gamma=3.50, bank="pema2", t_origin=pema_start)
    loader.stop()

    pb_lens = torch.tensor(ctok.pb_lens[:V], dtype=torch.int32, device=device)
    val_sel_docs = _cap_doc_slices(TR.build_eval_doc_slices(toks, cats, offs, val_sel_idx), 640)
    unseen_docs = _cap_doc_slices(TR.build_eval_doc_slices(toks, cats, offs, unseen_idx), 960)
    fit_idx = seen_fit_idx if id_tau_mode == "seen_hier" else oos_fit_idx
    fit_docs = _cap_doc_slices(TR.build_eval_doc_slices(toks, cats, offs, fit_idx), 640)

    opt.sync_fp32_to_model()
    cands = [("final", None)]
    for bk in ("pema", "pema2", "tight", "wide"):
        if opt.swa_count(bk) >= 2:
            cands.append((bk, bk))
    best_s = float("inf")
    best_bk = None
    for cname, cbk in cands:
        if cbk is None:
            opt.restore_final_to_model()
        else:
            opt.sync_swa_to_model(bank=cbk, sphere_reproject=True)
        r_sel = TR.eval_static_docs_bpb(model, val_sel_docs, pb_lens, T_eval, eos_id, device, 0, 1, False)
        if r_sel["args_bpb"] < best_s:
            best_s, best_bk = r_sel["args_bpb"], cbk
    if best_bk is None:
        opt.restore_final_to_model()
    else:
        opt.sync_swa_to_model(bank=best_bk, sphere_reproject=True)

    model.fold_surface_weights_()

    best_tau, _, _, _ = TR.calibrate_static_temp_val_sel(
        model, val_sel_docs, pb_lens, T_eval, eos_id, device, 0, 1, False
    )
    id_tau_tag = f"tau={best_tau:.2f}"
    id_tau_sel = False
    if use_id_tau:
        id_tau_sel, s_best, info_id = TR.fit_and_select_post_id_inv_tau(
            model, fit_docs, val_sel_docs, pb_lens, T_eval, eos_id, best_tau, device, 0, 1, False,
            m0_grid=(24.0, 48.0, 96.0, 192.0), len_m0_grid=(32.0, 64.0, 128.0),
            n_newton=8, max_fit_toks_per_rank=8192,
        )
        if id_tau_sel and s_best is not None:
            model.set_id_inv_tau_(s_best)
            id_tau_tag = f"idtau({info_id['selected_cand']})"
    if (not id_tau_sel) and abs(best_tau - 1.0) > 1e-6:
        with torch.no_grad():
            model.lm_head.weight.mul_(1.0 / best_tau)
            if model.head_bias is not None:
                model.head_bias.mul_(1.0 / best_tau)

    res = TR.eval_static_docs_bpb(model, unseen_docs, pb_lens, T_eval, eos_id, device, 0, 1, False)
    dt = time.perf_counter() - t0
    print(
        f"  [{name:22s} s={seed:3d}] unseen_args_bpb={res['args_bpb']:.5f} "
        f"(synth={res['synth_bpb']:.4f} copy={res['copy_bpb']:.4f}) pick={best_bk or 'final'} {id_tau_tag} ({dt:.1f}s)",
        flush=True,
    )
    return res["args_bpb"]


def main():
    global _PREP_GLOBAL
    _PREP_GLOBAL = prepare_slice()
    arms = [
        (
            "A0_exp11_ctrl",
            dict(
                one_win=0, tier_a_frac=0.94, res0_rel=0.80, cool_tier_a_frac=0.58, cool_res0_rel=0.25,
                win_mode="uniform", argdense_k=1, cool_k=1, wsd_decay=0.78, cool_start=0.78, pema_start=0.78,
                swa_period=6, full_off=5, res_blk=6, dense_ve_mode="b3", ar_reset=1, id_tau_mode="off",
                rsqrt_mode="raw", ngram_inject="none", xsa_full=1, mpt=8.0, retag_c7=0, z_loss=2e-5, drop=0.03,
            ),
        ),
        (
            "A1_data_prop_bound",
            dict(
                one_win=1, tier_a_frac=0.50, res0_rel=0.12, cool_tier_a_frac=0.48, cool_res0_rel=0.10,
                win_mode="prop_exact", argdense_k=3, cool_k=2, wsd_decay=0.78, cool_start=0.76, pema_start=0.78,
                swa_period=6, full_off=3, res_blk=3, dense_ve_mode="b3", ar_reset=1, id_tau_mode="off",
                rsqrt_mode="raw", ngram_inject="none", xsa_full=1, mpt=8.0, retag_c7=1, z_loss=0.0, drop=0.0,
            ),
        ),
        (
            "A2_ar0_only",
            dict(
                one_win=1, tier_a_frac=0.50, res0_rel=0.12, cool_tier_a_frac=0.48, cool_res0_rel=0.10,
                win_mode="prop_exact", argdense_k=3, cool_k=2, wsd_decay=0.78, cool_start=0.76, pema_start=0.78,
                swa_period=6, full_off=3, res_blk=3, dense_ve_mode="b3", ar_reset=0, id_tau_mode="off",
                rsqrt_mode="raw", ngram_inject="none", xsa_full=1, mpt=8.0, retag_c7=1, z_loss=0.0, drop=0.0,
            ),
        ),
        (
            "A3_wsd22_only",
            dict(
                one_win=1, tier_a_frac=0.50, res0_rel=0.12, cool_tier_a_frac=0.48, cool_res0_rel=0.10,
                win_mode="prop_exact", argdense_k=3, cool_k=2, wsd_decay=0.22, cool_start=0.76, pema_start=0.78,
                swa_period=6, full_off=3, res_blk=3, dense_ve_mode="b3", ar_reset=1, id_tau_mode="off",
                rsqrt_mode="raw", ngram_inject="none", xsa_full=1, mpt=8.0, retag_c7=1, z_loss=0.0, drop=0.0,
            ),
        ),
        (
            "A4a_planw_rsqrt",
            dict(
                one_win=1, tier_a_frac=0.50, res0_rel=0.12, cool_tier_a_frac=0.48, cool_res0_rel=0.10,
                win_mode="prop_exact", argdense_k=3, cool_k=2, wsd_decay=0.78, cool_start=0.76, pema_start=0.78,
                swa_period=6, full_off=3, res_blk=3, dense_ve_mode="b3", ar_reset=1, id_tau_mode="off",
                rsqrt_mode="plan_weighted", ngram_inject="none", xsa_full=1, mpt=8.0, retag_c7=1, z_loss=0.0, drop=0.0,
            ),
        ),
        (
            "A4b_unw_rsqrt",
            dict(
                one_win=1, tier_a_frac=0.50, res0_rel=0.12, cool_tier_a_frac=0.48, cool_res0_rel=0.10,
                win_mode="prop_exact", argdense_k=3, cool_k=2, wsd_decay=0.78, cool_start=0.76, pema_start=0.78,
                swa_period=6, full_off=3, res_blk=3, dense_ve_mode="b3", ar_reset=1, id_tau_mode="off",
                rsqrt_mode="unweighted", ngram_inject="none", xsa_full=1, mpt=8.0, retag_c7=1, z_loss=0.0, drop=0.0,
            ),
        ),
        (
            "A5_dve_b3_9",
            dict(
                one_win=1, tier_a_frac=0.50, res0_rel=0.12, cool_tier_a_frac=0.48, cool_res0_rel=0.10,
                win_mode="prop_exact", argdense_k=3, cool_k=2, wsd_decay=0.78, cool_start=0.76, pema_start=0.78,
                swa_period=6, full_off=3, res_blk=3, dense_ve_mode="b3_9", ar_reset=1, id_tau_mode="off",
                rsqrt_mode="unweighted", ngram_inject="none", xsa_full=1, mpt=8.0, retag_c7=1, z_loss=0.0, drop=0.0,
            ),
        ),
        (
            "A6_idtau_seenfit",
            dict(
                one_win=1, tier_a_frac=0.50, res0_rel=0.12, cool_tier_a_frac=0.48, cool_res0_rel=0.10,
                win_mode="prop_exact", argdense_k=3, cool_k=2, wsd_decay=0.78, cool_start=0.76, pema_start=0.78,
                swa_period=6, full_off=3, res_blk=3, dense_ve_mode="b3", ar_reset=1, id_tau_mode="seen_hier",
                rsqrt_mode="unweighted", ngram_inject="none", xsa_full=1, mpt=8.0, retag_c7=1, z_loss=0.0, drop=0.0,
            ),
        ),
        (
            "A7_idtau_oosfit",
            dict(
                one_win=1, tier_a_frac=0.50, res0_rel=0.12, cool_tier_a_frac=0.48, cool_res0_rel=0.10,
                win_mode="prop_exact", argdense_k=3, cool_k=2, wsd_decay=0.78, cool_start=0.76, pema_start=0.78,
                swa_period=6, full_off=3, res_blk=3, dense_ve_mode="b3", ar_reset=1, id_tau_mode="oos_hier",
                rsqrt_mode="unweighted", ngram_inject="none", xsa_full=1, mpt=8.0, retag_c7=1, z_loss=0.0, drop=0.0,
            ),
        ),
        (
            "A8_hydra_src0",
            dict(
                one_win=1, tier_a_frac=0.50, res0_rel=0.12, cool_tier_a_frac=0.48, cool_res0_rel=0.10,
                win_mode="prop_exact", argdense_k=3, cool_k=2, wsd_decay=0.78, cool_start=0.76, pema_start=0.78,
                swa_period=6, full_off=3, res_blk=3, dense_ve_mode="b3", ar_reset=1, id_tau_mode="off",
                rsqrt_mode="unweighted", ngram_inject="source", xsa_full=1, mpt=8.0, retag_c7=1, z_loss=0.0, drop=0.0,
            ),
        ),
        (
            "A9_no_xsa_full",
            dict(
                one_win=1, tier_a_frac=0.50, res0_rel=0.12, cool_tier_a_frac=0.48, cool_res0_rel=0.10,
                win_mode="prop_exact", argdense_k=3, cool_k=2, wsd_decay=0.78, cool_start=0.76, pema_start=0.78,
                swa_period=6, full_off=3, res_blk=3, dense_ve_mode="b3", ar_reset=1, id_tau_mode="off",
                rsqrt_mode="unweighted", ngram_inject="none", xsa_full=0, mpt=8.0, retag_c7=1, z_loss=0.0, drop=0.0,
            ),
        ),
        (
            "A10_super_merge",
            dict(
                one_win=1, tier_a_frac=0.50, res0_rel=0.12, cool_tier_a_frac=0.48, cool_res0_rel=0.10,
                win_mode="prop_exact", argdense_k=3, cool_k=2, wsd_decay=0.78, cool_start=0.76, pema_start=0.78,
                swa_period=6, full_off=3, res_blk=3, dense_ve_mode="b3_9", ar_reset=1, id_tau_mode="off",
                rsqrt_mode="unweighted", ngram_inject="source", xsa_full=1, mpt=8.0, retag_c7=1, z_loss=0.0, drop=0.0,
            ),
        ),
        (
            "W0_w12_sr06_data",
            dict(
                hidden=96, inter=288, layers=8, heads=6, use_holo_dual=1, emb_sqrtD=1,
                one_win=1, tier_a_frac=0.80, repo_alpha=0.50, res0_rel=0.18, dup_rel=0.22,
                cool_tier_a_frac=0.80, cool_res0_rel=0.18,
                win_mode="uniform", argdense_k=1, cool_k=1, wsd_decay=0.78, cool_start=0.76, pema_start=0.78,
                swa_period=4, full_off=1, res_blk=2, dense_ve_mode="none", ar_reset=0, id_tau_mode="off",
                rsqrt_mode="raw", ngram_inject="none", xsa_full=0, mpt=8.0, retag_c7=0, z_loss=0.0, drop=0.03,
            ),
        ),
        (
            "W1_w12_gb_data_rsqrt",
            dict(
                hidden=96, inter=288, layers=8, heads=6, use_holo_dual=1, emb_sqrtD=1,
                one_win=1, tier_a_frac=0.50, repo_alpha=0.25, res0_rel=0.12, dup_rel=0.35,
                cool_tier_a_frac=0.48, cool_res0_rel=0.10,
                win_mode="prop_exact", argdense_k=3, cool_k=2, wsd_decay=0.78, cool_start=0.76, pema_start=0.78,
                swa_period=4, full_off=1, res_blk=2, dense_ve_mode="none", ar_reset=0, id_tau_mode="off",
                rsqrt_mode="unweighted", ngram_inject="none", xsa_full=0, mpt=8.0, retag_c7=1, z_loss=0.0, drop=0.0,
            ),
        ),
        (
            "W2_w12_gb_hydra",
            dict(
                hidden=96, inter=288, layers=8, heads=6, use_holo_dual=1, emb_sqrtD=1,
                one_win=1, tier_a_frac=0.50, repo_alpha=0.25, res0_rel=0.12, dup_rel=0.35,
                cool_tier_a_frac=0.48, cool_res0_rel=0.10,
                win_mode="prop_exact", argdense_k=3, cool_k=2, wsd_decay=0.78, cool_start=0.76, pema_start=0.78,
                swa_period=4, full_off=1, res_blk=2, dense_ve_mode="none", ar_reset=0, id_tau_mode="off",
                rsqrt_mode="unweighted", ngram_inject="source", xsa_full=0, mpt=8.0, retag_c7=1, z_loss=0.0, drop=0.0,
            ),
        ),
        (
            "W3_w12_gb_hydra_dve",
            dict(
                hidden=96, inter=288, layers=8, heads=6, use_holo_dual=1, emb_sqrtD=1,
                one_win=1, tier_a_frac=0.50, repo_alpha=0.25, res0_rel=0.12, dup_rel=0.35,
                cool_tier_a_frac=0.48, cool_res0_rel=0.10,
                win_mode="prop_exact", argdense_k=3, cool_k=2, wsd_decay=0.78, cool_start=0.76, pema_start=0.78,
                swa_period=4, full_off=1, res_blk=2, dense_ve_mode="b3_9", ar_reset=0, id_tau_mode="off",
                rsqrt_mode="unweighted", ngram_inject="source", xsa_full=0, mpt=8.0, retag_c7=1, z_loss=0.0, drop=0.0,
            ),
        ),
    ]
    seeds = [42, 137]
    scores = {a: {} for a, _ in arms}
    scores["A0_exp11_ctrl"][42] = 1.57615
    scores["A0_exp11_ctrl"][137] = 1.63670
    scores["A1_data_prop_bound"][42] = 1.42348
    scores["A1_data_prop_bound"][137] = 1.50032
    scores["A2_ar0_only"][42] = 1.38065
    scores["A3_wsd22_only"][42] = 1.55586
    scores["A4a_planw_rsqrt"][42] = 1.39596
    scores["A4a_planw_rsqrt"][137] = 1.47455
    scores["A4b_unw_rsqrt"][42] = 1.39592
    scores["A5_dve_b3_9"][42] = 1.37261
    scores["A5_dve_b3_9"][137] = 1.45754
    scores["A8_hydra_src0"][42] = 1.27419
    scores["A8_hydra_src0"][137] = 1.41812
    scores["A10_super_merge"][42] = 1.30937
    scores["A10_super_merge"][137] = 1.38624
    scores["W3_w12_gb_hydra_dve"][137] = 1.34410
    arm_map = dict(arms)
    jobs = [
        ("W0_w12_sr06_data", 42, arm_map["W0_w12_sr06_data"]),
        ("W0_w12_sr06_data", 137, arm_map["W0_w12_sr06_data"]),
        ("W1_w12_gb_data_rsqrt", 42, arm_map["W1_w12_gb_data_rsqrt"]),
        ("W1_w12_gb_data_rsqrt", 137, arm_map["W1_w12_gb_data_rsqrt"]),
        ("W2_w12_gb_hydra", 42, arm_map["W2_w12_gb_hydra"]),
        ("W2_w12_gb_hydra", 137, arm_map["W2_w12_gb_hydra"]),
        ("W3_w12_gb_hydra_dve", 42, arm_map["W3_w12_gb_hydra_dve"]),
    ]

    ctx = mp.get_context("fork")
    t_all = time.perf_counter()
    with ProcessPoolExecutor(max_workers=7, mp_context=ctx) as ex:
        futs = [ex.submit(_worker_entry, j) for j in jobs]
        for f in as_completed(futs):
            aname, s, val = f.result()
            scores[aname][s] = val

    print(f"\n================ PAIRED SUMMARY ({time.perf_counter()-t_all:.1f}s) ================")
    for aname, _ in arms:
        if not scores[aname]:
            continue
        common_s = [s for s in seeds if s in scores[aname]]
        vals = [scores[aname][s] for s in common_s]
        base_v = [scores["A0_exp11_ctrl"][s] for s in common_s]
        m = float(np.mean(vals))
        d = float(np.mean(vals) - np.mean(base_v))
        wins = sum(1 for v, b in zip(vals, base_v) if v < b)
        s_str = " ".join(f"s{s}={scores[aname][s]:.5f}" for s in common_s)
        print(
            f"{aname:22s} | {s_str:28s} | mean={m:.5f} | delta_vs_A0={d:+.5f} ({wins}/{len(common_s)})",
            flush=True,
        )

    pairs = [
        ("A1_data_prop_bound", "A0_exp11_ctrl", "UST-v2 + PropExact(a=0.15) + BoundaryRes3 + drop/z=0"),
        ("A2_ar0_only", "A1_data_prop_bound", "ar_reset_boundary 1 -> 0 (80-st CPU; HURTS +0.011 on 6k-st H100!)"),
        ("A3_wsd22_only", "A1_data_prop_bound", "wsd_decay 0.78 -> 0.22 (at ar_reset=1)"),
        ("A4a_planw_rsqrt", "A1_data_prop_bound", "RepoSqrt head bias (plan-weighted)"),
        ("A4b_unw_rsqrt", "A4a_planw_rsqrt", "Unweighted non-val RepoSqrt vs plan-weighted"),
        ("A4b_unw_rsqrt", "A1_data_prop_bound", "Unweighted non-val RepoSqrt vs raw alpha=0.5"),
        ("A5_dve_b3_9", "A4b_unw_rsqrt", "dense_ve_mode b3 -> b3_9"),
        ("A8_hydra_src0", "A4b_unw_rsqrt", "HydraNgram source-only inject vs none"),
        ("A10_super_merge", "A1_data_prop_bound", "Super-Merge (RepoSqrt + DenseVE-b3_9 + HydraSrc0) vs A1"),
        ("A10_super_merge", "A0_exp11_ctrl", "Super-Merge vs exp11 control"),
        ("W1_w12_gb_data_rsqrt", "W0_w12_sr06_data", "Wide12+Holo+NoReset: Group B Data-v2.6 + RepoSqrt vs sr-06 data"),
        ("W2_w12_gb_hydra", "W1_w12_gb_data_rsqrt", "Wide12+Holo+NoReset: + HydraSrc0 ([nbr_holo, nbr_hydra])"),
        ("W3_w12_gb_hydra_dve", "W2_w12_gb_hydra", "Wide12+Holo+NoReset: + DenseVE-b3_9"),
        ("W2_w12_gb_hydra", "W0_w12_sr06_data", "Wide12+Holo+NoReset: Group B Data-v2.6 + RepoSqrt + HydraSrc0 vs sr-06"),
        ("W3_w12_gb_hydra_dve", "W0_w12_sr06_data", "Wide12+Holo+NoReset: Full Stack vs sr-06"),
    ]
    print("\n================ 1-FACTOR PAIRWISE DELTAS ================")
    for cand, ref, label in pairs:
        common_s = [s for s in seeds if s in scores[cand] and s in scores[ref]]
        if not common_s:
            continue
        vc = [scores[cand][s] for s in common_s]
        vr = [scores[ref][s] for s in common_s]
        dm = float(np.mean(vc) - np.mean(vr))
        wins = sum(1 for a, b in zip(vc, vr) if a < b)
        d_str = " ".join(f"d{s}={scores[cand][s]-scores[ref][s]:+.5f}" for s in common_s)
        print(
            f"{cand:18s} vs {ref:18s} | {d_str:24s} | mean_d={dm:+.5f} ({wins}/{len(common_s)}) | {label}",
            flush=True,
        )


if __name__ == "__main__":
    main()
