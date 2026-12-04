#!/usr/bin/env python3
"""
Paired 3-seed 9-source NATURAL-PROPORTION unseen-repo CRN testing:
  1. `K2_no_conj`      : `K2` (`has_conj_vocab=False`, `#35bc73f`)
  2. `F1_Forge_only`   : Context-Budget-Neutral `MiniMax Forge` Rare-Identifier Context Reweighting (`#905307c`)
  3. `F2_DSKG_Forge`   : `D-SKG` (`#f4abdfa`) + `Forge` (`#905307c`) 2x2 synergy / LOO check
  4. `F3_K1_DSKG_Forge`: `K1` (`use_mtp=False`, `#10a8130`) + `D-SKG` + `Forge` 3-way stack
against pre-measured exact `C0_v1_ctrl`, `A1_K1_no_mtp`, `A2_DSKG_only`, and `A3_K1_plus_DSKG` on identical seeds `0, 1, 2`.
Zero `/data/dev` reads; zero hardcoded repo/tool/key/subset strings inside mechanisms.
"""
import gzip
import json
import math
import os
import re
import sys
import time

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/opt/start/mainline/v1_130m")
import cuda_kernels as CK
import data_prep as DP
import lexical as LEX
import model as M
import optim_zero1 as OZ
import train as TR

from crn_v2_s9b_k1_skg_remaining import (
    _IDENT_BYTE_RE,
    _encode_gz_subset,
    discover_target_schema,
    measure_gz_target_key_rate,
    tag_skg,
)


def main():
    torch.set_num_threads(4)
    T = 256
    B = 2
    N_loc = B * T
    mtp_cap_micro = max(8, int(round(N_loc * (1536.0 / 65536.0))))
    device = torch.device("cpu")

    offs = np.load("/data/train/offsets.npy")
    src_toks = np.memmap("/data/train/tokens.bin", dtype=np.uint32, mode="r", shape=(int(offs[-1, 1]),))
    src_dec = DP.SourceDecoder("/data/tokenizer/tokenizer.json")
    valid_tools_b, valid_keys_b, valid_keys_s = discover_target_schema(src_toks, offs, src_dec, sample_sessions=512)

    ctok = DP.fit_copy_tokenizer(
        src_toks, offs, src_dec,
        target_vocab=4096, fit_docs=100, seed=0, slice_toks=1024, max_mb=3.5, tc_frac=0.10, extra_gz_paths=[],
    )
    tagger = DP.ToolArgsTokenTagger(ctok)
    bos_id, eos_id = int(ctok.bos_id), int(ctok.eos_id)
    eot_id = int(ctok.token_to_id("<|eot_id|>"))
    phi_arr, _, canon_lut, _ = M.build_transducer_conjugate_tables(ctok, ctok.vocab_size)
    has_conj_vocab = bool(np.sum(phi_arr >= 0) > 0)
    phi_lut_cpu = torch.from_numpy(phi_arr).to(dtype=torch.long)

    prim_train_toks = []
    prim_tok_cnt = 0
    val_toks, val_cats = [], []
    seen_tr_repos, seen_va_repos = set(), set()

    with gzip.open("/data/train/sessions.jsonl.gz", "rb") as f:
        for idx, ln in enumerate(f):
            if prim_tok_cnt >= 3500 and len(val_toks) >= 42:
                break
            if idx >= 1800:
                break
            rec = json.loads(ln)
            rk = rec.get("repo_key") or rec.get("repo") or f"unk_{idx}"
            res = rec.get("resolved", 1)
            lo, hi = int(offs[idx, 0]), int(offs[idx, 1])
            hi_cap = min(hi, lo + 2400)
            body, _, _ = src_dec.decode_body(src_toks, lo, hi_cap)
            ids = ctok.encode_to_numpy(body)
            eots = np.flatnonzero(ids == eot_id)
            if len(eots) < 2:
                continue
            ids = ids[: int(eots[-1]) + 1]
            arr = np.empty(len(ids) + 2, dtype=np.uint16)
            arr[0] = bos_id
            arr[1:-1] = ids
            arr[-1] = eos_id
            cats = tagger.tag_session_slice(arr[:-1].astype(np.int64), 0, len(arr))
            if not np.any((cats == 6) | (cats == 7)):
                continue

            is_val_cand = (res == 1) and (sum(ord(c) for c in str(rk)) % 5 == 0)
            if is_val_cand and rk not in seen_tr_repos and len(val_toks) < 42:
                seen_va_repos.add(rk)
                val_toks.append(arr)
                val_cats.append(cats)
            elif not is_val_cand and rk not in seen_va_repos and prim_tok_cnt < 3500:
                seen_tr_repos.add(rk)
                prim_train_toks.append(arr)
                prim_tok_cnt += len(arr)

    print(f"[split] prim_tok_cnt={prim_tok_cnt:,} | val_docs={len(val_toks)} | val_repos={len(seen_va_repos)}", flush=True)
    assert len(val_toks) == 42 and len(seen_va_repos) == 30 and len(seen_tr_repos & seen_va_repos) == 0

    subset_specs = [
        ("b2", "/data/train/extra/b2/sessions.jsonl.gz", 15000, seen_va_repos),
        ("c4", "/data/train/extra/c4/sessions.jsonl.gz", 12000, seen_va_repos),
        ("c8", "/data/train/extra/c8/sessions.jsonl.gz", 12000, seen_va_repos),
        ("c1", "/data/train/extra/c1/sessions.jsonl.gz", 7000, seen_va_repos),
        ("c2", "/data/train/extra/c2/sessions.jsonl.gz", 5000, seen_va_repos),
        ("c6", "/data/train/extra/c6/sessions.jsonl.gz", 5000, seen_va_repos),
        ("d1", "/data/train/extra/d1/sessions.jsonl.gz", 2200, None),
        ("d2", "/data/train/extra/d2/sessions.jsonl.gz", 1600, None),
    ]
    tr_toks = list(prim_train_toks)
    doc_is_swe = [True] * len(prim_train_toks)
    for sname, gz_p, t_toks, brep in subset_specs:
        k_rate = measure_gz_target_key_rate(gz_p, valid_keys_s, sample_lines=48)
        is_swe = bool(k_rate >= 0.15)
        docs = _encode_gz_subset(gz_p, ctok, bos_id, eos_id, eot_id, t_toks, ban_repos=brep)
        tr_toks.extend(docs)
        doc_is_swe.extend([is_swe] * len(docs))

    flat_tok = np.concatenate(tr_toks)
    lens_base = np.array([len(x) for x in tr_toks], dtype=np.int64)
    starts_base = np.concatenate([[0], np.cumsum(lens_base[:-1], dtype=np.int64)])
    srcs_base = np.zeros(len(tr_toks), dtype=np.int16)

    fc_ctrl = np.concatenate([
        tag_skg(tagger, arr[:-1].astype(np.int64), 0, len(arr), is_swe, False, False, valid_tools_b, valid_keys_b, 3, 3, "none")
        for arr, is_swe in zip(tr_toks, doc_is_swe)
    ])
    fc_skg = np.concatenate([
        tag_skg(tagger, arr[:-1].astype(np.int64), 0, len(arr), is_swe, True, True, valid_tools_b, valid_keys_b, 3, 3, "fkey_nonstr")
        for arr, is_swe in zip(tr_toks, doc_is_swe)
    ])
    assert len(fc_ctrl) == 67795 and len(fc_skg) == 67795

    surf_specials = (
        *ctok.special_tokens.values(),
        *getattr(ctok, "system_bodies", {}).values(),
        bos_id,
        eos_id,
    )
    specials_set = set(int(s) for s in surf_specials)
    srows = LEX.surface_rows(ctok.pb[: ctok.vocab_size], canon_lut[: ctok.vocab_size], specials=surf_specials).to(dtype=torch.long)

    tok_cnt = np.bincount(flat_tok.astype(np.int64), minlength=ctok.vocab_size)
    has_ident = np.zeros(ctok.vocab_size, dtype=bool)
    for vid in range(ctok.vocab_size):
        if vid in specials_set:
            continue
        raw = ctok.pb[vid] if vid < len(ctok.pb) else b""
        if raw and _IDENT_BYTE_RE.search(raw):
            has_ident[vid] = True
    seen_ident_cnts = tok_cnt[has_ident & (tok_cnt > 0)]
    med_ident_cnt = float(np.median(seen_ident_cnts)) if len(seen_ident_cnts) > 0 else 0.0
    rare_ident_mask = torch.from_numpy(has_ident & (tok_cnt <= med_ident_cnt))

    D = 128
    mcfg = dict(
        M.CONFIG,
        vocab=int(ctok.vocab_size),
        bos_id=bos_id,
        eos_id=eos_id,
        eot_id=eot_id,
        layers=4,
        hidden=D,
        inter=160,
        heads=4,
        kv_heads=2,
        head_dim=32,
        qk_l2_clip_threshold=float(M.CONFIG.get("qk_l2_clip_threshold", 8.0)),
        seq_len=T,
        sliding_window_size=64,
        d_rel=16,
        rel_extent=64,
        sconv_kernel_size=4,
        loop_start=2,
        loop_end=4,
        loop_num_passes=1,
        n_layers_per_attn_res_block=2,
        checkpoint_loop=False,
        full_attn_every=4,
        full_attn_offset=2,
        use_split_band=True,
        use_smear=True,
        indep_head=True,
        sublayer_scale=True,
        attn_out_scale_init=2.0,
        mlp_out_scale_init=0.5,
        emb_drop=0.0,
    )

    @torch.no_grad()
    def eval_folded_sd(folded_sd: dict) -> tuple[float, float, float, float, float]:
        ev_model = M.Inkling2Mini(mcfg)
        ev_model.load_state_dict(folded_sd, strict=True)
        ev_model.surface_rows = None
        ev_model.head_surface_rows = None
        ev_model.eval()

        w_head = ev_model.lm_head.weight.float()
        pb_lens = ctok.pb_lens
        nll_args = nll_synth = nll_copy = nll_rare = nll_tc = 0.0
        bytes_args = bytes_synth = bytes_copy = bytes_rare = bytes_tc = 0
        rare_np = rare_ident_mask.numpy()

        for arr, cats in zip(val_toks, val_cats):
            for s in range(0, max(1, len(arr) - 4), T):
                win = arr[s : s + T].astype(np.int64)
                c_w = cats[s : s + len(win)]
                if len(win) < 4:
                    continue
                x = torch.from_numpy(win[:-1]).unsqueeze(0)
                y = torch.from_numpy(win[1:])
                cu, mx = M.doc_boundaries(x, eos_id=eos_id)
                h = ev_model.hidden(x.reshape(-1), cu, mx).float()
                logits = F.linear(h, w_head)
                tok_nll = F.cross_entropy(logits, y, reduction="none").numpy()
                tgt_ids = win[1:]
                tgt_cats = c_w[1:]
                tgt_bytes = pb_lens[tgt_ids]
                valid = (win[:-1] != eos_id) & (tgt_ids != eos_id) & (tgt_bytes > 0)
                is_s = valid & (tgt_cats == 6)
                is_c = valid & (tgt_cats == 7)
                is_a = is_s | is_c
                is_t = valid & ((tgt_cats == 5) | is_a)
                is_ra = is_a & rare_np[tgt_ids]
                nll_args += float(tok_nll[is_a].sum())
                bytes_args += int(tgt_bytes[is_a].sum())
                nll_synth += float(tok_nll[is_s].sum())
                bytes_synth += int(tgt_bytes[is_s].sum())
                nll_copy += float(tok_nll[is_c].sum())
                bytes_copy += int(tgt_bytes[is_c].sum())
                nll_rare += float(tok_nll[is_ra].sum())
                bytes_rare += int(tgt_bytes[is_ra].sum())
                nll_tc += float(tok_nll[is_t].sum())
                bytes_tc += int(tgt_bytes[is_t].sum())

        ln2 = math.log(2.0)
        return (
            (nll_args / ln2) / max(1, bytes_args),
            (nll_synth / ln2) / max(1, bytes_synth),
            (nll_copy / ln2) / max(1, bytes_copy),
            (nll_rare / ln2) / max(1, bytes_rare),
            (nll_tc / ln2) / max(1, bytes_tc),
        )

    w_dead_lut = torch.tensor([0.11, 0.0, 0.0, 0.20, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    w_ctx_lut = torch.tensor([0.0, 0.04, 0.28, 0.0, 0.28, 0.36, 0.0, 0.0, 0.0], dtype=torch.float32)
    w_src_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.42], dtype=torch.float32)
    w_synth_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=torch.float32)
    w_copy_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=torch.float32)
    mtp_base_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0], dtype=torch.float32)
    conj_cat_lut = torch.tensor([True, False, True, True, False, False, False, False, True], dtype=torch.bool)
    ctx_floor_cat_lut = torch.tensor([True, False, True, True, True, False, False, False, False], dtype=torch.bool)

    results = {
        "C0_v1_ctrl": [
            (1.62297, 0.75048, 2.98368, 2.25461, 1.07507),
            (1.62175, 0.76252, 2.96178, 2.34564, 1.07187),
            (1.76550, 0.89637, 3.12098, 2.60710, 1.15334),
        ],
        "A1_K1_no_mtp": [
            (1.62925, 0.74802, 3.00361, 2.29067, 1.08191),
            (1.64703, 0.80816, 2.95530, 2.38961, 1.08390),
            (1.74129, 0.84797, 3.13449, 2.54497, 1.13815),
        ],
        "A2_DSKG_only": [
            (1.61189, 0.73617, 2.97764, 2.28297, 1.06671),
            (1.61090, 0.74394, 2.96298, 2.32299, 1.05967),
            (1.73436, 0.84488, 3.12158, 2.52284, 1.13137),
        ],
        "A3_K1_plus_DSKG": [
            (1.59474, 0.68834, 3.00833, 2.25216, 1.05482),
            (1.64439, 0.77845, 2.99489, 2.36714, 1.08871),
            (1.69113, 0.80601, 3.07154, 2.54535, 1.11102),
        ],
        "K2_no_conj": [],
        "F1_Forge_only": [],
        "F2_DSKG_Forge": [],
        "F3_K1_DSKG_Forge": [],
    }

    run_arms = (
        "K2_no_conj",
        "F1_Forge_only",
        "F2_DSKG_Forge",
        "F3_K1_DSKG_Forge",
    )

    base_scale = ((512.0 / float(D)) ** 0.5) * 0.90
    peak_lr = 0.02 * base_scale
    peak_adam_lr = 0.008 * base_scale
    peak_mtp_lr = 0.003 * base_scale

    for seed in (0, 1, 2):
        perm = np.random.default_rng(seed).permutation(len(tr_toks))
        for arm in run_arms:
            t_run = time.perf_counter()
            fc_arm = fc_skg if ("DSKG" in arm) else fc_ctrl
            stream = DP.FracInklingStream(
                tok_mmaps=[flat_tok],
                cat_mmaps=[fc_arm],
                start=starts_base[perm],
                length=lens_base[perm],
                src=srcs_base[perm],
                T=T,
                total_universe_sessions=len(tr_toks),
            )
            total_steps = max(1, stream.n // B)
            warmup_steps = max(2, total_steps // 20)

            # Exact stream-derived Forge rare-identifier mask (matching v2_130m_forge_s0/train.py)
            n_fw = min(int(stream.n), 1024)
            st_fw = max(1, int(stream.n) // max(1, n_fw))
            st_tok_cnt = np.zeros(ctok.vocab_size, dtype=np.int64)
            for wf in range(n_fw):
                w_ids = stream.window((wf * st_fw) % max(1, int(stream.n)))[0]
                st_tok_cnt += np.bincount(w_ids.astype(np.int64), minlength=ctok.vocab_size)[: ctok.vocab_size]
            seen_st_cnts = st_tok_cnt[has_ident & (st_tok_cnt > 0)]
            med_st_cnt = float(np.median(seen_st_cnts)) if len(seen_st_cnts) > 0 else 0.0
            rare_ident_st = torch.from_numpy(has_ident & (st_tok_cnt <= med_st_cnt)).to(dtype=torch.bool)

            rng_w = np.random.default_rng(42 + seed)
            while True:
                a_stride = int(rng_w.integers(1, stream.n))
                if math.gcd(a_stride, stream.n) == 1:
                    break
            b_off = int(rng_w.integers(0, stream.n))

            torch.manual_seed(1000 + seed)
            model = M.Inkling2Mini(mcfg).to(device)
            model.init_weights(seed)
            model.surface_rows = srows.clone()
            LEX.zero_non_owner_(model.embed.weight.data, model.surface_rows)
            model.head_surface_rows = srows.clone()
            LEX.zero_non_owner_(model.lm_head.weight.data, model.head_surface_rows)

            opt = OZ.ShardedInklingMuonH(
                model,
                rank=0,
                world=1,
                horizon_b2=True,
                mom_warm_steps=min(200, max(2, total_steps // 20)),
                emb_wd=0.04,
                muon_wd=0.0,
                head_wd=0.0,
                head_row_eq=0.15,
            )

            mtp_mod = TR.ToolCallMTPAdapter(D, eps=mcfg["eps"]).to(device)
            mtp_mod.init_weights(seed)
            mtp_params = list(mtp_mod.parameters())
            mtp_flat_numel = sum(p.numel() for p in mtp_params)
            mtp_flat_buf = torch.zeros(mtp_flat_numel, dtype=torch.float32)
            mtp_flat_views = []
            off_m = 0
            for p in mtp_params:
                nm = p.numel()
                fv = mtp_flat_buf[off_m : off_m + nm].view_as(p)
                mtp_flat_views.append(fv)
                p.grad = fv
                off_m += nm
            mtp_opt = torch.optim.AdamW(mtp_params, lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01)
            mtp_ws = CK.DenseBF16CEWorkspace(
                chunk=mtp_cap_micro, vocab=ctok.vocab_size, hidden=D, device=device, world=1, alloc_wgrad=False
            )
            mtp_zero_amask = torch.zeros(mtp_cap_micro, dtype=torch.float32)

            ce_ws = CK.DenseBF16CEWorkspace(
                chunk=N_loc, vocab=ctok.vocab_size, hidden=D, device=device, world=1,
                surf_rows=model.head_surface_rows,
            )
            args_stats_out = [torch.zeros((), dtype=torch.float32), torch.zeros((), dtype=torch.float32)]
            w_tot = torch.zeros((), dtype=torch.float32)
            w2_tot = torch.zeros((), dtype=torch.float32)
            w3_tot = torch.zeros((), dtype=torch.float32)

            mtp_rng = torch.Generator(device="cpu")
            mtp_rng.manual_seed(7777 + seed)

            use_mtp_arm = ("K1" not in arm)
            use_conj_arm = False if (arm == "K2_no_conj") else has_conj_vocab
            use_forge_arm = ("Forge" in arm)

            model.train()
            for step_1idx in range(1, total_steps + 1):
                t_frac, lr_cur, af_cur, mom_cd_cur = TR.step_wsd_schedule(
                    step_1idx=step_1idx,
                    total_steps=total_steps,
                    peak_lr=peak_lr,
                    warmup_steps=warmup_steps,
                    anneal_min=0.15,
                )
                adam_lr_cur = peak_adam_lr * (lr_cur / max(1e-12, peak_lr))
                af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur, head_drop_cur = TR.compute_aux_schedules(
                    t_frac, has_conj_vocab=use_conj_arm, use_mtp=use_mtp_arm, anneal_min=0.15
                )

                w_lut_base = (
                    af_dead * w_dead_lut
                    + af_cur * w_ctx_lut
                    + af_src * w_src_lut
                    + w6_cur * w_synth_lut
                    + w7_cur * w_copy_lut
                )

                base_idx = (step_1idx - 1) * B
                pairs = [stream.window((a_stride * (base_idx + j) + b_off) % stream.n) for j in range(B)]
                ids_2d = torch.from_numpy(np.stack([p[0] for p in pairs])).long()
                cats_2d = torch.from_numpy(np.stack([p[1] for p in pairs])).long()
                cu, mx = M.doc_boundaries(ids_2d, eos_id=eos_id)

                tgt_2d = torch.roll(ids_2d, -1, dims=1)
                cat_tgt_2d = torch.roll(cats_2d, -1, dims=1)
                boundary = (ids_2d == eos_id) | (tgt_2d == eos_id)
                boundary[:, -1] = True
                valid = (~boundary).reshape(-1)
                vf = valid.float()

                ids_1d = ids_2d.reshape(-1)
                tgt_1d = tgt_2d.reshape(-1)
                cat_idx = cat_tgt_2d.reshape(-1)

                w_m = w_lut_base.index_select(0, cat_idx) * vf
                if use_forge_arm:
                    is_ctx_m = ctx_floor_cat_lut.index_select(0, cat_idx) & valid
                    is_rare_ctx_m = is_ctx_m & rare_ident_st.index_select(0, tgt_1d)
                    w_m_boost = torch.where(is_rare_ctx_m, torch.maximum(w_m, (0.42 * af_src) * vf), w_m)
                    ctx_orig = torch.where(is_ctx_m, w_m, 0.0).sum()
                    ctx_new = torch.where(is_ctx_m, w_m_boost, 0.0).sum()
                    ctx_scale = torch.where(ctx_new > 1e-8, ctx_orig / ctx_new.clamp(min=1e-8), torch.ones_like(ctx_orig))
                    w_m = torch.where(is_ctx_m, w_m_boost * ctx_scale, w_m)

                is_args_bool = ((cat_idx == 6) | (cat_idx == 7)) & valid
                a_mask_m = is_args_bool.float()
                w_tot.fill_(float(w_m.sum().item()))

                if beta_conj_cur > 0.0:
                    raw_phi = phi_lut_cpu.index_select(0, tgt_1d)
                    use_conj = conj_cat_lut.index_select(0, cat_idx) & valid
                    conj_m = torch.where(use_conj, raw_phi, -1)
                else:
                    conj_m = None

                mtp_active = (lam2_cur > 0.0 or lam3_cur > 0.0)
                idx2 = idx3 = w2_sel = w3_sel = None
                j2 = torch.rand(N_loc - 1, generator=mtp_rng, dtype=torch.float32)
                j3 = torch.rand(N_loc - 2, generator=mtp_rng, dtype=torch.float32)
                if mtp_active:
                    if lam2_cur > 0.0 and N_loc >= 2:
                        valid2 = valid[:-1] & valid[1:]
                        vf2 = valid2.float()
                        w2_cand = mtp_base_lut.index_select(0, cat_idx[1:]) * vf2
                        k2 = min(mtp_cap_micro, N_loc - 1)
                        jitter2 = j2 * (1e-4 * (w2_cand > 0.0).float())
                        _, idx2 = torch.topk(w2_cand + jitter2, k=k2, largest=True, sorted=False)
                        w2_sel = w2_cand.index_select(0, idx2)
                        w2_tot.fill_(float(w2_sel.sum().item()))
                    if lam3_cur > 0.0 and N_loc >= 3:
                        valid3 = valid[:-2] & valid[1:-1] & valid[2:]
                        vf3 = valid3.float()
                        w3_cand = mtp_base_lut.index_select(0, cat_idx[2:]) * vf3
                        k3 = min(mtp_cap_micro, N_loc - 2)
                        jitter3 = j3 * (1e-4 * (w3_cand > 0.0).float())
                        _, idx3 = torch.topk(w3_cand + jitter3, k=k3, largest=True, sorted=False)
                        w3_sel = w3_cand.index_select(0, idx3)
                        w3_tot.fill_(float(w3_sel.sum().item()))

                head_works = []
                opt.zero_grads()
                mtp_flat_buf.zero_()
                for fv, p in zip(mtp_flat_views, mtp_params):
                    if p.grad is not fv:
                        p.grad = fv

                W_det = opt.head_act.detach() if mtp_active else None
                emb_det = None
                if mtp_active:
                    emb_det = model.embed.weight.detach()
                    if model.surface_rows is not None and model.surface_rows.numel() > 0:
                        emb_det = LEX.compose_vocab(emb_det, model.surface_rows)

                h = model.hidden(ids_1d, cu, mx)
                if head_drop_cur > 0.0:
                    h = F.dropout(h, p=head_drop_cur, training=True)
                loss_m = CK.FusedDenseBF16CE.apply(
                    h, opt.head_act, tgt_1d, w_m, a_mask_m,
                    w_tot, None, 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
                    conj_m, beta_conj_cur, True, 0.0,
                )
                tot_m = loss_m
                if mtp_active:
                    if lam2_cur > 0.0 and idx2 is not None and float(w2_tot.item()) > 0.0:
                        m2 = idx2.numel()
                        h2_in = h.index_select(0, idx2)
                        e1_2 = emb_det.index_select(0, tgt_1d.index_select(0, idx2))
                        z2 = mtp_mod.head2(h2_in, e1_2)
                        tgt2 = tgt_1d.index_select(0, idx2 + 1)
                        loss2 = CK.FusedDenseBF16CE.apply(
                            z2, W_det, tgt2, w2_sel, mtp_zero_amask[:m2],
                            w2_tot, None, 8.0, mtp_ws, None, None, None,
                            None, 0.0, False, 0.0,
                        )
                        tot_m = tot_m + lam2_cur * loss2
                    if lam3_cur > 0.0 and idx3 is not None and float(w3_tot.item()) > 0.0:
                        m3 = idx3.numel()
                        h3_in = h.index_select(0, idx3)
                        e1_3 = emb_det.index_select(0, tgt_1d.index_select(0, idx3))
                        e2_3 = emb_det.index_select(0, tgt_1d.index_select(0, idx3 + 1))
                        z3 = mtp_mod.head3(h3_in, e1_3, e2_3)
                        tgt3 = tgt_1d.index_select(0, idx3 + 2)
                        loss3 = CK.FusedDenseBF16CE.apply(
                            z3, W_det, tgt3, w3_sel, mtp_zero_amask[:m3],
                            w3_tot, None, 8.0, mtp_ws, None, None, None,
                            None, 0.0, False, 0.0,
                        )
                        tot_m = tot_m + lam3_cur * loss3

                tot_m.backward()
                opt.step(
                    lr_cur, adam_lr_cur, ce_ws.gW_fp32_pad, head_works,
                    mom_cd_frac=mom_cd_cur, batch_mult=1.0, fball_radius_scale=1.0,
                )
                if mtp_active and lr_cur > 0.0:
                    mtp_norm = mtp_flat_buf.norm()
                    mtp_flat_buf.mul_(torch.clamp(1.0 / mtp_norm.clamp(min=1e-12), max=1.0))
                    mtp_lr = peak_mtp_lr * (lr_cur / max(1e-12, peak_lr))
                    for grp in mtp_opt.param_groups:
                        grp["lr"] = mtp_lr
                    mtp_opt.step()

            folded_sd = opt.export_folded_eval_state_dict(use_ema_slow=False)
            bpb_a, bpb_s, bpb_c, bpb_ra, bpb_tc = eval_folded_sd(folded_sd)
            results[arm].append((bpb_a, bpb_s, bpb_c, bpb_ra, bpb_tc))
            dt = time.perf_counter() - t_run
            print(
                f"  seed={seed} | {arm:16s} | steps={total_steps} | args={bpb_a:.5f} | synth={bpb_s:.5f} "
                f"| copy={bpb_c:.5f} | rare={bpb_ra:.5f} | tc={bpb_tc:.5f} ({dt:.1f}s)",
                flush=True,
            )

    all_order = (
        "C0_v1_ctrl",
        "K2_no_conj",
        "A1_K1_no_mtp",
        "A2_DSKG_only",
        "F1_Forge_only",
        "F2_DSKG_Forge",
        "A3_K1_plus_DSKG",
        "F3_K1_DSKG_Forge",
    )
    print("\n=== 3-SEED NATURAL-PROPORTION CRN SUMMARY (K2, D-SKG, FORGE & 2x2 SYNERGY) ===", flush=True)
    ctrl = results["C0_v1_ctrl"]
    for arm in all_order:
        vals = results[arm]
        d_args = [1000.0 * (vals[s][0] - ctrl[s][0]) for s in range(3)]
        d_syn = [1000.0 * (vals[s][1] - ctrl[s][1]) for s in range(3)]
        d_cop = [1000.0 * (vals[s][2] - ctrl[s][2]) for s in range(3)]
        d_rar = [1000.0 * (vals[s][3] - ctrl[s][3]) for s in range(3)]
        d_tc = [1000.0 * (vals[s][4] - ctrl[s][4]) for s in range(3)]
        wins = sum(1 for x in d_args if x < 0.0)
        rwins = sum(1 for x in d_rar if x < 0.0)
        print(
            f"{arm:16s} | args={np.mean([v[0] for v in vals]):.5f} | "
            f"d_args={np.mean(d_args):+6.2f} mbpb {[round(x, 2) for x in d_args]} (wins={wins}/3) | "
            f"d_synth={np.mean(d_syn):+6.2f} | d_copy={np.mean(d_cop):+6.2f} | "
            f"d_rare={np.mean(d_rar):+6.2f} (rwins={rwins}/3) | d_tc={np.mean(d_tc):+6.2f}",
            flush=True,
        )

    print("\n=== MARGINAL EFFECTS / LOO CHECKS (3 SEEDS) ===", flush=True)
    for label, base_k, trt_k in [
        ("K2 knockout (v1 -> K2_no_conj)", "C0_v1_ctrl", "K2_no_conj"),
        ("Forge standalone (v1 -> Forge)", "C0_v1_ctrl", "F1_Forge_only"),
        ("DSKG standalone  (v1 -> DSKG)", "C0_v1_ctrl", "A2_DSKG_only"),
        ("Forge on DSKG    (DSKG -> DSKG+Forge)", "A2_DSKG_only", "F2_DSKG_Forge"),
        ("DSKG on Forge    (Forge -> DSKG+Forge)", "F1_Forge_only", "F2_DSKG_Forge"),
        ("Forge on K1+DSKG (K1+DSKG -> K1+DSKG+Forge)", "A3_K1_plus_DSKG", "F3_K1_DSKG_Forge"),
    ]:
        diffs = [1000.0 * (results[trt_k][s][0] - results[base_k][s][0]) for s in range(3)]
        wins = sum(1 for d in diffs if d < 0)
        print(f"  {label:42s}: mean={np.mean(diffs):+6.2f} mbpb {[round(x, 2) for x in diffs]} (wins={wins}/3)", flush=True)


if __name__ == "__main__":
    main()
