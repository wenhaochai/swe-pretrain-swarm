#!/usr/bin/env python3
"""5-arm x 3-seed unseen-repo multi-window CRN ablation (both 15m sub-epoch and 1h multi-epoch)
with exact frozen model.py:1370 scoring (bos_id = None -> L_win = T, prepend = False).
Tests on /data/train ONLY (0 /data/dev reads):
  D0_cw12_pure    : warm_div=12, dual_cw=False, post_jitter=False (sr-24 b07 / sr-25 exp23 1h)
  D1_cw8_pure     : warm_div=8,  dual_cw=False, post_jitter=False (our exp24)
  D2_cw12_dual    : warm_div=12, dual_cw=True ([T//12, T//4) <tool_args>-only, sr-25 #575 15m)
  D3_cw8_dual     : warm_div=8,  dual_cw=True ([T//8, T//4) <tool_args>-only)
  D4_cw8_postjit  : warm_div=8,  dual_cw=False, post_jitter=True (post-cycle SplitMix64 <tool_args>-positive jitter)
"""
import collections
import glob
import gzip
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/workspace/tools")
import ablate_exp24_b07plus as AB
import ablate_exp24_c_clean as AC


def build_bins_d(
    tr_enc,
    T: int,
    ep: int,
    canon_lut: np.ndarray,
    bos_id: int,
    eos_id: int,
    warm_div: int,
    dual_cw: bool = False,
    post_jitter: bool = False,
):
    S = T // 2
    warm = max(1, T // warm_div)
    bins, short_segs = [], []
    for ids, cats, _, _, s_idx in tr_enc:
        n = len(ids)
        if n <= T:
            short_segs.append((-n, ids, cats, 0))
        else:
            n_win = (n - T + S - 1) // S + 1
            cands, pos_cands = [], []
            for w in range(n_win):
                if w == 0:
                    lo_w, hi_w, sf_w = 0, T, 0
                elif w == n_win - 1:
                    lo_w, hi_w, sf_w = n - T, n, warm
                else:
                    lo_w = w * S
                    hi_w = lo_w + T
                    sf_w = warm
                if cands and lo_w == cands[-1][0]:
                    continue
                c = (lo_w, hi_w, sf_w)
                cands.append(c)
                sl_c = cats[lo_w + sf_w : hi_w]
                if np.any((sl_c == 6) | (sl_c == 7)):
                    pos_cands.append(c)
            pool_c = pos_cands if pos_cands else cands
            hv = (s_idx * 1315423911) & 0x7FFFFFFF
            pick_c = pool_c[(ep + hv) % len(pool_c)]
            if post_jitter and ep >= max(2, len(pool_c)) and (n - T) > 1:
                base_lo = pick_c[0]
                jit_span = min(S // 2, n - T)
                if jit_span > 0:
                    for att in range(4):
                        z = (((hv + att + 1) * 0x9E3779B97F4A7C15) ^ ((ep + 1) * 0xBF58476D1CE4E5B9)) & 0xFFFFFFFFFFFFFFFF
                        z = ((z ^ (z >> 30)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
                        delta = int(z % (2 * jit_span + 1)) - jit_span
                        cand_lo = max(0, min(n - T, base_lo + delta))
                        cand_hi = cand_lo + T
                        cand_sf = 0 if cand_lo == 0 else min(warm, cand_lo)
                        sl_c2 = cats[cand_lo + cand_sf : cand_hi]
                        if (not pos_cands) or np.any((sl_c2 == 6) | (sl_c2 == 7)):
                            pick_c = (cand_lo, cand_hi, cand_sf)
                            break
            lo_p, hi_p, sf_p = pick_c
            bins.append([(ids[lo_p:hi_p], cats[lo_p:hi_p], sf_p)])

    short_segs.sort(key=lambda x: x[0])
    packed, used_l = [], []
    for neg_n, ids, cats, sf in short_segs:
        seg_len = -neg_n
        placed = False
        for bi in range(len(packed)):
            if used_l[bi] + seg_len <= T:
                packed[bi].append((ids, cats, sf))
                used_l[bi] += seg_len
                placed = True
                break
        if not placed:
            packed.append([(ids, cats, sf)])
            used_l.append(seg_len)
    bins.extend(packed)

    assembled = []
    for segs in bins:
        buf_ids = np.full(T, bos_id, dtype=np.int64)
        buf_cats = np.zeros(T, dtype=np.uint8)
        elig = np.zeros(T, dtype=np.float32)
        pos = 0
        for s_ids, s_cats, sf in segs:
            L = len(s_ids)
            buf_ids[pos : pos + L] = s_ids
            if sf < L:
                sup_c = s_cats[sf:L].copy()
                if sf > 0:
                    AC.retag_left_cropped_c7_exact(buf_ids[pos : pos + L], sup_c, sf, canon_lut)
                buf_cats[pos + sf : pos + L] = sup_c
                if sf > 0 and dual_cw:
                    sf_full = min(L, max(sf, T >> 2))
                    c_mid = sup_c[: sf_full - sf]
                    elig[pos + sf : pos + sf_full] = ((c_mid == 6) | (c_mid == 7)).astype(np.float32)
                    if sf_full < L:
                        elig[pos + sf_full : pos + L] = 1.0
                else:
                    elig[pos + sf : pos + L] = 1.0
            pos += L
        if pos < T:
            first_tile = ((pos + 63) // 64) * 64
            if first_tile <= T:
                buf_ids[first_tile - 1 : T : 64] = eos_id
            else:
                buf_ids[T - 1] = eos_id
        tgt = np.roll(buf_ids, -1)
        tgt[-1] = bos_id
        cat_t = np.zeros(T, dtype=np.int64)
        cat_t[:-1] = buf_cats[1:]
        elig_t = np.zeros(T, dtype=np.float32)
        elig_t[:-1] = elig[1:]
        elig_t *= (buf_ids != eos_id).astype(np.float32)
        elig_t[-1] = 0.0
        eos_pos = np.flatnonzero(buf_ids == eos_id)
        doc_ids = np.zeros(T, dtype=np.int32)
        prev_e, d_id = 0, 0
        for ep_idx in eos_pos:
            nxt = int(ep_idx) + 1
            if nxt > prev_e:
                doc_ids[prev_e:nxt] = d_id
                d_id += 1
                prev_e = nxt
        if prev_e < T:
            doc_ids[prev_e:T] = d_id
        assembled.append((buf_ids, tgt, cat_t, elig_t, doc_ids))
    return assembled


def main():
    torch.set_num_threads(2)
    t0_all = time.perf_counter()
    train_dir = "/data/train"
    tok_path = "/data/tokenizer/tokenizer.json"
    if not os.path.exists(tok_path):
        tok_path = "/task/tokenizer/tokenizer.json"
    src_dec = AB.TR.SourceDecoder(tok_path)
    src_toks = np.memmap(os.path.join(train_dir, "tokens.bin"), dtype=np.uint32, mode="r")
    src_offs = np.load(os.path.join(train_dir, "offsets.npy"))

    extra_sys_bodies = []
    eot_s, hdr_s = "<|eot_id|>", AB.M.SYSTEM_HEADER
    for gz_p in sorted(glob.glob(os.path.join(train_dir, "extra", "**", "*.jsonl.gz"), recursive=True)):
        try:
            with gzip.open(gz_p, "rt", encoding="utf-8", errors="ignore") as gf:
                for _ in range(16):
                    raw_ln = gf.readline()
                    if not raw_ln:
                        break
                    rec = json.loads(raw_ln)
                    txt = rec.get("text") if isinstance(rec, dict) else None
                    if isinstance(txt, str) and txt:
                        p_hdr = txt.find(hdr_s, 0, 128)
                        if p_hdr >= 0:
                            b0 = p_hdr + len(hdr_s)
                            b1 = txt.find(eot_s, b0, b0 + 32768)
                            if b1 >= 0:
                                extra_sys_bodies.append(txt[b0:b1])
        except Exception:
            pass

    rng = np.random.default_rng(2026)
    perm = rng.permutation(len(src_offs))
    repo_to_docs = collections.defaultdict(list)
    for idx in perm[:1400]:
        slo, shi = int(src_offs[idx, 0]), int(src_offs[idx, 1])
        if shi - slo < 700:
            continue
        s_head, _, _ = src_dec.decode_body(src_toks, slo, min(shi, slo + 3072))
        rh = AB.TR._extract_repo_hash_str(s_head)
        if rh != 0:
            repo_to_docs[rh].append(int(idx))

    repos = sorted(repo_to_docs.keys())
    rng.shuffle(repos)
    val_repo_set = set(repos[: max(24, len(repos) // 5)])
    cand_pool = set(int(x) for x in perm[:1400])
    exclude_src_set = {idx for idx in range(len(src_offs)) if idx not in cand_pool}
    train_texts, val_texts = [], []
    for r in repos:
        for idx in repo_to_docs[r]:
            slo, shi = int(src_offs[idx, 0]), int(src_offs[idx, 1])
            s_doc, _, _ = src_dec.decode_body(src_toks, slo, min(shi, slo + 2560))
            if s_doc.count("<tool_call>") < 2:
                continue
            if r in val_repo_set:
                exclude_src_set.add(idx)
                if len(val_texts) < 20:
                    val_texts.append(s_doc)
            else:
                if len(train_texts) < 72:
                    train_texts.append(s_doc)

    ctok = AC.fit_tok_clean(src_toks, src_offs, src_dec, exclude_src_set, extra_sys_bodies, fit_docs=350, sys_cap=12)
    tagger = AB.TR.ToolArgsTokenTagger(ctok)
    surf_specials = (*ctok.special_tokens.values(), *ctok.system_bodies.values(), ctok.bos_id, ctok.eos_id)
    srows_np = AB.LEX.surface_rows(ctok.pb, tagger.canon_lut, specials=surf_specials).long()
    tr_e = AB.prepare_encoded_sessions(train_texts, ctok, tagger)
    va_e = AB.prepare_encoded_sessions(val_texts, ctok, tagger)
    print(f"[INIT] sys12_macros={len(ctok.system_bodies)} tr={len(tr_e)} va={len(va_e)} ({time.perf_counter()-t0_all:.1f}s)", flush=True)

    T, B, STEPS, SEEDS = 256, 4, 56, (0, 1, 2)
    arms = [
        ("D0_cw12_pure", dict(warm_div=12, dual_cw=False, post_jitter=False)),
        ("D1_cw8_pure", dict(warm_div=8, dual_cw=False, post_jitter=False)),
        ("D2_cw12_dual", dict(warm_div=12, dual_cw=True, post_jitter=False)),
        ("D3_cw8_dual", dict(warm_div=8, dual_cw=True, post_jitter=False)),
        ("D4_cw8_postjit", dict(warm_div=8, dual_cw=False, post_jitter=True)),
    ]

    res_ep0, res_end = {}, {}
    for name, kw in arms:
        ep0_bpbs, end_bpbs = [], []
        ep_bins = [build_bins_d(tr_e, T, ep, tagger.canon_lut, ctok.bos_id, ctok.eos_id, **kw) for ep in range(6)]
        for sd in SEEDS:
            t_s = time.perf_counter()
            torch.manual_seed(sd + 100)
            rng_s = np.random.default_rng(sd + 500)
            mdl = AB.FastDualSurfTransformer(vocab=ctok.vocab_size, hidden=96, inter=256, layers=2, heads=3, head_dim=32, swa_w=32, max_seq=T)
            mdl.init_weights(sd + 100)
            srows_t = srows_np.clone().long()
            mdl.surface_rows = srows_t
            mdl.head_surface_rows = srows_t
            AB.LEX.zero_non_owner_(mdl.embed.weight.data, srows_t)
            AB.LEX.zero_non_owner_(mdl.lm_head.weight.data, srows_t)
            opt = torch.optim.AdamW(mdl.parameters(), lr=3.5e-3, betas=(0.9, 0.95), weight_decay=0.04)
            swa_state, swa_n = None, 0
            cur_ep, ptr = 0, 0
            perm_b = rng_s.permutation(len(ep_bins[0]))
            ep0_eval_step = max(14, len(ep_bins[0]) // B)
            bpb_ep0 = None

            for st in range(1, STEPS + 1):
                t_frac = (st - 0.5) / STEPS
                lr_f = min(1.0, st / 8.0) if t_frac <= 0.22 else max(0.02, 1.0 - 0.98 * ((t_frac - 0.22) / 0.78))
                for pg in opt.param_groups:
                    pg["lr"] = 3.5e-3 * lr_f
                a_prog = min(1.0, max(0.0, (t_frac - 0.60) / 0.40))
                af_dead, af_ctx, af_src = 1.0 - 0.85 * a_prog, 1.0 - 0.85 * a_prog, 1.0 - 0.50 * a_prog
                p_cal = min(1.0, max(0.0, (t_frac - 0.65) / 0.20))
                w_lut = np.array(
                    [0.05 * af_dead, 0.0, 0.08 * af_ctx, 0.28 * af_ctx, 0.35 * af_ctx, 0.45 * af_ctx, (1.0 - p_cal) * 1.75 + p_cal * 1.0, 1.0, 0.30 * af_src],
                    dtype=np.float32,
                )
                batch_items = []
                for _ in range(B):
                    if ptr >= len(perm_b):
                        cur_ep = min(len(ep_bins) - 1, cur_ep + 1)
                        perm_b = rng_s.permutation(len(ep_bins[cur_ep]))
                        ptr = 0
                    batch_items.append(ep_bins[cur_ep][int(perm_b[ptr])])
                    ptr += 1
                opt.zero_grad(set_to_none=True)
                ids_bt = torch.from_numpy(np.stack([x[0] for x in batch_items], axis=0)).long()
                tgt_bt = torch.from_numpy(np.stack([x[1] for x in batch_items], axis=0)).long()
                w_bt = torch.from_numpy(np.stack([w_lut[x[2]] * x[3] for x in batch_items], axis=0)).float()
                d_bt = torch.from_numpy(np.stack([x[4] for x in batch_items], axis=0)).int()
                denom = max(1.0, float(w_bt.sum().item()))
                h = mdl.forward_hidden(ids_bt, d_bt)
                w_flat = w_bt.view(-1)
                nz = torch.nonzero(w_flat > 0, as_tuple=False).squeeze(-1)
                W_head = AB.LEX.compose_vocab(mdl.lm_head.weight, mdl.head_surface_rows)
                logits_nz = F.linear(h.view(-1, h.shape[-1])[nz], W_head)
                nll_nz = F.cross_entropy(logits_nz, tgt_bt.view(-1)[nz], reduction="none")
                loss = (nll_nz * w_flat[nz]).sum() / denom
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                opt.step()

                if st == ep0_eval_step:
                    mdl.eval()
                    emb_bak, hd_bak = mdl.embed.weight.data.clone(), mdl.lm_head.weight.data.clone()
                    sr_bak, hsr_bak = mdl.surface_rows, mdl.head_surface_rows
                    with torch.no_grad():
                        AB.LEX.fold_surface_rows_(mdl.embed.weight.data, sr_bak)
                        AB.LEX.fold_surface_rows_(mdl.lm_head.weight.data, hsr_bak)
                        mdl.surface_rows = None
                        mdl.head_surface_rows = None
                    bpb_ep0 = AC.eval_multiwindow_bos_none(mdl, va_e, T)
                    with torch.no_grad():
                        mdl.embed.weight.data.copy_(emb_bak)
                        mdl.lm_head.weight.data.copy_(hd_bak)
                        mdl.surface_rows = sr_bak
                        mdl.head_surface_rows = hsr_bak
                    mdl.train()

                if t_frac >= 0.80 and st % 4 == 0:
                    if swa_state is None:
                        swa_state = {k: v.detach().clone() for k, v in mdl.state_dict().items()}
                        swa_n = 1
                    else:
                        swa_n += 1
                        al = 1.0 / swa_n
                        for k, v in mdl.state_dict().items():
                            swa_state[k].lerp_(v.detach(), al)

            if swa_state is not None:
                with torch.no_grad():
                    for k, p in mdl.state_dict().items():
                        p.copy_(0.5 * swa_state[k] + 0.5 * p)
            mdl.eval()
            with torch.no_grad():
                AB.LEX.fold_surface_rows_(mdl.embed.weight.data, mdl.surface_rows)
                AB.LEX.fold_surface_rows_(mdl.lm_head.weight.data, mdl.head_surface_rows)
                mdl.surface_rows = None
                mdl.head_surface_rows = None
            bpb_end = AC.eval_multiwindow_bos_none(mdl, va_e, T)
            ep0_bpbs.append(bpb_ep0)
            end_bpbs.append(bpb_end)
            print(f"  [{name:16s}] seed={sd} ep0(15m)={bpb_ep0:.5f} end(1h)={bpb_end:.5f} ({time.perf_counter()-t_s:.1f}s)", flush=True)
        res_ep0[name] = ep0_bpbs
        res_end[name] = end_bpbs

    b0_ep0 = float(np.mean(res_ep0["D0_cw12_pure"]))
    b0_end = float(np.mean(res_end["D0_cw12_pure"]))
    print("\n=== PAIRED 3-SEED SUMMARY (vs D0_cw12_pure) ===", flush=True)
    for name, _ in arms:
        m0 = float(np.mean(res_ep0[name]))
        m1 = float(np.mean(res_end[name]))
        w0 = sum(1 for a, b in zip(res_ep0[name], res_ep0["D0_cw12_pure"]) if a < b)
        w1 = sum(1 for a, b in zip(res_end[name], res_end["D0_cw12_pure"]) if a < b)
        print(
            f"  {name:16s} | 15m_ep0: {m0:.5f} ({m0 - b0_ep0:+.5f}, {w0}/3) | "
            f"1h_end: {m1:.5f} ({m1 - b0_end:+.5f}, {w1}/3)",
            flush=True,
        )


if __name__ == "__main__":
    main()
