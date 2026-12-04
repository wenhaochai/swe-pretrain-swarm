#!/usr/bin/env python3
"""5-arm x 3-seed unseen-repo multi-window CRN ablation for exp26_frontier
with exact frozen model.py:1370 scoring (bos_id = None -> L_win = T, prepend = False).
Tests on /data/train ONLY (0 /data/dev reads):
  F0_exp25_base    : exp25 baseline (cw=T//12, post_jitter=True, left_c7_fix=True, strip_sys_bpe=True, min_src=0.50)
  F1_bidir_d4      : F0 + right-cropped unused cat 8->0 / cat 9->3 demotion (full bidirectional D4)
  F2_keep_sys_bpe  : F0 + D8 encode-only SystemBodyMacro (keep system prompts in BPE training, strip_sys_bpe=False)
  F3_late_src_cool : F0 + O2 late aux copy_src floor 0.50 -> 0.08 over t_frac in [0.65, 0.90]
  F4_d4_plus_o2    : F1_bidir_d4 + F3_late_src_cool
"""
import collections
import glob
import gzip
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

sys.path.insert(0, "/workspace/tools")
import ablate_exp24_b07plus as AB
import ablate_exp24_c_clean as AC


def fit_tok_cfg(
    src_toks,
    src_offs,
    src_dec,
    exclude_src_set,
    extra_sys_bodies,
    target_vocab: int = 2048,
    fit_docs: int = 350,
    seed: int = 0,
    sys_cap: int = 12,
    strip_sys_bpe: bool = True,
):
    rng = np.random.default_rng(seed + 17)
    cand_idxs = [i for i in range(len(src_offs)) if i not in exclude_src_set]
    rng.shuffle(cand_idxs)
    n_fit = min(int(fit_docs), len(cand_idxs))
    sl_toks = 2048
    max_raw_bytes = int(2.5 * 1024 * 1024)
    tc_budget = int(max_raw_bytes * 0.10)
    raw_budget = max_raw_bytes - tc_budget

    seen_repos = set()
    texts, overflow = [], []
    raw_bytes = 0
    for idx in cand_idxs:
        slo, shi = int(src_offs[idx, 0]), int(src_offs[idx, 1])
        L = shi - slo
        if L <= 2:
            continue
        a, b = (slo, shi) if L <= sl_toks else (slo, slo + sl_toks)
        s, _, _ = src_dec.decode_body(src_toks, a, b)
        if not s:
            continue
        rh = AB.TR._extract_repo_hash_str(s)
        if rh == 0 or rh not in seen_repos:
            if rh != 0:
                seen_repos.add(rh)
            texts.append(s)
            raw_bytes += len(s)
            if len(texts) >= n_fit or raw_bytes >= raw_budget:
                break
        elif len(overflow) < n_fit:
            overflow.append(s)
    if raw_bytes < raw_budget and len(texts) < n_fit and overflow:
        for s in overflow:
            texts.append(s)
            raw_bytes += len(s)
            if len(texts) >= n_fit or raw_bytes >= raw_budget:
                break

    specials = list(AB.TR.CANONICAL_SPECIALS)
    special_set = set(specials)
    sample_join = "\n".join(texts[: min(48, len(texts))])
    for content in src_dec.added_contents:
        if content not in special_set and len(content) >= 3 and content in sample_join:
            specials.append(content)
            special_set.add(content)
            if len(specials) >= 64:
                break

    sys_counts = collections.Counter()
    for idx in cand_idxs[:128]:
        lo, hi = int(src_offs[idx, 0]), int(src_offs[idx, 1])
        if src_dec.eot_id is None:
            continue
        ends = np.flatnonzero(src_toks[lo : min(hi, lo + 16384)] == src_dec.eot_id)
        if len(ends):
            pref, _, _ = src_dec.decode_body(src_toks, lo, lo + int(ends[0]))
            if pref.startswith(AB.M.SYSTEM_HEADER):
                body = pref[len(AB.M.SYSTEM_HEADER) :]
                if 128 <= len(body) <= 32768 and all(st not in body for st in specials):
                    sys_counts[body] += 1
    for body in extra_sys_bodies:
        if 128 <= len(body) <= 32768 and all(st not in body for st in specials):
            sys_counts[body] += 1
    bodies = [b for b, n in sys_counts.most_common(sys_cap) if n >= 4]

    tc_spans, tc_bytes = [], 0
    for s in texts:
        pos_tc = 0
        while tc_bytes < tc_budget:
            p0 = s.find("<tool_call>", pos_tc)
            if p0 < 0:
                break
            p1 = s.find("</tool_call>", p0 + 11)
            if p1 < 0:
                break
            span = s[p0 : p1 + 12]
            tc_spans.append(span)
            tc_bytes += len(span)
            pos_tc = p1 + 12
        if tc_bytes >= tc_budget:
            break

    chunks = []
    for s in texts:
        sc = s
        if strip_sys_bpe:
            for bd in bodies:
                if bd in sc:
                    sc = sc.replace(bd, "\n")
        for st in specials:
            if st in sc:
                sc = sc.replace(st, "\n")
        for j in range(0, len(sc), 4096):
            chunks.append(sc[j : j + 4096])
    chunks.extend(tc_spans)

    n_bpe = max(256, target_vocab - len(specials) - len(bodies))
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(AB.M.ISO_HOMO_COPY_BPE_PAT), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=n_bpe,
        min_frequency=2,
        special_tokens=[],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(chunks, trainer=trainer)
    u2b = AB.TR._bytes_to_unicode()
    rt = json.loads(tok.to_str())
    mergeable_ranks = {bytes([b]): b for b in range(256)}
    nxt = 256
    for m in rt["model"]["merges"]:
        if nxt >= n_bpe:
            break
        a, b = m if isinstance(m, (list, tuple)) else m.split(" ")
        ab = bytes(u2b[c] for c in a) + bytes(u2b[c] for c in b)
        if ab not in mergeable_ranks:
            mergeable_ranks[ab] = nxt
            nxt += 1
    special_map = {}
    for s in specials:
        special_map[s] = nxt
        nxt += 1
    system_bodies = {body: nxt + j for j, body in enumerate(bodies)}
    nxt += len(bodies)
    vocab_size = min(target_vocab, ((nxt + 127) // 128) * 128)
    return AB.M.CopyTikTok(
        pat_str=AB.M.ISO_HOMO_COPY_BPE_PAT,
        mergeable_ranks=mergeable_ranks,
        special_tokens=special_map,
        system_bodies=system_bodies,
        vocab_size=vocab_size,
        bos_id=special_map["<|begin_of_text|>"],
        eos_id=special_map["<|end_of_text|>"],
    )


def prepare_encoded_sessions_bidir(texts, ctok, tagger):
    """Stores both standard cats (0..8) AND base_before_8 (0 or 3) so right-cropped D4 is exact."""
    enc = []
    for idx, s in enumerate(texts):
        ids_no_eos = ctok.encode_to_numpy(s)
        n_ids = len(ids_no_eos)
        cats_std = tagger.tag_session_slice(ids_no_eos, 0, n_ids)
        # Recover exact pre-8 base category (0 vs 3) by checking assistant <think> spans via tagger with arg_pos masked:
        # Easier & exact: inside assistant turns, cat==3 is <think>, outside is cat==0.
        # In ToolArgsTokenTagger, ONLY cat==0 and cat==3 become cat==8!
        # And cat==3 occurs strictly inside assistant turns before <tool_call>, while cat==0 occurs outside assistant/user/sys bodies!
        base_cat = cats_std.copy()
        sh_pos = np.flatnonzero(ids_no_eos == tagger.sh_id)
        eots = np.flatnonzero(ids_no_eos == tagger.eot_id)
        eot_ptr = 0
        is_asst_body = np.zeros(n_ids, dtype=bool)
        for p in sh_pos:
            p = int(p)
            if tagger._match_role(ids_no_eos, p, tagger.asst_ids, tagger.eh_id):
                c_start = p + 2 + len(tagger.asst_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (n_ids - 1)
                if q >= c_start:
                    is_asst_body[c_start : q + 1] = True
        # Any cat==8 inside assistant body came from cat==3 (<think>), outside came from cat==0 (<tool_response>/hdr)
        c8 = cats_std == 8
        cats_89 = cats_std.copy()
        cats_89[c8 & is_asst_body] = 9

        ids_full = np.empty(n_ids + 1, dtype=np.int64)
        ids_full[:n_ids] = ids_no_eos
        ids_full[n_ids] = ctok.eos_id
        cats_std_f = np.zeros(n_ids + 1, dtype=np.uint8)
        cats_std_f[:n_ids] = cats_std
        cats_89_f = np.zeros(n_ids + 1, dtype=np.uint8)
        cats_89_f[:n_ids] = cats_89
        enc.append((ids_full, cats_std_f, cats_89_f, idx))
    return enc


def recalibrate_bidir_exact(seg_ids: np.ndarray, sup_c: np.ndarray, sf: int, is_left_crop: bool, is_right_crop: bool, canon_lut: np.ndarray):
    """Exact bidirectional D4 recalibration on window segment `seg_ids` (`L = len(seg_ids)`):
    - If `is_left_crop`: promotes orphan `cat 7 -> 6` in `sup_c` (`seg_cats[sf:L]`) when no 2-gram antecedent exists in `[0, pos)`.
    - If `is_right_crop`: demotes unused `cat 8 -> 0` and `cat 9 -> 3` in `sup_c` when no `<tool_args>` consumer (`cat 6|7`, `occ <= 24`) exists later in `[0, L)`.
    - Always folds remaining `9 -> 8` before returning.
    """
    L = len(seg_ids)
    if L < 2 or len(sup_c) == 0:
        sup_c[sup_c == 9] = 8
        return
    if not is_left_crop and not is_right_crop:
        sup_c[sup_c == 9] = 8
        return

    canon = canon_lut[seg_ids]
    # Find all <tool_args> positions in [sf, L) (or across full segment if needed; supervised args are in sup_c)
    arg_rel = np.flatnonzero((sup_c == 6) | (sup_c == 7))
    arg_pos = arg_rel + sf
    arg_pos = arg_pos[arg_pos >= 1]

    if len(arg_pos) == 0:
        if is_right_crop:
            sup_c[sup_c == 8] = 0
            sup_c[sup_c == 9] = 3
        else:
            sup_c[sup_c == 9] = 8
        return

    i_arg = arg_pos - 1
    arg_keys = (canon[i_arg] << 16) | canon[i_arg + 1]
    uniq_keys, inv_arg = np.unique(arg_keys, return_inverse=True)
    U = len(uniq_keys)

    last_i_arg = np.full(U, -1, dtype=np.int64)
    np.maximum.at(last_i_arg, inv_arg, i_arg)

    bg_all = (canon[:-1] << 16) | canon[1:]
    idx_sub = np.searchsorted(uniq_keys, bg_all)
    hit_sub = (idx_sub < U) & (uniq_keys[np.minimum(idx_sub, U - 1)] == bg_all)
    q_c = np.flatnonzero(hit_sub)
    u_c = idx_sub[hit_sub]

    if is_left_crop:
        first_q = np.full(U, L + 1, dtype=np.int64)
        if len(q_c) > 0:
            np.minimum.at(first_q, u_c, q_c)
        is_c7_mask = sup_c[arg_pos - sf] == 7
        orphan_c7 = is_c7_mask & (first_q[inv_arg] >= i_arg)
        if np.any(orphan_c7):
            sup_c[arg_pos[orphan_c7] - sf] = 6

    if is_right_crop:
        occ_u = np.bincount(u_c, minlength=U)
        rare_u = occ_u <= 24
        src_mask = np.zeros(L, dtype=bool)
        if len(q_c) > 0:
            valid_qc = q_c[(q_c < last_i_arg[u_c]) & rare_u[u_c]]
            src_mask[valid_qc] = True
            src_mask[valid_qc + 1] = True
        sup_src = src_mask[sf:L]
        c8_unused = (sup_c == 8) & (~sup_src)
        c9_unused = (sup_c == 9) & (~sup_src)
        sup_c[c8_unused] = 0
        sup_c[c9_unused] = 3

    sup_c[sup_c == 9] = 8


def build_bins_f(
    tr_enc,
    T: int,
    ep: int,
    canon_lut: np.ndarray,
    bos_id: int,
    eos_id: int,
    bidir_d4: bool = False,
):
    S = T // 2
    warm = max(1, T // 12)
    bins, short_segs = [], []
    for ids, cats_std, cats_89, s_idx in tr_enc:
        cats = cats_89 if bidir_d4 else cats_std
        n = len(ids)
        if n <= T:
            short_segs.append((-n, ids, cats, 0, False, False))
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
                sl_c = cats_std[lo_w + sf_w : hi_w]
                if np.any((sl_c == 6) | (sl_c == 7)):
                    pos_cands.append(c)
            pool_c = pos_cands if pos_cands else cands
            hv = (s_idx * 1315423911) & 0x7FFFFFFF
            pick_c = pool_c[(ep + hv) % len(pool_c)]
            if ep >= max(2, len(pool_c)) and (n - T) > 1:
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
                        sl_c2 = cats_std[cand_lo + cand_sf : cand_hi]
                        if (not pos_cands) or np.any((sl_c2 == 6) | (sl_c2 == 7)):
                            pick_c = (cand_lo, cand_hi, cand_sf)
                            break
            lo_p, hi_p, sf_p = pick_c
            bins.append([(ids[lo_p:hi_p], cats[lo_p:hi_p], sf_p, bool(lo_p > 0 or sf_p > 0), bool(hi_p < n))])

    short_segs.sort(key=lambda x: x[0])
    packed, used_l = [], []
    for neg_n, ids, cats, sf, lc, rc in short_segs:
        seg_len = -neg_n
        placed = False
        for bi in range(len(packed)):
            if used_l[bi] + seg_len <= T:
                packed[bi].append((ids, cats, sf, lc, rc))
                used_l[bi] += seg_len
                placed = True
                break
        if not placed:
            packed.append([(ids, cats, sf, lc, rc)])
            used_l.append(seg_len)
    bins.extend(packed)

    assembled = []
    demoted_cnt, total_c8_cnt = 0, 0
    for segs in bins:
        buf_ids = np.full(T, bos_id, dtype=np.int64)
        buf_cats = np.zeros(T, dtype=np.uint8)
        elig = np.zeros(T, dtype=np.float32)
        pos = 0
        for s_ids, s_cats, sf, lc, rc in segs:
            L = len(s_ids)
            buf_ids[pos : pos + L] = s_ids
            if sf < L:
                sup_c = s_cats[sf:L].copy()
                if bidir_d4:
                    c8_before = int(np.sum((sup_c == 8) | (sup_c == 9)))
                    total_c8_cnt += c8_before
                    recalibrate_bidir_exact(buf_ids[pos : pos + L], sup_c, sf, lc, rc, canon_lut)
                    demoted_cnt += c8_before - int(np.sum(sup_c == 8))
                else:
                    if sf > 0 or lc:
                        AC.retag_left_cropped_c7_exact(buf_ids[pos : pos + L], sup_c, sf, canon_lut)
                buf_cats[pos + sf : pos + L] = sup_c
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
    return assembled, demoted_cnt, total_c8_cnt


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

    ctok_strip = fit_tok_cfg(src_toks, src_offs, src_dec, exclude_src_set, extra_sys_bodies, strip_sys_bpe=True)
    ctok_keep = fit_tok_cfg(src_toks, src_offs, src_dec, exclude_src_set, extra_sys_bodies, strip_sys_bpe=False)

    tag_strip = AB.TR.ToolArgsTokenTagger(ctok_strip)
    tag_keep = AB.TR.ToolArgsTokenTagger(ctok_keep)

    srows_strip = AB.LEX.surface_rows(
        ctok_strip.pb, tag_strip.canon_lut, specials=(*ctok_strip.special_tokens.values(), *ctok_strip.system_bodies.values(), ctok_strip.bos_id, ctok_strip.eos_id)
    ).long()
    srows_keep = AB.LEX.surface_rows(
        ctok_keep.pb, tag_keep.canon_lut, specials=(*ctok_keep.special_tokens.values(), *ctok_keep.system_bodies.values(), ctok_keep.bos_id, ctok_keep.eos_id)
    ).long()

    tr_strip = prepare_encoded_sessions_bidir(train_texts, ctok_strip, tag_strip)
    va_strip = AB.prepare_encoded_sessions(val_texts, ctok_strip, tag_strip)
    tr_keep = prepare_encoded_sessions_bidir(train_texts, ctok_keep, tag_keep)
    va_keep = AB.prepare_encoded_sessions(val_texts, ctok_keep, tag_keep)

    tok_len_strip = sum(len(x[0]) for x in va_strip)
    tok_len_keep = sum(len(x[0]) for x in va_keep)
    print(
        f"[INIT] va_toks(strip={tok_len_strip}, keep={tok_len_keep}, diff={100*(tok_len_keep-tok_len_strip)/tok_len_strip:+.2f}%) "
        f"({time.perf_counter()-t0_all:.1f}s)",
        flush=True,
    )

    T, B, STEPS, SEEDS = 256, 4, 56, (0, 1, 2)
    arms = [
        ("F0_exp25_base", dict(use_keep_tok=False, bidir_d4=False, min_src=0.50)),
        ("F1_bidir_d4", dict(use_keep_tok=False, bidir_d4=True, min_src=0.50)),
        ("F2_keep_sys_bpe", dict(use_keep_tok=True, bidir_d4=False, min_src=0.50)),
        ("F3_late_src_cool", dict(use_keep_tok=False, bidir_d4=False, min_src=0.08)),
        ("F4_d4_plus_o2", dict(use_keep_tok=False, bidir_d4=True, min_src=0.08)),
    ]

    res_ep0, res_end = {}, {}
    for name, kw in arms:
        ctok = ctok_keep if kw["use_keep_tok"] else ctok_strip
        tagger = tag_keep if kw["use_keep_tok"] else tag_strip
        srows_np = srows_keep if kw["use_keep_tok"] else srows_strip
        tr_e = tr_keep if kw["use_keep_tok"] else tr_strip
        va_e = va_keep if kw["use_keep_tok"] else va_strip
        min_src = float(kw["min_src"])

        ep_bins = []
        dem_tot, c8_tot = 0, 0
        for ep in range(6):
            b_ep, d_c, t_c = build_bins_f(tr_e, T, ep, tagger.canon_lut, ctok.bos_id, ctok.eos_id, bidir_d4=kw["bidir_d4"])
            ep_bins.append(b_ep)
            dem_tot += d_c
            c8_tot += t_c
        if kw["bidir_d4"] and c8_tot > 0:
            print(f"  [{name}] demoted right-cropped unused cat 8/9: {dem_tot}/{c8_tot} ({100.0*dem_tot/c8_tot:.2f}%)", flush=True)

        ep0_bpbs, end_bpbs = [], []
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
                af_dead = 1.0 - 0.85 * a_prog
                af_ctx = 1.0 - 0.85 * a_prog
                if min_src < 0.49:
                    src_prog = min(1.0, max(0.0, (t_frac - 0.65) / 0.25))
                    af_src = 1.0 - (1.0 - min_src) * src_prog
                else:
                    af_src = 1.0 - 0.50 * a_prog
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

    b0_ep0 = float(np.mean(res_ep0["F0_exp25_base"]))
    b0_end = float(np.mean(res_end["F0_exp25_base"]))
    print("\n=== PAIRED 3-SEED SUMMARY (vs F0_exp25_base) ===", flush=True)
    for name, _ in arms:
        m0 = float(np.mean(res_ep0[name]))
        m1 = float(np.mean(res_end[name]))
        w0 = sum(1 for a, b in zip(res_ep0[name], res_ep0["F0_exp25_base"]) if a < b)
        w1 = sum(1 for a, b in zip(res_end[name], res_end["F0_exp25_base"]) if a < b)
        print(
            f"  {name:16s} | 15m_ep0: {m0:.5f} ({m0 - b0_ep0:+.5f}, {w0}/3) | "
            f"1h_end: {m1:.5f} ({m1 - b0_end:+.5f}, {w1}/3)",
            flush=True,
        )


if __name__ == "__main__":
    main()
