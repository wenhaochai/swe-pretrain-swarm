#!/usr/bin/env python3
"""6-arm x 3-seed unseen-repo multi-window CRN ablation for exp27_frontier
with exact frozen model.py:1370 scoring (bos_id = None -> L_win = T, prepend = False).
Strictly /data/train ONLY (0 /data/dev reads, 100% §1.2 compliant):
  G0_exp26_base   : exp26 baseline (LEX.surface_rows, max_wins_per_sess=1, tc_frac=0.10)
  G1_punctlex_m2  : G0 + _punctlex_surface_rows(mode=2) (alpha-guarded delimiter-stripped stems + op norm)
  G2_idcore_lex   : G0 + _idcore_surface_rows (unconditional >=2 alnum delimiter-stripped stems)
  G3_pos_mw2      : G0 + max_wins_per_sess=2 (disjoint <tool_args>-positive 2-bucket long-session packing)
  G4_tc_frac25    : G0 + tok_fit_tc_frac=0.25 (BPE <tool_call> span oversampling 10% -> 25%)
  G5_punctlex_mw2 : G1_punctlex_m2 + G3_pos_mw2 (additivity test at both 15m sub-epoch and 1h multi-epoch)
"""
import collections
import glob
import gzip
import json
import os
import re
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

sys.path.insert(0, "/workspace/tools")
import ablate_exp24_b07plus as AB
import ablate_exp24_c_clean as AC

_ALNUM_RE = re.compile(rb"[a-z0-9_]+")
_DIGIT_RE = re.compile(rb"[0-9]")
_HAS_ALPHA_RE = re.compile(rb"[a-z]")
_LEAD_DELIM_GE2_RE = re.compile(rb"^([!#$%&'()*+,\-./:;<=>?@\[\]^`{|}~])([a-z0-9_]{2,})$")
_PUNCTLEX_TRIM = b" !#$%&'()*+,-./:;<=>?@[]^`{|}~\"'\\"
_IDCORE_TRIM = b".,/:;!?()[]{}<>='\"+-*&|^~@$#`\r\n\t\\"


def punctlex_surface_rows(pieces, canonical, specials=(), mode: int = 2) -> torch.Tensor:
    V = len(pieces)
    out = np.repeat(np.arange(V, dtype=np.int64)[:, None], 3, axis=1)
    dictionaries = [{}, {}, {}]
    special = set(int(s) for s in specials)
    n_can = len(canonical) if canonical is not None else 0
    for i, raw in enumerate(pieces):
        if not raw or i in special:
            continue
        c_idx = int(canonical[i]) if (canonical is not None and i < n_can) else i
        c = pieces[c_idx] if 0 <= c_idx < V else raw
        norm = c.strip(b" ").lower()
        if norm and _ALNUM_RE.fullmatch(norm):
            numerical = _DIGIT_RE.sub(b"#", norm)
            keys = ((0, norm), (1, numerical[:3]), (2, numerical[-3:]))
        else:
            m = _LEAD_DELIM_GE2_RE.match(norm) if norm else None
            if m is not None and _HAS_ALPHA_RE.search(m.group(2)):
                stem = m.group(2)
                numerical = _DIGIT_RE.sub(b"#", stem)
                keys = ((0, stem), (1, numerical[:3]), (2, numerical[-3:]))
            else:
                core = norm.strip(_PUNCTLEX_TRIM) if (int(mode) >= 2 and norm) else b""
                if (
                    len(core) >= 2
                    and _ALNUM_RE.fullmatch(core)
                    and _HAS_ALPHA_RE.search(core)
                    and len(core.strip(b"_")) >= 2
                ):
                    numerical = _DIGIT_RE.sub(b"#", core)
                    keys = ((0, core), (1, numerical[:3]), (2, numerical[-3:]))
                elif norm and (b"\n" not in c and b"\r" not in c and b"\t" not in c):
                    keys = ((0, norm), (1, c), (2, c))
                else:
                    keys = ((0, c), (1, c), (2, c))
        for j, (k, d) in enumerate(zip(keys, dictionaries)):
            out[i, j] = d.setdefault(k, i)
    return torch.from_numpy(out)


def idcore_surface_rows(pieces, canonical, specials=()) -> torch.Tensor:
    V = len(pieces)
    out = np.repeat(np.arange(V, dtype=np.int64)[:, None], 3, axis=1)
    dictionaries = [{}, {}, {}]
    special = set(int(s) for s in specials)
    n_can = len(canonical) if canonical is not None else 0
    for i, raw in enumerate(pieces):
        if not raw or i in special:
            continue
        c_idx = int(canonical[i]) if (canonical is not None and i < n_can) else i
        c = pieces[c_idx] if 0 <= c_idx < V else raw
        norm = c.strip(b" ").lower()
        if norm and _ALNUM_RE.fullmatch(norm):
            numerical = _DIGIT_RE.sub(b"#", norm)
            keys = ((0, norm), (1, numerical[:3]), (2, numerical[-3:]))
        else:
            core = norm.strip(_IDCORE_TRIM)
            if len(core) >= 2 and _ALNUM_RE.fullmatch(core) and len(core.strip(b"_")) >= 2:
                numerical = _DIGIT_RE.sub(b"#", core)
                keys = ((0, core), (1, numerical[:3]), (2, numerical[-3:]))
            else:
                keys = ((0, c), (1, c), (2, c))
        for j, (k, d) in enumerate(zip(keys, dictionaries)):
            out[i, j] = d.setdefault(k, i)
    return torch.from_numpy(out)


def verify_idempotent_and_fold(rows: torch.Tensor, name: str):
    assert rows.ndim == 2 and rows.shape[1] == 3, f"{name}: bad shape {rows.shape}"
    for j in range(3):
        col = rows[:, j]
        assert torch.equal(col[col], col), f"{name}: col {j} not idempotent!"
    W = torch.randn(rows.shape[0], 32)
    AB.LEX.zero_non_owner_(W, rows)
    W_comp = AB.LEX.compose_vocab(W, rows)
    W_comp2 = AB.LEX.compose_vocab(W_comp, rows)
    assert float((W_comp - W_comp2).abs().max().item()) == 0.0, f"{name}: P^2 != P"
    W_fold = W.clone()
    AB.LEX.fold_surface_rows_(W_fold, rows)
    assert float((W_comp - W_fold).abs().max().item()) == 0.0, f"{name}: fold_diff != 0"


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
    tc_frac: float = 0.10,
):
    rng = np.random.default_rng(seed + 17)
    cand_idxs = [i for i in range(len(src_offs)) if i not in exclude_src_set]
    rng.shuffle(cand_idxs)
    n_fit = min(int(fit_docs), len(cand_idxs))
    sl_toks = 2048
    max_raw_bytes = int(2.5 * 1024 * 1024)
    tc_budget = int(max_raw_bytes * float(tc_frac))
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


def prepare_encoded_sessions_simple(texts, ctok, tagger):
    enc = []
    for idx, s in enumerate(texts):
        ids_no_eos = ctok.encode_to_numpy(s)
        n_ids = len(ids_no_eos)
        cats_std = tagger.tag_session_slice(ids_no_eos, 0, n_ids)
        ids_full = np.empty(n_ids + 1, dtype=np.int64)
        ids_full[:n_ids] = ids_no_eos
        ids_full[n_ids] = ctok.eos_id
        cats_std_f = np.zeros(n_ids + 1, dtype=np.uint8)
        cats_std_f[:n_ids] = cats_std
        enc.append((ids_full, cats_std_f, idx))
    return enc


def build_bins_g(
    tr_enc,
    T: int,
    ep: int,
    canon_lut: np.ndarray,
    bos_id: int,
    eos_id: int,
    max_wins_per_sess: int = 1,
):
    S = T // 2
    warm = max(1, T // 12)
    stride_mw = max(1, T - warm)
    mw_cap = max(1, int(max_wins_per_sess))
    bins, short_segs = [], []
    for ids, cats, s_idx in tr_enc:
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
            k_target = 1 if mw_cap <= 1 else min(mw_cap, max(1, (n + stride_mw // 2) // stride_mw))
            if k_target > 1 and len(pool_c) > 1:
                m_pool = len(pool_c)
                k_emit = min(k_target, m_pool)
                picks = []
                for j_b in range(k_emit):
                    b_lo = (j_b * m_pool) // k_emit
                    b_hi = max(b_lo + 1, ((j_b + 1) * m_pool) // k_emit)
                    bucket = pool_c[b_lo:b_hi]
                    picks.append(bucket[(ep + hv + j_b) % len(bucket)])
                for j_b, pick_c in enumerate(picks):
                    if ep * k_emit >= max(2, m_pool) and (n - T) > 1:
                        reg_lo = (j_b * (n - T)) // k_emit
                        reg_hi = max(reg_lo + 1, ((j_b + 1) * (n - T)) // k_emit)
                        for try_k in range(8):
                            z = (((hv + j_b + 1) * 0x9E3779B97F4A7C15) ^ (((ep * 17 + try_k + 1) + j_b * 31) * 0xBF58476D1CE4E5B9)) & 0xFFFFFFFFFFFFFFFF
                            z = ((z ^ (z >> 30)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
                            lo_j = 0 if (j_b == 0 and (z & 7) == 0) else (reg_lo + int((z >> 3) % max(1, reg_hi - reg_lo)))
                            sf_j = 0 if lo_j == 0 else min(warm, lo_j)
                            sl_c2 = cats[lo_j + sf_j : lo_j + T]
                            if (not pos_cands) or np.any((sl_c2 == 6) | (sl_c2 == 7)):
                                pick_c = (lo_j, lo_j + T, sf_j)
                                break
                    lo_p, hi_p, sf_p = pick_c
                    bins.append([(ids[lo_p:hi_p], cats[lo_p:hi_p], sf_p)])
            else:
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

    ctok_10 = fit_tok_cfg(src_toks, src_offs, src_dec, exclude_src_set, extra_sys_bodies, tc_frac=0.10)
    ctok_25 = fit_tok_cfg(src_toks, src_offs, src_dec, exclude_src_set, extra_sys_bodies, tc_frac=0.25)

    tag_10 = AB.TR.ToolArgsTokenTagger(ctok_10)
    tag_25 = AB.TR.ToolArgsTokenTagger(ctok_25)

    spec_10 = (*ctok_10.special_tokens.values(), *ctok_10.system_bodies.values(), ctok_10.bos_id, ctok_10.eos_id)
    spec_25 = (*ctok_25.special_tokens.values(), *ctok_25.system_bodies.values(), ctok_25.bos_id, ctok_25.eos_id)

    srows_base = AB.LEX.surface_rows(ctok_10.pb, tag_10.canon_lut, specials=spec_10).long()
    srows_plex = punctlex_surface_rows(ctok_10.pb, tag_10.canon_lut, specials=spec_10, mode=2).long()
    srows_idcr = idcore_surface_rows(ctok_10.pb, tag_10.canon_lut, specials=spec_10).long()
    srows_tc25 = AB.LEX.surface_rows(ctok_25.pb, tag_25.canon_lut, specials=spec_25).long()

    verify_idempotent_and_fold(srows_base, "srows_base")
    verify_idempotent_and_fold(srows_plex, "srows_plex")
    verify_idempotent_and_fold(srows_idcr, "srows_idcr")
    verify_idempotent_and_fold(srows_tc25, "srows_tc25")

    V10 = ctok_10.vocab_size
    idx_v = torch.arange(V10)
    sh_base = int((srows_base[:, 0] != idx_v).sum().item())
    sh_plex = int((srows_plex[:, 0] != idx_v).sum().item())
    sh_idcr = int((srows_idcr[:, 0] != idx_v).sum().item())

    tr_10 = prepare_encoded_sessions_simple(train_texts, ctok_10, tag_10)
    va_10 = AB.prepare_encoded_sessions(val_texts, ctok_10, tag_10)
    tr_25 = prepare_encoded_sessions_simple(train_texts, ctok_25, tag_25)
    va_25 = AB.prepare_encoded_sessions(val_texts, ctok_25, tag_25)

    print(
        f"[INIT] V={V10} shared_lemma_rows(base={sh_base}, punctlex_m2={sh_plex}, idcore={sh_idcr}) "
        f"va_toks(tc10={sum(len(x[0]) for x in va_10)}, tc25={sum(len(x[0]) for x in va_25)}) "
        f"({time.perf_counter()-t0_all:.1f}s)",
        flush=True,
    )

    T, B, STEPS, SEEDS = 256, 4, 56, (0, 1, 2)
    arms = [
        ("G0_exp26_base", dict(tc25=False, lex="base", mw=1)),
        ("G1_punctlex_m2", dict(tc25=False, lex="plex", mw=1)),
        ("G2_idcore_lex", dict(tc25=False, lex="idcr", mw=1)),
        ("G3_pos_mw2", dict(tc25=False, lex="base", mw=2)),
        ("G4_tc_frac25", dict(tc25=True, lex="base", mw=1)),
        ("G5_punctlex_mw2", dict(tc25=False, lex="plex", mw=2)),
    ]

    res_ep0, res_end = {}, {}
    for name, kw in arms:
        ctok = ctok_25 if kw["tc25"] else ctok_10
        tagger = tag_25 if kw["tc25"] else tag_10
        tr_e = tr_25 if kw["tc25"] else tr_10
        va_e = va_25 if kw["tc25"] else va_10
        if kw["tc25"]:
            srows_np = srows_tc25
        elif kw["lex"] == "plex":
            srows_np = srows_plex
        elif kw["lex"] == "idcr":
            srows_np = srows_idcr
        else:
            srows_np = srows_base

        ep_bins = [
            build_bins_g(tr_e, T, ep, tagger.canon_lut, ctok.bos_id, ctok.eos_id, max_wins_per_sess=int(kw["mw"]))
            for ep in range(6)
        ]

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
            # Fixed step budget for fair sub-epoch comparison across mw=1 and mw=2
            ep0_eval_step = 18
            bpb_ep0 = None

            for st in range(1, STEPS + 1):
                t_frac = (st - 0.5) / STEPS
                lr_f = min(1.0, st / 8.0) if t_frac <= 0.22 else max(0.02, 1.0 - 0.98 * ((t_frac - 0.22) / 0.78))
                for pg in opt.param_groups:
                    pg["lr"] = 3.5e-3 * lr_f
                a_prog = min(1.0, max(0.0, (t_frac - 0.60) / 0.40))
                af_dead = 1.0 - 0.85 * a_prog
                af_ctx = 1.0 - 0.85 * a_prog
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
            print(f"  [{name:16s}] seed={sd} st18(15m)={bpb_ep0:.5f} end(1h)={bpb_end:.5f} ({time.perf_counter()-t_s:.1f}s)", flush=True)
        res_ep0[name] = ep0_bpbs
        res_end[name] = end_bpbs

    b0_ep0 = float(np.mean(res_ep0["G0_exp26_base"]))
    b0_end = float(np.mean(res_end["G0_exp26_base"]))
    print("\n=== PAIRED 3-SEED SUMMARY (vs G0_exp26_base) ===", flush=True)
    for name, _ in arms:
        m0 = float(np.mean(res_ep0[name]))
        me = float(np.mean(res_end[name]))
        d0 = [(a - b) * 1000.0 for a, b in zip(res_ep0[name], res_ep0["G0_exp26_base"])]
        de = [(a - b) * 1000.0 for a, b in zip(res_end[name], res_end["G0_exp26_base"])]
        w0 = sum(1 for x in d0 if x < -1e-6)
        we = sum(1 for x in de if x < -1e-6)
        print(
            f"  {name:16s} | st18(15m)={m0:.5f} ({(m0-b0_ep0)*1000.0:+6.2f} mbpb, {w0}/3) "
            f"| end(1h)={me:.5f} ({(me-b0_end)*1000.0:+6.2f} mbpb, {we}/3) | per_seed_end={[round(x,2) for x in de]}",
            flush=True,
        )


if __name__ == "__main__":
    main()
