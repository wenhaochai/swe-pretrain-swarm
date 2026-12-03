"""Wave-4 fast 3-seed unseen-repo ablation on top of C1_bayes_cooldown (single ctok_base -> ~40s setup).
Tests:
  - D0_exp12_ctrl        : exp12 (B4) + exact extra_stream v2 (K=1 bin, phase*(L-T), 0.60x strip_stub)
  - D1_C1_bayes_cd       : Wave-3 3/3 winner (anneal_min=0.04, anneal_min_dead=0.02, anneal_min_src=0.08)
  - D1b_deep_bayes_cd    : Deeper Bayes cooldown (anneal_start=0.55, anneal_min=0.02, anneal_min_dead=0.01, anneal_min_src=0.04)
  - D2_C1_extra_v3       : C1 + extra_stream v3 (unpenalized strip_stub + head-anchored/active-crop L>T + K=4 best-fit bins)
  - D3_C1_prim_nodump    : C1 + primary one_win_per_sess w=0-preserved dead-dump crop filter
  - D4_C1_res1_cd        : C1 + late cooldown (t_frac>=0.72) res0_rel tightening (0.16 -> 0.03)
  - D5_C1_exv3_nodump    : C1 + extra_v3 + prim_nodump combined

STRICT RULE: Reads ONLY /data/train and /data/train/extra/. Zero /data/dev access.
100% dataset-agnostic runtime discovery via extra_stream.auto_discover_subsets.
"""
import collections
import gzip
import json
import multiprocessing as mp
import os
import re
import sys
import time
import numpy as np

sys.path.insert(0, "/workspace/exp12")
sys.path.insert(0, "/workspace/scripts")

import extra_stream as ES
import lexical as LEX
import model as M
import train as T
import ablate_exp12_data_tok as P1

_GOLDEN = 0.6180339887498949


def build_wave4_bundle():
    t0 = time.perf_counter()
    src_offs = np.load("/data/train/offsets.npy")
    src_toks = np.memmap("/data/train/tokens.bin", dtype=np.uint32, mode="r", shape=(int(src_offs[-1, 1]),))
    dec = T.SourceDecoder("/data/tokenizer/tokenizer.json")

    n_scan = 1800
    res_arr = np.zeros(n_scan, dtype=np.int8)
    repos = [""] * n_scan
    with gzip.open("/data/train/sessions.jsonl.gz", "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= n_scan:
                break
            head = line[:700]
            mr = re.search(r'"repo_key"\s*:\s*"([^"]*)"', head) or re.search(r'"repo"\s*:\s*"([^"]*)"', head)
            repos[i] = mr.group(1) if mr else ""
            if '"resolved": true' in head or '"resolved":true' in head or '"resolved": 1' in head:
                res_arr[i] = 1

    rc = collections.Counter(r for r in repos if r)
    lens = src_offs[:n_scan, 1] - src_offs[:n_scan, 0]
    singleton_res1 = [
        i for i in range(n_scan)
        if repos[i] and rc[repos[i]] == 1 and res_arr[i] == 1 and 2048 <= lens[i] <= 24576
    ]
    rng = np.random.default_rng(20261203)
    rng.shuffle(singleton_res1)
    probe_idx = sorted(singleton_res1[:8])
    val_idx = sorted(singleton_res1[8:28])
    hold_repos = {repos[i] for i in probe_idx + val_idx}

    train_cands = [i for i in range(n_scan) if repos[i] not in hold_repos and 1024 <= lens[i] <= 49152]
    rng.shuffle(train_cands)
    train_idx = sorted(train_cands[:320])

    def _cap_eval_text(s: str, max_chars: int = 12000) -> str:
        if len(s) <= max_chars:
            return s
        k = s.rfind("</tool_call>", 0, max_chars)
        if k > 0:
            return s[:k + 12]
        k2 = s.find("</tool_call>", max_chars)
        return s[:k2 + 12] if k2 > 0 else s[:max_chars]

    train_texts = [dec.decode_body(src_toks, int(src_offs[i, 0]), int(src_offs[i, 1]))[0] for i in train_idx]
    train_res = np.array([res_arr[i] for i in train_idx], dtype=np.int8)
    train_repos = [repos[i] for i in train_idx]
    probe_texts = [_cap_eval_text(dec.decode_body(src_toks, int(src_offs[i, 0]), int(src_offs[i, 1]))[0], 10000) for i in probe_idx]
    val_texts = [_cap_eval_text(dec.decode_body(src_toks, int(src_offs[i, 0]), int(src_offs[i, 1]))[0], 12000) for i in val_idx]

    # Runtime-discover /data/train/extra subsets via extra_stream.auto_discover_subsets (0 hardcoded names)
    disc_v2 = ES.auto_discover_subsets("/data/train")
    # Compute unpenalized schedule weights (removing 0.60x strip_stub penalty) dynamically from discovered stats
    sub_docs = {}
    sub_sz = {}
    for sub, gz_path in sorted(disc_v2["paths"].items()):
        sub_sz[sub] = float(max(1, os.path.getsize(gz_path)))
        need_strip = sub in disc_v2["strip_stub"]
        docs_s = []
        with gzip.open(gz_path, "rt", encoding="utf-8") as f:
            for l_i, line in enumerate(f):
                if l_i >= 180:
                    break
                obj = json.loads(line)
                if obj.get("resolved") not in (1, True):
                    continue
                rk = obj.get("repo_key") or obj.get("repo") or ""
                if rk in hold_repos:
                    continue
                txt = obj.get("text") or ""
                if "<think>" not in txt or "<tool_call>" not in txt:
                    continue
                if need_strip:
                    txt = ES._strip_trailing_empty_args_turn(txt)
                if "<tool_call>" not in txt:
                    continue
                docs_s.append(txt)
                if len(docs_s) >= 20:
                    break
        sub_docs[sub] = docs_s

    # Reconstruct v2 schedule vs unpenalized v3 schedule from disc_v2
    weights_v2 = list(disc_v2["weights"])
    # For v3: undo the 0.60x strip_stub factor on raw discovered weights before re-normalizing
    raw_eff_v3 = {}
    for sub, w2 in weights_v2:
        raw_eff_v3[sub] = float(w2) / (0.60 if sub in disc_v2["strip_stub"] else 1.0)
    mean_e3 = sum(raw_eff_v3.values()) / max(1, len(raw_eff_v3))
    weights_v3 = [(sub, max(1, min(4, int(round(3.0 * raw_eff_v3[sub] / max(1e-9, mean_e3)))))) for sub, _ in weights_v2]

    # Fit single CopyTikTok (V=8192) on held-in /data/train
    excl = set(probe_idx + val_idx)
    avail = [i for i in range(n_scan) if i not in excl]
    rng_f = np.random.default_rng(1337)
    cand_idxs = list(avail)
    rng_f.shuffle(cand_idxs)
    raw_budget = int(6.0 * 1024 * 1024)
    tc_budget = int(raw_budget * 0.10)
    sl_toks = 4096
    texts_f, overflow_f, seen_r = [], [], set()
    raw_b = 0
    for k_i, idx in enumerate(cand_idxs):
        slo, shi = int(src_offs[idx, 0]), int(src_offs[idx, 1])
        L = shi - slo
        if L <= 2:
            continue
        if L <= sl_toks:
            a, b = slo, shi
        elif k_i % 20 == 0:
            a, b = slo, slo + sl_toks
        else:
            h_end = min(shi, slo + max(sl_toks, L // 4))
            eots_h = np.flatnonzero(src_toks[slo:h_end] == dec.eot_id) if dec.eot_id is not None else []
            sys_end = (int(eots_h[0]) + 1) if len(eots_h) > 0 else 0
            sys_skip = min(sys_end, max(0, L - sl_toks))
            max_lo = max(sys_skip, L - sl_toks)
            off_s = int(rng_f.integers(sys_skip, max_lo + 1)) if max_lo > sys_skip else sys_skip
            a, b = slo + off_s, slo + off_s + sl_toks
        s, _, _ = dec.decode_body(src_toks, a, b)
        if not s:
            continue
        rh = T._extract_repo_hash_str(s)
        if rh == 0 or rh not in seen_r:
            if rh != 0:
                seen_r.add(rh)
            texts_f.append(s)
            raw_b += len(s)
            if len(texts_f) >= 256 or raw_b >= raw_budget:
                break
        elif len(overflow_f) < 256:
            overflow_f.append(s)
    for s in overflow_f:
        if len(texts_f) >= 256 or raw_b >= raw_budget:
            break
        texts_f.append(s)
        raw_b += len(s)

    tc_spans, tc_b = [], 0
    for s in texts_f:
        pos_tc = 0
        while tc_b < tc_budget:
            p0 = s.find("<tool_call>", pos_tc)
            if p0 < 0:
                break
            p1 = s.find("</tool_call>", p0 + 11)
            if p1 < 0:
                break
            sp = s[p0:p1 + 12]
            tc_spans.append(sp)
            tc_b += len(sp)
            pos_tc = p1 + 12
        if tc_b >= tc_budget:
            break

    specials = list(T.CANONICAL_SPECIALS)
    special_set = set(specials)
    sample_join = "\n".join(texts_f[:min(48, len(texts_f))])
    for content in dec.added_contents:
        if content not in special_set and len(content) >= 3 and content in sample_join:
            specials.append(content)
            special_set.add(content)
            if len(specials) >= 64:
                break
    sys_counts = collections.Counter()
    for idx in cand_idxs[:128]:
        lo, hi = int(src_offs[idx, 0]), int(src_offs[idx, 1])
        ends = np.flatnonzero(src_toks[lo:min(hi, lo + 16384)] == dec.eot_id)
        if len(ends):
            pref, _, _ = dec.decode_body(src_toks, lo, lo + int(ends[0]))
            if pref.startswith(M.SYSTEM_HEADER):
                body = pref[len(M.SYSTEM_HEADER):]
                if 128 <= len(body) <= 32768 and all(st not in body for st in specials):
                    sys_counts[body] += 1
    bodies = [body for body, n in sys_counts.most_common(4) if n >= 4]
    chunks = []
    for s in texts_f:
        sc = s
        for bd in bodies:
            if bd in sc:
                sc = sc.replace(bd, "\n")
        for st in specials:
            if st in sc:
                sc = sc.replace(st, "\n")
        for j in range(0, len(sc), 4096):
            chunks.append(sc[j:j + 4096])
    chunks.extend(tc_spans)

    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers
    n_bpe = max(256, 8192 - len(specials) - len(bodies))
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(M.ISO_HOMO_COPY_BPE_PAT), behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=n_bpe, min_frequency=2, special_tokens=[], initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
    )
    tok.train_from_iterator(chunks, trainer=trainer)
    u2b = T._bytes_to_unicode()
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
    special_map = {s: nxt + j for j, s in enumerate(specials)}
    nxt += len(specials)
    system_bodies = {body: nxt + j for j, body in enumerate(bodies)}
    nxt += len(bodies)
    vocab_size = min(8192, ((nxt + 127) // 128) * 128) if nxt < 8192 else 8192
    ctok = M.CopyTikTok(
        pat_str=M.ISO_HOMO_COPY_BPE_PAT,
        mergeable_ranks=mergeable_ranks,
        special_tokens=special_map,
        system_bodies=system_bodies,
        vocab_size=vocab_size,
        bos_id=special_map["<|begin_of_text|>"],
        eos_id=special_map["<|end_of_text|>"],
    )

    tagger = T.ToolArgsTokenTagger(ctok)

    def encode_and_tag(texts):
        enc_ids, enc_cats = [], []
        for raw_ids in ctok.encode_batch(texts, num_threads=2):
            ids = np.empty(len(raw_ids) + 2, dtype=np.int64)
            ids[0] = ctok.bos_id
            ids[1:-1] = raw_ids
            ids[-1] = ctok.eos_id
            cats = np.zeros(len(ids), dtype=np.uint8)
            cats[:-1] = tagger.tag_session_slice(ids[:-1], 0, len(ids) - 1)
            enc_ids.append(ids)
            enc_cats.append(cats)
        return enc_ids, enc_cats

    tr_ids, tr_cats = encode_and_tag(train_texts)
    sub_enc = {}
    for sub, docs_s in sub_docs.items():
        sub_enc[sub] = encode_and_tag(docs_s)

    pr_pack = P1.prepack_eval_windows(ctok, probe_texts, P1.T_SEQ_ABL)
    va_pack = P1.prepack_eval_windows(ctok, val_texts, P1.T_SEQ_ABL)

    print(
        f"[wave4_bundle] ready in {time.perf_counter()-t0:.1f}s | "
        f"weights_v2={weights_v2} weights_v3={weights_v3}",
        flush=True,
    )
    return {
        "ctok": ctok,
        "tagger": tagger,
        "tr_ids": tr_ids,
        "tr_cats": tr_cats,
        "train_res": train_res,
        "train_repos": train_repos,
        "sub_enc": sub_enc,
        "weights_v2": weights_v2,
        "weights_v3": weights_v3,
        "pr_pack": pr_pack,
        "va_pack": va_pack,
    }


def build_extra_stream_windows(bundle: dict, mode: str, T_seq: int, warm: int, seed: int, max_wins: int = 96):
    """Simulate exact extra_stream.py worker stream (`v2_exact` vs `v3_clean`) from identical seeded sub-iterators."""
    ctok = bundle["ctok"]
    bos_id, eos_id = ctok.bos_id, ctok.eos_id
    weights = bundle["weights_v2"] if mode == "v2_exact" else bundle["weights_v3"]
    sched = []
    for sub, w in weights:
        if sub in bundle["sub_enc"] and len(bundle["sub_enc"][sub][0]) > 0:
            sched.extend([sub] * int(w))
    if not sched:
        return []

    rng = np.random.default_rng(seed + 4242)
    sub_perms = {}
    sub_pos = {}
    for sub, (ids_l, _) in bundle["sub_enc"].items():
        if len(ids_l) > 0:
            sub_perms[sub] = rng.permutation(len(ids_l))
            sub_pos[sub] = 0

    def _next_sub_doc(sub: str):
        ids_l, cats_l = bundle["sub_enc"][sub]
        p = sub_pos[sub]
        if p > 0 and p % len(ids_l) == 0:
            sub_perms[sub] = rng.permutation(len(ids_l))
        idx = int(sub_perms[sub][p % len(ids_l)])
        sub_pos[sub] = p + 1
        return ids_l[idx], cats_l[idx]

    windows = []
    sched_pos = seed % len(sched)
    doc_seq = 0

    if mode == "v2_exact":
        pack_ids = np.full(T_seq, bos_id, dtype=np.int64)
        pack_cats = np.zeros(T_seq, dtype=np.uint8)
        pack_elig = np.zeros(T_seq, dtype=bool)
        pack_pos = 0
        while len(windows) < max_wins and doc_seq < max_wins * 8:
            sub = sched[sched_pos]
            sched_pos = (sched_pos + 1) % len(sched)
            ids, cats = _next_sub_doc(sub)
            L = len(ids)
            doc_seq += 1
            if L >= T_seq:
                if L == T_seq:
                    off = 0
                else:
                    phase = (doc_seq * _GOLDEN) % 1.0
                    off = int(phase * (L - T_seq))
                wi = ids[off:off + T_seq].copy()
                wc = cats[off:off + T_seq].copy()
                we = np.ones(T_seq, dtype=bool)
                if off > 0:
                    we[:warm] = False
                windows.append((wi, wc, we))
            else:
                if pack_pos + L > T_seq and pack_pos > 0:
                    T._pad_tail_2048(pack_ids, pack_pos, T_seq, eos_id)
                    windows.append((pack_ids.copy(), pack_cats.copy(), pack_elig.copy()))
                    pack_ids.fill(bos_id)
                    pack_cats.fill(0)
                    pack_elig.fill(False)
                    pack_pos = 0
                pack_ids[pack_pos:pack_pos + L] = ids
                pack_cats[pack_pos:pack_pos + L] = cats
                pack_elig[pack_pos:pack_pos + L] = True
                pack_pos += L
                if pack_pos >= T_seq - 16:
                    T._pad_tail_2048(pack_ids, pack_pos, T_seq, eos_id)
                    windows.append((pack_ids.copy(), pack_cats.copy(), pack_elig.copy()))
                    pack_ids.fill(bos_id)
                    pack_cats.fill(0)
                    pack_elig.fill(False)
                    pack_pos = 0
    else:
        # v3_clean: unpenalized native `a` + head-anchored & active-args crop on L>T + K=4 best-fit open bins
        K = 4
        bins_i = [np.full(T_seq, bos_id, dtype=np.int64) for _ in range(K)]
        bins_c = [np.zeros(T_seq, dtype=np.uint8) for _ in range(K)]
        bins_e = [np.zeros(T_seq, dtype=bool) for _ in range(K)]
        bins_p = [0] * K

        def _flush(bi: int):
            p = bins_p[bi]
            if p <= 0:
                return
            T._pad_tail_2048(bins_i[bi], p, T_seq, eos_id)
            if np.any((bins_c[bi] == 6) | (bins_c[bi] == 7)):
                windows.append((bins_i[bi].copy(), bins_c[bi].copy(), bins_e[bi].copy()))
            bins_i[bi].fill(bos_id)
            bins_c[bi].fill(0)
            bins_e[bi].fill(False)
            bins_p[bi] = 0

        while len(windows) < max_wins and doc_seq < max_wins * 8:
            sub = sched[sched_pos]
            sched_pos = (sched_pos + 1) % len(sched)
            ids, cats = _next_sub_doc(sub)
            L = len(ids)
            doc_seq += 1
            if L >= T_seq:
                if L == T_seq:
                    off = 0
                else:
                    phase = (doc_seq * _GOLDEN) % 1.0
                    p_head = min(0.50, float(T_seq) / float(L))
                    if phase < p_head:
                        off = 0
                    else:
                        u_sub = (phase - p_head) / max(1e-9, 1.0 - p_head)
                        span = L - T_seq
                        best_off = max(1, int(u_sub * span))
                        best_sc = -1.0
                        for k_t in range(3):
                            cand_u = (u_sub + k_t / 3.0) % 1.0
                            cand_off = max(1, min(span, int(round(cand_u * span))))
                            c_sl = cats[cand_off + warm:cand_off + T_seq]
                            sc = float(np.sum(c_sl == 6)) + 0.25 * float(np.sum(c_sl == 7))
                            if sc > best_sc:
                                best_sc = sc
                                best_off = cand_off
                        off = best_off
                sf = warm if off > 0 else 0
                c_act = cats[off + sf:off + T_seq]
                if not np.any((c_act == 6) | (c_act == 7)):
                    continue
                wi = ids[off:off + T_seq].copy()
                wc = cats[off:off + T_seq].copy()
                we = np.ones(T_seq, dtype=bool)
                if sf > 0:
                    wc[:sf] = 0
                    we[:sf] = False
                windows.append((wi, wc, we))
            else:
                best_b = -1
                best_rem = T_seq + 1
                for bi in range(K):
                    rem = T_seq - (bins_p[bi] + L)
                    if 0 <= rem < best_rem:
                        best_rem = rem
                        best_b = bi
                if best_b < 0:
                    best_b = max(range(K), key=lambda bi: bins_p[bi])
                    _flush(best_b)
                p = bins_p[best_b]
                bins_i[best_b][p:p + L] = ids
                bins_c[best_b][p:p + L] = cats
                bins_e[best_b][p:p + L] = True
                bins_p[best_b] = p + L
                if bins_p[best_b] >= T_seq - 16:
                    _flush(best_b)
        for bi in range(K):
            if len(windows) < max_wins:
                _flush(bi)
    return windows


def slice_primary_doc(ids, cats, T_seq: int, u_qmc: float, warm: int, prim_crop: str = "uniform"):
    n = len(ids)
    if n <= T_seq:
        out_i = np.full(T_seq, ids[0], dtype=np.int64)
        out_c = np.zeros(T_seq, dtype=np.uint8)
        out_e = np.zeros(T_seq, dtype=bool)
        out_i[:n] = ids
        out_c[:n] = cats
        out_e[:n] = True
        return out_i, out_c, out_e

    S = max(1, T_seq // 2)
    cands = []
    lo = 0
    while True:
        hi = min(n, lo + T_seq)
        if hi - lo < T_seq:
            lo = max(0, n - T_seq)
            hi = lo + T_seq
        if not cands or cands[-1][0] != lo:
            cands.append((lo, hi))
        if hi >= n:
            break
        lo += S

    n_win = len(cands)
    if prim_crop == "nodump" and n_win >= 3:
        # Strictly preserve w == 0 at exact 1 / n_win probability!
        p0 = 1.0 / float(n_win)
        if u_qmc < p0:
            w = 0
        else:
            active_crops = []
            for k in range(1, n_win):
                ca, cb = cands[k]
                c_sl = cats[ca + warm:cb]
                if np.any((c_sl == 6) | (c_sl == 7)):
                    active_crops.append(k)
            if not active_crops:
                active_crops = list(range(1, n_win))
            u_rem = (u_qmc - p0) / max(1e-9, 1.0 - p0)
            w = active_crops[int(u_rem * len(active_crops)) % len(active_crops)]
    else:
        w = int(u_qmc * n_win) % n_win

    a, b = cands[w]
    out_i = ids[a:b].copy()
    out_c = np.zeros(T_seq, dtype=np.uint8)
    out_e = np.zeros(T_seq, dtype=bool)
    if a == 0:
        out_c[:] = cats[a:b]
        out_e[:] = True
    else:
        out_c[warm:] = cats[a + warm:b]
        out_e[warm:] = True
    return out_i, out_c, out_e


def run_wave4_arm(name: str, seed: int, cfg: dict, bundle: dict):
    import torch
    import torch.nn.functional as F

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
    doc_probs_p1 = np.empty(len(tr_ids), dtype=np.float64)
    doc_probs_cd = np.empty(len(tr_ids), dtype=np.float64)
    for i in range(len(tr_ids)):
        rw = (max(1, repo_cnt[bundle["train_repos"][i]])) ** (-0.35)
        doc_probs_p1[i] = rw * (1.0 if bundle["train_res"][i] == 1 else 0.16)
        doc_probs_cd[i] = rw * (1.0 if bundle["train_res"][i] == 1 else 0.03)
    doc_probs_p1 /= doc_probs_p1.sum()
    doc_probs_cd /= doc_probs_cd.sum()

    prim_order_p1 = rng.choice(len(tr_ids), size=steps * B_batch * 2, replace=True, p=doc_probs_p1)
    prim_order_cd = rng.choice(len(tr_ids), size=steps * B_batch * 2, replace=True, p=doc_probs_cd)
    prim_cursor = 0

    warm = 16
    extra_mode = cfg.get("extra_mode", "v2_exact")
    ex_wins = build_extra_stream_windows(bundle, extra_mode, T_seq, warm, seed, max_wins=96)
    ex_cursor = 0

    prim_crop = cfg.get("prim_crop", "uniform")
    res1_cd = cfg.get("res1_cd", False)
    anneal_start = cfg.get("anneal_start", 0.60)
    anneal_min = cfg.get("anneal_min", 0.15)
    anneal_min_dead = cfg.get("anneal_min_dead", 0.15)
    anneal_min_src = cfg.get("anneal_min_src", 0.50)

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
            u_qmc = ((seed * 0.137 + (st * B_batch + j) * _GOLDEN) % 1.0)
            if use_ex:
                wi, wc, we = ex_wins[ex_cursor % len(ex_wins)]
                ex_cursor += 1
                ids_2d[j], cats_2d[j], elig_2d[j] = wi, wc, we
            else:
                p_ord = prim_order_cd if (res1_cd and t_frac >= 0.72) else prim_order_p1
                d_idx = int(p_ord[prim_cursor % len(p_ord)])
                prim_cursor += 1
                ids_2d[j], cats_2d[j], elig_2d[j] = slice_primary_doc(
                    tr_ids[d_idx], tr_cats[d_idx], T_seq, u_qmc, warm=warm, prim_crop=prim_crop
                )

        tgt_flat, cat_flat, val_flat = T.build_dense_targets(ids_2d, cats_2d, elig_2d, ctok.eos_id)

        if t_frac <= anneal_start:
            af_gen = 1.0
            af_dead = 1.0
            af_src = 1.0
        else:
            a_prog = (t_frac - anneal_start) / max(1e-6, 1.0 - anneal_start)
            af_gen = 1.0 - (1.0 - anneal_min) * a_prog
            af_dead = 1.0 - (1.0 - anneal_min_dead) * a_prog
            af_src = 1.0 - (1.0 - anneal_min_src) * a_prog

        p_cal = min(1.0, max(0.0, (t_frac - 0.72) / 0.20))
        w6 = (1.0 - p_cal) * w_synth + p_cal * 1.0
        w7 = (1.0 - p_cal) * w_copy + p_cal * 1.0

        w_lut = torch.tensor(
            [
                af_dead * w_tool,
                0.0,
                af_gen * 0.15,
                af_dead * w_think,
                af_gen * 0.35,
                af_gen * 0.45,
                w6,
                w7,
                af_src * w_copy_src,
            ],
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
        h_parts = []
        for j in range(B_batch):
            row_t = torch.from_numpy(ids_2d[j]).long()
            cu_j, mx_j = M.doc_boundaries(row_t.unsqueeze(0), eos_id=ctok.eos_id)
            h_parts.append(model.hidden(row_t, cu_j, mx_j))
        h = torch.cat(h_parts, dim=0)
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
    print(
        f"seed={seed} {name:<22} raw={raw_bpb:.5f} cal={cal_bpb:.5f} tau={best_tau:.2f} ({dt:.1f}s)",
        flush=True,
    )
    return raw_bpb, cal_bpb


_W4_B = None
_W4_ARMS = None


def _worker(seed: int):
    import torch
    torch.set_num_threads(1)
    out = []
    for name, cfg in _W4_ARMS:
        out.append((name, run_wave4_arm(name, seed, cfg, _W4_B)))
    return seed, out


def main():
    global _W4_B, _W4_ARMS
    _W4_B = build_wave4_bundle()
    c1 = dict(anneal_start=0.60, anneal_min=0.04, anneal_min_dead=0.02, anneal_min_src=0.08)
    _W4_ARMS = [
        ("D0_exp12_ctrl", dict()),
        ("D1_C1_bayes_cd", dict(**c1)),
        ("D1b_deep_bayes_cd", dict(anneal_start=0.55, anneal_min=0.02, anneal_min_dead=0.01, anneal_min_src=0.04)),
        ("D2_C1_extra_v3", dict(**c1, extra_mode="v3_clean")),
        ("D3_C1_prim_nodump", dict(**c1, prim_crop="nodump")),
        ("D4_C1_res1_cd", dict(**c1, res1_cd=True)),
        ("D5_C1_exv3_nodump", dict(**c1, extra_mode="v3_clean", prim_crop="nodump")),
    ]
    seeds = [1337, 2027, 3141]
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=3) as pool:
        seed_outs = pool.map(_worker, seeds)
    seed_map = dict(seed_outs)
    res = collections.defaultdict(list)
    for s in seeds:
        for name, pair in seed_map[s]:
            res[name].append(pair)

    print("\n=== WAVE-4 3-SEED UNSEEN-REPO SUMMARY (vs D0_exp12_ctrl) ===", flush=True)
    b0_raw = [x[0] for x in res["D0_exp12_ctrl"]]
    b0_cal = [x[1] for x in res["D0_exp12_ctrl"]]
    m0_raw, m0_cal = float(np.mean(b0_raw)), float(np.mean(b0_cal))
    c1_raw = [x[0] for x in res["D1_C1_bayes_cd"]]
    for name, _ in _W4_ARMS:
        raws = [x[0] for x in res[name]]
        cals = [x[1] for x in res[name]]
        rw0 = sum(1 for r, b in zip(raws, b0_raw) if r < b)
        cw0 = sum(1 for c, b in zip(cals, b0_cal) if c < b)
        rw1 = sum(1 for r, b in zip(raws, c1_raw) if r < b)
        print(
            f"{name:<22} raw={np.mean(raws):.5f} (d0={np.mean(raws)-m0_raw:+.5f}, w0={rw0}/3, wC1={rw1}/3) "
            f"cal={np.mean(cals):.5f} (d0={np.mean(cals)-m0_cal:+.5f}, cw0={cw0}/3) "
            f"per_seed_raw={[round(r, 5) for r in raws]}",
            flush=True,
        )


if __name__ == "__main__":
    main()
