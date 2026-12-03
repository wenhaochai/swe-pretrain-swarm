"""Wave-5 3-seed unseen-repo ablation under 100% nanotb/bpb.py-exact evaluation (prepend=True on lo > 0).
Tests:
  - E0_base_ctrl         : Wave-4 base config (no [bos_id] prepend on lo > 0 crops)
  - E1_eval_iso_bos      : Eval-isomorphic [bos_id] prepend on all lo > 0 cropped primary + extra windows
  - E2a_bos_wincopy_args : E1 + window-scoped <tool_args> copy retagging (7 -> 6 when antecedent outside window)
  - E2b_bos_wincopy_full : E1 + full window-scoped copy + antecedent (6/7 + 8) retagging
  - E3_bos_prop_args_w1  : E1 + w==0 head-rate preserved + (args_cnt + 0.15*mean_args) QMC crop selection on w>=1
  - E4_bos_wcargs_prop   : E1 + wincopy_args + prop_args_w1 combined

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


def prepack_bpb_exact_windows(ctok: M.CopyTikTok, texts, seq_len: int, super_batch: int = 8):
    """100% bit-exact reproduction of /task/nanotb/bpb.py:plan & token_bits (prepend=bos_id on lo > 0)."""
    import torch

    bos_id = ctok.bos_id
    L_win = seq_len - (1 if bos_id is not None else 0)
    S_win = max(1, L_win // 2)
    raw_wins = []
    tot_bytes = 0
    for txt in texts:
        spans = [(m.start(1), m.end(1)) for m in P1.ARGS_SCORE_RE.finditer(txt)]
        if not spans:
            continue
        span_bytes = sum(len(txt[a:b].encode("utf-8")) for a, b in spans)
        if span_bytes == 0:
            continue
        offs = np.asarray(ctok.token_offsets(txt), dtype=np.int64)
        ids = ctok.encode(txt)
        n = len(ids)
        if n < 2:
            continue
        s_arr = np.array([a for a, _ in spans], dtype=np.int64)
        e_arr = np.array([b for _, b in spans], dtype=np.int64)
        last = offs[:, 1] - 1
        j = np.searchsorted(s_arr, last, side="right") - 1
        mask = (offs[:, 1] > offs[:, 0]) & (j >= 0) & (last < e_arr[np.clip(j, 0, None)])

        lo = 0
        prev = 0
        first_id = int(ids[0])
        while True:
            hi = min(n, lo + L_win)
            prepend = (bos_id is not None) and not (lo == 0 and first_id == bos_id)
            off = 1 if prepend else 0
            s_eff = max(prev, lo + 1 - off)
            if s_eff < hi:
                elig_doc = [idx for idx in range(s_eff, hi) if mask[idx]]
                if elig_doc:
                    seg = ids[lo:hi]
                    x_list = ([bos_id] + list(seg)) if prepend else list(seg)
                    win_in = torch.tensor(x_list, dtype=torch.long)
                    cu_in, _ = M.doc_boundaries(win_in.unsqueeze(0), eos_id=ctok.eos_id)
                    h_idx = torch.tensor([idx - lo + off - 1 for idx in elig_doc], dtype=torch.long)
                    y_sel = torch.tensor([ids[idx] for idx in elig_doc], dtype=torch.long)
                    assert torch.equal(win_in.index_select(0, h_idx + 1), y_sel)
                    raw_wins.append((win_in, cu_in, h_idx, y_sel))
            if hi >= n:
                break
            prev = hi
            lo += S_win
        tot_bytes += span_bytes

    packed = []
    for i0 in range(0, len(raw_wins), super_batch):
        grp = raw_wins[i0:i0 + super_batch]
        win_parts = []
        cu_parts = [torch.zeros(1, dtype=torch.int32)]
        h_parts = []
        y_parts = []
        offset = 0
        mx_grp = 1
        for win_in, cu_in, h_idx, y_sel in grp:
            win_parts.append(win_in)
            seg_lens = cu_in[1:] - cu_in[:-1]
            if len(seg_lens) > 0:
                mx_grp = max(mx_grp, int(seg_lens.max().item()))
            cu_parts.append(cu_in[1:] + offset)
            h_parts.append(h_idx + offset)
            y_parts.append(y_sel)
            offset += int(win_in.numel())
        packed.append((
            torch.cat(win_parts, dim=0),
            torch.cat(cu_parts, dim=0).to(dtype=torch.int32),
            mx_grp,
            torch.cat(h_parts, dim=0),
            torch.cat(y_parts, dim=0),
        ))
    return packed, tot_bytes


def retag_window_cats(ids_seg: np.ndarray, cats_seg: np.ndarray, base_cats_seg: np.ndarray, canon_lut: np.ndarray, mode: str) -> np.ndarray:
    """Exact window-scoped O(L log U) copy retagger (`args_only` or `full`)."""
    out = cats_seg.copy()
    n_ids = len(ids_seg)
    if n_ids < 2:
        return out
    if mode == "full":
        # Restore cat 8 back to its exact turn-local base role (0=tool_dead or 3=think_dead) before window scan
        m8 = (out == 8)
        if np.any(m8):
            out[m8] = base_cats_seg[m8]
    arg_pos = np.flatnonzero((out == 6) | (out == 7))
    if len(arg_pos) == 0:
        return out
    out[arg_pos] = 6
    arg_pos = arg_pos[arg_pos >= 1]
    if len(arg_pos) == 0:
        return out

    canon_ids = canon_lut[ids_seg]
    bg_canon = (canon_ids[:-1] << 16) | canon_ids[1:]
    i_arg = arg_pos - 1
    arg_keys = bg_canon[i_arg]
    uniq_keys, inv_arg = np.unique(arg_keys, return_inverse=True)
    U = len(uniq_keys)

    idx_c = np.searchsorted(uniq_keys, bg_canon)
    hit_c = (idx_c < U) & (uniq_keys[np.minimum(idx_c, U - 1)] == bg_canon)
    q_c = np.flatnonzero(hit_c)
    u_c = idx_c[q_c]

    first_q = np.full(U, n_ids + 1, dtype=np.int64)
    if len(q_c) > 0:
        np.minimum.at(first_q, u_c, q_c)
    is_copy = first_q[inv_arg] < i_arg
    out[arg_pos[is_copy]] = 7

    if mode == "full" and len(q_c) > 0:
        last_i_arg = np.full(U, -1, dtype=np.int64)
        np.maximum.at(last_i_arg, inv_arg, i_arg)
        occ_u = np.bincount(u_c, minlength=U)
        rare_u = occ_u <= 24
        src_tok_mask = np.zeros(n_ids, dtype=bool)
        valid_qc = q_c[(q_c < last_i_arg[u_c]) & rare_u[u_c]]
        src_tok_mask[valid_qc] = True
        src_tok_mask[valid_qc + 1] = True
        out[src_tok_mask & ((out == 0) | (out == 3))] = 8
    return out


def build_wave5_bundle():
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

    disc_v2 = ES.auto_discover_subsets("/data/train")
    sub_docs = {}
    for sub, gz_path in sorted(disc_v2["paths"].items()):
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

    weights_v2 = list(disc_v2["weights"])
    raw_eff_v3 = {sub: float(w2) / (0.60 if sub in disc_v2["strip_stub"] else 1.0) for sub, w2 in weights_v2}
    mean_e3 = sum(raw_eff_v3.values()) / max(1, len(raw_eff_v3))
    weights_v3 = [(sub, max(1, min(4, int(round(3.0 * raw_eff_v3[sub] / max(1e-9, mean_e3)))))) for sub, _ in weights_v2]

    excl = set(probe_idx + val_idx)
    avail = [i for i in range(n_scan) if i not in excl]
    rng_f = np.random.default_rng(1337)
    cand_idxs = list(avail)
    rng_f.shuffle(cand_idxs)
    cand_idxs = sorted(cand_idxs[:600])
    fit_offs = np.zeros((len(cand_idxs), 2), dtype=np.int64)
    for k, i in enumerate(cand_idxs):
        fit_offs[k] = src_offs[i]
    ctok = T.fit_copy_tokenizer(
        src_toks, fit_offs, dec, target_vocab=8192, fit_docs=256, seed=1337, max_mb=4.0
    )
    tagger = T.ToolArgsTokenTagger(ctok)

    def _enc_list(texts):
        ids_l, cats_l, bcats_l = [], [], []
        for txt in texts:
            arr = np.asarray(ctok.encode(txt), dtype=np.int64)
            c = tagger.tag_session_slice(arr, 0, len(arr))
            # Recover exact pre-hindsight base role for cat 8 (3 inside <think>, else 0)
            bc = c.copy()
            if np.any(bc == 8):
                # Re-run with empty canon match check? Even simpler: check where <think> spans are via tag_session_slice on prefix or role:
                # Actually tag_session_slice sets 3 on is_think and 0 on tool_response; only assistant turns have 3!
                sh_pos = np.flatnonzero(arr == tagger.sh_id)
                eots = np.flatnonzero(arr == tagger.eot_id)
                bc[bc == 8] = 0
                ep = 0
                for p in sh_pos:
                    p = int(p)
                    if tagger._match_role(arr, p, tagger.asst_ids, tagger.eh_id):
                        cs = p + 2 + len(tagger.asst_ids)
                        while ep < len(eots) and eots[ep] < cs:
                            ep += 1
                        q = int(eots[ep]) if ep < len(eots) else (len(arr) - 1)
                        if q >= cs:
                            sl = c[cs:q + 1]
                            m8 = (sl == 8)
                            if np.any(m8):
                                bc_sl = bc[cs:q + 1]
                                bc_sl[m8] = 3
            ids_l.append(arr)
            cats_l.append(c)
            bcats_l.append(bc)
        return ids_l, cats_l, bcats_l

    tr_ids, tr_cats, tr_bcats = _enc_list(train_texts)
    sub_enc = {sub: _enc_list(docs_s) for sub, docs_s in sub_docs.items()}

    T_seq = P1.T_SEQ_ABL
    pr_pack = prepack_bpb_exact_windows(ctok, probe_texts, T_seq, super_batch=8)
    va_pack = prepack_bpb_exact_windows(ctok, val_texts, T_seq, super_batch=8)

    print(
        f"[wave5_bundle] ready in {time.perf_counter()-t0:.1f}s | pr_wins={len(pr_pack[0])} va_wins={len(va_pack[0])}",
        flush=True,
    )
    return {
        "ctok": ctok,
        "tagger": tagger,
        "tr_ids": tr_ids,
        "tr_cats": tr_cats,
        "tr_bcats": tr_bcats,
        "train_res": train_res,
        "train_repos": train_repos,
        "sub_enc": sub_enc,
        "weights_v2": weights_v2,
        "weights_v3": weights_v3,
        "pr_pack": pr_pack,
        "va_pack": va_pack,
    }


def build_extra_windows_w5(
    bundle: dict,
    extra_mode: str,
    eval_iso_bos: bool,
    wincopy_mode: str,
    T: int,
    warm: int,
    seed: int,
    max_wins: int = 96,
):
    ctok = bundle["ctok"]
    canon_lut = bundle["tagger"].canon_lut
    bos_id, eos_id = ctok.bos_id, ctok.eos_id
    weights = bundle["weights_v3"] if extra_mode == "v3_clean" else bundle["weights_v2"]
    sched = []
    for sub, w in weights:
        if bundle["sub_enc"].get(sub) and len(bundle["sub_enc"][sub][0]) > 0:
            sched.extend([sub] * int(w))
    if not sched:
        return []

    rng = np.random.default_rng(seed + 7717)
    cursors = {sub: 0 for sub, _ in weights}
    perms = {sub: rng.permutation(len(bundle["sub_enc"][sub][0])) for sub, _ in weights if len(bundle["sub_enc"][sub][0]) > 0}
    wins = []

    if extra_mode == "v2_exact":
        p_ids = np.full(T, bos_id, dtype=np.int64)
        p_cats = np.zeros(T, dtype=np.uint8)
        p_elig = np.zeros(T, dtype=bool)
        p_pos = 0
        doc_seq = 0
        step_i = 0
        while len(wins) < max_wins and step_i < 2000:
            sub = sched[step_i % len(sched)]
            step_i += 1
            ids_l, cats_l, bcats_l = bundle["sub_enc"][sub]
            idx = int(perms[sub][cursors[sub] % len(ids_l)])
            cursors[sub] += 1
            ids = ids_l[idx]
            cats = cats_l[idx]
            bcats = bcats_l[idx]
            L = len(ids)
            doc_seq += 1
            if L >= T:
                phase = ((seed * 0.173 + doc_seq * _GOLDEN) % 1.0)
                off = int(phase * (L - T))
                if eval_iso_bos and off > 0 and int(ids[off]) != bos_id:
                    wi = np.empty(T, dtype=np.int64)
                    wi[0] = bos_id
                    seg_i = ids[off:off + T - 1]
                    seg_c = cats[off:off + T - 1]
                    if wincopy_mode != "none":
                        seg_c = retag_window_cats(seg_i, seg_c, bcats[off:off + T - 1], canon_lut, wincopy_mode)
                    wi[1:] = seg_i
                    wc = np.zeros(T, dtype=np.uint8)
                    we = np.zeros(T, dtype=bool)
                    sf = min(warm, off)
                    wc[1 + sf:] = seg_c[sf:]
                    we[1 + sf:] = True
                else:
                    wi = ids[off:off + T].copy()
                    seg_c = cats[off:off + T]
                    if off > 0 and wincopy_mode != "none":
                        seg_c = retag_window_cats(wi, seg_c, bcats[off:off + T], canon_lut, wincopy_mode)
                    wc = np.zeros(T, dtype=np.uint8)
                    we = np.zeros(T, dtype=bool)
                    sf = 0 if off == 0 else min(warm, off)
                    wc[sf:] = seg_c[sf:]
                    we[sf:] = True
                wins.append((wi, wc, we))
            else:
                need = L + 1
                if p_pos > 0 and p_pos + need > T:
                    T._pad_tail_2048(p_ids, p_pos, T, eos_id)
                    wins.append((p_ids, p_cats, p_elig))
                    p_ids = np.full(T, bos_id, dtype=np.int64)
                    p_cats = np.zeros(T, dtype=np.uint8)
                    p_elig = np.zeros(T, dtype=bool)
                    p_pos = 0
                if p_pos + L <= T:
                    p_ids[p_pos:p_pos + L] = ids
                    p_cats[p_pos:p_pos + L] = cats
                    p_elig[p_pos:p_pos + L] = True
                    p_pos += L
                    if p_pos < T:
                        p_ids[p_pos] = eos_id
                        p_pos += 1
    else:
        S = max(1, T // 2)
        K_BINS = 4
        bins = [[np.full(T, bos_id, dtype=np.int64), np.zeros(T, dtype=np.uint8), np.zeros(T, dtype=bool), 0] for _ in range(K_BINS)]
        doc_seq = 0
        step_i = 0
        while len(wins) < max_wins and step_i < 2000:
            sub = sched[step_i % len(sched)]
            step_i += 1
            ids_l, cats_l, bcats_l = bundle["sub_enc"][sub]
            idx = int(perms[sub][cursors[sub] % len(ids_l)])
            cursors[sub] += 1
            ids = ids_l[idx]
            cats = cats_l[idx]
            bcats = bcats_l[idx]
            L = len(ids)
            doc_seq += 1
            if L >= T:
                n_win = (L - T + S - 1) // S + 1
                p_head = max(0.20, 1.0 / float(n_win))
                u1 = ((seed * 0.173 + doc_seq * _GOLDEN) % 1.0)
                u2 = ((seed * 0.317 + doc_seq * 0.7548776662466927) % 1.0)
                L_crop = (T - 1) if eval_iso_bos else T
                if u1 < p_head or L == T:
                    off = 0
                else:
                    off = None
                    for att in range(4):
                        ph = (u2 + att * 0.25) % 1.0
                        cand = 1 + int(ph * max(1, L - L_crop))
                        cand = min(cand, L - L_crop)
                        sf_c = min(warm, cand)
                        c_sl = cats[cand + sf_c:cand + L_crop]
                        if np.any((c_sl == 6) | (c_sl == 7)):
                            off = cand
                            break
                    if off is None:
                        off = 0 if np.any((cats[:T] == 6) | (cats[:T] == 7)) else -1
                if off < 0:
                    continue
                if eval_iso_bos and off > 0 and int(ids[off]) != bos_id:
                    wi = np.empty(T, dtype=np.int64)
                    wi[0] = bos_id
                    seg_i = ids[off:off + T - 1]
                    seg_c = cats[off:off + T - 1]
                    if wincopy_mode != "none":
                        seg_c = retag_window_cats(seg_i, seg_c, bcats[off:off + T - 1], canon_lut, wincopy_mode)
                    wi[1:] = seg_i
                    wc = np.zeros(T, dtype=np.uint8)
                    we = np.zeros(T, dtype=bool)
                    sf = min(warm, off)
                    wc[1 + sf:] = seg_c[sf:]
                    we[1 + sf:] = True
                else:
                    wi = ids[off:off + T].copy()
                    seg_c = cats[off:off + T]
                    if off > 0 and wincopy_mode != "none":
                        seg_c = retag_window_cats(wi, seg_c, bcats[off:off + T], canon_lut, wincopy_mode)
                    wc = np.zeros(T, dtype=np.uint8)
                    we = np.zeros(T, dtype=bool)
                    sf = 0 if off == 0 else min(warm, off)
                    wc[sf:] = seg_c[sf:]
                    we[sf:] = True
                wins.append((wi, wc, we))
            else:
                if not np.any((cats == 6) | (cats == 7)):
                    continue
                need = L + 1
                best_k = -1
                best_rem = T + 1
                for k_i in range(K_BINS):
                    pos_k = bins[k_i][3]
                    if pos_k + L <= T:
                        rem = T - (pos_k + min(need, T - pos_k))
                        if rem < best_rem:
                            best_rem = rem
                            best_k = k_i
                if best_k < 0:
                    best_k = max(range(K_BINS), key=lambda k_i: bins[k_i][3])
                    b_ids, b_cats, b_elig, b_pos = bins[best_k]
                    T._pad_tail_2048(b_ids, b_pos, T, eos_id)
                    wins.append((b_ids, b_cats, b_elig))
                    bins[best_k] = [np.full(T, bos_id, dtype=np.int64), np.zeros(T, dtype=np.uint8), np.zeros(T, dtype=bool), 0]
                b_ids, b_cats, b_elig, b_pos = bins[best_k]
                b_ids[b_pos:b_pos + L] = ids
                b_cats[b_pos:b_pos + L] = cats
                b_elig[b_pos:b_pos + L] = True
                b_pos += L
                if b_pos < T:
                    b_ids[b_pos] = eos_id
                    b_pos += 1
                bins[best_k][3] = b_pos
                if T - b_pos < 48:
                    T._pad_tail_2048(b_ids, b_pos, T, eos_id)
                    wins.append((b_ids, b_cats, b_elig))
                    bins[best_k] = [np.full(T, bos_id, dtype=np.int64), np.zeros(T, dtype=np.uint8), np.zeros(T, dtype=bool), 0]
    return wins


def slice_primary_doc_w5(
    ids: np.ndarray,
    cats: np.ndarray,
    bcats: np.ndarray,
    T_seq: int,
    u_qmc: float,
    warm: int,
    bos_id: int,
    eos_id: int,
    canon_lut: np.ndarray,
    eval_iso_bos: bool,
    wincopy_mode: str,
    prim_crop: str,
):
    L = len(ids)
    if L <= T_seq:
        out_i = np.full(T_seq, bos_id, dtype=np.int64)
        out_c = np.zeros(T_seq, dtype=np.uint8)
        out_e = np.zeros(T_seq, dtype=bool)
        out_i[:L] = ids
        out_c[:L] = cats
        out_e[:L] = True
        T._pad_tail_2048(out_i, L, T_seq, eos_id)
        return out_i, out_c, out_e

    L_crop = (T_seq - 1) if eval_iso_bos else T_seq
    S = max(1, L_crop // 2)
    cands = []
    lo = 0
    while True:
        hi = min(L, lo + L_crop)
        if hi - lo < L_crop:
            lo = max(0, L - L_crop)
            hi = lo + L_crop
        if not cands or cands[-1][0] != lo:
            cands.append((lo, hi))
        if hi >= L:
            break
        lo += S
    n_win = len(cands)

    if prim_crop == "prop_args_w1" and n_win >= 2:
        p0 = 1.0 / float(n_win)
        if u_qmc < p0:
            a, _ = cands[0]
        else:
            u_rem = (u_qmc - p0) / max(1e-9, 1.0 - p0)
            act_as = []
            act_ws = []
            for k in range(1, n_win):
                ca, cb = cands[k]
                c_sl = cats[ca + warm:cb]
                ac = int(np.sum((c_sl == 6) | (c_sl == 7)))
                if ac > 0:
                    act_as.append(ca)
                    act_ws.append(float(ac))
            if not act_as:
                a = 0
            else:
                mean_ac = sum(act_ws) / len(act_ws)
                probs = np.array([cw + 0.15 * mean_ac for cw in act_ws], dtype=np.float64)
                probs /= probs.sum()
                cdf = np.cumsum(probs)
                pick = min(len(act_as) - 1, int(np.searchsorted(cdf, u_rem, side="right")))
                a = act_as[pick]
    elif prim_crop in ("nodump_ge3", "nodump_ge2"):
        min_nw = 2 if prim_crop == "nodump_ge2" else 3
        if n_win >= min_nw:
            p0 = 1.0 / float(n_win)
            if u_qmc < p0:
                a, _ = cands[0]
            else:
                active_crops = []
                for k in range(1, n_win):
                    ca, cb = cands[k]
                    c_sl = cats[ca + warm:cb]
                    if np.any((c_sl == 6) | (c_sl == 7)):
                        active_crops.append(ca)
                if not active_crops:
                    a = 0 if prim_crop == "nodump_ge2" else cands[1 + (int(u_qmc * n_win) % max(1, n_win - 1))][0]
                else:
                    u_rem = (u_qmc - p0) / max(1e-9, 1.0 - p0)
                    a = active_crops[int(u_rem * len(active_crops)) % len(active_crops)]
        else:
            a, _ = cands[int(u_qmc * n_win) % n_win]
    else:
        a, _ = cands[int(u_qmc * n_win) % n_win]

    if a == 0 or not eval_iso_bos or int(ids[a]) == bos_id:
        b = min(L, a + T_seq)
        out_i = ids[a:b].copy()
        seg_c = cats[a:b]
        if a > 0 and wincopy_mode != "none":
            seg_c = retag_window_cats(out_i, seg_c, bcats[a:b], canon_lut, wincopy_mode)
        out_c = np.zeros(T_seq, dtype=np.uint8)
        out_e = np.zeros(T_seq, dtype=bool)
        if a == 0:
            out_c[:] = seg_c
            out_e[:] = True
        else:
            out_c[warm:] = seg_c[warm:]
            out_e[warm:] = True
        return out_i, out_c, out_e

    # Eval-isomorphic cropped window: [bos_id] + ids[a : a + T_seq - 1]
    out_i = np.empty(T_seq, dtype=np.int64)
    out_i[0] = bos_id
    seg_i = ids[a:a + T_seq - 1]
    seg_c = cats[a:a + T_seq - 1]
    if wincopy_mode != "none":
        seg_c = retag_window_cats(seg_i, seg_c, bcats[a:a + T_seq - 1], canon_lut, wincopy_mode)
    out_i[1:] = seg_i
    out_c = np.zeros(T_seq, dtype=np.uint8)
    out_e = np.zeros(T_seq, dtype=bool)
    sf = min(warm, a)
    out_c[1 + sf:] = seg_c[sf:]
    out_e[1 + sf:] = True
    return out_i, out_c, out_e


def run_wave5_arm(name: str, seed: int, cfg: dict, bundle: dict):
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

    warm = 16
    extra_mode = cfg.get("extra_mode", "v3_clean")
    eval_iso_bos = cfg.get("eval_iso_bos", False)
    wincopy_mode = cfg.get("wincopy_mode", "none")
    prim_crop = cfg.get("prim_crop", "uniform")
    ex_wins = build_extra_windows_w5(
        bundle, extra_mode, eval_iso_bos, wincopy_mode, T_seq, warm, seed, max_wins=96
    )
    ex_cursor = 0

    anneal_start = cfg.get("anneal_start", 0.60)
    anneal_min = cfg.get("anneal_min", 0.04)
    anneal_min_dead = cfg.get("anneal_min_dead", 0.02)
    anneal_min_src = cfg.get("anneal_min_src", 0.08)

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
                d_idx = int(prim_order[prim_cursor % len(prim_order)])
                prim_cursor += 1
                ids_2d[j], cats_2d[j], elig_2d[j] = slice_primary_doc_w5(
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


_W5_B = None
_W5_ARMS = None


def _worker_w5(seed: int):
    import torch
    torch.set_num_threads(1)
    out = []
    for name, cfg in _W5_ARMS:
        out.append((name, run_wave5_arm(name, seed, cfg, _W5_B)))
    return seed, out


def main():
    global _W5_B, _W5_ARMS
    _W5_B = build_wave5_bundle()
    base = dict(
        extra_mode="v3_clean",
        prim_crop="nodump_ge3",
        anneal_start=0.55,
        anneal_min=0.02,
        anneal_min_dead=0.01,
        anneal_min_src=0.04,
    )
    _W5_ARMS = [
        ("E0_w4_winner_ctrl", {**base, "eval_iso_bos": False}),
        ("E1_nodump_ge2", {**base, "prim_crop": "nodump_ge2", "eval_iso_bos": False}),
        ("E2_eval_iso_bos", {**base, "prim_crop": "nodump_ge2", "eval_iso_bos": True}),
        ("E3a_bos_wincopy_args", {**base, "prim_crop": "nodump_ge2", "eval_iso_bos": True, "wincopy_mode": "args_only"}),
        ("E3b_bos_wincopy_full", {**base, "prim_crop": "nodump_ge2", "eval_iso_bos": True, "wincopy_mode": "full"}),
        ("E4_bos_prop_args_w1", {**base, "prim_crop": "prop_args_w1", "eval_iso_bos": True}),
        ("E5_bos_wcargs_prop", {**base, "prim_crop": "prop_args_w1", "eval_iso_bos": True, "wincopy_mode": "args_only"}),
    ]
    seeds = [1337, 2027, 3141]
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=3) as pool:
        seed_outs = pool.map(_worker_w5, seeds)

    by_arm = collections.defaultdict(dict)
    for seed, res_list in seed_outs:
        for name, (r_b, c_b) in res_list:
            by_arm[name][seed] = (r_b, c_b)

    print("\n=== WAVE-5 3-SEED UNSEEN-REPO SUMMARY (nanotb/bpb.py-exact eval, vs E0_w4_winner_ctrl) ===", flush=True)
    c_raws = [by_arm["E0_w4_winner_ctrl"][s][0] for s in seeds]
    c_cals = [by_arm["E0_w4_winner_ctrl"][s][1] for s in seeds]
    cm_r, cm_c = float(np.mean(c_raws)), float(np.mean(c_cals))
    for name, _ in _W5_ARMS:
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
