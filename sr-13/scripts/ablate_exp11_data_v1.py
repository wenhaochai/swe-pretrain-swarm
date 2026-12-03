#!/usr/bin/env python3
"""Paired 2-seed unseen-repo /data/train ablation for sr-13/exp11 on frozen data_ref v1 trunk.
STRICT COMPLIANCE: Reads ONLY /data/train (and /data/train/extra). Zero evaluation split access.
"""
import collections
import json
import math
import os
import re
import sys
import tempfile
import time

os.environ["TMPDIR"] = "/tmp"
tempfile.tempdir = "/tmp"

sys.path.insert(0, "/workspace/exp10_data_ref_v1_ctrl15")
import numpy as np
import pyarrow as pa
import torch
import torch.nn.functional as F

import lexical as LEX
import model as M
import optim_zero1 as OZ
import train as TR

ISO_CAMEL_COPY_BPE_PAT = (
    r'[\r\n]+ *\p{N}{1,6}\t|'
    r'(?:\\\\[nrt])+[\t ]*|(?:\\[nrt])+[\t ]*|'
    r' ?(?:\\\\["\'\\])+[^\s\\\p{L}\p{N}"]*| ?(?:\\["\'\\])+[^\s\\\p{L}\p{N}"]*|\\u[0-9a-fA-F]{4}|'
    r'(?:\'s|\'t|\'re|\'ve|\'m|\'ll|\'d)|'
    r'[^\r\n\t"\p{L}\p{N}\\]?(?:\p{Lu}+(?=\p{Lu}\p{Ll})|\p{Lu}?\p{Ll}+|\p{L}+)|\p{N}{1,3}|'
    r' ?[^\s\\\p{L}\p{N}]+|\\+|[\r\n]+[\t ]*|\t+| +|\s+'
)


def load_mini_corpus(train_dir="/data/train", n_train=260, n_eval=40, seed=20261203):
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    recs = []
    with pa.input_stream(os.path.join(train_dir, "sessions.jsonl.gz"), compression="gzip", buffer_size=8 << 20) as s:
        while len(recs) < 1600:
            chunk = s.read(16 << 20)
            if not chunk:
                break
            lines = chunk.split(b"\n")[:-1]
            for ln in lines:
                if not ln:
                    continue
                try:
                    obj = json.loads(ln)
                except Exception:
                    continue
                txt = obj.get("text", "")
                rk = obj.get("repo_key") or obj.get("repo") or ""
                res = 1 if obj.get("resolved") in (True, 1) else (0 if obj.get("resolved") in (False, 0) else -1)
                if len(txt) >= 4000 and rk and "<tool_call>" in txt:
                    recs.append((rk, res, txt))
                    if len(recs) >= 1600:
                        break

    by_repo = collections.defaultdict(list)
    for idx, (rk, res, txt) in enumerate(recs):
        by_repo[rk].append((res, txt))

    repos = sorted(by_repo.keys())
    rng.shuffle(repos)
    eval_docs = []
    eval_repos = set()
    for rk in repos:
        r1 = [txt for (res, txt) in by_repo[rk] if res == 1 and 8000 <= len(txt) <= 120000]
        if r1 and len(eval_docs) < n_eval:
            eval_docs.append((rk, 1, r1[0]))
            eval_repos.add(rk)

    train_docs = []
    for rk in repos:
        if rk in eval_repos:
            continue
        for res, txt in by_repo[rk][:3]:
            train_docs.append((rk, res, txt))
            if len(train_docs) >= n_train:
                break
        if len(train_docs) >= n_train:
            break

    # Load a small pool of extra sessions (same-agent 'a' + normalized 'b5' + normalized 'c11') excluding eval_repos
    extra_docs = []
    re_bash_name = re.compile(r'("name"\s*:\s*)"bash"')
    for sub, mode in (("a", "raw"), ("b5", "thinkwrap"), ("c11", "c_norm")):
        gz = os.path.join(train_dir, "extra", sub, "sessions.jsonl.gz")
        if not os.path.isfile(gz):
            continue
        with pa.input_stream(gz, compression="gzip", buffer_size=4 << 20) as s:
            buf = s.read(12 << 20)
        cnt = 0
        for ln in buf.split(b"\n")[:-1]:
            if not ln:
                continue
            try:
                obj = json.loads(ln)
            except Exception:
                continue
            if obj.get("resolved") not in (1, True):
                continue
            rk = obj.get("repo_key") or obj.get("repo") or ""
            if rk in eval_repos:
                continue
            txt = obj.get("text") or ""
            if "<tool_call>" not in txt or len(txt) < 4000:
                continue
            if mode == "c_norm":
                txt = re_bash_name.sub(r'\1"execute_bash"', txt)
                txt = txt.replace("<tool_response>OBSERVATION:\n", "<tool_response>")
            elif mode == "thinkwrap" and "<think>" not in txt:
                txt = re.sub(
                    r"(<\|start_header_id\|>assistant<\|end_header_id\|>\n)([^<]+?)(<tool_call>)",
                    lambda m: f"{m.group(1)}<think>\n{m.group(2).strip()}\n</think>\n{m.group(3)}",
                    txt,
                )
            extra_docs.append((sub, 1, txt))
            cnt += 1
            if cnt >= 24:
                break

    print(
        f"[corpus] loaded train={len(train_docs)} (res1={sum(x[1]==1 for x in train_docs)}, "
        f"res0={sum(x[1]==0 for x in train_docs)}), unseen_eval={len(eval_docs)}, extra={len(extra_docs)} "
        f"in {time.perf_counter()-t0:.2f}s",
        flush=True,
    )
    return train_docs, eval_docs, extra_docs


def fit_tok_from_texts(train_docs, vocab_size=8192, tc_frac=0.10, pat_str=M.ISO_HOMO_COPY_BPE_PAT):
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers

    texts = [t for (_, _, t) in train_docs]
    raw_bytes = sum(len(t) for t in texts)
    tc_budget = int(raw_bytes * float(tc_frac))
    tc_spans = []
    tc_b = 0
    if tc_budget > 0:
        while tc_b < tc_budget:
            added = False
            for s in texts:
                pos = 0
                while tc_b < tc_budget:
                    p0 = s.find("<tool_call>", pos)
                    if p0 < 0:
                        break
                    p1 = s.find("</tool_call>", p0 + 11)
                    if p1 < 0:
                        break
                    sp = s[p0 : p1 + 12]
                    tc_spans.append(sp)
                    tc_b += len(sp)
                    pos = p1 + 12
                    added = True
                if tc_b >= tc_budget:
                    break
            if not added:
                break

    specials = list(TR.CANONICAL_SPECIALS)
    sys_counts = collections.Counter()
    eot_s = "<|eot_id|>"
    hdr_s = M.SYSTEM_HEADER
    for s in texts[:80]:
        p_hdr = s.find(hdr_s, 0, 128)
        if p_hdr >= 0:
            b0 = p_hdr + len(hdr_s)
            b1 = s.find(eot_s, b0, b0 + 32768)
            if b1 > b0:
                body = s[b0:b1]
                if 128 <= len(body) <= 32768 and all(st not in body for st in specials):
                    sys_counts[body] += 1
    bodies = [bd for bd, n in sys_counts.most_common(2) if n >= 4]

    chunks = []
    for s in texts:
        sc = s
        for bd in bodies:
            sc = sc.replace(bd, "\n")
        for st in specials:
            sc = sc.replace(st, "\n")
        for j in range(0, len(sc), 4096):
            chunks.append(sc[j : j + 4096])
    chunks.extend(tc_spans)

    n_bpe = max(256, int(vocab_size) - len(specials) - len(bodies))
    tok = Tokenizer(models.BPE())
    from tokenizers import Regex
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(pat_str), behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    trainer = trainers.BpeTrainer(
        vocab_size=n_bpe,
        min_frequency=2,
        special_tokens=[],
        show_progress=False,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(chunks, trainer=trainer)
    u2b = TR._bytes_to_unicode()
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
    spec_map = {}
    for st in specials:
        spec_map[st] = nxt
        nxt += 1
    sys_map = {bd: nxt + j for j, bd in enumerate(bodies)}
    nxt += len(bodies)
    v_sz = min(max(int(vocab_size), nxt), 65535)
    bos_id = spec_map["<|begin_of_text|>"]
    eos_id = spec_map["<|end_of_text|>"]
    ctok = M.CopyTikTok(
        pat_str=pat_str,
        mergeable_ranks=mergeable_ranks,
        special_tokens=spec_map,
        system_bodies=sys_map,
        vocab_size=v_sz,
        bos_id=bos_id,
        eos_id=eos_id,
    )
    return ctok


def tokenize_and_tag(docs, ctok, tagger, max_toks=12288):
    items = []
    for rk, res, txt in docs:
        raw_ids = ctok.encode(txt)
        if len(raw_ids) > max_toks - 1:
            raw_ids = raw_ids[: max_toks - 1]
        ids = np.asarray(raw_ids + [ctok.eos_id], dtype=np.int64)
        cats = tagger.tag_session_slice(ids[:-1], 0, len(ids))
        items.append((rk, int(res), ids, cats))
    return items


@torch.no_grad()
def eval_unseen_bpb(model, eval_items, ctok, T=256):
    model.eval()
    W = model.lm_head.weight
    if model.head_surface_rows is not None and model.head_surface_rows.numel() > 0:
        W = LEX.compose_vocab(W, model.head_surface_rows)
    pb_lens = np.array([len(b) for b in ctok.pb], dtype=np.float64)
    S = T // 2
    nll_syn = 0.0
    nll_cpy = 0.0
    b_syn = 0.0
    b_cpy = 0.0
    win_buf = []
    meta_buf = []

    def _flush():
        nonlocal nll_syn, nll_cpy, b_syn, b_cpy
        if not win_buf:
            return
        ids_2d = np.stack(win_buf, axis=0)
        cu_np, mx, _, _ = M.doc_boundaries_and_pos_np(ids_2d, eos_id=ctok.eos_id)
        h = model.hidden(torch.from_numpy(ids_2d.reshape(-1)), torch.from_numpy(cu_np), mx)
        all_p, all_y, all_c = [], [], []
        for b_i, (p_idx, yy, cc) in enumerate(meta_buf):
            all_p.append(p_idx + b_i * T)
            all_y.append(yy)
            all_c.append(cc)
        p_cat = np.concatenate(all_p)
        y_cat = np.concatenate(all_y)
        c_cat = np.concatenate(all_c)
        lg = (h[torch.from_numpy(p_cat)] @ W.t()).float()
        losses = F.cross_entropy(lg, torch.from_numpy(y_cat), reduction="none").double().numpy()
        by_sub = pb_lens[y_cat]
        m6 = c_cat == 6
        m7 = c_cat == 7
        nll_syn += float(losses[m6].sum())
        b_syn += float(by_sub[m6].sum())
        nll_cpy += float(losses[m7].sum())
        b_cpy += float(by_sub[m7].sum())
        win_buf.clear()
        meta_buf.clear()

    for _, _, ids, cats in eval_items:
        n = len(ids)
        pos = 0
        prev = 0
        nw = 0
        while pos < n and nw < 12:
            end = min(n, pos + T)
            seg_ids = ids[pos:end]
            seg_cats = cats[pos:end]
            L = len(seg_ids)
            if L >= 2:
                sf = max(1, prev - pos)
                tc = seg_cats[sf:]
                rel = np.flatnonzero((tc == 6) | (tc == 7))
                if len(rel) > 0:
                    pad_ids = np.full(T, ctok.bos_id, dtype=np.int64)
                    pad_ids[:L] = seg_ids
                    if L < T:
                        pad_ids[L] = ctok.eos_id
                    p_idx = rel + sf - 1
                    y_idx = rel + sf
                    win_buf.append(pad_ids)
                    meta_buf.append((p_idx, seg_ids[y_idx], seg_cats[y_idx]))
                    if len(win_buf) >= 32:
                        _flush()
            prev = end
            nw += 1
            if end >= n:
                break
            pos += S
    _flush()
    ln2 = math.log(2.0)
    tot_bpb = (nll_syn + nll_cpy) / max(1.0, (b_syn + b_cpy) * ln2)
    syn_bpb = nll_syn / max(1.0, b_syn * ln2)
    cpy_bpb = nll_cpy / max(1.0, b_cpy * ln2)
    return tot_bpb, syn_bpb, cpy_bpb


def select_window(ids, cats, T, warm, rng, win_mode="blind", epoch=0, s_idx=0):
    n = len(ids)
    if n <= T:
        out_ids = np.full(T, -1, dtype=np.int64)
        out_cats = np.zeros(T, dtype=np.uint8)
        out_elig = np.zeros(T, dtype=bool)
        out_ids[:n] = ids
        out_cats[:n] = cats
        out_elig[:n] = True
        return out_ids, out_cats, out_elig
    if win_mode == "blind":
        S = max(1, T // 2)
        n_win = (n - T + S - 1) // S + 1
        w = (epoch + s_idx * 7) % n_win
        if w == 0:
            lo, sf = 0, 0
        elif w == n_win - 1:
            lo, sf = n - T, warm
        else:
            lo, sf = w * S, warm
    else:
        S = max(1, T // 4)
        starts = list(range(0, n - T, S)) + [n - T]
        c6_ps = np.concatenate([[0], np.cumsum(cats == 6, dtype=np.int64)])
        c7_ps = np.concatenate([[0], np.cumsum(cats == 7, dtype=np.int64)])
        ws = []
        for lo in starts:
            sf = 0 if lo == 0 else min(warm, lo)
            a = lo + sf
            b = lo + T
            denom = max(1, b - a)
            c6 = int(c6_ps[b] - c6_ps[a])
            c7 = int(c7_ps[b] - c7_ps[a])
            if win_mode == "tot_qmc":
                d = (c6 + c7) / denom
                ws.append((d + 0.02) ** 2.0)
            elif win_mode == "syn_qmc":
                d = (c6 + 0.15 * c7) / denom
                ws.append((d + 0.008) ** 1.75)
            else:
                ws.append(1.0)
        ws = np.asarray(ws, dtype=np.float64)
        ws /= ws.sum()
        u = ((s_idx * 0.6180339887498949) + epoch * 0.3819660112501051 + float(rng.random()) * 0.15) % 1.0
        idx = int(min(len(starts) - 1, np.searchsorted(np.cumsum(ws), u)))
        lo = starts[idx]
        sf = 0 if lo == 0 else min(warm, lo)

    out_ids = ids[lo : lo + T].copy()
    out_cats = np.zeros(T, dtype=np.uint8)
    out_elig = np.zeros(T, dtype=bool)
    out_cats[sf:] = cats[lo + sf : lo + T]
    out_elig[sf:] = True
    return out_ids, out_cats, out_elig


def run_arm(
    name,
    train_items,
    eval_items,
    extra_items,
    ctok,
    tagger,
    seed=101,
    steps=55,
    B=6,
    T=256,
    win_mode="blind",
    syn_pps=False,
    res0_synth_down=False,
    use_extra_norm=False,
    nonskip_cursor=False,
    late_res1_clean=False,
):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    warm = T // 4

    # Session sampling weights (within-corpus PPS)
    n_tr = len(train_items)
    s_weights = np.ones(n_tr, dtype=np.float64)
    s_weights_res1 = np.ones(n_tr, dtype=np.float64)
    for i, (_, res, ids, cats) in enumerate(train_items):
        if res == 0:
            s_weights[i] *= 0.16
            s_weights_res1[i] *= 0.0
        if syn_pps:
            c6 = float(np.sum(cats == 6))
            c7 = float(np.sum(cats == 7))
            rho = (c6 + 0.15 * c7) / max(1.0, float(len(ids)))
            mult = np.clip((rho + 0.008) / 0.025, 0.50, 2.20) ** 0.60
            s_weights[i] *= mult
            s_weights_res1[i] *= mult
    s_probs = s_weights / s_weights.sum()
    s_probs_res1 = (s_weights_res1 / s_weights_res1.sum()) if s_weights_res1.sum() > 0 else s_probs
    order = rng.choice(n_tr, size=max(n_tr * 3, steps * B * 2), replace=True, p=s_probs)
    order_res1 = rng.choice(n_tr, size=max(n_tr * 3, steps * B * 2), replace=True, p=s_probs_res1)

    cfg = dict(
        M.CONFIG,
        vocab=ctok.vocab_size,
        bos_id=ctok.bos_id,
        eos_id=ctok.eos_id,
        hidden=128,
        inter=256,
        layers=2,
        heads=2,
        kv_heads=1,
        head_dim=64,
        sliding_window_size=128,
        rel_extent=128,
        seq_len=T,
        loop_num_passes=1,
        loop_start=0,
        loop_end=2,
        n_layers_per_attn_res_block=1,
        full_attn_every=2,
        full_attn_offset=1,
        use_split_band=False,
    )
    device = torch.device("cpu")
    model = M.Inkling2Mini(cfg).to(device)
    model.init_weights(seed)
    surf_specials = (
        *ctok.special_tokens.values(),
        *getattr(ctok, "system_bodies", {}).values(),
        ctok.bos_id,
        ctok.eos_id,
    )
    srows = LEX.surface_rows(ctok.pb, tagger.canon_lut, specials=surf_specials).to(dtype=torch.long)
    model.surface_rows = srows
    model.head_surface_rows = srows
    LEX.zero_non_owner_(model.embed.weight.data, srows)
    LEX.zero_non_owner_(model.lm_head.weight.data, srows)

    opt = OZ.ShardedInklingMuonH(
        model, rank=0, world=1, horizon_b2=True, mom_warm_steps=20,
        emb_wd=1e-4, muon_wd=1e-4, head_wd=1e-4, head_row_eq=0.15,
    )

    prim_pos = 0
    ex_pos = 0
    for st in range(steps):
        t_frac = st / float(max(1, steps))
        # WSD LR schedule matching data_ref
        if st < 8:
            lr_m = (st + 1) / 8.0
        elif t_frac <= 0.78:
            lr_m = 1.0
        else:
            lr_m = max(0.02, 1.0 - (t_frac - 0.78) / 0.22)
        lr_cur = 0.022 * lr_m
        adam_lr = 0.009 * lr_m

        ids_2d = np.full((B, T), ctok.bos_id, dtype=np.int64)
        cats_2d = np.zeros((B, T), dtype=np.uint8)
        elig_2d = np.zeros((B, T), dtype=bool)

        p_extra = 0.0
        if extra_items:
            if use_extra_norm:
                if 0.06 <= t_frac <= 0.74:
                    p_extra = 0.25 * min(1.0, (0.74 - t_frac) / 0.18)
            else:
                if 0.25 <= t_frac <= 0.76:
                    p_extra = 0.20 * min(1.0, (0.76 - t_frac) / 0.18)

        for j in range(B):
            use_ex = (p_extra > 0.0) and (float(rng.random()) < p_extra)
            if use_ex:
                _, s_res, s_ids, s_cats = extra_items[ex_pos % len(extra_items)]
                ex_pos += 1
                w_ids, w_cats, w_elig = select_window(
                    s_ids, s_cats, T, warm, rng,
                    win_mode=("syn_qmc" if use_extra_norm else "blind"),
                    epoch=st // 20, s_idx=ex_pos,
                )
                if not nonskip_cursor:
                    prim_pos += 1
            else:
                cur_ord = order_res1 if (late_res1_clean and t_frac >= 0.72) else order
                idx_s = int(cur_ord[prim_pos % len(cur_ord)])
                prim_pos += 1
                _, s_res, s_ids, s_cats = train_items[idx_s]
                w_ids, w_cats, w_elig = select_window(
                    s_ids, s_cats, T, warm, rng, win_mode=win_mode, epoch=st // 25, s_idx=idx_s
                )
                if res0_synth_down and s_res == 0:
                    w_cats = np.where(w_cats == 6, 9, w_cats).astype(np.uint8)

            m_pad = w_ids < 0
            if np.any(m_pad):
                w_ids = np.where(m_pad, ctok.bos_id, w_ids)
            ids_2d[j] = w_ids
            cats_2d[j] = w_cats
            elig_2d[j] = w_elig

        tgt_flat, cat_flat, val_flat = TR.build_dense_targets(ids_2d, cats_2d, elig_2d, ctok.eos_id)
        cu_np, mx, _, _ = M.doc_boundaries_and_pos_np(ids_2d, eos_id=ctok.eos_id)

        p_cal = min(1.0, max(0.0, (t_frac - 0.65) / 0.20))
        if res0_synth_down:
            w6 = (1.0 - p_cal) * 1.55 + p_cal * 1.00
            w7 = (1.0 - p_cal) * 0.85 + p_cal * 1.00
            w9 = 0.20 * w6
        else:
            w6 = (1.0 - p_cal) * 1.24 + p_cal * 1.00
            w7 = (1.0 - p_cal) * 0.96 + p_cal * 1.00
            w9 = w6

        w_lut = torch.tensor([0.11, 0.04, 0.28, 0.20, 0.28, 0.36, w6, w7, 0.42, w9], dtype=torch.float32)
        ids_t = torch.from_numpy(ids_2d.reshape(-1))
        tgt_t = torch.from_numpy(tgt_flat)
        cat_t = torch.from_numpy(cat_flat).long()
        val_t = torch.from_numpy(val_flat).float()
        w_tot = w_lut.index_select(0, cat_t) * val_t

        opt.zero_grads()
        model.lm_head.weight.grad = None
        model.train()
        h = model.hidden(ids_t, torch.from_numpy(cu_np), mx)
        W = LEX.compose_vocab(model.lm_head.weight, model.head_surface_rows)
        lg = F.linear(h, W)
        ce = F.cross_entropy(lg, tgt_t, reduction="none")
        loss = (ce * w_tot).sum() / torch.clamp(w_tot.sum(), min=1.0)
        loss.backward()
        mom_cd = min(1.0, max(0.0, (t_frac - 0.78) / 0.22))
        opt.step(lr_cur, adam_lr, model.lm_head.weight.grad, [], mom_cd_frac=mom_cd)
        model.mark_weights_dirty()

    opt.sync_fp32_to_model()
    return eval_unseen_bpb(model, eval_items, ctok, T=T)


def main():
    import pickle
    torch.set_num_threads(2)
    cache_path = "/tmp/sr13_ablate_tok_v1.pkl"
    if os.path.isfile(cache_path):
        with open(cache_path, "rb") as f:
            pkg = pickle.load(f)
        ctok_ref, tag_ref, tr_ref, ev_ref, ex_ref_a, ex_ref_all = pkg["ref"]
        ctok_camel, tag_camel, tr_camel, ev_camel, ex_camel_all = pkg["camel"]
        print("[tok+tag] loaded cached tokenized corpus", flush=True)
    else:
        train_docs, eval_docs, extra_docs = load_mini_corpus()
        t0 = time.perf_counter()
        ctok_ref = fit_tok_from_texts(train_docs, vocab_size=4096, tc_frac=0.10, pat_str=M.ISO_HOMO_COPY_BPE_PAT)
        tag_ref = TR.ToolArgsTokenTagger(ctok_ref)
        for _, _, etxt in eval_docs[:10]:
            assert ctok_ref.decode(ctok_ref.encode(etxt)) == etxt
        tr_ref = tokenize_and_tag(train_docs, ctok_ref, tag_ref)
        ev_ref = tokenize_and_tag(eval_docs, ctok_ref, tag_ref)
        ex_ref_a = tokenize_and_tag([x for x in extra_docs if x[0] == "a"], ctok_ref, tag_ref)
        ex_ref_all = tokenize_and_tag(extra_docs, ctok_ref, tag_ref)

        ctok_camel = fit_tok_from_texts(train_docs, vocab_size=4096, tc_frac=0.45, pat_str=ISO_CAMEL_COPY_BPE_PAT)
        tag_camel = TR.ToolArgsTokenTagger(ctok_camel)
        for _, _, etxt in eval_docs[:10]:
            assert ctok_camel.decode(ctok_camel.encode(etxt)) == etxt
        tr_camel = tokenize_and_tag(train_docs, ctok_camel, tag_camel)
        ev_camel = tokenize_and_tag(eval_docs, ctok_camel, tag_camel)
        ex_camel_all = tokenize_and_tag(extra_docs, ctok_camel, tag_camel)
        with open(cache_path, "wb") as f:
            pickle.dump({
                "ref": (ctok_ref, tag_ref, tr_ref, ev_ref, ex_ref_a, ex_ref_all),
                "camel": (ctok_camel, tag_camel, tr_camel, ev_camel, ex_camel_all),
            }, f)
        print(f"[tok+tag] ref & camel fitted + tagged in {time.perf_counter()-t0:.2f}s", flush=True)

    arms = [
        ("A0_ctrl",          dict(tr=tr_ref, ev=ev_ref, ex=ex_ref_a, ctok=ctok_ref, tag=tag_ref, win_mode="blind",   syn_pps=False, res0_synth_down=False, use_extra_norm=False, nonskip_cursor=False, late_res1_clean=False)),
        ("A1b_tot_qmc",      dict(tr=tr_ref, ev=ev_ref, ex=ex_ref_a, ctok=ctok_ref, tag=tag_ref, win_mode="tot_qmc", syn_pps=False, res0_synth_down=False, use_extra_norm=False, nonskip_cursor=True,  late_res1_clean=False)),
        ("A1_syn_qmc_pps",   dict(tr=tr_ref, ev=ev_ref, ex=ex_ref_a, ctok=ctok_ref, tag=tag_ref, win_mode="syn_qmc", syn_pps=True,  res0_synth_down=False, use_extra_norm=False, nonskip_cursor=True,  late_res1_clean=False)),
        ("A2_res0_synth",    dict(tr=tr_ref, ev=ev_ref, ex=ex_ref_a, ctok=ctok_ref, tag=tag_ref, win_mode="blind",   syn_pps=False, res0_synth_down=True,  use_extra_norm=False, nonskip_cursor=False, late_res1_clean=True)),
        ("A3_tok_tc45_cml",  dict(tr=tr_camel, ev=ev_camel, ex=ex_camel_all[:len(ex_ref_a)], ctok=ctok_camel, tag=tag_camel, win_mode="blind", syn_pps=False, res0_synth_down=False, use_extra_norm=False, nonskip_cursor=False, late_res1_clean=False)),
        ("A4_extra_norm",    dict(tr=tr_ref, ev=ev_ref, ex=ex_ref_all, ctok=ctok_ref, tag=tag_ref, win_mode="blind", syn_pps=False, res0_synth_down=False, use_extra_norm=True,  nonskip_cursor=True,  late_res1_clean=False)),
        ("A5_stack_ref_tok", dict(tr=tr_ref, ev=ev_ref, ex=ex_ref_all, ctok=ctok_ref, tag=tag_ref, win_mode="syn_qmc", syn_pps=True, res0_synth_down=True,  use_extra_norm=True,  nonskip_cursor=True,  late_res1_clean=True)),
        ("A6_stack_all",     dict(tr=tr_camel, ev=ev_camel, ex=ex_camel_all, ctok=ctok_camel, tag=tag_camel, win_mode="syn_qmc", syn_pps=True, res0_synth_down=True, use_extra_norm=True, nonskip_cursor=True, late_res1_clean=True)),
    ]

    seeds = (101, 202)
    results = {}
    for name, kw in arms:
        t_a = time.perf_counter()
        vals = []
        for sd in seeds:
            tot, syn, cpy = run_arm(
                name,
                kw["tr"], kw["ev"], kw["ex"], kw["ctok"], kw["tag"],
                seed=sd,
                win_mode=kw["win_mode"],
                syn_pps=kw["syn_pps"],
                res0_synth_down=kw["res0_synth_down"],
                use_extra_norm=kw["use_extra_norm"],
                nonskip_cursor=kw["nonskip_cursor"],
                late_res1_clean=kw["late_res1_clean"],
            )
            vals.append((tot, syn, cpy))
        m_tot = sum(x[0] for x in vals) / len(vals)
        m_syn = sum(x[1] for x in vals) / len(vals)
        m_cpy = sum(x[2] for x in vals) / len(vals)
        results[name] = (vals, m_tot, m_syn, m_cpy)
        d_tot = m_tot - results["A0_ctrl"][1]
        d_syn = m_syn - results["A0_ctrl"][2]
        d_cpy = m_cpy - results["A0_ctrl"][3]
        print(
            f"[{name:16s}] s101={vals[0][0]:.5f} s202={vals[1][0]:.5f} | mean={m_tot:.5f} ({d_tot:+.5f}) "
            f"| syn={m_syn:.5f} ({d_syn:+.5f}) cpy={m_cpy:.5f} ({d_cpy:+.5f}) [{time.perf_counter()-t_a:.1f}s]",
            flush=True,
        )


if __name__ == "__main__":
    main()
