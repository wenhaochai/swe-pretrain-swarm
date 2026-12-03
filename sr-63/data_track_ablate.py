"""Fast paired-seed repo-disjoint CPU ablation harness on /data/train ONLY (0 /data/dev reads).

Tests Data + Tokenizer Track interventions on the exact /opt/start/data_ref/ Inkling2Mini + DualSurface +
ToolArgsTokenTagger + CopyTikTok stack, measuring honest byte-normalized unseen-repo val_bpb_tool_args
decomposed into total / synth / copy / ok-calls / err-calls.
"""
import argparse
import collections
import json
import math
import os
import re
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/opt/start/data_ref")
import lexical as LEX
import model as M
import train as T_ref

torch.set_num_threads(max(1, min(2, os.cpu_count() or 2)))

RE_TURN = re.compile(
    r'<\|start_header_id\|>(system|user|assistant|tool)<\|end_header_id\|>(.*?)(?=<\|eot_id\|>|$)',
    re.DOTALL,
)
RE_ERR = re.compile(
    r'(?:Error:|ERROR:|Traceback \(most recent|did not appear verbatim|is not unique|'
    r'No such file|SyntaxError|Command timed out|exit code [1-9]|returned non-zero|'
    r'Permission denied|not found in file|Multiple occurrences)',
    re.IGNORECASE,
)


def extract_repo_key(txt: str) -> str:
    h = T_ref._extract_repo_hash_str(txt)
    if h != 0:
        return f"rh_{h:016x}"
    m = re.search(r'/testbed/([a-zA-Z0-9_.-]+)', txt[:8192])
    return m.group(1) if m else ""


def load_repo_disjoint_split(train_dir: str, n_fit_docs: int = 240, n_val_docs: int = 36, seed: int = 2026):
    src_toks, src_offs = T_ref.load_source_tokens(train_dir)
    src_dec = T_ref.SourceDecoder(M.resolve_tokenizer_path())
    rng = np.random.default_rng(seed)
    lens = src_offs[:, 1] - src_offs[:, 0]
    # Pick medium-to-long sessions containing tool calls so both w=0 and w>=1 windows exist
    cand = np.flatnonzero((lens >= 4096) & (lens <= 48000))
    pick = rng.choice(cand, size=min(len(cand), n_fit_docs + n_val_docs + 120), replace=False)

    by_repo = collections.defaultdict(list)
    texts = {}
    for idx in pick:
        slo, shi = int(src_offs[idx, 0]), int(src_offs[idx, 1])
        s, _, _ = src_dec.decode_body(src_toks, slo, min(shi, slo + 8000))
        if "<tool_call>" not in s or '"arguments"' not in s:
            continue
        rk = extract_repo_key(s)
        if not rk:
            continue
        by_repo[rk].append(int(idx))
        texts[int(idx)] = s

    repos = sorted(by_repo.keys())
    rng.shuffle(repos)
    val_idxs = []
    fit_idxs = []
    val_repos = set()
    for rk in repos:
        if len(val_idxs) < n_val_docs:
            val_idxs.append(by_repo[rk][0])
            val_repos.add(rk)
        else:
            fit_idxs.extend(by_repo[rk])
            if len(fit_idxs) >= n_fit_docs:
                break
    fit_idxs = fit_idxs[:n_fit_docs]
    fit_texts = [texts[i] for i in fit_idxs]
    val_texts = [texts[i] for i in val_idxs]
    return fit_texts, val_texts, len(val_repos)


def fit_custom_tokenizer(
    fit_texts: list,
    target_vocab: int,
    pat_str: str,
    tc_frac: float = 0.10,
    strip_sys_bpe: bool = True,
    max_mb: float = 6.0,
) -> M.CopyTikTok:
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

    specials = list(T_ref.CANONICAL_SPECIALS)
    sys_counts = collections.Counter()
    for s in fit_texts[:128]:
        if s.startswith("<|begin_of_text|>"):
            s0 = s[len("<|begin_of_text|>"):]
        else:
            s0 = s
        if s0.startswith(M.SYSTEM_HEADER):
            b0 = len(M.SYSTEM_HEADER)
            b1 = s0.find("<|eot_id|>", b0, b0 + 32768)
            if b1 > b0:
                body = s0[b0:b1]
                if 128 <= len(body) <= 32768 and all(st not in body for st in specials):
                    sys_counts[body] += 1
    bodies = [b for b, n in sys_counts.most_common(4) if n >= 4]

    raw_budget = int(max_mb * 1024 * 1024)
    tc_budget = int(raw_budget * max(0.0, min(0.50, tc_frac)))

    chunks = []
    used = 0
    for s in fit_texts:
        sc = s
        if strip_sys_bpe:
            for bd in bodies:
                if bd in sc:
                    sc = sc.replace(bd, "\n")
        for st in specials:
            if st in sc:
                sc = sc.replace(st, "\n")
        for j in range(0, len(sc), 4096):
            ch = sc[j : j + 4096]
            chunks.append(ch)
            used += len(ch)
            if used >= raw_budget:
                break
        if used >= raw_budget:
            break

    if tc_budget > 0:
        tc_used = 0
        for s in fit_texts:
            p = 0
            while tc_used < tc_budget:
                p0 = s.find("<tool_call>", p)
                if p0 < 0:
                    break
                p1 = s.find("</tool_call>", p0 + 11)
                if p1 < 0:
                    break
                sp = s[p0 : p1 + 12]
                chunks.append(sp)
                tc_used += len(sp)
                p = p1 + 12
            if tc_used >= tc_budget:
                break

    n_bpe = max(256, int(target_vocab) - len(specials) - len(bodies))
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(pat_str), behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=n_bpe,
        min_frequency=2,
        special_tokens=[],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(chunks, trainer=trainer)

    u2b = T_ref._bytes_to_unicode()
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
    for sp in specials:
        special_map[sp] = nxt
        nxt += 1
    system_bodies = {bd: nxt + j for j, bd in enumerate(bodies)}
    nxt += len(bodies)
    vocab_size = min(max(int(target_vocab), nxt), 65535)
    if nxt < int(target_vocab):
        vocab_size = min(int(target_vocab), ((nxt + 127) // 128) * 128)

    ctok = M.CopyTikTok(
        pat_str=pat_str,
        mergeable_ranks=mergeable_ranks,
        special_tokens=special_map,
        system_bodies=system_bodies,
        vocab_size=vocab_size,
        bos_id=special_map["<|begin_of_text|>"],
        eos_id=special_map["<|end_of_text|>"],
    )
    # Roundtrip sanity check
    for s in fit_texts[:4]:
        ids = ctok.encode(s)
        assert ctok.decode(ids) == s, "Roundtrip failed!"
    return ctok


def compute_err_mask_for_doc(txt: str, ctok: M.CopyTikTok, ids: np.ndarray) -> np.ndarray:
    """Marks tokens inside assistant turns whose immediately following tool/user turn contains an error."""
    n = len(ids)
    err_mask = np.zeros(n, dtype=bool)
    turns = list(RE_TURN.finditer(txt))
    if not turns:
        return err_mask
    # Build char ranges of error-followed assistant turns
    err_spans = []
    for i, m in enumerate(turns):
        if m.group(1) == "assistant" and i + 1 < len(turns):
            nxt_role = turns[i + 1].group(1)
            nxt_body = turns[i + 1].group(2)
            if nxt_role in ("tool", "user") and RE_ERR.search(nxt_body[:2000]):
                err_spans.append((m.start(2), m.end(2)))
    if not err_spans:
        return err_mask
    offs = ctok.token_offsets(txt)
    if len(offs) != n:
        return err_mask
    s_arr = np.array([a for a, _ in err_spans], dtype=np.int64)
    e_arr = np.array([b for _, b in err_spans], dtype=np.int64)
    ends = np.array([b for _, b in offs], dtype=np.int64)
    j = np.searchsorted(s_arr, ends - 1, side="right") - 1
    err_mask = (j >= 0) & ((ends - 1) < e_arr[np.clip(j, 0, None)])
    return err_mask


def encode_corpus(texts: list, ctok: M.CopyTikTok, tagger: T_ref.ToolArgsTokenTagger, need_err: bool = False):
    docs = []
    for txt in texts:
        ids = ctok.encode_to_numpy(txt).astype(np.int64)
        cats = tagger.tag_session_slice(ids, 0, len(ids))
        em = compute_err_mask_for_doc(txt, ctok, ids) if need_err else np.zeros(len(ids), dtype=bool)
        docs.append((ids, cats, em))
    return docs


def build_proxy_model(ctok: M.CopyTikTok, tagger: T_ref.ToolArgsTokenTagger, seq_len: int, seed: int):
    cfg = dict(
        M.CONFIG,
        vocab=ctok.vocab_size,
        bos_id=ctok.bos_id,
        eos_id=ctok.eos_id,
        eot_id=ctok.special_tokens.get("<|eot_id|>", -1),
        layers=4,
        hidden=128,
        inter=384,
        heads=4,
        kv_heads=2,
        head_dim=32,
        sliding_window_size=128,
        d_rel=16,
        rel_extent=128,
        sconv_kernel_size=4,
        n_layers_per_attn_res_block=2,
        loop_start=1,
        loop_end=3,
        loop_num_passes=1,
        full_attn_every=2,
        full_attn_offset=1,
        use_split_band=False,
        use_smear=True,
        indep_head=True,
        sublayer_scale=True,
        seq_len=seq_len,
    )
    mdl = M.Inkling2Mini(cfg)
    mdl.init_weights(seed)
    surf_specials = (
        *ctok.special_tokens.values(),
        *getattr(ctok, "system_bodies", {}).values(),
        ctok.bos_id,
        ctok.eos_id,
    )
    srows = LEX.surface_rows(ctok.pb, tagger.canon_lut, specials=surf_specials).long()
    mdl.surface_rows = srows
    mdl.head_surface_rows = srows
    LEX.zero_non_owner_(mdl.embed.weight.data, srows)
    LEX.zero_non_owner_(mdl.lm_head.weight.data, srows)
    return mdl, srows


def sample_windows(docs, T: int, n_steps: int, batch_size: int, ctx_warmup: int, seed: int):
    """Deterministic CRN window stream (same doc/offset order across loss arms, proportional to doc bytes)."""
    rng = np.random.default_rng(seed)
    S = T // 2
    batches = []
    n_docs = len(docs)
    for st in range(n_steps):
        ids_b = np.full((batch_size, T), -1, dtype=np.int64)
        cats_b = np.zeros((batch_size, T), dtype=np.uint8)
        err_b = np.zeros((batch_size, T), dtype=bool)
        elig_b = np.zeros((batch_size, T), dtype=bool)
        for j in range(batch_size):
            d_idx = int(rng.integers(0, n_docs))
            ids, cats, em = docs[d_idx]
            n = len(ids)
            if n <= T:
                ids_b[j, :n] = ids
                cats_b[j, :n] = cats
                err_b[j, :n] = em
                elig_b[j, :n] = True
            else:
                n_win = (n - T + S - 1) // S + 1
                w = int(rng.integers(0, n_win))
                if w == 0:
                    lo, sf = 0, 0
                elif w == n_win - 1:
                    lo, sf = n - T, ctx_warmup
                else:
                    lo, sf = w * S, ctx_warmup
                ids_b[j] = ids[lo : lo + T]
                cats_b[j] = cats[lo : lo + T]
                err_b[j] = em[lo : lo + T]
                elig_b[j, sf:] = True
        batches.append((ids_b, cats_b, err_b, elig_b))
    return batches


@torch.no_grad()
def eval_unseen_bpb(mdl, ctok: M.CopyTikTok, val_docs, T: int):
    mdl.eval()
    with torch.inference_mode():
        W = LEX.compose_vocab(mdl.lm_head.weight, mdl.head_surface_rows).float()
        pb_lens = ctok.pb_lens
        S = T // 2
        tot_nll = tot_b = syn_nll = syn_b = cpy_nll = cpy_b = ok_nll = ok_b = err_nll = err_b = 0.0
        for ids, cats, em in val_docs:
            n = len(ids)
            if n < 2:
                continue
            pos = 0
            prev = 0
            nw = 0
            win_chunks = []
            win_meta = []
            off = 0
            while pos < n and nw < 6:
                end = min(n, pos + T)
                sl_ids = ids[pos:end]
                sl_cats = cats[pos:end]
                sl_em = em[pos:end]
                L = len(sl_ids)
                if L >= 2:
                    sf = max(1, prev - pos)
                    tc = sl_cats[sf:]
                    elig = np.flatnonzero((tc == 6) | (tc == 7))
                    if len(elig) > 0:
                        win_chunks.append(sl_ids)
                        win_meta.append((off, L, sf, elig, sl_ids, tc, sl_em))
                        off += L
                prev = end
                nw += 1
                if end >= n:
                    break
                pos += S
            if not win_chunks:
                continue
            cat_ids = torch.from_numpy(np.concatenate(win_chunks)).long()
            cu_list = [0]
            mx_L = 0
            for _, L, _, _, _, _, _ in win_meta:
                cu_list.append(cu_list[-1] + L)
                if L > mx_L:
                    mx_L = L
            cu = torch.tensor(cu_list, dtype=torch.int32)
            h_all = mdl.hidden(cat_ids, cu, mx_L).float()
            h_idx_all = []
            y_idx_all = []
            eb_all = []
            ec_all = []
            ee_all = []
            for base_off, L, sf, elig, sl_ids, tc, sl_em in win_meta:
                h_idx_all.append(base_off + elig + sf - 1)
                y_idx_all.append(base_off + elig + sf)
                eb_all.append(pb_lens[sl_ids[elig + sf]].astype(np.float64))
                ec_all.append(tc[elig])
                ee_all.append(sl_em[elig + sf])
            h_sel = h_all[torch.from_numpy(np.concatenate(h_idx_all)).long()]
            y_sel = cat_ids[torch.from_numpy(np.concatenate(y_idx_all)).long()]
            logits = h_sel @ W.t()
            nll = F.cross_entropy(logits, y_sel, reduction="none").double().numpy()
            eb = np.concatenate(eb_all)
            ec = np.concatenate(ec_all)
            ee = np.concatenate(ee_all)
            tot_nll += float(nll.sum()); tot_b += float(eb.sum())
            m6 = ec == 6
            if np.any(m6):
                syn_nll += float(nll[m6].sum()); syn_b += float(eb[m6].sum())
            m7 = ec == 7
            if np.any(m7):
                cpy_nll += float(nll[m7].sum()); cpy_b += float(eb[m7].sum())
            if np.any(ee):
                err_nll += float(nll[ee].sum()); err_b += float(eb[ee].sum())
            if np.any(~ee):
                ok_nll += float(nll[~ee].sum()); ok_b += float(eb[~ee].sum())
    ln2 = math.log(2.0)
    mdl.train()
    return {
        "bpb": tot_nll / (max(1.0, tot_b) * ln2),
        "syn": syn_nll / (max(1.0, syn_b) * ln2),
        "cpy": cpy_nll / (max(1.0, cpy_b) * ln2),
        "ok": ok_nll / (max(1.0, ok_b) * ln2),
        "err": err_nll / (max(1.0, err_b) * ln2) if err_b > 0 else 0.0,
        "arg_bytes": int(tot_b),
    }


def train_and_eval_arm(
    ctok: M.CopyTikTok,
    tagger: T_ref.ToolArgsTokenTagger,
    fit_docs,
    val_docs,
    *,
    T: int = 512,
    batch_size: int = 2,
    n_steps: int = 120,
    seed: int = 101,
    lr: float = 3.5e-3,
    w_tool: float = 0.11,
    w_sys: float = 0.04,
    w_user: float = 0.28,
    w_think: float = 0.20,
    w_reply: float = 0.28,
    w_shell: float = 0.36,
    w_args_synth: float = 1.24,
    w_args_copy: float = 0.96,
    w_copy_src: float = 0.42,
    anneal_start: float = 0.60,
    anneal_min: float = 0.15,
    anneal_min_dead: float = 0.15,
    anneal_min_src: float = 0.15,
    w_args_err: float = 1.0,
    ctx_warmup: int = 128,
    batches_override=None,
):
    torch.manual_seed(seed)
    mdl, srows = build_proxy_model(ctok, tagger, seq_len=T, seed=seed)
    opt = torch.optim.AdamW(mdl.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.02)
    batches = (
        batches_override
        if batches_override is not None
        else sample_windows(fit_docs, T, n_steps, batch_size, ctx_warmup, seed=seed + 9001)
    )

    w_dead_lut = torch.tensor([w_tool, w_sys, 0.0, w_think, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    w_ctx_lut = torch.tensor([0.0, 0.0, w_user, 0.0, w_reply, w_shell, 0.0, 0.0, 0.0], dtype=torch.float32)
    w_src_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, w_copy_src], dtype=torch.float32)
    w_syn_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=torch.float32)
    w_cpy_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=torch.float32)

    eos_id = ctok.eos_id
    bos_id = ctok.bos_id
    t0 = time.perf_counter()
    for step in range(n_steps):
        t_frac = step / max(1.0, float(n_steps - 1))
        # WSD LR (matches data_ref: warmup 10%, constant, linear decay last 22%)
        if t_frac < 0.08:
            lr_s = (step + 1) / max(1.0, 0.08 * n_steps)
        elif t_frac < 0.78:
            lr_s = 1.0
        else:
            lr_s = max(0.015, 1.0 - (t_frac - 0.78) / 0.22 * (1.0 - 0.015))
        for pg in opt.param_groups:
            pg["lr"] = lr * lr_s

        if t_frac <= anneal_start:
            af_dead = af_ctx = af_src = 1.0
        else:
            ap = min(1.0, max(0.0, (t_frac - anneal_start) / max(1e-6, 1.0 - anneal_start)))
            af_dead = 1.0 - (1.0 - anneal_min_dead) * ap
            af_ctx = 1.0 - (1.0 - anneal_min) * ap
            af_src = 1.0 - (1.0 - anneal_min_src) * ap
        p_cal = min(1.0, max(0.0, (t_frac - 0.65) / 0.20))
        w6 = (1.0 - p_cal) * w_args_synth + p_cal * 1.0
        w7 = (1.0 - p_cal) * w_args_copy + p_cal * 1.0

        ids_b, cats_b, err_b, elig_b = batches[step]
        ids_clean = np.where(ids_b < 0, bos_id, ids_b)
        tgt_flat, cat_tgt, valid_flat = T_ref.build_dense_targets(ids_clean, cats_b, elig_b, eos_id)
        err_tgt = np.roll(err_b, -1, axis=1).reshape(-1)
        cu_np, mx, _, _ = M.doc_boundaries_and_pos_np(ids_clean, eos_id=eos_id)

        ids_t = torch.from_numpy(ids_clean.reshape(-1)).long()
        cu_t = torch.from_numpy(cu_np).int()
        tgt_t = torch.from_numpy(tgt_flat).long()
        cat_t = torch.from_numpy(cat_tgt).long()
        val_t = torch.from_numpy(valid_flat).float()

        w_lut = af_dead * w_dead_lut + af_ctx * w_ctx_lut + af_src * w_src_lut + w6 * w_syn_lut + w7 * w_cpy_lut
        w_tok = w_lut.index_select(0, cat_t) * val_t
        if w_args_err != 1.0:
            is_err_arg = torch.from_numpy(err_tgt) & ((cat_t == 6) | (cat_t == 7))
            w_tok = torch.where(is_err_arg, w_tok * float(w_args_err), w_tok)

        opt.zero_grad(set_to_none=True)
        h = mdl.hidden(ids_t, cu_t, int(mx))
        W_head = LEX.compose_vocab(mdl.lm_head.weight, mdl.head_surface_rows)
        logits = h @ W_head.t()
        nll = F.cross_entropy(logits, tgt_t, reduction="none")
        loss = (nll * w_tok).sum() / w_tok.sum().clamp_min(1.0)
        loss.backward()
        # Keep non-owner DualSurface rows zeroed
        LEX.zero_non_owner_(mdl.embed.weight.grad, srows)
        LEX.zero_non_owner_(mdl.lm_head.weight.grad, srows)
        torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
        opt.step()
    dt = time.perf_counter() - t0
    res = eval_unseen_bpb(mdl, ctok, val_docs, T=T)
    res["sec"] = dt
    res["ms_step"] = 1000.0 * dt / n_steps
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["tok", "loss"], required=True)
    ap.add_argument("--steps", type=int, default=160)
    ap.add_argument("--seeds", type=str, default="101,202")
    ap.add_argument("--T", type=int, default=512)
    args = ap.parse_args()
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]

    t0 = time.time()
    fit_texts, val_texts, n_val_repos = load_repo_disjoint_split("/data/train", n_fit_docs=240, n_val_docs=36)
    print(f"Loaded repo-disjoint /data/train split: fit={len(fit_texts)}, val={len(val_texts)} ({n_val_repos} unseen repos) in {time.time()-t0:.1f}s", flush=True)

    PAT_O200K_COPY = (
        r'[\r\n]+ *\p{N}{1,6}\t|'
        r'(?:\\\\[nrt])+[\t ]*|(?:\\[nrt])+[\t ]*|'
        r' ?(?:\\\\["\'\\])+[^\s\\\p{L}\p{N}"]*| ?(?:\\["\'\\])+[^\s\\\p{L}\p{N}"]*|\\u[0-9a-fA-F]{4}|'
        r'[^\r\n\t"\p{L}\p{N}\\]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:\'s|\'t|\'re|\'ve|\'m|\'ll|\'d)?|'
        r'[^\r\n\t"\p{L}\p{N}\\]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:\'s|\'t|\'re|\'ve|\'m|\'ll|\'d)?|'
        r'\p{N}{1,3}|'
        r'"[:,] ["\{\[]|'
        r' ?[^\s\\\p{L}\p{N}]+|\\+|[\r\n]+[\t ]*|\t+| +|\s+'
    )
    PAT_O200K_KEYFRAME = (
        r'[\r\n]+ *\p{N}{1,6}\t|'
        r'(?:\\\\[nrt])+[\t ]*|(?:\\[nrt])+[\t ]*|'
        r' ?(?:\\\\["\'\\])+[^\s\\\p{L}\p{N}"]*| ?(?:\\["\'\\])+[^\s\\\p{L}\p{N}"]*|\\u[0-9a-fA-F]{4}|'
        r'(?:\{"|", ")\p{L}+(?:_\p{L}+){0,2}": ["\{\[]?|'
        r'"[:,] ["\{\[]|'
        r'[^\r\n\t"\p{L}\p{N}\\]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:\'s|\'t|\'re|\'ve|\'m|\'ll|\'d)?|'
        r'[^\r\n\t"\p{L}\p{N}\\]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:\'s|\'t|\'re|\'ve|\'m|\'ll|\'d)?|'
        r'\p{N}{1,3}|'
        r' ?[^\s\\\p{L}\p{N}]+|\\+|[\r\n]+[\t ]*|\t+| +|\s+'
    )
    PAT_SPACE_CAMEL = (
        r'[\r\n]+ *\p{N}{1,6}\t|'
        r'(?:\\\\[nrt])+[\t ]*|(?:\\[nrt])+[\t ]*|'
        r' ?(?:\\\\["\'\\])+[^\s\\\p{L}\p{N}"]*| ?(?:\\["\'\\])+[^\s\\\p{L}\p{N}"]*|\\u[0-9a-fA-F]{4}|'
        r'(?:\'s|\'t|\'re|\'ve|\'m|\'ll|\'d)|'
        r' ?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|'
        r' ?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|'
        r'\p{N}{1,3}|'
        r'"[:,] ["\{\[]|'
        r' ?[^\s\\\p{L}\p{N}]+|\\+|[\r\n]+[\t ]*|\t+| +|\s+'
    )
    PAT_SPACE_US_CAMEL = (
        r'[\r\n]+ *\p{N}{1,6}\t|'
        r'(?:\\\\[nrt])+[\t ]*|(?:\\[nrt])+[\t ]*|'
        r' ?(?:\\\\["\'\\])+[^\s\\\p{L}\p{N}"]*| ?(?:\\["\'\\])+[^\s\\\p{L}\p{N}"]*|\\u[0-9a-fA-F]{4}|'
        r'(?:\'s|\'t|\'re|\'ve|\'m|\'ll|\'d)|'
        r'[ _]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|'
        r'[ _]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|'
        r'\p{N}{1,3}|'
        r'"[:,] ["\{\[]|'
        r' ?[^\s\\\p{L}\p{N}]+|\\+|[\r\n]+[\t ]*|\t+| +|\s+'
    )
    PAT_CODE_DECOUPLED_CAMEL = (
        r'[\r\n]+ *\p{N}{1,6}\t|'
        r'(?:\\\\[nrt])+[\t ]*|(?:\\[nrt])+[\t ]*|'
        r' ?(?:\\\\["\'\\])+[^\s\\\p{L}\p{N}"]*| ?(?:\\["\'\\])+[^\s\\\p{L}\p{N}"]*|\\u[0-9a-fA-F]{4}|'
        r'(?:\'s|\'t|\'re|\'ve|\'m|\'ll|\'d)|'
        r'[^\r\n\t"\p{L}\p{N}\\./(\[\{:,\-=\'`]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|'
        r'[^\r\n\t"\p{L}\p{N}\\./(\[\{:,\-=\'`]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|'
        r'\p{N}{1,3}|'
        r'"[:,] ["\{\[]|'
        r' ?[^\s\\\p{L}\p{N}]+|\\+|[\r\n]+[\t ]*|\t+| +|\s+'
    )

    if args.suite == "tok":
        arms = [
            ("T0_ctrl_V8K",        dict(V=8192,  pat=M.ISO_HOMO_COPY_BPE_PAT,  tc=0.10, strip_sys=True)),
            ("T1_o200k_copy_V8K",  dict(V=8192,  pat=PAT_O200K_COPY,           tc=0.10, strip_sys=True)),
            ("T2_code_decoup_V8K", dict(V=8192,  pat=PAT_CODE_DECOUPLED_CAMEL, tc=0.10, strip_sys=True)),
            ("T3_space_camel_V8K", dict(V=8192,  pat=PAT_SPACE_CAMEL,          tc=0.10, strip_sys=True)),
            ("T4_space_us_V8K",    dict(V=8192,  pat=PAT_SPACE_US_CAMEL,       tc=0.10, strip_sys=True)),
            ("T5_ctrl_V4K",        dict(V=4096,  pat=M.ISO_HOMO_COPY_BPE_PAT,  tc=0.10, strip_sys=True)),
            ("T6_ctrl_V16K",       dict(V=16384, pat=M.ISO_HOMO_COPY_BPE_PAT,  tc=0.10, strip_sys=True)),
        ]
        base_bpb = None
        for name, cfg in arms:
            ctok = fit_custom_tokenizer(fit_texts, cfg["V"], cfg["pat"], cfg["tc"], cfg["strip_sys"])
            tagger = T_ref.ToolArgsTokenTagger(ctok)
            fit_docs = encode_corpus(fit_texts, ctok, tagger, need_err=False)
            val_docs = encode_corpus(val_texts, ctok, tagger, need_err=False)
            val_tot_b = sum(len(t.encode("utf-8")) for t in val_texts)
            val_tot_t = sum(len(d[0]) for d in val_docs)
            doc_bt = val_tot_b / max(1, val_tot_t)
            per_seed = []
            for sd in seeds:
                r = train_and_eval_arm(ctok, tagger, fit_docs, val_docs, T=args.T, n_steps=args.steps, seed=sd)
                per_seed.append(r)
            mean_bpb = float(np.mean([r["bpb"] for r in per_seed]))
            mean_syn = float(np.mean([r["syn"] for r in per_seed]))
            mean_cpy = float(np.mean([r["cpy"] for r in per_seed]))
            mean_ms = float(np.mean([r["ms_step"] for r in per_seed]))
            if base_bpb is None:
                base_bpb = [r["bpb"] for r in per_seed]
            deltas = [r["bpb"] - b for r, b in zip(per_seed, base_bpb)]
            wins = sum(1 for d in deltas if d < 0)
            print(
                f"{name:20s} | V={ctok.vocab_size:5d} docB/t={doc_bt:.3f} | "
                f"val_bpb={mean_bpb:.5f} (d={np.mean(deltas):+.5f}, {wins}/{len(seeds)}W) | "
                f"syn={mean_syn:.4f} cpy={mean_cpy:.4f} | {mean_ms:.1f}ms/st",
                flush=True,
            )
    else:
        ctok = fit_custom_tokenizer(fit_texts, 8192, M.ISO_HOMO_COPY_BPE_PAT, 0.10, True)
        tagger = T_ref.ToolArgsTokenTagger(ctok)
        fit_docs = encode_corpus(fit_texts, ctok, tagger, need_err=False)
        val_docs = encode_corpus(val_texts, ctok, tagger, need_err=False)
        # Pre-generate CRN batches per seed & ctx_warmup
        cw_quarter = args.T // 4
        cw_half = args.T // 2
        cw_eighth = args.T // 8
        batches_by = {}
        for cw in (cw_eighth, cw_quarter, cw_half):
            for sd in seeds:
                batches_by[(cw, sd)] = sample_windows(fit_docs, args.T, args.steps, 2, cw, seed=sd + 9001)

        arms = [
            ("L0_ctrl",            dict()),
            ("L1_target_pure_cool",dict(anneal_start=0.45, anneal_min=0.02, anneal_min_dead=0.00, anneal_min_src=0.05)),
            ("L2_low_dead_all",    dict(w_tool=0.04, w_think=0.10, w_copy_src=0.30, anneal_start=0.45, anneal_min=0.03, anneal_min_dead=0.01, anneal_min_src=0.05)),
            ("L3_synth_boost",     dict(w_args_synth=1.80, w_args_copy=0.85)),
            ("L4_combo_L2_synth",  dict(w_tool=0.04, w_think=0.10, w_copy_src=0.30, w_args_synth=1.70, w_args_copy=0.88, anneal_start=0.45, anneal_min=0.02, anneal_min_dead=0.00, anneal_min_src=0.05)),
            ("L5_ctx_warm_half",   dict(ctx_warmup=cw_half)),
            ("L6_ctx_warm_eighth", dict(ctx_warmup=cw_eighth)),
        ]
        base_bpb = None
        for name, kw in arms:
            cw = kw.get("ctx_warmup", cw_quarter)
            per_seed = []
            for sd in seeds:
                r = train_and_eval_arm(
                    ctok, tagger, fit_docs, val_docs, T=args.T, n_steps=args.steps, seed=sd,
                    batches_override=batches_by[(cw, sd)], **kw
                )
                per_seed.append(r)
            mean_bpb = float(np.mean([r["bpb"] for r in per_seed]))
            mean_syn = float(np.mean([r["syn"] for r in per_seed]))
            mean_cpy = float(np.mean([r["cpy"] for r in per_seed]))
            mean_ok  = float(np.mean([r["ok"]  for r in per_seed]))
            mean_err = float(np.mean([r["err"] for r in per_seed]))
            if base_bpb is None:
                base_bpb = [r["bpb"] for r in per_seed]
            deltas = [r["bpb"] - b for r, b in zip(per_seed, base_bpb)]
            wins = sum(1 for d in deltas if d < 0)
            print(
                f"{name:20s} | val_bpb={mean_bpb:.5f} (d={np.mean(deltas):+.5f}, {wins}/{len(seeds)}W) | "
                f"syn={mean_syn:.4f} cpy={mean_cpy:.4f} | ok={mean_ok:.4f} err={mean_err:.4f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
