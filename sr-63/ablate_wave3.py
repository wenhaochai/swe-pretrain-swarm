#!/usr/bin/env python3
"""2-seed unseen-repo CRN neural ablation for Wave-3 Data+Tok v3 (`exp16`).

Strictly reads ONLY `/data/train/sessions.jsonl.gz` (zero `/data/dev` reads).
Evaluates EVERY arm on IDENTICAL raw, un-elided unseen-repo `resolved=1` sessions
(`bytes=131460`, exact same split & seeds `(101, 202)` as `ablate_wave2_stack.py`
baseline `W4_stack_o200k_raw = 3.13236 BPB`).

Arms (all on top of `W4_stack_o200k_raw`: 3g Band-Safe Dead-Observation Elision
`line_align=0`, Scorer-Exact `<bos>` crop, Win-Local `7->6`, Weyl QMC windowing):
  V1_o200k_fix        : `strip_sys_bpe=0` + round-robin inner `<tool_call>` (`tc=0.25`) + `O200K_NLBRACE` (`L_strad=0`)
  V2_deadwt           : `W4` + dead-role loss weight trim (`w_tool=0.05, w_think=0.10, w_copy_src=0.48`)
  V3_lbrace32_keep_rb : 1-stage `PAT_HOMO_LBRACE128` (`m=32, f=4`, keeps `}}`) + `strip_sys_bpe=0` + RR `<tool_call>`
  V4_super85          : 2-stage `O200K_NLBRACE` (85%) + repo-dispersed Stage-2 SuperBPE (15%) under `PAT_HOMO_LBRACE128`
"""
import collections
import heapq
import json
import math
import os
import sys
import time
import numpy as np
import regex as re_u
import tiktoken
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers, Regex

sys.path.insert(0, "/opt/start/data_ref")
sys.path.insert(1, "/workspace")
sys.path.insert(2, "/task")
import model as M
import train as T_ref
import lexical as LEX
from nanotb import score as NSCORE
import ablate_wave2_stack as AW2

PAT_HOMO_LBRACE128 = "|".join([
    r"[\r\n]+ *\p{N}{1,6}\t",
    r"(?:\\\\[nrt])+",
    r"""\\\\["'\\]""",
    r"(?:\\[nrt])+",
    r"""\\["'\\/bf]|\\u[0-9a-fA-F]{4}""",
    r"[\r\n]+",
    r"\t+",
    r"[{\\]",
    r"[^\r\n\t\\{]{1,128}",
])

O200K_NLBRACE_PAT = (
    r"[\r\n]+ *\p{N}{1,6}\t|"
    r"(?:\\\\[nrt])+[\t ]*|(?:\\[nrt])+[\t ]*|"
    r" ?(?:\\\\[\"\x27\\])+[^\s\\\p{L}\p{N}\"{]*| ?(?:\\[\"\x27\\])+[^\s\\\p{L}\p{N}\"{]*|\\u[0-9a-fA-F]{4}|"
    r"[^\r\n\t\"\p{L}\p{N}\\{]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:\x27s|\x27t|\x27re|\x27ve|\x27m|\x27ll|\x27d)?|"
    r"[^\r\n\t\"\p{L}\p{N}\\{]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:\x27s|\x27t|\x27re|\x27ve|\x27m|\x27ll|\x27d)?|"
    r"\p{N}{1,3}|"
    r"\"[:,] [\"\[]|"
    r"[{\\]| ?[^\s\\\p{L}\p{N}{]+|\\+|[\r\n]+[\t ]*|\t+| +|\s+"
)


def train_stage2_fast(doc_chunks, enc_s1, id2bytes, mergeable_ranks, nxt, n_bpe, min_repo_df=3, min_freq=6, max_bytes=24):
    rx_lb = re_u.compile(PAT_HOMO_LBRACE128)
    valid_u8 = np.zeros(nxt, dtype=bool)
    for tid, bs in id2bytes.items():
        try:
            bs.decode("utf-8")
            if (
                bs not in (b"{", b"\\", b"\n", b"\r", b"\t")
                and not bs.startswith((b"\n", b"\r"))
                and b"}}" not in bs
            ):
                valid_u8[tid] = True
        except UnicodeDecodeError:
            pass

    ps_freq = {}
    ps_rmask = {}
    for doc_i, ch_list in enumerate(doc_chunks):
        rbit = 1 << (doc_i % 64)
        for ch, wt_mult in ch_list:
            for ps in rx_lb.findall(ch):
                if len(ps) >= 3 and ps[0] not in "{\r\n\t\\":
                    ps_freq[ps] = ps_freq.get(ps, 0) + wt_mult
                    ps_rmask[ps] = ps_rmask.get(ps, 0) | rbit

    uniq_ps = list(ps_freq.keys())
    enc_lists = enc_s1.encode_ordinary_batch(uniq_ps, num_threads=4)

    word_freq = {}
    word_rmask = {}
    for ps, tids in zip(uniq_ps, enc_lists):
        if len(tids) < 2:
            continue
        f_ps = ps_freq[ps]
        r_ps = ps_rmask[ps]
        cur = []
        for t in tids:
            if t < len(valid_u8) and valid_u8[t]:
                cur.append(t)
            else:
                if len(cur) >= 2:
                    tup = tuple(cur)
                    word_freq[tup] = word_freq.get(tup, 0) + f_ps
                    word_rmask[tup] = word_rmask.get(tup, 0) | r_ps
                cur = []
        if len(cur) >= 2:
            tup = tuple(cur)
            word_freq[tup] = word_freq.get(tup, 0) + f_ps
            word_rmask[tup] = word_rmask.get(tup, 0) | r_ps

    words = [list(w) for w in word_freq.keys()]
    freqs = [word_freq[w] for w in word_freq.keys()]
    rmasks = [word_rmask[w] for w in word_freq.keys()]

    pair_freq = collections.defaultdict(int)
    pair_docs = collections.defaultdict(set)
    for wi, w in enumerate(words):
        f = freqs[wi]
        for j in range(len(w) - 1):
            p = (w[j], w[j + 1])
            pair_freq[p] += f
            pair_docs[p].add(wi)

    heap = []
    for p, f in pair_freq.items():
        if f >= min_freq:
            ba, bb = id2bytes.get(p[0]), id2bytes.get(p[1])
            if ba is not None and bb is not None and len(ba) + len(bb) <= max_bytes and b"}}" not in (ba + bb):
                heapq.heappush(heap, (-f, p[0], p[1]))

    added = 0
    while heap and nxt < n_bpe:
        neg_f, a, b = heapq.heappop(heap)
        p = (a, b)
        cur_f = pair_freq.get(p, 0)
        if -neg_f != cur_f or cur_f < min_freq:
            continue
        wset = pair_docs.get(p)
        if not wset:
            continue
        rm = 0
        for wi in wset:
            rm |= rmasks[wi]
            if rm.bit_count() >= min_repo_df:
                break
        if rm.bit_count() < min_repo_df:
            pair_freq[p] = 0
            continue
        ab = id2bytes[a] + id2bytes[b]
        if len(ab) > max_bytes or b"}}" in ab or ab in mergeable_ranks:
            pair_freq[p] = 0
            continue

        new_id = nxt
        mergeable_ranks[ab] = new_id
        id2bytes[new_id] = ab
        nxt += 1
        added += 1

        affected = list(wset)
        pair_docs.pop(p, None)
        pair_freq.pop(p, None)
        touched_pairs = set()
        for wi in affected:
            w = words[wi]
            Lw = len(w)
            if Lw < 2:
                continue
            f = freqs[wi]
            nw = []
            j = 0
            while j < Lw:
                if j + 1 < Lw and w[j] == a and w[j + 1] == b:
                    if nw:
                        op = (nw[-1], a)
                        if op in pair_freq:
                            nf = pair_freq[op] - f
                            if nf <= 0:
                                pair_freq.pop(op, None); pair_docs.pop(op, None)
                            else:
                                pair_freq[op] = nf
                    if j + 2 < Lw:
                        op = (b, w[j + 2])
                        if op in pair_freq:
                            nf = pair_freq[op] - f
                            if nf <= 0:
                                pair_freq.pop(op, None); pair_docs.pop(op, None)
                            else:
                                pair_freq[op] = nf
                    if nw:
                        np_l = (nw[-1], new_id)
                        pair_freq[np_l] += f
                        pair_docs[np_l].add(wi)
                        touched_pairs.add(np_l)
                    nw.append(new_id)
                    j += 2
                else:
                    if nw and nw[-1] == new_id:
                        np_r = (new_id, w[j])
                        pair_freq[np_r] += f
                        pair_docs[np_r].add(wi)
                        touched_pairs.add(np_r)
                    nw.append(w[j])
                    j += 1
            words[wi] = nw

        for tp in touched_pairs:
            tf = pair_freq.get(tp, 0)
            if tf >= min_freq:
                ba, bb = id2bytes.get(tp[0]), id2bytes.get(tp[1])
                if ba is not None and bb is not None and len(ba) + len(bb) <= max_bytes and b"}}" not in (ba + bb):
                    heapq.heappush(heap, (-tf, tp[0], tp[1]))
    return nxt, added


def fit_tok_v3(fit_texts, target_vocab=4096, mode="o200k_fix", tc_frac=0.25, max_mb=6.0, s1_frac=0.85, sys_copies=None):
    specials = list(T_ref.CANONICAL_SPECIALS)
    sys_counts = collections.Counter()
    for s in fit_texts[:128]:
        s0 = s[len("<|begin_of_text|>"):] if s.startswith("<|begin_of_text|>") else s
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
    doc_chunks = [[] for _ in range(len(fit_texts))]
    used = 0
    seen_bd = collections.Counter()
    for di, s in enumerate(fit_texts):
        sc = s
        if sys_copies is not None:
            for bd in bodies:
                if bd in sc:
                    if seen_bd[bd] < int(sys_copies):
                        seen_bd[bd] += 1
                    else:
                        sc = sc.replace(bd, "\n")
        for st in specials:
            if st in sc:
                sc = sc.replace(st, "\n")
        for j in range(0, len(sc), 4096):
            ch = sc[j:j+4096]
            chunks.append(ch)
            doc_chunks[di].append((ch, 1))
            used += len(ch)
            if used >= raw_budget:
                break
        if used >= raw_budget:
            break

    if tc_budget > 0:
        per_doc_spans = []
        for di, s in enumerate(fit_texts):
            sp_list = []
            p = 0
            while True:
                p0 = s.find("<tool_call>", p)
                if p0 < 0:
                    break
                p1 = s.find("</tool_call>", p0 + 11)
                if p1 < 0:
                    break
                inner = s[p0 + 11 : p1]
                for st in specials:
                    if st in inner:
                        inner = inner.replace(st, "\n")
                sp_list.append(inner)
                p = p1 + 12
            if sp_list:
                per_doc_spans.append((di, sp_list))
        tc_used = 0
        rnd = 0
        while tc_used < tc_budget and per_doc_spans:
            any_added = False
            for di, sp_list in per_doc_spans:
                if rnd < len(sp_list):
                    sp = sp_list[rnd]
                    for k in range(0, len(sp), 4096):
                        chunks.append(sp[k:k+4096])
                    doc_chunks[di].append((sp, 2))
                    tc_used += len(sp)
                    any_added = True
                    if tc_used >= tc_budget:
                        break
            if not any_added:
                break
            rnd += 1

    n_bpe = max(256, int(target_vocab) - len(specials) - len(bodies))
    u2b = T_ref._bytes_to_unicode()

    if mode == "o200k_fix":
        pat_final = O200K_NLBRACE_PAT
        n_s1 = n_bpe
        s1_pat = pat_final
        max_len_s1, min_f_s1 = None, 2
    elif mode == "lbrace32_keep_rb":
        pat_final = PAT_HOMO_LBRACE128
        n_s1 = n_bpe
        s1_pat = pat_final
        max_len_s1, min_f_s1 = 32, 4
    elif mode == "super85":
        pat_final = PAT_HOMO_LBRACE128
        n_s1 = max(512, int(round(n_bpe * s1_frac)))
        s1_pat = O200K_NLBRACE_PAT
        max_len_s1, min_f_s1 = None, 2
    else:
        raise ValueError(mode)

    tok1 = Tokenizer(models.BPE())
    tok1.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(s1_pat), behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok1.decoder = decoders.ByteLevel()
    tr_kw = dict(vocab_size=n_s1, min_frequency=min_f_s1, special_tokens=[], initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    if max_len_s1 is not None:
        tr_kw["max_token_length"] = max_len_s1
    tok1.train_from_iterator(chunks, trainer=trainers.BpeTrainer(**tr_kw))

    rt1 = json.loads(tok1.to_str())
    mergeable_ranks = {bytes([b]): b for b in range(256)}
    id2bytes = {b: bytes([b]) for b in range(256)}
    nxt = 256
    for m in rt1["model"]["merges"]:
        if nxt >= n_s1:
            break
        a, b = m if isinstance(m, (list, tuple)) else m.split(" ")
        ab = bytes(u2b[c] for c in a) + bytes(u2b[c] for c in b)
        if ab not in mergeable_ranks:
            mergeable_ranks[ab] = nxt
            id2bytes[nxt] = ab
            nxt += 1

    if mode == "super85" and nxt < n_bpe:
        enc_s1 = tiktoken.Encoding(name="s1", pat_str=O200K_NLBRACE_PAT, mergeable_ranks=dict(mergeable_ranks), special_tokens={})
        nxt, _ = train_stage2_fast(
            doc_chunks, enc_s1, id2bytes, mergeable_ranks, nxt, n_bpe,
            min_repo_df=3, min_freq=6, max_bytes=24,
        )

    special_map = {}
    for sp in specials:
        special_map[sp] = nxt
        nxt += 1
    system_bodies = {bd: nxt + j for j, bd in enumerate(bodies)}
    nxt += len(bodies)
    vocab_size = min(max(int(target_vocab), nxt), 65535)
    if nxt < int(target_vocab):
        vocab_size = min(int(target_vocab), ((nxt + 127) // 128) * 128)
    return M.CopyTikTok(
        pat_str=pat_final,
        mergeable_ranks=mergeable_ranks,
        special_tokens=special_map,
        system_bodies=system_bodies,
        vocab_size=vocab_size,
        bos_id=special_map["<|begin_of_text|>"],
        eos_id=special_map["<|end_of_text|>"],
    )


def run_arm_wt(name, train_wins, val_texts, ctok, tagger, steps=50, bs=2, seeds=(101, 202), deadwt=False):
    t0 = time.time()
    T_len = len(train_wins[0][0])
    bpb_seeds = []
    v_bytes = 0
    for sd in seeds:
        torch.manual_seed(sd)
        mdl, srows = AW2.build_fast_proxy(ctok, tagger, seq_len=T_len, seed=sd)
        opt = torch.optim.AdamW(mdl.parameters(), lr=3.5e-3, weight_decay=0.02, betas=(0.9, 0.95))
        rng = np.random.default_rng(sd + 777)
        mdl.train()

        s0 = AW2.wsd_lr_integral_frac(0.35, 0.78, 0.05)
        s1 = AW2.wsd_lr_integral_frac(0.76, 0.78, 0.05)
        sp0 = AW2.wsd_lr_integral_frac(0.45, 0.78, 0.05)
        cu_bs = torch.arange(0, (bs + 1) * T_len, T_len, dtype=torch.int32)

        w_tool = 0.05 if deadwt else 0.11
        w_think = 0.10 if deadwt else 0.20
        w_src = 0.48 if deadwt else 0.42

        for st in range(steps):
            tf = st / max(1, steps - 1)
            if tf < 0.08:
                lrm = (tf + 1e-4) / 0.08
            elif tf <= 0.78:
                lrm = 1.0
            else:
                lrm = max(0.05, 1.0 - (1.0 - 0.05) * (tf - 0.78) / 0.22)
            for pg in opt.param_groups:
                pg["lr"] = 3.5e-3 * lrm

            s = AW2.wsd_lr_integral_frac(tf, 0.78, 0.05)
            u_af = max(0.0, min(1.0, (s - s0) / max(1e-6, s1 - s0)))
            af = 0.03 + (1.0 - 0.03) * 0.5 * (1.0 + math.cos(math.pi * u_af))
            af_dead = 0.01 + (1.0 - 0.01) * 0.5 * (1.0 + math.cos(math.pi * u_af))
            af_src = 0.06 + (1.0 - 0.06) * 0.5 * (1.0 + math.cos(math.pi * u_af))
            p_cal = max(0.0, min(1.0, (s - sp0) / max(1e-6, s1 - sp0)))

            wt = torch.tensor([
                w_tool * af_dead,
                0.04 * af,
                0.28 * af,
                w_think * af_dead,
                0.28 * af,
                0.36 * af,
                (1.0 - p_cal) * 1.36 + p_cal * 1.0,
                (1.0 - p_cal) * 0.96 + p_cal * 1.0,
                w_src * af_src,
            ], dtype=torch.float32)

            idxs = rng.integers(0, len(train_wins), size=bs)
            x = torch.tensor(np.concatenate([train_wins[i][0] for i in idxs]), dtype=torch.long)
            y = torch.tensor(np.concatenate([train_wins[i][1] for i in idxs]), dtype=torch.long)
            c = torch.tensor(np.concatenate([train_wins[i][2] for i in idxs]), dtype=torch.long)
            el = torch.tensor(np.concatenate([train_wins[i][3] for i in idxs]), dtype=torch.float32)

            opt.zero_grad(set_to_none=True)
            h = mdl.hidden(x, cu_bs, T_len)
            W_head = LEX.compose_vocab(mdl.lm_head.weight, mdl.head_surface_rows)
            logits = h @ W_head.t()
            per_tok = F.cross_entropy(logits, y, reduction="none")
            w = wt[c] * el
            loss = (per_tok * w).sum() / w.sum().clamp_min(1e-6)
            loss.backward()
            LEX.zero_non_owner_(mdl.embed.weight.grad, srows)
            LEX.zero_non_owner_(mdl.lm_head.weight.grad, srows)
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            opt.step()

        bpb, v_bytes = AW2.eval_raw_unelided_bpb(mdl, ctok, val_texts, T=T_len)
        bpb_seeds.append(bpb)
    return float(np.mean(bpb_seeds)), bpb_seeds, v_bytes, time.time() - t0


def prep_w4_docs(train_texts, ctok, tagger):
    nl_lut = AW2.build_nl_lut(ctok)
    docs = []
    for txt in train_texts:
        ids = np.asarray(ctok.encode(txt), dtype=np.int64)
        cats = tagger.tag_session_slice(ids, 0, len(ids))
        ids_e, cats_e, elig_e = AW2.upgrade_3gram_c8_and_elide(
            ids, cats, tagger, nl_lut, keep_side=70, min_dead_run=192, line_align=False, seam_mask_len=0
        )
        docs.append((ids_e, cats_e, elig_e))
    return docs


def main():
    torch.set_num_threads(2)
    train_texts, val_texts = AW2.load_data(n_fit_repos=64, n_val_repos=10)
    print(f"Loaded {len(train_texts)} train docs, {len(val_texts)} unseen-repo val docs", flush=True)
    W4_REF = 3.13236
    W4_SEEDS = (3.1349, 3.1298)
    print(f"Reference W4_stack_o200k_raw | raw_val_bpb={W4_REF:.5f} | seeds=({W4_SEEDS[0]:.4f},{W4_SEEDS[1]:.4f})", flush=True)

    # Fit W4 tokenizer once for V2_deadwt
    ct_w4 = AW2.fit_custom_tokenizer(train_texts[:96], 4096, AW2.O200K_COPY_V2_PAT, 0.30, True)
    tag_w4 = T_ref.ToolArgsTokenTagger(ct_w4)
    docs_w4 = prep_w4_docs(train_texts, ct_w4, tag_w4)
    wins_w4 = AW2.build_train_windows(docs_w4, tag_w4, ct_w4.bos_id, T=256, max_wins=160, scorer_bos=True, win_retag=True, weyl_qmc=True)

    arms = [
        ("V1_o200k_fix", "o200k_fix", 4096, 0.85, None, 50, False),
        ("V2_deadwt", None, 4096, 0.85, None, 50, True),
        ("V3_lbrace32_keep_rb", "lbrace32_keep_rb", 4096, 0.85, None, 50, False),
        ("V4_super85_4k", "super85", 4096, 0.85, None, 50, False),
        ("V5_super65_4k", "super85", 4096, 0.65, None, 50, False),
        ("V6_super65_6k", "super85", 6144, 0.65, None, 50, False),
        ("V7_lbrace32_6k", "lbrace32_keep_rb", 6144, 0.85, None, 50, False),
        ("V3_4k_sys2_50st", "lbrace32_keep_rb", 4096, 0.85, 2, 50, False),
        ("V7_6k_sys2_50st", "lbrace32_keep_rb", 6144, 0.85, 2, 50, False),
        ("V7_6k_sys2_46st", "lbrace32_keep_rb", 6144, 0.85, 2, 46, False),
    ]
    for nm, tok_mode, tv, s1f, sysc, stp, is_deadwt in arms:
        if tok_mode is None:
            ct, tag, wins = ct_w4, tag_w4, wins_w4
        else:
            ct = fit_tok_v3(train_texts[:96], target_vocab=tv, mode=tok_mode, tc_frac=0.25, max_mb=6.0, s1_frac=s1f, sys_copies=sysc)
            tag = T_ref.ToolArgsTokenTagger(ct)
            docs = prep_w4_docs(train_texts, ct, tag)
            wins = AW2.build_train_windows(docs, tag, ct.bos_id, T=256, max_wins=160, scorer_bos=True, win_retag=True, weyl_qmc=True)
            l_str, r_ex, n_sp = 0, 0, 0
            for vt in val_texts:
                offs = np.asarray(ct.token_offsets(vt), dtype=np.int64)
                tas = NSCORE.tool_args_spans(vt, NSCORE.tool_call_spans(vt, NSCORE.assistant_spans(vt)))
                for a, b in tas:
                    n_sp += 1
                    if np.any((offs[:, 0] < a) & (offs[:, 1] > a)):
                        l_str += 1
                    if np.any((offs[:, 0] < b) & (offs[:, 1] > b)):
                        r_ex += 1
            print(f"  [{nm}] L_strad={l_str}/{n_sp}, R_excl={r_ex}/{n_sp}, vocab={ct.vocab_size}", flush=True)

        mean_bpb, sd_bpbs, v_bytes, dt = run_arm_wt(nm, wins, val_texts, ct, tag, steps=stp, bs=2, seeds=(101, 202), deadwt=is_deadwt)
        delta = mean_bpb - W4_REF
        n_win = sum(1 for a, b in zip(sd_bpbs, W4_SEEDS) if a < b)
        print(
            f"{nm:24s} | raw_val_bpb={mean_bpb:.5f} (d={delta:+.5f}, {n_win}/2W) | "
            f"seeds=({sd_bpbs[0]:.4f},{sd_bpbs[1]:.4f}) | bytes={v_bytes} | {dt:.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
