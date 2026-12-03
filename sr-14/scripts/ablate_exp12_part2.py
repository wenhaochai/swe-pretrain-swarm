"""Fast 3-seed unseen-repo decomposition of A2_weight_dead_warm + clean non_skip + 2-axis extra canonicalizer.
Uses only ctok_base (winner vs ksys/iso in Part 1), cutting setup to ~45s and total wall to ~3.5m across 3 seeds.
STRICT RULE: Reads ONLY /data/train and /data/train/extra/. Zero dev-split access.
"""
import collections
import multiprocessing as mp
import time
import numpy as np

import sys
sys.path.insert(0, "/workspace/scripts")
import ablate_exp12_data_tok as P1


def build_base_only_bundle():
    t0 = time.perf_counter()
    T = P1.T
    M = P1.M
    src_offs = np.load("/data/train/offsets.npy")
    src_toks = np.memmap("/data/train/tokens.bin", dtype=np.uint32, mode="r", shape=(int(src_offs[-1, 1]),))
    dec = T.SourceDecoder("/data/tokenizer/tokenizer.json")

    n_scan = 1800
    res_arr = np.zeros(n_scan, dtype=np.int8)
    repos = [""] * n_scan
    insts = [""] * n_scan
    import gzip, re, json
    with gzip.open("/data/train/sessions.jsonl.gz", "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= n_scan:
                break
            head = line[:700]
            mr = re.search(r'"repo_key"\s*:\s*"([^"]*)"', head) or re.search(r'"repo"\s*:\s*"([^"]*)"', head)
            repos[i] = mr.group(1) if mr else ""
            mi = re.search(r'"instance_id"\s*:\s*"([^"]*)"', head) or re.search(r'"problem_id"\s*:\s*"([^"]*)"', head)
            insts[i] = mi.group(1) if mi else ""
            if '"resolved": true' in head or '"resolved":true' in head or '"resolved": 1' in head:
                res_arr[i] = 1

    rc = collections.Counter(r for r in repos if r)
    lens = src_offs[:n_scan, 1] - src_offs[:n_scan, 0]
    singleton_res1 = [i for i in range(n_scan) if repos[i] and rc[repos[i]] == 1 and res_arr[i] == 1 and 2048 <= lens[i] <= 24576]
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

    dom_sys, native_subs, canon_subs = P1.discover_runtime_extra_canonicalizer(train_texts[:64])

    def sample_extra_pool(subs_list, per_sub: int):
        out = []
        for sub, gz_path, tmap, need_tw in subs_list:
            picked = 0
            with gzip.open(gz_path, "rt", encoding="utf-8") as f:
                for line in f:
                    obj = json.loads(line)
                    if obj.get("resolved") not in (1, True):
                        continue
                    rk = obj.get("repo_key") or obj.get("repo") or ""
                    if rk in hold_repos:
                        continue
                    txt = obj.get("text") or ""
                    if "<tool_call>" not in txt:
                        continue
                    txt = P1.canonicalize_extra_text(txt, tmap, dom_sys, need_tw)
                    if "<think>" not in txt or "<tool_call>" not in txt:
                        continue
                    out.append(txt)
                    picked += 1
                    if picked >= per_sub:
                        break
        return out

    extra_native_texts = sample_extra_pool(native_subs, per_sub=24)
    extra_b_canon_texts = extra_native_texts + sample_extra_pool([s for s in canon_subs if not s[2]], per_sub=20)
    extra_all_canon_texts = extra_native_texts + sample_extra_pool(canon_subs, per_sub=14)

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
    trainer = trainers.BpeTrainer(vocab_size=n_bpe, min_frequency=2, special_tokens=[], initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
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
    ctok_base = M.CopyTikTok(
        pat_str=M.ISO_HOMO_COPY_BPE_PAT, mergeable_ranks=mergeable_ranks, special_tokens=special_map,
        system_bodies=system_bodies, vocab_size=vocab_size,
        bos_id=special_map["<|begin_of_text|>"], eos_id=special_map["<|end_of_text|>"],
    )

    def encode_and_tag(texts):
        tagger = T.ToolArgsTokenTagger(ctok_base)
        enc_ids, enc_cats = [], []
        for raw_ids in ctok_base.encode_batch(texts, num_threads=4):
            ids = np.empty(len(raw_ids) + 2, dtype=np.int64)
            ids[0] = ctok_base.bos_id
            ids[1:-1] = raw_ids
            ids[-1] = ctok_base.eos_id
            cats = np.zeros(len(ids), dtype=np.uint8)
            cats[:-1] = tagger.tag_session_slice(ids[:-1], 0, len(ids) - 1)
            enc_ids.append(ids)
            enc_cats.append(cats)
        return tagger, enc_ids, enc_cats

    tag_b, tr_ids_b, tr_cats_b = encode_and_tag(train_texts)
    _, ex_nat_ids_b, ex_nat_cats_b = encode_and_tag(extra_native_texts)
    _, ex_bcan_ids_b, ex_bcan_cats_b = encode_and_tag(extra_b_canon_texts)
    _, ex_all_ids_b, ex_all_cats_b = encode_and_tag(extra_all_canon_texts)
    pr_b = P1.prepack_eval_windows(ctok_base, probe_texts, P1.T_SEQ_ABL)
    va_b = P1.prepack_eval_windows(ctok_base, val_texts, P1.T_SEQ_ABL)

    print(
        f"[part2_bundle] ready in {time.perf_counter()-t0:.1f}s: "
        f"ex_nat={len(extra_native_texts)} ex_bcan={len(extra_b_canon_texts)} ex_all={len(extra_all_canon_texts)}",
        flush=True,
    )
    return {
        "train_res": train_res,
        "train_repos": train_repos,
        "ratio_ksys": 1.0,
        "ratio_iso": 1.0,
        "base": (ctok_base, tag_b, tr_ids_b, tr_cats_b, ex_nat_ids_b, ex_nat_cats_b, ex_all_ids_b, ex_all_cats_b, pr_b, va_b),
        "bcan": (ctok_base, tag_b, tr_ids_b, tr_cats_b, ex_nat_ids_b, ex_nat_cats_b, ex_bcan_ids_b, ex_bcan_cats_b, pr_b, va_b),
    }


_B = None
_A = None


def _worker(seed: int):
    import torch
    torch.set_num_threads(1)
    out = []
    for name, cfg in _A:
        out.append((name, P1.run_arm(name, seed, cfg, _B)))
    return seed, out


def main():
    global _B, _A
    _B = build_base_only_bundle()
    _A = [
        ("B0_dataref_ctrl", dict()),
        ("B1_warm2048_only", dict(ctx_warmup=16)),
        ("B2_weights_only", dict(w_tool=0.04, w_think=0.08, w_copy_src=0.50)),
        ("B3_A2_combined", dict(w_tool=0.04, w_think=0.08, w_copy_src=0.50, ctx_warmup=16)),
        ("B4_A2_nonskip_nat", dict(w_tool=0.04, w_think=0.08, w_copy_src=0.50, ctx_warmup=16, non_skip=True)),
        ("B5_A2_nonskip_b_tw6", dict(tok_mode="bcan", extra_mode="canon", w_tool=0.04, w_think=0.08, w_copy_src=0.50, ctx_warmup=16, non_skip=True)),
        ("B6_A2_nonskip_canon14", dict(extra_mode="canon", w_tool=0.04, w_think=0.08, w_copy_src=0.50, ctx_warmup=16, non_skip=True)),
    ]
    seeds = [1337, 2027, 3141]
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=3) as pool:
        seed_outs = pool.map(_worker, seeds)
    seed_map = dict(seed_outs)
    res = collections.defaultdict(list)
    for seed in seeds:
        for name, pair in seed_map[seed]:
            res[name].append(pair)

    print("\n=== PART 2 3-SEED DECOMPOSITION SUMMARY (vs B0_dataref_ctrl) ===", flush=True)
    base_cal = [x[1] for x in res["B0_dataref_ctrl"]]
    base_mean = float(np.mean(base_cal))
    for name, _ in _A:
        raws = [x[0] for x in res[name]]
        cals = [x[1] for x in res[name]]
        wins = sum(1 for c, b in zip(cals, base_cal) if c < b)
        print(
            f"{name:<26} mean_cal={np.mean(cals):.5f} (delta={np.mean(cals)-base_mean:+.5f}, wins={wins}/3) "
            f"mean_raw={np.mean(raws):.5f} per_seed={[round(c, 5) for c in cals]}",
            flush=True,
        )


if __name__ == "__main__":
    main()
