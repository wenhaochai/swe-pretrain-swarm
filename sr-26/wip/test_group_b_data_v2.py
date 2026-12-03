"""Unit tests + unseen-singleton-repo `/data/train` benchmark for `group_b_data_v2.py`.

Strictly accesses `/data/train` and `/data/train/extra` (`0` `/data/dev` reads).
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import re
import sys
import time
import numpy as np

sys.path.insert(0, "/workspace/data_tools_v2")
sys.path.insert(0, "/workspace/exp10")

import group_b_data_v2 as GB
import dsir_extra as DSIR

ASST_RE = re.compile(r"<\|start_header_id\|>assistant<\|end_header_id\|>\n?(.*?<\|eot_id\|>)", re.S)
THINK_RE = re.compile(r"<think>.*?</think>\n?", re.S)
TOOL_RE = re.compile(r"<tool_call>.*?</tool_call>", re.S)
ARGS_RE = re.compile(r"<tool_call>\n\{\"name\": \"[^\"]*\", \"arguments\": (.*?)\}\n</tool_call>", re.S)


def extract_args_spans(text: str) -> list[tuple[int, int]]:
    asst = []
    for m in ASST_RE.finditer(text):
        a, b = m.span(1)
        t = THINK_RE.match(text, a, b)
        if t:
            a = t.end()
        if b > a:
            asst.append((a, b))
    tc = [t.span() for a, b in asst for t in TOOL_RE.finditer(text, a, b)]
    return [m.span(1) for a, b in tc for m in ARGS_RE.finditer(text, a, b)]


def test_golden_partition_exact_coverage():
    rng = np.random.default_rng(42)
    lengths = [512, 32768, 32769, 45000, 65536, 98305, 140000]
    offs = np.zeros(len(lengths) + 1, dtype=np.int64)
    offs[1:] = np.cumsum(lengths)
    doc_ids = np.arange(len(lengths), dtype=np.int64)
    hashes = rng.integers(0, 2**32, size=len(lengths), dtype=np.uint64)
    T = 32768
    for ep in range(5):
        full_bins, short_segs = GB.build_golden_partition_bins(
            doc_ids, offs, hashes, T=T, ctx_warmup=1024, epoch=ep, one_win_per_doc=False
        )
        cov = {d: np.zeros(lengths[d], dtype=np.int32) for d in range(len(lengths))}
        for b in full_bins:
            for (d, lo, hi, wp) in b:
                assert hi - lo == T, f"bad full bin len {hi - lo}"
                assert 0 <= wp < T
                rel_lo = (lo - int(offs[d])) + wp
                rel_hi = hi - int(offs[d])
                cov[d][rel_lo:rel_hi] += 1
        for (d, lo, hi, wp) in short_segs:
            assert hi - lo <= T
            rel_lo = (lo - int(offs[d])) + wp
            rel_hi = hi - int(offs[d])
            cov[d][rel_lo:rel_hi] += 1
        for d, n in enumerate(lengths):
            assert np.all(cov[d] == 1), f"epoch={ep} doc={d} len={n}: min={cov[d].min()} max={cov[d].max()}"
    print("[PASS] test_golden_partition_exact_coverage (epochs 0..4, 100% exact partition, 0 overlaps)")


def test_disp_args_prior_synthetic():
    V = 128
    sh_id = 2
    eos_id = 1
    # Repo 0 repeats private token 50 400 times in `<tool_args>`; Repos 1..20 use shared token 10 20 times each (=400 total)
    toks_list = []
    cats_list = []
    offs = [0]
    repo_ids = []

    # Repo 0 bursty doc
    t0 = np.array([sh_id] + [50] * 400 + [eos_id], dtype=np.int32)
    c0 = np.array([0] + [6] * 400 + [0], dtype=np.uint8)
    toks_list.append(t0)
    cats_list.append(c0)
    offs.append(offs[-1] + len(t0))
    repo_ids.append(0)

    # Repos 1..20 shared token 10
    for r in range(1, 21):
        tr = np.array([sh_id] + [10] * 20 + [eos_id], dtype=np.int32)
        cr = np.array([0] + [6] * 20 + [0], dtype=np.uint8)
        toks_list.append(tr)
        cats_list.append(cr)
        offs.append(offs[-1] + len(tr))
        repo_ids.append(r)

    # Headerless fallback doc (should be ignored when sh_id=2)
    t_bad = np.array([99] * 300 + [eos_id], dtype=np.int32)
    c_bad = np.array([6] * 300 + [0], dtype=np.uint8)
    toks_list.append(t_bad)
    cats_list.append(c_bad)
    offs.append(offs[-1] + len(t_bad))
    repo_ids.append(99)

    # Holdout doc (excluded)
    t_hold = np.array([sh_id] + [77] * 300 + [eos_id], dtype=np.int32)
    c_hold = np.array([0] + [6] * 300 + [0], dtype=np.uint8)
    toks_list.append(t_hold)
    cats_list.append(c_hold)
    offs.append(offs[-1] + len(t_hold))
    repo_ids.append(100)

    toks = np.concatenate(toks_list)
    cats = np.concatenate(cats_list)
    offs_arr = np.array(offs, dtype=np.int64)
    repos_arr = np.array(repo_ids, dtype=np.int64)

    b_raw, _ = GB.compute_disp_args_prior(
        toks, cats, offs_arr, repos_arr, excl_doc_indices={len(repo_ids) - 1},
        vocab_size=V, sh_id=sh_id, forbid_ids=(eos_id,), pseudo_count=8.0, repo_cap=0.0
    )
    b_cap, st = GB.compute_disp_args_prior(
        toks, cats, offs_arr, repos_arr, excl_doc_indices={len(repo_ids) - 1},
        vocab_size=V, sh_id=sh_id, forbid_ids=(eos_id,), pseudo_count=8.0, repo_cap=16.0, burst_sqrt_scale=1.0
    )
    assert abs(float(np.sum(np.exp(b_cap.astype(np.float64)))) - 1.0) < 1e-6
    assert st["n_skipped_no_hdr"] == 1
    # In raw counts, token 50 (400 in 1 repo) == token 10 (20 in 20 repos = 400); under cap=16, token 10 >> token 50!
    assert abs(float(b_raw[10] - b_raw[50])) < 1e-5
    assert float(b_cap[10] - b_cap[50]) > 2.0, f"expected >2 nats suppression, got {b_cap[10] - b_cap[50]}"
    # Holdout token 77 and headerless token 99 must equal unseen token 88
    assert abs(float(b_cap[77] - b_cap[88])) < 1e-6
    assert abs(float(b_cap[99] - b_cap[88])) < 1e-6
    print(f"[PASS] test_disp_args_prior_synthetic (shared-vs-single-repo gap = +{float(b_cap[10]-b_cap[50]):.3f} nats, stats={st})")


def test_two_tier_extra_live():
    data_dir = "/data/train"
    extra_root = os.path.join(data_dir, "extra")
    if not os.path.isdir(extra_root):
        print("[SKIP] /data/train/extra not mounted")
        return
    t0 = time.perf_counter()
    prim_rec = DSIR._probe_single_subset(("__primary__", os.path.join(data_dir, "sessions.jsonl.gz"), 80))
    assert prim_rec is not None and not prim_rec.get("error")
    prim_hists = prim_rec["marginals"]
    recs = []
    for name in sorted(os.listdir(extra_root)):
        p = os.path.join(extra_root, name, "sessions.jsonl.gz")
        if os.path.isfile(p):
            r_sub = DSIR._probe_single_subset((name, p, 40))
            if r_sub is not None and not r_sub.get("error"):
                r_sub["size_bytes"] = os.path.getsize(p)
                recs.append(r_sub)
    plan = GB.classify_two_tier_extra_plan(prim_hists, recs)
    dt = time.perf_counter() - t0
    t0_names = [x["subset"] for x in plan["tier0"]]
    t1_names = [x["subset"] for x in plan["tier1"]]
    rej_names = [x["subset"] for x in plan["rejected"]]
    _, meta_1h = GB.allocate_two_tier_rank_subsets(plan, est_extra_demand_toks=0.6e9, world=8)
    _, meta_2h5 = GB.allocate_two_tier_rank_subsets(plan, est_extra_demand_toks=2.4e9, world=8)
    _, meta_6h = GB.allocate_two_tier_rank_subsets(plan, est_extra_demand_toks=5.5e9, world=8)
    print(f"[PASS] test_two_tier_extra_live ({dt:.2f}s): T0={t0_names} ({plan['tier0_est_res1_toks']/1e9:.2f}B res1), T1={t1_names} ({plan['tier1_est_res1_toks']/1e9:.2f}B res1), Rej={rej_names}")
    print(f"       1h={meta_1h['tier1_share']} {meta_1h['active_subsets']}")
    print(f"       2.5h={meta_2h5['tier1_share']} {meta_2h5['active_subsets']}")
    print(f"       6h={meta_6h['tier1_share']} {meta_6h['active_subsets']}")
    assert meta_1h["tier1_share"] == 0.0
    assert meta_6h["tier1_share"] > 0.05


def benchmark_unseen_singleton_repos_train_only():
    t0 = time.perf_counter()
    path = "/data/train/sessions.jsonl.gz"
    if not os.path.isfile(path):
        return
    # Scan first 2,400 sessions of /data/train via fast C++ gzip stream (`< 2s`)
    docs = []
    repo_freq: dict[str, int] = {}
    for idx, raw_line in enumerate(DSIR._iter_gzip_lines(path)):
        if idx >= 1200:
            break
        obj = json.loads(raw_line)
        rk = DSIR.canon_repo_key(str(obj.get("repo") or obj.get("instance_id") or "")) or f"__doc_{idx}"
        text = obj.get("text") or ""
        if not text:
            continue
        repo_freq[rk] = repo_freq.get(rk, 0) + 1
        docs.append((rk, text[:32768]))

    fit_docs = [(rk, tx) for (rk, tx) in docs if repo_freq[rk] >= 2][:400]
    eval_docs = [(rk, tx) for (rk, tx) in docs if repo_freq[rk] == 1][:120]

    # Fit fast byte-level BPE (V=8192 for fast <10s benchmark) ONLY on `fit_docs`
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers, decoders
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=8192, special_tokens=["<|begin_of_text|>", "<|end_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"])
    tok.train_from_iterator((tx[:16384] for (_, tx) in fit_docs[:600]), trainer=trainer)
    V = tok.get_vocab_size()
    sh_id = tok.token_to_id("<|start_header_id|>")
    eos_id = tok.token_to_id("<|end_of_text|>")

    # Build fit arrays (`toks`, `cats`, `offs`, `repo_ids`) using exact judge `extract_args_spans`
    repo_map: dict[str, int] = {}
    toks_l, cats_l, offs_l, rids_l = [], [], [0], []
    all_target_counts = np.zeros(V, dtype=np.int64)
    for rk, tx in fit_docs:
        rid = repo_map.setdefault(rk, len(repo_map))
        enc = tok.encode(tx)
        ids = np.asarray(enc.ids, dtype=np.int32)
        if len(ids) <= 1:
            continue
        spans = extract_args_spans(tx)
        c = np.zeros(len(ids) + 1, dtype=np.uint8)
        if spans:
            off_arr = np.asarray(enc.offsets, dtype=np.int64)
            starts = np.array([a for a, _ in spans])
            ends = np.array([b for _, b in spans])
            last = np.maximum(off_arr[:, 1] - 1, off_arr[:, 0])
            j = np.searchsorted(starts, last, side="right") - 1
            m = (j >= 0) & (last < ends[np.clip(j, 0, None)]) & (off_arr[:, 1] > off_arr[:, 0])
            c[:len(ids)][m] = 6
        ids_eos = np.append(ids, eos_id).astype(np.int32)
        all_target_counts += np.bincount(ids[1:], minlength=V)
        toks_l.append(ids_eos)
        cats_l.append(c)
        offs_l.append(offs_l[-1] + len(ids_eos))
        rids_l.append(rid)

    toks_arr = np.concatenate(toks_l)
    cats_arr = np.concatenate(cats_l)
    offs_arr = np.asarray(offs_l, dtype=np.int64)
    rids_arr = np.asarray(rids_l, dtype=np.int64)

    priors: dict[str, np.ndarray] = {}
    priors["uniform"] = np.full(V, -math.log(V), dtype=np.float32)
    p_all = np.log(all_target_counts.astype(np.float64) + 8.0)
    p_all -= GB._logsumexp_f64(p_all)
    priors["all_tokens"] = p_all.astype(np.float32)

    priors["args_raw"], st_raw = GB.compute_disp_args_prior(
        toks_arr, cats_arr, offs_arr, rids_arr, set(), V, sh_id=sh_id, forbid_ids=(eos_id,), pseudo_count=8.0, repo_cap=0.0
    )
    for cap in (64.0, 32.0, 16.0, 8.0):
        priors[f"disp_args_cap{int(cap)}"], _ = GB.compute_disp_args_prior(
            toks_arr, cats_arr, offs_arr, rids_arr, set(), V, sh_id=sh_id, forbid_ids=(eos_id,), pseudo_count=8.0, repo_cap=cap, burst_sqrt_scale=1.0
        )

    # Evaluate exact `<tool_args>` BPB on the 200 unseen singleton repositories!
    tot_bytes = 0
    per_repo_nll = {k: [] for k in priors}
    per_repo_bytes = []
    for _rk, tx in eval_docs:
        spans = extract_args_spans(tx)
        if not spans:
            continue
        sb = sum(len(tx[a:b].encode("utf-8")) for a, b in spans)
        if sb <= 0:
            continue
        enc = tok.encode(tx)
        ids = np.asarray(enc.ids, dtype=np.int32)
        if len(ids) <= 1:
            continue
        off_arr = np.asarray(enc.offsets, dtype=np.int64)
        starts = np.array([a for a, _ in spans])
        ends = np.array([b for _, b in spans])
        last = np.maximum(off_arr[:, 1] - 1, off_arr[:, 0])
        j = np.searchsorted(starts, last, side="right") - 1
        m = (j >= 0) & (last < ends[np.clip(j, 0, None)]) & (off_arr[:, 1] > off_arr[:, 0])
        m[0] = False
        tgt = ids[m]
        if len(tgt) == 0:
            continue
        tot_bytes += sb
        per_repo_bytes.append(sb)
        for k, bvec in priors.items():
            bits = float(-np.sum(bvec[tgt].astype(np.float64)) / math.log(2.0))
            per_repo_nll[k].append(bits)

    print(f"[BENCH] Unseen singleton `/data/train` repos={len(per_repo_bytes)}, args_bytes={tot_bytes:,}, fit_stats={st_raw}, elapsed={time.perf_counter()-t0:.2f}s")
    raw_bits_arr = np.asarray(per_repo_nll["args_raw"])
    for k in priors:
        bits_arr = np.asarray(per_repo_nll[k])
        bpb = float(bits_arr.sum() / max(1, tot_bytes))
        wins_vs_raw = int(np.sum(bits_arr < raw_bits_arr))
        print(f"  {k:18s}: unseen_args_BPB = {bpb:.5f}  (delta vs args_raw = {bpb - float(raw_bits_arr.sum()/tot_bytes):+.5f}, repo_wins_vs_raw = {wins_vs_raw}/{len(per_repo_bytes)})")


if __name__ == "__main__":
    test_golden_partition_exact_coverage()
    test_disp_args_prior_synthetic()
    test_two_tier_extra_live()
    benchmark_unseen_singleton_repos_train_only()
