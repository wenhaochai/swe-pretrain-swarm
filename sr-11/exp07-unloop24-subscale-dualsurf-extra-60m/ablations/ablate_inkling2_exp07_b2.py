#!/usr/bin/env python3
"""Batch-2 Controlled 2-Seed (1337, 2027) Decomposition & Target-Aligned PMI Factorial (`C1..C6`).

Decomposes `B5_smear_dualsurf_pmi` (`3.14888` mean `<tool_args>` BPB, `5.9840` mean `all_nll`, `-0.04467` BPB
super-additive `2x2` synergy over `B1` + `B2`) and tests Jelinek-Mercer objective-aligned `<tool_args>`
log-unigram prior `b_prior_ta` (`0.85 * P_ta_train + 0.15 * P_all_train`, matching `anneal_min = 0.15`,
strictly from `train_idx` repos with `0` `val_idx` / `0` `/data/dev` access) + `PrivRowEq(0.15)`:

  - C1_smear_indep_only:        Smear + indep_head=True (isolates fixing cloned embed/lm_head self-echo)
  - C2_smear_dualsurf_indep:    Smear + DualSurface + indep_head=True (no b_prior)
  - C3_smear_dualsurf_pmi05:    Smear + DualSurface + indep_head=True + 0.5 * b_prior_all
  - C4_smear_dualsurf_tapmi:    Smear + DualSurface + indep_head=True + b_prior_ta (0.85 P_ta + 0.15 P_all)
  - C5_smear_dualsurf_tapmi_rq: C4 + PrivRowEq(head_row_eq=0.15 on private `:D//2`)
  - C6_smear_tapmi_only:        Smear + indep_head=True + b_prior_ta (no DualSurface; completes 2x2 on tapmi)
"""
from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import collections
import concurrent.futures as cf
import gzip
import hashlib
import json
import math
import multiprocessing as mp
import sys
import time

import numpy as np
import torch

torch.set_num_threads(1)

sys.path.insert(0, "/workspace/scripts")
sys.path.insert(0, "/workspace")
sys.path.insert(0, "/workspace/exp04")

import ablate_holo_inkling as A
import ablate_inkling2_exp07 as E7
import data_pipeline as DP


def prepare_ta_prior(ta_cache_path: str = "/tmp/ablate_inkling2_exp07_tapmi.pt", data_cache_path: str = "/tmp/ablate_inkling2_data_v4096.pt"):
    if os.path.isfile(ta_cache_path):
        return torch.load(ta_cache_path, weights_only=False)

    t0 = time.perf_counter()
    d = torch.load(data_cache_path, weights_only=False)
    V = int(d["V"])
    eos_id = int(d["eos_id"])

    train_dir = "/data/train"
    tok_path = "/data/tokenizer/tokenizer.json"
    src_offs = np.load(os.path.join(train_dir, "offsets.npy"), mmap_mode="r")
    src_toks = np.memmap(os.path.join(train_dir, "tokens.bin"), dtype=np.uint32, mode="r")
    src_dec = DP.SourceDecoder(tok_path)

    n_use = min(700, len(src_offs))
    repos = []
    with gzip.open(os.path.join(train_dir, "sessions.jsonl.gz"), "rt", encoding="utf-8") as f:
        for i in range(n_use):
            line = f.readline()
            if not line:
                break
            obj = json.loads(line)
            rk = str(obj.get("repo_key") or obj.get("repo") or f"unknown_{i}")
            repos.append(rk)

    train_idx, val_repos, train_repos = [], set(), set()
    for i, rk in enumerate(repos):
        h = int.from_bytes(hashlib.blake2b(rk.encode("utf-8"), digest_size=4).digest(), "little")
        if (h % 4) == 0:
            val_repos.add(rk)
        else:
            train_idx.append(i)
            train_repos.add(rk)
    assert train_repos.isdisjoint(val_repos), "Repo leak!"

    excl = set(range(len(src_offs))) - set(train_idx)
    ctok = DP.fit_copy_tokenizer(
        src_toks=src_toks,
        src_offs=src_offs,
        src_dec=src_dec,
        target_vocab=V,
        fit_docs=256,
        seed=1337,
        exclude_src_set=excl,
        slice_toks=4096,
        max_mb=16.0,
        tc_frac=0.10,
        use_sys_body_tokens=True,
    )
    assert ctok.vocab_size == V and ctok.eos_id == eos_id

    counts_all = np.zeros(V, dtype=np.int64)
    counts_ta = np.zeros(V, dtype=np.int64)
    for idx in train_idx:
        slo, shi = int(src_offs[idx, 0]), int(src_offs[idx, 1])
        if shi - slo <= 8:
            continue
        s, has_bos, has_eos = src_dec.decode_body(src_toks, slo, min(shi, slo + 24576))
        if not s:
            continue
        ids_core = ctok.encode(s)
        if has_bos:
            counts_all[ctok.bos_id] += 1
        if ids_core:
            arr_core = np.asarray(ids_core, dtype=np.int64)
            counts_all += np.bincount(arr_core, minlength=V)[:V]
            if "<tool_call>" in s:
                arg_spans = [m.span(1) for m in A.ARGS_STR_RE.finditer(s)]
                if arg_spans:
                    body_offs = ctok.token_offsets(s)
                    sp_i, n_sp = 0, len(arg_spans)
                    ta_list = []
                    for ti, (clo, chi) in enumerate(body_offs):
                        while sp_i < n_sp and arg_spans[sp_i][1] <= clo:
                            sp_i += 1
                        if sp_i < n_sp and chi > arg_spans[sp_i][0] and clo < arg_spans[sp_i][1]:
                            ta_list.append(ids_core[ti])
                    if ta_list:
                        counts_ta += np.bincount(np.asarray(ta_list, dtype=np.int64), minlength=V)[:V]
        if has_eos:
            counts_all[ctok.eos_id] += 1

    p_all = (counts_all.astype(np.float64) + 1.0) / float(counts_all.sum() + V)
    p_ta = (counts_ta.astype(np.float64) + 1.0) / float(counts_ta.sum() + V)
    p_mix = 0.85 * p_ta + 0.15 * p_all
    log_ta = np.log(p_mix)
    log_ta -= log_ta.mean()
    b_prior_ta = torch.from_numpy(log_ta.astype(np.float32))

    log_all = np.log(p_all)
    log_all -= log_all.mean()
    b_prior_all05 = torch.from_numpy((0.5 * log_all).astype(np.float32))

    print(
        f"[tapmi] built in {time.perf_counter()-t0:.2f}s | train_all={int(counts_all.sum())} train_ta={int(counts_ta.sum())} "
        f"({100.0*counts_ta.sum()/max(1,counts_all.sum()):.2f}%) | b_ta=[{float(b_prior_ta.min()):.2f}, {float(b_prior_ta.max()):.2f}]",
        flush=True,
    )
    out = {
        "b_prior_ta": b_prior_ta,
        "b_prior_all05": b_prior_all05,
        "train_all_toks": int(counts_all.sum()),
        "train_ta_toks": int(counts_ta.sum()),
    }
    torch.save(out, ta_cache_path)
    return out


def run_b2_worker(job):
    name, prior_kind, arm_kw, base_cfg, seed, data_cache_path, aux_cache_path, ta_cache_path, steps, batch_size = job
    aux = torch.load(aux_cache_path, weights_only=False)
    ta = torch.load(ta_cache_path, weights_only=False)
    if prior_kind == "ta":
        b_vec = ta["b_prior_ta"]
    elif prior_kind == "all05":
        b_vec = ta["b_prior_all05"]
    else:
        b_vec = aux["b_prior"]
    tmp_aux = f"/tmp/ablate_exp07_aux_{prior_kind}.pt"
    if not os.path.isfile(tmp_aux):
        torch.save({"srows": aux["srows"], "b_prior": b_vec}, tmp_aux)
    return E7.run_exp07_worker((name, arm_kw, base_cfg, seed, data_cache_path, tmp_aux, steps, batch_size))


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--prep_only", action="store_true")
    args = ap.parse_args()

    data_cache_path = "/tmp/ablate_inkling2_data_v4096.pt"
    aux_cache_path = "/tmp/ablate_inkling2_exp07_aux.pt"
    ta_cache_path = "/tmp/ablate_inkling2_exp07_tapmi.pt"
    aux = E7.prepare_aux_meta(aux_cache_path, data_cache_path)
    ta = prepare_ta_prior(ta_cache_path, data_cache_path)
    for pk, bv in [("all", aux["b_prior"]), ("all05", ta["b_prior_all05"]), ("ta", ta["b_prior_ta"])]:
        torch.save({"srows": aux["srows"], "b_prior": bv}, f"/tmp/ablate_exp07_aux_{pk}.pt")

    if args.prep_only:
        return

    d = torch.load(data_cache_path, weights_only=False)
    V, eos_id = int(d["V"]), int(d["eos_id"])
    base_cfg = dict(
        vocab=V, seq_len=128, hidden=64, inter=192, layers=6,
        heads=4, kv_heads=2, head_dim=16, d_rel=8, rel_extent=128,
        sliding_window_size=64, sconv_kernel_size=4, sconv_init_std=0.02,
        n_layers_per_attn_res_block=2, loop_start=2, loop_end=4,
        loop_num_passes=3, loop_gate_rank=8, checkpoint_loop=False,
        qk_l2_clip_threshold=8.0, rel_l2_clip_threshold=round(2.0 * math.sqrt(8), 6),
        log_scaling_n_floor=64.0, log_scaling_alpha=0.25,
        mlp_gate_softcap=4.0, mlp_up_softcap=25.0, eps=1e-6, eos_id=eos_id,
    )

    arm_specs = [
        ("C1_smear_indep_only",        "all",   dict(use_smear=True, use_dualsurf=False, indep_head=True, use_pmi_bias=False, head_mode="linear", use_blexmixv=False, head_row_eq=0.0)),
        ("C2_smear_dualsurf_indep",    "all",   dict(use_smear=True, use_dualsurf=True,  indep_head=True, use_pmi_bias=False, head_mode="linear", use_blexmixv=False, head_row_eq=0.0)),
        ("C3_smear_dualsurf_pmi05",    "all05", dict(use_smear=True, use_dualsurf=True,  indep_head=True, use_pmi_bias=True,  head_mode="linear", use_blexmixv=False, head_row_eq=0.0)),
        ("C4_smear_dualsurf_tapmi",    "ta",    dict(use_smear=True, use_dualsurf=True,  indep_head=True, use_pmi_bias=True,  head_mode="linear", use_blexmixv=False, head_row_eq=0.0)),
        ("C5_smear_dualsurf_tapmi_rq", "ta",    dict(use_smear=True, use_dualsurf=True,  indep_head=True, use_pmi_bias=True,  head_mode="linear", use_blexmixv=False, head_row_eq=0.15)),
        ("C6_smear_tapmi_only",        "ta",    dict(use_smear=True, use_dualsurf=False, indep_head=True, use_pmi_bias=True,  head_mode="linear", use_blexmixv=False, head_row_eq=0.0)),
    ]

    with open("/workspace/scripts/ablate_inkling2_exp07_results.json") as f:
        summary = json.load(f)
    a0_details = summary["A0_inkling2_ctrl"]["details"]
    a8_details = summary["A8_smear_only"]["details"]
    a0_mean = 0.5 * (a0_details["1337"]["raw_bpb"] + a0_details["2027"]["raw_bpb"])
    a8_mean = 0.5 * (a8_details["1337"]["raw_bpb"] + a8_details["2027"]["raw_bpb"])

    jobs = []
    for seed in (1337, 2027):
        for name, pk, kw in arm_specs:
            jobs.append((name, pk, dict(kw), dict(base_cfg), seed, data_cache_path, aux_cache_path, ta_cache_path, 96, 4))

    print(f"[ablate_exp07_b2] launching {len(jobs)} jobs via 2-worker pool (6 arms x 2 seeds)...", flush=True)
    t0 = time.perf_counter()
    results = collections.defaultdict(dict)
    ctx = mp.get_context("spawn")
    with cf.ProcessPoolExecutor(max_workers=2, mp_context=ctx) as ex:
        futs = [ex.submit(run_b2_worker, j) for j in jobs]
        for fut in cf.as_completed(futs):
            name, seed, res = fut.result()
            results[name][str(seed)] = res

    print(f"\n=== EXP07 BATCH 1+2 FULL 13-ARM x 2-SEED SUMMARY ({time.perf_counter()-t0:.1f}s wall) ===", flush=True)
    for name, _, _ in arm_specs:
        s1 = results[name]["1337"]
        s2 = results[name]["2027"]
        m_raw = 0.5 * (s1["raw_bpb"] + s2["raw_bpb"])
        m_pema = 0.5 * (s1["pema_bpb"] + s2["pema_bpb"])
        m_nll = 0.5 * (s1["raw_nll"] + s2["raw_nll"])
        wins_vs_a8 = int(s1["raw_bpb"] < a8_details["1337"]["raw_bpb"]) + int(s2["raw_bpb"] < a8_details["2027"]["raw_bpb"])
        summary[name] = {
            "raw_seeds": [s1["raw_bpb"], s2["raw_bpb"]],
            "pema_seeds": [s1["pema_bpb"], s2["pema_bpb"]],
            "mean_raw_bpb": m_raw,
            "delta_vs_A8_smear": m_raw - a8_mean,
            "delta_vs_A0_ctrl": m_raw - a0_mean,
            "mean_pema_bpb": m_pema,
            "mean_raw_nll": m_nll,
            "wins_vs_A8": wins_vs_a8,
            "details": results[name],
        }

    ranked = sorted(
        [(k, v["details"]["1337"]["raw_bpb"], v["details"]["2027"]["raw_bpb"], v["mean_raw_bpb"]) for k, v in summary.items()],
        key=lambda x: x[3],
    )
    for rk_i, (k, s1_v, s2_v, m_v) in enumerate(ranked, 1):
        w_a8 = int(s1_v < a8_details["1337"]["raw_bpb"]) + int(s2_v < a8_details["2027"]["raw_bpb"])
        nll_v = 0.5 * (summary[k]["details"]["1337"]["raw_nll"] + summary[k]["details"]["2027"]["raw_nll"])
        print(
            f"  #{rk_i:2d} {k:<28s} | s1={s1_v:.5f} s2={s2_v:.5f} | mean={m_v:.5f} "
            f"(ΔA8={m_v - a8_mean:+.5f}, ΔA0={m_v - a0_mean:+.5f}) [{w_a8}/2 vs A8] | nll={nll_v:.4f}",
            flush=True,
        )

    out_path = "/workspace/scripts/ablate_inkling2_exp07_results.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[saved] {out_path}", flush=True)


if __name__ == "__main__":
    main()
