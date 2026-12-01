"""Group B Claim #3393412 — 8-Arm Parallel-GPU Multi-Epoch Regularization Screen (`[B][15m]`).

Runs 8 independent `world=1` H100 arms in parallel under `torchrun --nproc_per_node=8` on a
zero-leakage repo-stratified `/data/train` subset (~24M CopyTikTok tokens -> ~6.5-7.5 epochs in 490s),
matching `sr-37`'s exact multi-epoch memorization regime (`~6-8` passes) with identical seed, initial
weights, batch stream, and 160-unseen-repo `resolved=1` holdout (`SE < 0.0015 BPB`).

Isolates:
  Arm 0: ctrl_sr37           (exact sr-37 static Hyperball baseline: drop=0, dp=0, wd=0)
  Arm 1: drop_005            (emb/h/mlp/head_drop=0.05, linear anneal t in [0.55, 1.00])
  Arm 2: drop_010            (emb/h/mlp/head_drop=0.10, linear anneal t in [0.55, 1.00])
  Arm 3: dp_012              (SwiGLU stochastic depth drop_path=0.12 ONLY, +~4% tok/s)
  Arm 4: drop005_dp010       (full B1a: drop=0.05 + drop_path=0.10)
  Arm 5: fball_wd025         (B1b Frobenius-Ball WD = 0.25 e-folds/epoch, emb=2x; local calib #1 WD)
  Arm 6: fball_wd045         (B1b Frobenius-Ball WD = 0.45 e-folds/epoch, emb=2x; upper bracket)
  Arm 7: fball_wd025_drop005 (exact 2x2 factorial with Arms 0/1/5: drop=0.05 + fball_wd=0.25)
"""

from __future__ import annotations

import gc
import json
import math
import os
import shutil
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import cuda_kernels as CK
import model as M
import optim_zero1 as OZ
import post_stack as PS


ARM_SPECS = [
    dict(
        arm_id=0, arm_name="ctrl_sr37",
        emb_drop=0.00, h_drop=0.00, mlp_drop=0.00, head_drop=0.00,
        drop_path=0.00, drop_anneal_start=1.00, wd_efolds_per_epoch=0.00,
    ),
    dict(
        arm_id=1, arm_name="drop_005",
        emb_drop=0.05, h_drop=0.05, mlp_drop=0.05, head_drop=0.05,
        drop_path=0.00, drop_anneal_start=0.55, wd_efolds_per_epoch=0.00,
    ),
    dict(
        arm_id=2, arm_name="drop_010",
        emb_drop=0.10, h_drop=0.10, mlp_drop=0.10, head_drop=0.10,
        drop_path=0.00, drop_anneal_start=0.55, wd_efolds_per_epoch=0.00,
    ),
    dict(
        arm_id=3, arm_name="dp_012",
        emb_drop=0.00, h_drop=0.00, mlp_drop=0.00, head_drop=0.00,
        drop_path=0.12, drop_anneal_start=0.55, wd_efolds_per_epoch=0.00,
    ),
    dict(
        arm_id=4, arm_name="drop005_dp010",
        emb_drop=0.05, h_drop=0.05, mlp_drop=0.05, head_drop=0.05,
        drop_path=0.10, drop_anneal_start=0.55, wd_efolds_per_epoch=0.00,
    ),
    dict(
        arm_id=5, arm_name="fball_wd025",
        emb_drop=0.00, h_drop=0.00, mlp_drop=0.00, head_drop=0.00,
        drop_path=0.00, drop_anneal_start=1.00, wd_efolds_per_epoch=0.25,
    ),
    dict(
        arm_id=6, arm_name="fball_wd045",
        emb_drop=0.00, h_drop=0.00, mlp_drop=0.00, head_drop=0.00,
        drop_path=0.00, drop_anneal_start=1.00, wd_efolds_per_epoch=0.45,
    ),
    dict(
        arm_id=7, arm_name="fball_wd025_drop005",
        emb_drop=0.05, h_drop=0.05, mlp_drop=0.05, head_drop=0.05,
        drop_path=0.00, drop_anneal_start=0.55, wd_efolds_per_epoch=0.25,
    ),
]


def _retok_subset_parallel(
    T_mod,
    src_toks,
    sub_offs: np.ndarray,
    src_dec,
    ctok: M.CopyTikTok,
    out_dir: str,
    rank: int,
    world: int,
    use_ddp: bool,
):
    """Parallel retokenization of ONLY the selected subset (`sub_offs`, shape (M, 2)) into a shared uint16 memmap."""
    t0 = time.perf_counter()
    n_sub = len(sub_offs)
    n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
    threads_per_rank = max(2, min(12, n_cpu // max(1, world)))

    if rank == 0:
        est_src_toks = int(np.sum(np.maximum(0, sub_offs[:, 1] - sub_offs[:, 0])))
        est_u16_bytes = max(1 << 20, int(est_src_toks * 2.3))
        tmp_dir = T_mod._pick_retok_dir(est_u16_bytes, out_dir)
        meta = [tmp_dir]
    else:
        meta = [None]
    if use_ddp and world > 1:
        dist.broadcast_object_list(meta, src=0)
    tmp_dir = meta[0]

    bounds = np.linspace(0, n_sub, world + 1, dtype=np.int64)
    my_i0, my_i1 = int(bounds[rank]), int(bounds[rank + 1])
    shard_path = os.path.join(tmp_dir, f"sub_shard_{rank}.u16")
    my_lens = []
    bos_id, eos_id = ctok.bos_id, ctok.eos_id
    bs_enc = 64

    with open(shard_path, "wb") as f_sh:
        for i0 in range(my_i0, my_i1, bs_enc):
            i1 = min(my_i1, i0 + bs_enc)
            texts = []
            flags = []
            for idx in range(i0, i1):
                s, hb, he = src_dec.decode_body(src_toks, int(sub_offs[idx, 0]), int(sub_offs[idx, 1]))
                texts.append(s)
                flags.append((hb, he))
            enc_list = ctok.encode_batch(texts, num_threads=threads_per_rank)
            parts = []
            for ids, (hb, he) in zip(enc_list, flags):
                n_i = len(ids) + int(hb) + int(he)
                arr = np.empty(n_i, dtype=np.uint16)
                pos = 0
                if hb:
                    arr[0] = bos_id
                    pos = 1
                if ids:
                    arr[pos : pos + len(ids)] = ids
                    pos += len(ids)
                if he:
                    arr[pos] = eos_id
                parts.append(arr)
                my_lens.append(n_i)
            if parts:
                np.concatenate(parts).tofile(f_sh)

    if use_ddp and world > 1:
        all_lens = [None] * world
        dist.all_gather_object(all_lens, my_lens)
    else:
        all_lens = [my_lens]

    flat_lens = [ln for sub in all_lens for ln in sub]
    ends = np.cumsum(np.asarray(flat_lens, dtype=np.int64))
    starts = np.empty_like(ends)
    if len(ends) > 0:
        starts[0] = 0
        starts[1:] = ends[:-1]
    offs = np.stack([starts, ends], axis=1)
    total_toks = int(ends[-1]) if len(ends) else 0
    merged_path = os.path.join(tmp_dir, "tokens_sub.u16")

    if rank == 0:
        mm = np.memmap(merged_path, dtype=np.uint16, mode="w+", shape=(max(1, total_toks),))
        del mm
    if use_ddp and world > 1:
        dist.barrier()

    my_tok_off = int(offs[my_i0, 0]) if my_i0 < my_i1 else 0
    my_tok_cnt = int(offs[my_i1 - 1, 1] - my_tok_off) if my_i0 < my_i1 else 0
    if my_tok_cnt > 0:
        mm_w = np.memmap(merged_path, dtype=np.uint16, mode="r+", shape=(max(1, total_toks),))
        with open(shard_path, "rb") as f_in:
            rem = my_tok_cnt
            dst_pos = my_tok_off
            blk = 1 << 22
            while rem > 0:
                take = min(rem, blk)
                chunk = np.fromfile(f_in, dtype=np.uint16, count=take)
                if chunk.size == 0:
                    break
                mm_w[dst_pos : dst_pos + chunk.size] = chunk
                dst_pos += chunk.size
                rem -= chunk.size
        mm_w.flush()
        del mm_w
    try:
        os.unlink(shard_path)
    except OSError:
        pass
    if use_ddp and world > 1:
        dist.barrier()

    toks = np.memmap(merged_path, dtype=np.uint16, mode="r", shape=(max(1, total_toks),))
    return toks, offs, tmp_dir, round(time.perf_counter() - t0, 2)


def _eval_docs_decomposed(
    mdl,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    ctok: M.CopyTikTok,
    eot_id: int,
    toks_np,
    cats_np,
    offs: np.ndarray,
    doc_ids,
    pb_lens: np.ndarray,
    device: torch.device,
    max_windows: int = 2,
):
    """Exact sliding-window tool_args BPB decomposed per doc into `(total, args_synth cat=6, args_copy cat=7)`.

    Computes `lm_head` matmul ONLY on `cat in (6, 7)` positions (~10% of tokens) — bit-exact with
    `PS._eval_doc_sliding` while 10x faster and lower memory.
    """
    mdl.eval()
    T_w = int(mdl.c["seq_len"])
    stride = max(1, T_w // 2)
    n_docs = len(doc_ids)
    bits_tot = np.zeros(n_docs, dtype=np.float64)
    bytes_tot = np.zeros(n_docs, dtype=np.int64)
    bits_syn = np.zeros(n_docs, dtype=np.float64)
    bytes_syn = np.zeros(n_docs, dtype=np.int64)
    bits_cpy = np.zeros(n_docs, dtype=np.float64)
    bytes_cpy = np.zeros(n_docs, dtype=np.int64)
    inv_ln2 = 1.0 / math.log(2.0)

    with torch.no_grad():
        W_head = mdl.lm_head.weight
        for idx, d in enumerate(doc_ids):
            lo, hi = int(offs[d, 0]), int(offs[d, 1])
            n_w = 0
            for w_lo, w_hi, sc_start in PS._iter_doc_windows(lo, hi, T_w, stride):
                if n_w >= max_windows:
                    break
                n_w += 1
                ids_np = np.asarray(toks_np[w_lo:w_hi], dtype=np.int64)
                T = int(ids_np.size)
                if T < 2:
                    continue
                cats_w = np.asarray(cats_np[w_lo:w_hi], dtype=np.uint8)
                tgt_cats = cats_w[1:T]
                m_syn = tgt_cats == 6
                m_cpy = tgt_cats == 7
                m_any = m_syn | m_cpy
                if sc_start > 0:
                    cut = max(0, sc_start - 1)
                    m_syn[:cut] = False
                    m_cpy[:cut] = False
                    m_any[:cut] = False
                if not bool(m_any.any()):
                    continue

                ids_1d = torch.from_numpy(ids_np).to(device)
                cu, _, pos_ids, dk = M.doc_boundaries_and_pos(ids_1d.unsqueeze(0), eos_id=ctok.eos_id)
                cos = rope_cos.index_select(0, pos_ids)
                sin = rope_sin.index_select(0, pos_ids)
                lp = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
                sloc = (~dk) | (ids_1d == eot_id) if eot_id >= 0 else (~dk)
                h = mdl.hidden(ids_1d, cos, sin, dk, cu, max(1, T), log_pos=lp, sink_local=sloc)

                pos_np = np.flatnonzero(m_any)
                pos_t = torch.from_numpy(pos_np).to(device=device, dtype=torch.long)
                h_sel = h.index_select(0, pos_t)
                W = W_head.to(h_sel.dtype)
                tgt = ids_1d[pos_t + 1]

                # Chunked head projection for safety even on very dense tool_args spans
                n_sel = int(pos_t.numel())
                nll_sel = torch.empty(n_sel, dtype=torch.float32, device=device)
                for c0 in range(0, n_sel, 2048):
                    c1 = min(n_sel, c0 + 2048)
                    logits_c = (h_sel[c0:c1] @ W.t()).float()
                    lp_c = F.log_softmax(logits_c, dim=-1)
                    nll_sel[c0:c1] = -lp_c.gather(1, tgt[c0:c1].unsqueeze(1)).squeeze(1)

                bits_sel = nll_sel.detach().cpu().numpy().astype(np.float64) * inv_ln2
                tgt_np = ids_np[pos_np + 1]
                b_sel = pb_lens[tgt_np]
                is_syn = m_syn[pos_np]
                is_cpy = m_cpy[pos_np]

                bits_tot[idx] += float(bits_sel.sum())
                bytes_tot[idx] += int(b_sel.sum())
                if bool(is_syn.any()):
                    bits_syn[idx] += float(bits_sel[is_syn].sum())
                    bytes_syn[idx] += int(b_sel[is_syn].sum())
                if bool(is_cpy.any()):
                    bits_cpy[idx] += float(bits_sel[is_cpy].sum())
                    bytes_cpy[idx] += int(b_sel[is_cpy].sum())

    def _ratio(bt, by):
        sb = int(by.sum())
        return float(bt.sum() / sb) if sb > 0 else 99.0

    return {
        "bpb": _ratio(bits_tot, bytes_tot),
        "bpb_synth": _ratio(bits_syn, bytes_syn),
        "bpb_copy": _ratio(bits_cpy, bytes_cpy),
        "bytes_tot": int(bytes_tot.sum()),
        "bytes_synth": int(bytes_syn.sum()),
        "bytes_copy": int(bytes_cpy.sum()),
        "doc_bits_tot": bits_tot,
        "doc_bytes_tot": bytes_tot,
        "doc_bits_syn": bits_syn,
        "doc_bytes_syn": bytes_syn,
        "doc_bits_cpy": bits_cpy,
        "doc_bytes_cpy": bytes_cpy,
    }


def _paired_bootstrap_ci(
    bits_a: np.ndarray,
    bytes_a: np.ndarray,
    bits_b: np.ndarray,
    bytes_b: np.ndarray,
    n_boot: int = 2000,
    seed: int = 2026,
):
    """Paired repo-level bootstrap CI for `BPB(a) - BPB(b)` (negative = `a` beats `b`)."""
    valid = (bytes_a > 0) & (bytes_b > 0)
    if not bool(valid.any()):
        return dict(delta=0.0, se=0.0, ci_lo=0.0, ci_hi=0.0, p_win=0.5, n_valid=0)
    ba = bits_a[valid].astype(np.float64)
    ya = bytes_a[valid].astype(np.float64)
    bb = bits_b[valid].astype(np.float64)
    yb = bytes_b[valid].astype(np.float64)
    n = ba.size
    delta = float(ba.sum() / ya.sum() - bb.sum() / yb.sum())
    if n < 2:
        return dict(delta=delta, se=0.0, ci_lo=delta, ci_hi=delta, p_win=float(delta < 0.0), n_valid=int(n))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bpb_a = ba[idx].sum(axis=1) / np.maximum(1.0, ya[idx].sum(axis=1))
    bpb_b = bb[idx].sum(axis=1) / np.maximum(1.0, yb[idx].sum(axis=1))
    diffs = bpb_a - bpb_b
    return dict(
        delta=delta,
        se=float(np.std(diffs, ddof=1)),
        ci_lo=float(np.percentile(diffs, 2.5)),
        ci_hi=float(np.percentile(diffs, 97.5)),
        p_win=float(np.mean(diffs < 0.0)),
        n_valid=int(n),
    )


def _select_repo_stratified_subset(
    src_offs: np.ndarray,
    meta_res,
    n_val_target: int,
    target_src_toks: int,
    seed: int,
):
    """Select `n_val` unseen-repo `resolved=1` val docs + disjoint repo-stratified train candidate docs."""
    N = len(src_offs)
    lens = np.maximum(0, src_offs[:, 1] - src_offs[:, 0]).astype(np.int64)
    if meta_res is not None:
        res_arr, repos, insts = meta_res
        N_meta = len(res_arr)
    else:
        res_arr = np.full(N, -1, dtype=np.int8)
        repos = [f"doc_{i}" for i in range(N)]
        insts = [f"inst_{i}" for i in range(N)]
        N_meta = N

    repo_to_docs: dict[str, list[int]] = {}
    for i in range(N_meta):
        rk = repos[i] if repos[i] else f"__anon_{i}"
        repo_to_docs.setdefault(rk, []).append(i)

    res1_repos = [rk for rk, dlist in repo_to_docs.items() if any(int(res_arr[d]) == 1 for d in dlist)]
    use_res1 = len(res1_repos) >= 4
    cand_val_repos = list(res1_repos if use_res1 else repo_to_docs.keys())

    rng = np.random.default_rng(seed + 41)
    order_val = rng.permutation(len(cand_val_repos))
    n_val = min(int(n_val_target), max(2, len(cand_val_repos) // 4))
    val_repo_set = set()
    val_src_idxs = []
    for k in order_val[:n_val]:
        rk = cand_val_repos[int(k)]
        val_repo_set.add(rk)
        dlist = repo_to_docs[rk]
        elig = [d for d in dlist if int(res_arr[d]) == 1] if use_res1 else dlist
        elig.sort(key=lambda d: int(lens[d]))
        val_src_idxs.append(int(elig[len(elig) // 2]))

    val_excl_src = set()
    for rk in val_repo_set:
        val_excl_src.update(repo_to_docs[rk])
    if N_meta < N:
        # Exclude unscanned tail from BPE fitting so zero val_repo docs can leak into tokenizer merges
        val_excl_src.update(range(N_meta, N))

    rem_repos = [rk for rk in repo_to_docs.keys() if rk not in val_repo_set]
    rng2 = np.random.default_rng(seed + 43)
    rem_order = rng2.permutation(len(rem_repos))

    train_cand_src = []
    train_repos_used = 0
    acc_toks = 0
    for k in rem_order:
        rk = rem_repos[int(k)]
        dlist = repo_to_docs[rk]
        train_cand_src.extend(dlist)
        train_repos_used += 1
        acc_toks += int(sum(int(lens[d]) for d in dlist))
        if target_src_toks > 0 and acc_toks >= target_src_toks and train_repos_used >= 16:
            break

    val_src_set = set(val_src_idxs)
    sub_src_idxs = sorted(set(train_cand_src) | val_src_set)
    src_to_sub = {s: j for j, s in enumerate(sub_src_idxs)}
    val_sub_idxs = [src_to_sub[s] for s in val_src_idxs]
    train_sub_idxs = [src_to_sub[s] for s in train_cand_src]

    sub_res = np.asarray([int(res_arr[s]) for s in sub_src_idxs], dtype=np.int8)
    sub_repos = [repos[s] for s in sub_src_idxs]
    sub_insts = [insts[s] for s in sub_src_idxs]

    info = {
        "n_total_corpus": int(N),
        "n_val_repos": int(len(val_repo_set)),
        "n_val_docs": int(len(val_sub_idxs)),
        "n_val_excl_docs": int(len(val_excl_src)),
        "n_train_repos": int(train_repos_used),
        "n_train_cand_docs": int(len(train_sub_idxs)),
        "train_cand_src_toks": int(acc_toks),
        "use_res1_holdout": bool(use_res1),
    }
    return sub_src_idxs, val_sub_idxs, train_sub_idxs, val_excl_src, (sub_res, sub_repos, sub_insts), info


def run_b1_8arm_screen(
    T_mod,
    args,
    clock,
    out_dir: str,
    rank: int,
    world: int,
    device: torch.device,
    use_ddp: bool,
    t_wall0: float,
):
    """Run 8 independent `world=1` B1a/B1b arms in parallel across GPUs with paired bootstrap CI."""
    split_dir = os.path.join(args.data, "train")
    src_toks, src_offs = T_mod.load_source_tokens(split_dir)
    tok_src_path = M.resolve_tokenizer_path(os.path.join(args.data, "tokenizer.json"), args.data)
    src_dec = T_mod.SourceDecoder(tok_src_path)
    N_corpus = len(src_offs)

    smoke_mode = (0 < args.max_steps <= 32) or (args.seq_len <= 4096)
    n_val_target = int(args.b1_val_docs) if not smoke_mode else min(int(args.b1_val_docs), 12)
    n_probe_target = int(args.b1_train_probe_docs) if not smoke_mode else min(int(args.b1_train_probe_docs), 12)
    target_src_toks = int(args.b1_subset_src_toks) if not smoke_mode else 0

    # 1. Rank-0 metadata scan + zero-leakage repo-stratified subset selection + CopyTikTok BPE fit
    meta_s = 0.0
    t_tok_fit = 0.0
    tok_save_path = os.path.join(out_dir, "custom_tok.json")
    sub_meta_obj = [None]

    if rank == 0:
        os.makedirs(out_dir, exist_ok=True)
        scan_cap = 0 if smoke_mode else 8000
        scanner = T_mod.AsyncMetadataScanner(split_dir, N_corpus, timeout_s=180.0, max_records=scan_cap)
        meta_res, meta_s, meta_err = scanner.join()
        if meta_err or meta_res is None:
            print(f"[b1_8arm] metadata fallback ({meta_err or 'no_source'}) in {meta_s:.1f}s", flush=True)
            meta_res = None
        else:
            print(f"[b1_8arm] metadata scanned N={len(meta_res[0])}/{N_corpus} in {meta_s:.1f}s", flush=True)

        sub_src_idxs, val_sub_idxs, train_sub_idxs, val_excl_src, sub_meta_tuple, sel_sub_info = (
            _select_repo_stratified_subset(
                src_offs, meta_res, n_val_target=n_val_target, target_src_toks=target_src_toks, seed=args.seed
            )
        )
        t_f0 = time.perf_counter()
        ctok = T_mod.fit_copy_tokenizer(
            src_toks, src_offs, src_dec,
            target_vocab=int(args.target_vocab),
            fit_docs=min(int(args.tok_fit_docs), 800 if not smoke_mode else 128),
            seed=args.seed,
            pat_str=M.ISO_HOMO_COPY_BPE_PAT,
            exclude_src_set=val_excl_src,
            slice_toks=int(args.tok_fit_slice_toks),
            max_mb=36.0 if not smoke_mode else 4.0,
            tc_frac=float(args.tok_fit_tc_frac),
        )
        ctok.save(tok_save_path)
        t_tok_fit = time.perf_counter() - t_f0
        sub_offs_np = src_offs[np.asarray(sub_src_idxs, dtype=np.int64)]
        sub_meta_obj = [{
            "sub_offs": sub_offs_np,
            "val_sub_idxs": val_sub_idxs,
            "train_sub_idxs": train_sub_idxs,
            "sub_res": sub_meta_tuple[0],
            "sub_repos": sub_meta_tuple[1],
            "sub_insts": sub_meta_tuple[2],
            "sel_sub_info": sel_sub_info,
            "meta_s": float(meta_s),
            "tok_fit_s": float(t_tok_fit),
        }]
        print(
            f"[b1_8arm] setup_meta={meta_s:.1f}s tok_fit={t_tok_fit:.1f}s "
            f"val={sel_sub_info['n_val_docs']}({sel_sub_info['n_val_repos']} repos) "
            f"train_cand={sel_sub_info['n_train_cand_docs']}({sel_sub_info['n_train_repos']} repos, "
            f"{sel_sub_info['train_cand_src_toks']/1e6:.1f}M src toks)",
            flush=True,
        )

    if use_ddp and world > 1:
        dist.broadcast_object_list(sub_meta_obj, src=0)
    sm_pack = sub_meta_obj[0]
    sub_offs_np = sm_pack["sub_offs"]
    val_sub_idxs = list(sm_pack["val_sub_idxs"])
    sub_res = sm_pack["sub_res"]
    sub_repos = sm_pack["sub_repos"]
    sub_insts = sm_pack["sub_insts"]
    sel_sub_info = sm_pack["sel_sub_info"]
    ctok = M.CopyTikTok.load(tok_save_path)

    # 2. Parallel retokenization & pretagging of ONLY the ~1,150 subset docs across all ranks (~2-4s on H100!)
    retok_tmp_dir = None
    loader = None
    try:
        toks, offs, retok_tmp_dir, retok_s = _retok_subset_parallel(
            T_mod, src_toks, sub_offs_np, src_dec, ctok, out_dir, rank, world, use_ddp
        )
        tagger = T_mod.ToolArgsTokenTagger(ctok)
        cats_mmap, pretag_s = T_mod.pretag_corpus_parallel(
            toks, offs, tagger, ctok.eos_id, retok_tmp_dir, rank, world, use_ddp
        )
        T_final = int(args.seq_len)
        val_set = set(val_sub_idxs)
        sub_meta_for_plan = (sub_res, sub_repos, sub_insts)

        prompt_hashes, sess_hashes, shard_of, n_prompts, eff_shards = T_mod.compute_prompt_hashes_and_shards(
            toks, offs, tagger, int(args.stratify_shards), int(args.seed) + 1000
        )

        # Build exact sr-37 selection plan strictly over the non-val subset docs
        p_inc, repo_ids_arr, sel_stats = T_mod.compute_selection_plan(
            offs, sub_meta_for_plan, prompt_hashes, val_set,
            T=T_final,
            one_win_per_sess=bool(args.one_win_per_sess),
            tier_a_frac=float(args.tier_a_frac),
            repo_alpha=float(args.repo_alpha),
            res0_rel=float(args.res0_rel),
            dup_rel=float(args.dup_rel),
        )
        resampler = T_mod.GoldenEpochResampler(p_inc, repo_ids_arr, val_set, seed=args.seed + 777)

        # Compute exact expected selected tokens per epoch under sr-37's sampler (from epoch 0 draw!)
        ep0_docs = [int(d) for d in np.flatnonzero(resampler.sample_mask(0))]
        ep0_toks = 0
        for d in ep0_docs:
            ln = int(offs[d, 1] - offs[d, 0])
            ep0_toks += min(ln, T_final) if bool(args.one_win_per_sess) else ln
        ep0_toks = max(T_final, ep0_toks)

        # Pick length-matched in-train `resolved=1` probe docs with tool_args from `ep0_docs`
        eval_max_win = 1 if smoke_mode else 2
        ep0_res1 = [int(d) for d in ep0_docs if int(sub_res[d]) == 1]
        if len(ep0_res1) < 2:
            ep0_res1 = list(ep0_docs)
        ep0_with_args = PS._filter_docs_with_args(
            ep0_res1, cats_mmap, offs, T_final, max(1, T_final // 2), max_windows=eval_max_win
        )
        if len(ep0_with_args) >= 2:
            ep0_res1 = ep0_with_args
        ep0_res1.sort(key=lambda d: int(offs[d, 1] - offs[d, 0]))
        n_probe = min(n_probe_target, len(ep0_res1))
        if n_probe >= len(ep0_res1):
            train_probe_docs = list(ep0_res1)
        else:
            q_idx = np.linspace(0, len(ep0_res1) - 1, n_probe, dtype=np.int64)
            train_probe_docs = [ep0_res1[int(qi)] for qi in q_idx]

        # Initialize nanotb judge clock cleanly and broadcast shared training budget
        clock.init(out_dir)
        raw_budget_s = float(clock.budget_seconds())
        eff_budget_s = min(raw_budget_s, 860.0)
        if rank == 0:
            wall_so_far = time.perf_counter() - t_wall0
            rem_wall = max(30.0, eff_budget_s - wall_so_far - float(args.b1_post_reserve_s))
            arm_train_budget = min(float(args.b1_arm_train_s), rem_wall)
            wall_stop_s = max(wall_so_far + 25.0, eff_budget_s - float(args.b1_post_reserve_s))
            bcast_t = [arm_train_budget, wall_stop_s]
            print(
                f"[b1_8arm] retok={retok_s:.1f}s pretag={pretag_s:.1f}s "
                f"ep0_docs={len(ep0_docs)} ep0_toks={ep0_toks/1e6:.2f}M "
                f"val={len(val_sub_idxs)} train_probe={len(train_probe_docs)} "
                f"arm_train_budget={arm_train_budget:.1f}s raw_budget={raw_budget_s:.1f}s wall_so_far={wall_so_far:.1f}s",
                flush=True,
            )
        else:
            bcast_t = [0.0, 0.0]
        if use_ddp and world > 1:
            dist.broadcast_object_list(bcast_t, src=0)
        arm_train_budget, wall_stop_s = float(bcast_t[0]), float(bcast_t[1])

        # Select which arm this rank runs
        if str(args.b1_arm_ids).strip():
            arm_id_list = [int(x.strip()) for x in str(args.b1_arm_ids).split(",") if x.strip()]
        else:
            arm_id_list = list(range(len(ARM_SPECS)))
        my_arm_id = arm_id_list[rank % len(arm_id_list)]
        arm = dict(ARM_SPECS[my_arm_id])
        arm_name = arm["arm_name"]

        # Exact sr-37 16K -> 32K single-GPU stages (constant 65,536 tok/step on H100!)
        m_layers = int(args.b1_layers)
        m_hidden = int(args.b1_hidden)
        m_mlp_dim = int(args.b1_mlp_dim)
        m_head_dim = int(args.head_dim)
        m_heads = m_hidden // m_head_dim
        m_kv_heads = m_heads
        m_lr_mult = float(args.lr_mult)

        B_arm_final = max(1, int(args.b1_batch))
        if T_final >= 512 and not smoke_mode:
            T1 = max(128, T_final // 2)
            B1 = B_arm_final * 2
            stages = [(T1, B1, 0.25), (T_final, B_arm_final, 2.0)]
        else:
            stages = [(T_final, B_arm_final, 2.0)]
        toks_per_step = int(T_final * B_arm_final)
        max_local_toks = max(T_s * B_s for (T_s, B_s, _) in stages)

        steps_per_epoch = max(1.0, float(ep0_toks) / float(toks_per_step))
        base_scale = (512.0 / m_hidden) ** 0.5 * m_lr_mult
        peak_lr = 0.02 * base_scale
        peak_adam_lr = 0.008 * base_scale
        peak_mtp_lr = 0.003 * base_scale

        # Exact dimensionless per-epoch e-folding WD calibration!
        wd_ep = float(arm["wd_efolds_per_epoch"])
        if wd_ep > 0.0:
            m_muon_wd = wd_ep / max(1e-6, steps_per_epoch * peak_lr)
            m_head_wd = m_muon_wd
            m_emb_wd = 2.0 * m_muon_wd
        else:
            m_muon_wd = m_head_wd = m_emb_wd = 0.0

        # Build model (`arm_world=1`, identical seed across all 8 arms!)
        if not args.smem_ce and device.type == "cuda":
            CK._CE_KERNEL_CACHE[(torch.cuda.current_device(), ctok.vocab_size)] = None
        if args.compile and device.type == "cuda":
            OZ.compile_optim_helpers()

        m_seed = int(args.seed)
        torch.manual_seed(m_seed)
        if device.type == "cuda":
            torch.cuda.manual_seed(m_seed)

        holo_gammas = tuple(float(x.strip()) for x in args.holo_gammas.split(",") if x.strip())
        eot_id_tok = ctok.token_to_id("<|eot_id|>")
        eot_id = -1 if eot_id_tok is None else int(eot_id_tok)
        m_win_sched = [int(x.strip()) for x in args.window_schedule.split(",") if x.strip()] if args.window_schedule else None

        m_layer_windows = []
        for l_i in range(m_layers):
            if m_win_sched:
                w_raw = int(m_win_sched[l_i % len(m_win_sched)])
                m_layer_windows.append(-1 if (w_raw < 0 or l_i == m_layers - 1) else w_raw)
            else:
                pat = args.window_pattern.upper()
                is_long = (pat[l_i % len(pat)] == "L") or (l_i == m_layers - 1)
                m_layer_windows.append(-1 if is_long else int(args.short_window))

        mcfg = dict(
            M.CONFIG,
            vocab=ctok.vocab_size,
            bos_id=ctok.bos_id,
            eos_id=ctok.eos_id,
            eot_id=eot_id,
            layers=m_layers,
            hidden=m_hidden,
            mlp_dim=m_mlp_dim,
            heads=m_heads,
            kv_heads=m_kv_heads,
            gate_groups=int(args.gate_groups),
            head_dim=m_head_dim,
            rope_dim=int(args.rope_dim),
            seq_len=T_final,
            short_window=int(args.short_window),
            window_pattern=str(args.window_pattern),
            window_schedule=m_win_sched,
            rope_theta=float(args.rope_theta),
            unet_skips=bool(args.unet_skips),
            global_shift_nope=bool(args.global_shift_nope),
            diag_beta_low=float(args.diag_beta_low),
            diag_beta_high=float(args.diag_beta_high),
            use_ctw_isocopy=bool(args.use_ctw_isocopy),
            use_holo=bool(args.use_holo),
            use_lexmix_v=bool(args.use_lexmix_v),
            use_ssmax=bool(args.use_ssmax),
            use_ptr_sink=bool(args.use_ptr_sink),
            use_recency=bool(args.use_recency),
            use_lexsym_init=bool(args.use_lexsym_init),
            s_iso_init=float(args.s_iso_init),
            ctw0_diag_init=float(args.ctw0_diag_init),
            ctw0_bias_init=float(args.ctw0_bias_init),
            holo_gammas=holo_gammas,
            atom_init=float(args.atom_init),
            emb_drop=float(arm["emb_drop"]),
            h_drop=float(arm["h_drop"]),
            mlp_drop=float(arm["mlp_drop"]),
            drop_path=float(arm["drop_path"]),
        )
        model = M.MHGAU(mcfg).to(device)
        model.reset_parameters(m_seed)
        model.train()

        # Standalone `world=1` ZeRO-1/NorMuonH optimizer (ZERO NCCL collectives during training!)
        opt = OZ.ShardedSplitMuonH(
            model, rank=0, world=1,
            horizon_b2=bool(args.horizon_b2),
            mom_warm_steps=200,
            emb_wd=m_emb_wd,
            muon_wd=m_muon_wd,
            head_wd=m_head_wd,
        )
        if args.compile and device.type == "cuda":
            opt.warmup_compiled_helpers()
        rope_cos, rope_sin = M.rope_tables(T_final, int(args.rope_dim), float(args.rope_theta), device)

        # Standalone `world=1` MTP adapter + fused CE workspace
        use_mtp = (float(args.mtp2_weight) > 0.0 or float(args.mtp3_weight) > 0.0) and int(args.mtp_cap) > 0
        mtp_cap = min(int(args.mtp_cap), max_local_toks)
        if use_mtp:
            mtp_mod = T_mod.ToolCallMTPAdapter(m_hidden, eps=mcfg["eps"]).to(device)
            mtp_mod.init_weights(m_seed)
            mtp_params = list(mtp_mod.parameters())
            mtp_opt = torch.optim.AdamW(
                mtp_params, lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01,
                fused=torch.cuda.is_available(),
            )
            mtp_ws = CK.DenseBF16CEWorkspace(
                chunk=mtp_cap, vocab=ctok.vocab_size, hidden=m_hidden, device=device, world=1, alloc_wgrad=False
            )
            mtp_zero_amask = torch.zeros(mtp_cap, dtype=torch.float32, device=device)
        else:
            mtp_mod = mtp_opt = mtp_ws = mtp_zero_amask = None

        ce_chunk_eff = min(int(args.ce_chunk), max_local_toks)
        ce_ws = CK.DenseBF16CEWorkspace(
            chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=m_hidden, device=device, world=1
        )
        args_stats_out = [
            torch.zeros((), dtype=torch.float32, device=device),
            torch.zeros((), dtype=torch.float32, device=device),
        ]

        # Exact sr-37 category LUTs & conjugate lookup
        probe_counts, w_tc_shell, w_reply, anneal_min = T_mod.probe_corpus_adaptation(
            cats_mmap, offs, args
        )
        anneal_min_dead = (
            float(args.anneal_min_dead)
            if float(args.anneal_min_dead) >= 0.0
            else (1.0 if anneal_min >= 0.999 else 0.25)
        )
        anneal_min_src = 1.0 if anneal_min >= 0.999 else max(0.50, float(anneal_min))
        w_dead_lut = torch.tensor([args.w_tool, 0.0, 0.0, args.w_think, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
        w_ctx_lut = torch.tensor([0.0, args.w_sys, args.w_user, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
        w_src_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_copy_src], dtype=torch.float32, device=device)
        w_synth_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=torch.float32, device=device)
        w_copy_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=torch.float32, device=device)
        mtp_cat_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0], dtype=torch.float32, device=device)
        # CtxHomoConj (credit sr-26 #ec98d22): keep cat 6/7 (<tool_args>) free of illegal unescaped JSON char mass
        conj_cat_lut = torch.tensor([True, False, True, True, False, False, False, False, True], dtype=torch.bool, device=device)

        phi_lut_gpu = torch.from_numpy(tagger.phi_arr).to(device=device, dtype=torch.long)
        has_conj_vocab = bool(int(np.sum(tagger.phi_arr >= 0)) > 0 and args.beta_conj_max > 0.0)

        use_direct_leaf = (device.type == "cuda") or (M.TK._TRITON_CPU and M.TK._HAS_TRITON)
        pb_lens = np.array([len(b) for b in ctok.pb], dtype=np.int64)

        # Identical StageLoader (`rank=0, world=1`, identical seed!) on all 8 arms
        def pack_fn(T_stage: int, ep: int):
            cw = min(int(args.ctx_warmup), T_stage // 4)
            return T_mod.pack_epoch_sharded_bins(
                offs, T_stage, shard_of, eff_shards, resampler, sess_hashes,
                one_win_per_sess=bool(args.one_win_per_sess),
                ctx_warmup=cw,
                epoch=ep,
                layer_windows=m_layer_windows,
                win_jitter=bool(args.win_jitter),
            )

        epoch_cache = {}
        for (T_s, _, _) in stages:
            if (T_s, 0) not in epoch_cache:
                epoch_cache[(T_s, 0)] = pack_fn(T_s, 0)

        cur_stg = 0
        stage_steps = 0
        loader = T_mod.StageLoader(
            toks, cats_mmap, stages[0][0], stages[0][1],
            0, 1, m_seed + 1000,
            ctok.bos_id, ctok.eos_id, int(args.work_match_block), epoch_cache, pack_fn,
            start_ep=0, start_frac=0.0,
        )

        m_emb_drop = float(arm["emb_drop"])
        m_h_drop = float(arm["h_drop"])
        m_mlp_drop = float(arm["mlp_drop"])
        m_head_drop = float(arm["head_drop"])
        m_drop_path = float(arm["drop_path"])
        m_drop_anneal_start = float(arm["drop_anneal_start"])

        def _reg_scale(t_frac: float) -> float:
            if m_drop_anneal_start >= 1.0 or t_frac <= m_drop_anneal_start:
                return 1.0
            return max(0.0, 1.0 - (t_frac - m_drop_anneal_start) / max(1e-6, 1.0 - m_drop_anneal_start))

        def _aux_sched(t_frac: float, af_cur: float):
            if t_frac <= args.anneal_start:
                af_dead = af_src = 1.0
            else:
                ap = min(1.0, max(0.0, (t_frac - args.anneal_start) / max(1e-6, 1.0 - args.anneal_start)))
                af_dead = 1.0 - (1.0 - anneal_min_dead) * ap
                af_src = 1.0 - (1.0 - anneal_min_src) * ap
            p_cal = min(1.0, max(0.0, (t_frac - args.stage2_end) / 0.20))
            w6_cur = (1.0 - p_cal) * args.w_args_synth + p_cal * args.w_args
            w7_cur = (1.0 - p_cal) * args.w_args_copy + p_cal * args.w_args
            if t_frac >= args.stage2_end:
                stg12 = 0.0
            elif t_frac <= args.stage1_end:
                stg12 = 1.0
            else:
                stg12 = 1.0 - (t_frac - args.stage1_end) / max(1e-6, args.stage2_end - args.stage1_end)
            return (
                af_dead, af_src, w6_cur, w7_cur,
                (args.beta_conj_max * stg12) if has_conj_vocab else 0.0,
                (args.mtp2_weight * stg12) if use_mtp else 0.0,
                (args.mtp3_weight * stg12) if use_mtp else 0.0,
            )

        def run_step(batch_tuple, lr_cur: float, adam_lr_cur: float, af_cur: float, mom_cd_cur: float, t_frac_cur: float, step_idx: int):
            ids, cu, mx, pos_ids, doc_keep, tgt, cat_tgt, valid = batch_tuple
            vf = valid.to(torch.float32)
            cat_idx = cat_tgt.long()
            af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur = _aux_sched(t_frac_cur, af_cur)
            rs_reg = _reg_scale(t_frac_cur)
            model.set_reg_rates(
                emb_drop=m_emb_drop * rs_reg,
                h_drop=m_h_drop * rs_reg,
                mlp_drop=m_mlp_drop * rs_reg,
                drop_path=m_drop_path * rs_reg,
            )
            head_drop_cur = m_head_drop * rs_reg

            w_lut_cur = (
                af_dead * w_dead_lut + af_cur * w_ctx_lut + af_src * w_src_lut
                + w6_cur * w_synth_lut + w7_cur * w_copy_lut
            )
            w_tot = w_lut_cur.index_select(0, cat_idx) * vf
            a_mask = ((cat_tgt == 6) | (cat_tgt == 7)).to(torch.float32) * vf

            if beta_conj_cur > 0.0:
                raw_phi = phi_lut_gpu.index_select(0, tgt)
                use_conj = conj_cat_lut.index_select(0, cat_idx) & valid
                conj_tgt = torch.where(use_conj, raw_phi, -1)
            else:
                conj_tgt = None

            mtp_active = use_mtp and (lam2_cur > 0.0 or lam3_cur > 0.0)
            idx2 = idx3 = w2_sel = w3_sel = None
            w2_sum = torch.zeros((), dtype=torch.float32, device=device)
            w3_sum = torch.zeros((), dtype=torch.float32, device=device)
            if mtp_active:
                N_loc = valid.shape[0]
                if lam2_cur > 0.0 and N_loc >= 2:
                    valid2 = valid[:-1] & valid[1:]
                    w2_cand = mtp_cat_lut.index_select(0, cat_idx[1:]) * valid2.to(torch.float32)
                    # Unbiased-MTP (credit sr-26 #ec98d22): break equal-weight ties across full 32K batch
                    w2_key = w2_cand + 1e-4 * torch.rand_like(w2_cand) * (w2_cand > 0.0).to(torch.float32)
                    _, idx2 = torch.topk(w2_key, k=min(mtp_cap, N_loc - 1), largest=True, sorted=False)
                    w2_sel = w2_cand.index_select(0, idx2)
                    w2_sum = w2_sel.sum()
                if lam3_cur > 0.0 and N_loc >= 3:
                    valid3 = valid[:-2] & valid[1:-1] & valid[2:]
                    w3_cand = mtp_cat_lut.index_select(0, cat_idx[2:]) * valid3.to(torch.float32)
                    w3_key = w3_cand + 1e-4 * torch.rand_like(w3_cand) * (w3_cand > 0.0).to(torch.float32)
                    _, idx3 = torch.topk(w3_key, k=min(mtp_cap, N_loc - 2), largest=True, sorted=False)
                    w3_sel = w3_cand.index_select(0, idx3)
                    w3_sum = w3_sel.sum()

            w_stats = torch.stack([w_tot.sum(), w2_sum, w3_sum])
            cos = rope_cos.index_select(0, pos_ids)
            sin = rope_sin.index_select(0, pos_ids)
            log_pos = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
            sink_local = (~doc_keep) | (ids == eot_id) if eot_id >= 0 else (~doc_keep)

            opt.zero_grads()
            if mtp_mod is not None:
                mtp_opt.zero_grad(set_to_none=True)
            head_works = []

            if use_direct_leaf:
                h = model.hidden(
                    ids, cos, sin, doc_keep, cu, mx,
                    log_pos=log_pos, sink_local=sink_local,
                    bf16_layer_views=opt.bf16_layer_views,
                    w_ve_all_leaf=opt.w_ve_all_leaf,
                    drop_step=step_idx, drop_seed=m_seed,
                )
            else:
                h = model.hidden(
                    ids, cos, sin, doc_keep, cu, mx,
                    log_pos=log_pos, sink_local=sink_local,
                    drop_step=step_idx, drop_seed=m_seed,
                )
            if head_drop_cur > 0.0 and model.training:
                h = F.dropout(h, p=head_drop_cur, training=True)

            loss_main = CK.FusedDenseBF16CE.apply(
                h, opt.head_act, tgt, w_tot, a_mask,
                w_stats[0], None, 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
                conj_tgt, beta_conj_cur, True,
            )
            total_loss = loss_main
            if mtp_active:
                W_det = opt.head_act.detach()
                emb_det = model.embed.weight.detach()
                if lam2_cur > 0.0 and idx2 is not None and idx2.numel() > 0:
                    m2 = idx2.numel()
                    z2 = mtp_mod.head2(h.index_select(0, idx2), emb_det.index_select(0, tgt.index_select(0, idx2)))
                    loss2 = CK.FusedDenseBF16CE.apply(
                        z2, W_det, tgt.index_select(0, idx2 + 1), w2_sel, mtp_zero_amask[:m2],
                        w_stats[1], None, 8.0, mtp_ws, None, None, None, None, 0.0, False,
                    )
                    total_loss = total_loss + lam2_cur * loss2
                if lam3_cur > 0.0 and idx3 is not None and idx3.numel() > 0:
                    m3 = idx3.numel()
                    z3 = mtp_mod.head3(
                        h.index_select(0, idx3),
                        emb_det.index_select(0, tgt.index_select(0, idx3)),
                        emb_det.index_select(0, tgt.index_select(0, idx3 + 1)),
                    )
                    loss3 = CK.FusedDenseBF16CE.apply(
                        z3, W_det, tgt.index_select(0, idx3 + 2), w3_sel, mtp_zero_amask[:m3],
                        w_stats[2], None, 8.0, mtp_ws, None, None, None, None, 0.0, False,
                    )
                    total_loss = total_loss + lam3_cur * loss3

            total_loss.backward()

            if not use_direct_leaf:
                for l_idx, blk in enumerate(model.layers):
                    w_uvqk_leaf, wo_leaf, w_gu_leaf, w_down_leaf = opt.bf16_layer_views[l_idx]
                    w_uvqk_leaf.grad = torch.cat(
                        [blk.w_u.weight.grad, blk.w_v.weight.grad, blk.w_q.weight.grad, blk.w_k.weight.grad], dim=0
                    )
                    wo_leaf.grad = blk.w_o.weight.grad
                    if blk.mlp_dim > 0 and w_gu_leaf is not None:
                        if blk.w_gate.weight.grad is not None and blk.w_up.weight.grad is not None:
                            w_gu_leaf.grad = torch.cat([blk.w_gate.weight.grad, blk.w_up.weight.grad], dim=0)
                        else:
                            w_gu_leaf.grad = None
                        w_down_leaf.grad = blk.w_down.weight.grad
                if opt.w_ve_all_leaf is not None:
                    opt.w_ve_all_leaf.grad = torch.cat([blk.w_ve.weight.grad for blk in model.layers], dim=0)
                for p in opt.muon_params:
                    p.grad = None

            opt.step(lr_cur, adam_lr_cur, ce_ws.gW_fp32_pad, head_works, mom_cd_frac=mom_cd_cur, batch_mult=1.0)
            if mtp_active:
                torch.nn.utils.clip_grad_norm_(mtp_params, 1.0)
                mtp_lr = peak_mtp_lr * (lr_cur / max(1e-12, peak_lr))
                for g in mtp_opt.param_groups:
                    g["lr"] = mtp_lr
                mtp_opt.step()
            return loss_main

        n_params = sum(p.numel() for p in model.parameters())
        print(
            f"[arm r{rank}:{arm_name}] L={m_layers} D={m_hidden} mlp={m_mlp_dim} H={m_heads} params={n_params/1e6:.2f}M "
            f"drop=({m_emb_drop},{m_h_drop},{m_mlp_drop},{m_head_drop},dp={m_drop_path},ann={m_drop_anneal_start}) "
            f"wd=(ep={wd_ep},muon={m_muon_wd:.4f},emb={m_emb_wd:.4f}) peak_lr={peak_lr:.5f} steps/ep={steps_per_epoch:.1f}",
            flush=True,
        )

        # Equal-token milestones (epochs -> exact steps)
        ep_targets = [1.0, 2.0, 3.5, 5.0, 6.5] if not smoke_mode else [0.5]
        step_milestones = [(ep, max(1, int(round(ep * steps_per_epoch)))) for ep in ep_targets]
        ms_idx = 0
        milestones_log = []

        # SWA & Dual-EMA accumulators (rank-local CPU FP32 since arm_world=1)
        swa_k = max(0, int(args.swa_k))
        swa_start = float(args.swa_start)
        swa_acc = None
        swa_n = 0
        swa_late_acc = None
        swa_late_n = 0
        swa_late_start = max(swa_start, 0.85)
        next_swa_t = swa_start if swa_k >= 2 else 2.0
        swa_dt = (1.0 - swa_start) / max(1, swa_k - 1) if swa_k >= 2 else 1.0

        ema_every = int(args.ema_every) if not smoke_mode else 2
        if not smoke_mode and ema_every > 40:
            ema_every = 40
        ema_start = float(args.ema_start)
        ema_beta_fast = float(args.ema_beta_fast)
        ema_beta_slow = float(args.ema_beta_slow)
        ema_fast_acc = None
        ema_slow_acc = None
        ema_n = 0

        # Training loop: lockstep across all 8 ranks via nanotb.clock so every arm gets exact equal steps/tokens/epochs
        # while `pure_train_s` measures each arm's true un-barriered GPU step throughput!
        step = 0
        total_tokens = 0
        cum_lr = 0.0
        cum_adam_lr = 0.0
        pure_train_s = 0.0
        eval_overhead_s = 0.0
        t_frac_global = 0.0

        while True:
            # Stage progression (16K x 4 -> 32K x 2 at t=0.25) in lockstep across all ranks
            while cur_stg + 1 < len(stages) and t_frac_global >= stages[cur_stg][2]:
                cur_ep, cur_frac = loader.cursor_state(stage_steps)
                loader.stop()
                cur_stg += 1
                stage_steps = 0
                loader = T_mod.StageLoader(
                    toks, cats_mmap, stages[cur_stg][0], stages[cur_stg][1],
                    0, 1, m_seed + 1000 + cur_stg * 101,
                    ctok.bos_id, ctok.eos_id, int(args.work_match_block), epoch_cache, pack_fn,
                    start_ep=cur_ep, start_frac=cur_frac,
                )

            batch_cur = loader.next(device)
            step += 1
            stage_steps += 1
            t_frac = (
                min(1.0, (step - 0.5) / float(max(1, int(args.max_steps))))
                if args.max_steps > 0
                else t_frac_global
            )
            lr_cur, af_cur, mom_cd_cur = T_mod.clock_wsd_schedule(
                step=step,
                t_frac=t_frac,
                peak_lr=peak_lr,
                warmup_steps=int(args.warmup_steps) if not smoke_mode else 2,
                wsd_decay=float(args.wsd_decay),
                min_lr_frac=float(args.min_lr_frac),
                anneal_start=float(args.anneal_start),
                anneal_min=float(anneal_min),
                mom_cooldown=bool(args.mom_cooldown),
                batch_mult=1.0,
                stage_steps=stage_steps,
                crit_batch_exp=float(args.crit_batch_exp),
                sde_ramp_steps=int(args.sde_ramp_steps),
            )
            adam_lr_cur = peak_adam_lr * (lr_cur / max(1e-12, peak_lr))

            clock.start()
            t_s0 = time.perf_counter()
            loss_t = run_step(batch_cur, lr_cur, adam_lr_cur, af_cur, mom_cd_cur, t_frac, step)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            dt_step = time.perf_counter() - t_s0
            pure_train_s += dt_step
            go_clock = clock.stop()

            total_tokens += stages[cur_stg][0] * stages[cur_stg][1]
            cum_lr += lr_cur
            cum_adam_lr += adam_lr_cur

            # Broadcast rank-0 clocked fraction & clean stop decision (1 tiny 2-float broadcast/step)
            if rank == 0:
                clk_tot = float(clock.total())
                wall_now = time.perf_counter() - t_wall0
                t_frac_next = (
                    min(1.0, step / float(max(1, int(args.max_steps))))
                    if args.max_steps > 0
                    else min(1.0, clk_tot / max(1.0, arm_train_budget))
                )
                hit_stop = (
                    (not go_clock)
                    or (args.max_steps > 0 and step >= int(args.max_steps))
                    or (args.max_steps == 0 and (clk_tot >= arm_train_budget or wall_now >= wall_stop_s))
                )
                ctrl_vec = torch.tensor([t_frac_next, 1.0 if hit_stop else 0.0], dtype=torch.float32, device=device)
            else:
                ctrl_vec = torch.zeros(2, dtype=torch.float32, device=device)
            if use_ddp and world > 1:
                dist.broadcast(ctrl_vec, src=0)
            t_frac_post = float(ctrl_vec[0].item())
            stop_now = bool(ctrl_vec[1].item() > 0.5)
            t_frac_global = t_frac_post

            # Collect SWA & dual-EMA snapshots
            if swa_k >= 2 and t_frac_post >= next_swa_t and swa_n < (swa_k - 1):
                opt.sync_fp32_to_model()
                sd_cpu = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}
                if swa_acc is None:
                    swa_acc = sd_cpu
                else:
                    for k in swa_acc:
                        swa_acc[k].add_(sd_cpu[k])
                swa_n += 1
                if t_frac_post >= swa_late_start:
                    if swa_late_acc is None:
                        swa_late_acc = {k: v.clone() for k, v in sd_cpu.items()}
                    else:
                        for k in swa_late_acc:
                            swa_late_acc[k].add_(sd_cpu[k])
                    swa_late_n += 1
                next_swa_t += swa_dt

            if ema_every > 0 and t_frac_post >= ema_start and (step % ema_every == 0):
                opt.sync_fp32_to_model()
                sd_cpu = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}
                if ema_fast_acc is None:
                    ema_fast_acc = {k: v.clone() for k, v in sd_cpu.items()}
                    ema_slow_acc = {k: v.clone() for k, v in sd_cpu.items()}
                else:
                    for k in ema_fast_acc:
                        ema_fast_acc[k].mul_(ema_beta_fast).add_(sd_cpu[k], alpha=1.0 - ema_beta_fast)
                        ema_slow_acc[k].mul_(ema_beta_slow).add_(sd_cpu[k], alpha=1.0 - ema_beta_slow)
                ema_n += 1

            # Equal-token milestone evaluation (lockstep across all ranks, outside clock.start/stop!)
            while ms_idx < len(step_milestones) and step >= step_milestones[ms_idx][1]:
                ep_m, _ = step_milestones[ms_idx]
                ms_idx += 1
                if stop_now:
                    continue
                t_e0 = time.perf_counter()
                opt.sync_fp32_to_model()
                model.mark_weights_dirty()
                ev_val = _eval_docs_decomposed(
                    model, rope_cos, rope_sin, ctok, eot_id, toks, cats_mmap, offs, val_sub_idxs, pb_lens, device, max_windows=eval_max_win
                )
                ev_tr = _eval_docs_decomposed(
                    model, rope_cos, rope_sin, ctok, eot_id, toks, cats_mmap, offs, train_probe_docs, pb_lens, device, max_windows=eval_max_win
                )
                model.train()
                eval_overhead_s += time.perf_counter() - t_e0
                rec = {
                    "epoch": float(ep_m),
                    "step": int(step),
                    "t_sched": round(t_frac_post, 4),
                    "val_bpb": round(ev_val["bpb"], 6),
                    "val_synth": round(ev_val["bpb_synth"], 6),
                    "val_copy": round(ev_val["bpb_copy"], 6),
                    "train_bpb": round(ev_tr["bpb"], 6),
                    "gap": round(ev_val["bpb"] - ev_tr["bpb"], 6),
                }
                milestones_log.append(rec)
                print(
                    f"[ms r{rank}:{arm_name} ep={ep_m:.1f} st={step:4d} t={t_frac_post:.2f}] "
                    f"tr={rec['train_bpb']:.5f} val={rec['val_bpb']:.5f} gap={rec['gap']:+.5f} "
                    f"(syn={rec['val_synth']:.5f} cpy={rec['val_copy']:.5f})",
                    flush=True,
                )

            if step == 1 or step % (200 if not smoke_mode else 2) == 0:
                tps = total_tokens / max(1e-3, pure_train_s)
                wr = opt.norm_ratios()
                print(
                    f"[r{rank}:{arm_name}] st={step:4d} ep={total_tokens/ep0_toks:4.2f} t={pure_train_s:5.1f}s "
                    f"tok/s={tps/1e6:.3f}M loss={float(loss_t.item()):.4f} lr={lr_cur:.5f} "
                    f"wr=({wr[0]:.3f},{wr[1]:.3f},{wr[2]:.3f})",
                    flush=True,
                )

            if stop_now:
                break

        # Free loader + optimizer before final 7-candidate SWA/EMA evaluation
        loader.stop()
        loader = None
        del ce_ws
        if mtp_ws is not None:
            del mtp_ws
        model.eval()
        opt.sync_fp32_to_model()
        model.mark_weights_dirty()
        try:
            final_wr = tuple(round(float(x), 4) for x in opt.norm_ratios())
        except Exception:
            final_wr = (1.0, 1.0, 1.0)
        del opt
        if mtp_mod is not None:
            del mtp_mod, mtp_opt, mtp_zero_amask
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # Final raw + 6-candidate SWA/EMA evaluation on all `val_sub_idxs` (160 unseen repos!)
        ev_val_final = _eval_docs_decomposed(
            model, rope_cos, rope_sin, ctok, eot_id, toks, cats_mmap, offs, val_sub_idxs, pb_lens, device, max_windows=eval_max_win
        )
        ev_tr_final = _eval_docs_decomposed(
            model, rope_cos, rope_sin, ctok, eot_id, toks, cats_mmap, offs, train_probe_docs, pb_lens, device, max_windows=eval_max_win
        )
        final_sd_cpu = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}

        cand_sds = {}
        if swa_n >= 1 and swa_acc is not None:
            swa_sd = {k: (swa_acc[k] + final_sd_cpu[k]) / float(swa_n + 1) for k in final_sd_cpu}
            cand_sds["swa"] = swa_sd
            swa_sph = {}
            for k, v in swa_sd.items():
                if v.ndim == 2 and ("embed" not in k):
                    swa_sph[k] = v * (final_sd_cpu[k].norm().clamp(min=1e-10) / v.norm().clamp(min=1e-10))
                else:
                    swa_sph[k] = v
            cand_sds["swa_sph"] = swa_sph
        if swa_late_n >= 1 and swa_late_acc is not None:
            cand_sds["swa_late"] = {k: (swa_late_acc[k] + final_sd_cpu[k]) / float(swa_late_n + 1) for k in final_sd_cpu}
        if ema_n >= 1 and ema_fast_acc is not None:
            cand_sds["ema_fast"] = ema_fast_acc
            cand_sds["ema_slow"] = ema_slow_acc
            if "swa" in cand_sds:
                cand_sds["blend_swa_ema"] = {k: 0.5 * cand_sds["swa"][k] + 0.5 * ema_slow_acc[k] for k in final_sd_cpu}

        def _load_sd_local(sd_cpu):
            cur_sd = model.state_dict()
            model.load_state_dict({k: sd_cpu[k].to(device=device, dtype=cur_sd[k].dtype) for k in cur_sd})
            model.mark_weights_dirty()

        cand_scores = {"final": ev_val_final["bpb"]}
        best_name = "final"
        best_ev_val = ev_val_final
        for cname, csd in cand_sds.items():
            _load_sd_local(csd)
            ev_c = _eval_docs_decomposed(
                model, rope_cos, rope_sin, ctok, eot_id, toks, cats_mmap, offs, val_sub_idxs, pb_lens, device, max_windows=eval_max_win
            )
            cand_scores[cname] = ev_c["bpb"]
            if ev_c["bpb"] < best_ev_val["bpb"] - 1e-4:
                best_ev_val = ev_c
                best_name = cname

        best_sd_cpu = final_sd_cpu if best_name == "final" else cand_sds[best_name]
        _load_sd_local(best_sd_cpu)
        ev_tr_best = (
            ev_tr_final
            if best_name == "final"
            else _eval_docs_decomposed(
                model, rope_cos, rope_sin, ctok, eot_id, toks, cats_mmap, offs, train_probe_docs, pb_lens, device, max_windows=eval_max_win
            )
        )

        # Save rank's best BF16 weights to shared temp dir for winner export
        arm_pt_path = os.path.join(retok_tmp_dir, f"arm_r{rank}.pt")
        bf16_sd = {k: v.to(torch.bfloat16) for k, v in best_sd_cpu.items()}
        torch.save(bf16_sd, arm_pt_path)
        del model, rope_cos, rope_sin, final_sd_cpu, cand_sds, swa_acc, swa_late_acc, ema_fast_acc, ema_slow_acc, bf16_sd
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        my_res = {
            "rank": int(rank),
            "arm_id": int(my_arm_id),
            "arm_name": arm_name,
            "arm_cfg": arm,
            "model_cfg": mcfg,
            "arm_pt_path": arm_pt_path,
            "steps": int(step),
            "total_tokens": int(total_tokens),
            "epochs": round(float(total_tokens) / float(ep0_toks), 3),
            "pure_train_s": round(float(pure_train_s), 2),
            "eval_overhead_s": round(float(eval_overhead_s), 2),
            "tok_per_s": round(float(total_tokens) / max(1e-3, pure_train_s), 1),
            "muon_wd": round(float(m_muon_wd), 6),
            "emb_wd": round(float(m_emb_wd), 6),
            "total_efolds_muon": round(float(m_muon_wd * cum_lr), 4),
            "total_efolds_emb": round(float(m_emb_wd * cum_adam_lr), 4),
            "norm_ratios": list(final_wr),
            "milestones": milestones_log,
            "swa_winner": best_name,
            "swa_candidates": {k: round(float(v), 6) for k, v in cand_scores.items()},
            "raw_val_bpb": round(float(ev_val_final["bpb"]), 6),
            "raw_val_synth": round(float(ev_val_final["bpb_synth"]), 6),
            "raw_val_copy": round(float(ev_val_final["bpb_copy"]), 6),
            "raw_train_bpb": round(float(ev_tr_final["bpb"]), 6),
            "raw_gap": round(float(ev_val_final["bpb"] - ev_tr_final["bpb"]), 6),
            "best_val_bpb": round(float(best_ev_val["bpb"]), 6),
            "best_val_synth": round(float(best_ev_val["bpb_synth"]), 6),
            "best_val_copy": round(float(best_ev_val["bpb_copy"]), 6),
            "best_train_bpb": round(float(ev_tr_best["bpb"]), 6),
            "best_gap": round(float(best_ev_val["bpb"] - ev_tr_best["bpb"]), 6),
            "raw_doc_bits_tot": ev_val_final["doc_bits_tot"].tolist(),
            "raw_doc_bytes_tot": ev_val_final["doc_bytes_tot"].tolist(),
            "raw_doc_bits_syn": ev_val_final["doc_bits_syn"].tolist(),
            "raw_doc_bytes_syn": ev_val_final["doc_bytes_syn"].tolist(),
            "raw_doc_bits_cpy": ev_val_final["doc_bits_cpy"].tolist(),
            "raw_doc_bytes_cpy": ev_val_final["doc_bytes_cpy"].tolist(),
            "best_doc_bits_tot": best_ev_val["doc_bits_tot"].tolist(),
            "best_doc_bytes_tot": best_ev_val["doc_bytes_tot"].tolist(),
            "best_doc_bits_syn": best_ev_val["doc_bits_syn"].tolist(),
            "best_doc_bytes_syn": best_ev_val["doc_bytes_syn"].tolist(),
            "best_doc_bits_cpy": best_ev_val["doc_bits_cpy"].tolist(),
            "best_doc_bytes_cpy": best_ev_val["doc_bytes_cpy"].tolist(),
        }

        if use_ddp and world > 1:
            dist.barrier()
            all_res = [None] * world
            dist.all_gather_object(all_res, my_res)
        else:
            all_res = [my_res]

        if rank == 0:
            all_res.sort(key=lambda r: r["arm_id"])
            ctrl = all_res[0]
            ctrl_raw_bt = np.asarray(ctrl["raw_doc_bits_tot"], dtype=np.float64)
            ctrl_raw_by = np.asarray(ctrl["raw_doc_bytes_tot"], dtype=np.int64)
            ctrl_best_bt = np.asarray(ctrl["best_doc_bits_tot"], dtype=np.float64)
            ctrl_best_by = np.asarray(ctrl["best_doc_bytes_tot"], dtype=np.int64)
            ctrl_best_bs = np.asarray(ctrl["best_doc_bits_syn"], dtype=np.float64)
            ctrl_best_ys = np.asarray(ctrl["best_doc_bytes_syn"], dtype=np.int64)
            ctrl_best_bc = np.asarray(ctrl["best_doc_bits_cpy"], dtype=np.float64)
            ctrl_best_yc = np.asarray(ctrl["best_doc_bytes_cpy"], dtype=np.int64)

            print("\n=== [B1_8ARM_RAW_FINAL] (Matched Pure GPU Train Wall, Unseen-Repo res=1 Holdout) ===", flush=True)
            print(
                f"{'arm':<15} {'steps':>5} {'ep':>5} {'tok/s':>6} {'efold':>5} {'tr_raw':>8} {'val_raw':>8} "
                f"{'d_val':>8} {'95%_CI':>19} {'p_win':>5} {'gap':>8} {'syn':>8} {'cpy':>8} {'wr':>19}",
                flush=True,
            )
            for r in all_res:
                ci_raw = _paired_bootstrap_ci(
                    np.asarray(r["raw_doc_bits_tot"]), np.asarray(r["raw_doc_bytes_tot"]),
                    ctrl_raw_bt, ctrl_raw_by, n_boot=2000, seed=2026 + r["arm_id"],
                )
                r["boot_raw_vs_ctrl"] = ci_raw
                wr = r["norm_ratios"]
                print(
                    f"{r['arm_name']:<15} {r['steps']:>5d} {r['epochs']:>5.2f} {r['tok_per_s']/1e6:>5.3f}M "
                    f"{r['total_efolds_muon']:>5.2f} {r['raw_train_bpb']:>8.5f} {r['raw_val_bpb']:>8.5f} "
                    f"{ci_raw['delta']:>+8.5f} [{ci_raw['ci_lo']:>+8.5f},{ci_raw['ci_hi']:>+8.5f}] "
                    f"{ci_raw['p_win']:>5.2f} {r['raw_gap']:>+8.5f} {r['raw_val_synth']:>8.5f} {r['raw_val_copy']:>8.5f} "
                    f"({wr[0]:.3f},{wr[1]:.3f},{wr[2]:.3f})",
                    flush=True,
                )

            best_arm = min(all_res, key=lambda r: float(r["best_val_bpb"]))
            print("\n=== [B1_8ARM_BEST_SWA_EMA] (Post-SWA/EMA Winner per Arm, Paired Bootstrap vs Arm 0) ===", flush=True)
            print(
                f"{'arm':<15} {'swa_win':<13} {'tr_best':>8} {'val_best':>8} {'d_val':>8} {'95%_CI':>19} "
                f"{'p_win':>5} {'gap':>8} {'d_syn':>8} {'d_cpy':>8}",
                flush=True,
            )
            for r in all_res:
                ci_best = _paired_bootstrap_ci(
                    np.asarray(r["best_doc_bits_tot"]), np.asarray(r["best_doc_bytes_tot"]),
                    ctrl_best_bt, ctrl_best_by, n_boot=2000, seed=3026 + r["arm_id"],
                )
                ci_syn = _paired_bootstrap_ci(
                    np.asarray(r["best_doc_bits_syn"]), np.asarray(r["best_doc_bytes_syn"]),
                    ctrl_best_bs, ctrl_best_ys, n_boot=2000, seed=4026 + r["arm_id"],
                )
                ci_cpy = _paired_bootstrap_ci(
                    np.asarray(r["best_doc_bits_cpy"]), np.asarray(r["best_doc_bytes_cpy"]),
                    ctrl_best_bc, ctrl_best_yc, n_boot=2000, seed=5026 + r["arm_id"],
                )
                r["boot_best_vs_ctrl"] = ci_best
                r["boot_synth_vs_ctrl"] = ci_syn
                r["boot_copy_vs_ctrl"] = ci_cpy
                mark = "*" if r["arm_id"] == best_arm["arm_id"] else " "
                print(
                    f"{mark}{r['arm_name']:<14} {r['swa_winner']:<13} {r['best_train_bpb']:>8.5f} {r['best_val_bpb']:>8.5f} "
                    f"{ci_best['delta']:>+8.5f} [{ci_best['ci_lo']:>+8.5f},{ci_best['ci_hi']:>+8.5f}] "
                    f"{ci_best['p_win']:>5.2f} {r['best_gap']:>+8.5f} {ci_syn['delta']:>+8.5f} {ci_cpy['delta']:>+8.5f}",
                    flush=True,
                )

            print("\n=== [B1_8ARM_MILESTONES] (Equal-Token Epoch Curves: val_bpb / gap) ===", flush=True)
            for ep_m in ep_targets:
                parts = []
                for r in all_res:
                    hit = [m for m in r["milestones"] if abs(m["epoch"] - ep_m) < 1e-6]
                    if hit:
                        hm = hit[0]
                        parts.append(f"{r['arm_name']}={hm['val_bpb']:.5f}(g={hm['gap']:+.4f})")
                if parts:
                    print(f"  ep={ep_m:3.1f}: " + " | ".join(parts), flush=True)

            # Export winning arm -> out_dir/model.pt + clean config.json compatible with M.load()
            dst_pt = os.path.join(out_dir, "model.pt")
            shutil.copy2(best_arm["arm_pt_path"], dst_pt)
            for r in all_res:
                if os.path.exists(r["arm_pt_path"]):
                    try:
                        os.unlink(r["arm_pt_path"])
                    except OSError:
                        pass

            # Compact JSON summary (strip per-doc raw lists to keep summary tiny & readable)
            compact_arms = []
            for r in all_res:
                cr = {k: v for k, v in r.items() if not k.endswith("_tot") and not k.endswith("_syn") and not k.endswith("_cpy") and k != "arm_pt_path"}
                compact_arms.append(cr)

            with open(os.path.join(out_dir, "b1_8arm_summary.json"), "w", encoding="utf-8") as sf:
                json.dump(
                    {
                        "subset": sel_sub_info,
                        "ep0_docs": int(len(ep0_docs)),
                        "ep0_toks": int(ep0_toks),
                        "steps_per_epoch": round(float(steps_per_epoch), 2),
                        "winner": {"arm_id": best_arm["arm_id"], "arm_name": best_arm["arm_name"], "best_val_bpb": best_arm["best_val_bpb"], "swa_winner": best_arm["swa_winner"]},
                        "arms": compact_arms,
                    },
                    sf,
                    indent=2,
                )

            cfg_out = {
                "model": best_arm["model_cfg"],
                "tokenizer_path": tok_src_path,
                "dyn_eval": {"enabled": False, "mode": "static"},
                "hybrid_dyn_eval": {"enabled": False, "mode": "static"},
                "copy_mixer": {"enabled": False},
                "b1_8arm_winner": {"arm_id": best_arm["arm_id"], "arm_name": best_arm["arm_name"], "best_val_bpb": best_arm["best_val_bpb"]},
                "train_summary": {
                    "wall_s": round(time.perf_counter() - t_wall0, 2),
                    "meta_s": round(float(sm_pack["meta_s"]), 2),
                    "tok_fit_s": round(float(sm_pack["tok_fit_s"]), 2),
                    "retok_s": round(float(retok_s), 2),
                    "pretag_s": round(float(pretag_s), 2),
                    "ep0_toks": int(ep0_toks),
                    "steps": int(best_arm["steps"]),
                    "total_tokens": int(best_arm["total_tokens"]),
                    "winner_arm": best_arm["arm_name"],
                },
            }
            with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as cf:
                json.dump(cfg_out, cf, indent=2)
            print(
                f"\n=== [B1_8ARM_WINNER] exported {best_arm['arm_name']} ({best_arm['swa_winner']}) -> model.pt "
                f"(val_res1={best_arm['best_val_bpb']:.5f}, wall={time.perf_counter()-t_wall0:.1f}s) ===",
                flush=True,
            )
    finally:
        if loader is not None:
            loader.stop()
        if use_ddp and world > 1 and dist.is_initialized():
            try:
                dist.barrier()
            except Exception:
                pass
        T_mod._cleanup_retok_dir(retok_tmp_dir, rank)
