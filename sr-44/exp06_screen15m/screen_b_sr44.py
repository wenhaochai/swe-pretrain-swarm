"""[B][15m] 8-Arm Parallel Multi-Epoch DataDecide Screen for sr-44.

Runs 8 independent single-GPU (world=1) arms in parallel on GPUs 0..7 inside one <=900s job
on a zero-leakage repo-stratified /data/train subset (~48M source Llama tokens, intact twin pairs)
to ~5.8x pure_div passes (~11.5x sr-37 primary passes), strictly Rule-1 compliant (pure static
sr-37 MHGAU trunk, zero pointer / copy-mixer / DynEval / TTA, causal_max_diff = 0.0):

  Arm 0: ctrl_sr37           - exact sr-37/exp03 static baseline (one_win=1, ctx=0.15)
  Arm 1: jitter_only         - ONLY one_win=0 + window_jitter=1 (sr-37 selection weights)
  Arm 2: pure_div            - full pure_div (one_win=0, jitter=1, tier_a=1.0, res0=1.0, dup=1.0, repo_alpha=0.20)
  Arm 3: pdiv_p2_85          - pure_div + Goyal late-cooldown quality tightening at t>=0.85
  Arm 4: pdiv_ctx35          - pure_div + MiniMax Forge context-loss floor (anneal_min=0.35, dead=0.40, src=0.65)
  Arm 5: fkl_ls08_all_c35    - pure_div + ctx_lo=0.35 + Forward-KL Annealed LS (0.08 -> 0, ALL tokens)
  Arm 6: rkl_c12_all_z1e4    - pure_div + ctx_lo=0.35 + ALL-TOKEN Reverse-KL ConfPenalty (0.12 -> 0) + Z-Loss (1e-4)
  Arm 7: rkl_c12_cs_z1e4     - pure_div + ctx_lo=0.35 + COPY-SAFE (cat!=7) Reverse-KL ConfPenalty (0.12 -> 0) + Z-Loss (1e-4)
"""

import collections
import datetime
import gzip
import json
import math
import os
import re
import subprocess
import time
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import cuda_kernels as CK
import model as M
import optim_zero1 as OZ


ARM_SPECS = [
    {
        "arm_id": 0,
        "name": "arm0_ctrl_sr37",
        "one_win_per_sess": 1,
        "window_jitter": 0,
        "tier_a_frac": 0.75,
        "repo_alpha": 0.15,
        "res0_rel": 0.35,
        "dup_rel": 0.22,
        "phase2_frac": 1.0,
        "p2_tier_a_frac": 0.90,
        "p2_res0_rel": 0.35,
        "p2_dup_rel": 0.50,
        "ls_eps_max": 0.0,
        "ls_anneal_start": 0.72,
        "ls_anneal_end": 0.80,
        "ls_all_tokens": False,
        "conf_beta_max": 0.0,
        "conf_anneal_start": 0.72,
        "conf_anneal_end": 0.80,
        "conf_copy_safe": False,
        "z_loss_c": 0.0,
        "anneal_min": 0.15,
        "anneal_min_dead": 0.25,
        "anneal_min_src": 0.50,
    },
    {
        "arm_id": 1,
        "name": "arm1_jitter_only",
        "one_win_per_sess": 0,
        "window_jitter": 1,
        "tier_a_frac": 0.75,
        "repo_alpha": 0.15,
        "res0_rel": 0.35,
        "dup_rel": 0.22,
        "phase2_frac": 1.0,
        "p2_tier_a_frac": 0.90,
        "p2_res0_rel": 0.35,
        "p2_dup_rel": 0.50,
        "ls_eps_max": 0.0,
        "ls_anneal_start": 0.72,
        "ls_anneal_end": 0.80,
        "ls_all_tokens": False,
        "conf_beta_max": 0.0,
        "conf_anneal_start": 0.72,
        "conf_anneal_end": 0.80,
        "conf_copy_safe": False,
        "z_loss_c": 0.0,
        "anneal_min": 0.15,
        "anneal_min_dead": 0.25,
        "anneal_min_src": 0.50,
    },
    {
        "arm_id": 2,
        "name": "arm2_pure_div",
        "one_win_per_sess": 0,
        "window_jitter": 1,
        "tier_a_frac": 1.00,
        "repo_alpha": 0.20,
        "res0_rel": 1.00,
        "dup_rel": 1.00,
        "phase2_frac": 1.0,
        "p2_tier_a_frac": 0.90,
        "p2_res0_rel": 0.35,
        "p2_dup_rel": 0.50,
        "ls_eps_max": 0.0,
        "ls_anneal_start": 0.72,
        "ls_anneal_end": 0.80,
        "ls_all_tokens": False,
        "conf_beta_max": 0.0,
        "conf_anneal_start": 0.72,
        "conf_anneal_end": 0.80,
        "conf_copy_safe": False,
        "z_loss_c": 0.0,
        "anneal_min": 0.15,
        "anneal_min_dead": 0.25,
        "anneal_min_src": 0.50,
    },
    {
        "arm_id": 3,
        "name": "arm3_pdiv_p2_85",
        "one_win_per_sess": 0,
        "window_jitter": 1,
        "tier_a_frac": 1.00,
        "repo_alpha": 0.20,
        "res0_rel": 1.00,
        "dup_rel": 1.00,
        "phase2_frac": 0.85,
        "p2_tier_a_frac": 0.90,
        "p2_res0_rel": 0.35,
        "p2_dup_rel": 0.50,
        "ls_eps_max": 0.0,
        "ls_anneal_start": 0.72,
        "ls_anneal_end": 0.80,
        "ls_all_tokens": False,
        "conf_beta_max": 0.0,
        "conf_anneal_start": 0.72,
        "conf_anneal_end": 0.80,
        "conf_copy_safe": False,
        "z_loss_c": 0.0,
        "anneal_min": 0.15,
        "anneal_min_dead": 0.25,
        "anneal_min_src": 0.50,
    },
    {
        "arm_id": 4,
        "name": "arm4_pdiv_ctx35",
        "one_win_per_sess": 0,
        "window_jitter": 1,
        "tier_a_frac": 1.00,
        "repo_alpha": 0.20,
        "res0_rel": 1.00,
        "dup_rel": 1.00,
        "phase2_frac": 1.0,
        "p2_tier_a_frac": 0.90,
        "p2_res0_rel": 0.35,
        "p2_dup_rel": 0.50,
        "ls_eps_max": 0.0,
        "ls_anneal_start": 0.72,
        "ls_anneal_end": 0.80,
        "ls_all_tokens": False,
        "conf_beta_max": 0.0,
        "conf_anneal_start": 0.72,
        "conf_anneal_end": 0.80,
        "conf_copy_safe": False,
        "z_loss_c": 0.0,
        "anneal_min": 0.35,
        "anneal_min_dead": 0.40,
        "anneal_min_src": 0.65,
    },
    {
        "arm_id": 5,
        "name": "arm5_fkl_ls08_all_c35",
        "one_win_per_sess": 0,
        "window_jitter": 1,
        "tier_a_frac": 1.00,
        "repo_alpha": 0.20,
        "res0_rel": 1.00,
        "dup_rel": 1.00,
        "phase2_frac": 1.0,
        "p2_tier_a_frac": 0.90,
        "p2_res0_rel": 0.35,
        "p2_dup_rel": 0.50,
        "ls_eps_max": 0.08,
        "ls_anneal_start": 0.72,
        "ls_anneal_end": 0.80,
        "ls_all_tokens": True,
        "conf_beta_max": 0.0,
        "conf_anneal_start": 0.72,
        "conf_anneal_end": 0.80,
        "conf_copy_safe": False,
        "z_loss_c": 0.0,
        "anneal_min": 0.35,
        "anneal_min_dead": 0.40,
        "anneal_min_src": 0.65,
    },
    {
        "arm_id": 6,
        "name": "arm6_rkl_c12_all_z1e4",
        "one_win_per_sess": 0,
        "window_jitter": 1,
        "tier_a_frac": 1.00,
        "repo_alpha": 0.20,
        "res0_rel": 1.00,
        "dup_rel": 1.00,
        "phase2_frac": 1.0,
        "p2_tier_a_frac": 0.90,
        "p2_res0_rel": 0.35,
        "p2_dup_rel": 0.50,
        "ls_eps_max": 0.0,
        "ls_anneal_start": 0.72,
        "ls_anneal_end": 0.80,
        "ls_all_tokens": False,
        "conf_beta_max": 0.12,
        "conf_anneal_start": 0.72,
        "conf_anneal_end": 0.80,
        "conf_copy_safe": False,
        "z_loss_c": 1e-4,
        "anneal_min": 0.35,
        "anneal_min_dead": 0.40,
        "anneal_min_src": 0.65,
    },
    {
        "arm_id": 7,
        "name": "arm7_rkl_c12_cs_z1e4",
        "one_win_per_sess": 0,
        "window_jitter": 1,
        "tier_a_frac": 1.00,
        "repo_alpha": 0.20,
        "res0_rel": 1.00,
        "dup_rel": 1.00,
        "phase2_frac": 1.0,
        "p2_tier_a_frac": 0.90,
        "p2_res0_rel": 0.35,
        "p2_dup_rel": 0.50,
        "ls_eps_max": 0.0,
        "ls_anneal_start": 0.72,
        "ls_anneal_end": 0.80,
        "ls_all_tokens": False,
        "conf_beta_max": 0.12,
        "conf_anneal_start": 0.72,
        "conf_anneal_end": 0.80,
        "conf_copy_safe": True,
        "z_loss_c": 1e-4,
        "anneal_min": 0.35,
        "anneal_min_dead": 0.40,
        "anneal_min_src": 0.65,
    },
]


def _scan_prefix_metadata(train_dir: str, n_src_docs: int, max_lines: int = 8000, max_s: float = 28.0):
    """Fast bounded prefix metadata scan of `<train_dir>/sessions.jsonl.gz` via `gzip -dc`.

    Scans at most `max_lines` sessions (<= max_s seconds) so setup finishes in ~10-25s while
    yielding ~800-1000 distinct repos with exact `(resolved, repo_key, instance_id)` metadata.
    All train_sub / val_sel / val_indep docs are drawn strictly from `[0, n_scanned)`, ensuring
    100% exact repo-disjointness with zero overlap.
    """
    t0 = time.perf_counter()
    gz_path = os.path.join(train_dir, "sessions.jsonl.gz")
    raw_path = os.path.join(train_dir, "sessions.jsonl")
    if not os.path.exists(gz_path) and not os.path.exists(raw_path):
        return None, 0.0, "no_sessions_file"

    re_res = re.compile(rb'"resolved"\s*:\s*(true|false|1|0|null)')
    re_repo = re.compile(rb'"repo_key"\s*:\s*"([^"]*)"')
    re_repo2 = re.compile(rb'"repo"\s*:\s*"([^"]*)"')
    re_inst = re.compile(rb'"instance_id"\s*:\s*"([^"]*)"')

    res_list = []
    repos = []
    insts = []
    limit = min(int(n_src_docs), int(max_lines))

    proc = None
    f_in = None
    pa_stream = None
    try:
        if os.path.exists(gz_path):
            try:
                import pyarrow as pa
                pa_stream = pa.input_stream(gz_path, compression="gzip", buffer_size=16 << 20)
                buf = b""
                while len(res_list) < limit:
                    chunk = pa_stream.read(4 << 20)
                    if not chunk:
                        break
                    pos = 0
                    if buf:
                        nl = chunk.find(b"\n")
                        if nl < 0:
                            if len(buf) < 1024:
                                buf += chunk[:1024 - len(buf)]
                            continue
                        hdr = buf[:1024] if len(buf) >= 1024 else (buf + chunk[:nl])[:1024]
                        t_idx = hdr.find(b'"text":')
                        if t_idx > 0:
                            hdr = hdr[:t_idx]
                        mr = re_res.search(hdr)
                        mk = re_repo.search(hdr) or re_repo2.search(hdr)
                        mi = re_inst.search(hdr)
                        rv = (1 if mr.group(1) in (b"1", b"true") else (0 if mr.group(1) in (b"0", b"false") else -1)) if mr else -1
                        res_list.append(rv)
                        repos.append(mk.group(1).decode("utf-8", "ignore") if mk else "")
                        insts.append(mi.group(1).decode("utf-8", "ignore") if mi else "")
                        buf = b""
                        pos = nl + 1
                    clen = len(chunk)
                    while pos < clen and len(res_list) < limit:
                        nl = chunk.find(b"\n", pos)
                        if nl < 0:
                            buf = chunk[pos:pos + 1024]
                            break
                        hdr = chunk[pos:min(nl, pos + 1024)]
                        t_idx = hdr.find(b'"text":')
                        if t_idx > 0:
                            hdr = hdr[:t_idx]
                        mr = re_res.search(hdr)
                        mk = re_repo.search(hdr) or re_repo2.search(hdr)
                        mi = re_inst.search(hdr)
                        rv = (1 if mr.group(1) in (b"1", b"true") else (0 if mr.group(1) in (b"0", b"false") else -1)) if mr else -1
                        res_list.append(rv)
                        repos.append(mk.group(1).decode("utf-8", "ignore") if mk else "")
                        insts.append(mi.group(1).decode("utf-8", "ignore") if mi else "")
                        pos = nl + 1
                    if (time.perf_counter() - t0) >= max_s and len(res_list) >= 2500:
                        break
                if buf and len(res_list) < limit:
                    hdr = buf[:1024]
                    t_idx = hdr.find(b'"text":')
                    if t_idx > 0:
                        hdr = hdr[:t_idx]
                    mr = re_res.search(hdr)
                    mk = re_repo.search(hdr) or re_repo2.search(hdr)
                    mi = re_inst.search(hdr)
                    rv = (1 if mr.group(1) in (b"1", b"true") else (0 if mr.group(1) in (b"0", b"false") else -1)) if mr else -1
                    res_list.append(rv)
                    repos.append(mk.group(1).decode("utf-8", "ignore") if mk else "")
                    insts.append(mi.group(1).decode("utf-8", "ignore") if mi else "")
                if len(res_list) >= 32:
                    return (np.asarray(res_list, dtype=np.int8), repos, insts), time.perf_counter() - t0, None
                res_list.clear()
                repos.clear()
                insts.clear()
            except Exception:
                res_list.clear()
                repos.clear()
                insts.clear()
            try:
                proc = subprocess.Popen(["gzip", "-dc", gz_path], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=4 << 20)
                stream = proc.stdout
            except OSError:
                f_in = gzip.open(gz_path, "rb")
                stream = f_in
        else:
            f_in = open(raw_path, "rb", buffering=4 << 20)
            stream = f_in

        for line in stream:
            hdr = line[:1024]
            t_idx = hdr.find(b'"text":')
            if t_idx > 0:
                hdr = hdr[:t_idx]
            mr = re_res.search(hdr)
            mk = re_repo.search(hdr) or re_repo2.search(hdr)
            mi = re_inst.search(hdr)
            if mr:
                v = mr.group(1)
                rv = 1 if v in (b"1", b"true") else (0 if v in (b"0", b"false") else -1)
            else:
                rv = -1
            res_list.append(rv)
            repos.append(mk.group(1).decode("utf-8", "ignore") if mk else "")
            insts.append(mi.group(1).decode("utf-8", "ignore") if mi else "")
            if len(res_list) >= limit:
                break
            if (len(res_list) & 255) == 0 and (time.perf_counter() - t0) >= max_s and len(res_list) >= 2500:
                break
    except Exception as exc:
        return None, time.perf_counter() - t0, str(exc)
    finally:
        if pa_stream is not None:
            try:
                pa_stream.close()
            except Exception:
                pass
        if f_in is not None:
            try:
                f_in.close()
            except Exception:
                pass
        if proc is not None:
            try:
                proc.terminate()
                proc.stdout.close()
                proc.wait(timeout=2.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    if len(res_list) < 32:
        return None, time.perf_counter() - t0, f"too_few:{len(res_list)}"
    return (np.asarray(res_list, dtype=np.int8), repos, insts), time.perf_counter() - t0, None


def _select_repo_stratified_subset(src_offs: np.ndarray, prefix_meta, target_src_toks: int,
                                   n_val_sel: int, n_val_indep: int, seed: int):
    """Partition `[0, n_avail)` of `/data/train` into strictly repo-disjoint `(train_sub, val_sel, val_indep)`.

    Keeps entire repositories intact in `train_sub` so duplicate `instance_id` twins, short/long mix,
    and repo multiplicity match full `/data/train` faithfully.
    """
    n_tot = int(len(src_offs))
    lens = (src_offs[:, 1] - src_offs[:, 0]).astype(np.int64)
    rng = np.random.default_rng(seed)

    if prefix_meta is None or n_tot < 500:
        perm = rng.permutation(n_tot).tolist()
        k_sel = max(1, min(n_val_sel, max(1, n_tot // 10)))
        k_ind = max(1, min(n_val_indep, max(1, n_tot // 8)))
        val_sel = perm[:k_sel]
        val_indep = perm[k_sel:k_sel + k_ind]
        train_sub = []
        acc_toks = 0
        for d in perm[k_sel + k_ind:]:
            train_sub.append(d)
            acc_toks += int(lens[d])
            if n_tot >= 500 and acc_toks >= target_src_toks:
                break
        if not train_sub:
            train_sub = perm
        return train_sub, val_sel, val_indep, {
            "fallback": True, "n_train_docs": len(train_sub),
            "train_src_toks": acc_toks,
            "n_val_sel": len(val_sel), "n_val_indep": len(val_indep),
        }

    res_arr, repos, _ = prefix_meta
    n_scan = len(res_arr)
    by_repo = collections.defaultdict(list)
    for i in range(n_scan):
        if lens[i] >= 128 and repos[i]:
            by_repo[repos[i]].append(i)

    repos_all = sorted(by_repo.keys())
    rng.shuffle(repos_all)

    val_sel = []
    val_indep = []
    used_repos = set()

    for rk in repos_all:
        docs = by_repo[rk]
        r1 = [d for d in docs if int(res_arr[d]) == 1 and lens[d] >= 1024]
        if not r1:
            continue
        chosen = int(r1[int(rng.integers(0, len(r1)))])
        if len(val_sel) < n_val_sel:
            val_sel.append(chosen)
            used_repos.add(rk)
        elif len(val_indep) < n_val_indep:
            val_indep.append(chosen)
            used_repos.add(rk)
        if len(val_sel) >= n_val_sel and len(val_indep) >= n_val_indep:
            break

    rem_repos = [rk for rk in repos_all if rk not in used_repos]
    rng.shuffle(rem_repos)
    train_sub = []
    acc_toks = 0
    n_repos_train = 0
    for rk in rem_repos:
        docs = by_repo[rk]
        rt = int(sum(int(lens[d]) for d in docs))
        if rt > max(1, int(0.15 * target_src_toks)) and n_repos_train > 5:
            continue
        train_sub.extend(docs)
        acc_toks += rt
        n_repos_train += 1
        if acc_toks >= target_src_toks:
            break

    # Verify strict zero repo overlap
    r_tr = set(repos[d] for d in train_sub)
    r_vs = set(repos[d] for d in val_sel)
    r_vi = set(repos[d] for d in val_indep)
    assert not (r_tr & r_vs) and not (r_tr & r_vi) and not (r_vs & r_vi), "Repo overlap detected!"

    stats = {
        "fallback": False,
        "n_scanned": n_scan,
        "n_repos_scanned": len(by_repo),
        "n_repos_train": n_repos_train,
        "n_train_docs": len(train_sub),
        "train_src_toks": acc_toks,
        "n_val_sel": len(val_sel),
        "n_val_indep": len(val_indep),
        "train_res1_frac": round(float(np.mean([int(res_arr[d]) == 1 for d in train_sub])), 4) if train_sub else 0.0,
    }
    return train_sub, val_sel, val_indep, stats


@torch.no_grad()
def _eval_docs_per_doc(mdl, ctok, toks, cats_mmap, offs, rope_cos, rope_sin, doc_ids, eot_id: int, device: torch.device):
    """Evaluate static model on `doc_ids` with exact 32K stride=L//2 windowing.

    Returns per-doc arrays for total args (cat 6+7), args_synth (cat 6), and args_copy (cat 7).
    """
    mdl.eval()
    pb_lens = np.array([len(b) for b in ctok.pb], dtype=np.int64)
    T_w = int(mdl.c["seq_len"])
    stride = max(1, T_w // 2)
    W = mdl.lm_head.weight

    n_docs = len(doc_ids)
    doc_nll_tot = np.zeros(n_docs, dtype=np.float64)
    doc_b_tot = np.zeros(n_docs, dtype=np.int64)
    doc_nll_syn = np.zeros(n_docs, dtype=np.float64)
    doc_b_syn = np.zeros(n_docs, dtype=np.int64)
    doc_nll_cop = np.zeros(n_docs, dtype=np.float64)
    doc_b_cop = np.zeros(n_docs, dtype=np.int64)

    for di, d in enumerate(doc_ids):
        lo, hi = int(offs[d, 0]), int(offs[d, 1])
        n = hi - lo
        if n < 2:
            continue
        tok_arr = np.asarray(toks[lo:hi], dtype=np.int64)
        cat_arr = np.asarray(cats_mmap[lo:hi], dtype=np.uint8)
        ws = 0
        prev_hi = 0
        while ws < n - 1:
            we = min(n, ws + T_w)
            ids_np = tok_arr[ws:we]
            if len(ids_np) < 2:
                break
            ids_2d = ids_np[None, :]
            cu_np, mx, pos_np, dk_np = M.doc_boundaries_and_pos_np(ids_2d, eos_id=ctok.eos_id)
            ids_t = torch.from_numpy(ids_np).to(device=device, dtype=torch.long)
            cu = torch.from_numpy(cu_np).to(device=device, dtype=torch.int32)
            pos_ids = torch.from_numpy(pos_np).to(device=device, dtype=torch.long)
            dk = torch.from_numpy(dk_np).to(device=device, dtype=torch.bool)
            cos = rope_cos.index_select(0, pos_ids)
            sin = rope_sin.index_select(0, pos_ids)
            lp = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
            sloc = (~dk) | (ids_t == eot_id) if eot_id >= 0 else (~dk)
            h = mdl.hidden(ids_t, cos, sin, dk, cu, max(1, int(mx)), log_pos=lp, sink_local=sloc)
            W_use = W.to(h.dtype)

            tgt_np = ids_np[1:]
            cat_tgt = cat_arr[ws + 1:we]
            start_j = max(0, prev_hi - ws - 1)
            if start_j < len(tgt_np):
                m_all = (cat_tgt[start_j:] == 6) | (cat_tgt[start_j:] == 7)
                if m_all.any():
                    rel_idx = np.nonzero(m_all)[0] + start_j
                    idx_t = torch.from_numpy(rel_idx).to(device=device, dtype=torch.long)
                    h_sel = h.index_select(0, idx_t)
                    tgt_sel = torch.from_numpy(tgt_np[rel_idx]).to(device=device, dtype=torch.long)
                    nll_vals = np.empty(len(rel_idx), dtype=np.float64)
                    for ci in range(0, len(rel_idx), 2048):
                        ce = min(len(rel_idx), ci + 2048)
                        logits_c = (h_sel[ci:ce] @ W_use.t()).float()
                        nll_c = F.cross_entropy(logits_c, tgt_sel[ci:ce], reduction="none")
                        nll_vals[ci:ce] = nll_c.cpu().numpy()

                    b_vals = pb_lens[tgt_np[rel_idx]]
                    c_vals = cat_tgt[rel_idx]
                    doc_nll_tot[di] += float(nll_vals.sum())
                    doc_b_tot[di] += int(b_vals.sum())
                    ms = (c_vals == 6)
                    if ms.any():
                        doc_nll_syn[di] += float(nll_vals[ms].sum())
                        doc_b_syn[di] += int(b_vals[ms].sum())
                    mc = (c_vals == 7)
                    if mc.any():
                        doc_nll_cop[di] += float(nll_vals[mc].sum())
                        doc_b_cop[di] += int(b_vals[mc].sum())

            prev_hi = we
            if we >= n:
                break
            ws += stride

    def _agg(nll_a, b_a):
        tb = int(b_a.sum())
        return float(nll_a.sum() / (tb * math.log(2.0))) if tb > 0 else 99.0

    return {
        "bpb_tot": _agg(doc_nll_tot, doc_b_tot),
        "bpb_syn": _agg(doc_nll_syn, doc_b_syn),
        "bpb_cop": _agg(doc_nll_cop, doc_b_cop),
        "bytes_tot": int(doc_b_tot.sum()),
        "doc_nll_tot": doc_nll_tot,
        "doc_b_tot": doc_b_tot,
        "doc_nll_syn": doc_nll_syn,
        "doc_b_syn": doc_b_syn,
        "doc_nll_cop": doc_nll_cop,
        "doc_b_cop": doc_b_cop,
    }


def _paired_bootstrap_ci(nll_a, b_a, nll_b, b_b, n_boot: int = 2000, seed: int = 42):
    """Paired doc-level bootstrap for BPB(arm) - BPB(ref) (negative = arm is better)."""
    n = len(nll_a)
    if n == 0 or int(b_a.sum()) == 0 or int(b_b.sum()) == 0:
        return 0.0, 0.0, 0.0, 0.5
    ln2 = math.log(2.0)
    pt = float(nll_a.sum() / (b_a.sum() * ln2) - nll_b.sum() / (b_b.sum() * ln2))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    na = nll_a[idx].sum(axis=1)
    ba = np.maximum(1, b_a[idx].sum(axis=1))
    nb = nll_b[idx].sum(axis=1)
    bb = np.maximum(1, b_b[idx].sum(axis=1))
    deltas = (na / (ba * ln2)) - (nb / (bb * ln2))
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    p_win = float(np.mean(deltas < 0.0))
    return pt, float(lo), float(hi), p_win


def _sphere_reproject_2d(sd_avg: dict, sd_ref: dict, include_io: bool = False):
    """Reproject averaged 2D weight matrices onto the FP64 Frobenius sphere of sd_ref."""
    out = {}
    for k, v in sd_avg.items():
        is_trunk = (v.ndim == 2) and ("layers." in k) and ("embed" not in k) and ("lm_head" not in k)
        is_io = include_io and (v.ndim == 2) and (("embed" in k) or ("lm_head" in k))
        if (is_trunk or is_io) and k in sd_ref:
            r_ref = sd_ref[k].double().norm().clamp(min=1e-12)
            r_cur = v.double().norm().clamp(min=1e-12)
            out[k] = (v.double() * (r_ref / r_cur)).to(v.dtype)
        else:
            out[k] = v
    return out


@torch.no_grad()
def _calibrate_head_temp_screen(mdl, ctok, toks, cats_mmap, offs, rope_cos, rope_sin, doc_ids, eot_id: int, device: torch.device):
    """Fit 1-parameter unseen-repo `tool_args` logit temperature on `doc_ids` and return `(best_tau, bpb_base, bpb_best)`."""
    mdl.eval()
    pb_lens = np.array([len(b) for b in ctok.pb], dtype=np.int64)
    T_w = int(mdl.c["seq_len"])
    stride = max(1, T_w // 2)
    W = mdl.lm_head.weight
    taus = [0.85, 0.88, 0.90, 0.92, 0.94, 0.96, 0.98, 1.00, 1.02, 1.04, 1.06, 1.08, 1.10, 1.12, 1.15, 1.18, 1.21, 1.25]
    inv_taus = [1.0 / t for t in taus]
    nll_sums = np.zeros(len(taus), dtype=np.float64)
    tot_bytes = 0

    for d in doc_ids:
        lo, hi = int(offs[d, 0]), int(offs[d, 1])
        n = hi - lo
        if n < 2:
            continue
        tok_arr = np.asarray(toks[lo:hi], dtype=np.int64)
        cat_arr = np.asarray(cats_mmap[lo:hi], dtype=np.uint8)
        ws = 0
        prev_hi = 0
        while ws < n - 1:
            we = min(n, ws + T_w)
            ids_np = tok_arr[ws:we]
            if len(ids_np) < 2:
                break
            ids_2d = ids_np[None, :]
            cu_np, mx, pos_np, dk_np = M.doc_boundaries_and_pos_np(ids_2d, eos_id=ctok.eos_id)
            ids_t = torch.from_numpy(ids_np).to(device=device, dtype=torch.long)
            cu = torch.from_numpy(cu_np).to(device=device, dtype=torch.int32)
            pos_ids = torch.from_numpy(pos_np).to(device=device, dtype=torch.long)
            dk = torch.from_numpy(dk_np).to(device=device, dtype=torch.bool)
            cos = rope_cos.index_select(0, pos_ids)
            sin = rope_sin.index_select(0, pos_ids)
            lp = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
            sloc = (~dk) | (ids_t == eot_id) if eot_id >= 0 else (~dk)
            h = mdl.hidden(ids_t, cos, sin, dk, cu, max(1, int(mx)), log_pos=lp, sink_local=sloc)
            W_use = W.to(h.dtype)

            tgt_np = ids_np[1:]
            cat_tgt = cat_arr[ws + 1:we]
            start_j = max(0, prev_hi - ws - 1)
            if start_j < len(tgt_np):
                m_all = (cat_tgt[start_j:] == 6) | (cat_tgt[start_j:] == 7)
                if m_all.any():
                    rel_idx = np.nonzero(m_all)[0] + start_j
                    idx_t = torch.from_numpy(rel_idx).to(device=device, dtype=torch.long)
                    h_sel = h.index_select(0, idx_t)
                    tgt_sel = torch.from_numpy(tgt_np[rel_idx]).to(device=device, dtype=torch.long)
                    tot_bytes += int(pb_lens[tgt_np[rel_idx]].sum())
                    for ci in range(0, len(rel_idx), 1024):
                        ce = min(len(rel_idx), ci + 1024)
                        logits_c = (h_sel[ci:ce] @ W_use.t()).float()
                        t_c = tgt_sel[ci:ce]
                        for ti, itau in enumerate(inv_taus):
                            nll_sums[ti] += float(F.cross_entropy(logits_c * itau, t_c, reduction="sum").item())
            prev_hi = we
            if we >= n:
                break
            ws += stride

    if tot_bytes <= 0:
        return 1.0, 99.0, 99.0
    bpbs = nll_sums / (tot_bytes * math.log(2.0))
    idx_1 = taus.index(1.00)
    best_i = int(np.argmin(bpbs))
    if bpbs[best_i] + 1e-5 < bpbs[idx_1]:
        return float(taus[best_i]), float(bpbs[idx_1]), float(bpbs[best_i])
    return 1.0, float(bpbs[idx_1]), float(bpbs[idx_1])


def run_screen15m(args):
    import train as TMOD
    from nanotb import clock

    t_wall0 = time.perf_counter()
    use_ddp = "RANK" in os.environ and int(os.environ.get("WORLD_SIZE", "1")) > 1
    if use_ddp:
        has_cuda = torch.cuda.is_available()
        local_rank = int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0")))
        if has_cuda:
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
            dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=30), device_id=device)
        else:
            device = torch.device("cpu")
            dist.init_process_group("gloo", timeout=datetime.timedelta(minutes=30))
        rank = dist.get_rank()
        world = dist.get_world_size()
    else:
        rank, world, local_rank = 0, 1, 0
        if torch.cuda.is_available():
            torch.cuda.set_device(0)
            device = torch.device("cuda", 0)
        else:
            device = torch.device("cpu")

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    smoke_mode = (int(args.max_steps) > 0) or (device.type != "cuda")
    seed = int(args.seed)
    torch.manual_seed(seed)
    np.random.seed(seed)

    if rank == 0:
        os.makedirs(args.out, exist_ok=True)
    if use_ddp:
        dist.barrier()

    train_dir = os.path.join(args.data, "train")
    tok_src_path = M.resolve_tokenizer_path(os.path.join(args.data, "tokenizer.json"), args.data)
    src_toks, src_offs = TMOD.load_source_tokens(train_dir)
    src_dec = TMOD.SourceDecoder(tok_src_path)
    n_src_docs = int(len(src_offs))

    # 1. Rank 0 fast prefix metadata scan (~10-25s) & strictly repo-disjoint subset split
    sub_plan = None
    if rank == 0:
        prefix_meta, meta_s, meta_err = _scan_prefix_metadata(train_dir, n_src_docs, max_lines=8000, max_s=28.0)
        target_src_toks = int(getattr(args, "screen_target_src_toks", 36_000_000))
        n_vs = 4 if smoke_mode else int(getattr(args, "screen_val_sel_docs", 48))
        n_vi = 6 if smoke_mode else int(getattr(args, "screen_val_indep_docs", 160))
        train_sub, val_sel, val_indep, sub_stats = _select_repo_stratified_subset(
            src_offs, prefix_meta, target_src_toks, n_vs, n_vi, seed=seed
        )
        keep_src_ids = train_sub + val_sel + val_indep
        if prefix_meta is not None:
            res_p, repos_p, insts_p = prefix_meta
            idx_np = np.asarray(keep_src_ids, dtype=np.int64)
            sub_meta = (
                res_p[idx_np],
                [repos_p[int(i)] for i in idx_np],
                [insts_p[int(i)] for i in idx_np],
            )
        else:
            sub_meta = None
        sub_plan = {
            "keep_src_ids": keep_src_ids,
            "n_train": len(train_sub),
            "n_val_sel": len(val_sel),
            "n_val_indep": len(val_indep),
            "sub_meta": sub_meta,
            "sub_stats": sub_stats,
            "meta_s": round(meta_s, 2),
            "meta_err": meta_err,
        }
        print(f"[screen15m] subset plan: {sub_stats} (meta_s={meta_s:.2f}s err={meta_err})", flush=True)

    if use_ddp:
        obj_list = [sub_plan]
        dist.broadcast_object_list(obj_list, src=0)
        sub_plan = obj_list[0]

    keep_src_ids = sub_plan["keep_src_ids"]
    n_tr = sub_plan["n_train"]
    n_vs = sub_plan["n_val_sel"]
    n_vi = sub_plan["n_val_indep"]
    train_local_ids = list(range(0, n_tr))
    val_sel_local_ids = list(range(n_tr, n_tr + n_vs))
    val_indep_local_ids = list(range(n_tr + n_vs, n_tr + n_vs + n_vi))
    sub_meta = sub_plan["sub_meta"]

    # 2. Fit IsoHomoCopyTikTok STRICTLY on train_sub (zero leakage from val_sel / val_indep)
    t_tok0 = time.perf_counter()
    tok_json_path = os.path.join(args.out, "custom_tok.json")
    sub_src_offs = src_offs[np.asarray(keep_src_ids, dtype=np.int64)]
    if rank == 0:
        excl_hold = set(range(n_tr, len(sub_src_offs)))
        ctok = TMOD.fit_copy_tokenizer(
            src_toks, sub_src_offs, src_dec,
            target_vocab=int(args.target_vocab),
            fit_docs=min(n_tr, int(args.tok_fit_docs)),
            seed=seed,
            exclude_src_set=excl_hold,
            slice_toks=int(args.tok_fit_slice_toks),
            max_mb=min(36.0, float(args.tok_fit_max_mb)),
            tc_frac=float(args.tok_fit_tc_frac),
        )
        ctok.save(tok_json_path)
    if use_ddp:
        dist.barrier()
    ctok = M.CopyTikTok.load(tok_json_path)
    t_tok_s = time.perf_counter() - t_tok0

    # 3. Parallel retokenization + pretagging of ONLY sub_src_offs across all ranks (~10-18s!)
    retok_tmp_dir = ""
    try:
        toks, offs, doc_indices, retok_tmp_dir, retok_stats = TMOD.retokenize_corpus_parallel(
            src_toks, sub_src_offs, src_dec, ctok, args, rank, world, use_ddp
        )
        assert len(offs) == len(sub_src_offs), f"Expected full subset retok ({len(sub_src_offs)}), got {len(offs)}"
        tagger = TMOD.ToolArgsTokenTagger(ctok)
        cats_mmap, pretag_s = TMOD.pretag_corpus_parallel(
            toks, offs, tagger, ctok.eos_id, retok_tmp_dir, rank, world, use_ddp,
        )
        eot_id_tok = ctok.token_to_id("<|eot_id|>")
        eot_id = -1 if eot_id_tok is None else int(eot_id_tok)

        tr_lens = (offs[:n_tr, 1] - offs[:n_tr, 0]).astype(np.int64)
        total_tr_toks = int(tr_lens.sum())

        T_final = int(args.seq_len) if smoke_mode else 32768
        res_tr = sub_meta[0][:n_tr] if (sub_meta is not None) else None
        short_cand = [i for i in train_local_ids if tr_lens[i] <= T_final and (res_tr is None or int(res_tr[i]) == 1)]
        long_cand = [i for i in train_local_ids if tr_lens[i] > T_final and (res_tr is None or int(res_tr[i]) == 1)]
        if not short_cand:
            short_cand = [i for i in train_local_ids if tr_lens[i] <= T_final]
        if not long_cand:
            long_cand = [i for i in train_local_ids if tr_lens[i] > T_final]
        rng_p = np.random.default_rng(seed + 77)
        rng_p.shuffle(short_cand)
        rng_p.shuffle(long_cand)
        k_pr = 4 if smoke_mode else 48
        seen_short_ids = short_cand[:k_pr]
        seen_long_ids = long_cand[:k_pr]

        if rank == 0:
            p_hashes, sess_hashes, shard_of, n_prompts, eff_shards = TMOD.compute_prompt_hashes_and_shards(
                toks, offs, tagger, 1, seed + 1000
            )
            _, w_tc_shell, w_reply, _ = TMOD.probe_corpus_adaptation(cats_mmap, offs[:n_tr], args)
            shared_pkg = (p_hashes, sess_hashes, shard_of, eff_shards, w_tc_shell, w_reply)
        else:
            shared_pkg = None
        if use_ddp:
            o_l = [shared_pkg]
            dist.broadcast_object_list(o_l, src=0)
            shared_pkg = o_l[0]
        p_hashes, sess_hashes, shard_of, eff_shards, w_tc_shell, w_reply = shared_pkg

        if args.compile and device.type == "cuda":
            OZ.compile_optim_helpers()
        clock.init(args.out)
        raw_budget_s = float(clock.budget_seconds())
        setup_s = time.perf_counter() - t_wall0
        if rank == 0:
            print(
                f"[screen15m] setup_done={setup_s:.1f}s (tok={t_tok_s:.1f}s retok={retok_stats['retok_s']:.1f}s "
                f"pretag={pretag_s:.1f}s) train_toks={total_tr_toks/1e6:.2f}M docs=(tr={n_tr},vs={n_vs},vi={n_vi}) "
                f"probes=(short={len(seen_short_ids)},long={len(seen_long_ids)}) raw_budget={raw_budget_s:.0f}s",
                flush=True,
            )

        # 4. Each rank runs its assigned independent world=1 arm on its own GPU (in lockstep clock steps)
        spec = dict(ARM_SPECS[rank % len(ARM_SPECS)])
        arm_id = int(spec["arm_id"])
        arm_name = spec["name"]

        if smoke_mode:
            m_layers = int(args.layers)
            m_hidden = int(args.hidden)
            m_mlp_dim = int(args.mlp_dim)
            m_heads = int(args.heads)
            m_kv_heads = int(args.kv_heads)
            m_head_dim = int(args.head_dim)
            m_win_sched = None
            stages = [(T_final, int(args.batch), 2.0)]
            target_steps = int(args.max_steps) if int(args.max_steps) > 0 else 12
            clock_cap_s = 120.0
        else:
            m_layers = 12
            m_hidden = 768
            m_mlp_dim = 1536
            m_heads = 12
            m_kv_heads = 12
            m_head_dim = 64
            # Exact sr-37 multiscale local + global (-1) schedule (4 global 32K copy layers)
            m_win_sched = [1024, 4096, -1, 2048, 8192, -1] * 2
            stages = [
                (8192, 16, 0.12),
                (16384, 8, 0.25),
                (32768, 4, 2.00),
            ]
            target_passes = float(getattr(args, "screen_target_passes", 5.5))
            toks_per_step = 32768 * 4
            target_steps = max(200, int(round(total_tr_toks * target_passes / toks_per_step)))
            # Leave generous headroom for unclocked evals + export inside total 900s job
            clock_cap_s = min(
                float(getattr(args, "screen_arm_wall", 600.0)),
                max(120.0, raw_budget_s - 220.0),
            )

        holdout_set = set(range(n_tr, len(offs)))
        p_inc_1, repo_ids, sel_stats_1 = TMOD.compute_selection_plan(
            offs, sub_meta, p_hashes, holdout_set,
            T=T_final,
            one_win_per_sess=bool(spec["one_win_per_sess"]),
            tier_a_frac=float(spec["tier_a_frac"]),
            repo_alpha=float(spec["repo_alpha"]),
            res0_rel=float(spec["res0_rel"]),
            dup_rel=float(spec["dup_rel"]),
        )
        resampler_1 = TMOD.GoldenEpochResampler(p_inc_1, repo_ids, holdout_set, seed=seed + 17)

        use_p2 = float(spec["phase2_frac"]) < 0.999
        if use_p2:
            p_inc_2, _, sel_stats_2 = TMOD.compute_selection_plan(
                offs, sub_meta, p_hashes, holdout_set,
                T=T_final,
                one_win_per_sess=bool(spec["one_win_per_sess"]),
                tier_a_frac=float(spec["p2_tier_a_frac"]),
                repo_alpha=float(spec["repo_alpha"]),
                res0_rel=float(spec["p2_res0_rel"]),
                dup_rel=float(spec["p2_dup_rel"]),
            )
            resampler_2 = TMOD.GoldenEpochResampler(p_inc_2, repo_ids, holdout_set, seed=seed + 911)
        else:
            resampler_2 = None

        holo_gammas = tuple(float(x.strip()) for x in args.holo_gammas.split(",") if x.strip())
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
            gate_groups=args.gate_groups,
            head_dim=m_head_dim,
            rope_dim=min(int(args.rope_dim), m_head_dim),
            seq_len=T_final,
            short_window=args.short_window,
            window_pattern=args.window_pattern,
            window_schedule=m_win_sched,
            rope_theta=args.rope_theta,
            unet_skips=bool(args.unet_skips),
            global_shift_nope=bool(args.global_shift_nope),
            diag_beta_low=args.diag_beta_low,
            diag_beta_high=args.diag_beta_high,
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
            emb_drop=float(args.emb_drop),
        )
        torch.manual_seed(seed)
        model = M.MHGAU(mcfg).to(device)
        model.reset_parameters(seed)
        if not args.smem_ce and device.type == "cuda":
            CK._CE_KERNEL_CACHE[(torch.cuda.current_device(), ctok.vocab_size)] = None
        smem_ok = CK.verify_dense_bf16_ce(ctok.vocab_size, m_hidden, device) if (args.smem_ce and device.type == "cuda") else False

        opt = OZ.ShardedSplitMuonH(
            model, rank=0, world=1,
            horizon_b2=bool(args.horizon_b2),
            mom_warm_steps=100 if not smoke_mode else 4,
            emb_wd=float(args.emb_wd),
        )
        rope_cos, rope_sin = M.rope_tables(T_final, mcfg["rope_dim"], args.rope_theta, device)

        max_local_toks = max(T_s * B_s for (T_s, B_s, _) in stages)
        ce_chunk_eff = min(int(args.ce_chunk), max_local_toks)
        ce_ws = CK.DenseBF16CEWorkspace(
            chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=m_hidden, device=device, world=1
        )
        args_stats_out = [
            torch.zeros((), dtype=torch.float32, device=device),
            torch.zeros((), dtype=torch.float32, device=device),
        ]

        w_dead_lut = torch.tensor(
            [args.w_tool, 0.0, 0.0, args.w_think, 0.0, 0.0, 0.0, 0.0, 0.0],
            dtype=torch.float32, device=device,
        )
        w_ctx_lut = torch.tensor(
            [0.0, args.w_sys, args.w_user, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0],
            dtype=torch.float32, device=device,
        )
        w_src_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_copy_src],
            dtype=torch.float32, device=device,
        )
        w_synth_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            dtype=torch.float32, device=device,
        )
        w_copy_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            dtype=torch.float32, device=device,
        )
        conj_cat_lut = torch.tensor(
            [True, False, True, True, False, False, True, True, True],
            dtype=torch.bool, device=device,
        )
        phi_lut_gpu = torch.from_numpy(tagger.phi_arr).to(device=device, dtype=torch.long)
        has_conj_vocab = (int(np.sum(tagger.phi_arr >= 0)) > 0) and (args.beta_conj_max > 0.0)
        anneal_min_cur = float(spec["anneal_min"])
        anneal_min_dead = float(spec["anneal_min_dead"])
        anneal_min_src = float(spec["anneal_min_src"])
        use_direct_leaf = (device.type == "cuda") or (M.TK._TRITON_CPU and M.TK._HAS_TRITON)

        m_layer_windows = [w for w in m_win_sched] if m_win_sched else None
        in_phase2 = False
        cur_resampler = resampler_1
        cur_one_win = bool(spec["one_win_per_sess"])
        cur_jitter = bool(spec["window_jitter"])
        epoch_cache = {}

        def pack_fn(T_stage: int, ep: int):
            cw = min(int(args.ctx_warmup), T_stage // 4)
            return TMOD.pack_epoch_sharded_bins(
                offs, T_stage, shard_of, eff_shards, cur_resampler, sess_hashes,
                one_win_per_sess=cur_one_win,
                ctx_warmup=cw,
                epoch=ep,
                layer_windows=m_layer_windows,
                window_jitter=cur_jitter,
                jitter_overlap=min(int(args.jitter_overlap), T_stage // 4),
                jitter_seed=seed + (70001 if in_phase2 else 10007),
            )

        def _do_step(batch_tuple, lr_v, adam_lr_v, af_v, mom_cd_v, t_frac_v):
            ids, cu, mx, pos_ids, doc_keep, tgt, cat_tgt, valid = batch_tuple
            vf = valid.to(torch.float32)
            cat_idx = cat_tgt.long()
            if t_frac_v <= args.anneal_start:
                af_dead, af_src = 1.0, 1.0
            else:
                a_prog = min(1.0, max(0.0, (t_frac_v - args.anneal_start) / max(1e-6, 1.0 - args.anneal_start)))
                af_dead = 1.0 - (1.0 - anneal_min_dead) * a_prog
                af_src = 1.0 - (1.0 - anneal_min_src) * a_prog

            p_cal = min(1.0, max(0.0, (t_frac_v - 0.25) / 0.20))
            w6_cur = (1.0 - p_cal) * args.w_args_synth + p_cal * args.w_args
            w7_cur = (1.0 - p_cal) * args.w_args_copy + p_cal * args.w_args

            if has_conj_vocab and t_frac_v < 0.70:
                s_conj = 1.0 if t_frac_v <= 0.20 else (0.70 - t_frac_v) / 0.50
                beta_conj_cur = float(args.beta_conj_max) * s_conj
            else:
                beta_conj_cur = 0.0

            ls_max = float(spec["ls_eps_max"])
            if ls_max > 0.0:
                ls_s, ls_e = float(spec["ls_anneal_start"]), float(spec["ls_anneal_end"])
                if t_frac_v <= ls_s:
                    ls_eps_cur = ls_max
                elif t_frac_v < ls_e:
                    ls_eps_cur = ls_max * (ls_e - t_frac_v) / max(1e-6, ls_e - ls_s)
                else:
                    ls_eps_cur = 0.0
            else:
                ls_eps_cur = 0.0

            conf_max = float(spec.get("conf_beta_max", 0.0))
            if conf_max > 0.0:
                cs, ce = float(spec.get("conf_anneal_start", 0.72)), float(spec.get("conf_anneal_end", 0.80))
                if t_frac_v <= cs:
                    conf_beta_cur = conf_max
                elif t_frac_v < ce:
                    conf_beta_cur = conf_max * (ce - t_frac_v) / max(1e-6, ce - cs)
                else:
                    conf_beta_cur = 0.0
            else:
                conf_beta_cur = 0.0
            z_loss_cur = float(spec.get("z_loss_c", 0.0))

            w_lut_cur = (
                af_dead * w_dead_lut
                + af_v * w_ctx_lut
                + af_src * w_src_lut
                + w6_cur * w_synth_lut
                + w7_cur * w_copy_lut
            )
            w_tot = w_lut_cur.index_select(0, cat_idx) * vf
            a_mask = ((cat_tgt == 6) | (cat_tgt == 7)).to(torch.float32) * vf
            w_mean = w_tot.sum()

            if beta_conj_cur > 0.0:
                raw_phi = phi_lut_gpu.index_select(0, tgt)
                use_conj = conj_cat_lut.index_select(0, cat_idx) & valid
                conj_tgt = torch.where(use_conj, raw_phi, -1)
            else:
                conj_tgt = None

            cos = rope_cos.index_select(0, pos_ids)
            sin = rope_sin.index_select(0, pos_ids)
            log_pos = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
            sink_local = (~doc_keep) | (ids == eot_id) if eot_id >= 0 else (~doc_keep)

            model.train()
            opt.zero_grads()
            if use_direct_leaf:
                h = model.hidden(
                    ids, cos, sin, doc_keep, cu, mx,
                    log_pos=log_pos, sink_local=sink_local,
                    bf16_layer_views=opt.bf16_layer_views,
                    w_ve_all_leaf=opt.w_ve_all_leaf,
                )
            else:
                h = model.hidden(ids, cos, sin, doc_keep, cu, mx, log_pos=log_pos, sink_local=sink_local)
            if args.head_drop > 0.0:
                h = F.dropout(h, p=float(args.head_drop), training=True)

            conf_mask_cur = (cat_idx != 7).to(torch.float32) if (conf_beta_cur > 0.0 and bool(spec.get("conf_copy_safe", False))) else None
            loss_main = CK.FusedDenseBF16CE.apply(
                h, opt.head_act, tgt, w_tot, a_mask,
                w_mean, None, 1.0, ce_ws, opt.g_head_sh, None, args_stats_out,
                conj_tgt, beta_conj_cur, True, ls_eps_cur, bool(spec["ls_all_tokens"]),
                conf_beta_cur, z_loss_cur, conf_mask_cur,
            )
            loss_main.backward()

            if not use_direct_leaf:
                for l_idx, blk in enumerate(model.layers):
                    w_uvqk_leaf, wo_leaf, w_gu_leaf, w_down_leaf = opt.bf16_layer_views[l_idx]
                    w_uvqk_leaf.grad = torch.cat(
                        [blk.w_u.weight.grad, blk.w_v.weight.grad, blk.w_q.weight.grad, blk.w_k.weight.grad], dim=0
                    )
                    wo_leaf.grad = blk.w_o.weight.grad
                    if blk.mlp_dim > 0 and w_gu_leaf is not None:
                        w_gu_leaf.grad = torch.cat([blk.w_gate.weight.grad, blk.w_up.weight.grad], dim=0)
                        w_down_leaf.grad = blk.w_down.weight.grad
                if opt.w_ve_all_leaf is not None:
                    opt.w_ve_all_leaf.grad = torch.cat([blk.w_ve.weight.grad for blk in model.layers], dim=0)
                for p in opt.muon_params:
                    p.grad = None

            opt.step(
                lr_v, adam_lr_v, ce_ws.gW_fp32_pad, None,
                mom_cd_frac=mom_cd_v, batch_mult=1.0,
            )
            if not use_direct_leaf:
                opt.sync_fp32_to_model()
            return loss_main, ls_eps_cur

        # Unclocked kernel/compile warmup with exact weight restoration (matching train.py)
        if device.type == "cuda":
            init_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
            for s_i, (T_s, B_s, _) in enumerate(stages):
                wl = TMOD.StageLoader(
                    toks, cats_mmap, T_s, B_s, 0, 1, seed + 5000 + s_i,
                    ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                )
                try:
                    bw = wl.next(device)
                    _do_step(bw, 0.0, 0.0, 1.0, 0.0, 0.05)
                finally:
                    wl.stop()
            model.load_state_dict(init_sd)
            del init_sd
            opt.reset_from_model()
            opt.zero_grads()
            torch.cuda.synchronize()
        if use_ddp:
            dist.barrier()

        base_scale = (512.0 / m_hidden) ** 0.5 * float(args.lr_mult)
        peak_lr = 0.02 * base_scale
        peak_adam_lr = 0.008 * base_scale

        cur_stg = -1
        loader = None
        stage_steps = 0
        swa_sum = None
        swa_cnt = 0
        swa_k = 3 if smoke_mode else 24
        swa_start = 0.65 if smoke_mode else 0.72
        swa_fracs = [swa_start + (0.99 - swa_start) * i / max(1, swa_k - 1) for i in range(swa_k)]
        next_swa = 0
        curve_fracs = [0.25, 0.50, 0.75]
        next_curve = 0
        curve_log = []

        t_arm0 = time.perf_counter()
        step = 0
        toks_seen = 0
        stop_flag = torch.zeros(1, dtype=torch.int32, device=device)

        t_frac_t = torch.zeros(1, dtype=torch.float32, device=device)
        try:
            while step < target_steps:
                if smoke_mode:
                    t_frac = min(1.0, step / max(1, target_steps))
                else:
                    if rank == 0:
                        t_frac_t[0] = min(1.0, max(step / max(1, target_steps), float(clock.total()) / max(1.0, clock_cap_s)))
                    if use_ddp:
                        dist.broadcast(t_frac_t, src=0)
                    t_frac = float(t_frac_t.item())

                if use_p2 and (not in_phase2) and t_frac >= float(spec["phase2_frac"]):
                    in_phase2 = True
                    cur_resampler = resampler_2
                    epoch_cache.clear()
                    if loader is not None:
                        loader.stop()
                        loader = None
                        cur_stg = -1

                stg_idx = 0
                for si, (_, _, s_end) in enumerate(stages):
                    if t_frac < s_end:
                        stg_idx = si
                        break
                if stg_idx != cur_stg:
                    if loader is not None:
                        loader.stop()
                    T_s, B_s, _ = stages[stg_idx]
                    loader = TMOD.StageLoader(
                        toks, cats_mmap, T_s, B_s, 0, 1, seed + 1000 + stg_idx * 97,
                        ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                    )
                    cur_stg = stg_idx
                    stage_steps = 0

                step += 1
                stage_steps += 1
                T_s, B_s, _ = stages[cur_stg]
                toks_seen += T_s * B_s

                lr, af, mom_cd_frac = TMOD.clock_wsd_schedule(
                    t_frac=t_frac,
                    step=step,
                    peak_lr=peak_lr,
                    warmup_steps=min(args.warmup_steps, max(4, target_steps // 20)),
                    wsd_decay=args.wsd_decay,
                    min_lr_frac=args.min_lr_frac,
                    anneal_start=args.anneal_start,
                    anneal_min=anneal_min_cur,
                    mom_cooldown=bool(args.mom_cooldown),
                    batch_mult=1.0,
                    stage_steps=stage_steps,
                    crit_batch_exp=args.crit_batch_exp,
                    sde_ramp_steps=args.sde_ramp_steps,
                )
                adam_lr = peak_adam_lr * (lr / max(1e-12, peak_lr))

                batch_tuple = loader.next(device)
                clock.start()
                loss_main, ls_eps_cur = _do_step(batch_tuple, lr, adam_lr, af, mom_cd_frac, t_frac)
                go = clock.stop()

                if step == 1 or step % (150 if not smoke_mode else 4) == 0 or step == target_steps:
                    l_val = float(loss_main.detach().item())
                    a_cnt = float(args_stats_out[1].item())
                    a_val = float(args_stats_out[0].item()) / max(1.0, a_cnt) if a_cnt > 0 else 0.0
                    if rank == 0 or step == target_steps:
                        el = time.perf_counter() - t_arm0
                        print(
                            f"[{arm_name}] st={step:4d}/{target_steps} t={el:5.1f}s clk={clock.total():5.1f}s "
                            f"tok={toks_seen/1e6:5.1f}M loss={l_val:.4f} a_nll={a_val:.4f} ls={ls_eps_cur:.3f}",
                            flush=True,
                        )

                if next_curve < len(curve_fracs) and t_frac >= curve_fracs[next_curve]:
                    tag = f"t{int(round(curve_fracs[next_curve]*100))}"
                    next_curve += 1
                    opt.sync_fp32_to_model()
                    ev_vs = _eval_docs_per_doc(model, ctok, toks, cats_mmap, offs, rope_cos, rope_sin, val_sel_local_ids, eot_id, device)
                    ev_ss = _eval_docs_per_doc(model, ctok, toks, cats_mmap, offs, rope_cos, rope_sin, seen_short_ids, eot_id, device) if seen_short_ids else {"bpb_tot": 0.0}
                    ev_sl = _eval_docs_per_doc(model, ctok, toks, cats_mmap, offs, rope_cos, rope_sin, seen_long_ids, eot_id, device) if seen_long_ids else {"bpb_tot": 0.0}
                    curve_log.append({
                        "tag": tag, "step": step, "toks_m": round(toks_seen / 1e6, 2),
                        "val_sel": round(ev_vs["bpb_tot"], 5),
                        "seen_s": round(ev_ss["bpb_tot"], 5),
                        "seen_l": round(ev_sl["bpb_tot"], 5),
                        "gap_s": round(ev_vs["bpb_tot"] - ev_ss["bpb_tot"], 5) if seen_short_ids else 0.0,
                        "gap_l": round(ev_vs["bpb_tot"] - ev_sl["bpb_tot"], 5) if seen_long_ids else 0.0,
                    })

                t_frac_after = min(1.0, step / max(1, target_steps)) if smoke_mode else max(t_frac, min(1.0, step / max(1, target_steps)))
                while next_swa < len(swa_fracs) and t_frac_after >= swa_fracs[next_swa]:
                    next_swa += 1
                    opt.sync_fp32_to_model()
                    if swa_sum is None:
                        swa_sum = {k: v.detach().cpu().float().clone() for k, v in model.state_dict().items()}
                    else:
                        for k, v in model.state_dict().items():
                            swa_sum[k].add_(v.detach().cpu().float())
                    swa_cnt += 1

                # Lockstep cap decision across all 8 ranks (so clock.stop() never desyncs!)
                if not go:
                    break
                if rank == 0:
                    over_cap = (clock.total() >= clock_cap_s) or ((time.perf_counter() - t_wall0) >= float(getattr(args, "screen_total_deadline", 830.0)) - 130.0)
                    stop_flag[0] = 1 if (over_cap and step >= 10) else 0
                if use_ddp:
                    dist.broadcast(stop_flag, src=0)
                if int(stop_flag.item()) == 1:
                    break
        finally:
            if loader is not None:
                loader.stop()
                loader = None

        train_wall_s = time.perf_counter() - t_arm0

        # 5. Final + 5-Candidate FP64 Sphere-SWA + Folded lm_head Temp-Cal strictly on val_sel (disjoint from val_indep!)
        opt.sync_fp32_to_model()
        sd_final_cpu = {k: v.detach().cpu().float().clone() for k, v in model.state_dict().items()}
        ev_vs_raw = _eval_docs_per_doc(model, ctok, toks, cats_mmap, offs, rope_cos, rope_sin, val_sel_local_ids, eot_id, device)
        best_vs = ev_vs_raw["bpb_tot"]
        best_tag = "final"
        best_sd_cpu = sd_final_cpu

        if swa_sum is not None and swa_cnt > 0:
            sd_swa = {k: swa_sum[k] / float(swa_cnt) for k in swa_sum}
            sd_half = {k: 0.5 * sd_swa[k] + 0.5 * sd_final_cpu[k] for k in sd_swa}
            for cand_tag, cand_sd in (
                ("swa_1.0", sd_swa),
                ("sph_tr", _sphere_reproject_2d(sd_swa, sd_final_cpu, include_io=False)),
                ("sph_all", _sphere_reproject_2d(sd_swa, sd_final_cpu, include_io=True)),
                ("sph_a5", _sphere_reproject_2d(sd_half, sd_final_cpu, include_io=True)),
            ):
                model.load_state_dict({k: v.to(device=device, dtype=model.state_dict()[k].dtype) for k, v in cand_sd.items()})
                ev_c = _eval_docs_per_doc(model, ctok, toks, cats_mmap, offs, rope_cos, rope_sin, val_sel_local_ids, eot_id, device)
                if ev_c["bpb_tot"] < best_vs:
                    best_vs = ev_c["bpb_tot"]
                    best_tag = cand_tag
                    best_sd_cpu = cand_sd

        model.load_state_dict({k: v.to(device=device, dtype=model.state_dict()[k].dtype) for k, v in best_sd_cpu.items()})
        ev_indep_precal = _eval_docs_per_doc(model, ctok, toks, cats_mmap, offs, rope_cos, rope_sin, val_indep_local_ids, eot_id, device)
        best_tau, vs_t1, vs_tbest = _calibrate_head_temp_screen(
            model, ctok, toks, cats_mmap, offs, rope_cos, rope_sin, val_sel_local_ids, eot_id, device
        )
        if abs(best_tau - 1.0) > 1e-6:
            best_sd_cpu = dict(best_sd_cpu)
            best_sd_cpu["lm_head.weight"] = best_sd_cpu["lm_head.weight"] * (1.0 / best_tau)
            model.load_state_dict({k: v.to(device=device, dtype=model.state_dict()[k].dtype) for k, v in best_sd_cpu.items()})
            best_vs = vs_tbest
            ev_indep = _eval_docs_per_doc(model, ctok, toks, cats_mmap, offs, rope_cos, rope_sin, val_indep_local_ids, eot_id, device)
        else:
            ev_indep = ev_indep_precal
        ev_ss_end = _eval_docs_per_doc(model, ctok, toks, cats_mmap, offs, rope_cos, rope_sin, seen_short_ids, eot_id, device) if seen_short_ids else {"bpb_tot": 0.0}
        ev_sl_end = _eval_docs_per_doc(model, ctok, toks, cats_mmap, offs, rope_cos, rope_sin, seen_long_ids, eot_id, device) if seen_long_ids else {"bpb_tot": 0.0}

        arm_report = {
            "rank": rank,
            "arm_id": arm_id,
            "name": arm_name,
            "spec": spec,
            "steps": step,
            "toks_m": round(toks_seen / 1e6, 3),
            "passes_raw": round(toks_seen / max(1, total_tr_toks), 3),
            "train_wall_s": round(train_wall_s, 2),
            "clock_s": round(float(clock.total()), 2),
            "tok_per_s_m": round(toks_seen / max(1e-3, train_wall_s) / 1e6, 3),
            "val_sel_raw": round(ev_vs_raw["bpb_tot"], 6),
            "val_sel_best": round(best_vs, 6),
            "best_ckpt": best_tag,
            "best_tau": round(best_tau, 4),
            "swa_gain_vs": round(ev_vs_raw["bpb_tot"] - vs_t1, 6),
            "temp_cal_gain_indep": round(ev_indep_precal["bpb_tot"] - ev_indep["bpb_tot"], 6),
            "val_indep_precal": round(ev_indep_precal["bpb_tot"], 6),
            "val_indep_tot": round(ev_indep["bpb_tot"], 6),
            "val_indep_syn": round(ev_indep["bpb_syn"], 6),
            "val_indep_cop": round(ev_indep["bpb_cop"], 6),
            "seen_short": round(ev_ss_end["bpb_tot"], 6),
            "seen_long": round(ev_sl_end["bpb_tot"], 6),
            "gap_short": round(ev_indep["bpb_tot"] - ev_ss_end["bpb_tot"], 6) if seen_short_ids else 0.0,
            "gap_long": round(ev_indep["bpb_tot"] - ev_sl_end["bpb_tot"], 6) if seen_long_ids else 0.0,
            "curve": curve_log,
            "doc_nll_tot": ev_indep["doc_nll_tot"].tolist(),
            "doc_b_tot": ev_indep["doc_b_tot"].tolist(),
            "doc_nll_syn": ev_indep["doc_nll_syn"].tolist(),
            "doc_b_syn": ev_indep["doc_b_syn"].tolist(),
            "doc_nll_cop": ev_indep["doc_nll_cop"].tolist(),
            "doc_b_cop": ev_indep["doc_b_cop"].tolist(),
        }

        if use_ddp:
            gathered = [None for _ in range(world)]
            dist.all_gather_object(gathered, arm_report)
        else:
            gathered = [arm_report]

        winner_rank = 0
        if rank == 0:
            gathered.sort(key=lambda r: r["arm_id"])
            ref0 = gathered[0]
            ref2 = next((r for r in gathered if r["arm_id"] == 2), ref0)
            nll0 = np.asarray(ref0["doc_nll_tot"], dtype=np.float64)
            b0 = np.asarray(ref0["doc_b_tot"], dtype=np.int64)
            nll2 = np.asarray(ref2["doc_nll_tot"], dtype=np.float64)
            b2 = np.asarray(ref2["doc_b_tot"], dtype=np.int64)

            print("\n" + "=" * 144, flush=True)
            print("[B][15m] sr-44 8-ARM PARALLEL MULTI-EPOCH DATADECIDE READOUT (160 unseen-repo val_indep docs)", flush=True)
            print("=" * 144, flush=True)
            print(
                f"{'Arm':22s} | {'Steps':>5s} {'Pass':>5s} {'Clk':>5s} | {'val_sel':>8s} {'ckpt':>7s} {'tau':>5s} | "
                f"{'indep':>8s} {'synth':>8s} {'copy':>8s} | {'d_vs_ctrl (95% CI)':>24s} {'p<0':>5s} | {'d_pdiv':>8s} | {'gap_s':>7s}",
                flush=True,
            )
            print("-" * 144, flush=True)
            summary_rows = []
            for r in gathered:
                na = np.asarray(r["doc_nll_tot"], dtype=np.float64)
                ba = np.asarray(r["doc_b_tot"], dtype=np.int64)
                pt0, lo0, hi0, pw0 = _paired_bootstrap_ci(na, ba, nll0, b0, n_boot=2000, seed=42 + r["arm_id"])
                pt2, lo2, hi2, pw2 = _paired_bootstrap_ci(na, ba, nll2, b2, n_boot=2000, seed=142 + r["arm_id"])
                r_clean = {k: v for k, v in r.items() if not k.startswith("doc_")}
                r_clean["delta_vs_ctrl"] = {"pt": round(pt0, 6), "ci95": [round(lo0, 6), round(hi0, 6)], "p_win": round(pw0, 4)}
                r_clean["delta_vs_pdiv"] = {"pt": round(pt2, 6), "ci95": [round(lo2, 6), round(hi2, 6)], "p_win": round(pw2, 4)}
                summary_rows.append(r_clean)
                ci_str = f"{pt0:+.5f} [{lo0:+.5f},{hi0:+.5f}]"
                print(
                    f"{r['name']:22s} | {r['steps']:5d} {r['passes_raw']:4.2f}x {r['clock_s']:4.0f}s | "
                    f"{r['val_sel_best']:8.5f} {r['best_ckpt']:>7s} {r['best_tau']:5.2f} | {r['val_indep_tot']:8.5f} {r['val_indep_syn']:8.5f} {r['val_indep_cop']:8.5f} | "
                    f"{ci_str:>24s} {pw0:5.3f} | {pt2:+8.5f} | {r['gap_short']:+7.4f}",
                    flush=True,
                )
            print("=" * 144, flush=True)

            best_r = min(gathered, key=lambda r: r["val_sel_best"])
            winner_rank = int(best_r["rank"])
            print(
                f"[screen15m] val_sel WINNER: {best_r['name']} (rank={winner_rank}, "
                f"val_sel={best_r['val_sel_best']:.5f}, val_indep={best_r['val_indep_tot']:.5f})",
                flush=True,
            )

            with open(os.path.join(args.out, "screen_summary.json"), "w", encoding="utf-8") as f:
                json.dump({
                    "subset_stats": sub_plan["sub_stats"],
                    "setup_s": round(setup_s, 2),
                    "winner_arm": best_r["name"],
                    "winner_rank": winner_rank,
                    "arms": summary_rows,
                }, f, indent=2)

        if use_ddp:
            w_t = torch.tensor([winner_rank], dtype=torch.long, device=device)
            dist.broadcast(w_t, src=0)
            winner_rank = int(w_t.item())

        if rank == winner_rank:
            sd_save = {k: v.to(dtype=torch.bfloat16) if v.is_floating_point() else v for k, v in best_sd_cpu.items()}
            torch.save(sd_save, os.path.join(args.out, "model.pt"))
            cfg_out = {
                "model": mcfg,
                "tokenizer_path": tok_src_path,
                "dyn_eval": {"enabled": False},
                "hybrid_dyn_eval": {"enabled": False},
                "copy_mixer": {"enabled": False},
                "train_summary": {
                    "mode": "screen15m_sr44",
                    "winner_arm": arm_name,
                    "winner_spec": spec,
                    "wall_s": round(time.perf_counter() - t_wall0, 2),
                    "clock_s": round(float(clock.total()), 2),
                    "setup_s": round(setup_s, 2),
                    "val_sel_best": round(best_vs, 6),
                    "val_indep_tot": round(ev_indep["bpb_tot"], 6),
                    "val_indep_syn": round(ev_indep["bpb_syn"], 6),
                    "val_indep_cop": round(ev_indep["bpb_cop"], 6),
                },
            }
            with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                json.dump(cfg_out, f, indent=2)

        if use_ddp:
            dist.barrier()
        if rank == 0:
            print(f"[screen15m] DONE total_wall={time.perf_counter() - t_wall0:.1f}s clock_s={clock.total():.1f}s exported={os.path.join(args.out, 'model.pt')}", flush=True)
    finally:
        TMOD._cleanup_retok_dir(retok_tmp_dir, rank)
        if use_ddp and dist.is_initialized():
            dist.destroy_process_group()
