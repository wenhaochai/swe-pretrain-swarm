"""8-Arm Parallel-GPU `[B][15m]` DataDecide Group B Anti-Memorization Screen (`sr-38/exp06`).

Runs 8 orthogonal pure-static anti-memorization arms simultaneously (`world=1` per GPU on an
8xH100 node, or single arm on CPU/1-GPU for local smoke preflight) on an identical zero-leakage
repo-stratified `/data/train` subset (~20M CopyTikTok tokens -> ~6.5 epochs in 420s), measuring:
  - Matched epoch/token milestones (`ep = 1, 2, 3, 4, 5`) AND equal wall-clock (`final` + `Cooldown SWA`),
  - Strictly unseen-repo `resolved=1` val BPB vs seen-repo `resolved=1` train probe BPB (`gap`),
  - `args_synth (cat=6)` vs `args_copy (cat=7)` decomposition,
  - Paired repo-level cluster bootstrap 95% CIs vs `Arm 0 (ctrl_sr35_static)`.

Exports the winning pure-static checkpoint (`model.pt`, `config.json`, `custom_tok.json`) with
ZERO copy/pointer/RenderCopy/TTA modules (`0.0s` eval overhead) + `groupb_screen_report.json`.
"""
import collections
import datetime
import gc
import json
import math
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.distributed as dist

import cuda_kernels as CK
import data_utils as DU
import groupb_antimem as GB
import model as M
import optim_zero1 as OZ


ARM_SPECS = [
    {
        "id": 0,
        "name": "ctrl_sr35_static",
        "desc": "Pure-static Hyperball PE-NorMuonH control + Cooldown SWA",
        "slug_p": 0.0,
        "dropval_p": 0.0,
        "logit_softcap": 0.0,
        "zclip_z": 0.0,
        "use_pma": False,
        "topdown_llrd": False,
        "head_sp_alpha": 0.0,
    },
    {
        "id": 1,
        "name": "reposlug_equiv",
        "desc": "RepoSlug-Equiv chimeric exact-length slug aliasing (p=0.85, ep>=1, off in cooldown)",
        "slug_p": 0.85,
        "slug_start_ep": 1,
        "slug_stop_t": 0.78,
        "dropval_p": 0.0,
        "logit_softcap": 0.0,
        "zclip_z": 0.0,
        "use_pma": False,
        "topdown_llrd": False,
        "head_sp_alpha": 0.0,
    },
    {
        "id": 2,
        "name": "dropval_010",
        "desc": "FA3-native DropVal p=0.10 (linear anneal t in [0.60, 0.90])",
        "slug_p": 0.0,
        "dropval_p": 0.10,
        "dropval_anneal_start": 0.60,
        "dropval_anneal_end": 0.90,
        "logit_softcap": 0.0,
        "zclip_z": 0.0,
        "use_pma": False,
        "topdown_llrd": False,
        "head_sp_alpha": 0.0,
    },
    {
        "id": 3,
        "name": "dropval_020",
        "desc": "FA3-native DropVal p=0.20 (linear anneal t in [0.60, 0.90])",
        "slug_p": 0.0,
        "dropval_p": 0.20,
        "dropval_anneal_start": 0.60,
        "dropval_anneal_end": 0.90,
        "logit_softcap": 0.0,
        "zclip_z": 0.0,
        "use_pma": False,
        "topdown_llrd": False,
        "head_sp_alpha": 0.0,
    },
    {
        "id": 4,
        "name": "softcap30_zclip",
        "desc": "Gemma-2 Logit Soft-Capping (c=30.0) + ZClip (z=2.5, alpha=0.97)",
        "slug_p": 0.0,
        "dropval_p": 0.0,
        "logit_softcap": 30.0,
        "zclip_z": 2.5,
        "zclip_alpha": 0.97,
        "zclip_warmup": 20,
        "use_pma": False,
        "topdown_llrd": False,
        "head_sp_alpha": 0.0,
    },
    {
        "id": 5,
        "name": "spherical_pma",
        "desc": "Active Spherical-PMA (3 quarter-ep snaps merged on Hyperball at ep>=2, 0.5x mom damp) + SWA",
        "slug_p": 0.0,
        "dropval_p": 0.0,
        "logit_softcap": 0.0,
        "zclip_z": 0.0,
        "use_pma": True,
        "pma_max_snaps": 3,
        "pma_mom_damp": 0.50,
        "pma_stop_t": 0.78,
        "topdown_llrd": False,
        "head_sp_alpha": 0.0,
    },
    {
        "id": 6,
        "name": "topdown_llrd_sp",
        "desc": "Top-Down LLRD (top L/3 1->0.5x, head/emb 0.5x on ep>=1) + Head Soft S&P (0.015 at ep=2,3,4)",
        "slug_p": 0.0,
        "dropval_p": 0.0,
        "logit_softcap": 0.0,
        "zclip_z": 0.0,
        "use_pma": False,
        "topdown_llrd": True,
        "llrd_start_ep": 1,
        "llrd_min_mul": 0.50,
        "llrd_head_mul": 0.50,
        "llrd_embed_mul": 0.50,
        "head_sp_alpha": 0.015,
        "head_sp_eps": (2, 3, 4),
    },
    {
        "id": 7,
        "name": "combo_slug_dv_pma",
        "desc": "Synergy combo: RepoSlug-Equiv(0.85) + DropVal(0.10) + Active Spherical-PMA",
        "slug_p": 0.85,
        "slug_start_ep": 1,
        "slug_stop_t": 0.78,
        "dropval_p": 0.10,
        "dropval_anneal_start": 0.60,
        "dropval_anneal_end": 0.90,
        "logit_softcap": 0.0,
        "zclip_z": 0.0,
        "use_pma": True,
        "pma_max_snaps": 3,
        "pma_mom_damp": 0.50,
        "pma_stop_t": 0.78,
        "topdown_llrd": False,
        "head_sp_alpha": 0.0,
    },
]


def _build_screen_model_cfg(args, ctok, arm: dict) -> dict:
    w_sched = [int(x) for x in args.screen_window_schedule.split(",") if x.strip()]
    return {
        "vocab": int(ctok.vocab_size),
        "hidden": int(args.screen_hidden),
        "layers": int(args.screen_layers),
        "heads": int(args.screen_heads),
        "kv_heads": int(args.screen_heads),
        "gate_groups": int(args.gate_groups),
        "head_dim": int(args.screen_hidden // args.screen_heads),
        "rope_dim": int(args.rope_dim),
        "rope_theta": float(args.rope_theta),
        "mlp_dim": int(args.screen_mlp_dim),
        "eps": 1e-6,
        "seq_len": int(args.seq_len),
        "eos_id": int(ctok.eos_id),
        "bos_id": int(ctok.bos_id),
        "eot_id": int(ctok.token_to_id("<|eot_id|>") or -1),
        "window_pattern": args.window_pattern,
        "short_window": int(args.short_window),
        "window_schedule": w_sched,
        "unet_skips": bool(args.unet_skips),
        "global_shift_nope": bool(args.global_shift_nope),
        "diag_beta_low": float(args.diag_beta_low),
        "diag_beta_high": float(args.diag_beta_high),
        "use_ctw_isocopy": bool(args.use_ctw_isocopy),
        "use_holo": bool(args.use_holo),
        "use_lexmix_v": bool(args.use_lexmix_v),
        "use_ssmax": bool(args.use_ssmax),
        "use_ptr_sink": bool(args.use_ptr_sink),
        "use_recency": bool(args.use_recency),
        "use_lexsym_init": bool(args.use_lexsym_init),
        "s_iso_init": float(args.s_iso_init),
        "ctw0_diag_init": float(args.ctw0_diag_init),
        "ctw0_bias_init": float(args.ctw0_bias_init),
        "holo_gammas": [float(x) for x in args.holo_gammas.split(",") if x.strip()],
        "atom_init": float(args.atom_init),
        "dropval_p": 0.0,  # set dynamically during training; 0.0 at eval
        "logit_softcap": float(arm.get("logit_softcap", 0.0)),
    }


def _select_repo_disjoint_subset(src_offs: np.ndarray, meta, args):
    """Strictly repo-disjoint `/data/train` split into `(train_idx, unseen_val_idx, seen_probe_idx)`."""
    n = len(src_offs)
    lens = (src_offs[:, 1] - src_offs[:, 0]).astype(np.int64)
    rng = np.random.default_rng(int(args.seed) + 20261201)

    target_val = int(args.screen_val_docs)
    target_seen = int(args.screen_seen_docs)
    target_src_toks = int(args.screen_subset_src_toks)

    if meta is not None:
        res_arr, repos, _ = meta
    else:
        res_arr = np.ones(n, dtype=np.int8)
        repos = [f"doc_{i}" for i in range(n)]

    by_repo = collections.defaultdict(list)
    for i in range(n):
        r = repos[i] if repos[i] else f"__unk_{i}"
        by_repo[r].append(i)

    all_repos = sorted(by_repo.keys())
    rng.shuffle(all_repos)

    # 1. Pick strictly unseen-repo `resolved=1` val sessions (whole repos held out -> 0% overlap!)
    unseen_val_repos = set()
    unseen_val_idx = []
    # Prefer repos with 1..4 resolved=1 sessions so we maximize unique unseen repos (~100-140 repos)
    cand_val_repos = []
    for r in all_repos:
        r_res1 = [i for i in by_repo[r] if int(res_arr[i]) == 1 and lens[i] >= 512]
        if r_res1:
            cand_val_repos.append((len(r_res1), r, r_res1))
    rng.shuffle(cand_val_repos)
    cand_val_repos.sort(key=lambda x: (0 if x[0] <= 3 else 1))
    for _, r, r_res1 in cand_val_repos:
        if len(unseen_val_idx) >= target_val:
            break
        take = r_res1[: max(1, min(2, target_val - len(unseen_val_idx)))]
        unseen_val_repos.add(r)
        unseen_val_idx.extend(take)

    # Fallback if fewer resolved=1 repos exist (e.g. tiny synthetic test)
    if len(unseen_val_idx) < min(target_val, max(2, n // 8)):
        for r in all_repos:
            if r in unseen_val_repos:
                continue
            unseen_val_repos.add(r)
            unseen_val_idx.extend(by_repo[r][:2])
            if len(unseen_val_idx) >= min(target_val, max(2, n // 8)):
                break

    # 2. Sample train repos (preserving multi-session intra-repo memorization while covering many repos!)
    rem_repos = [r for r in all_repos if r not in unseen_val_repos]
    rng.shuffle(rem_repos)
    max_per_repo = 4 if target_src_toks < 2_000_000 else 24
    train_repos = set()
    train_idx = []
    tot_src_toks = 0
    for r in rem_repos:
        idxs = by_repo[r]
        if len(idxs) > max_per_repo:
            idxs = rng.choice(idxs, size=max_per_repo, replace=False).tolist()
        train_repos.add(r)
        train_idx.extend(idxs)
        tot_src_toks += int(lens[idxs].sum())
        if tot_src_toks >= target_src_toks:
            break

    assert train_repos.isdisjoint(unseen_val_repos), "FATAL: repo overlap between train and unseen_val!"

    # 3. Pick `seen_train_res1` probe strictly INSIDE `train_idx`
    train_res1 = [i for i in train_idx if int(res_arr[i]) == 1 and lens[i] >= 512]
    if len(train_res1) < target_seen:
        train_res1 = [i for i in train_idx if lens[i] >= 256]
    rng.shuffle(train_res1)
    seen_probe_idx = sorted(train_res1[: min(target_seen, len(train_res1))])

    train_idx = sorted(train_idx)
    unseen_val_idx = sorted(unseen_val_idx)
    summary = {
        "n_train_docs": len(train_idx),
        "n_train_repos": len(train_repos),
        "train_src_toks": int(tot_src_toks),
        "n_unseen_val_docs": len(unseen_val_idx),
        "n_unseen_val_repos": len(unseen_val_repos),
        "n_seen_probe_docs": len(seen_probe_idx),
        "repo_overlap": len(train_repos & unseen_val_repos),
    }
    return train_idx, unseen_val_idx, seen_probe_idx, repos, res_arr, summary


def _prepare_shared_screen_bundle(args, shm_dir: str):
    """Rank-0 one-shot preparation of shared CopyTikTok, pretagged train array, and eval docs."""
    t0 = time.perf_counter()
    os.makedirs(shm_dir, exist_ok=True)
    src_toks, src_offs = DU.load_source_tokens(args.data)
    src_dec = DU.SourceDecoder(M.resolve_tokenizer_path(os.path.join(args.data, "tokenizer.json")))

    meta_scanner = DU.AsyncMetadataScanner(args.data, len(src_offs), timeout_s=max(110.0, args.meta_timeout_s))
    meta, meta_s, meta_err = meta_scanner.join()
    print(f"[gb-screen] metadata scan: {meta_s:.1f}s ok={meta is not None} err={meta_err}", flush=True)

    train_idx, unseen_val_idx, seen_probe_idx, repos, res_arr, split_info = _select_repo_disjoint_subset(
        src_offs, meta, args
    )
    print(f"[gb-screen] split: {split_info}", flush=True)

    # Fit CopyTikTok strictly on train docs (ZERO unseen_val leakage!)
    t_tok = time.perf_counter()
    exclude_set = set(range(len(src_offs))) - set(train_idx)
    fit_docs = min(int(args.screen_tok_fit_docs), len(train_idx))
    ctok = DU.fit_copy_tokenizer(
        src_toks, src_offs, src_dec,
        target_vocab=int(args.target_vocab),
        fit_docs=fit_docs,
        seed=int(args.seed),
        exclude_src_set=exclude_set,
        slice_toks=int(args.tok_fit_slice_toks),
        max_mb=float(args.tok_fit_max_mb),
        tc_frac=float(args.tok_fit_tc_frac),
    )
    tok_path = os.path.join(shm_dir, "custom_tok.json")
    ctok.save(tok_path)
    print(f"[gb-screen] CopyTikTok V={ctok.vocab_size} fit in {time.perf_counter() - t_tok:.1f}s", flush=True)

    # Compute exact per-token UTF-8 byte lengths for exact AgenticBPB evaluation
    V = int(ctok.vocab_size)
    tok_byte_len = np.zeros(V, dtype=np.uint16)
    for tid in range(V):
        if tid == ctok.eos_id or tid == ctok.bos_id:
            tok_byte_len[tid] = 0
            continue
        try:
            tok_byte_len[tid] = min(65535, len(ctok.decode([tid]).encode("utf-8", "ignore")))
        except Exception:
            tok_byte_len[tid] = 1

    tagger = DU.ToolArgsTokenTagger(ctok)
    eos_id = int(ctok.eos_id)
    bos_id = int(ctok.bos_id)

    # Parallel encode + tag ONLY the selected subset (`train_idx` + `unseen_val_idx`)!
    t_enc = time.perf_counter()
    union_idx = sorted(set(train_idx) | set(unseen_val_idx))
    n_workers = min(32, max(4, (os.cpu_count() or 8)))

    encoded = {}
    bs_enc = 64
    for i0 in range(0, len(union_idx), bs_enc):
        batch_s = union_idx[i0:i0 + bs_enc]
        texts = []
        flags = []
        for s_i in batch_s:
            a, b = int(src_offs[s_i, 0]), int(src_offs[s_i, 1])
            txt, hb, he = src_dec.decode_body(src_toks, a, b)
            texts.append(txt)
            flags.append((hb, he))
        enc_list = ctok.encode_batch(texts, num_threads=n_workers)
        for s_i, ids, (hb, he) in zip(batch_s, enc_list, flags):
            n_id = len(ids)
            n_tot = int(hb) + n_id + 1  # always terminate session with eos_id
            arr = np.empty(n_tot, dtype=np.int32)
            pos = 0
            if hb:
                arr[0] = bos_id
                pos = 1
            if n_id > 0:
                arr[pos:pos + n_id] = ids
            arr[-1] = eos_id
            cats = np.zeros(n_tot, dtype=np.uint8)
            if n_tot > 1:
                cats[:-1] = tagger.tag_session_slice(arr[:-1], 0, n_tot - 1)
            encoded[s_i] = (arr, cats)

    # Concatenate train docs into contiguous flat arrays
    tot_train_toks = sum(len(encoded[i][0]) for i in train_idx)
    train_toks = np.empty(tot_train_toks, dtype=np.int32)
    train_cats = np.empty(tot_train_toks, dtype=np.uint8)
    train_offs = np.empty((len(train_idx), 2), dtype=np.int64)
    cur = 0
    for k, s_i in enumerate(train_idx):
        arr, cats = encoded[s_i]
        L = len(arr)
        train_toks[cur:cur + L] = arr
        train_cats[cur:cur + L] = cats
        train_offs[k, 0] = cur
        train_offs[k, 1] = cur + L
        cur += L

    np.save(os.path.join(shm_dir, "train_toks.npy"), train_toks)
    np.save(os.path.join(shm_dir, "train_cats.npy"), train_cats)
    np.save(os.path.join(shm_dir, "train_offs.npy"), train_offs)
    np.save(os.path.join(shm_dir, "phi_arr.npy"), tagger.phi_arr)

    def _pack_eval(idx_list):
        out = []
        for s_i in idx_list:
            arr, cats = encoded[s_i]
            out.append({
                "ids": arr,
                "cats": cats,
                "bytes": tok_byte_len[arr],
                "repo": repos[s_i] if repos[s_i] else f"unk_{s_i}",
                "resolved": int(res_arr[s_i]),
            })
        return out

    unseen_val_docs = _pack_eval(unseen_val_idx)
    seen_probe_docs = _pack_eval(seen_probe_idx)
    split_info["train_ctok_toks"] = int(tot_train_toks)
    split_info["prep_seconds"] = float(time.perf_counter() - t0)
    torch.save(
        {
            "unseen_val_docs": unseen_val_docs,
            "seen_probe_docs": seen_probe_docs,
            "split_info": split_info,
            "bos_id": bos_id,
            "eos_id": eos_id,
        },
        os.path.join(shm_dir, "eval_bundle.pt"),
    )
    print(
        f"[gb-screen] encoded {len(union_idx)} docs -> train_ctok_toks={tot_train_toks:,} "
        f"in {time.perf_counter() - t_enc:.1f}s (total prep {time.perf_counter() - t0:.1f}s)",
        flush=True,
    )
    return split_info


class _SyncScreenBatcher:
    """Zero-thread deterministic per-epoch packed-window batcher for 1-GPU screen arms."""

    def __init__(
        self,
        toks: np.ndarray,
        cats: np.ndarray,
        offs: np.ndarray,
        T: int,
        B: int,
        bos_id: int,
        eos_id: int,
        seed: int,
        repo_slug_equiv=None,
        slug_p: float = 0.0,
        slug_start_ep: int = 1,
    ):
        self.toks = toks
        self.cats = cats
        self.offs = offs
        self.T = int(T)
        self.B = int(B)
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        self.seed = int(seed)
        self.repo_slug_equiv = repo_slug_equiv
        self.slug_p = float(slug_p)
        self.slug_start_ep = int(slug_start_ep)
        self.slug_active = True
        self._slug_rng = np.random.default_rng(self.seed + 99191)

        self.epoch = 0
        self.pos = 0
        self.bins = []
        self.perm = None
        self.n_ep_steps = 1
        self._build_epoch(0)

    def _build_epoch(self, ep: int):
        self.epoch = ep
        self.pos = 0
        rng = np.random.default_rng(self.seed + ep * 100003)
        n_docs = len(self.offs)
        doc_order = rng.permutation(n_docs)
        T = self.T
        bins = []
        cur_segs = []
        cur_len = 0
        for d in doc_order:
            a, b = int(self.offs[d, 0]), int(self.offs[d, 1])
            p = a
            while p < b:
                rem = b - p
                space = T - cur_len
                if space <= 0:
                    bins.append(cur_segs)
                    cur_segs = []
                    cur_len = 0
                    space = T
                take = min(rem, space)
                sf = 0 if p == a else 0
                cur_segs.append((int(d), p, p + take, sf))
                cur_len += take
                p += take
                if cur_len >= T:
                    bins.append(cur_segs)
                    cur_segs = []
                    cur_len = 0
        if cur_segs and cur_len >= max(256, T // 4):
            bins.append(cur_segs)
        if not bins:
            # Tiny synthetic fallback
            a, b = int(self.offs[0, 0]), int(self.offs[0, 1])
            bins = [[(0, a, min(b, a + T), 0)]]
        while len(bins) < self.B:
            bins.append(bins[len(bins) % max(1, len(bins))])
        self.bins = bins
        self.perm = rng.permutation(len(bins))
        self.n_ep_steps = max(1, len(bins) // self.B)

    def next_batch(self, device: torch.device):
        """Returns `(batch_tensors, ep_float, crossed_ep_int)`."""
        crossed_ep = 0
        if self.pos >= self.n_ep_steps:
            crossed_ep = self.epoch + 1
            self._build_epoch(self.epoch + 1)

        T, B = self.T, self.B
        ids_2d = np.empty((B, T), dtype=np.int64)
        cats_2d = np.empty((B, T), dtype=np.uint8)
        elig_2d = np.empty((B, T), dtype=bool)
        base = self.pos * B
        for j in range(B):
            b_idx = int(self.perm[(base + j) % len(self.perm)])
            ids_1d, cats_1d, elig_1d = DU.assemble_and_tag_bin_fast(
                self.toks, self.cats, self.bins[b_idx], T, self.bos_id, self.eos_id,
                orphan_damp=True, orphan_prefix=min(4096, T // 2),
            )
            ids_2d[j] = ids_1d
            cats_2d[j] = cats_1d
            elig_2d[j] = elig_1d

        if (
            self.repo_slug_equiv is not None
            and self.slug_p > 0.0
            and self.epoch >= self.slug_start_ep
            and self.slug_active
        ):
            self.repo_slug_equiv.apply_to_windows_inplace(ids_2d, self._slug_rng, p_apply=self.slug_p)

        tgt_flat, cat_tgt_flat, valid_flat = DU.build_dense_targets(ids_2d, cats_2d, elig_2d, self.eos_id)
        cu_np, mx, pos_np, dk_np = M.doc_boundaries_and_pos_np(ids_2d, eos_id=self.eos_id)

        self.pos += 1
        ep_float = float(self.epoch) + float(self.pos) / float(self.n_ep_steps)

        batch = (
            torch.from_numpy(ids_2d.reshape(-1)).to(device=device, non_blocking=True),
            torch.from_numpy(cu_np).to(device=device, non_blocking=True),
            int(mx),
            torch.from_numpy(pos_np).to(device=device, non_blocking=True),
            torch.from_numpy(dk_np).to(device=device, non_blocking=True),
            torch.from_numpy(tgt_flat).to(device=device, non_blocking=True),
            torch.from_numpy(cat_tgt_flat).to(device=device, non_blocking=True),
            torch.from_numpy(valid_flat).to(device=device, non_blocking=True),
        )
        return batch, ep_float, crossed_ep


def _state_dict_compact(model) -> dict:
    out = {}
    for k, v in model.state_dict().items():
        t = v.detach().cpu()
        if t.ndim >= 2 and t.is_floating_point():
            out[k] = t.to(torch.bfloat16)
        else:
            out[k] = t.float() if t.is_floating_point() else t
    return out


def _run_single_arm(arm: dict, args, shm_dir: str, device: torch.device, t_global_deadline: float):
    """Trains one independent `world=1` Group B arm on `device`, evaluates milestones + final + SWA."""
    arm_id = int(arm["id"])
    arm_name = arm["name"]
    t_arm0 = time.perf_counter()

    # Load shared read-only dataset & tokenizer
    ctok = M.CopyTikTok.load(os.path.join(shm_dir, "custom_tok.json"))
    train_toks = np.load(os.path.join(shm_dir, "train_toks.npy"), mmap_mode="r")
    train_cats = np.load(os.path.join(shm_dir, "train_cats.npy"), mmap_mode="r")
    train_offs = np.load(os.path.join(shm_dir, "train_offs.npy"))
    phi_arr = np.load(os.path.join(shm_dir, "phi_arr.npy"))
    eval_bundle = torch.load(os.path.join(shm_dir, "eval_bundle.pt"), weights_only=False)
    unseen_val_docs = eval_bundle["unseen_val_docs"]
    seen_probe_docs = eval_bundle["seen_probe_docs"]
    bos_id = int(eval_bundle["bos_id"])
    eos_id = int(eval_bundle["eos_id"])

    # Build RepoSlugEquiv only for arms that use it (zero wasted prep for other arms)
    repo_slug_equiv = None
    if float(arm.get("slug_p", 0.0)) > 0.0:
        repo_slug_equiv = GB.RepoSlugEquiv(ctok, train_toks, eos_id=eos_id)
        print(f"[arm{arm_id}:{arm_name}] {repo_slug_equiv.summary()}", flush=True)

    # Identical initial weights across all 8 arms
    torch.manual_seed(int(args.seed))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(args.seed))

    model_cfg = _build_screen_model_cfg(args, ctok, arm)
    model = M.MHGAU(model_cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    opt = OZ.ShardedSplitMuonH(
        model, rank=0, world=1,
        momentum=0.95, beta1=0.9, beta2=0.98, muon_beta2=0.95,
        horizon_b2=bool(args.horizon_b2),
        max_grad_norm=1.0,
        mom_warm_steps=120,
        wd_emb=float(args.wd_emb),
        zclip_z=float(arm.get("zclip_z", 0.0)),
        zclip_alpha=float(arm.get("zclip_alpha", 0.97)),
        zclip_warmup=int(arm.get("zclip_warmup", 20)),
    )
    if args.compile and device.type == "cuda":
        OZ.compile_optim_helpers()
        opt.warmup_compiled_helpers()

    T = int(args.screen_seq_len)
    B = int(args.screen_batch)
    N_loc = B * T
    V = int(ctok.vocab_size)
    D = int(args.screen_hidden)
    ce_chunk = min(int(args.screen_ce_chunk), N_loc)
    ce_ws = CK.DenseBF16CEWorkspace(ce_chunk, V, D, device, world=1, alloc_wgrad=True)
    rope_cos, rope_sin = M.rope_tables(max(T, int(args.seq_len)), int(args.rope_dim), float(args.rope_theta), device)
    eot_id = int(model_cfg["eot_id"])
    logit_softcap = float(arm.get("logit_softcap", 0.0))

    # Category loss weight LUTs (identical to sr-35/exp05 pure-static baseline)
    orphan_w = float(args.orphan_scale) if args.orphan_damp else 1.0
    w_dead_lut = torch.tensor([args.w_tool, 0.0, 0.0, args.w_think, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_ctx_lut = torch.tensor([0.0, args.w_sys, args.w_user, 0.0, args.w_reply, args.w_tc_shell, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_src_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_copy_src, 0.0], dtype=torch.float32, device=device)
    w_synth_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_copy_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, orphan_w], dtype=torch.float32, device=device)
    conj_cat_lut = torch.tensor([True, False, True, True, False, False, True, True, True, True], dtype=torch.bool, device=device)
    phi_lut_gpu = torch.from_numpy(phi_arr).to(device=device, dtype=torch.long)
    has_conj = (int(np.sum(phi_arr >= 0)) > 0) and (float(args.beta_conj_max) > 0.0)

    base_scale = (512.0 / float(D)) ** 0.5 * float(args.lr_mult)
    peak_lr = 0.02 * base_scale
    peak_adam_lr = 0.008 * base_scale
    use_direct_leaf = (device.type == "cuda") or (M.TK._TRITON_CPU and M.TK._HAS_TRITON)

    batcher = _SyncScreenBatcher(
        train_toks, train_cats, train_offs, T=T, B=B, bos_id=bos_id, eos_id=eos_id,
        seed=int(args.seed),
        repo_slug_equiv=repo_slug_equiv,
        slug_p=float(arm.get("slug_p", 0.0)),
        slug_start_ep=int(arm.get("slug_start_ep", 1)),
    )

    pma = GB.SphericalPMAManager(
        max_snapshots=int(arm.get("pma_max_snaps", 3)),
        mom_damp=float(arm.get("pma_mom_damp", 0.50)),
    ) if arm.get("use_pma", False) else None
    swa = GB.CooldownSWA(spherical_2d=True)

    train_budget_s = float(args.screen_train_secs)
    max_steps = int(args.max_steps) if int(args.max_steps) > 0 else 1_000_000
    eval_max_seq = int(args.screen_eval_seq_len)

    # Precompute Top-Down LLRD layer multipliers if active
    llrd_layer_muls = None
    if arm.get("topdown_llrd", False):
        L = int(args.screen_layers)
        top_start = (2 * L) // 3
        min_mul = float(arm.get("llrd_min_mul", 0.50))
        llrd_layer_muls = []
        for l_idx in range(L):
            if l_idx < top_start:
                llrd_layer_muls.append(1.0)
            else:
                frac = float(l_idx - top_start + 1) / float(max(1, L - top_start))
                llrd_layer_muls.append(1.0 - (1.0 - min_mul) * frac)

    # Peak (T, B) 1-step warmup sync before starting equal-wall clock
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    train_wall_s = 0.0
    step = 0
    milestones = {}
    recorded_pma_marks = set()
    applied_llrd = False
    applied_sp_eps = set()
    last_swa_t = -1.0
    swa_start_t = float(args.screen_swa_start)
    swa_interval = (1.0 - swa_start_t) / 10.0
    args_stats_out = torch.zeros(2, dtype=torch.float32, device=device)
    head_works = []
    loss_ema = 0.0

    def _eval_snapshot(tag: str, ep_val: float, t_wall: float, full_eval: bool = True):
        opt.sync_fp32_to_model()
        t_ev0 = time.perf_counter()
        u_docs = unseen_val_docs if full_eval else unseen_val_docs[: min(80, len(unseen_val_docs))]
        s_docs = seen_probe_docs if full_eval else seen_probe_docs[: min(40, len(seen_probe_docs))]
        u_ev = GB.decomposed_eval_docs(
            model, u_docs, device, max_seq=eval_max_seq, chunk_toks=4096, logit_softcap=logit_softcap,
        )
        s_ev = GB.decomposed_eval_docs(
            model, s_docs, device, max_seq=eval_max_seq, chunk_toks=4096, logit_softcap=logit_softcap,
        )
        ev_s = time.perf_counter() - t_ev0
        gap = u_ev["args_bpb"] - s_ev["args_bpb"]
        print(
            f"[arm{arm_id}:{arm_name}] {tag:6s} step={step:4d} ep={ep_val:4.2f} tw={t_wall:5.1f}s "
            f"unseen={u_ev['args_bpb']:.5f} (syn={u_ev['args_synth_bpb']:.5f} cpy={u_ev['args_copy_bpb']:.5f}) "
            f"seen={s_ev['args_bpb']:.5f} gap={gap:+.5f} ({ev_s:.1f}s)",
            flush=True,
        )
        return {
            "step": int(step),
            "ep": float(ep_val),
            "train_wall_s": float(t_wall),
            "unseen_args_bpb": float(u_ev["args_bpb"]),
            "unseen_synth_bpb": float(u_ev["args_synth_bpb"]),
            "unseen_copy_bpb": float(u_ev["args_copy_bpb"]),
            "unseen_asst_bpb": float(u_ev["asst_bpb"]),
            "seen_args_bpb": float(s_ev["args_bpb"]),
            "seen_synth_bpb": float(s_ev["args_synth_bpb"]),
            "seen_copy_bpb": float(s_ev["args_copy_bpb"]),
            "gap": float(gap),
            "unseen_repo_stats": u_ev["repo_stats"],
        }

    while step < max_steps and train_wall_s < train_budget_s and time.perf_counter() < t_global_deadline:
        t_step0 = time.perf_counter()
        t_frac = min(1.0, train_wall_s / max(1.0, train_budget_s))

        # Disable RepoSlugEquiv cleanly in cooldown so final distribution is 100% unperturbed
        if repo_slug_equiv is not None:
            batcher.slug_active = (t_frac < float(arm.get("slug_stop_t", 0.78)))

        # Fetch batch
        batch, ep_float, crossed_ep = batcher.next_batch(device)
        ids, cu, mx, pos_ids, doc_keep, tgt, cat_tgt, valid = batch

        # Epoch-boundary hooks (evaluated BEFORE taking the next epoch's step)
        if crossed_ep > 0:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            train_wall_s += (time.perf_counter() - t_step0)
            # 1. Matched-epoch milestone evaluation (ep = 1, 2, 3, 4, 5)
            if crossed_ep in (1, 2, 3, 4, 5) and f"ep{crossed_ep}" not in milestones:
                milestones[f"ep{crossed_ep}"] = _eval_snapshot(f"ep{crossed_ep}", float(crossed_ep), train_wall_s, full_eval=False)

            # 2. Active Spherical-PMA merge at epoch boundaries ep >= 2 (before cooldown)
            if pma is not None and crossed_ep >= 2 and t_frac < float(arm.get("pma_stop_t", 0.78)):
                pma.record_snapshot(model, opt)
                merged_ok = pma.merge_into_live(model, opt)
                if merged_ok:
                    print(f"[arm{arm_id}:{arm_name}] Spherical-PMA live merge #{pma.n_merges} at ep={crossed_ep}", flush=True)

            # 3. Top-Down LLRD activation on ep >= 1
            if arm.get("topdown_llrd", False) and (not applied_llrd) and crossed_ep >= int(arm.get("llrd_start_ep", 1)):
                opt.set_layer_lr_scales(
                    llrd_layer_muls,
                    head_lr_mul=float(arm.get("llrd_head_mul", 0.50)),
                    embed_lr_mul=float(arm.get("llrd_embed_mul", 0.50)),
                )
                applied_llrd = True
                print(f"[arm{arm_id}:{arm_name}] Top-Down LLRD activated at ep={crossed_ep}", flush=True)

            # 4. Head Soft Shrink-and-Perturb at ep in (2, 3, 4) before cooldown
            sp_alpha = float(arm.get("head_sp_alpha", 0.0))
            if (
                sp_alpha > 0.0
                and crossed_ep in tuple(arm.get("head_sp_eps", (2, 3, 4)))
                and crossed_ep not in applied_sp_eps
                and t_frac < 0.78
            ):
                opt.apply_head_shrink_perturb(alpha=sp_alpha, seed=int(args.seed) + 5000 + crossed_ep)
                applied_sp_eps.add(crossed_ep)
                print(f"[arm{arm_id}:{arm_name}] Head Soft S&P (alpha={sp_alpha}) applied at ep={crossed_ep}", flush=True)

            # Reset step timer after milestone/hooks so eval overhead does NOT distort equal-wall training clock
            t_step0 = time.perf_counter()

        # Quarter-epoch Spherical-PMA snapshots (`ep + 0.50`, `ep + 0.75` for ep >= 1, before cooldown)
        if pma is not None and ep_float >= 1.50 and t_frac < float(arm.get("pma_stop_t", 0.78)):
            ep_int = int(ep_float)
            ep_rem = ep_float - ep_int
            for q in (0.50, 0.75):
                mk = (ep_int, q)
                if ep_rem >= q and mk not in recorded_pma_marks:
                    recorded_pma_marks.add(mk)
                    pma.record_snapshot(model, opt)

        # Schedule: WSD (warmup -> constant -> linear cooldown over t in [0.78, 1.00])
        lr_cur, af_cur, mom_cd_cur = DU.clock_wsd_schedule(
            step, t_frac, peak_lr,
            warmup_steps=40,
            wsd_decay=0.78,
            min_lr_frac=float(args.min_lr_frac),
            anneal_start=0.68,
            anneal_min=float(args.anneal_min),
            mom_cooldown=bool(args.mom_cooldown),
        )
        adam_lr_cur = peak_adam_lr * (lr_cur / max(1e-12, peak_lr))

        # DropVal linear anneal (p0 -> 0 over t in [0.60, 0.90])
        dv0 = float(arm.get("dropval_p", 0.0))
        if dv0 > 0.0:
            a0 = float(arm.get("dropval_anneal_start", 0.60))
            a1 = float(arm.get("dropval_anneal_end", 0.90))
            if t_frac <= a0:
                dv_cur = dv0
            elif t_frac >= a1:
                dv_cur = 0.0
            else:
                dv_cur = dv0 * (1.0 - (t_frac - a0) / max(1e-6, a1 - a0))
            model.dropval_p = dv_cur
        else:
            model.dropval_p = 0.0

        # Auxiliary category weights + HomoConj beta
        if t_frac <= 0.68:
            af_dead, af_src = 1.0, 1.0
        else:
            ap = min(1.0, (t_frac - 0.68) / 0.32)
            af_dead = 1.0 - 0.75 * ap
            af_src = 1.0 - 0.50 * ap
        p_cal = min(1.0, max(0.0, (t_frac - 0.78) / 0.22))
        w6_cur = (1.0 - p_cal) * args.w_args_synth + p_cal * args.w_args
        w7_cur = (1.0 - p_cal) * args.w_args_copy + p_cal * args.w_args
        beta_conj_cur = float(args.beta_conj_max) * (1.0 - p_cal) if has_conj else 0.0

        c_idx = cat_tgt.long()
        w_tot = (
            af_dead * w_dead_lut.index_select(0, c_idx)
            + af_cur * w_ctx_lut.index_select(0, c_idx)
            + af_src * w_src_lut.index_select(0, c_idx)
            + w6_cur * w_synth_lut.index_select(0, c_idx)
            + w7_cur * w_copy_lut.index_select(0, c_idx)
        ) * valid.float()
        w_sum = w_tot.sum().clamp(min=1e-6)
        a_mask = ((cat_tgt == 6) | (cat_tgt == 7) | (cat_tgt == 9)).to(torch.float32) * valid.to(torch.float32)
        conj_tgt = None
        if beta_conj_cur > 0.0:
            c_phi = phi_lut_gpu.index_select(0, tgt)
            c_elig = valid & conj_cat_lut.index_select(0, c_idx) & (c_phi >= 0)
            conj_tgt = torch.where(c_elig, c_phi, torch.full_like(c_phi, -1))

        cos = rope_cos.index_select(0, pos_ids)
        sin = rope_sin.index_select(0, pos_ids)
        log_pos = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
        sink_local = (~doc_keep) | (ids == eot_id) if eot_id >= 0 else (~doc_keep)

        model.train()
        opt.zero_grads()
        head_works.clear()

        if use_direct_leaf:
            h = model.hidden(
                ids, cos, sin, doc_keep, cu, mx,
                log_pos=log_pos, sink_local=sink_local,
                bf16_layer_views=opt.bf16_layer_views,
                w_ve_all_leaf=opt.w_ve_all_leaf,
            )
        else:
            h = model.hidden(ids, cos, sin, doc_keep, cu, mx, log_pos=log_pos, sink_local=sink_local)

        loss = CK.FusedDenseBF16CE.apply(
            h, opt.head_act, tgt, w_tot, a_mask,
            w_sum, None, 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
            conj_tgt, beta_conj_cur, True, logit_softcap,
        )
        loss.backward()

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

        opt.step(lr_cur, adam_lr_cur, ce_ws.gW_fp32_pad, head_works, mom_cd_frac=mom_cd_cur, batch_mult=1.0)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt_step = time.perf_counter() - t_step0
        train_wall_s += dt_step
        step += 1

        lv = float(loss.detach().item())
        loss_ema = lv if step == 1 else (0.95 * loss_ema + 0.05 * lv)

        # Cooldown SWA snapshots (all arms equally during t in [swa_start_t, 1.0])
        if t_frac >= swa_start_t and (last_swa_t < 0.0 or (t_frac - last_swa_t) >= swa_interval):
            last_swa_t = t_frac
            swa.update(model, opt)

        if step % max(1, int(args.log_every)) == 0 or step == 1:
            print(
                f"[arm{arm_id}:{arm_name}] step={step:4d} ep={ep_float:4.2f} t={t_frac:4.2f} "
                f"tw={train_wall_s:5.1f}s ({dt_step*1000:5.1f}ms) loss={loss_ema:.4f} lr={lr_cur:.5f} dv={model.dropval_p:.3f}",
                flush=True,
            )

    # Final evaluation: (a) final weights AND (b) Cooldown SWA weights!
    final_ev = _eval_snapshot("final", ep_float, train_wall_s)
    final_sd = _state_dict_compact(model)

    swa_ev = None
    best_sd = final_sd
    best_tag = "final"
    best_ev = final_ev
    if swa.n >= 2:
        swa.apply_to_model(model)
        # Re-eval without calling opt.sync_fp32_to_model (model already holds SWA weights!)
        u_swa = GB.decomposed_eval_docs(
            model, unseen_val_docs, device, max_seq=eval_max_seq, chunk_toks=4096, logit_softcap=logit_softcap,
        )
        s_swa = GB.decomposed_eval_docs(
            model, seen_probe_docs, device, max_seq=eval_max_seq, chunk_toks=4096, logit_softcap=logit_softcap,
        )
        gap_swa = u_swa["args_bpb"] - s_swa["args_bpb"]
        swa_ev = {
            "step": int(step),
            "ep": float(ep_float),
            "train_wall_s": float(train_wall_s),
            "swa_snaps": int(swa.n),
            "unseen_args_bpb": float(u_swa["args_bpb"]),
            "unseen_synth_bpb": float(u_swa["args_synth_bpb"]),
            "unseen_copy_bpb": float(u_swa["args_copy_bpb"]),
            "unseen_asst_bpb": float(u_swa["asst_bpb"]),
            "seen_args_bpb": float(s_swa["args_bpb"]),
            "seen_synth_bpb": float(s_swa["args_synth_bpb"]),
            "seen_copy_bpb": float(s_swa["args_copy_bpb"]),
            "gap": float(gap_swa),
            "unseen_repo_stats": u_swa["repo_stats"],
        }
        print(
            f"[arm{arm_id}:{arm_name}] SWA({swa.n:2d}) step={step:4d} ep={ep_float:4.2f} "
            f"unseen={u_swa['args_bpb']:.5f} (syn={u_swa['args_synth_bpb']:.5f} cpy={u_swa['args_copy_bpb']:.5f}) "
            f"seen={s_swa['args_bpb']:.5f} gap={gap_swa:+.5f}",
            flush=True,
        )
        if u_swa["args_bpb"] < final_ev["unseen_args_bpb"]:
            best_sd = _state_dict_compact(model)
            best_tag = "swa"
            best_ev = swa_ev

    result = {
        "arm": arm,
        "n_params": int(n_params),
        "steps": int(step),
        "tokens_seen": int(step * N_loc),
        "ep_reached": float(ep_float),
        "train_wall_s": float(train_wall_s),
        "total_arm_wall_s": float(time.perf_counter() - t_arm0),
        "avg_step_ms": float(1000.0 * train_wall_s / max(1, step)),
        "milestones": milestones,
        "final": final_ev,
        "swa": swa_ev,
        "best_tag": best_tag,
        "best": best_ev,
        "model_cfg": model_cfg,
        "slug_stats": (
            {
                "segments_seen": repo_slug_equiv.total_segments_seen,
                "segments_aliased": repo_slug_equiv.total_segments_aliased,
                "occurrences_aliased": repo_slug_equiv.total_occurrences_aliased,
                "chimeric_space": repo_slug_equiv.chimeric_space,
            }
            if repo_slug_equiv is not None
            else None
        ),
        "pma_merges": int(pma.n_merges) if pma is not None else 0,
    }

    with open(os.path.join(shm_dir, f"arm_{arm_id}.json"), "w", encoding="utf-8") as f:
        json.dump(result, f)
    torch.save(best_sd, os.path.join(shm_dir, f"arm_{arm_id}.pt"))
    return result


def run_groupb_8arm_screen(args, rank: int, world: int, device: torch.device):
    """Top-level entry point called by `train.py` when `--groupb_8arm_screen 1`."""
    t_start = time.perf_counter()
    t_global_deadline = t_start + float(args.screen_hard_cap_s)
    use_dist = dist.is_initialized() and world > 1

    # Shared /dev/shm directory coordinated across all ranks
    if rank == 0:
        shm_base = "/dev/shm" if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK) else "/tmp"
        shm_dir = os.path.join(shm_base, f"sr38_gb_screen_{os.getpid()}")
    else:
        shm_dir = ""
    if use_dist:
        box = [shm_dir]
        dist.broadcast_object_list(box, src=0)
        shm_dir = box[0]

    try:
        if rank == 0:
            _prepare_shared_screen_bundle(args, shm_dir)
        if use_dist:
            dist.barrier()

        # Assign arm to this rank (`rank 0..7` in 8-GPU mode; `--arm_id` in 1-GPU/CPU smoke mode)
        arm_id = rank if world >= 8 else int(args.arm_id) % len(ARM_SPECS)
        arm = ARM_SPECS[arm_id]
        _run_single_arm(arm, args, shm_dir, device, t_global_deadline)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        if use_dist:
            dist.barrier()
            dist.destroy_process_group()

        if rank == 0:
            arm_ids = list(range(len(ARM_SPECS))) if world >= 8 else [arm_id]
            results = []
            for aid in arm_ids:
                p = os.path.join(shm_dir, f"arm_{aid}.json")
                if os.path.isfile(p):
                    results.append(json.load(open(p, "r", encoding="utf-8")))

            ctrl = next((r for r in results if r["arm"]["id"] == 0), results[0])
            ctrl_best_rs = ctrl["best"]["unseen_repo_stats"]

            # Compute paired repo-level bootstrap 95% CIs vs Arm 0 (both equal-wall best AND matched ep4/ep5)
            print("\n" + "=" * 124, flush=True)
            print("GROUP B [15m] 8-ARM ANTI-MEMORIZATION SCREEN SUMMARY (Pure-Static, Zero Copy/Pointer/TTA)", flush=True)
            print("=" * 124, flush=True)
            hdr = (
                f"{'Arm':22s} {'Steps':>5s} {'Ep':>4s} {'ms/st':>6s} | "
                f"{'Ep1':>7s} {'Ep3':>7s} {'Ep5':>7s} | "
                f"{'BestVal':>7s} {'Seen':>7s} {'Gap':>7s} | "
                f"{'Delta':>8s} {'95% CI':>17s} {'P<0':>5s} | {'Syn':>7s} {'Cpy':>7s}"
            )
            print(hdr, flush=True)
            print("-" * 124, flush=True)

            report_arms = []
            for r in results:
                b = r["best"]
                ci = GB.paired_repo_bootstrap_ci(b["unseen_repo_stats"], ctrl_best_rs, n_boot=1000, seed=1337)
                # Also matched-epoch bootstrap at deepest common epoch (prefer ep5, fallback ep4, ep3)
                matched_ep_ci = {}
                for mk in ("ep3", "ep4", "ep5"):
                    if mk in r["milestones"] and mk in ctrl["milestones"]:
                        matched_ep_ci[mk] = GB.paired_repo_bootstrap_ci(
                            r["milestones"][mk]["unseen_repo_stats"],
                            ctrl["milestones"][mk]["unseen_repo_stats"],
                            n_boot=1000, seed=1337,
                        )
                ep1 = r["milestones"].get("ep1", {}).get("unseen_args_bpb", float("nan"))
                ep3 = r["milestones"].get("ep3", {}).get("unseen_args_bpb", float("nan"))
                ep5 = r["milestones"].get("ep5", {}).get("unseen_args_bpb", float("nan"))
                print(
                    f"{r['arm']['id']}:{r['arm']['name']:20s} {r['steps']:5d} {r['ep_reached']:4.2f} {r['avg_step_ms']:6.1f} | "
                    f"{ep1:7.5f} {ep3:7.5f} {ep5:7.5f} | "
                    f"{b['unseen_args_bpb']:7.5f} {b['seen_args_bpb']:7.5f} {b['gap']:+7.5f} | "
                    f"{ci['delta']:+8.5f} [{ci['ci_lo']:+.5f},{ci['ci_hi']:+.5f}] {ci['p_arm_better']:5.2f} | "
                    f"{b['unseen_synth_bpb']:7.5f} {b['unseen_copy_bpb']:7.5f}",
                    flush=True,
                )
                # Strip bulky per-repo dicts before saving clean report JSON
                def _slim(d):
                    if d is None:
                        return None
                    return {k: v for k, v in d.items() if k != "unseen_repo_stats"}

                report_arms.append({
                    "arm": r["arm"],
                    "n_params": r["n_params"],
                    "steps": r["steps"],
                    "tokens_seen": r["tokens_seen"],
                    "ep_reached": r["ep_reached"],
                    "train_wall_s": r["train_wall_s"],
                    "avg_step_ms": r["avg_step_ms"],
                    "best_tag": r["best_tag"],
                    "best": _slim(b),
                    "final": _slim(r["final"]),
                    "swa": _slim(r["swa"]),
                    "milestones": {k: _slim(v) for k, v in r["milestones"].items()},
                    "ci_vs_ctrl_best": ci,
                    "ci_vs_ctrl_matched_ep": matched_ep_ci,
                    "slug_stats": r["slug_stats"],
                    "pma_merges": r["pma_merges"],
                })
            print("=" * 124, flush=True)

            # Export winning pure-static arm checkpoint to `args.out`
            winner = min(results, key=lambda r: r["best"]["unseen_args_bpb"])
            win_id = int(winner["arm"]["id"])
            os.makedirs(args.out, exist_ok=True)
            shutil.copy2(os.path.join(shm_dir, "custom_tok.json"), os.path.join(args.out, "custom_tok.json"))
            shutil.copy2(os.path.join(shm_dir, f"arm_{win_id}.pt"), os.path.join(args.out, "model.pt"))
            cfg_out = {
                "model": winner["model_cfg"],
                "dyn_eval": {"enabled": False, "lr_head": 0.0},
                "pointer": "",
                "rc_bonus": "",
                "winner_arm": winner["arm"],
                "winner_best_tag": winner["best_tag"],
            }
            with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                json.dump(cfg_out, f, indent=2)
            with open(os.path.join(args.out, "groupb_screen_report.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "total_wall_s": float(time.perf_counter() - t_start),
                        "winner_arm_id": win_id,
                        "winner_arm_name": winner["arm"]["name"],
                        "winner_unseen_args_bpb": float(winner["best"]["unseen_args_bpb"]),
                        "arms": report_arms,
                    },
                    f,
                    indent=2,
                )
            print(
                f"[gb-screen] EXPORTED winner Arm {win_id} ({winner['arm']['name']}, {winner['best_tag']}) "
                f"unseen_args_bpb={winner['best']['unseen_args_bpb']:.5f} -> {args.out} "
                f"(total wall {time.perf_counter() - t_start:.1f}s)",
                flush=True,
            )
    finally:
        if rank == 0 and shm_dir and os.path.isdir(shm_dir):
            shutil.rmtree(shm_dir, ignore_errors=True)
