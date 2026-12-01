"""sr-36 Group B [B][15m] 8-Arm Epoch-Matched Anti-Memorization & Static Ensembling Screen.

Builds-on: sr-35/exp04-scaled420m-hybrid-swigluttt-2h (0.11979 NEW #1 OVERALL, pure static SWA trunk).
Rule-1 compliant: pure static causal LM (ZERO copy/pointer/copy-mixer/TTA modules).
Claim issue: #091f5fa (zero overlap across all 10 Group B peers).

8 independent single-GPU arms (world=1 each, seed=1337, zero cross-rank NCCL coupling):
  Arm 0: control_sr35_static   (pure static sr-35/exp04 recipe, 12L x 768D x 1536M)
  Arm 1: turncrop_aug          (Axis B1: TurnCrop-Aug p=0.35 on epoch>=1, t<0.80)
  Arm 2: ctx_reg_floor         (Axis B2: Shi et al. / Agent-FLAN context-loss floor)
  Arm 3: lookahead_online      (Axis B3: Zhang et al. Lookahead k=10, alpha=0.5, t in [0.20, 0.92])
  Arm 4: late_batch_ramp       (Axis B4: 2x grad_accum batch ramp for t>=0.55, lr*2^0.35)
  Arm 5: periodic_sam          (Axis B5: Foret et al. Periodic-SAM k=8, rho=0.05, t>=0.25)
  Arm 6: ensemble_2x_full      (Axis B6a: Kim et al. 2x pure-static ensemble, 50%+50% compute)
  Arm 7: ensemble_2x_bagged    (Axis B6b: Breiman+Kim 2x complementary 85% repo-bagged ensemble, 50%+50% compute)
"""
import argparse
import gc
import hashlib
import json
import math
import os
import pickle
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")

import numpy as np
import torch
import torch.nn.functional as F

import cuda_kernels as CK
import model as M
import optim_zero1 as OZ
import prep_utils as PU

ARM_SPECS = [
    {"id": 0, "name": "control_sr35_static"},
    {"id": 1, "name": "turncrop_aug"},
    {"id": 2, "name": "ctx_reg_floor"},
    {"id": 3, "name": "lookahead_online"},
    {"id": 4, "name": "late_batch_ramp"},
    {"id": 5, "name": "periodic_sam"},
    {"id": 6, "name": "ensemble_2x_full"},
    {"id": 7, "name": "ensemble_2x_bagged"},
]


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=1337)
    # 12L x 768D x 1536M (~126M total, 0% Muon pad)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--hidden", type=int, default=768)
    ap.add_argument("--mlp_dim", type=int, default=1536)
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--kv_heads", type=int, default=12)
    ap.add_argument("--gate_groups", type=int, default=2)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--rope_dim", type=int, default=32)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--batch", type=int, default=2)  # T=32768*B=2 = 65536 tok/step; Stage1/2: T=16384*B=4 = 65536
    ap.add_argument("--window_schedule", type=str, default="1024,2048,4096,8192,2048,-1")
    ap.add_argument("--rope_theta", type=float, default=1000000.0)
    ap.add_argument("--lr_mult", type=float, default=0.90)
    # Epoch-matched DataDecide subset (~25.5M CopyTikTok tokens -> exact 5.0x corpus passes = 128M tok)
    ap.add_argument("--subset_src_tokens", type=int, default=30_000_000)
    ap.add_argument("--target_tokens", type=int, default=128_000_000)
    ap.add_argument("--arm_wall_cap", type=float, default=540.0)
    ap.add_argument("--global_deadline_s", type=float, default=720.0)
    ap.add_argument("--n_seen_eval", type=int, default=80)
    ap.add_argument("--n_unseen_eval", type=int, default=160)
    ap.add_argument("--n_sel_eval", type=int, default=32)
    # Tokenizer fit
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--tok_fit_docs", type=int, default=2400)
    ap.add_argument("--tok_fit_slice_toks", type=int, default=4096)
    ap.add_argument("--tok_fit_max_mb", type=float, default=40.0)
    ap.add_argument("--tok_fit_tc_frac", type=float, default=0.10)
    # sr-35/exp04 baseline schedule & weights
    ap.add_argument("--stage1_end", type=float, default=0.12)
    ap.add_argument("--stage2_end", type=float, default=0.65)
    ap.add_argument("--warmup_steps", type=int, default=24)
    ap.add_argument("--wsd_decay", type=float, default=0.50)
    ap.add_argument("--min_lr_frac", type=float, default=0.015)
    ap.add_argument("--swa_start", type=float, default=0.78)
    ap.add_argument("--swa_every", type=int, default=8)
    ap.add_argument("--stratify_shards", type=int, default=8)
    ap.add_argument("--one_win_per_sess", type=int, default=1)
    ap.add_argument("--ctx_warmup", type=int, default=4096)
    ap.add_argument("--tier_a_frac", type=float, default=0.75)
    ap.add_argument("--repo_alpha", type=float, default=0.50)
    ap.add_argument("--res0_rel", type=float, default=0.16)
    ap.add_argument("--dup_rel", type=float, default=0.22)
    ap.add_argument("--w_args", type=float, default=1.00)
    ap.add_argument("--w_args_synth", type=float, default=1.24)
    ap.add_argument("--w_args_copy", type=float, default=0.96)
    ap.add_argument("--w_copy_src", type=float, default=0.42)
    ap.add_argument("--w_tc_shell", type=float, default=0.36)
    ap.add_argument("--w_reply", type=float, default=0.28)
    ap.add_argument("--w_think", type=float, default=0.20)
    ap.add_argument("--w_user", type=float, default=0.28)
    ap.add_argument("--w_sys", type=float, default=0.04)
    ap.add_argument("--w_tool", type=float, default=0.11)
    ap.add_argument("--anneal_start", type=float, default=0.68)
    ap.add_argument("--anneal_min", type=float, default=0.15)
    ap.add_argument("--beta_conj_max", type=float, default=0.10)
    ap.add_argument("--mtp2_weight", type=float, default=0.12)
    ap.add_argument("--mtp3_weight", type=float, default=0.06)
    ap.add_argument("--mtp_cap", type=int, default=2048)
    ap.add_argument("--ce_chunk", type=int, default=16384)
    ap.add_argument("--compile", type=int, default=1)
    # Local CPU smoke-test controls
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--smoke_arms", type=str, default="")
    return ap.parse_args()


def _atomic_write_json(path: str, obj: dict):
    tmp = path + f".tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def _atomic_save_pt(path: str, obj):
    tmp = path + f".tmp.{os.getpid()}"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _build_model_cfg(args, ctok: M.CopyTikTok, eot_id: int):
    w_sched = tuple(int(x) for x in args.window_schedule.split(",") if x.strip())
    cfg = dict(M.CONFIG)
    cfg.update(
        vocab=int(ctok.vocab_size),
        bos_id=int(ctok.bos_id),
        eos_id=int(ctok.eos_id),
        eot_id=int(eot_id),
        hidden=int(args.hidden),
        mlp_dim=int(args.mlp_dim),
        layers=int(args.layers),
        heads=int(args.heads),
        kv_heads=int(args.kv_heads),
        gate_groups=int(args.gate_groups),
        head_dim=int(args.head_dim),
        rope_dim=int(args.rope_dim),
        ve_gate_dim=min(32, int(args.head_dim)),
        unet_skips=True,
        global_shift_nope=True,
        diag_beta_low=0.05,
        diag_beta_high=0.80,
        use_ctw_isocopy=True,
        use_holo=True,
        use_lexmix_v=True,
        use_ssmax=False,
        use_ptr_sink=False,
        use_recency=True,
        use_lexsym_init=True,
        s_iso_init=0.25,
        ctw0_diag_init=0.5,
        ctw0_bias_init=-2.0,
        holo_gammas=(0.35, 0.65, 0.82),
        atom_init=0.25,
        window_schedule=w_sched,
        window_pattern="SSSL",
        short_window=2048,
        rope_theta=float(args.rope_theta),
        eps=1e-5,
        seq_len=int(args.seq_len),
    )
    return cfg


def _scan_prefix_metadata(split_dir: str, max_rows: int):
    """Fast prefix scanner over sessions.jsonl.gz (first `max_rows` rows -> ~1200+ unique repos in ~12s)."""
    path = None
    for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
        p = os.path.join(split_dir, fn)
        if os.path.isfile(p):
            path = p
            break
    if path is None:
        return None
    res_arr = np.full(max_rows, -1, dtype=np.int8)
    repos = [""] * max_rows
    insts = [""] * max_rows
    n_read = 0
    try:
        import gzip
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fobj:
            for line in fobj:
                if n_read >= max_rows:
                    break
                # Fast regex-free JSON parse (prefix is only 10K lines -> ~10s total)
                obj = json.loads(line)
                rv = obj.get("resolved", None)
                if rv is True or rv == 1 or rv == "1":
                    res_arr[n_read] = 1
                elif rv is False or rv == 0 or rv == "0":
                    res_arr[n_read] = 0
                inst = str(obj.get("instance_id") or "")
                rk = str(obj.get("repo") or obj.get("repo_key") or "")
                if not rk and "__" in inst:
                    rk = inst.split("__", 1)[0]
                repos[n_read] = rk
                insts[n_read] = inst
                n_read += 1
        return (res_arr[:n_read], repos[:n_read], insts[:n_read])
    except Exception as exc:
        print(f"[prep][warn] prefix metadata scan failed: {exc}", flush=True)
        return None


def run_shared_prep(args, shared_dir: str):
    """Rank 0 prepares tokenizer, repo-disjoint splits, subset retokenization, and pre-masked eval packs."""
    t0 = time.perf_counter()
    os.makedirs(shared_dir, exist_ok=True)
    smoke = bool(args.smoke)

    src_toks, src_offs = PU.load_source_tokens(args.data)
    n_all = len(src_offs)
    src_tok_json = M.resolve_tokenizer_path(os.path.join(args.data, "tokenizer.json"))

    # Launch fast prefix metadata scan (10K sessions -> ~1200+ real repos in ~12s) overlapped with BPE fit!
    import threading
    meta_box = [None]
    meta_max_rows = min(n_all, 300 if smoke else 10000)

    def _meta_thr():
        meta_box[0] = _scan_prefix_metadata(args.data, meta_max_rows)

    t_meta = threading.Thread(target=_meta_thr, daemon=True)
    t_meta.start()

    tok_fit_docs = 64 if smoke else int(args.tok_fit_docs)
    target_vocab = min(2048, int(args.target_vocab)) if smoke else int(args.target_vocab)
    tok_fit_mb = 2.0 if smoke else float(args.tok_fit_max_mb)
    src_dec = PU.SourceDecoder(src_tok_json)

    print(f"[prep] Fitting IsoHomoCopyTikTok V={target_vocab} on {tok_fit_docs} docs (smoke={smoke})...", flush=True)
    ctok = PU.fit_copy_tokenizer(
        src_toks, src_offs, src_dec,
        target_vocab=target_vocab,
        fit_docs=tok_fit_docs,
        seed=int(args.seed),
        slice_toks=int(args.tok_fit_slice_toks),
        max_mb=tok_fit_mb,
        tc_frac=float(args.tok_fit_tc_frac),
    )
    ctok_path = os.path.join(shared_dir, "custom_tok.json")
    ctok.save(ctok_path)
    t_meta.join()
    meta_res = meta_box[0]
    n_meta = len(meta_res[0]) if meta_res is not None else 0
    print(f"[prep] Tokenizer fit + prefix metadata ({n_meta} real rows) done in {time.perf_counter()-t0:.1f}s", flush=True)

    # Group scanned sessions by real repo_key (fallback to coarse bucket only if sessions.jsonl.gz absent)
    repo_to_docs = {}
    doc_lens = (src_offs[:, 1] - src_offs[:, 0]).astype(np.int64)

    if meta_res is not None and n_meta >= 50:
        doc_resolved, doc_repo, doc_inst = meta_res
        for i in range(n_meta):
            rk = str(doc_repo[i] or f"unk_{i % 256}")
            doc_repo[i] = rk
            repo_to_docs.setdefault(rk, []).append(i)
    else:
        n_fb = min(n_all, 10000)
        doc_resolved = np.ones(n_fb, dtype=np.int8)
        doc_repo = [f"bucket_{i % 200}" for i in range(n_fb)]
        doc_inst = [f"inst_{i}" for i in range(n_fb)]
        for i in range(n_fb):
            repo_to_docs.setdefault(doc_repo[i], []).append(i)

    rng = np.random.default_rng(int(args.seed))
    all_repos = sorted(repo_to_docs.keys())
    rng.shuffle(all_repos)

    if smoke:
        train_repos = all_repos[:20]
        unseen_repos = all_repos[20:45]
        train_orig = [d for r in train_repos for d in repo_to_docs[r][:2]][:24]
        unseen_pool = [d for r in unseen_repos for d in repo_to_docs[r] if doc_resolved[d] == 1]
        if len(unseen_pool) < 6:
            unseen_pool = [d for r in unseen_repos for d in repo_to_docs[r]]
        seen_eval_orig = [d for d in train_orig if doc_resolved[d] == 1][:4] or train_orig[:4]
        unseen_eval_orig = unseen_pool[:4]
        sel_eval_orig = unseen_pool[4:6] if len(unseen_pool) >= 6 else unseen_pool[:2]
        n_tr_r = len(train_repos)
        bag_a_repos = set(train_repos[max(1, n_tr_r // 6):])
        bag_b_repos = set(train_repos[:n_tr_r - max(1, n_tr_r // 6)])
    else:
        # Select stratified train repos up to ~37.5M source tokens (~32M CopyTikTok tokens)
        train_repos = []
        train_orig = []
        acc_src_toks = 0
        target_src = int(args.subset_src_tokens)
        repo_cursor = 0
        while repo_cursor < len(all_repos) and acc_src_toks < target_src:
            rk = all_repos[repo_cursor]
            repo_cursor += 1
            dlist = repo_to_docs[rk]
            # Avoid one mega-repo dominating >12% of the subset
            rk_toks = int(sum(doc_lens[d] for d in dlist))
            if rk_toks > int(0.12 * target_src) and len(train_repos) >= 10:
                continue
            train_repos.append(rk)
            train_orig.extend(dlist)
            acc_src_toks += rk_toks

        # Build two complementary 85% repo bags (holding out disjoint 15% of train repos each)
        n_tr_r = len(train_repos)
        n_drop = max(1, int(round(0.15 * n_tr_r)))
        bag_perm = list(train_repos)
        rng.shuffle(bag_perm)
        drop_a = set(bag_perm[:n_drop])
        drop_b = set(bag_perm[n_drop:2 * n_drop])
        bag_a_repos = set(train_repos) - drop_a
        bag_b_repos = set(train_repos) - drop_b

        # Seen train res=1 eval docs (balanced short <=40K Llama vs long >40K Llama)
        tr_res1_short = [d for d in train_orig if doc_resolved[d] == 1 and doc_lens[d] <= 40000]
        tr_res1_long = [d for d in train_orig if doc_resolved[d] == 1 and doc_lens[d] > 40000]
        rng.shuffle(tr_res1_short)
        rng.shuffle(tr_res1_long)
        ns_half = int(args.n_seen_eval) // 2
        seen_eval_orig = tr_res1_short[:ns_half] + tr_res1_long[:int(args.n_seen_eval) - ns_half]

        # Strictly unseen-repo res=1 eval docs (unseen_val + disjoint sel_res1)
        unseen_repos = all_repos[repo_cursor:]
        un_short, un_long = [], []
        # Cap at 2 docs per unseen repo for maximum repo diversity
        for rk in unseen_repos:
            dlist = [d for d in repo_to_docs[rk] if doc_resolved[d] == 1]
            if not dlist:
                continue
            rng.shuffle(dlist)
            for d in dlist[:2]:
                if doc_lens[d] <= 40000:
                    un_short.append(d)
                else:
                    un_long.append(d)
        rng.shuffle(un_short)
        rng.shuffle(un_long)
        nu_half = int(args.n_unseen_eval) // 2
        nsel_half = int(args.n_sel_eval) // 2
        unseen_eval_orig = un_short[:nu_half] + un_long[:int(args.n_unseen_eval) - nu_half]
        sel_eval_orig = (
            un_short[nu_half:nu_half + nsel_half]
            + un_long[int(args.n_unseen_eval) - nu_half:int(args.n_unseen_eval) - nu_half + (int(args.n_sel_eval) - nsel_half)]
        )

    max_chars_smoke = 30000 if smoke else 0
    n_workers = 2 if smoke else min(16, os.cpu_count() or 8)

    t_rt = time.perf_counter()
    toks_arr, cats_arr, offs_arr, turn_offs = PU.retokenize_and_tag_subset(
        args.data, src_tok_json, ctok, src_offs, train_orig, shared_dir,
        n_workers=n_workers, max_chars_smoke=max_chars_smoke,
    )
    seen_docs = PU.prepare_eval_docs_parallel(
        args.data, src_tok_json, ctok, src_offs, seen_eval_orig, shared_dir,
        n_workers=n_workers, max_chars_smoke=max_chars_smoke,
    )
    unseen_docs = PU.prepare_eval_docs_parallel(
        args.data, src_tok_json, ctok, src_offs, unseen_eval_orig, shared_dir,
        n_workers=n_workers, max_chars_smoke=max_chars_smoke,
    )
    sel_docs = PU.prepare_eval_docs_parallel(
        args.data, src_tok_json, ctok, src_offs, sel_eval_orig, shared_dir,
        n_workers=n_workers, max_chars_smoke=max_chars_smoke,
    )

    # Sub-metadata aligned with local indices 0..len(train_orig)-1 as (res_arr, repos, insts)
    n_sub = len(train_orig)
    sub_res = np.zeros(n_sub, dtype=np.int8)
    sub_repos = [""] * n_sub
    sub_insts = [""] * n_sub
    bag_a_mask = np.zeros(n_sub, dtype=bool)
    bag_b_mask = np.zeros(n_sub, dtype=bool)
    for loc_i, orig_i in enumerate(train_orig):
        rk = doc_repo[orig_i]
        sub_res[loc_i] = int(doc_resolved[orig_i])
        sub_repos[loc_i] = rk
        sub_insts[loc_i] = str(doc_inst[orig_i])
        if rk in bag_a_repos:
            bag_a_mask[loc_i] = True
        if rk in bag_b_repos:
            bag_b_mask[loc_i] = True
    sub_meta = (sub_res, sub_repos, sub_insts)

    np.save(os.path.join(shared_dir, "train_toks.npy"), toks_arr)
    np.save(os.path.join(shared_dir, "train_cats.npy"), cats_arr)
    np.save(os.path.join(shared_dir, "train_offs.npy"), offs_arr)
    np.save(os.path.join(shared_dir, "bag_a_mask.npy"), bag_a_mask)
    np.save(os.path.join(shared_dir, "bag_b_mask.npy"), bag_b_mask)
    with open(os.path.join(shared_dir, "turn_offs.pkl"), "wb") as f:
        pickle.dump(turn_offs, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(os.path.join(shared_dir, "meta_sub.pkl"), "wb") as f:
        pickle.dump(sub_meta, f, protocol=pickle.HIGHEST_PROTOCOL)
    _atomic_save_pt(os.path.join(shared_dir, "eval_packs.pt"), {
        "seen": seen_docs,
        "unseen": unseen_docs,
        "sel": sel_docs,
    })

    prep_summary = {
        "n_train_repos": len(train_repos),
        "n_train_docs": len(train_orig),
        "train_copy_toks": int(len(toks_arr)),
        "bag_a_docs": int(bag_a_mask.sum()),
        "bag_b_docs": int(bag_b_mask.sum()),
        "n_seen": len(seen_docs),
        "n_unseen": len(unseen_docs),
        "n_sel": len(sel_docs),
        "prep_seconds": round(time.perf_counter() - t0, 2),
    }
    _atomic_write_json(os.path.join(shared_dir, "prep_done.json"), prep_summary)
    print(
        f"[prep] COMPLETE in {prep_summary['prep_seconds']:.1f}s (retok+eval={time.perf_counter()-t_rt:.1f}s) | "
        f"train={prep_summary['n_train_docs']} docs ({prep_summary['n_train_repos']} repos, "
        f"{prep_summary['train_copy_toks']/1e6:.2f}M CopyTikTok toks) | "
        f"bagA={prep_summary['bag_a_docs']}, bagB={prep_summary['bag_b_docs']} | "
        f"eval: seen={len(seen_docs)}, unseen={len(unseen_docs)}, sel={len(sel_docs)}",
        flush=True,
    )
    return prep_summary


@torch.no_grad()
def eval_premasked_docs(models, weights, eval_docs: list, ctok: M.CopyTikTok, seq_len: int, device: torch.device):
    """Pure-GPU exact AgenticBPB evaluation on pre-tokenized/pre-masked docs (K=1 or K=2 static ensemble).
    Returns dict with aggregate bpb, synth_bpb (cat=6), copy_bpb (cat=7), and per-doc [bits, bytes] arrays.
    """
    if isinstance(models, M.MHGAU):
        models = [models]
    for m in models:
        m.eval()
    wrapper = M._M(models, weights, ctok, device, seq_len)
    ln2 = math.log(2.0)
    S = max(1, seq_len // 2)

    doc_bits = np.zeros(len(eval_docs), dtype=np.float64)
    doc_bytes = np.zeros(len(eval_docs), dtype=np.float64)
    tot_synth_bits = 0.0
    tot_synth_bytes = 0.0
    tot_copy_bits = 0.0
    tot_copy_bytes = 0.0

    for d_i, doc in enumerate(eval_docs):
        ids_np = doc["ids"]
        cats_np = doc["cats"]
        a_mask = doc["a_mask"]
        tok_blen = doc["tok_blen"]
        n_tok = len(ids_np)
        doc_bytes[d_i] = float(doc["a_bytes"])
        if n_tok < 2 or doc["a_bytes"] <= 0:
            continue

        lo, prev = 0, 0
        b_doc = 0.0
        while lo < n_tok:
            hi = min(lo + seq_len, n_tok)
            sf = max(1, prev - lo)
            win_mask = a_mask[lo:hi]
            if hi - lo > sf and bool(win_mask[sf:].any()):
                ids_2d = torch.from_numpy(ids_np[lo:hi].astype(np.int64)).unsqueeze(0).to(device)
                logits = wrapper.logits(ids_2d)[0]
                T_w = hi - lo
                sel_np = win_mask[sf:T_w]
                sel_t = torch.from_numpy(sel_np).to(device=device, dtype=torch.bool)
                nll_bits = (F.cross_entropy(logits[sf - 1:T_w - 1], ids_2d[0, sf:T_w], reduction="none") / ln2)
                b_doc += float(nll_bits[sel_t].double().sum().item())

                cats_w = cats_np[lo + sf:hi]
                blen_w = tok_blen[lo + sf:hi]
                m6 = sel_np & (cats_w == 6)
                m7 = sel_np & (cats_w == 7)
                if m6.any():
                    m6_t = torch.from_numpy(m6).to(device=device, dtype=torch.bool)
                    tot_synth_bits += float(nll_bits[m6_t].double().sum().item())
                    tot_synth_bytes += float(blen_w[m6].sum())
                if m7.any():
                    m7_t = torch.from_numpy(m7).to(device=device, dtype=torch.bool)
                    tot_copy_bits += float(nll_bits[m7_t].double().sum().item())
                    tot_copy_bytes += float(blen_w[m7].sum())
            if hi == n_tok:
                break
            prev = hi
            lo += S
        doc_bits[d_i] = b_doc

    tot_b = float(doc_bits.sum())
    tot_by = float(doc_bytes.sum())
    return {
        "bpb": (tot_b / tot_by) if tot_by > 0 else float("inf"),
        "synth_bpb": (tot_synth_bits / tot_synth_bytes) if tot_synth_bytes > 0 else float("inf"),
        "copy_bpb": (tot_copy_bits / tot_copy_bytes) if tot_copy_bytes > 0 else float("inf"),
        "doc_bits": doc_bits.tolist(),
        "doc_bytes": doc_bytes.tolist(),
    }


def _clone_state_dict_cpu_bf16(model: M.MHGAU) -> dict:
    out = {}
    for k, v in model.state_dict().items():
        if v.is_floating_point() and v.ndim >= 2:
            out[k] = v.detach().to(device="cpu", dtype=torch.bfloat16).clone()
        else:
            out[k] = v.detach().to(device="cpu").clone()
    return out


def train_single_member(
    args,
    arm_id: int,
    arm_name: str,
    member_tag: str,
    seed: int,
    ctok: M.CopyTikTok,
    toks_arr: np.ndarray,
    cats_arr: np.ndarray,
    offs_arr: np.ndarray,
    turn_offs: list,
    sub_meta: list,
    doc_keep_mask: np.ndarray,
    eval_packs: dict,
    device: torch.device,
    target_tokens: int,
    wall_cap_s: float,
    milestone_tokens: list,
    capture_mid_tokens: int = 0,
):
    """Trains one pure-static MHGAU member on cuda:{local_rank} (world=1) with exact equal-token & equal-time probes."""
    t_start = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    tagger = PU.ToolArgsTokenTagger(ctok)
    eot_id = ctok.token_to_id("<|eot_id|>")
    eot_id = int(eot_id) if eot_id is not None else -1

    # Filter subset docs cleanly if repo-bagged (Arm 7)
    if doc_keep_mask is not None and not bool(doc_keep_mask.all()):
        keep_idx = np.flatnonzero(doc_keep_mask)
        offs_use = offs_arr[keep_idx]
        s_res, s_rep, s_ins = sub_meta
        meta_use = (s_res[keep_idx], [s_rep[int(i)] for i in keep_idx], [s_ins[int(i)] for i in keep_idx])
        turn_use = [turn_offs[int(i)] for i in keep_idx]
    else:
        offs_use = offs_arr
        meta_use = sub_meta
        turn_use = turn_offs

    prompt_hashes, sess_hashes, shard_of, _n_prompts, eff_shards = PU.compute_prompt_hashes_and_shards(
        toks_arr, offs_use, tagger, n_shards=int(args.stratify_shards), seed=seed
    )
    p_inc, repo_ids, _p_stats = PU.compute_selection_plan(
        offs_use, meta_use, prompt_hashes, set(),
        T=int(args.seq_len),
        one_win_per_sess=bool(args.one_win_per_sess),
        tier_a_frac=float(args.tier_a_frac),
        repo_alpha=float(args.repo_alpha),
        res0_rel=float(args.res0_rel),
        dup_rel=float(args.dup_rel),
    )
    resampler = PU.GoldenEpochResampler(p_inc, repo_ids, set(), seed=seed)

    m_cfg = _build_model_cfg(args, ctok, eot_id)
    model = M.MHGAU(m_cfg).to(device)
    model.train()
    layer_windows = [int(blk.window) for blk in model.layers]

    use_direct_leaf = (device.type == "cuda") or (M.TK._TRITON_CPU and M.TK._HAS_TRITON)
    opt = OZ.ShardedSplitMuonH(
        model, rank=0, world=1, momentum=0.95, beta1=0.9, beta2=0.98,
        muon_beta2=0.95, horizon_b2=True, max_grad_norm=1.0,
        mom_warm_steps=(4 if args.smoke else 200),
    )
    if device.type == "cuda":
        opt.warmup_compiled_helpers()

    # MTP heads (sr-35/exp04 baseline)
    mtp_mod = PU.ToolCallMTPAdapter(int(args.hidden), eps=1e-5).to(device)
    mtp_params = list(mtp_mod.parameters())
    mtp_opt = torch.optim.AdamW(mtp_params, lr=0.003, betas=(0.9, 0.95), weight_decay=0.0)
    mtp_cap = min(int(args.mtp_cap), int(args.batch) * int(args.seq_len) // 2)
    mtp_ws = CK.DenseBF16CEWorkspace(chunk=mtp_cap, vocab=ctok.vocab_size, hidden=int(args.hidden), device=device, world=1)
    mtp_zero_amask = torch.zeros(mtp_cap, dtype=torch.float32, device=device)

    T3 = int(args.seq_len)
    B3 = int(args.batch)
    toks_per_micro = T3 * B3
    T12 = max(128, T3 // 2)
    B12 = B3 * 2
    assert T12 * B12 == toks_per_micro, "T*B must stay constant across stages"

    ce_chunk_eff = min(int(args.ce_chunk), toks_per_micro)
    ce_ws = CK.DenseBF16CEWorkspace(
        chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=int(args.hidden), device=device, world=1
    )
    args_stats_out = [
        torch.zeros((), dtype=torch.float32, device=device),
        torch.zeros((), dtype=torch.float32, device=device),
    ]
    rope_cos, rope_sin = M.rope_tables(T3, int(args.rope_dim), float(args.rope_theta), device)

    # Category loss LUTs (Arm 2 overrides context retention + Agent-FLAN tc_shell split)
    is_ctx_floor = (arm_id == 2)
    w_dead_lut = torch.tensor([args.w_tool, 0.0, 0.0, args.w_think, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    if is_ctx_floor:
        # Separate tc_shell (cat=5) so format tokens still decay to 0.15 while content context stays at 0.55
        w_ctx_lut = torch.tensor([0.0, args.w_sys, args.w_user, 0.0, args.w_reply, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
        w_shell_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, args.w_tc_shell, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
        anneal_min_ctx = 0.55
        anneal_min_dead = 0.60
        anneal_min_src = 0.75
        anneal_min_shell = 0.15
    else:
        w_ctx_lut = torch.tensor([0.0, args.w_sys, args.w_user, 0.0, args.w_reply, args.w_tc_shell, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
        w_shell_lut = None
        anneal_min_ctx = float(args.anneal_min)
        anneal_min_dead = 0.25
        anneal_min_src = 0.50
        anneal_min_shell = anneal_min_ctx

    w_src_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_copy_src], dtype=torch.float32, device=device)
    w_synth_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_copy_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=torch.float32, device=device)
    mtp_cat_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0], dtype=torch.float32, device=device)
    conj_cat_lut = torch.tensor([True, False, True, True, False, False, True, True, True], dtype=torch.bool, device=device)
    phi_lut_gpu = torch.from_numpy(tagger.phi_arr).to(device=device, dtype=torch.long)
    has_conj_vocab = (int(np.sum(tagger.phi_arr >= 0)) > 0) and (float(args.beta_conj_max) > 0.0)

    # Stage loaders with optional Arm 1 TurnCrop-Aug (strictly off in cooldown t >= 0.80)
    turncrop_state = {"active": (arm_id == 1)}
    epoch_cache_12 = {}
    epoch_cache_3 = {}

    def pack_fn(T_cur: int, ep: int):
        return PU.pack_epoch_sharded_bins(
            offs_use, T_cur, shard_of, eff_shards, resampler, sess_hashes,
            one_win_per_sess=bool(args.one_win_per_sess),
            ctx_warmup=min(int(args.ctx_warmup), T_cur // 4),
            epoch=ep,
            layer_windows=layer_windows,
            turncrop_prob=0.35 if arm_id == 1 else 0.0,
            turn_offs=turn_use if arm_id == 1 else None,
            turncrop_seed=seed,
            turncrop_active=bool(turncrop_state["active"]),
        )

    loader_12 = PU.StageLoader(
        toks_arr, cats_arr, T12, B12, rank=0, world=1, data_seed=seed,
        bos_id=ctok.bos_id, eos_id=ctok.eos_id, work_match_block=32,
        epoch_cache=epoch_cache_12, pack_fn=pack_fn, start_ep=0, start_frac=0.0, autostart=True,
    )
    loader_3 = None
    cur_loader = loader_12
    in_stage3 = False
    turncrop_turned_off = False

    base_scale = (512.0 / float(args.hidden)) ** 0.5 * float(args.lr_mult)
    peak_lr = 0.02 * base_scale
    peak_adam_lr = 0.008 * base_scale
    peak_mtp_lr = 0.003 * base_scale

    # Peak-shape OOM check on GPU before main loop (KNOWN_FAILURES #7)
    total_micro_target = max(1, int(round(target_tokens / float(toks_per_micro))))
    if args.max_steps > 0:
        total_micro_target = int(args.max_steps)

    def _compute_aux(t_frac: float):
        if t_frac <= args.anneal_start:
            a_prog = 0.0
        else:
            a_prog = min(1.0, max(0.0, (t_frac - args.anneal_start) / max(1e-6, 1.0 - args.anneal_start)))
        af_ctx = 1.0 - (1.0 - anneal_min_ctx) * a_prog
        af_dead = 1.0 - (1.0 - anneal_min_dead) * a_prog
        af_src = 1.0 - (1.0 - anneal_min_src) * a_prog
        af_shell = 1.0 - (1.0 - anneal_min_shell) * a_prog

        p_cal = min(1.0, max(0.0, (t_frac - args.stage2_end) / 0.20))
        w6_cur = (1.0 - p_cal) * args.w_args_synth + p_cal * args.w_args
        w7_cur = (1.0 - p_cal) * args.w_args_copy + p_cal * args.w_args

        if t_frac >= args.stage2_end:
            stg12_scale = 0.0
        elif t_frac <= args.stage1_end:
            stg12_scale = 1.0
        else:
            stg12_scale = 1.0 - (t_frac - args.stage1_end) / max(1e-6, args.stage2_end - args.stage1_end)
        beta_conj_cur = (args.beta_conj_max * stg12_scale) if has_conj_vocab else 0.0
        lam2_cur = args.mtp2_weight * stg12_scale
        lam3_cur = args.mtp3_weight * stg12_scale
        return af_ctx, af_dead, af_src, af_shell, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur

    def _fwd_bwd_micro(batch_tuple, t_frac_cur: float, loss_scale: float = 1.0):
        ids, cu, mx, pos_ids, doc_keep, tgt, cat_tgt, valid = batch_tuple
        vf = valid.to(torch.float32)
        cat_idx = cat_tgt.long()
        af_ctx, af_dead, af_src, af_shell, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur = _compute_aux(t_frac_cur)

        w_lut_cur = (
            af_dead * w_dead_lut
            + af_ctx * w_ctx_lut
            + af_src * w_src_lut
            + w6_cur * w_synth_lut
            + w7_cur * w_copy_lut
        )
        if w_shell_lut is not None:
            w_lut_cur = w_lut_cur + af_shell * w_shell_lut
        w_tot = w_lut_cur.index_select(0, cat_idx) * vf
        a_mask = ((cat_tgt == 6) | (cat_tgt == 7)).to(torch.float32) * vf

        if beta_conj_cur > 0.0:
            raw_phi = phi_lut_gpu.index_select(0, tgt)
            use_conj = conj_cat_lut.index_select(0, cat_idx) & valid
            conj_tgt = torch.where(use_conj, raw_phi, -1)
        else:
            conj_tgt = None

        mtp_active = (lam2_cur > 0.0) or (lam3_cur > 0.0)
        idx2 = idx3 = w2_sel = w3_sel = None
        w2_sum = torch.zeros((), dtype=torch.float32, device=device)
        w3_sum = torch.zeros((), dtype=torch.float32, device=device)
        if mtp_active:
            N_loc = valid.shape[0]
            if lam2_cur > 0.0 and N_loc >= 2:
                valid2 = valid[:-1] & valid[1:]
                w2_cand = mtp_cat_lut.index_select(0, cat_idx[1:]) * valid2.to(torch.float32)
                k2 = min(mtp_cap, N_loc - 1)
                w2_sel, idx2 = torch.topk(w2_cand, k=k2, largest=True, sorted=False)
                w2_sum = w2_sel.sum()
            if lam3_cur > 0.0 and N_loc >= 3:
                valid3 = valid[:-2] & valid[1:-1] & valid[2:]
                w3_cand = mtp_cat_lut.index_select(0, cat_idx[2:]) * valid3.to(torch.float32)
                k3 = min(mtp_cap, N_loc - 2)
                w3_sel, idx3 = torch.topk(w3_cand, k=k3, largest=True, sorted=False)
                w3_sum = w3_sel.sum()
        w_stats = torch.stack([w_tot.sum(), w2_sum, w3_sum])

        cos = rope_cos.index_select(0, pos_ids)
        sin = rope_sin.index_select(0, pos_ids)
        log_pos = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
        sink_local = (~doc_keep) | (ids == eot_id) if eot_id >= 0 else (~doc_keep)

        if use_direct_leaf:
            h = model.hidden(
                ids, cos, sin, doc_keep, cu, mx,
                log_pos=log_pos, sink_local=sink_local,
                bf16_layer_views=opt.bf16_layer_views,
                w_ve_all_leaf=opt.w_ve_all_leaf,
            )
        else:
            h = model.hidden(ids, cos, sin, doc_keep, cu, mx, log_pos=log_pos, sink_local=sink_local)

        loss_main = CK.FusedDenseBF16CE.apply(
            h, opt.head_act, tgt, w_tot, a_mask,
            w_stats[0], None, 1.0, ce_ws, opt.g_head_sh, [], args_stats_out,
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

        (total_loss * float(loss_scale)).backward()
        return mtp_active, float(loss_main.detach().item())

    def _copy_non_direct_grads():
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

    # Evaluation subsets for intermediate milestones (fast) vs final (full 80 seen + 160 unseen + 32 sel)
    seen_fast = eval_packs["seen"][:min(48, len(eval_packs["seen"]))]
    unseen_fast = eval_packs["unseen"][:min(96, len(eval_packs["unseen"]))]

    milestones_pending = sorted([int(x) for x in milestone_tokens if int(x) > 0])
    milestone_logs = []
    mid_ckpt_cpu = None
    mid_captured = False

    tokens_seen = 0
    opt_steps = 0
    micro_steps = 0
    stage12_micros = 0
    la_initialized = False
    la_counter = 0
    accum2_steps = 0
    eval_wall_acc = 0.0

    try:
        while tokens_seen < target_tokens:
            train_elapsed = (time.perf_counter() - t_start) - eval_wall_acc
            if train_elapsed >= wall_cap_s:
                break
            if args.max_steps > 0 and opt_steps >= int(args.max_steps):
                break

            t_frac_tok = min(1.0, tokens_seen / float(max(1, target_tokens)))
            t_frac_wall = min(1.0, train_elapsed / float(max(1.0, wall_cap_s)))
            t_frac = max(t_frac_tok, t_frac_wall)

            # Switch Stage 1/2 (16K x 4) -> Stage 3 (32K x 2) cleanly at stage2_end
            if (not in_stage3) and (t_frac >= float(args.stage2_end)):
                cur_ep, cur_ef = loader_12.cursor_state(stage12_micros)
                loader_12.stop()
                loader_3 = PU.StageLoader(
                    toks_arr, cats_arr, T3, B3, rank=0, world=1, data_seed=seed + 17,
                    bos_id=ctok.bos_id, eos_id=ctok.eos_id, work_match_block=32,
                    epoch_cache=epoch_cache_3, pack_fn=pack_fn,
                    start_ep=cur_ep, start_frac=cur_ef, autostart=True,
                )
                cur_loader = loader_3
                in_stage3 = True

            # Arm 1: Turn off TurnCrop-Aug strictly in cooldown (t_frac >= 0.80)
            if arm_id == 1 and (not turncrop_turned_off) and t_frac >= 0.80:
                turncrop_state["active"] = False
                turncrop_turned_off = True
                if in_stage3 and loader_3 is not None:
                    cur_ep, cur_ef = loader_3.cursor_state(micro_steps - stage12_micros)
                    loader_3.stop()
                    epoch_cache_3.clear()
                    loader_3 = PU.StageLoader(
                        toks_arr, cats_arr, T3, B3, rank=0, world=1, data_seed=seed + 31,
                        bos_id=ctok.bos_id, eos_id=ctok.eos_id, work_match_block=32,
                        epoch_cache=epoch_cache_3, pack_fn=pack_fn,
                        start_ep=cur_ep, start_frac=cur_ef, autostart=True,
                    )
                    cur_loader = loader_3

            # Arm 4: Late-epoch 2x batch-size ramp for t_frac >= 0.55
            use_accum2 = (arm_id == 4) and (t_frac >= 0.55)
            b_mult = 2.0 if use_accum2 else 1.0
            if use_accum2:
                accum2_steps += 1
            else:
                accum2_steps = 0

            lr_cur, _, mom_cd_cur = PU.clock_wsd_schedule(
                opt_steps + 1, t_frac, peak_lr,
                warmup_steps=int(args.warmup_steps),
                wsd_decay=float(args.wsd_decay),
                min_lr_frac=float(args.min_lr_frac),
                anneal_start=float(args.anneal_start),
                anneal_min=float(anneal_min_ctx),
                mom_cooldown=True,
                batch_mult=b_mult,
                stage_steps=max(1, accum2_steps),
                crit_batch_exp=0.35,
            )
            lr_ratio = lr_cur / max(1e-12, peak_lr)
            adam_lr_cur = peak_adam_lr * lr_ratio

            # Arm 5: Periodic-SAM every k=8 steps for t_frac >= 0.25
            do_sam = (arm_id == 5) and (t_frac >= 0.25) and (opt_steps % 8 == 7)

            opt.zero_grads()
            mtp_opt.zero_grad(set_to_none=True)

            if use_accum2:
                b0 = cur_loader.next(device)
                mtp_act0, _ = _fwd_bwd_micro(b0, t_frac, loss_scale=0.5)
                gW_acc = ce_ws.gW_fp32_pad.clone()
                b1 = cur_loader.next(device)
                mtp_act1, _ = _fwd_bwd_micro(b1, t_frac, loss_scale=0.5)
                ce_ws.gW_fp32_pad.add_(gW_acc).mul_(0.5)
                opt.g_head_sh.copy_(ce_ws.gW_fp32_pad[:opt.g_head_sh.shape[0]])
                mtp_active = mtp_act0 or mtp_act1
                micro_steps += 2
                tokens_seen += 2 * toks_per_micro
                if not in_stage3:
                    stage12_micros += 2
            elif do_sam:
                b0 = cur_loader.next(device)
                _fwd_bwd_micro(b0, t_frac, loss_scale=1.0)
                saved = opt.sam_perturb_and_save(ce_ws.gW_fp32_pad, rho=0.05, use_direct_leaf=use_direct_leaf)
                opt.zero_grads()
                mtp_opt.zero_grad(set_to_none=True)
                mtp_active, _ = _fwd_bwd_micro(b0, t_frac, loss_scale=1.0)
                opt.sam_restore(saved)
                micro_steps += 1
                tokens_seen += toks_per_micro
                if not in_stage3:
                    stage12_micros += 1
            else:
                b0 = cur_loader.next(device)
                mtp_active, _ = _fwd_bwd_micro(b0, t_frac, loss_scale=1.0)
                micro_steps += 1
                tokens_seen += toks_per_micro
                if not in_stage3:
                    stage12_micros += 1

            _copy_non_direct_grads()
            opt.step(lr_cur, adam_lr_cur, ce_ws.gW_fp32_pad, [], mom_cd_frac=mom_cd_cur, batch_mult=b_mult)
            if mtp_active:
                for pg in mtp_opt.param_groups:
                    pg["lr"] = peak_mtp_lr * lr_ratio
                torch.nn.utils.clip_grad_norm_(mtp_params, 1.0)
                mtp_opt.step()
            opt_steps += 1

            # Arm 3: Online Lookahead slow-weight synchronization (k=10, alpha=0.5, t in [0.20, 0.92])
            if arm_id == 3 and 0.20 <= t_frac <= 0.92:
                if not la_initialized:
                    opt.lookahead_init()
                    la_initialized = True
                    la_counter = 0
                else:
                    la_counter += 1
                    if la_counter >= 10:
                        opt.lookahead_sync(alpha=0.5)
                        la_counter = 0

            # Cooldown SWA accumulation
            if t_frac >= float(args.swa_start) and (opt_steps % max(1, int(args.swa_every)) == 0):
                opt.update_swa()

            # Capture mid-training CPU checkpoint for 2-member ensemble equal-token curve
            if capture_mid_tokens > 0 and (not mid_captured) and tokens_seen >= capture_mid_tokens:
                opt.sync_fp32_to_model()
                mid_ckpt_cpu = _clone_state_dict_cpu_bf16(model)
                mid_captured = True

            # Equal-token milestone probes
            while milestones_pending and tokens_seen >= milestones_pending[0]:
                m_tok = milestones_pending.pop(0)
                t_ev0 = time.perf_counter()
                opt.sync_fp32_to_model()
                ev_seen = eval_premasked_docs(model, [1.0], seen_fast, ctok, T3, device)
                ev_unseen = eval_premasked_docs(model, [1.0], unseen_fast, ctok, T3, device)
                model.train()
                eval_wall_acc += (time.perf_counter() - t_ev0)
                rec = {
                    "milestone_tokens": m_tok,
                    "tokens_seen": tokens_seen,
                    "opt_steps": opt_steps,
                    "train_s": round((time.perf_counter() - t_start) - eval_wall_acc, 2),
                    "seen_bpb": round(ev_seen["bpb"], 6),
                    "unseen_bpb": round(ev_unseen["bpb"], 6),
                    "gap_bpb": round(ev_unseen["bpb"] - ev_seen["bpb"], 6),
                    "unseen_synth": round(ev_unseen["synth_bpb"], 6),
                    "unseen_copy": round(ev_unseen["copy_bpb"], 6),
                }
                milestone_logs.append(rec)
                print(
                    f"[arm{arm_id}:{arm_name}/{member_tag}] @{m_tok/1e6:.0f}M ({rec['train_s']:.1f}s) "
                    f"seen={rec['seen_bpb']:.5f} unseen={rec['unseen_bpb']:.5f} gap={rec['gap_bpb']:+.5f} "
                    f"(synth={rec['unseen_synth']:.5f} copy={rec['unseen_copy']:.5f})",
                    flush=True,
                )
    finally:
        loader_12.stop()
        if loader_3 is not None:
            loader_3.stop()
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    train_wall_final = (time.perf_counter() - t_start) - eval_wall_acc

    # Evaluate Final FP32 vs Cooldown SWA on FULL seen (80), unseen (160), and sel (32)
    opt.sync_fp32_to_model()
    final_sd_cpu = _clone_state_dict_cpu_bf16(model)
    pre_seen = eval_premasked_docs(model, [1.0], eval_packs["seen"], ctok, T3, device)
    pre_unseen = eval_premasked_docs(model, [1.0], eval_packs["unseen"], ctok, T3, device)
    pre_sel = eval_premasked_docs(model, [1.0], eval_packs["sel"], ctok, T3, device)

    has_swa = opt.sync_swa_to_model()
    if has_swa:
        swa_sd_cpu = _clone_state_dict_cpu_bf16(model)
        post_seen = eval_premasked_docs(model, [1.0], eval_packs["seen"], ctok, T3, device)
        post_unseen = eval_premasked_docs(model, [1.0], eval_packs["unseen"], ctok, T3, device)
        post_sel = eval_premasked_docs(model, [1.0], eval_packs["sel"], ctok, T3, device)
    else:
        swa_sd_cpu = final_sd_cpu
        post_seen, post_unseen, post_sel = pre_seen, pre_unseen, pre_sel

    keep_swa = post_sel["bpb"] <= pre_sel["bpb"]
    best_sd_cpu = swa_sd_cpu if keep_swa else final_sd_cpu
    best_seen = post_seen if keep_swa else pre_seen
    best_unseen = post_unseen if keep_swa else pre_unseen
    best_sel = post_sel if keep_swa else pre_sel

    swa_n_final = int(getattr(opt, "swa_n", 0))
    print(
        f"[arm{arm_id}:{arm_name}/{member_tag}] DONE {tokens_seen/1e6:.2f}M toks in {train_wall_final:.1f}s "
        f"(steps={opt_steps}, swa_n={swa_n_final}) | "
        f"pre_unseen={pre_unseen['bpb']:.5f} post_swa_unseen={post_unseen['bpb']:.5f} "
        f"(keep_swa={keep_swa}) | seen={best_seen['bpb']:.5f} unseen={best_unseen['bpb']:.5f} "
        f"gap={best_unseen['bpb']-best_seen['bpb']:+.5f}",
        flush=True,
    )

    # Free GPU state cleanly before returning (especially for Arm 6/7 Member A -> Member B)
    del model, opt, mtp_mod, mtp_opt, ce_ws, mtp_ws
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "m_cfg": m_cfg,
        "tokens_seen": int(tokens_seen),
        "opt_steps": int(opt_steps),
        "train_wall_s": round(train_wall_final, 2),
        "swa_n": swa_n_final,
        "milestones": milestone_logs,
        "pre_seen": pre_seen,
        "pre_unseen": pre_unseen,
        "pre_sel": pre_sel,
        "post_seen": post_seen,
        "post_unseen": post_unseen,
        "post_sel": post_sel,
        "keep_swa": bool(keep_swa),
        "best_seen": best_seen,
        "best_unseen": best_unseen,
        "best_sel": best_sel,
        "best_sd_cpu": best_sd_cpu,
        "mid_ckpt_cpu": mid_ckpt_cpu,
    }


def run_arm(args, arm_id: int, shared_dir: str, device: torch.device):
    """Runs one of the 8 arms (single-model Arms 0..5, or equal-compute 2-member static ensembles Arms 6..7)."""
    spec = ARM_SPECS[arm_id]
    arm_name = spec["name"]
    ctok = M.CopyTikTok.load(os.path.join(shared_dir, "custom_tok.json"))
    toks_arr = np.load(os.path.join(shared_dir, "train_toks.npy"), mmap_mode="r")
    cats_arr = np.load(os.path.join(shared_dir, "train_cats.npy"), mmap_mode="r")
    offs_arr = np.load(os.path.join(shared_dir, "train_offs.npy"))
    bag_a_mask = np.load(os.path.join(shared_dir, "bag_a_mask.npy"))
    bag_b_mask = np.load(os.path.join(shared_dir, "bag_b_mask.npy"))
    with open(os.path.join(shared_dir, "turn_offs.pkl"), "rb") as f:
        turn_offs = pickle.load(f)
    with open(os.path.join(shared_dir, "meta_sub.pkl"), "rb") as f:
        sub_meta = pickle.load(f)
    eval_packs = torch.load(os.path.join(shared_dir, "eval_packs.pt"), map_location="cpu", weights_only=False)

    tot_tok = int(args.target_tokens)
    T3 = int(args.seq_len)

    if arm_id in (0, 1, 2, 3, 4, 5):
        ms = [] if args.smoke else [int(tot_tok * f) for f in (0.20, 0.40, 0.60, 0.80)]
        res = train_single_member(
            args, arm_id, arm_name, "single", int(args.seed),
            ctok, toks_arr, cats_arr, offs_arr, turn_offs, sub_meta,
            doc_keep_mask=None, eval_packs=eval_packs, device=device,
            target_tokens=tot_tok, wall_cap_s=float(args.arm_wall_cap),
            milestone_tokens=ms,
        )
        ckpt_path = os.path.join(shared_dir, f"arm_{arm_id}_ckpt.pt")
        _atomic_save_pt(ckpt_path, {"k": 1, "m_cfg": res["m_cfg"], "sds": [res["best_sd_cpu"]]})
        out_json = {
            "arm_id": arm_id,
            "name": arm_name,
            "k": 1,
            "tokens_seen": res["tokens_seen"],
            "opt_steps": res["opt_steps"],
            "train_wall_s": res["train_wall_s"],
            "keep_swa": res["keep_swa"],
            "milestones": res["milestones"],
            "pre_unseen_bpb": res["pre_unseen"]["bpb"],
            "post_swa_unseen_bpb": res["post_unseen"]["bpb"],
            "seen_bpb": res["best_seen"]["bpb"],
            "unseen_bpb": res["best_unseen"]["bpb"],
            "gap_bpb": res["best_unseen"]["bpb"] - res["best_seen"]["bpb"],
            "unseen_synth_bpb": res["best_unseen"]["synth_bpb"],
            "unseen_copy_bpb": res["best_unseen"]["copy_bpb"],
            "sel_bpb": res["best_sel"]["bpb"],
            "unseen_doc_bits": res["best_unseen"]["doc_bits"],
            "unseen_doc_bytes": res["best_unseen"]["doc_bytes"],
        }
        _atomic_write_json(os.path.join(shared_dir, f"arm_{arm_id}_result.json"), out_json)
        return out_json

    # Arm 6 (Ensemble-2x-Full) or Arm 7 (Ensemble-2x-RepoBagged): exact 50% + 50% equal compute vs Arm 0!
    half_tok = max(1, tot_tok // 2)
    half_wall = float(args.arm_wall_cap) * 0.49
    half_ms = [] if args.smoke else [int(half_tok * 0.50)]
    mask_a = bag_a_mask if arm_id == 7 else None
    mask_b = bag_b_mask if arm_id == 7 else None
    seed_a = int(args.seed)
    seed_b = int(args.seed) + (2000 if arm_id == 7 else 1000)

    res_a = train_single_member(
        args, arm_id, arm_name, "memA", seed_a,
        ctok, toks_arr, cats_arr, offs_arr, turn_offs, sub_meta,
        doc_keep_mask=mask_a, eval_packs=eval_packs, device=device,
        target_tokens=half_tok, wall_cap_s=half_wall,
        milestone_tokens=half_ms, capture_mid_tokens=(0 if args.smoke else int(half_tok * 0.50)),
    )
    res_b = train_single_member(
        args, arm_id, arm_name, "memB", seed_b,
        ctok, toks_arr, cats_arr, offs_arr, turn_offs, sub_meta,
        doc_keep_mask=mask_b, eval_packs=eval_packs, device=device,
        target_tokens=half_tok, wall_cap_s=half_wall,
        milestone_tokens=half_ms, capture_mid_tokens=(0 if args.smoke else int(half_tok * 0.50)),
    )

    m_cfg = res_a["m_cfg"]
    # Evaluate 2-member pure-static ensemble at 50% total budget (if captured) AND 100% total budget!
    ens_milestones = []
    if res_a["mid_ckpt_cpu"] is not None and res_b["mid_ckpt_cpu"] is not None:
        mA_mid = M.MHGAU(m_cfg).to(device)
        mA_mid.load_state_dict(res_a["mid_ckpt_cpu"])
        mB_mid = M.MHGAU(m_cfg).to(device)
        mB_mid.load_state_dict(res_b["mid_ckpt_cpu"])
        seen_fast = eval_packs["seen"][:min(48, len(eval_packs["seen"]))]
        unseen_fast = eval_packs["unseen"][:min(96, len(eval_packs["unseen"]))]
        ev_s_mid = eval_premasked_docs([mA_mid, mB_mid], [0.5, 0.5], seen_fast, ctok, T3, device)
        ev_u_mid = eval_premasked_docs([mA_mid, mB_mid], [0.5, 0.5], unseen_fast, ctok, T3, device)
        ens_milestones.append({
            "milestone_tokens": half_tok,
            "tokens_seen": half_tok,
            "train_s": round(0.5 * (res_a["train_wall_s"] + res_b["train_wall_s"]), 2),
            "seen_bpb": round(ev_s_mid["bpb"], 6),
            "unseen_bpb": round(ev_u_mid["bpb"], 6),
            "gap_bpb": round(ev_u_mid["bpb"] - ev_s_mid["bpb"], 6),
            "unseen_synth": round(ev_u_mid["synth_bpb"], 6),
            "unseen_copy": round(ev_u_mid["copy_bpb"], 6),
        })
        del mA_mid, mB_mid
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    mA = M.MHGAU(m_cfg).to(device)
    mA.load_state_dict(res_a["best_sd_cpu"])
    mB = M.MHGAU(m_cfg).to(device)
    mB.load_state_dict(res_b["best_sd_cpu"])
    ens_seen = eval_premasked_docs([mA, mB], [0.5, 0.5], eval_packs["seen"], ctok, T3, device)
    ens_unseen = eval_premasked_docs([mA, mB], [0.5, 0.5], eval_packs["unseen"], ctok, T3, device)
    ens_sel = eval_premasked_docs([mA, mB], [0.5, 0.5], eval_packs["sel"], ctok, T3, device)
    del mA, mB
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    tot_wall = round(res_a["train_wall_s"] + res_b["train_wall_s"], 2)
    tot_seen_toks = res_a["tokens_seen"] + res_b["tokens_seen"]
    print(
        f"[arm{arm_id}:{arm_name}] 2x ENSEMBLE ({tot_seen_toks/1e6:.2f}M toks, {tot_wall:.1f}s) | "
        f"memA={res_a['best_unseen']['bpb']:.5f} memB={res_b['best_unseen']['bpb']:.5f} -> "
        f"ENS unseen={ens_unseen['bpb']:.5f} seen={ens_seen['bpb']:.5f} "
        f"gap={ens_unseen['bpb']-ens_seen['bpb']:+.5f} "
        f"(synth={ens_unseen['synth_bpb']:.5f} copy={ens_unseen['copy_bpb']:.5f})",
        flush=True,
    )

    ckpt_path = os.path.join(shared_dir, f"arm_{arm_id}_ckpt.pt")
    _atomic_save_pt(ckpt_path, {"k": 2, "m_cfg": m_cfg, "sds": [res_a["best_sd_cpu"], res_b["best_sd_cpu"]]})
    out_json = {
        "arm_id": arm_id,
        "name": arm_name,
        "k": 2,
        "tokens_seen": int(tot_seen_toks),
        "opt_steps": int(res_a["opt_steps"] + res_b["opt_steps"]),
        "train_wall_s": tot_wall,
        "member_a_unseen_bpb": res_a["best_unseen"]["bpb"],
        "member_b_unseen_bpb": res_b["best_unseen"]["bpb"],
        "milestones": ens_milestones,
        "pre_unseen_bpb": 0.5 * (res_a["pre_unseen"]["bpb"] + res_b["pre_unseen"]["bpb"]),
        "post_swa_unseen_bpb": ens_unseen["bpb"],
        "seen_bpb": ens_seen["bpb"],
        "unseen_bpb": ens_unseen["bpb"],
        "gap_bpb": ens_unseen["bpb"] - ens_seen["bpb"],
        "unseen_synth_bpb": ens_unseen["synth_bpb"],
        "unseen_copy_bpb": ens_unseen["copy_bpb"],
        "sel_bpb": ens_sel["bpb"],
        "unseen_doc_bits": ens_unseen["doc_bits"],
        "unseen_doc_bytes": ens_unseen["doc_bytes"],
    }
    _atomic_write_json(os.path.join(shared_dir, f"arm_{arm_id}_result.json"), out_json)
    return out_json


def paired_bootstrap_ci(bits_arm, bits_ctrl, doc_bytes, n_boot: int = 2000, seed: int = 42):
    ba = np.asarray(bits_arm, dtype=np.float64)
    bc = np.asarray(bits_ctrl, dtype=np.float64)
    by = np.asarray(doc_bytes, dtype=np.float64)
    n = len(by)
    if n == 0 or by.sum() <= 0:
        return 0.0, 0.0, 0.0, 0.5
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    denom = by[idx].sum(axis=1)
    deltas = (ba[idx].sum(axis=1) - bc[idx].sum(axis=1)) / np.maximum(denom, 1.0)
    point = float((ba.sum() - bc.sum()) / by.sum())
    lo = float(np.percentile(deltas, 2.5))
    hi = float(np.percentile(deltas, 97.5))
    p_better = float(np.mean(deltas < 0.0))
    return point, lo, hi, p_better


def export_winner(args, shared_dir: str, results_by_id: dict, device: torch.device):
    """Prints full 8-arm summary table with paired bootstrap CIs and exports best arm on sel_res1 to args.out."""
    ctrl = results_by_id.get(0)
    print("\n================ [B][15m] sr-36 8-ARM MEMORIZATION-GAP SUMMARY ================", flush=True)
    header = (
        f"{'Arm':<24} | {'Toks':>6} | {'Time':>6} | {'Seen':>8} | {'Unseen':>8} | {'Gap':>8} | "
        f"{'Synth':>8} | {'Copy':>8} | {'dUnseen [95% CI]':>26} | {'P<0':>5}"
    )
    print(header, flush=True)
    print("-" * len(header), flush=True)

    summary_rows = []
    for aid in sorted(results_by_id.keys()):
        r = results_by_id[aid]
        if ctrl is not None and aid != 0:
            pt, lo, hi, pb = paired_bootstrap_ci(
                r["unseen_doc_bits"], ctrl["unseen_doc_bits"], ctrl["unseen_doc_bytes"]
            )
            ci_str = f"{pt:+.5f} [{lo:+.5f},{hi:+.5f}]"
            pb_str = f"{pb:5.3f}"
        else:
            pt, lo, hi, pb = 0.0, 0.0, 0.0, 0.5
            ci_str = "baseline"
            pb_str = "  -  "
        print(
            f"{aid}:{r['name']:<22} | {r['tokens_seen']/1e6:5.1f}M | {r['train_wall_s']:5.1f}s | "
            f"{r['seen_bpb']:8.5f} | {r['unseen_bpb']:8.5f} | {r['gap_bpb']:+8.5f} | "
            f"{r['unseen_synth_bpb']:8.5f} | {r['unseen_copy_bpb']:8.5f} | {ci_str:>26} | {pb_str}",
            flush=True,
        )
        summary_rows.append({
            "arm_id": aid,
            "name": r["name"],
            "tokens_seen": r["tokens_seen"],
            "train_wall_s": r["train_wall_s"],
            "seen_bpb": r["seen_bpb"],
            "unseen_bpb": r["unseen_bpb"],
            "gap_bpb": r["gap_bpb"],
            "unseen_synth_bpb": r["unseen_synth_bpb"],
            "unseen_copy_bpb": r["unseen_copy_bpb"],
            "sel_bpb": r["sel_bpb"],
            "delta_unseen": pt,
            "ci95_lo": lo,
            "ci95_hi": hi,
            "p_better": pb,
            "milestones": r.get("milestones", []),
        })

    # Choose best arm strictly by disjoint sel_res1 BPB
    best_aid = min(results_by_id.keys(), key=lambda i: results_by_id[i]["sel_bpb"])
    best_r = results_by_id[best_aid]
    print(f"\n[export] Winner on disjoint sel_res1: Arm {best_aid} ({best_r['name']}) sel_bpb={best_r['sel_bpb']:.5f}", flush=True)

    os.makedirs(args.out, exist_ok=True)
    shutil.copy2(os.path.join(shared_dir, "custom_tok.json"), os.path.join(args.out, "custom_tok.json"))
    ck = torch.load(os.path.join(shared_dir, f"arm_{best_aid}_ckpt.pt"), map_location="cpu", weights_only=False)
    m_cfg = ck["m_cfg"]
    sds = ck["sds"]

    cfg_out = {
        "model": m_cfg,
        "winner_arm_id": int(best_aid),
        "winner_arm_name": best_r["name"],
        "summary_rows": summary_rows,
    }
    if len(sds) == 1:
        torch.save(sds[0], os.path.join(args.out, "model.pt"))
    else:
        ens_files = []
        for idx_m, sd in enumerate(sds):
            fn = f"model_{idx_m}.pt"
            torch.save(sd, os.path.join(args.out, fn))
            ens_files.append(fn)
        # Also write model_0 as model.pt fallback
        torch.save(sds[0], os.path.join(args.out, "model.pt"))
        cfg_out["ensemble_ckpts"] = ens_files
        cfg_out["ensemble_weights"] = [1.0 / len(sds)] * len(sds)

    _atomic_write_json(os.path.join(args.out, "config.json"), cfg_out)
    _atomic_write_json(os.path.join(args.out, "arm_summary.json"), {"rows": summary_rows, "winner": best_aid})

    # Quick causality verification on exported model
    loaded = M.load(args.out, device)
    T_chk = min(256, int(m_cfg["seq_len"]))
    V = int(m_cfg["vocab"])
    g = torch.Generator(device=device).manual_seed(777)
    x1 = torch.randint(0, V, (1, T_chk), generator=g, device=device)
    x2 = x1.clone()
    p_cut = T_chk // 2
    x2[0, p_cut:] = (x2[0, p_cut:] + 7) % V
    l1 = loaded.logits(x1)[0, :p_cut]
    l2 = loaded.logits(x2)[0, :p_cut]
    max_diff = float((l1 - l2).abs().max().item())
    print(f"[export] Saved {args.out} (k={len(sds)}) | causality max_diff={max_diff:.3e}", flush=True)
    assert max_diff <= 1e-3, f"Causality check failed: max_diff={max_diff}"


def main():
    t_job0 = time.perf_counter()
    args = parse()
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))

    if torch.cuda.is_available():
        device = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    else:
        device = torch.device("cpu")

    # Deterministic shared directory in /dev/shm (fallback /tmp if /dev/shm small)
    h_out = hashlib.sha1(os.path.abspath(args.out).encode("utf-8")).hexdigest()[:12]
    shm_root = "/dev/shm" if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK) else "/tmp"
    shared_dir = os.path.join(shm_root, f"sr36_exp05_{h_out}")

    if rank == 0:
        if os.path.isdir(shared_dir):
            shutil.rmtree(shared_dir, ignore_errors=True)
        run_shared_prep(args, shared_dir)
    else:
        prep_flag = os.path.join(shared_dir, "prep_done.json")
        t_wait0 = time.perf_counter()
        while not os.path.isfile(prep_flag):
            if time.perf_counter() - t_wait0 > 240.0:
                raise TimeoutError(f"rank {rank} timed out waiting for {prep_flag}")
            time.sleep(0.25)

    # Determine which arm(s) this rank runs
    if args.smoke_arms.strip():
        arm_list = [int(x) for x in args.smoke_arms.split(",") if x.strip()]
        if rank == 0:
            for aid in arm_list:
                run_arm(args, aid, shared_dir, device)
    else:
        if world >= 8:
            if rank < 8:
                run_arm(args, rank, shared_dir, device)
        else:
            # Single-process or <8 ranks fallback: shard 8 arms round-robin
            for aid in range(rank, len(ARM_SPECS), world):
                run_arm(args, aid, shared_dir, device)

    if rank == 0:
        expected_arms = (
            [int(x) for x in args.smoke_arms.split(",") if x.strip()]
            if args.smoke_arms.strip()
            else list(range(len(ARM_SPECS)))
        )
        results_by_id = {}
        while len(results_by_id) < len(expected_arms):
            for aid in expected_arms:
                if aid in results_by_id:
                    continue
                rf = os.path.join(shared_dir, f"arm_{aid}_result.json")
                if os.path.isfile(rf):
                    with open(rf, "r", encoding="utf-8") as f:
                        results_by_id[aid] = json.load(f)
            if len(results_by_id) >= len(expected_arms):
                break
            if time.perf_counter() - t_job0 >= float(args.global_deadline_s):
                print(
                    f"[warn] Global deadline {args.global_deadline_s}s hit with {len(results_by_id)}/{len(expected_arms)} arms finished",
                    flush=True,
                )
                break
            time.sleep(0.5)

        if results_by_id:
            export_winner(args, shared_dir, results_by_id, device)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        shutil.rmtree(shared_dir, ignore_errors=True)
        print(f"[done] Total train.py wall time: {time.perf_counter() - t_job0:.1f}s", flush=True)
    else:
        if torch.cuda.is_available():
            torch.cuda.synchronize()


if __name__ == "__main__":
    main()
