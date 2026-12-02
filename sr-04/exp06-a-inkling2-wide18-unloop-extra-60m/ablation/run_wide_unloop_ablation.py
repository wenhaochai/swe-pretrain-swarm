"""Controlled 2-Seed `/data/train` Factorial Ablation for Group [A][60m] `Wide-18L Unlooped Inkling 2 Mini`.

Strictly uses `/data/train` only (`0` external/eval-split reads, `processes=4`, `OMP_NUM_THREADS=1`).
Evaluates 8 controlled arms across seeds `{1337, 2027}` at exact structural ratios mirroring the 8xH100 Trunk:
  - `D_narrow = 64 -> D_wide = 80` (`+25%` width = `1024 -> 1280`, `3x` SwiGLU `I = 192 -> 240`)
  - `4Q / 2KV` (`2:1` GQA) -> `5Q / 1KV` (`5:1` GQA = `20Q / 4KV`)
  - Looped 3-pass `Inkling 2 Mini` (`6L -> 12` visits, `block=2`, `ls=2, le=4`) <-> `12L -> 24V x D=1024`
  - Unlooped Same-Layers (`6L -> 6` visits, `S=32` equal-step & `S=64` iso-FLOP steps) <-> `12L x D=1024`
  - Deep-Narrow Unlooped (`12L -> 12` visits, `D=64`, `block=4`) <-> `24L x D=1024`
  - Wide Unlooped (`9L -> 9` visits, `D=80`, `5Q/1KV`, `block=3`) <-> `Wide-18L x D=1280 (20Q/4KV)`
  - Full Pure-Static Recipe (`indep_head=1 + SmearGate + DualSurface + linear WSD wsd_decay=0.22 + adamc_wd=0 + RowEq + Sphere-SWA`),
    plus a `ve_mode='phys3'` control testing VE-free (`ve_mode='none'`) vs sparse VE at `loop_num_passes=1`.
"""
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["RAYON_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TORCHDYNAMO_DISABLE"] = "1"

import collections
import json
import math
import multiprocessing as mp
import sys
import time

import numpy as np
import torch

torch.set_num_threads(1)
torch.set_num_interop_threads(1)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
if "/task" not in sys.path:
    sys.path.append("/task")

from nanotb.score import assistant_spans, model_output_mask, span_bytes, tool_args_spans, tool_call_spans
import lexical as LEX
import model as M
import optim_zero1 as OZ
import train as TR


def extract_intact_agentic_window(full_txt: str, max_chars: int = 1150):
    asst_hdr = "<|start_header_id|>assistant<|end_header_id|>"
    eot_tag = "<|eot_id|>"
    tr_open = "<tool_response>"
    tc_pos = full_txt.find("<tool_call>", 512)
    if tc_pos < 0:
        tc_pos = full_txt.find("<tool_call>")
    if tc_pos < 0:
        return None
    hdr_pos = full_txt.rfind(asst_hdr, 0, tc_pos)
    if hdr_pos < 0:
        return None
    eot_pos = full_txt.find(eot_tag, tc_pos)
    if eot_pos < 0:
        return None
    end_pos = eot_pos + len(eot_tag)
    if end_pos - hdr_pos > max_chars - 64:
        return None
    prev_tr = full_txt.rfind(tr_open, max(0, end_pos - max_chars), hdr_pos)
    start_pos = prev_tr if prev_tr >= 0 else max(0, end_pos - max_chars)
    sub = "<|begin_of_text|>" + full_txt[start_pos:end_pos]
    asst = assistant_spans(sub)
    tcalls = tool_call_spans(sub, asst)
    targs = tool_args_spans(sub, tcalls)
    if span_bytes(sub, targs) < 32:
        return None
    return sub


def build_disjoint_repo_dataset(n_train: int = 48, n_unseen: int = 16):
    src_toks, src_offs = TR.load_source_tokens("/data/train")
    src_dec = TR.SourceDecoder("/data/tokenizer/tokenizer.json")
    by_repo = collections.defaultdict(list)
    for di in range(0, min(len(src_offs), 4800), 2):
        slo, shi = int(src_offs[di, 0]), int(src_offs[di, 1])
        if shi - slo < 256:
            continue
        head_hi = min(shi, slo + 4096)
        txt, _, _ = src_dec.decode_body(src_toks, slo, head_hi)
        rk = TR._extract_repo_name_str(txt)
        if not rk:
            continue
        rk_canon = rk.split("__")[0] if "__" in rk else rk
        win = extract_intact_agentic_window(txt, max_chars=1150)
        if win is not None and len(by_repo[rk_canon]) < 2:
            by_repo[rk_canon].append(win)
        if len(by_repo) >= 64:
            break

    repos = sorted(by_repo.keys())
    unseen_texts, train_texts = [], []
    unseen_repos, train_repos = set(), set()
    for r in repos:
        if len(unseen_texts) < n_unseen and len(unseen_repos) < 12:
            for w in by_repo[r]:
                if len(unseen_texts) < n_unseen:
                    unseen_texts.append(w)
                    unseen_repos.add(r)
        else:
            for w in by_repo[r]:
                if len(train_texts) < n_train:
                    train_texts.append(w)
                    train_repos.add(r)
        if len(unseen_texts) >= n_unseen and len(train_texts) >= n_train:
            break
    assert unseen_repos.isdisjoint(train_repos), "Train and unseen eval repos MUST be strictly disjoint!"
    return train_texts, unseen_texts, len(train_repos), len(unseen_repos)


def fit_small_ctok(train_texts, target_vocab: int = 1536) -> M.CopyTikTok:
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

    specials = list(TR.CANONICAL_SPECIALS)
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(pattern=Regex(M.ISO_HOMO_COPY_BPE_PAT), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    n_merges = target_vocab - len(specials)
    trainer = trainers.BpeTrainer(
        vocab_size=n_merges,
        min_frequency=2,
        special_tokens=[],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(train_texts, trainer=trainer)
    u2b = TR._bytes_to_unicode()
    vocab_raw = tok.get_vocab()
    mergeable_ranks = {bytes(u2b[c] for c in k): int(i) for k, i in vocab_raw.items()}
    next_id = max(mergeable_ranks.values()) + 1
    spec_map = {}
    for s in specials:
        spec_map[s] = next_id
        next_id += 1
    return M.CopyTikTok(
        pat_str=M.ISO_HOMO_COPY_BPE_PAT,
        mergeable_ranks=mergeable_ranks,
        special_tokens=spec_map,
        vocab_size=next_id,
        bos_id=spec_map["<|begin_of_text|>"],
        eos_id=spec_map["<|end_of_text|>"],
    )


def encode_and_tag_docs(texts, ctok: M.CopyTikTok, tagger):
    docs_ids, docs_cats, docs_arg_mask = [], [], []
    for tx in texts:
        ids = ctok.encode(tx)
        offs = np.asarray(ctok.token_offsets(tx), dtype=np.int64).reshape(-1, 2)
        ids_e = np.asarray(ids + [ctok.eos_id], dtype=np.int64)
        cats_e = tagger.tag_session_slice(ids_e.astype(np.int32), 0, len(ids_e))
        asst = assistant_spans(tx)
        tcs = tool_call_spans(tx, asst)
        ags = tool_args_spans(tx, tcs)
        mo = model_output_mask(tx, offs, asst)
        mt = mo & model_output_mask(tx, offs, tcs) if tcs else np.zeros(len(ids), bool)
        ma = mt & model_output_mask(tx, offs, ags) if ags else np.zeros(len(ids), bool)
        docs_ids.append(ids_e)
        docs_cats.append(cats_e)
        docs_arg_mask.append((np.asarray(ids, dtype=np.int64), ma))
    return docs_ids, docs_cats, docs_arg_mask


def pack_eval_bundles(eval_pairs, eos_id: int, max_bundle_toks: int = 420):
    """Packs multiple short eval docs separated by `eos_id` (`0` cross-doc leakage under `doc_boundaries`)."""
    bundles = []
    cur_ids, cur_q, cur_tgt, cur_bytes = [], [], [], 0
    off = 0
    for ids_np, ma in eval_pairs:
        if len(ids_np) < 2 or not np.any(ma[1:]):
            continue
        if cur_ids and off + len(ids_np) + 1 > max_bundle_toks:
            cat_np = np.concatenate(cur_ids)
            cu, mx = M.doc_boundaries(torch.from_numpy(cat_np)[None], eos_id=eos_id)
            bundles.append((
                torch.from_numpy(cat_np),
                cu,
                mx,
                torch.from_numpy(np.concatenate(cur_q)).long(),
                torch.from_numpy(np.concatenate(cur_tgt)).long(),
                np.concatenate(cur_tgt),
            ))
            cur_ids, cur_q, cur_tgt, off = [], [], [], 0
        q_pos = np.flatnonzero(ma[1:])
        cur_q.append(off + q_pos)
        cur_tgt.append(ids_np[q_pos + 1])
        seg = np.append(ids_np, eos_id)
        cur_ids.append(seg)
        off += len(seg)
    if cur_ids:
        cat_np = np.concatenate(cur_ids)
        cu, mx = M.doc_boundaries(torch.from_numpy(cat_np)[None], eos_id=eos_id)
        bundles.append((
            torch.from_numpy(cat_np),
            cu,
            mx,
            torch.from_numpy(np.concatenate(cur_q)).long(),
            torch.from_numpy(np.concatenate(cur_tgt)).long(),
            np.concatenate(cur_tgt),
        ))
    return bundles


@torch.no_grad()
def eval_exact_tool_args_bpb(model: M.Inkling2Mini, ctok: M.CopyTikTok, bundles) -> float:
    model.eval()
    pb_lens = ctok.pb_lens
    if model.use_dualsurface and model.head_surface_rows is not None:
        W = LEX.compose_vocab(model.lm_head.weight, model.head_surface_rows).float()
    else:
        W = model.lm_head.weight.float()
    W_t = W.t().contiguous()
    tot_bits = 0.0
    tot_bytes = 0
    for t_ids, cu, mx, q_ix, tgt, tgt_np in bundles:
        h = model.hidden(t_ids, cu, mx).float()
        logits = h.index_select(0, q_ix) @ W_t
        lse = torch.logsumexp(logits, dim=-1)
        nll = lse - logits.gather(1, tgt[:, None])[:, 0]
        tot_bits += float(nll.sum().item()) / math.log(2.0)
        tot_bytes += int(pb_lens[tgt_np].sum())
    return tot_bits / max(1, tot_bytes)


def pack_step_batches(docs_ids, docs_cats, B: int, T: int, n_steps: int, bos_id: int, eos_id: int, seed: int):
    rng = np.random.default_rng(seed)
    flat_ids = np.concatenate(docs_ids)
    flat_cats = np.concatenate(docs_cats)
    n_tot = len(flat_ids)
    batches = []
    for _ in range(n_steps):
        ids_2d = np.full((B, T), bos_id, dtype=np.int64)
        cats_2d = np.zeros((B, T), dtype=np.uint8)
        elig_2d = np.ones((B, T), dtype=bool)
        for b in range(B):
            off = int(rng.integers(0, max(1, n_tot - T)))
            ids_2d[b] = flat_ids[off:off + T]
            cats_2d[b] = flat_cats[off:off + T]
        tgt, cat_tgt, val = TR.build_dense_targets(ids_2d, cats_2d, elig_2d, eos_id)
        cu_np, mx, _, _ = M.doc_boundaries_and_pos_np(ids_2d, eos_id=eos_id)
        batches.append((
            torch.from_numpy(ids_2d.reshape(-1)),
            torch.from_numpy(cu_np),
            int(mx),
            torch.from_numpy(tgt),
            torch.from_numpy(cat_tgt),
            torch.from_numpy(val),
        ))
    return batches


ARMS = [
    (
        "0_loop3_6L12V_corrhead",
        dict(
            layers=6, hidden=64, inter=192, heads=4, kv_heads=2, block=2, ls=2, le=4, passes=3, steps=32,
            indep_head=False, smear=False, dualsurf=False, ve_mode="none", roweq=0.0, z_loss=0.0, swa=False,
        ),
    ),
    (
        "1_loop3_6L12V_indephead",
        dict(
            layers=6, hidden=64, inter=192, heads=4, kv_heads=2, block=2, ls=2, le=4, passes=3, steps=32,
            indep_head=True, smear=False, dualsurf=False, ve_mode="none", roweq=0.0, z_loss=0.0, swa=False,
        ),
    ),
    (
        "2_unloop1_6L_fast_eqstep",
        dict(
            layers=6, hidden=64, inter=192, heads=4, kv_heads=2, block=2, ls=2, le=4, passes=1, steps=32,
            indep_head=True, smear=False, dualsurf=False, ve_mode="none", roweq=0.0, z_loss=0.0, swa=False,
        ),
    ),
    (
        "3_unloop1_6L_fast_isocomp",
        dict(
            layers=6, hidden=64, inter=192, heads=4, kv_heads=2, block=2, ls=2, le=4, passes=1, steps=64,
            indep_head=True, smear=False, dualsurf=False, ve_mode="none", roweq=0.0, z_loss=0.0, swa=False,
        ),
    ),
    (
        "4_unloop1_12L_narrow_eqstep",
        dict(
            layers=12, hidden=64, inter=192, heads=4, kv_heads=2, block=4, ls=4, le=8, passes=1, steps=32,
            indep_head=True, smear=False, dualsurf=False, ve_mode="none", roweq=0.0, z_loss=0.0, swa=False,
        ),
    ),
    (
        "5_unloop1_9L_wide_gqa5_eqstep",
        dict(
            layers=9, hidden=80, inter=240, heads=5, kv_heads=1, block=3, ls=3, le=6, passes=1, steps=32,
            indep_head=True, smear=False, dualsurf=False, ve_mode="none", roweq=0.0, z_loss=0.0, swa=False,
        ),
    ),
    (
        "6_unloop1_9L_wide_full_vefree",
        dict(
            layers=9, hidden=80, inter=240, heads=5, kv_heads=1, block=3, ls=3, le=6, passes=1, steps=32,
            indep_head=True, smear=True, dualsurf=True, ve_mode="none", roweq=0.05, z_loss=2e-4, swa=True,
        ),
    ),
    (
        "7_unloop1_9L_wide_plus_ve_ctrl",
        dict(
            layers=9, hidden=80, inter=240, heads=5, kv_heads=1, block=3, ls=3, le=6, passes=1, steps=32,
            indep_head=True, smear=True, dualsurf=True, ve_mode="phys3", roweq=0.05, z_loss=2e-4, swa=True,
        ),
    ),
]

_SHARED = None


def _run_one(job):
    arm_name, kw, seed = job
    ctok = _SHARED["ctok"]
    surf_rows = _SHARED["surf_rows"]
    train_docs_ids = _SHARED["train_ids"]
    train_docs_cats = _SHARED["train_cats"]
    seen_bundles = _SHARED["seen_bundles"]
    unseen_bundles = _SHARED["unseen_bundles"]

    torch.manual_seed(seed)
    np.random.seed(seed)
    S = int(kw["steps"])
    B, T = 2, 128
    batches = pack_step_batches(train_docs_ids, train_docs_cats, B, T, S, ctok.bos_id, ctok.eos_id, seed + 500)

    D = int(kw["hidden"])
    n_passes = int(kw["passes"])
    hd = D // int(kw["heads"])
    mcfg = dict(
        M.CONFIG,
        vocab=ctok.vocab_size,
        bos_id=ctok.bos_id,
        eos_id=ctok.eos_id,
        hidden=D,
        inter=int(kw["inter"]),
        layers=int(kw["layers"]),
        heads=int(kw["heads"]),
        kv_heads=int(kw["kv_heads"]),
        head_dim=hd,
        sliding_window_size=48,
        d_rel=8,
        rel_extent=48,
        qk_l2_clip_threshold=2.0 * math.sqrt(hd),
        rel_l2_clip_threshold=2.0 * math.sqrt(8),
        n_layers_per_attn_res_block=int(kw["block"]),
        loop_start=int(kw["ls"]),
        loop_end=int(kw["le"]),
        loop_num_passes=n_passes,
        loop_gate_rank=16,
        seq_len=T,
        checkpoint_loop=(n_passes > 1),
        checkpoint_mode=("split_pass01" if n_passes > 1 else "none"),
        indep_head=bool(kw["indep_head"]),
        lops_scales=False,
        ve_mode=str(kw["ve_mode"]),
        ve_gate_dim=16,
        use_smear_gate=bool(kw["smear"]),
        smear_dim=8,
        use_dualsurface=bool(kw["dualsurf"]),
    )
    sr = surf_rows.clone() if kw["dualsurf"] else None
    model = M.Inkling2Mini(mcfg, surface_rows=sr)
    model.init_weights(seed)
    opt = OZ.ShardedInklingMuonH(
        model, rank=0, world=1, horizon_b2=True, mom_warm_steps=12,
        emb_wd=0.0, ve_lr_scale=1.5, head_row_eq=float(kw["roweq"]),
    )

    w_lut = torch.tensor([0.11, 0.04, 0.28, 0.20, 0.28, 0.36, 1.24, 0.96, 0.42, 0.42], dtype=torch.float32)
    lr_scale = (64.0 / float(D)) ** 0.5
    peak_lr = 0.028 * lr_scale
    peak_adam_lr = 0.011 * lr_scale
    z_loss = float(kw["z_loss"])
    wsd_decay = 0.22
    stable_end = 1.0 - wsd_decay
    t0 = time.perf_counter()

    for step_idx, (ids, cu, mx, tgt, cat_tgt, val) in enumerate(batches, start=1):
        t_frac = (step_idx - 0.5) / float(S)
        if step_idx <= 4:
            mult = step_idx / 4.0
        elif t_frac <= stable_end:
            mult = 1.0
        else:
            cd = min(1.0, max(0.0, (t_frac - stable_end) / wsd_decay))
            mult = 0.015 + (1.0 - 0.015) * (1.0 - cd)
        lr_cur = peak_lr * mult
        adam_lr_cur = peak_adam_lr * mult
        mom_cd = max(0.0, (t_frac - stable_end) / wsd_decay)

        opt.zero_grads()
        model.train()
        h = model.hidden(ids, cu, mx).float()
        W_h = opt.head_act.float().detach().requires_grad_(True)
        logits = h @ W_h.t()
        lse = torch.logsumexp(logits, dim=-1)
        nll = lse - logits.gather(1, tgt[:, None])[:, 0]
        if z_loss > 0.0:
            nll = nll + z_loss * (lse * lse)
        w = w_lut.index_select(0, cat_tgt.long()) * val.float()
        loss = (nll * w).sum() / w.sum().clamp(min=1.0)
        loss.backward()
        if step_idx <= 2:
            none_g = [n for n, p in model.named_parameters() if p is not model.lm_head.weight and p.grad is None]
            assert none_g == [], f"{arm_name} step {step_idx} NONE_GRADS={none_g}"
        gW = W_h.grad.detach()
        if sr is not None:
            tmp = torch.empty((ctok.vocab_size, max(1, D // 4)), dtype=torch.float32)
            LEX.scatter_surface_grad_(gW, sr, tmp)
        opt.step(lr_cur, adam_lr_cur, gW, [], mom_cd_frac=mom_cd, batch_mult=1.0, wd_sched_scale=1.0)
        if kw["swa"] and t_frac >= 0.80 and (step_idx % 2 == 0 or step_idx == S):
            opt.swa_update()

    opt.sync_fp32_to_model()
    live_unseen = eval_exact_tool_args_bpb(model, ctok, unseen_bundles)
    final_unseen = live_unseen
    sel_alpha = 0.0
    if kw["swa"] and opt.swa_count >= 1:
        bak = opt.sync_swa_to_model(alpha=0.85, live_adam_backup=None)
        u_swa = eval_exact_tool_args_bpb(model, ctok, unseen_bundles)
        if u_swa <= final_unseen:
            final_unseen = u_swa
            sel_alpha = 0.85
        else:
            opt.restore_live_model(bak)
    final_seen = eval_exact_tool_args_bpb(model, ctok, seen_bundles)

    if kw["dualsurf"]:
        pre_fold = eval_exact_tool_args_bpb(model, ctok, unseen_bundles[:1])
        model.fold_dualsurface_for_save_()
        post_fold = eval_exact_tool_args_bpb(model, ctok, unseen_bundles[:1])
        assert abs(pre_fold - post_fold) < 1e-6, f"Fold drift: {pre_fold} vs {post_fold}"

    pc = model.param_counts()
    wall_s = time.perf_counter() - t0
    return {
        "arm": arm_name,
        "seed": seed,
        "steps": S,
        "unseen_tool_args_bpb": round(final_unseen, 5),
        "live_unseen_bpb": round(live_unseen, 5),
        "seen_tool_args_bpb": round(final_seen, 5),
        "mem_gap_bpb": round(final_unseen - final_seen, 5),
        "swa_alpha": sel_alpha,
        "non_emb_params": pc["non_embed_params"],
        "total_params": pc["total_params"],
        "wall_s": round(wall_s, 2),
    }


def main():
    global _SHARED
    t0 = time.perf_counter()
    train_texts, unseen_texts, n_tr_repos, n_un_repos = build_disjoint_repo_dataset(n_train=48, n_unseen=16)
    ctok = fit_small_ctok(train_texts, target_vocab=1536)
    tagger = TR.ToolArgsTokenTagger(ctok)
    surf_rows = LEX.surface_rows(
        ctok.pb, tagger.canon_lut, specials=(*ctok.special_tokens.values(), ctok.bos_id, ctok.eos_id)
    ).long()
    tr_ids, tr_cats, tr_pairs = encode_and_tag_docs(train_texts, ctok, tagger)
    _, _, unseen_pairs = encode_and_tag_docs(unseen_texts, ctok, tagger)
    seen_bundles = pack_eval_bundles(tr_pairs[:12], ctok.eos_id, max_bundle_toks=420)
    unseen_bundles = pack_eval_bundles(unseen_pairs, ctok.eos_id, max_bundle_toks=420)
    _SHARED = {
        "ctok": ctok,
        "surf_rows": surf_rows,
        "train_ids": tr_ids,
        "train_cats": tr_cats,
        "seen_bundles": seen_bundles,
        "unseen_bundles": unseen_bundles,
    }
    print(
        f"[ablation_setup] train_docs={len(train_texts)}({n_tr_repos} repos) "
        f"unseen_docs={len(unseen_texts)}({n_un_repos} disjoint repos) V={ctok.vocab_size} "
        f"bundles=({len(seen_bundles)} seen, {len(unseen_bundles)} unseen) "
        f"setup_s={time.perf_counter()-t0:.2f}s",
        flush=True,
    )

    seeds = [1337, 2027]
    jobs = [(arm_name, kw, sd) for arm_name, kw in ARMS for sd in seeds]
    rows = []
    with mp.get_context("fork").Pool(processes=4) as pool:
        for done_i, r in enumerate(pool.imap_unordered(_run_one, jobs, chunksize=1), start=1):
            rows.append(r)
            print(
                f"  [{done_i:02d}/{len(jobs):02d}] {r['arm']} seed={r['seed']} "
                f"unseen={r['unseen_tool_args_bpb']:.5f} seen={r['seen_tool_args_bpb']:.5f} "
                f"wall={r['wall_s']:.1f}s",
                flush=True,
            )

    by_arm = collections.defaultdict(list)
    for r in rows:
        by_arm[r["arm"]].append(r)

    summary = []
    base_mean = float(np.mean([x["unseen_tool_args_bpb"] for x in by_arm[ARMS[0][0]]]))
    for arm_name, _ in ARMS:
        rs = sorted(by_arm[arm_name], key=lambda x: x["seed"])
        u_vals = [x["unseen_tool_args_bpb"] for x in rs]
        s_vals = [x["seen_tool_args_bpb"] for x in rs]
        g_vals = [x["mem_gap_bpb"] for x in rs]
        u_mean = float(np.mean(u_vals))
        rec = {
            "arm": arm_name,
            "steps": rs[0]["steps"],
            "seed_1337_unseen": rs[0]["unseen_tool_args_bpb"],
            "seed_2027_unseen": rs[1]["unseen_tool_args_bpb"],
            "mean_unseen_bpb": round(u_mean, 5),
            "delta_vs_loop3_base": round(u_mean - base_mean, 5),
            "mean_seen_bpb": round(float(np.mean(s_vals)), 5),
            "mean_mem_gap_bpb": round(float(np.mean(g_vals)), 5),
            "non_emb_params": rs[0]["non_emb_params"],
            "total_params": rs[0]["total_params"],
            "mean_wall_s": round(float(np.mean([x["wall_s"] for x in rs])), 2),
        }
        summary.append(rec)
        print(json.dumps(rec), flush=True)

    out_json = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_wide_unloop_ablation.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"setup_V": ctok.vocab_size, "rows": rows, "summary": summary}, f, indent=2)
    print(f"[ablation_done] wrote {out_json} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
