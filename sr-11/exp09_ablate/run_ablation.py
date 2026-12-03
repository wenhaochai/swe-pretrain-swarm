"""Paired Multi-Seed `/data/train`-Only CPU Ablation for `sr-11/exp09` (`Inkling 2 Mini`).

Strict Compliance:
  - Reads ONLY `/data/train` (`0` accesses to `/data/dev`).
  - Splits `/data/train` trajectories strictly by canonical `repo_key` into a seen-repo training pool
    and two disjoint unseen-repo holdout panels (`Panel_A`, `Panel_B`), scoring exact `<tool_args>` BPB
    (`cats in {6, 7}`, `sum_nll / (sum_bytes * ln 2)`).
"""

from __future__ import annotations

import json
import math
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/workspace/exp09")
import bulk_rotate as BR
import dsir_extra as DSIR
import lexical as LEX
import model as M
import optim_zero1 as OZ
import train as TR


def make_batched_cpu_attn(T_win: int):
    orig_ref = M.inkling_attn_ref

    def fast_ref(q, k, v, rel_states, rel_proj_w, sinks, cu_seqlens, is_sliding, window, rel_ext):
        N, H, hd = q.shape
        if N == 0 or (N % T_win != 0):
            return orig_ref(q, k, v, rel_states, rel_proj_w, sinks, cu_seqlens, is_sliding, window, rel_ext)
        B = N // T_win
        KV = k.shape[1]
        rep = H // KV
        scale = hd ** -0.5
        rl_all = F.linear(rel_states.float(), rel_proj_w.float()).view(B, T_win, H, rel_ext).permute(0, 2, 1, 3)
        idx = torch.arange(N, device=q.device, dtype=torch.int32)
        seg = torch.searchsorted(cu_seqlens[1:], idx, right=True)
        doc_id = seg.view(B, T_win)
        t_ix = torch.arange(T_win, device=q.device, dtype=torch.int64)
        dist = t_ix[:, None] - t_ix[None, :]
        g_ix = dist.clamp(0, rel_ext - 1).view(1, 1, T_win, T_win).expand(B, H, T_win, T_win)
        pos_bias = rl_all.gather(-1, g_ix).masked_fill((dist < 0) | (dist >= rel_ext), 0.0)
        qb = q.float().view(B, T_win, H, hd).permute(0, 2, 1, 3)
        kb = k.float().repeat_interleave(rep, dim=1).view(B, T_win, H, hd).permute(0, 2, 3, 1)
        vb = v.float().repeat_interleave(rep, dim=1).view(B, T_win, H, hd).permute(0, 2, 1, 3)
        scores = torch.matmul(qb, kb) * scale + pos_bias
        inv = (dist < 0).unsqueeze(0) | (doc_id[:, :, None] != doc_id[:, None, :])
        if is_sliding:
            inv = inv | (dist >= window).unsqueeze(0)
        scores = scores.masked_fill(inv.unsqueeze(1), float("-inf"))
        sc = sinks.float().view(B, T_win, H).permute(0, 2, 1).unsqueeze(-1)
        probs = F.softmax(torch.cat([scores, sc], dim=-1), dim=-1)[..., :-1]
        return torch.matmul(probs, vb).permute(0, 2, 1, 3).reshape(N, H, hd).to(q.dtype)

    return fast_ref


def fast_holo_cpu(x: torch.Tensor, doc_start: torch.Tensor, doc_end: torch.Tensor, cu_seqlens: torch.Tensor) -> torch.Tensor:
    """Exact O(N * T_win) Toeplitz matrix-multiply CPU equivalent of `holo_ema_bank` (`0` Python token loops)."""
    N, D = x.shape
    if N == 0:
        return x.new_empty((0, 4 * D))
    gammas = (0.85, 0.95, 0.99, 0.997)
    idx = torch.arange(N, device=x.device, dtype=torch.int64)
    ds = doc_start.to(torch.int64)
    # Build causal within-doc lag matrix on chunks (T_win <= 256 in ablation)
    cu_l = cu_seqlens.tolist()
    outs = []
    xf = x.float()
    for a, b in zip(cu_l[:-1], cu_l[1:]):
        L = b - a
        if L <= 0:
            continue
        seg_x = xf[a:b]  # [L, D]
        if L == 1:
            outs.append(torch.zeros((1, 4 * D), dtype=torch.float32, device=x.device))
            continue
        t = torch.arange(L, device=x.device, dtype=torch.float32)
        lag = t[:, None] - t[None, :] - 1.0  # strictly causal: token i summarizes 0..i-1
        causal = lag >= 0.0
        lag_c = lag.clamp_min(0.0)
        banks = []
        for g in gammas:
            w = ((1.0 - g) * torch.pow(torch.tensor(g, dtype=torch.float32, device=x.device), lag_c)).masked_fill(~causal, 0.0)
            banks.append(w @ seg_x)
        outs.append(torch.cat(banks, dim=-1))
    return torch.cat(outs, dim=0).to(x.dtype)


def build_train_only_dataset(train_dir: str = "/data/train", target_vocab: int = 2048, max_docs: int = 320, slice_toks: int = 1200):
    t0 = time.perf_counter()
    src_toks, src_offs = TR.load_source_tokens(train_dir)
    tok_path = M.resolve_tokenizer_path(
        "/data/tokenizer/tokenizer.json",
        "/task/tokenizer/tokenizer.json",
    )
    src_dec = TR.SourceDecoder(tok_path)

    rng = np.random.default_rng(20261203)
    cand_indices = rng.choice(len(src_offs), size=min(len(src_offs), max_docs * 4), replace=False)

    docs_raw = []
    sub_offs_list = []
    repo_to_docs = {}
    for s_idx in cand_indices:
        lo = int(src_offs[s_idx, 0])
        hi = int(src_offs[s_idx, 1])
        if hi - lo < 450:
            continue
        # Take a tail/mid slice rich in assistant tool_calls while preserving clean Llama-3 turn boundaries
        if hi - lo <= slice_toks:
            txt, _, _ = src_dec.decode_body(src_toks, lo, hi)
            sub_lo, sub_hi = lo, hi
        else:
            head_txt, _, _ = src_dec.decode_body(src_toks, lo, min(hi, lo + 512))
            eot_p = head_txt.find("<|eot_id|>")
            if eot_p >= 0:
                head_txt = head_txt[: eot_p + len("<|eot_id|>")]
            tail_lo = max(lo + 512, hi - (slice_toks - 256))
            tail_txt, _, _ = src_dec.decode_body(src_toks, tail_lo, hi)
            sh_p = tail_txt.find("<|start_header_id|>")
            if sh_p >= 0:
                tail_txt = tail_txt[sh_p:]
            txt = head_txt + tail_txt
            sub_lo, sub_hi = tail_lo, hi
        if "<tool_call>" not in txt or '"arguments"' not in txt:
            continue
        rk = TR._extract_repo_name_str(txt) or f"anon_{len(docs_raw) // 3}"
        d_id = len(docs_raw)
        docs_raw.append((txt, rk))
        sub_offs_list.append((sub_lo, sub_hi))
        repo_to_docs.setdefault(rk, []).append(d_id)
        if len(docs_raw) >= max_docs:
            break

    # Partition repositories strictly without overlap: unseen Panel A, unseen Panel B, seen Train pool
    repos_sorted = sorted(repo_to_docs.keys(), key=lambda r: (len(repo_to_docs[r]), r))
    panel_a_docs, panel_b_docs, train_docs = [], [], []
    for i, rk in enumerate(repos_sorted):
        d_list = repo_to_docs[rk]
        if i % 5 == 0 and len(panel_a_docs) < 28:
            panel_a_docs.extend(d_list)
        elif i % 5 == 1 and len(panel_b_docs) < 28:
            panel_b_docs.extend(d_list)
        else:
            train_docs.extend(d_list)

    # Fit compact BPE strictly on seen `train_docs` ONLY (zero leakage from Panel A / Panel B!)
    sub_offs = np.asarray(sub_offs_list, dtype=np.int64)
    excl_sub = set(range(len(docs_raw))) - set(train_docs)
    ctok = TR.fit_copy_tokenizer(
        src_toks,
        sub_offs,
        src_dec,
        target_vocab=target_vocab,
        fit_docs=len(train_docs),
        seed=42,
        exclude_src_set=excl_sub,
        slice_toks=slice_toks,
        max_mb=6.0,
        sys_macro_enable=True,
    )
    tagger = TR.ToolArgsTokenTagger(ctok)
    from bpe_buffer import worker_encoder
    enc = worker_encoder(ctok)

    tok_chunks = []
    cat_chunks = []
    offs_list = []
    sess_hashes = []
    cur = 0
    for d_i, (txt, rk) in enumerate(docs_raw):
        body = txt
        if body.startswith("<|begin_of_text|>"):
            body = body[len("<|begin_of_text|>"):]
        if body.endswith("<|end_of_text|>"):
            body = body[:-len("<|end_of_text|>")]
        b_ids = enc(body)
        ids_no_eos = np.empty(len(b_ids) + 1, dtype=np.uint16)
        ids_no_eos[0] = ctok.bos_id
        if len(b_ids) > 0:
            ids_no_eos[1:] = np.asarray(b_ids, dtype=np.uint16)
        cats_no_eos = tagger.tag_session_slice(ids_no_eos, 0, len(ids_no_eos))
        full_ids = np.empty(len(ids_no_eos) + 1, dtype=np.uint16)
        full_ids[:-1] = ids_no_eos
        full_ids[-1] = ctok.eos_id
        full_cats = np.zeros(len(full_ids), dtype=np.uint8)
        full_cats[:-1] = cats_no_eos
        tok_chunks.append(full_ids)
        cat_chunks.append(full_cats)
        offs_list.append((cur, cur + len(full_ids)))
        sess_hashes.append((d_i * 2654435761 + 12345) & 0x7FFFFFFF)
        cur += len(full_ids)

    toks = np.concatenate(tok_chunks)
    cats = np.concatenate(cat_chunks)
    offs = np.asarray(offs_list, dtype=np.int64)
    sh = np.asarray(sess_hashes, dtype=np.int64)
    pb_lens = np.asarray([len(b) for b in ctok.pb], dtype=np.int32)

    surf_rows = LEX.surface_rows(
        ctok.pb,
        tagger.canon_lut,
        specials=(*ctok.special_tokens.values(), *ctok.system_bodies.values(), ctok.bos_id, ctok.eos_id),
    ).to(dtype=torch.long)
    excl_set = set(range(len(offs))) - set(train_docs)
    hp_f32, _ = DSIR.compute_args_marginal_prior(
        toks, cats, offs, excl_set, ctok.vocab_size,
        rank=0, world=1, device=torch.device("cpu"), use_ddp=False,
        mass_per_tok=8.0, uniform_eps=0.0,
    )

    dt = time.perf_counter() - t0
    arg_frac = float(((cats == 6) | (cats == 7)).mean())
    print(
        f"[dataset] built in {dt:.2f}s | vocab={ctok.vocab_size} docs={len(offs)} "
        f"(train={len(train_docs)}, panelA={len(panel_a_docs)}, panelB={len(panel_b_docs)}) "
        f"toks={len(toks)} arg_frac={arg_frac:.3f}",
        flush=True,
    )
    return ctok, tagger, toks, cats, offs, sh, pb_lens, train_docs, panel_a_docs, panel_b_docs, surf_rows, hp_f32


@torch.no_grad()
def eval_panel_bpb(model, toks, cats, offs, pb_lens, doc_ids, T_win: int, bos_id: int, eos_id: int) -> float:
    model.eval()
    S = T_win // 2
    warm = 24
    tot_nll = 0.0
    tot_bytes = 0
    W_comp = (
        LEX.compose_vocab(model.lm_head.weight, model.head_surface_rows)
        if model.head_surface_rows is not None
        else model.lm_head.weight
    )
    W_t = W_comp.float().t().contiguous()
    bias_f = model.effective_bias()
    if bias_f is not None:
        bias_f = bias_f.float()

    win_pads = []
    win_meta = []
    for d_i in doc_ids:
        slo, shi = int(offs[d_i, 0]), int(offs[d_i, 1])
        n = shi - slo
        if n < 8:
            continue
        lo = 0
        while lo < n:
            hi = min(n, lo + T_win)
            L = hi - lo
            sf = 0 if lo == 0 else min(warm, L // 2)
            seg_ids = toks[slo + lo : slo + hi].astype(np.int64)
            seg_cats = cats[slo + lo : slo + hi]
            q_lo = max(0, sf - 1)
            q_hi = L - 1
            if q_hi > q_lo:
                tgt_slice = seg_ids[q_lo + 1 : q_hi + 1]
                cat_slice = seg_cats[q_lo + 1 : q_hi + 1]
                mask = (cat_slice == 6) | (cat_slice == 7)
                if np.any(mask):
                    pad_ids = np.full(T_win, bos_id, dtype=np.int64)
                    pad_ids[:L] = seg_ids
                    if L < T_win:
                        pad_ids[L] = eos_id
                    win_pads.append(pad_ids)
                    win_meta.append((np.flatnonzero(mask) + q_lo, tgt_slice[mask]))
            if hi >= n:
                break
            lo += S

    B_eval = 32
    for b0 in range(0, len(win_pads), B_eval):
        b1 = min(len(win_pads), b0 + B_eval)
        batch_np = np.stack(win_pads[b0:b1], axis=0)
        cu_np, mx, _, _ = M.doc_boundaries_and_pos_np(batch_np, eos_id=eos_id)
        h = model.hidden(torch.from_numpy(batch_np.reshape(-1)), torch.from_numpy(cu_np), max_seqlen=mx)
        q_idx_list = []
        tgt_list = []
        for w_i, (q_pos, tgts) in enumerate(win_meta[b0:b1]):
            q_idx_list.append(q_pos + w_i * T_win)
            tgt_list.append(tgts)
        q_all = np.concatenate(q_idx_list)
        tgt_all = np.concatenate(tgt_list)
        hq = h.index_select(0, torch.from_numpy(q_all).long()).float()
        logits = hq @ W_t
        if bias_f is not None:
            logits = logits + bias_f
        tgt_t = torch.from_numpy(tgt_all).long()
        lse = torch.logsumexp(logits, dim=-1)
        nll = lse - logits.gather(1, tgt_t[:, None])[:, 0]
        b_cnt = int(pb_lens[tgt_all].sum())
        if b_cnt > 0:
            tot_nll += float(nll.sum().item())
            tot_bytes += b_cnt
    return tot_nll / max(1.0, float(tot_bytes) * math.log(2.0))


def run_cell(
    cell_name: str,
    overrides: dict,
    seed: int,
    data_bundle,
    T_win: int = 160,
    B_win: int = 4,
    steps: int = 56,
):
    ctok, tagger, toks, cats, offs, sh, pb_lens, train_docs, panel_a_docs, panel_b_docs, surf_rows, hp_f32 = data_bundle
    torch.manual_seed(seed)
    np.random.seed(seed)

    sw = int(overrides.get("sliding_window", 80))
    rext = int(overrides.get("rel_extent", 80))
    near = min(16, rext // 2)
    freqs = min(8, (rext - near) // 2)

    cfg = dict(
        M.CONFIG,
        vocab=ctok.vocab_size,
        bos_id=ctok.bos_id,
        eos_id=ctok.eos_id,
        hidden=64,
        inter=192,
        mlp_dim=192,
        layers=6,
        heads=4,
        kv_heads=2,
        head_dim=16,
        d_rel=8,
        seq_len=T_win,
        sliding_window_size=sw,
        rel_extent=rext,
        sconv_kernel_size=4,
        loop_num_passes=1,
        loop_start=2,
        loop_end=4,
        n_layers_per_attn_res_block=3,
        full_attn_every=3,
        full_attn_offset=1,
        ar_reset_boundary=False,
        fourier_rel_near=near,
        fourier_rel_freqs=freqs,
        qk_l2_clip_threshold=2.0 * math.sqrt(20.0),
        rel_l2_clip_threshold=2.0 * math.sqrt(8.0),
        emb_sqrtD=True,
        use_smear=True,
        use_sublayer_scale=True,
        attn_scale_init=2.0,
        mlp_scale_init=0.5,
        use_pack_gemm=True,
        use_holo_dual=bool(overrides.get("use_holo_dual", True)),
        use_canon_d=bool(overrides.get("use_canon_d", False)),
        use_x0_mlp_anchor=bool(overrides.get("use_x0_mlp_anchor", False)),
        x0_mlp_init=float(overrides.get("x0_mlp_init", 0.08)),
        use_dense_ve=bool(overrides.get("use_dense_ve", False)),
        use_blexmixv=bool(overrides.get("use_blexmixv", False)),
        head_bias=True,
        disp_mode="pos_excess",
    )

    model = M.Inkling2Mini(cfg)
    model.reset_parameters(seed)

    model.surface_rows = surf_rows.clone()
    LEX.zero_non_owner_(model.embed.weight.data, model.surface_rows)
    model.head_surface_rows = surf_rows.clone()
    LEX.zero_non_owner_(model.lm_head.weight.data, model.head_surface_rows)
    model.head_prior = hp_f32.clone()

    opt = OZ.ShardedInklingMuonH(
        model, rank=0, world=1, horizon_b2=True, mom_warm_steps=20,
        head_row_eq=0.15, head_bias_lr_scale=1.0, head_bias_wd=0.02,
        wd_emb=0.04, fast_adam_lr_scale=2.0, adapter_lr_scale=3.0,
    )

    # Category loss weights matching train.py
    w_lut = torch.tensor([0.11, 0.04, 0.28, 0.20, 0.28, 0.36, 1.24, 0.96, 0.42, 0.40], dtype=torch.float32)

    arg_gamma = float(overrides.get("arg_win_gamma", 0.0))
    arg_alpha = float(overrides.get("arg_win_alpha", 0.02))
    train_idx_np = np.asarray(train_docs, dtype=np.int64)

    rng_perm = np.random.default_rng(seed + 900)
    ep = 0
    bins = []
    ptr = 0

    peak_lr = 0.02 * ((512.0 / 80.0) ** 0.5) * 0.65
    peak_adam_lr = 0.008 * ((512.0 / 80.0) ** 0.5) * 0.65

    pema_state = None
    pema_k = 0
    model.train()
    for step in range(steps):
        t_frac = float(step) / float(max(1, steps))
        if step < 8:
            mult = float(step + 1) / 8.0
        elif t_frac <= 0.22:
            mult = 1.0
        else:
            p = (t_frac - 0.22) / 0.78
            mult = 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * p))
        lr_cur = peak_lr * mult
        adam_lr_cur = peak_adam_lr * mult
        mom_cd = max(0.0, (t_frac - 0.78) / 0.22)

        ids_2d = np.empty((B_win, T_win), dtype=np.uint16)
        cats_2d = np.empty((B_win, T_win), dtype=np.uint8)
        elig_2d = np.empty((B_win, T_win), dtype=np.uint8)
        for j in range(B_win):
            if ptr >= len(bins):
                bins = TR.build_eval_aligned_bins(
                    offs, T_win, sess_indices=train_idx_np, one_win_per_sess=True,
                    sess_hashes=sh, ctx_warmup=24, epoch=ep,
                    cats_mmap=cats if arg_gamma > 0.0 else None,
                    arg_win_gamma=arg_gamma, arg_win_alpha=arg_alpha,
                )
                perm = rng_perm.permutation(len(bins))
                bins = [bins[int(k)] for k in perm]
                ptr = 0
                ep += 1
            b_segs = bins[ptr]
            ptr += 1
            ids_1d, cats_1d, elig_1d = TR.assemble_and_tag_bin_fast(
                toks, cats, b_segs, T_win, ctok.bos_id, ctok.eos_id,
                orphan_damp=True, orphan_prefix=48,
            )
            ids_2d[j] = ids_1d
            cats_2d[j] = cats_1d
            elig_2d[j] = elig_1d

        tgt_flat, cat_tgt_flat, valid_flat = TR.build_dense_targets(ids_2d, cats_2d, elig_2d, ctok.eos_id)
        cu_np, mx, _, _ = M.doc_boundaries_and_pos_np(ids_2d, eos_id=ctok.eos_id)

        ids_t = torch.from_numpy(ids_2d.reshape(-1).astype(np.int64))
        cu_t = torch.from_numpy(cu_np)
        tgt_t = torch.from_numpy(tgt_flat.astype(np.int64))
        w_t = w_lut.index_select(0, torch.from_numpy(cat_tgt_flat.astype(np.int64))) * torch.from_numpy(valid_flat.astype(np.float32))

        opt.zero_grads()
        h = model.hidden(ids_t, cu_t, max_seqlen=mx)
        W_eff = (
            LEX.compose_vocab(model.lm_head.weight, model.head_surface_rows)
            if model.head_surface_rows is not None
            else model.lm_head.weight
        )
        b_eff = model.effective_bias()
        logits = F.linear(h.float(), W_eff.detach().float(), b_eff.detach().float() if b_eff is not None else None)
        ce = F.cross_entropy(logits, tgt_t, reduction="none")
        loss = (ce * w_t).sum() / w_t.sum().clamp_min(1.0)
        loss.backward()

        # Route head weight grad to model.lm_head.weight (unfolded through head_surface_rows)
        with torch.no_grad():
            dlogits = (F.softmax(logits.detach(), dim=-1) - F.one_hot(tgt_t, ctok.vocab_size).float()) * (
                w_t / w_t.sum().clamp_min(1.0)
            ).unsqueeze(-1)
            gW = dlogits.t() @ h.detach().float()
            if model.head_surface_rows is not None:
                LEX.scatter_surface_grad_(gW, model.head_surface_rows)
            if model.lm_head.bias is not None:
                gb = dlogits.sum(dim=0)
                if model.disp_gate is not None:
                    gb = gb * model.disp_gate.float()
                model.lm_head.bias.grad = gb

        opt.step(lr_cur, adam_lr_cur, gW, [], mom_cd_frac=mom_cd)
        if t_frac >= 0.78 and (step % 2 == 0):
            if pema_state is None:
                pema_state = [p.detach().float().clone() for p in model.parameters()]
                pema_k = 1
            else:
                pema_k += 1
                alpha_p = (3.5 + 1.0) / float(pema_k + 3.5)
                for buf, p in zip(pema_state, model.parameters()):
                    buf.lerp_(p.detach().float(), alpha_p)

    if pema_state is not None:
        with torch.no_grad():
            for buf, p in zip(pema_state, model.parameters()):
                p.copy_(buf.to(p.dtype))
    bpb_a = eval_panel_bpb(model, toks, cats, offs, pb_lens, panel_a_docs, T_win, ctok.bos_id, ctok.eos_id)
    bpb_b = eval_panel_bpb(model, toks, cats, offs, pb_lens, panel_b_docs, T_win, ctok.bos_id, ctok.eos_id)
    return bpb_a, bpb_b


def main():
    T_win = 160
    M.inkling_attn_ref = make_batched_cpu_attn(T_win)
    M.holo_ema_bank = fast_holo_cpu

    data_bundle = build_train_only_dataset(train_dir="/data/train", target_vocab=2048, max_docs=260, slice_toks=1100)

    cells = [
        ("A0_base", {}),
        ("A1_swa_half", {"sliding_window": 40, "rel_extent": 40}),
        ("A2_canond", {"use_canon_d": True}),
        ("A3_x0_mlp", {"use_x0_mlp_anchor": True, "x0_mlp_init": 0.08}),
        ("A4a_dense_ve8", {"use_dense_ve": True}),
        ("A4b_blex8", {"use_blexmixv": True}),
        ("A5_win_qmc2", {"arg_win_gamma": 2.0, "arg_win_alpha": 0.02}),
        ("A6a_stack_dve", {"use_canon_d": True, "use_x0_mlp_anchor": True, "use_dense_ve": True, "arg_win_gamma": 2.0}),
        ("A6b_stack_blex", {"use_canon_d": True, "use_x0_mlp_anchor": True, "use_blexmixv": True, "arg_win_gamma": 2.0}),
    ]
    seeds = [101, 202]

    results = {name: [] for name, _ in cells}
    t_all = time.perf_counter()
    for seed in seeds:
        for name, ov in cells:
            t_c = time.perf_counter()
            bpb_a, bpb_b = run_cell(name, ov, seed, data_bundle, T_win=T_win, B_win=4, steps=56)
            dt = time.perf_counter() - t_c
            results[name].extend([bpb_a, bpb_b])
            print(
                f"[seed={seed} {name:15s}] panelA={bpb_a:.5f} panelB={bpb_b:.5f} mean={(bpb_a+bpb_b)*0.5:.5f} ({dt:.1f}s)",
                flush=True,
            )

    base_arr = np.asarray(results["A0_base"], dtype=np.float64)
    print("\n=== PAIRED 6-PANEL ABLATION SUMMARY (vs A0_base, strictly /data/train-only) ===", flush=True)
    summary = {}
    for name, _ in cells:
        arr = np.asarray(results[name], dtype=np.float64)
        diff = arr - base_arr
        mean_bpb = float(arr.mean())
        mean_d = float(diff.mean())
        se_d = float(diff.std(ddof=1) / math.sqrt(len(diff))) if len(diff) > 1 else 0.0
        wins = int(np.sum(diff < -1e-6))
        losses = int(np.sum(diff > 1e-6))
        summary[name] = {
            "mean_bpb": round(mean_bpb, 6),
            "delta_vs_base": round(mean_d, 6),
            "se_delta": round(se_d, 6),
            "wins": wins,
            "losses": losses,
            "panels": [round(float(x), 6) for x in arr],
        }
        print(
            f"{name:16s}: mean={mean_bpb:.5f}  delta={mean_d:+.5f} ± {se_d:.5f}  W-L={wins}-{losses}",
            flush=True,
        )
    os.makedirs("/workspace/exp09_ablate", exist_ok=True)
    with open("/workspace/exp09_ablate/results.json", "w", encoding="utf-8") as f:
        json.dump({"elapsed_s": round(time.perf_counter() - t_all, 1), "summary": summary}, f, indent=2)


if __name__ == "__main__":
    main()
