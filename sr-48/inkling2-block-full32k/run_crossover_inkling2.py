"""Preregistered 2x2 (data_seed x init_seed) Repo-Disjoint /data/train Discovery Crossover
for Block-Boundary-Aligned 2:1 Full-Context Inkling 2 Mini (`full_attn_every: 6 -> 3`, #ca8206d).

Strictly uses /data/train only, enforced by sys.addaudithook BEFORE any path-touching imports.
Compares:
  - Control (`full_attn_every = 6`, stock 5:1 at L5, L11 -> 4 global visits of 24; Block 0 exit L2
    and Block 2 exit L8 capped at 3*W = 48 tokens)
  - Treatment (`full_attn_every = 3`, block-aligned 2:1 at L2, L5, L8, L11 -> 8 global visits of 24;
    100% = 4/4 of BlockAttnRes block exits carry global full-window retrieval)
on faithful 12-layer, 3-pass (24-visit), `n_layers_per_attn_res_block=3` Inkling 2 Mini at exact
1/64 context-to-window scale (`seq_len = 512, sliding_window_size = 16, rel_extent = 16` -> 32:1,
matching `32,768 : 1,024`), `D=128, I=352, H=4, KV=2, hd=32, d_rel=16, loop_gate_rank=16`,
`ShardedInklingMuonH` + `ToolCallMTPAdapter` + `{raw_final, plain_swa, norm_swa}` selection on
24 unseen SWA-fit repos, evaluated on 48 unseen validation repos per `data_seed in {101, 202}`
across `init_seed in {11, 22}`.
"""
import sys
from pathlib import Path

_AUDIT_COUNTS = {"train_ops": 0, "blocked": 0}


def _install_audit_guard():
    data_root = Path("/data")
    dev_prefix = "/data/dev"
    judge_prefix = "/workspace/out/judge"

    def _check_path(event: str, raw):
        if raw is None or isinstance(raw, int):
            return
        try:
            s = os.fspath(raw)
        except TypeError:
            return
        if isinstance(s, bytes):
            s = s.decode("utf-8", "surrogateescape")
        norm = os.path.normpath(s)
        if norm == dev_prefix or norm.startswith(dev_prefix + "/") or "/data/dev" in norm:
            _AUDIT_COUNTS["blocked"] += 1
            raise RuntimeError(f"AUDIT VIOLATION ({event}): forbidden dev access {norm!r}")
        if norm == judge_prefix or norm.startswith(judge_prefix + "/"):
            _AUDIT_COUNTS["blocked"] += 1
            raise RuntimeError(f"AUDIT VIOLATION ({event}): forbidden judge access {norm!r}")
        if event in ("os.listdir", "os.scandir") and norm == str(data_root):
            _AUDIT_COUNTS["blocked"] += 1
            raise RuntimeError(f"AUDIT VIOLATION ({event}): forbidden parent /data listing")
        if norm.startswith("/data/train") or norm.startswith("/data/tokenizer"):
            _AUDIT_COUNTS["train_ops"] += 1

    def _hook(event, args):
        if event == "open" and args:
            _check_path(event, args[0])
        elif event in ("os.listdir", "os.scandir", "os.stat", "os.lstat") and args:
            _check_path(event, args[0])

    sys.addaudithook(_hook)


import os  # noqa: E402
_install_audit_guard()

import argparse  # noqa: E402
import collections  # noqa: E402
import hashlib  # noqa: E402
from importlib.util import module_from_spec, spec_from_file_location  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

ROOT = Path(__file__).resolve().parent
PREP_CTRL_DIR = Path("/tmp/sr48-globav/sr-48/static-glob-av-crossover/control")
INKLING_REF_DIR = Path("/tmp/sr48-inkling-ref/sr-69/sr-69/exp05-inkling-equal-steps")
STREAM_ROOT = Path("/tmp/sr48-inkling-streams")


def _load_prep_modules(tag: str):
    """Load stream-preparation & StageLoader utilities from verified train-only harness."""
    sys.path.insert(0, str(PREP_CTRL_DIR))
    try:
        mods = {}
        for base in ("triton_kernels", "lexical", "cuda_kernels", "model", "optim_zero1", "train"):
            spec = spec_from_file_location(base, PREP_CTRL_DIR / f"{base}.py")
            mod = module_from_spec(spec)
            sys.modules[base] = mod
            spec.loader.exec_module(mod)
            mods[base] = mod
        return mods
    finally:
        if sys.path and sys.path[0] == str(PREP_CTRL_DIR):
            sys.path.pop(0)


def _load_inkling_modules(tag: str):
    """Load Inkling2Mini, ShardedInklingMuonH, FusedDenseBF16CE, and ToolCallMTPAdapter."""
    sys.path.insert(0, str(INKLING_REF_DIR))
    try:
        mods = {}
        for base in ("cuda_kernels", "model", "optim_zero1", "train"):
            spec = spec_from_file_location(base, INKLING_REF_DIR / f"{base}.py")
            mod = module_from_spec(spec)
            sys.modules[base] = mod
            spec.loader.exec_module(mod)
            mods[base] = mod
        return mods
    finally:
        if sys.path and sys.path[0] == str(INKLING_REF_DIR):
            sys.path.pop(0)


def _install_fast_cpu_inkling_attn(IM):
    """Exact FP32 CPU Inkling attention:
      - Unfolded `[N, KV, hd, W]` banded evaluation when `is_sliding=True` (`~15x` faster at N=1024, W=32).
      - Batched `[B_seg, H, L_u, L_u]` evaluation when `is_sliding=False` and all segments share uniform length `L_u`,
        or per-segment `[H, L_s, L_s]` evaluation on ragged multi-doc training packs (zero cross-doc allocation).
    Verified at startup (`max_diff < 2e-5` fwd+bwd) against verbatim `IM.inkling_attn_ref`.
    """
    orig_ref = IM.inkling_attn_ref

    def _fast_cpu_inkling_attn(q, k, v, rel_states, rel_proj_w, sinks, cu_seqlens, is_sliding, window, rel_ext):
        N, H, hd = q.shape
        if N == 0:
            return q.new_empty((0, H, hd))
        KV = k.shape[1]
        rep = H // KV
        scale = hd ** -0.5

        if is_sliding and window < N:
            W = min(window, N)
            idx = torch.arange(N, device=q.device, dtype=torch.int32)
            doc_start = cu_seqlens[torch.searchsorted(cu_seqlens[1:], idx, right=True)]
            kp = F.pad(k.float(), (0, 0, 0, 0, W - 1, 0))
            vp = F.pad(v.float(), (0, 0, 0, 0, W - 1, 0))
            kw = kp.unfold(0, W, 1).flip(-1)  # [N, KV, hd, W]
            vw = vp.unfold(0, W, 1).flip(-1)  # [N, KV, hd, W]
            qg = q.float().view(N, KV, rep, hd)
            scores = torch.matmul(qg, kw).reshape(N, H, W) * scale
            W_rel = min(W, rel_ext)
            rl = F.linear(rel_states.float(), rel_proj_w[:W_rel].float())
            if W_rel == W:
                scores = scores + rl
            else:
                scores[:, :, :W_rel] = scores[:, :, :W_rel] + rl
            lags = torch.arange(W, device=q.device, dtype=torch.int32)[None, :]
            invalid = (idx[:, None] - lags) < doc_start[:, None]
            scores = scores.masked_fill(invalid[:, None, :], float("-inf"))
            probs = F.softmax(torch.cat([scores, sinks.float().unsqueeze(-1)], dim=-1), dim=-1)[..., :-1]
            out = torch.matmul(probs.view(N, KV, rep, W), vw.transpose(-1, -2)).reshape(N, H, hd)
            return out.to(q.dtype)

        def _full_uniform(q_s, k_s, v_s, r_s, s_s, B_seg, L_u):
            qb = q_s.float().view(B_seg, L_u, KV, rep, hd).permute(0, 2, 3, 1, 4)        # [B, KV, rep, L, hd]
            kb = k_s.float().view(B_seg, L_u, KV, hd).permute(0, 2, 1, 3).unsqueeze(2)   # [B, KV, 1, L, hd]
            vb = v_s.float().view(B_seg, L_u, KV, hd).permute(0, 2, 1, 3).unsqueeze(2)   # [B, KV, 1, L, hd]
            scores = torch.matmul(qb, kb.transpose(-1, -2)).reshape(B_seg, H, L_u, L_u) * scale
            W_rel = min(L_u, rel_ext)
            if W_rel > 0:
                rl_flip = F.linear(r_s.float().view(B_seg, L_u, H, -1), rel_proj_w[:W_rel].float().flip(0)).permute(0, 2, 1, 3)
                col_idx = (
                    torch.arange(L_u, device=q_s.device, dtype=torch.long)[:, None]
                    + torch.arange(W_rel, device=q_s.device, dtype=torch.long)[None, :]
                ).view(1, 1, L_u, W_rel).expand(B_seg, H, L_u, W_rel)
                scores = F.pad(scores, (W_rel - 1, 0)).scatter_add(-1, col_idx, rl_flip)[..., W_rel - 1:]
            causal = torch.triu(torch.ones(L_u, L_u, device=q_s.device, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(causal, float("-inf"))
            sb = s_s.float().view(B_seg, L_u, H).permute(0, 2, 1).unsqueeze(-1)
            probs = F.softmax(torch.cat([scores, sb], dim=-1), dim=-1)[..., :-1]
            out = torch.matmul(probs.view(B_seg, KV, rep, L_u, L_u), vb).permute(0, 3, 1, 2, 4).reshape(B_seg * L_u, H, hd)
            return out.to(q_s.dtype)

        cu_list = cu_seqlens.tolist()
        n_seg = len(cu_list) - 1
        if n_seg == 1:
            return _full_uniform(q, k, v, rel_states, sinks, 1, N)
        if n_seg > 1 and N % n_seg == 0:
            L_u = N // n_seg
            if all(cu_list[i + 1] - cu_list[i] == L_u for i in range(n_seg)):
                return _full_uniform(q, k, v, rel_states, sinks, n_seg, L_u)

        outs = []
        for i in range(n_seg):
            s, e = cu_list[i], cu_list[i + 1]
            if e <= s:
                continue
            outs.append(_full_uniform(q[s:e], k[s:e], v[s:e], rel_states[s:e], sinks[s:e], 1, e - s))
        return torch.cat(outs, dim=0) if outs else q.new_empty((0, H, hd))

    # Built-in exact fwd+bwd verification on both ragged sliding and uniform/ragged full
    torch.manual_seed(919)
    for is_sl, cu_test in [(True, [0, 17, 65, 112]), (False, [0, 48, 96]), (False, [0, 19, 77, 112])]:
        Nt = cu_test[-1]
        cu_t = torch.tensor(cu_test, dtype=torch.int32)
        q0 = torch.randn(Nt, 4, 40, requires_grad=True)
        k0 = torch.randn(Nt, 2, 40, requires_grad=True)
        v0 = torch.randn(Nt, 2, 40, requires_grad=True)
        r0 = torch.randn(Nt, 4, 16, requires_grad=True)
        P0 = torch.randn(32, 16, requires_grad=True)
        s0 = torch.randn(Nt, 4, requires_grad=True)
        do = torch.randn(Nt, 4, 40)
        y_ref = orig_ref(q0, k0, v0, r0, P0, s0, cu_t, is_sl, 32, 32)
        y_ref.backward(do)
        g_ref = [t.grad.clone() for t in (q0, k0, v0, r0, P0, s0)]
        for t in (q0, k0, v0, r0, P0, s0):
            t.grad = None
        y_fast = _fast_cpu_inkling_attn(q0, k0, v0, r0, P0, s0, cu_t, is_sl, 32, 32)
        y_fast.backward(do)
        g_fast = [t.grad.clone() for t in (q0, k0, v0, r0, P0, s0)]
        mx_d = max(
            float((y_ref - y_fast).abs().max().item()),
            *(float((a - b).abs().max().item()) for a, b in zip(g_ref, g_fast)),
        )
        assert mx_d < 2e-5, f"fast_cpu_inkling_attn parity failure ({is_sl}, {cu_test}): {mx_d}"

    IM.inkling_attn_ref = _fast_cpu_inkling_attn


def prepare_stream(data_seed: int, stream_dir: Path, setup_workers: int = 8) -> dict:
    """Prepare or reuse deterministic /data/train stream + strict repo/prompt-disjoint fit & val panels."""
    meta_path = stream_dir / "stream_meta.json"
    if meta_path.exists() and (stream_dir / "val.json").exists() and (stream_dir / "tok.u16").exists():
        with meta_path.open(encoding="utf-8") as f:
            info = json.load(f)
        print(f"[prep] reusing cached stream_{data_seed}: {json.dumps(info)}", flush=True)
        return info

    stream_dir.mkdir(parents=True, exist_ok=True)
    mods = _load_prep_modules(f"prep_{data_seed}")
    T = mods["train"]

    argv_backup = list(sys.argv)
    try:
        sys.argv = [
            str(PREP_CTRL_DIR / "train.py"),
            "--data", "/data",
            "--out", str(stream_dir / "_unused_out"),
            "--seed", str(data_seed),
            "--source_token_budget", "16000000",
            "--target_vocab", "8192",
            "--tok_fit_docs", "512",
            "--tok_fit_slice_toks", "4096",
            "--seq_len", "1024",
            "--batch", "1",
            "--holdout_docs", "72",
            "--val_holdout_docs", "48",
            "--use_swa", "1",
            "--setup_workers", str(setup_workers),
        ]
        args = T.parse()
    finally:
        sys.argv = argv_backup

    captured = {}

    def _strict_split_and_guard(offs, meta, prompt_hashes, k_selection, k_val, seed, seq_len):
        n = len(offs)
        lens = offs[:, 1] - offs[:, 0]
        min_l = int(max(512, min(seq_len // 2, float(np.quantile(lens, 0.10)))))
        max_l = int(max(seq_len * 2, float(np.quantile(lens, 0.92))))
        repos = meta[1] if meta is not None else ([""] * n)
        rc = collections.Counter(r for r in repos if r)
        pc = collections.Counter(int(x) for x in prompt_hashes)

        cands = [
            i for i in range(n)
            if repos[i] and rc[repos[i]] == 1 and pc[int(prompt_hashes[i])] == 1 and min_l <= lens[i] <= max_l
        ]
        if len(cands) < (k_selection + k_val + 16):
            cands_set = set(cands)
            cands.extend(
                i for i in range(n)
                if repos[i] and rc[repos[i]] <= 2 and min_l <= lens[i] <= max_l and i not in cands_set
            )
        rng_sp = np.random.default_rng((int(seed), 88881))
        shuf = list(cands)
        rng_sp.shuffle(shuf)

        val_docs, val_repos, val_phs = [], set(), set()
        for d in shuf:
            r = repos[d]
            ph = int(prompt_hashes[d])
            if (r and r in val_repos) or (ph in val_phs):
                continue
            if len(val_docs) < k_val:
                val_docs.append(int(d))
                if r:
                    val_repos.add(r)
                val_phs.add(ph)

        fit_docs, fit_repos, fit_phs = [], set(), set()
        for d in shuf:
            if d in val_docs:
                continue
            r = repos[d]
            ph = int(prompt_hashes[d])
            if (r and (r in val_repos or r in fit_repos)) or (ph in val_phs or ph in fit_phs):
                continue
            if len(fit_docs) < k_selection:
                fit_docs.append(int(d))
                if r:
                    fit_repos.add(r)
                fit_phs.add(ph)

        val_docs = sorted(val_docs)
        fit_docs = sorted(fit_docs)
        assert len(val_docs) == k_val, f"expected {k_val} val_docs, got {len(val_docs)}"
        assert len(fit_docs) == k_selection, f"expected {k_selection} fit_docs, got {len(fit_docs)}"

        ban_repos = val_repos | fit_repos
        ban_phs = val_phs | fit_phs
        train_excl = set(val_docs) | set(fit_docs)
        for i in range(n):
            if (repos[i] and repos[i] in ban_repos) or (int(prompt_hashes[i]) in ban_phs):
                train_excl.add(i)

        train_repos = {repos[i] for i in range(n) if i not in train_excl and repos[i]}
        train_phs = {int(prompt_hashes[i]) for i in range(n) if i not in train_excl}
        assert len(val_repos & train_repos) == 0, f"repo leak: {val_repos & train_repos}"
        assert len(val_repos & fit_repos) == 0, f"fit/val repo leak: {val_repos & fit_repos}"
        assert len(val_phs & train_phs) == 0, "prompt hash leak into train"
        assert len(val_phs & fit_phs) == 0, "prompt hash leak into fit"

        captured.update(
            n_val_docs=len(val_docs),
            n_fit_docs=len(fit_docs),
            val_docs=val_docs,
            fit_docs=fit_docs,
            n_val_repos=len(val_repos),
            n_fit_repos=len(fit_repos),
            n_train_repos=len(train_repos),
            n_train_docs=n - len(train_excl),
            n_total_docs=n,
        )
        return fit_docs, val_docs, train_excl

    T.split_and_guard_holdout_docs = _strict_split_and_guard
    t0 = time.perf_counter()
    T.prepare(args, stream_dir)
    prep_s = time.perf_counter() - t0

    train_dir = Path("/data/train")
    src_toks, src_offs = T.load_source_tokens(train_dir)
    src_dec = T.SourceDecoder(Path("/data/tokenizer/tokenizer.json"))
    doc_ids = T.source_docs(src_offs, args.source_token_budget, args.seed)
    val_texts = [
        src_dec.decode_body(src_toks, *map(int, src_offs[doc_ids[i]]))[0]
        for i in captured["val_docs"]
    ]
    with (stream_dir / "val.json").open("w", encoding="utf-8") as f:
        json.dump(val_texts, f)

    val_sha = hashlib.sha256((stream_dir / "val.json").read_bytes()).hexdigest()
    tok_sha = hashlib.sha256((stream_dir / "custom_tok.json").read_bytes()).hexdigest()
    meta_info = {
        "data_seed": data_seed,
        "prep_seconds": round(prep_s, 3),
        "tokenizer_sha256": tok_sha,
        "val_json_sha256": val_sha,
        "n_val_docs": captured["n_val_docs"],
        "n_fit_docs": captured["n_fit_docs"],
        "n_val_repos": captured["n_val_repos"],
        "n_fit_repos": captured["n_fit_repos"],
        "n_train_repos": captured["n_train_repos"],
        "n_train_docs": captured["n_train_docs"],
        "n_total_docs": captured["n_total_docs"],
    }
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta_info, f, indent=2, sort_keys=True)
    print(f"[prep] built stream_{data_seed}: {json.dumps(meta_info)}", flush=True)
    return meta_info


def build_eval_windows(T_prep, ctok, texts: list, seq_len: int = 512, max_arg_wins: int = 2, W_slide: int = 16):
    """Exact byte-level <tool_args> sliding windows (`seq_len=512, stride=256`), evenly selecting up to
    `max_arg_wins` <tool_args>-bearing windows across early/mid/late trajectory positions of EVERY unseen repo,
    with 4-way antecedent distance split:
      0: `copy_le16` (`lag <= W_slide = 16`, inside 1 sliding window `W`, matching `<= 1,024` at 32K)
      1: `copy_17_48` (`17 <= lag <= 3*W_slide = 48`, inside 3-hop sliding horizon `3*W`, matching `1,025..3,072` at 32K)
      2: `copy_gt48` (`lag > 48`, strictly beyond 3-hop sliding block horizon `3*W`, matching `> 3,072` at 32K!)
      3: `novel` (no antecedent in the `512`-token window)
    """
    n_docs = len(texts)
    doc_bytes_np = np.zeros((n_docs,), dtype=np.float64)
    win_specs = []
    S = max(1, seq_len // 2)
    min_doc_toks = 128
    h_3w = 3 * W_slide

    for d_idx, text in enumerate(texts):
        if not text:
            continue
        ids_list = ctok.encode(text)
        if len(ids_list) <= min_doc_toks:
            continue
        offs_list = ctok.token_offsets(text)
        asst_sp = T_prep.assistant_spans(text)
        tc_sp = T_prep.tool_call_spans(text, asst_sp)
        a_spans = T_prep.tool_args_spans(text, tc_sp)
        if not a_spans or not offs_list:
            continue
        offs_np = np.asarray(offs_list, dtype=np.int64)
        a_mask = T_prep.model_output_mask(text, offs_np, a_spans)
        lo, prev = 0, 0
        n_tok = len(ids_list)
        doc_wins = []
        while lo < n_tok:
            hi = min(lo + seq_len, n_tok)
            sf = max(1, prev - lo)
            win_ids_list = ids_list[lo:hi]
            win_mask_np = a_mask[lo:hi]
            if len(win_ids_list) > sf and bool(win_mask_np[sf:].any()):
                L_w = len(win_ids_list)
                last_seen = {}
                for t_pre in range(sf):
                    last_seen[win_ids_list[t_pre]] = t_pre
                sel_q_idx, sel_tgt, sel_bytes, sel_dcat = [], [], [], []
                for t_loc in range(sf, L_w):
                    tok_id = win_ids_list[t_loc]
                    prev_t = last_seen.get(tok_id)
                    if win_mask_np[t_loc]:
                        g_t = lo + t_loc
                        b_len = len(text[int(offs_np[g_t, 0]):int(offs_np[g_t, 1])].encode("utf-8"))
                        if prev_t is None:
                            dc = 3
                        else:
                            lag = t_loc - prev_t
                            if lag <= W_slide:
                                dc = 0
                            elif lag <= h_3w:
                                dc = 1
                            else:
                                dc = 2
                        sel_q_idx.append(t_loc - 1)
                        sel_tgt.append(tok_id)
                        sel_bytes.append(float(b_len))
                        sel_dcat.append(dc)
                    last_seen[tok_id] = t_loc
                if sel_tgt:
                    sb_arr = np.asarray(sel_bytes, dtype=np.float64)
                    if float(sb_arr.sum()) > 0.0:
                        doc_wins.append((
                            d_idx,
                            win_ids_list,
                            np.asarray(sel_q_idx, dtype=np.int64),
                            np.asarray(sel_tgt, dtype=np.int64),
                            sb_arr,
                            np.asarray(sel_dcat, dtype=np.int8),
                        ))
            if hi == n_tok:
                break
            prev = hi
            lo += S
        if not doc_wins:
            continue
        if len(doc_wins) > max_arg_wins:
            pick_idx = sorted({int(round(x)) for x in np.linspace(0, len(doc_wins) - 1, max_arg_wins)})
            doc_wins = [doc_wins[i] for i in pick_idx]
        doc_bytes_np[d_idx] = float(sum(float(w[4].sum()) for w in doc_wins))
        win_specs.extend(doc_wins)
    return doc_bytes_np, win_specs


@torch.no_grad()
def eval_panel_inkling(IM, model, doc_bytes_np: np.ndarray, win_specs: list, device: torch.device) -> dict:
    """Batched exact <tool_args> AgenticBPB + 4-way antecedent distance breakdown."""
    total_bytes = float(doc_bytes_np[doc_bytes_np > 0].sum())
    assert total_bytes > 0, "empty eval tool_args bytes"
    eos_id = int(model.c["eos_id"])
    W_fp32 = model.lm_head.weight.detach().float()
    ln2 = math.log(2.0)

    by_len = collections.defaultdict(list)
    for w in win_specs:
        by_len[len(w[1])].append(w)

    total_bits = 0.0
    cat_bits = [0.0, 0.0, 0.0, 0.0]
    cat_bytes = [0.0, 0.0, 0.0, 0.0]
    cat_toks = [0, 0, 0, 0]

    B_eval = 16
    for L_w, grp in sorted(by_len.items(), reverse=True):
        for b0 in range(0, len(grp), B_eval):
            chunk = grp[b0:b0 + B_eval]
            ids_2d = torch.tensor([w[1] for w in chunk], dtype=torch.long, device=device)
            cu_r, mx_r = IM.doc_boundaries(ids_2d, eos_id=eos_id)
            h_st = model.hidden(ids_2d.reshape(-1), cu_r, max(1, int(mx_r)))

            flat_q_idx = np.concatenate([w[2] + row_i * L_w for row_i, w in enumerate(chunk)])
            flat_tgt = np.concatenate([w[3] for w in chunk])
            flat_bytes = np.concatenate([w[4] for w in chunk])
            flat_dcat = np.concatenate([w[5] for w in chunk])

            q_idx_t = torch.from_numpy(flat_q_idx).to(device=device, dtype=torch.long)
            tgt_t = torch.from_numpy(flat_tgt).to(device=device, dtype=torch.long)
            logits_sel = torch.mm(h_st.index_select(0, q_idx_t).float(), W_fp32.t())
            tok_nll_bits = (F.cross_entropy(logits_sel, tgt_t, reduction="none").double() / ln2).cpu().numpy()

            total_bits += float(tok_nll_bits.sum())
            for c_i in (0, 1, 2, 3):
                m_c = (flat_dcat == c_i)
                if m_c.any():
                    cat_bits[c_i] += float(tok_nll_bits[m_c].sum())
                    cat_bytes[c_i] += float(flat_bytes[m_c].sum())
                    cat_toks[c_i] += int(m_c.sum())

    return {
        "val_bpb": round(total_bits / total_bytes, 6),
        "total_bytes": int(round(total_bytes)),
        "n_windows": len(win_specs),
        "copy_le16_bpb": round(cat_bits[0] / max(1.0, cat_bytes[0]), 6),
        "copy_le16_toks": cat_toks[0],
        "copy_17_48_bpb": round(cat_bits[1] / max(1.0, cat_bytes[1]), 6),
        "copy_17_48_toks": cat_toks[1],
        "copy_gt48_bpb": round(cat_bits[2] / max(1.0, cat_bytes[2]), 6),
        "copy_gt48_toks": cat_toks[2],
        "novel_bpb": round(cat_bits[3] / max(1.0, cat_bytes[3]), 6),
        "novel_toks": cat_toks[3],
    }


def build_inkling_arm(IM, mcfg: dict, full_attn_every: int, init_seed: int, device: torch.device):
    """Construct Inkling2Mini with `is_sliding = ((layer_idx + 1) % full_attn_every != 0)` and
    matched per-layer subseed initialization so `embed`, `lm_head`, all 10 unchanged layers, and
    all shared projections of L2 and L8 start BITWISE IDENTICAL between Control and Treatment.
    """
    mdl = IM.Inkling2Mini(mcfg)
    D, KV, hd, sconv = mcfg["hidden"], mcfg["kv_heads"], mcfg["head_dim"], mcfg["sconv_kernel_size"]
    for i, blk in enumerate(mdl.layers):
        want_sliding = ((i + 1) % full_attn_every != 0)
        if want_sliding == blk.is_sliding:
            continue
        blk.is_sliding = want_sliding
        if not want_sliding:
            if i > 0:
                blk.attn_res_query = nn.Parameter(torch.zeros(3, 1, D))
            del blk.input_layernorm, blk.k_sconv, blk.v_sconv
            blk.q_input_layernorm = nn.Parameter(torch.ones(D))
            blk.k_input_layernorm = nn.Parameter(torch.ones(D))
            blk.v_input_layernorm = nn.Parameter(torch.ones(D))
            blk.k_sconv_static = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
            blk.k_sconv_proj = nn.Linear(D, KV * sconv, bias=False)
            blk.v_sconv_static = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
            blk.v_sconv_proj = nn.Linear(D, KV * sconv, bias=False)

    # Matched per-layer CPU subseed initialization
    sconv_std = mcfg.get("sconv_init_std", 0.02)
    with torch.no_grad():
        g0 = torch.Generator(device="cpu").manual_seed(int(init_seed))
        z_emb = nn.init.trunc_normal_(torch.empty(mdl.embed.weight.shape, dtype=torch.float32), 0.0, 1.0, -3.0, 3.0, generator=g0)
        mdl.embed.weight.copy_(z_emb / D)
        mdl.lm_head.weight.copy_(z_emb / math.sqrt(D))
        mdl.embed_norm.fill_(1.0)
        mdl.norm.fill_(1.0)
        mdl.final_input_query.zero_()
        mdl.message_queries.zero_()

        for l_idx, blk in enumerate(mdl.layers):
            gl = torch.Generator(device="cpu").manual_seed(int(init_seed) * 1009 + l_idx * 37 + 17)

            def tn_l(shape):
                return nn.init.trunc_normal_(torch.empty(shape, dtype=torch.float32), 0.0, 1.0, -3.0, 3.0, generator=gl)

            # 1. Shared linear projections in fixed order across both arms
            shared_lins = [
                blk.q_proj, blk.k_proj, blk.v_proj,
                blk.o_gate_proj, blk.o_proj, blk.sink_proj,
                blk.rel_linear, blk.rel_proj,
                blk.gate_proj, blk.up_proj, blk.down_proj,
            ]
            if blk.is_loop_layer:
                for mg in (blk.q_msg_gate, blk.k_msg_gate, blk.v_msg_gate, blk.mlp_msg_gate):
                    shared_lins.extend([mg.down_proj, mg.forget_gate_proj, mg.message_gate_proj])
            for lin in shared_lins:
                lin.weight.copy_(tn_l(lin.weight.shape) / math.sqrt(lin.weight.shape[1]))

            # 2. Shared 3D post-branch short-convs and scales/norms/queries
            blk.post_attn_sconv.copy_(tn_l(blk.post_attn_sconv.shape) * sconv_std)
            blk.post_mlp_sconv.copy_(tn_l(blk.post_mlp_sconv.shape) * sconv_std)
            if blk.attn_res_query is not None:
                blk.attn_res_query.zero_()
            blk.mlp_res_query.zero_()
            blk.post_attention_layernorm.fill_(1.0)
            blk.q_scale.fill_(1.0)
            blk.rel_scale.fill_(1.0)

            # 3. Mode-specific K/V short-conv & input norms LAST (never shifts shared RNG!)
            if blk.is_sliding:
                blk.input_layernorm.fill_(1.0)
                blk.k_sconv.copy_(tn_l(blk.k_sconv.shape) * sconv_std)
                blk.v_sconv.copy_(tn_l(blk.v_sconv.shape) * sconv_std)
            else:
                blk.q_input_layernorm.fill_(1.0)
                blk.k_input_layernorm.fill_(1.0)
                blk.v_input_layernorm.fill_(1.0)
                blk.k_sconv_static.zero_()
                blk.v_sconv_static.zero_()
                blk.k_sconv_proj.weight.copy_(tn_l(blk.k_sconv_proj.weight.shape) / math.sqrt(blk.k_sconv_proj.weight.shape[1]))
                blk.v_sconv_proj.weight.copy_(tn_l(blk.v_sconv_proj.weight.shape) / math.sqrt(blk.v_sconv_proj.weight.shape[1]))

    return mdl.to(device)


def run_single_fit(
    arm: str,
    full_attn_every: int,
    data_seed: int,
    init_seed: int,
    stream_dir: Path,
    steps: int,
    num_threads: int,
    eval_panels: tuple,
    shared_mods: tuple,
) -> dict:
    """Run one matched Inkling2Mini fit + unseen-fit SWA selection + unseen-val 4-way evaluation."""
    torch.set_num_threads(num_threads)
    device = torch.device("cpu")

    TP, IM, IOZ, ICK, IT = shared_mods

    T_final = 512
    B_final = 1
    W_slide = 16
    warmup_steps = min(15, max(1, steps // 10))

    argv_backup = list(sys.argv)
    try:
        sys.argv = [
            str(PREP_CTRL_DIR / "train.py"),
            "--data", "/data",
            "--out", "/tmp/_unused_ink",
            "--seed", str(init_seed),
            "--seq_len", str(T_final),
            "--batch", str(B_final),
            "--orphan_damp_win", "64",
            "--ctx_warmup", "8",
            "--max_steps", str(steps),
            "--warmup_steps", str(warmup_steps),
            "--wsd_decay", "0.25",
            "--use_swa", "1",
            "--swa_start", "0.75",
        ]
        p_args = TP.parse()
    finally:
        sys.argv = argv_backup

    t_start = time.perf_counter()
    ctok = IM.CopyTikTok.load(str(stream_dir / "custom_tok.json"))
    tagger = TP.ToolArgsTokenTagger(ctok)
    toks = np.memmap(stream_dir / "tok.u16", dtype=np.uint16, mode="r")
    cats_mmap = np.memmap(stream_dir / "cat.u8", dtype=np.uint8, mode="r")
    batch_seed = data_seed * 10000 + init_seed
    with np.load(stream_dir / "plan.npz", allow_pickle=False) as plan:
        offs, sess_hashes, shard_of = (plan[k] for k in ("offs", "sessions", "shards"))
        eff_shards = int(plan["num_shards"])
        resampler = TP.GoldenEpochResampler(plan["p_inc"], plan["repos"], set(plan["excluded"]), seed=batch_seed + 777)
    with (stream_dir / "swa.json").open(encoding="utf-8") as f:
        swa_holdout = json.load(f)
    with (stream_dir / "val.json").open(encoding="utf-8") as f:
        val_holdout = json.load(f)

    _, w_tc_shell, w_reply, anneal_min = TP.probe_corpus_adaptation(cats_mmap, offs, p_args)

    # Fixed canonical 24-visit packing cost vector across BOTH arms so batch order is BITWISE IDENTICAL!
    canonical_logical_windows = []
    for l_i in range(3):
        canonical_logical_windows.append(-1 if ((l_i + 1) % 6 == 0) else W_slide)
    for _ in range(3):
        for l_i in range(3, 9):
            canonical_logical_windows.append(-1 if ((l_i + 1) % 6 == 0) else W_slide)
    for l_i in range(9, 12):
        canonical_logical_windows.append(-1 if ((l_i + 1) % 6 == 0) else W_slide)

    def pack_fn(T_stage: int, ep: int):
        cw = min(int(p_args.ctx_warmup), T_stage // 4)
        return TP.pack_epoch_sharded_bins(
            offs, T_stage, shard_of, eff_shards, resampler, sess_hashes,
            one_win_per_sess=bool(p_args.one_win_per_sess),
            ctx_warmup=cw,
            epoch=ep,
            layer_windows=canonical_logical_windows,
        )

    epoch_cache = {(T_final, 0): pack_fn(T_final, 0)}

    hd = 32
    d_rel = 16
    mcfg = dict(
        IM.CONFIG,
        vocab=ctok.vocab_size,
        bos_id=ctok.bos_id,
        eos_id=ctok.eos_id,
        hidden=128,
        inter=352,
        layers=12,
        heads=4,
        kv_heads=2,
        head_dim=hd,
        seq_len=T_final,
        sliding_window_size=W_slide,
        d_rel=d_rel,
        rel_extent=W_slide,
        log_scaling_n_floor=float(T_final // 4),
        log_scaling_alpha=0.1,
        qk_l2_clip_threshold=round(2.0 * math.sqrt(hd), 6),
        rel_l2_clip_threshold=round(2.0 * math.sqrt(d_rel), 6),
        sconv_kernel_size=4,
        loop_num_passes=3,
        loop_start=3,
        loop_end=9,
        n_layers_per_attn_res_block=3,
        loop_gate_rank=16,
        checkpoint_loop=False,
        emb_drop=0.0,
    )
    model = build_inkling_arm(IM, mcfg, full_attn_every=full_attn_every, init_seed=init_seed, device=device)
    p_counts = model.param_counts()

    opt = IOZ.ShardedInklingMuonH(
        model, rank=0, world=1, horizon_b2=True, mom_warm_steps=min(40, max(5, steps // 5)), emb_wd=0.04,
    )

    mtp_cap = min(256, T_final)
    mtp_mod = IT.ToolCallMTPAdapter(mcfg["hidden"], eps=mcfg["eps"]).to(device)
    mtp_mod.init_weights(init_seed)
    mtp_params = list(mtp_mod.parameters())
    mtp_flat_buf = torch.zeros(sum(p.numel() for p in mtp_params), dtype=torch.float32, device=device)
    mtp_flat_views = []
    off_m = 0
    for p in mtp_params:
        nm = p.numel()
        fv = mtp_flat_buf[off_m:off_m + nm].view_as(p)
        mtp_flat_views.append(fv)
        p.grad = fv
        off_m += nm
    mtp_opt = torch.optim.AdamW(mtp_params, lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01, fused=False)
    mtp_ws = ICK.DenseBF16CEWorkspace(
        chunk=mtp_cap, vocab=ctok.vocab_size, hidden=mcfg["hidden"], device=device, world=1, alloc_wgrad=False
    )
    mtp_zero_amask = torch.zeros(mtp_cap, dtype=torch.float32, device=device)

    orphan_sc = float(p_args.orphan_scale)
    w_dead_lut = torch.tensor([p_args.w_tool, 0.0, 0.0, p_args.w_think, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_ctx_lut = torch.tensor([0.0, p_args.w_sys, p_args.w_user, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_src_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, p_args.w_copy_src, 0.0], dtype=torch.float32, device=device)
    w_synth_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_copy_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, orphan_sc], dtype=torch.float32, device=device)
    mtp_cat_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0, orphan_sc], dtype=torch.float32, device=device)
    conj_cat_lut = torch.tensor([True, False, True, True, False, False, True, True, True, True], dtype=torch.bool, device=device)
    phi_lut_gpu = torch.from_numpy(tagger.phi_arr).to(device=device, dtype=torch.long)
    has_conj_vocab = (int(np.sum(tagger.phi_arr >= 0)) > 0) and (p_args.beta_conj_max > 0.0)

    ce_ws = ICK.DenseBF16CEWorkspace(chunk=T_final, vocab=ctok.vocab_size, hidden=mcfg["hidden"], device=device, world=1)
    args_stats_out = [torch.zeros((), dtype=torch.float32, device=device), torch.zeros((), dtype=torch.float32, device=device)]
    base_scale = (512.0 / mcfg["hidden"]) ** 0.5
    peak_lr = 0.02 * base_scale
    peak_adam_lr = 0.008 * base_scale
    peak_mtp_lr = 0.003 * base_scale
    head_works = []
    anneal_min_dead = 1.0 if anneal_min >= 0.999 else 0.25
    anneal_min_src = 1.0 if anneal_min >= 0.999 else 0.50

    def compute_aux_schedules(t_frac: float):
        if t_frac <= p_args.anneal_start:
            af_dead = 1.0
            af_src = 1.0
        else:
            a_prog = min(1.0, max(0.0, (t_frac - p_args.anneal_start) / max(1e-6, 1.0 - p_args.anneal_start)))
            af_dead = 1.0 - (1.0 - anneal_min_dead) * a_prog
            af_src = 1.0 - (1.0 - anneal_min_src) * a_prog
        p_cal = min(1.0, max(0.0, (t_frac - p_args.stage2_end) / 0.20))
        w6_cur = (1.0 - p_cal) * p_args.w_args_synth + p_cal * p_args.w_args
        w7_cur = (1.0 - p_cal) * p_args.w_args_copy + p_cal * p_args.w_args
        if t_frac >= p_args.stage2_end:
            stg12_scale = 0.0
        elif t_frac <= p_args.stage1_end:
            stg12_scale = 1.0
        else:
            stg12_scale = 1.0 - (t_frac - p_args.stage1_end) / max(1e-6, p_args.stage2_end - p_args.stage1_end)
        beta_conj_cur = (p_args.beta_conj_max * stg12_scale) if has_conj_vocab else 0.0
        lam2_cur = p_args.mtp2_weight * stg12_scale
        lam3_cur = p_args.mtp3_weight * stg12_scale
        return af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur

    loader = TP.StageLoader(
        toks, cats_mmap, offs, T_final, B_final, 0, 1, batch_seed + 1000,
        ctok.bos_id, ctok.eos_id, p_args.work_match_block, epoch_cache, pack_fn,
        orphan_damp_win=p_args.orphan_damp_win, start_ep=0, start_frac=0.0,
    )

    swa_k = min(8, max(2, steps // 16))
    swa_steps = sorted({
        max(1, min(steps, int(round((0.75 + (0.985 - 0.75) * (i / max(1, swa_k - 1))) * steps))))
        for i in range(swa_k)
    })
    swa_acc = None
    swa_n = 0

    torch.manual_seed(init_seed + 10000)
    step1_loss = final_loss = None
    step1_ids_sha = final_ids_sha = None
    loss_curve = []

    try:
        for step in range(1, steps + 1):
            ids, cu, mx, _pos_ids, _doc_keep, tgt, cat_tgt, valid = loader.next(device)
            if step in (1, steps):
                h_ids = hashlib.sha256(ids.detach().cpu().numpy().astype("<i8", copy=False).tobytes()).hexdigest()
                if step == 1:
                    step1_ids_sha = h_ids
                if step == steps:
                    final_ids_sha = h_ids

            t_frac_cur = (step - 0.5) / float(steps)
            lr_cur, af_cur, mom_cd_cur = IT.clock_wsd_schedule(
                step=step,
                t_frac=t_frac_cur,
                peak_lr=peak_lr,
                warmup_steps=warmup_steps,
                wsd_decay=0.25,
                min_lr_frac=0.015,
                anneal_start=p_args.anneal_start,
                anneal_min=anneal_min,
                mom_cooldown=True,
                batch_mult=1.0,
                stage_steps=step,
            )
            adam_lr_cur = peak_adam_lr * (lr_cur / max(1e-12, peak_lr))

            vf = valid.to(torch.float32)
            cat_idx = cat_tgt.long()
            af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur = compute_aux_schedules(t_frac_cur)
            w_lut_cur = (
                af_dead * w_dead_lut
                + af_cur * w_ctx_lut
                + af_src * w_src_lut
                + w6_cur * w_synth_lut
                + w7_cur * w_copy_lut
            )
            w_tot = w_lut_cur.index_select(0, cat_idx) * vf
            a_mask = ((cat_tgt == 6) | (cat_tgt == 7) | (cat_tgt == 9)).to(torch.float32) * vf

            if beta_conj_cur > 0.0:
                raw_phi = phi_lut_gpu.index_select(0, tgt.clamp_min(0))
                use_conj = conj_cat_lut.index_select(0, cat_idx) & valid
                conj_tgt = torch.where(use_conj, raw_phi, -1)
            else:
                conj_tgt = None

            mtp_active = (lam2_cur > 0.0 or lam3_cur > 0.0)
            idx2 = idx3 = w2_sel = w3_sel = None
            w2_sum = torch.zeros((), dtype=torch.float32, device=device)
            w3_sum = torch.zeros((), dtype=torch.float32, device=device)
            if mtp_active:
                N_loc = valid.shape[0]
                if lam2_cur > 0.0 and N_loc >= 2:
                    valid2 = valid[:-1] & valid[1:]
                    w2_cand = mtp_cat_lut.index_select(0, cat_idx[1:]) * valid2.to(torch.float32)
                    w2_sel, idx2 = TP.stable_first_k(w2_cand, min(mtp_cap, N_loc - 1))
                    w2_sum = w2_sel.sum()
                if lam3_cur > 0.0 and N_loc >= 3:
                    valid3 = valid[:-2] & valid[1:-1] & valid[2:]
                    w3_cand = mtp_cat_lut.index_select(0, cat_idx[2:]) * valid3.to(torch.float32)
                    w3_sel, idx3 = TP.stable_first_k(w3_cand, min(mtp_cap, N_loc - 2))
                    w3_sum = w3_sel.sum()

            w_stats = torch.stack([w_tot.sum(), w2_sum, w3_sum])
            opt.zero_grads()
            mtp_flat_buf.zero_()
            for fv, p in zip(mtp_flat_views, mtp_params):
                if p.grad is not fv:
                    p.grad = fv
            head_works.clear()

            h = model.hidden(ids, cu, mx)
            h_f = h.float()
            loss_main = ICK.FusedDenseBF16CE.apply(
                h_f, opt.head_act, tgt, w_tot, a_mask, w_stats[0], None, 1.0,
                ce_ws, opt.g_head_sh, head_works, args_stats_out, conj_tgt, beta_conj_cur, True,
            )
            total_loss = loss_main
            if mtp_active:
                W_det = opt.head_act.detach()
                emb_det = model.embed.weight.detach().to(h.dtype)
                if lam2_cur > 0.0 and idx2 is not None and idx2.numel() > 0:
                    m2 = idx2.numel()
                    z2 = mtp_mod.head2(h.index_select(0, idx2), emb_det.index_select(0, tgt.index_select(0, idx2))).float()
                    loss2 = ICK.FusedDenseBF16CE.apply(
                        z2, W_det, tgt.index_select(0, idx2 + 1), w2_sel, mtp_zero_amask[:m2], w_stats[1],
                        None, 8.0, mtp_ws, None, None, None, None, 0.0, False,
                    )
                    total_loss = total_loss + lam2_cur * loss2
                if lam3_cur > 0.0 and idx3 is not None and idx3.numel() > 0:
                    m3 = idx3.numel()
                    z3 = mtp_mod.head3(
                        h.index_select(0, idx3),
                        emb_det.index_select(0, tgt.index_select(0, idx3)),
                        emb_det.index_select(0, tgt.index_select(0, idx3 + 1)),
                    ).float()
                    loss3 = ICK.FusedDenseBF16CE.apply(
                        z3, W_det, tgt.index_select(0, idx3 + 2), w3_sel, mtp_zero_amask[:m3], w_stats[2],
                        None, 8.0, mtp_ws, None, None, None, None, 0.0, False,
                    )
                    total_loss = total_loss + lam3_cur * loss3

            total_loss.backward()
            opt.step(lr_cur, adam_lr_cur, ce_ws.gW_fp32_pad, head_works, mom_cd_frac=mom_cd_cur, batch_mult=1.0)
            if mtp_active and lr_cur > 0.0:
                mtp_norm = mtp_flat_buf.norm()
                mtp_flat_buf.mul_(torch.clamp(1.0 / mtp_norm.clamp(min=1e-12), max=1.0))
                mtp_lr = peak_mtp_lr * (lr_cur / max(1e-12, peak_lr))
                for grp in mtp_opt.param_groups:
                    grp["lr"] = mtp_lr
                mtp_opt.step()

            if step == 1:
                step1_loss = round(float(loss_main.item()), 8)
            if step == steps:
                final_loss = round(float(loss_main.item()), 6)
            if step in (1, max(1, steps // 4), max(1, steps // 2), max(1, (3 * steps) // 4), steps):
                loss_curve.append((step, round(float(loss_main.item()), 5)))

            if step in swa_steps:
                opt.sync_fp32_to_model()
                if swa_acc is None:
                    swa_acc = {k: v.detach().float().clone() for k, v in model.state_dict().items()}
                else:
                    for k, v in model.state_dict().items():
                        swa_acc[k].add_(v.detach().float())
                swa_n += 1
                if opt._param_copy_dsts:
                    torch._foreach_copy_(opt._param_copy_dsts, opt._param_copy_srcs)
    finally:
        loader.stop()

    opt.sync_fp32_to_model()
    model.eval()
    t_train_s = time.perf_counter() - t_start

    fit_bytes_np, fit_win_specs, val_bytes_np, val_win_specs = eval_panels

    raw_final_sd = {k: v.detach().float().clone() for k, v in model.state_dict().items()}
    val_last = eval_panel_inkling(IM, model, val_bytes_np, val_win_specs, device)
    fit_raw = eval_panel_inkling(IM, model, fit_bytes_np, fit_win_specs, device)["val_bpb"]

    winner = "raw_final"
    best_fit_bpb = fit_raw
    best_sd = raw_final_sd
    fit_plain = fit_norm = None

    if swa_n >= 2 and swa_acc is not None:
        inv_n = 1.0 / float(swa_n)
        plain_sd = {k: v * inv_n for k, v in swa_acc.items()}
        norm_sd = IT._build_norm_swa_state_dict(plain_sd, raw_final_sd)

        model.load_state_dict(plain_sd)
        fit_plain = eval_panel_inkling(IM, model, fit_bytes_np, fit_win_specs, device)["val_bpb"]
        if fit_plain < best_fit_bpb - 1e-6:
            best_fit_bpb = fit_plain
            winner = "plain_swa"
            best_sd = plain_sd

        model.load_state_dict(norm_sd)
        fit_norm = eval_panel_inkling(IM, model, fit_bytes_np, fit_win_specs, device)["val_bpb"]
        if fit_norm < best_fit_bpb - 1e-6:
            best_fit_bpb = fit_norm
            winner = "norm_swa"
            best_sd = norm_sd

    if winner == "raw_final":
        val_selected = dict(val_last)
    else:
        model.load_state_dict(best_sd)
        val_selected = eval_panel_inkling(IM, model, val_bytes_np, val_win_specs, device)

    tot_s = time.perf_counter() - t_start
    return {
        "arm": arm,
        "full_attn_every": full_attn_every,
        "data_seed": data_seed,
        "init_seed": init_seed,
        "steps": steps,
        "train_seconds": round(t_train_s, 2),
        "total_seconds": round(tot_s, 2),
        "param_counts": p_counts,
        "muon_buckets": {f"{k[0]}x{k[1]}": len(v) for k, v in opt.groups.items()},
        "step1_loss": step1_loss,
        "final_loss": final_loss,
        "loss_curve": loss_curve,
        "step1_ids_sha256": step1_ids_sha,
        "final_ids_sha256": final_ids_sha,
        "swa_info": {
            "winner": winner,
            "n_snaps": swa_n,
            "fit_raw_bpb": fit_raw,
            "fit_plain_bpb": fit_plain,
            "fit_norm_bpb": fit_norm,
        },
        "val_last": val_last,
        "val_selected": val_selected,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    data_seeds = [101] if args.smoke else [101, 202]
    init_seeds = [11] if args.smoke else [11, 22]

    stream_infos = {}
    for ds in data_seeds:
        stream_infos[ds] = prepare_stream(ds, STREAM_ROOT / f"stream_{ds}")

    prep_mods = _load_prep_modules("shared_prep")
    ink_mods = _load_inkling_modules("shared_ink")
    TP_sh = prep_mods["train"]
    IM_sh, IOZ_sh, ICK_sh, IT_sh = ink_mods["model"], ink_mods["optim_zero1"], ink_mods["cuda_kernels"], ink_mods["train"]
    _install_fast_cpu_inkling_attn(IM_sh)
    shared_mods = (TP_sh, IM_sh, IOZ_sh, ICK_sh, IT_sh)

    pairs = []
    for ds in data_seeds:
        sdir = STREAM_ROOT / f"stream_{ds}"
        t_p0 = time.perf_counter()
        ctok_p = IM_sh.CopyTikTok.load(str(sdir / "custom_tok.json"))
        with (sdir / "swa.json").open(encoding="utf-8") as f:
            swa_h = json.load(f)
        with (sdir / "val.json").open(encoding="utf-8") as f:
            val_h = json.load(f)
        fit_b, fit_w = build_eval_windows(TP_sh, ctok_p, swa_h, seq_len=512, max_arg_wins=1, W_slide=16)
        val_b, val_w = build_eval_windows(TP_sh, ctok_p, val_h, seq_len=512, max_arg_wins=2, W_slide=16)
        eval_panels = (fit_b, fit_w, val_b, val_w)
        print(
            f"[panels] D={ds} built in {time.perf_counter()-t_p0:.1f}s: "
            f"fit_wins={len(fit_w)} ({int(fit_b.sum())}B) val_wins={len(val_w)} ({int(val_b.sum())}B)",
            flush=True,
        )
        for iseed in init_seeds:
            print(f"[fit] starting matched pair data_seed={ds} init_seed={iseed} steps={args.steps} ({args.threads} threads)...", flush=True)
            ctrl = run_single_fit("control_every6", 6, ds, iseed, sdir, args.steps, args.threads, eval_panels, shared_mods)
            treat = run_single_fit("treatment_every3", 3, ds, iseed, sdir, args.steps, args.threads, eval_panels, shared_mods)

            assert ctrl["step1_ids_sha256"] == treat["step1_ids_sha256"], "step1 batch stream mismatch!"
            assert ctrl["final_ids_sha256"] == treat["final_ids_sha256"], "final batch stream mismatch!"
            assert _AUDIT_COUNTS["blocked"] == 0, f"audit violation count={_AUDIT_COUNTS}"

            d_last = round(treat["val_last"]["val_bpb"] - ctrl["val_last"]["val_bpb"], 6)
            d_sel = round(treat["val_selected"]["val_bpb"] - ctrl["val_selected"]["val_bpb"], 6)
            d_le16 = round(treat["val_selected"]["copy_le16_bpb"] - ctrl["val_selected"]["copy_le16_bpb"], 6)
            d_17_48 = round(treat["val_selected"]["copy_17_48_bpb"] - ctrl["val_selected"]["copy_17_48_bpb"], 6)
            d_gt48 = round(treat["val_selected"]["copy_gt48_bpb"] - ctrl["val_selected"]["copy_gt48_bpb"], 6)
            d_nov = round(treat["val_selected"]["novel_bpb"] - ctrl["val_selected"]["novel_bpb"], 6)

            pair_rec = {
                "data_seed": ds,
                "init_seed": iseed,
                "delta_val_bpb_last": d_last,
                "delta_val_bpb_selected": d_sel,
                "delta_copy_le16_selected": d_le16,
                "delta_copy_17_48_selected": d_17_48,
                "delta_copy_gt48_selected": d_gt48,
                "delta_novel_selected": d_nov,
                "control": ctrl,
                "treatment": treat,
            }
            pairs.append(pair_rec)
            print(
                f"[pair done] D={ds} S={iseed} ({ctrl['total_seconds']:.1f}s/{treat['total_seconds']:.1f}s) | "
                f"last: {ctrl['val_last']['val_bpb']:.6f} -> {treat['val_last']['val_bpb']:.6f} ({d_last:+.6f}) | "
                f"sel({ctrl['swa_info']['winner']}->{treat['swa_info']['winner']}): "
                f"{ctrl['val_selected']['val_bpb']:.6f} -> {treat['val_selected']['val_bpb']:.6f} ({d_sel:+.6f}) | "
                f"copy<=16: {d_le16:+.6f} | copy17..48: {d_17_48:+.6f} | copy>48: {d_gt48:+.6f} | novel: {d_nov:+.6f}",
                flush=True,
            )

    n_p = len(pairs)
    wins_last = sum(1 for p in pairs if p["delta_val_bpb_last"] < 0.0)
    wins_sel = sum(1 for p in pairs if p["delta_val_bpb_selected"] < 0.0)
    mean_d_last = round(float(np.mean([p["delta_val_bpb_last"] for p in pairs])), 6)
    mean_d_sel = round(float(np.mean([p["delta_val_bpb_selected"] for p in pairs])), 6)
    mean_d_le16 = round(float(np.mean([p["delta_copy_le16_selected"] for p in pairs])), 6)
    mean_d_17_48 = round(float(np.mean([p["delta_copy_17_48_selected"] for p in pairs])), 6)
    mean_d_gt48 = round(float(np.mean([p["delta_copy_gt48_selected"] for p in pairs])), 6)
    mean_d_nov = round(float(np.mean([p["delta_novel_selected"] for p in pairs])), 6)
    passed = (not args.smoke) and (wins_sel == n_p) and (mean_d_sel < 0.0)

    out_obj = {
        "experiment": "sr-48/inkling2-block-full32k",
        "issue": "ca8206d",
        "smoke": bool(args.smoke),
        "audit_counts": dict(_AUDIT_COUNTS),
        "streams": stream_infos,
        "summary": {
            "n_pairs": n_p,
            "steps": args.steps,
            "wins_last": f"{wins_last}/{n_p}",
            "wins_selected": f"{wins_sel}/{n_p}",
            "mean_delta_val_bpb_last": mean_d_last,
            "mean_delta_val_bpb_selected": mean_d_sel,
            "mean_delta_copy_le16_selected": mean_d_le16,
            "mean_delta_copy_17_48_selected": mean_d_17_48,
            "mean_delta_copy_gt48_selected": mean_d_gt48,
            "mean_delta_novel_selected": mean_d_nov,
            "passed_4of4_gate": passed,
        },
        "pairs": pairs,
    }
    out_file = ROOT / ("smoke_crossover.json" if args.smoke else "discovery_2x2.json")
    with out_file.open("w", encoding="utf-8") as f:
        json.dump(out_obj, f, indent=2)
    print(
        f"[summary] n={n_p} mean_d_last={mean_d_last:+.6f} mean_d_sel={mean_d_sel:+.6f} "
        f"copy>48={mean_d_gt48:+.6f} wins_last={wins_last}/{n_p} wins_sel={wins_sel}/{n_p} "
        f"passed={passed} saved={out_file}",
        flush=True,
    )


if __name__ == "__main__":
    main()
