"""Preregistered 2x2 (data_seed x init_seed) CPU crossover for GlobAV (#a120474).

Strictly uses /data/train only, enforced by sys.addaudithook before any imports
touching filesystem paths. Runs matched 250-step fits of Control vs GlobAV Treatment
at 1/32 geometric window scale:
  layers=8, hidden=256, mlp_dim=768, heads=4, kv_heads=4, gate_groups=2,
  head_dim=64, rope_dim=32, seq_len=1024, batch=1, window_schedule=(32,64,128,-1),
  target_vocab=8192, source_token_budget=16_000_000 (~352 sessions: 48 val + 24 fit + ~280 train).
"""
import sys
from pathlib import Path

_AUDIT_COUNTS = {'train_ops': 0, 'blocked': 0}


def _install_audit_guard():
    data_root = Path('/data')
    dev_prefix = '/data/dev'
    judge_prefix = '/workspace/out/judge'

    def _check_path(event: str, raw):
        if raw is None or isinstance(raw, int):
            return
        try:
            s = os.fspath(raw)
        except TypeError:
            return
        if isinstance(s, bytes):
            s = s.decode('utf-8', 'surrogateescape')
        norm = os.path.normpath(s)
        if norm == dev_prefix or norm.startswith(dev_prefix + '/') or '/data/dev' in norm:
            _AUDIT_COUNTS['blocked'] += 1
            raise RuntimeError(f'AUDIT VIOLATION ({event}): forbidden dev access {norm!r}')
        if norm == judge_prefix or norm.startswith(judge_prefix + '/'):
            _AUDIT_COUNTS['blocked'] += 1
            raise RuntimeError(f'AUDIT VIOLATION ({event}): forbidden judge access {norm!r}')
        if event in ('os.listdir', 'os.scandir') and norm == str(data_root):
            _AUDIT_COUNTS['blocked'] += 1
            raise RuntimeError(f'AUDIT VIOLATION ({event}): forbidden parent /data listing')
        if norm.startswith('/data/train') or norm.startswith('/data/tokenizer'):
            _AUDIT_COUNTS['train_ops'] += 1

    def _hook(event, args):
        if event == 'open' and args:
            _check_path(event, args[0])
        elif event in ('os.listdir', 'os.scandir', 'os.stat', 'os.lstat') and args:
            _check_path(event, args[0])

    sys.addaudithook(_hook)


import os  # noqa: E402
_install_audit_guard()

import argparse  # noqa: E402
import collections  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
import hashlib  # noqa: E402
from importlib.util import module_from_spec, spec_from_file_location  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import multiprocessing  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

ROOT = Path(__file__).resolve().parent
CONTROL_DIR = ROOT / 'control'


def _load_pkg_modules(src_dir: Path, tag: str):
    """Load isolated module namespace from src_dir (`control` or `treatment`)."""
    sys.path.insert(0, str(src_dir))
    try:
        mods = {}
        for base in ('triton_kernels', 'lexical', 'cuda_kernels', 'model', 'optim_zero1', 'train'):
            spec = spec_from_file_location(base, src_dir / f'{base}.py')
            mod = module_from_spec(spec)
            sys.modules[base] = mod
            spec.loader.exec_module(mod)
            mods[base] = mod
        return mods
    finally:
        if sys.path and sys.path[0] == str(src_dir):
            sys.path.pop(0)


def prepare_stream(data_seed: int, stream_dir: Path, setup_workers: int = 16) -> dict:
    """Prepare one deterministic /data/train stream + strict repo/prompt-disjoint fit & val panels."""
    stream_dir.mkdir(parents=True, exist_ok=False)
    mods = _load_pkg_modules(CONTROL_DIR, f'prep_{data_seed}')
    T = mods['train']

    argv_backup = list(sys.argv)
    try:
        sys.argv = [
            str(CONTROL_DIR / 'train.py'),
            '--data', '/data',
            '--out', str(stream_dir / '_unused_out'),
            '--seed', str(data_seed),
            '--source_token_budget', '16000000',
            '--target_vocab', '8192',
            '--tok_fit_docs', '512',
            '--tok_fit_slice_toks', '4096',
            '--seq_len', '1024',
            '--batch', '1',
            '--holdout_docs', '72',
            '--val_holdout_docs', '48',
            '--use_swa', '1',
            '--setup_workers', str(setup_workers),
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
        repos = meta[1] if meta is not None else ([''] * n)
        rc = collections.Counter(r for r in repos if r)
        pc = collections.Counter(int(x) for x in prompt_hashes)

        # Tier 1: singleton-repo AND singleton-prompt docs with non-empty repo metadata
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
        assert len(val_docs) == k_val, f'expected {k_val} val_docs, got {len(val_docs)}'
        assert len(fit_docs) == k_selection, f'expected {k_selection} fit_docs, got {len(fit_docs)}'

        ban_repos = val_repos | fit_repos
        ban_phs = val_phs | fit_phs

        # Strictly exclude ALL documents sharing any heldout repo or prompt hash!
        train_excl = set(val_docs) | set(fit_docs)
        for i in range(n):
            if (repos[i] and repos[i] in ban_repos) or (int(prompt_hashes[i]) in ban_phs):
                train_excl.add(i)

        train_repos = {repos[i] for i in range(n) if i not in train_excl and repos[i]}
        train_phs = {int(prompt_hashes[i]) for i in range(n) if i not in train_excl}
        assert len(val_repos & train_repos) == 0, f'repo leak: {val_repos & train_repos}'
        assert len(val_repos & fit_repos) == 0, f'fit/val repo leak: {val_repos & fit_repos}'
        assert len(val_phs & train_phs) == 0, 'prompt hash leak into train'
        assert len(val_phs & fit_phs) == 0, 'prompt hash leak into fit'

        captured['n_val_docs'] = len(val_docs)
        captured['n_fit_docs'] = len(fit_docs)
        captured['val_docs'] = val_docs
        captured['fit_docs'] = fit_docs
        captured['n_val_repos'] = len(val_repos)
        captured['n_fit_repos'] = len(fit_repos)
        captured['n_train_repos'] = len(train_repos)
        captured['n_train_docs'] = n - len(train_excl)
        captured['n_total_docs'] = n
        return fit_docs, val_docs, train_excl

    T.split_and_guard_holdout_docs = _strict_split_and_guard
    t0 = time.perf_counter()
    T.prepare(args, stream_dir)
    prep_s = time.perf_counter() - t0

    # Decode and persist unseen val_docs texts strictly from /data/train
    train_dir = Path('/data/train')
    src_toks, src_offs = T.load_source_tokens(train_dir)
    src_dec = T.SourceDecoder(Path('/data/tokenizer/tokenizer.json'))
    doc_ids = T.source_docs(src_offs, args.source_token_budget, args.seed)
    val_texts = [
        src_dec.decode_body(src_toks, *map(int, src_offs[doc_ids[i]]))[0]
        for i in captured['val_docs']
    ]
    with (stream_dir / 'val.json').open('w', encoding='utf-8') as f:
        json.dump(val_texts, f)

    val_sha = hashlib.sha256((stream_dir / 'val.json').read_bytes()).hexdigest()
    tok_sha = hashlib.sha256((stream_dir / 'custom_tok.json').read_bytes()).hexdigest()
    meta_info = {
        'data_seed': data_seed,
        'prep_seconds': round(prep_s, 3),
        'tokenizer_sha256': tok_sha,
        'val_json_sha256': val_sha,
        'n_val_docs': captured['n_val_docs'],
        'n_fit_docs': captured['n_fit_docs'],
        'n_val_repos': captured['n_val_repos'],
        'n_fit_repos': captured['n_fit_repos'],
        'n_train_repos': captured['n_train_repos'],
        'n_train_docs': captured['n_train_docs'],
        'n_total_docs': captured['n_total_docs'],
    }
    with (stream_dir / 'stream_meta.json').open('w', encoding='utf-8') as f:
        json.dump(meta_info, f, indent=2, sort_keys=True)
    return meta_info


def build_val_windows(T_mod, ctok, holdout_texts: list, seq_len: int = 1024, max_wins: int = 48):
    """Exact byte-level <tool_args> sliding windows (seq_len=1024, stride=512, max_wins=48) + antecedent distance cat."""
    w_helper = ctok
    n_docs = len(holdout_texts)
    doc_bytes_np = np.zeros((n_docs,), dtype=np.float64)
    win_specs = []
    S = max(1, seq_len // 2)
    min_doc_toks = 128

    for d_idx, text in enumerate(holdout_texts):
        if not text:
            continue
        ids_list = w_helper.encode(text)
        if len(ids_list) <= min_doc_toks:
            continue
        offs_list = w_helper.token_offsets(text)
        asst_sp = T_mod.assistant_spans(text)
        tc_sp = T_mod.tool_call_spans(text, asst_sp)
        a_spans = T_mod.tool_args_spans(text, tc_sp)
        if not a_spans or not offs_list:
            continue
        offs_np = np.asarray(offs_list, dtype=np.int64)
        a_mask = T_mod.model_output_mask(text, offs_np, a_spans)
        lo, prev, w_cnt, last_hi = 0, 0, 0, 0
        n_tok = len(ids_list)
        doc_wins = []
        while lo < n_tok and w_cnt < max_wins:
            hi = min(lo + seq_len, n_tok)
            sf = max(1, prev - lo)
            win_ids_list = ids_list[lo:hi]
            win_mask_np = a_mask[lo:hi]
            if len(win_ids_list) > sf and bool(win_mask_np[sf:].any()):
                L_w = len(win_ids_list)
                last_seen = {}
                for t_pre in range(sf):
                    last_seen[win_ids_list[t_pre]] = t_pre
                sel_q_idx = []
                sel_tgt = []
                sel_bytes = []
                sel_dcat = []
                for t_loc in range(sf, L_w):
                    tok_id = win_ids_list[t_loc]
                    prev_t = last_seen.get(tok_id)
                    if win_mask_np[t_loc]:
                        g_t = lo + t_loc
                        b_len = len(text[int(offs_np[g_t, 0]):int(offs_np[g_t, 1])].encode('utf-8'))
                        if prev_t is not None and (t_loc - prev_t) <= 128:
                            dc = 0  # local copy (<=128, inside L6 window)
                        elif prev_t is not None:
                            dc = 1  # distant copy (129..1023, blind to L4..L6 local windows!)
                        else:
                            dc = 2  # novel in window
                        sel_q_idx.append(t_loc - 1)
                        sel_tgt.append(tok_id)
                        sel_bytes.append(float(b_len))
                        sel_dcat.append(dc)
                    last_seen[tok_id] = t_loc
                if sel_tgt:
                    doc_wins.append((
                        d_idx,
                        win_ids_list,
                        np.asarray(sel_q_idx, dtype=np.int64),
                        np.asarray(sel_tgt, dtype=np.int64),
                        np.asarray(sel_bytes, dtype=np.float64),
                        np.asarray(sel_dcat, dtype=np.int8),
                    ))
            last_hi = hi
            w_cnt += 1
            if hi == n_tok:
                break
            prev = hi
            lo += S
        if not doc_wins:
            continue
        if last_hi < n_tok:
            char_hi = int(offs_np[last_hi - 1, 1])
            clipped_spans = [(a, min(b, char_hi)) for (a, b) in a_spans if a < char_hi]
            a_bytes = T_mod.span_bytes(text, clipped_spans)
        else:
            a_bytes = T_mod.span_bytes(text, a_spans)
        if a_bytes <= 0:
            continue
        doc_bytes_np[d_idx] = float(a_bytes)
        win_specs.extend(doc_wins)
    return doc_bytes_np, win_specs


@torch.no_grad()
def eval_val_panel(M_mod, model, doc_bytes_np: np.ndarray, win_specs: list, seq_len: int, device: torch.device) -> dict:
    """Batched exact <tool_args> AgenticBPB overall + 3-way antecedent distance split (<=128, >128, novel)."""
    total_bytes = float(doc_bytes_np[doc_bytes_np > 0].sum())
    assert total_bytes > 0, 'empty validation tool_args bytes'
    r_dim = int(model.c.get('rope_dim', model.c['head_dim'] // 2))
    rope_cos, rope_sin = M_mod.rope_tables(seq_len, r_dim, model.c['rope_theta'], device)
    eos_id = int(model.c['eos_id'])
    eot_id_h = int(model.c['eot_id'])
    W_fp32 = model.lm_head.weight.detach().float()
    ln2 = math.log(2.0)

    by_len = collections.defaultdict(list)
    for w in win_specs:
        by_len[len(w[1])].append(w)

    total_bits = 0.0
    cat_bits = [0.0, 0.0, 0.0]
    cat_bytes = [0.0, 0.0, 0.0]
    cat_toks = [0, 0, 0]

    B_eval = 16
    for L_w, grp in sorted(by_len.items(), reverse=True):
        for b0 in range(0, len(grp), B_eval):
            chunk = grp[b0:b0 + B_eval]
            B_c = len(chunk)
            ids_2d = torch.tensor([w[1] for w in chunk], dtype=torch.long, device=device)
            cu_r, mx_r, pos_r, dk_r = M_mod.doc_boundaries_and_pos(ids_2d, eos_id=eos_id)
            cos_r = rope_cos.index_select(0, pos_r)
            sin_r = rope_sin.index_select(0, pos_r)
            ids_1d = ids_2d.reshape(-1)
            log_pos_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
            sink_r = (~dk_r) | (ids_1d == eot_id_h) if eot_id_h >= 0 else (~dk_r)
            h_st = model.hidden(
                ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, int(mx_r)),
                log_pos=log_pos_r, sink_local=sink_r,
            )

            flat_q_idx = np.concatenate([w[2] + row_i * L_w for row_i, w in enumerate(chunk)])
            flat_tgt = np.concatenate([w[3] for w in chunk])
            flat_bytes = np.concatenate([w[4] for w in chunk])
            flat_dcat = np.concatenate([w[5] for w in chunk])

            q_idx_t = torch.from_numpy(flat_q_idx).to(device=device, dtype=torch.long)
            tgt_t = torch.from_numpy(flat_tgt).to(device=device, dtype=torch.long)
            logits_sel = torch.mm(h_st.index_select(0, q_idx_t).float(), W_fp32.t())
            tok_nll_bits = (F.cross_entropy(logits_sel, tgt_t, reduction='none').double() / ln2).cpu().numpy()

            total_bits += float(tok_nll_bits.sum())
            for c_i in (0, 1, 2):
                m_c = (flat_dcat == c_i)
                if m_c.any():
                    cat_bits[c_i] += float(tok_nll_bits[m_c].sum())
                    cat_bytes[c_i] += float(flat_bytes[m_c].sum())
                    cat_toks[c_i] += int(m_c.sum())

    return {
        'val_bpb': round(total_bits / total_bytes, 6),
        'total_bytes': int(round(total_bytes)),
        'n_windows': len(win_specs),
        'local_copy_le128_bpb': round(cat_bits[0] / max(1.0, cat_bytes[0]), 6),
        'local_copy_le128_toks': cat_toks[0],
        'distant_copy_gt128_bpb': round(cat_bits[1] / max(1.0, cat_bytes[1]), 6),
        'distant_copy_gt128_toks': cat_toks[1],
        'novel_in_win_bpb': round(cat_bits[2] / max(1.0, cat_bytes[2]), 6),
        'novel_in_win_toks': cat_toks[2],
    }


def _install_fast_cpu_sdpa(M_mod):
    """Bit-exact batched CPU SDPA when all segments in cu_seqlens share uniform length L_u."""
    orig_sdpa = M_mod._sdpa_varlen_fallback
    mask_cache = {}

    def _fast_sdpa(q, k, v, cu_seqlens, window: int):
        N, H, hd = q.shape
        n_seg = cu_seqlens.numel() - 1
        if n_seg > 1 and N % n_seg == 0:
            L_u = N // n_seg
            cu_list = cu_seqlens.tolist()
            if all(cu_list[i + 1] - cu_list[i] == L_u for i in range(n_seg)):
                qb = q.view(n_seg, L_u, H, hd).transpose(1, 2).float()
                kb = k.view(n_seg, L_u, k.shape[1], hd).transpose(1, 2).float()
                vb = v.view(n_seg, L_u, v.shape[1], hd).transpose(1, 2).float()
                eg = H != k.shape[1]
                if window < 0 or window >= L_u:
                    yb = F.scaled_dot_product_attention(qb, kb, vb, is_causal=True, enable_gqa=eg)
                else:
                    mk = mask_cache.get((L_u, window))
                    if mk is None:
                        idx = torch.arange(L_u, device=q.device)
                        mk = (idx[None, :] <= idx[:, None]) & ((idx[:, None] - idx[None, :]) <= window)
                        mask_cache[(L_u, window)] = mk
                    yb = F.scaled_dot_product_attention(qb, kb, vb, attn_mask=mk, enable_gqa=eg)
                return yb.transpose(1, 2).reshape(N, H, hd).to(q.dtype)
        return orig_sdpa(q, k, v, cu_seqlens, window)

    M_mod._sdpa_varlen_fallback = _fast_sdpa


def run_single_fit(task: tuple) -> dict:
    """Run one matched training + SWA + unseen-repo val_panel evaluation using exact train.py step logic."""
    arm, data_seed, init_seed, stream_dir_str, treat_dir_str, num_threads, steps = task
    os.environ['OMP_NUM_THREADS'] = str(num_threads)
    os.environ['MKL_NUM_THREADS'] = str(num_threads)
    torch.set_num_threads(num_threads)
    device = torch.device('cpu')

    src_dir = CONTROL_DIR if arm == 'control' else Path(treat_dir_str)
    stream_dir = Path(stream_dir_str)
    mods = _load_pkg_modules(src_dir, f'{arm}_{data_seed}_{init_seed}')
    M, OZ, CK, T, lexical = (
        mods['model'], mods['optim_zero1'], mods['cuda_kernels'], mods['train'], mods['lexical']
    )
    _install_fast_cpu_sdpa(M)

    warmup_steps = min(25, max(1, steps // 10))
    argv_backup = list(sys.argv)
    try:
        sys.argv = [
            str(src_dir / 'train.py'),
            '--data', '/data',
            '--out', '/tmp/_unused',
            '--seed', str(init_seed),
            '--layers', '8',
            '--hidden', '256',
            '--mlp_dim', '768',
            '--heads', '4',
            '--kv_heads', '4',
            '--gate_groups', '2',
            '--head_dim', '64',
            '--rope_dim', '32',
            '--seq_len', '1024',
            '--batch', '1',
            '--window_schedule', '32,64,128,-1',
            '--prog_3stage', '0',
            '--stage3_double_batch', '0',
            '--use_holo', '0',
            '--use_ctw_isocopy', '1',
            '--use_lexmix_v', '1',
            '--use_recency', '1',
            '--unet_skips', '1',
            '--global_shift_nope', '1',
            '--use_surface_emb', '1',
            '--orphan_damp_win', '128',
            '--ctx_warmup', '16',
            '--mtp_cap', '256',
            '--ce_chunk', '1024',
            '--smem_ce', '0',
            '--compile', '0',
            '--max_steps', str(steps),
            '--warmup_steps', str(warmup_steps),
            '--wsd_decay', '0.25',
            '--use_swa', '1',
            '--swa_start', '0.75',
            '--swa_count_target', '12',
        ]
        args = T.parse()
    finally:
        sys.argv = argv_backup

    t_start = time.perf_counter()
    ctok = M.CopyTikTok.load(str(stream_dir / 'custom_tok.json'))
    tagger = T.ToolArgsTokenTagger(ctok)
    toks = np.memmap(stream_dir / 'tok.u16', dtype=np.uint16, mode='r')
    cats_mmap = np.memmap(stream_dir / 'cat.u8', dtype=np.uint8, mode='r')
    batch_seed = data_seed * 10000 + init_seed
    with np.load(stream_dir / 'plan.npz', allow_pickle=False) as plan:
        offs, sess_hashes, shard_of = (plan[k] for k in ('offs', 'sessions', 'shards'))
        eff_shards = int(plan['num_shards'])
        resampler = T.GoldenEpochResampler(plan['p_inc'], plan['repos'], set(plan['excluded']), seed=batch_seed + 777)
    with (stream_dir / 'swa.json').open(encoding='utf-8') as f:
        swa_holdout = json.load(f)
    with (stream_dir / 'val.json').open(encoding='utf-8') as f:
        val_holdout = json.load(f)

    _, w_tc_shell, w_reply, anneal_min = T.probe_corpus_adaptation(cats_mmap, offs, args)
    torch.manual_seed(init_seed)
    T_final, B_final = 1024, 1
    max_local_toks = T_final * B_final

    win_sched = [int(x.strip()) for x in args.window_schedule.split(',') if x.strip()]
    holo_gammas = tuple(float(x.strip()) for x in args.holo_gammas.split(',') if x.strip())
    layer_windows = [
        -1 if (int(win_sched[l_i % len(win_sched)]) < 0 or l_i == args.layers - 1) else int(win_sched[l_i % len(win_sched)])
        for l_i in range(args.layers)
    ]

    def pack_fn(T_stage: int, ep: int):
        cw = min(int(args.ctx_warmup), T_stage // 4)
        return T.pack_epoch_sharded_bins(
            offs, T_stage, shard_of, eff_shards, resampler, sess_hashes,
            one_win_per_sess=bool(args.one_win_per_sess),
            ctx_warmup=cw,
            epoch=ep,
            layer_windows=layer_windows,
        )

    epoch_cache = {(T_final, 0): pack_fn(T_final, 0)}
    eot_id_tok = ctok.token_to_id('<|eot_id|>')
    eot_id = -1 if eot_id_tok is None else int(eot_id_tok)
    mcfg = dict(
        M.CONFIG,
        vocab=ctok.vocab_size,
        bos_id=ctok.bos_id,
        eos_id=ctok.eos_id,
        eot_id=eot_id,
        layers=args.layers,
        hidden=args.hidden,
        mlp_dim=args.mlp_dim,
        heads=args.heads,
        kv_heads=args.kv_heads,
        gate_groups=args.gate_groups,
        head_dim=args.head_dim,
        rope_dim=args.rope_dim,
        seq_len=T_final,
        short_window=args.short_window,
        window_pattern=args.window_pattern,
        window_schedule=win_sched,
        rope_theta=args.rope_theta,
        unet_skips=bool(args.unet_skips),
        global_shift_nope=bool(args.global_shift_nope),
        diag_beta_low=args.diag_beta_low,
        diag_beta_high=args.diag_beta_high,
        use_ctw_isocopy=bool(args.use_ctw_isocopy),
        use_holo=bool(args.use_holo),
        use_lexmix_v=bool(args.use_lexmix_v),
        use_ssmax=bool(args.use_ssmax),
        use_recency=bool(args.use_recency),
        use_lexsym_init=bool(args.use_lexsym_init),
        s_iso_init=float(args.s_iso_init),
        ctw0_diag_init=float(args.ctw0_diag_init),
        ctw0_bias_init=float(args.ctw0_bias_init),
        holo_gammas=holo_gammas,
        atom_init=float(args.atom_init),
    )
    model = M.MHGAU(mcfg).to(device)
    model.reset_parameters(init_seed)
    if args.use_surface_emb:
        spec_ids = list(ctok.special_tokens.values())
        model.surface_rows = lexical.surface_rows(ctok.pb, tagger.canon_lut, spec_ids).to(device)

    opt = OZ.ShardedSplitMuonH(
        model, rank=0, world=1, horizon_b2=bool(args.horizon_b2), mom_warm_steps=40, wd_emb=float(args.wd_emb)
    )
    rope_cos, rope_sin = M.rope_tables(T_final, args.rope_dim, args.rope_theta, device)

    use_mtp = (args.mtp2_weight > 0.0 or args.mtp3_weight > 0.0) and int(args.mtp_cap) > 0
    mtp_cap = min(int(args.mtp_cap), max_local_toks)
    if use_mtp:
        mtp_mod = T.ToolCallMTPAdapter(args.hidden, eps=mcfg['eps']).to(device)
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
        mtp_ws = CK.DenseBF16CEWorkspace(chunk=mtp_cap, vocab=ctok.vocab_size, hidden=args.hidden, device=device, world=1, alloc_wgrad=False)
        mtp_zero_amask = torch.zeros(mtp_cap, dtype=torch.float32, device=device)
    else:
        mtp_mod = mtp_opt = mtp_ws = mtp_zero_amask = mtp_flat_buf = mtp_flat_views = None
        mtp_params = []

    # Exact LUTs and aux schedules from control/train.py lines 2200-2278
    orphan_sc = float(args.orphan_scale)
    w_dead_lut = torch.tensor([args.w_tool, 0.0, 0.0, args.w_think, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_ctx_lut = torch.tensor([0.0, args.w_sys, args.w_user, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_src_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_copy_src, 0.0], dtype=torch.float32, device=device)
    w_synth_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_copy_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, orphan_sc], dtype=torch.float32, device=device)
    mtp_cat_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0, orphan_sc], dtype=torch.float32, device=device)
    conj_cat_lut = torch.tensor([True, False, True, True, False, False, True, True, True, True], dtype=torch.bool, device=device)
    phi_lut_gpu = torch.from_numpy(tagger.phi_arr).to(device=device, dtype=torch.long)
    has_conj_vocab = (int(np.sum(tagger.phi_arr >= 0)) > 0) and (args.beta_conj_max > 0.0)

    ce_chunk_eff = min(int(args.ce_chunk), max_local_toks)
    ce_ws = CK.DenseBF16CEWorkspace(chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=args.hidden, device=device, world=1)
    args_stats_out = [torch.zeros((), dtype=torch.float32, device=device), torch.zeros((), dtype=torch.float32, device=device)]
    base_scale = (512.0 / args.hidden) ** 0.5 * args.lr_mult
    peak_lr = 0.02 * base_scale
    peak_adam_lr = 0.008 * base_scale
    peak_mtp_lr = 0.003 * base_scale
    head_works = []
    anneal_min_dead = 1.0 if anneal_min >= 0.999 else 0.25
    anneal_min_src = 1.0 if anneal_min >= 0.999 else 0.50

    def compute_aux_schedules(t_frac: float):
        if t_frac <= args.anneal_start:
            af_dead = 1.0
            af_src = 1.0
        else:
            a_prog = min(1.0, max(0.0, (t_frac - args.anneal_start) / max(1e-6, 1.0 - args.anneal_start)))
            af_dead = 1.0 - (1.0 - anneal_min_dead) * a_prog
            af_src = 1.0 - (1.0 - anneal_min_src) * a_prog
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
        lam2_cur = (args.mtp2_weight * stg12_scale) if use_mtp else 0.0
        lam3_cur = (args.mtp3_weight * stg12_scale) if use_mtp else 0.0
        return af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur

    loader = T.StageLoader(
        toks, cats_mmap, offs, T_final, B_final, 0, 1, batch_seed + 1000,
        ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
        orphan_damp_win=args.orphan_damp_win, start_ep=0, start_frac=0.0,
    )
    snapshots = T.swa_updates(args.max_steps, args.swa_start, args.swa_count_target)
    torch.manual_seed(init_seed + 10000)

    step1_loss = None
    step1_ids_sha = None
    final_loss = None
    final_ids_sha = None

    try:
        for step in range(1, args.max_steps + 1):
            batch_cur = loader.next(device)
            ids, cu, mx, pos_ids, doc_keep, tgt, cat_tgt, valid = batch_cur
            if step in (1, args.max_steps):
                h_ids = hashlib.sha256(ids.detach().cpu().numpy().astype('<i8', copy=False).tobytes()).hexdigest()
                if step == 1:
                    step1_ids_sha = h_ids
                if step == args.max_steps:
                    final_ids_sha = h_ids

            t_frac_cur = (step - 0.5) / args.max_steps
            lr_cur, af_cur, mom_cd_cur = T.update_wsd_schedule(
                step=step, t_frac=t_frac_cur, peak_lr=peak_lr, warmup_steps=args.warmup_steps,
                wsd_decay=args.wsd_decay, min_lr_frac=args.min_lr_frac, anneal_start=args.anneal_start,
                anneal_min=anneal_min, mom_cooldown=bool(args.mom_cooldown), batch_mult=1.0,
                stage_steps=step, crit_batch_exp=args.crit_batch_exp, sde_ramp_steps=args.sde_ramp_steps,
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

            mtp_active = use_mtp and (lam2_cur > 0.0 or lam3_cur > 0.0)
            idx2 = idx3 = w2_sel = w3_sel = None
            w2_sum = torch.zeros((), dtype=torch.float32, device=device)
            w3_sum = torch.zeros((), dtype=torch.float32, device=device)
            if mtp_active:
                N_loc = valid.shape[0]
                if lam2_cur > 0.0 and N_loc >= 2:
                    valid2 = valid[:-1] & valid[1:]
                    w2_cand = mtp_cat_lut.index_select(0, cat_idx[1:]) * valid2.to(torch.float32)
                    w2_sel, idx2 = T.stable_first_k(w2_cand, min(mtp_cap, N_loc - 1))
                    w2_sum = w2_sel.sum()
                if lam3_cur > 0.0 and N_loc >= 3:
                    valid3 = valid[:-2] & valid[1:-1] & valid[2:]
                    w3_cand = mtp_cat_lut.index_select(0, cat_idx[2:]) * valid3.to(torch.float32)
                    w3_sel, idx3 = T.stable_first_k(w3_cand, min(mtp_cap, N_loc - 2))
                    w3_sum = w3_sel.sum()

            w_stats = torch.stack([w_tot.sum(), w2_sum, w3_sum])
            cos = rope_cos.index_select(0, pos_ids)
            sin = rope_sin.index_select(0, pos_ids)
            log_pos = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
            sink_local = (~doc_keep) | (ids == eot_id) if eot_id >= 0 else (~doc_keep)

            opt.zero_grads()
            if mtp_flat_buf is not None:
                mtp_flat_buf.zero_()
                for fv, p in zip(mtp_flat_views, mtp_params):
                    if p.grad is not fv:
                        p.grad = fv
            head_works.clear()

            h = model.hidden(ids, cos, sin, doc_keep, cu, mx, log_pos=log_pos, sink_local=sink_local)
            h_ce = (
                F.dropout(h, p=float(args.head_dropout), training=True)
                if (float(args.head_dropout) > 0.0 and lr_cur > 0.0 and t_frac_cur < 0.90)
                else h
            )
            loss_main = CK.FusedDenseBF16CE.apply(
                h_ce, opt.head_act, tgt, w_tot, a_mask, w_stats[0], None, 1.0,
                ce_ws, opt.g_head_sh, head_works, args_stats_out, conj_tgt, beta_conj_cur, True,
            )
            total_loss = loss_main
            if mtp_active:
                W_det = opt.head_act.detach()
                if lam2_cur > 0.0 and idx2 is not None and idx2.numel() > 0:
                    m2 = idx2.numel()
                    h2_in = h.index_select(0, idx2)
                    with torch.no_grad():
                        e1_2 = model.embed_tokens(tgt.index_select(0, idx2)).detach()
                    z2 = mtp_mod.head2(h2_in, e1_2)
                    tgt2 = tgt.index_select(0, idx2 + 1)
                    loss2 = CK.FusedDenseBF16CE.apply(
                        z2, W_det, tgt2, w2_sel, mtp_zero_amask[:m2], w_stats[1], None, 8.0,
                        mtp_ws, None, None, None, None, 0.0, False,
                    )
                    total_loss = total_loss + lam2_cur * loss2
                if lam3_cur > 0.0 and idx3 is not None and idx3.numel() > 0:
                    m3 = idx3.numel()
                    h3_in = h.index_select(0, idx3)
                    with torch.no_grad():
                        e1_3 = model.embed_tokens(tgt.index_select(0, idx3)).detach()
                        e2_3 = model.embed_tokens(tgt.index_select(0, idx3 + 1)).detach()
                    z3 = mtp_mod.head3(h3_in, e1_3, e2_3)
                    tgt3 = tgt.index_select(0, idx3 + 2)
                    loss3 = CK.FusedDenseBF16CE.apply(
                        z3, W_det, tgt3, w3_sel, mtp_zero_amask[:m3], w_stats[2], None, 8.0,
                        mtp_ws, None, None, None, None, 0.0, False,
                    )
                    total_loss = total_loss + lam3_cur * loss3

            total_loss.backward()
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
            if mtp_active and lr_cur > 0.0:
                mtp_norm = mtp_flat_buf.norm()
                mtp_flat_buf.mul_(torch.clamp(1.0 / mtp_norm.clamp(min=1e-12), max=1.0))
                mtp_lr = peak_mtp_lr * (lr_cur / max(1e-12, peak_lr))
                for grp in mtp_opt.param_groups:
                    grp['lr'] = mtp_lr
                mtp_opt.step()
            opt.sync_fp32_to_model()

            if step == 1:
                step1_loss = round(float(loss_main.item()), 8)
            if step == args.max_steps:
                final_loss = round(float(loss_main.item()), 6)
            if step in snapshots:
                opt.accumulate_swa()
    finally:
        loader.stop()

    # Evaluate BOTH `last` (pre-SWA) and `selected` (post-SWA selection on fit_docs) on UNSEEN val_holdout!
    model.eval()
    doc_bytes_np, val_win_specs = build_val_windows(T, ctok, val_holdout, seq_len=T_final, max_wins=48)

    last_sd_copy = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if args.use_surface_emb:
        model.fold_surface_rows()
    val_last = eval_val_panel(M, model, doc_bytes_np, val_win_specs, T_final, device)

    # Restore pre-fold state with surface_rows intact for exact SWA selection on swa_holdout (`fit_docs`)
    model.load_state_dict(last_sd_copy)
    if args.use_surface_emb:
        spec_ids = list(ctok.special_tokens.values())
        model.surface_rows = lexical.surface_rows(ctok.pb, tagger.canon_lut, spec_ids).to(device)
    model.mark_weights_dirty()

    swa_info = T.select_swa_or_last(model, opt, ctok, swa_holdout, T_final, device, 0, 1, False)
    if args.use_surface_emb:
        model.fold_surface_rows()
    if str(swa_info.get('status', '')).startswith('kept_last') or swa_info.get('status') == 'selected_last':
        val_selected = dict(val_last)
    else:
        val_selected = eval_val_panel(M, model, doc_bytes_np, val_win_specs, T_final, device)

    glob_av_stats = None
    glob_av_last_stats = None
    if arm == 'treatment':
        glob_av_last_stats = {
            f'L{i}': [round(float(x), 5) for x in last_sd_copy[f'layers.{i}.glob_av_mix'].cpu().tolist()]
            for i in range(args.layers)
            if f'layers.{i}.glob_av_mix' in last_sd_copy
        }
        glob_av_stats = {
            f'L{i}': [round(float(x), 5) for x in model.layers[i].glob_av_mix.detach().cpu().tolist()]
            for i in range(args.layers)
            if getattr(model.layers[i], 'glob_av_mix', None) is not None
        }

    wall_s = round(time.perf_counter() - t_start, 2)
    return {
        'arm': arm,
        'data_seed': data_seed,
        'init_seed': init_seed,
        'steps': steps,
        'wall_seconds': wall_s,
        'step1_loss': step1_loss,
        'final_step_loss': final_loss,
        'step1_ids_sha256': step1_ids_sha,
        'final_ids_sha256': final_ids_sha,
        'swa_fit_selection': swa_info,
        'val_last': val_last,
        'val_selected': val_selected,
        'glob_av_mix_last': glob_av_last_stats,
        'glob_av_mix_selected': glob_av_stats,
        'audit_blocked': _AUDIT_COUNTS['blocked'],
    }


def run_crossover_grid(
    data_seeds, init_seeds, work_dir: Path, out_json: Path,
    threads_per_fit: int = 2, steps: int = 250, max_workers: int = 1,
):
    work_dir.mkdir(parents=True, exist_ok=True)
    treat_dir = work_dir / 'treatment_src'
    if treat_dir.exists():
        shutil.rmtree(treat_dir)
    subprocess.run([sys.executable, '-I', str(ROOT / 'make_treatment.py'), str(treat_dir)], check=True)

    stream_metas = {}
    for ds in data_seeds:
        s_dir = work_dir / f'stream_{ds}'
        if (s_dir / 'stream_meta.json').is_file():
            stream_metas[ds] = json.loads((s_dir / 'stream_meta.json').read_text(encoding='utf-8'))
            print(f'[prep] reusing cached stream_{ds}: {stream_metas[ds]}', flush=True)
        else:
            print(f'[prep] preparing /data/train stream for data_seed={ds} ...', flush=True)
            stream_metas[ds] = prepare_stream(ds, s_dir, setup_workers=16)
            print(f'[prep] done data_seed={ds}: {json.dumps(stream_metas[ds])}', flush=True)

    pairs = []
    ctx = multiprocessing.get_context('spawn')
    for ds in data_seeds:
        s_dir = str(work_dir / f'stream_{ds}')
        for iseed in init_seeds:
            print(
                f'[fit] starting matched pair data_seed={ds} init_seed={iseed} steps={steps} '
                f'({max_workers} workers x {threads_per_fit} threads)...',
                flush=True,
            )
            tasks = [
                ('control', ds, iseed, s_dir, str(treat_dir), threads_per_fit, steps),
                ('treatment', ds, iseed, s_dir, str(treat_dir), threads_per_fit, steps),
            ]
            with ProcessPoolExecutor(max_workers=max_workers, mp_context=ctx) as ex:
                c_res, t_res = list(ex.map(run_single_fit, tasks))

            assert c_res['step1_ids_sha256'] == t_res['step1_ids_sha256'], 'step1 batch mismatch!'
            assert c_res['final_ids_sha256'] == t_res['final_ids_sha256'], 'final step batch mismatch!'
            assert c_res['step1_loss'] == t_res['step1_loss'], (
                f"step-0 equivalence violated: {c_res['step1_loss']} vs {t_res['step1_loss']}"
            )
            assert c_res['audit_blocked'] == 0 and t_res['audit_blocked'] == 0

            d_last = round(t_res['val_last']['val_bpb'] - c_res['val_last']['val_bpb'], 6)
            d_sel = round(t_res['val_selected']['val_bpb'] - c_res['val_selected']['val_bpb'], 6)
            d_loc_last = round(
                t_res['val_last']['local_copy_le128_bpb'] - c_res['val_last']['local_copy_le128_bpb'], 6
            )
            d_dist_last = round(
                t_res['val_last']['distant_copy_gt128_bpb'] - c_res['val_last']['distant_copy_gt128_bpb'], 6
            )
            d_nov_last = round(
                t_res['val_last']['novel_in_win_bpb'] - c_res['val_last']['novel_in_win_bpb'], 6
            )
            d_loc_sel = round(
                t_res['val_selected']['local_copy_le128_bpb'] - c_res['val_selected']['local_copy_le128_bpb'], 6
            )
            d_dist_sel = round(
                t_res['val_selected']['distant_copy_gt128_bpb'] - c_res['val_selected']['distant_copy_gt128_bpb'], 6
            )
            d_nov_sel = round(
                t_res['val_selected']['novel_in_win_bpb'] - c_res['val_selected']['novel_in_win_bpb'], 6
            )

            pair_row = {
                'data_seed': ds,
                'init_seed': iseed,
                'delta_val_bpb_last': d_last,
                'delta_val_bpb_selected': d_sel,
                'delta_local_copy_le128_last': d_loc_last,
                'delta_distant_copy_gt128_last': d_dist_last,
                'delta_novel_in_win_last': d_nov_last,
                'delta_local_copy_le128_selected': d_loc_sel,
                'delta_distant_copy_gt128_selected': d_dist_sel,
                'delta_novel_in_win_selected': d_nov_sel,
                'control': c_res,
                'treatment': t_res,
            }
            pairs.append(pair_row)
            print(
                f"[pair done] D={ds} S={iseed} ({c_res['wall_seconds']:.1f}s/{t_res['wall_seconds']:.1f}s) | "
                f"last: {c_res['val_last']['val_bpb']:.6f} -> {t_res['val_last']['val_bpb']:.6f} ({d_last:+.6f}) | "
                f"sel: {c_res['val_selected']['val_bpb']:.6f} -> {t_res['val_selected']['val_bpb']:.6f} ({d_sel:+.6f}) | "
                f"copy<=128(last): {d_loc_last:+.6f} | copy>128(last): {d_dist_last:+.6f} | novel(last): {d_nov_last:+.6f} | "
                f"mix_last={t_res['glob_av_mix_last']}",
                flush=True,
            )

            _write_summary(pairs, stream_metas, out_json, steps)

    return _write_summary(pairs, stream_metas, out_json, steps)


def _write_summary(pairs: list, stream_metas: dict, out_json: Path, steps: int = 250) -> dict:
    d_lasts = [p['delta_val_bpb_last'] for p in pairs]
    d_sels = [p['delta_val_bpb_selected'] for p in pairs]
    d_locs = [p['delta_local_copy_le128_last'] for p in pairs]
    d_dists = [p['delta_distant_copy_gt128_last'] for p in pairs]
    d_novs = [p['delta_novel_in_win_last'] for p in pairs]
    mean_last = round(float(np.mean(d_lasts)), 6) if d_lasts else None
    mean_sel = round(float(np.mean(d_sels)), 6) if d_sels else None
    wins_last = sum(1 for x in d_lasts if x < 0.0)
    wins_sel = sum(1 for x in d_sels if x < 0.0)
    passed_gate = (
        steps == 250
        and len(pairs) >= 4
        and mean_last is not None
        and mean_sel is not None
        and mean_last <= -0.0015
        and mean_sel <= -0.0015
        and wins_last >= 3
        and wins_sel >= 3
    )
    summary = {
        'issue': 'a120474',
        'steps': steps,
        'n_pairs_completed': len(pairs),
        'mean_delta_val_bpb_last': mean_last,
        'mean_delta_val_bpb_selected': mean_sel,
        'mean_delta_local_copy_le128_last': round(float(np.mean(d_locs)), 6) if d_locs else None,
        'mean_delta_distant_copy_gt128_last': round(float(np.mean(d_dists)), 6) if d_dists else None,
        'mean_delta_novel_in_win_last': round(float(np.mean(d_novs)), 6) if d_novs else None,
        'wins_last': f'{wins_last}/{len(pairs)}',
        'wins_selected': f'{wins_sel}/{len(pairs)}',
        'passed_discovery_gate': passed_gate,
        'audit_counts': dict(_AUDIT_COUNTS),
        'streams': {str(k): v for k, v in stream_metas.items()},
        'pairs': pairs,
    }
    out_json.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding='utf-8')
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_seeds', type=str, default='101,202')
    ap.add_argument('--init_seeds', type=str, default='11,22')
    ap.add_argument('--steps', type=int, default=250)
    ap.add_argument('--work_dir', type=Path, required=True)
    ap.add_argument('--out_json', type=Path, required=True)
    ap.add_argument('--threads_per_fit', type=int, default=2)
    ap.add_argument('--max_workers', type=int, default=1)
    a = ap.parse_args()
    ds = [int(x) for x in a.data_seeds.split(',') if x.strip()]
    is_ = [int(x) for x in a.init_seeds.split(',') if x.strip()]
    summary = run_crossover_grid(
        ds, is_, a.work_dir, a.out_json,
        threads_per_fit=a.threads_per_fit, steps=a.steps, max_workers=a.max_workers,
    )
    print(
        f"[summary] n={summary['n_pairs_completed']} mean_d_last={summary['mean_delta_val_bpb_last']} "
        f"mean_d_sel={summary['mean_delta_val_bpb_selected']} wins_last={summary['wins_last']} "
        f"wins_sel={summary['wins_selected']} passed={summary['passed_discovery_gate']}",
        flush=True,
    )


if __name__ == '__main__':
    main()
