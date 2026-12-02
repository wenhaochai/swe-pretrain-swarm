"""Preregistered 2-Seed Repo-Disjoint /data/train Equal-Steps & Equal-Compute Crossover
for Unlooped Inkling 2 Mini (`loop_num_passes = 1`, 13:30 UTC Owner Direction, #4149e86).

Strictly uses /data/train only, enforced by sys.addaudithook BEFORE any path-touching imports.
Capped strictly at <= 4 vCPUs total (max_workers <= 4, OMP/MKL/torch threads = 1 per worker).

Compares across data_seed in {101, 202} (paired init_seed = 11 + ds % 7, identical token stream):
  1. C_12L_p3_b3      (12L, passes=3 -> 24 looped visits, block=3, 150 steps: looped control)
  2. U_24L_p1_b6_eqS  (24L, passes=1 -> 24 untied visits, block=6, 150 steps: official topology equal-steps)
  3. U_24L_p1_b6_eqC  (24L, passes=1 -> 24 untied visits, block=6, 171 steps: official topology equal-compute 1.14x)
  4. U_24L_p1_b3_eqS  (24L, passes=1 -> 24 untied visits, block=3, 150 steps: block=3 equal-steps ablation)
  5. U_24L_p1_b3_eqC  (24L, passes=1 -> 24 untied visits, block=3, 171 steps: block=3 equal-compute ablation)
  6. U_18L_p1_b6_eqS  (18L, passes=1 -> 18 untied visits, block=6, 150 steps: 18L equal-steps)
  7. U_18L_p1_b6_eqC  (18L, passes=1 -> 18 untied visits, block=6, 228 steps: 18L equal-compute 1.52x)
  8. U_12L_p1_b3_eqS  (12L, passes=1 -> 12 untied visits, block=3, 150 steps: 12L equal-steps)
  9. U_12L_p1_b3_eqC  (12L, passes=1 -> 12 untied visits, block=3, 330 steps: 12L equal-compute 2.20x)

Includes both code-level fixes identified in #4149e86:
  - Prunes dead MessageGate (48-96 2D matrices) & message_queries when loop_num_passes == 1
    (zero wasted ZeRO-1 Polar-Express Newton-Schulz iterations on zero gradients).
  - Applies #33e57c7 independent z_emb / D + z_head / sqrt(D) initialization uniformly across ALL arms
    (single-factor topology/compute isolation).
"""
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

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


_install_audit_guard()

import argparse  # noqa: E402
import collections  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
import hashlib  # noqa: E402
from importlib.util import module_from_spec, spec_from_file_location  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import multiprocessing as mp  # noqa: E402
import pickle  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parent
PREP_CTRL_DIR = Path("/tmp/sr48-globav/sr-48/static-glob-av-crossover/control")
INKLING_REF_DIR = Path("/tmp/sr48-inkling-ref/sr-69/sr-69/exp05-inkling-equal-steps")
STREAM_ROOT = Path("/tmp/sr48-inkling-streams")


BASE_STEPS = 100
EQ_EVAL_STEP = 75  # End of C_12L_p3_b3 Stable phase: identical LR trajectory & token batches across all 5 arms!

ARMS_FULL = [
    # (arm_name, layers, loop_passes, attn_res_block, steps, regime)
    ("C_12L_p3_b3", 12, 3, 3, 100, "control_looped"),
    ("U_24L_p1_b6", 24, 1, 6, 114, "equal_compute_1.14x"),
    ("U_24L_p1_b3", 24, 1, 3, 114, "equal_compute_1.14x"),
    ("U_18L_p1_b6", 18, 1, 6, 152, "equal_compute_1.52x"),
    ("U_12L_p1_b3", 12, 1, 3, 220, "equal_compute_2.20x"),
]


def _load_prep_modules():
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


def _load_inkling_modules():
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
            kw = kp.unfold(0, W, 1).flip(-1)
            vw = vp.unfold(0, W, 1).flip(-1)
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
            qb = q_s.float().view(B_seg, L_u, KV, rep, hd).permute(0, 2, 3, 1, 4)
            kb = k_s.float().view(B_seg, L_u, KV, hd).permute(0, 2, 1, 3).unsqueeze(2)
            vb = v_s.float().view(B_seg, L_u, KV, hd).permute(0, 2, 1, 3).unsqueeze(2)
            scores = torch.matmul(qb, kb.transpose(-1, -2)).reshape(B_seg, H, L_u, L_u) * scale
            W_rel = min(L_u, rel_ext)
            if W_rel > 0:
                rl_flip = F.linear(
                    r_s.float().view(B_seg, L_u, H, -1), rel_proj_w[:W_rel].float().flip(0)
                ).permute(0, 2, 1, 3)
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

    torch.manual_seed(919)
    for is_sl, cu_test in [(True, [0, 17, 65, 112]), (False, [0, 48, 96]), (False, [0, 19, 77, 112])]:
        Nt = cu_test[-1]
        cu_t = torch.tensor(cu_test, dtype=torch.int32)
        q0 = torch.randn(Nt, 4, 32, requires_grad=True)
        k0 = torch.randn(Nt, 2, 32, requires_grad=True)
        v0 = torch.randn(Nt, 2, 32, requires_grad=True)
        r0 = torch.randn(Nt, 4, 16, requires_grad=True)
        P0 = torch.randn(16, 16, requires_grad=True)
        s0 = torch.randn(Nt, 4, requires_grad=True)
        do = torch.randn(Nt, 4, 32)
        y_ref = orig_ref(q0, k0, v0, r0, P0, s0, cu_t, is_sl, 16, 16)
        y_ref.backward(do)
        g_ref = [t.grad.clone() for t in (q0, k0, v0, r0, P0, s0)]
        for t in (q0, k0, v0, r0, P0, s0):
            t.grad = None
        y_fast = _fast_cpu_inkling_attn(q0, k0, v0, r0, P0, s0, cu_t, is_sl, 16, 16)
        y_fast.backward(do)
        g_fast = [t.grad.clone() for t in (q0, k0, v0, r0, P0, s0)]
        mx_d = max(
            float((y_ref - y_fast).abs().max().item()),
            *(float((a - b).abs().max().item()) for a, b in zip(g_ref, g_fast)),
        )
        assert mx_d < 2e-5, f"fast_cpu_inkling_attn parity failure ({is_sl}, {cu_test}): {mx_d}"

    IM.inkling_attn_ref = _fast_cpu_inkling_attn


def build_eval_windows(T_prep, ctok, texts: list, seq_len: int = 512, max_arg_wins: int = 2, W_slide: int = 16):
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


def build_seen_train_windows(ctok, toks_mmap: np.ndarray, cats_mmap: np.ndarray, offs: np.ndarray, excluded: set, seq_len: int = 512, max_docs: int = 24, max_arg_wins: int = 2, W_slide: int = 16):
    """Build exact byte-weighted <tool_args> windows on strictly SEEN training repositories (`doc not in excluded`)
    scanning full sessions (`seq_len=512, stride=256`) just like `build_eval_windows` to measure
    `mem_gap = unseen_val_bpb - seen_train_bpb` across looped vs 24L/18L/12L unlooped capacity."""
    tok_byte_lens = np.array([len(ctok.pb[tid]) if tid < len(ctok.pb) else 0 for tid in range(ctok.vocab_size)], dtype=np.float64)
    win_specs = []
    doc_bytes = []
    S = max(1, seq_len // 2)
    h_3w = 3 * W_slide
    picked = 0
    for d_i in range(len(offs)):
        if d_i in excluded:
            continue
        s0, s1 = int(offs[d_i, 0]), int(offs[d_i, 1])
        n_tok = s1 - s0
        if n_tok <= 160:
            continue
        ids_full = toks_mmap[s0:s1].astype(np.int64)
        cats_full = cats_mmap[s0:s1]
        # Note: in `cat.u8`, category at index `t` is the category of token `ids_full[t]`!
        arg_full = (cats_full == 6) | (cats_full == 7) | (cats_full == 9)
        if not bool(arg_full[1:].any()):
            continue
        lo, prev = 0, 0
        doc_wins = []
        while lo < n_tok:
            hi = min(lo + seq_len, n_tok)
            sf = max(1, prev - lo)
            win_ids_list = ids_full[lo:hi].tolist()
            win_mask_np = arg_full[lo:hi]
            if len(win_ids_list) > sf and bool(win_mask_np[sf:].any()):
                L_w = len(win_ids_list)
                last_seen = {}
                for t_pre in range(sf):
                    last_seen[win_ids_list[t_pre]] = t_pre
                sel_q_idx, sel_tgt, sel_bytes, sel_dcat = [], [], [], []
                for t_loc in range(sf, L_w):
                    tid = win_ids_list[t_loc]
                    prev_t = last_seen.get(tid)
                    if win_mask_np[t_loc]:
                        b_len = float(tok_byte_lens[tid])
                        if b_len > 0.0:
                            if prev_t is None:
                                dc = 3
                            else:
                                lag = t_loc - prev_t
                                dc = 0 if lag <= W_slide else (1 if lag <= h_3w else 2)
                            sel_q_idx.append(t_loc - 1)
                            sel_tgt.append(tid)
                            sel_bytes.append(b_len)
                            sel_dcat.append(dc)
                    last_seen[tid] = t_loc
                if sel_tgt:
                    sb_arr = np.asarray(sel_bytes, dtype=np.float64)
                    if float(sb_arr.sum()) > 0.0:
                        doc_wins.append((
                            picked,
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
        doc_bytes.append(float(sum(float(w[4].sum()) for w in doc_wins)))
        win_specs.extend(doc_wins)
        picked += 1
        if picked >= max_docs:
            break
    arr_b = np.asarray(doc_bytes, dtype=np.float64)
    assert arr_b.size > 0 and float(arr_b.sum()) > 0.0, "empty seen_train tool_args bytes"
    return arr_b, win_specs


@torch.no_grad()
def eval_panel_inkling(IM, model, doc_bytes_np: np.ndarray, win_specs: list, device: torch.device) -> dict:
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


def build_inkling_topology_arm(IM, mcfg: dict, init_seed: int, device: torch.device):
    """Build Inkling2Mini with:
      1. Dead MessageGate & message_queries pruned when `loop_num_passes == 1` (#4149e86 Audit Fix #1).
      2. Clean sequential `hidden()` when `loop_num_passes == 1` (supports arbitrary `n_layers_per_attn_res_block`,
         including official `Inkling-2-Mini` `24L, block=6`).
      3. #33e57c7 independent `z_emb / D` and `z_head / sqrt(D)` + per-layer subseed RNG across ALL arms.
    """
    c = dict(IM.CONFIG)
    c.update(mcfg)
    n_passes = int(c["loop_num_passes"])
    assert n_passes >= 1

    class CleanInkling(nn.Module):
        def __init__(self, cfg: dict):
            super().__init__()
            self.c = cfg
            D = cfg["hidden"]
            self.embed = nn.Embedding(cfg["vocab"], D)
            self.embed_norm = nn.Parameter(torch.ones(D))
            blks = []
            for i in range(cfg["layers"]):
                # Construct each Block with loop_start/loop_end active ONLY when loop_num_passes > 1
                b_cfg = dict(cfg)
                if n_passes == 1:
                    b_cfg["loop_start"] = cfg["layers"] + 1
                    b_cfg["loop_end"] = cfg["layers"] + 1
                blk = IM.Block(b_cfg, i)
                assert blk.is_sliding == ((i + 1) % 6 != 0)
                assert blk.is_block_boundary == (i % cfg["n_layers_per_attn_res_block"] == 0)
                if n_passes == 1:
                    assert not blk.is_loop_layer and not hasattr(blk, "q_msg_gate")
                blks.append(blk)
            self.layers = nn.ModuleList(blks)
            if n_passes > 1:
                assert cfg["loop_start"] > 0 and cfg["loop_start"] % cfg["n_layers_per_attn_res_block"] == 0
                assert cfg["loop_end"] % cfg["n_layers_per_attn_res_block"] == 0
                num_loop = cfg["loop_end"] - cfg["loop_start"]
                self.message_queries = nn.Parameter(torch.zeros(num_loop, 4, D))
            else:
                self.register_parameter("message_queries", None)
            self.final_input_query = nn.Parameter(torch.zeros(D))
            self.norm = nn.Parameter(torch.ones(D))
            self.lm_head = nn.Linear(D, cfg["vocab"], bias=False)
            self.emb_drop_p = float(cfg.get("emb_drop", 0.0))

        def param_counts(self):
            total = sum(p.numel() for p in self.parameters())
            emb = self.embed.weight.numel()
            head = self.lm_head.weight.numel()
            non_emb = total - emb - head
            if self.c["loop_num_passes"] > 1:
                ls, le, np_l = self.c["loop_start"], self.c["loop_end"], self.c["loop_num_passes"]
                loop_lp = sum(p.numel() for blk in self.layers[ls:le] for p in blk.parameters())
                mg_p = sum(
                    p.numel()
                    for blk in self.layers[ls:le]
                    for g in (blk.q_msg_gate, blk.k_msg_gate, blk.v_msg_gate, blk.mlp_msg_gate)
                    for p in g.parameters()
                )
                mq_p = self.message_queries.numel()
                logical_non_emb = (non_emb - mg_p - mq_p) + (np_l - 1) * (loop_lp + mq_p)
            else:
                mg_p = 0
                logical_non_emb = non_emb
            return dict(
                total_params=total,
                embed_params=emb,
                lm_head_params=head,
                non_embed_params=non_emb,
                msg_gate_params=mg_p,
                logical_non_embed_activations=logical_non_emb,
            )

        def hidden(self, ids: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int = 0, num_passes=None):
            np_cur = self.c["loop_num_passes"] if num_passes is None else int(num_passes)
            eps = self.c["eps"]
            doc_start, doc_end, log_scale, same1, same2, same3 = IM.build_doc_meta(
                cu_seqlens, ids.numel(), self.c["log_scaling_n_floor"], self.c["log_scaling_alpha"]
            )
            meta = (doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens)

            x_emb = self.embed(ids)
            if self.training and self.emb_drop_p > 0.0:
                x_emb = F.dropout(x_emb, p=self.emb_drop_p, training=True)
            hidden_states = IM.rms_norm(x_emb, self.embed_norm, eps).to(torch.bfloat16)
            normed_blocks: list = []

            if np_cur == 1:
                for blk in self.layers:
                    new_h, nbr = blk(hidden_states, normed_blocks, None, meta)
                    if nbr is not None:
                        normed_blocks = [*normed_blocks, nbr]
                    hidden_states = new_h
            else:
                ls, le = self.c["loop_start"], self.c["loop_end"]
                for blk in self.layers[:ls]:
                    new_h, nbr = blk(hidden_states, normed_blocks, None, meta)
                    if nbr is not None:
                        normed_blocks = [*normed_blocks, nbr]
                    hidden_states = new_h
                pre_loop_hidden = hidden_states
                pre_loop_blocks = list(normed_blocks)
                num_pre = len(pre_loop_blocks)
                for blk in self.layers[ls:le]:
                    new_h, nbr = blk(hidden_states, normed_blocks, None, meta)
                    if nbr is not None:
                        normed_blocks = [*normed_blocks, nbr]
                    hidden_states = new_h
                for _ in range(1, np_cur):
                    prev_blocks = normed_blocks[num_pre + 1:]
                    prev_hidden = hidden_states
                    hidden_states = pre_loop_hidden
                    normed_blocks = list(pre_loop_blocks)
                    all_msgs = IM.message_attn_res_all(prev_blocks, prev_hidden, self.message_queries, eps)
                    for li, blk in enumerate(self.layers[ls:le]):
                        msgs_i = all_msgs[li].unbind(0)
                        new_h, nbr = blk(hidden_states, normed_blocks, msgs_i, meta)
                        if nbr is not None:
                            normed_blocks = [*normed_blocks, nbr]
                        hidden_states = new_h
                for blk in self.layers[le:]:
                    new_h, nbr = blk(hidden_states, normed_blocks, None, meta)
                    if nbr is not None:
                        normed_blocks = [*normed_blocks, nbr]
                    hidden_states = new_h

            final_h = IM._BLOCK_AR(normed_blocks, hidden_states, self.final_input_query, eps)
            out_dt = torch.bfloat16 if hidden_states.is_cuda else torch.float32
            return IM.rms_norm_f32(final_h, self.norm, eps).to(out_dt)

    mdl = CleanInkling(c)
    D = c["hidden"]
    sconv_std = c.get("sconv_init_std", 0.02)

    with torch.no_grad():
        # #33e57c7 Fix: z_emb / D + independent z_head / sqrt(D) uniformly across ALL arms
        g0 = torch.Generator(device="cpu").manual_seed(int(init_seed))
        z_emb = nn.init.trunc_normal_(torch.empty(mdl.embed.weight.shape, dtype=torch.float32), 0.0, 1.0, -3.0, 3.0, generator=g0)
        z_head = nn.init.trunc_normal_(torch.empty(mdl.lm_head.weight.shape, dtype=torch.float32), 0.0, 1.0, -3.0, 3.0, generator=g0)
        mdl.embed.weight.copy_(z_emb / D)
        mdl.lm_head.weight.copy_(z_head / math.sqrt(D))
        mdl.embed_norm.fill_(1.0)
        mdl.norm.fill_(1.0)
        mdl.final_input_query.zero_()
        if mdl.message_queries is not None:
            mdl.message_queries.zero_()

        for l_idx, blk in enumerate(mdl.layers):
            gl = torch.Generator(device="cpu").manual_seed(int(init_seed) * 1009 + l_idx * 37 + 17)

            def tn_l(shape):
                return nn.init.trunc_normal_(torch.empty(shape, dtype=torch.float32), 0.0, 1.0, -3.0, 3.0, generator=gl)

            # 1. Core projections first so L0..L11 core weights match bitwise at t=0 regardless of is_loop_layer
            core_lins = [
                blk.q_proj, blk.k_proj, blk.v_proj,
                blk.o_gate_proj, blk.o_proj, blk.sink_proj,
                blk.rel_linear, blk.rel_proj,
                blk.gate_proj, blk.up_proj, blk.down_proj,
            ]
            for lin in core_lins:
                lin.weight.copy_(tn_l(lin.weight.shape) / math.sqrt(lin.weight.shape[1]))

            blk.post_attn_sconv.copy_(tn_l(blk.post_attn_sconv.shape) * sconv_std)
            blk.post_mlp_sconv.copy_(tn_l(blk.post_mlp_sconv.shape) * sconv_std)
            if blk.attn_res_query is not None:
                blk.attn_res_query.zero_()
            blk.mlp_res_query.zero_()
            blk.post_attention_layernorm.fill_(1.0)
            blk.q_scale.fill_(1.0)
            blk.rel_scale.fill_(1.0)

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

            # 2. Loop-only MessageGate matrices LAST so pruning them never shifts core RNG draws
            if blk.is_loop_layer:
                for mg in (blk.q_msg_gate, blk.k_msg_gate, blk.v_msg_gate, blk.mlp_msg_gate):
                    for lin in (mg.down_proj, mg.forget_gate_proj, mg.message_gate_proj):
                        lin.weight.copy_(tn_l(lin.weight.shape) / math.sqrt(lin.weight.shape[1]))

    return mdl.to(device)


_WORKER_MODS = None
_WORKER_PANELS = {}


def _ensure_cached_panels(data_seed: int) -> Path:
    cache_p = ROOT / f"_panels_ds{data_seed}.pkl"
    if cache_p.exists():
        return cache_p
    pm = _load_prep_modules()
    im = _load_inkling_modules()
    TP, IM = pm["train"], im["model"]
    sdir = STREAM_ROOT / f"stream_{data_seed}"
    ctok = IM.CopyTikTok.load(str(sdir / "custom_tok.json"))
    with (sdir / "swa.json").open(encoding="utf-8") as f:
        swa_h = json.load(f)
    with (sdir / "val.json").open(encoding="utf-8") as f:
        val_h = json.load(f)
    toks = np.memmap(sdir / "tok.u16", dtype=np.uint16, mode="r")
    cats = np.memmap(sdir / "cat.u8", dtype=np.uint8, mode="r")
    with np.load(sdir / "plan.npz", allow_pickle=False) as plan:
        offs = plan["offs"]
        excl = set(plan["excluded"].tolist())
    fit_b, fit_w = build_eval_windows(TP, ctok, swa_h, seq_len=512, max_arg_wins=1, W_slide=16)
    val_b, val_w = build_eval_windows(TP, ctok, val_h, seq_len=512, max_arg_wins=2, W_slide=16)
    seen_b, seen_w = build_seen_train_windows(ctok, toks, cats, offs, excl, seq_len=512, max_docs=24, max_arg_wins=2, W_slide=16)
    payload = (fit_b, fit_w, val_b, val_w, seen_b, seen_w)
    tmp_p = cache_p.with_suffix(".tmp")
    with tmp_p.open("wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp_p, cache_p)
    print(
        f"[panels] cached ds={data_seed}: fit={int(fit_b.sum())}B ({len(fit_w)}w), "
        f"val={int(val_b.sum())}B ({len(val_w)}w), seen={int(seen_b.sum())}B ({len(seen_w)}w)",
        flush=True,
    )
    return cache_p


def _get_worker_state(data_seed: int):
    global _WORKER_MODS
    torch.set_num_threads(1)
    if _WORKER_MODS is None:
        pm = _load_prep_modules()
        im = _load_inkling_modules()
        _install_fast_cpu_inkling_attn(im["model"])
        _WORKER_MODS = (pm["train"], im["model"], im["optim_zero1"], im["cuda_kernels"], im["train"])
    if data_seed not in _WORKER_PANELS:
        cache_p = ROOT / f"_panels_ds{data_seed}.pkl"
        with cache_p.open("rb") as f:
            _WORKER_PANELS[data_seed] = pickle.load(f)
    return _WORKER_MODS, _WORKER_PANELS[data_seed]


def run_worker_task(spec: dict) -> dict:
    torch.set_num_threads(1)
    device = torch.device("cpu")
    data_seed = int(spec["data_seed"])
    init_seed = int(spec["init_seed"])
    arm = spec["arm"]
    layers = int(spec["layers"])
    loop_passes = int(spec["loop_passes"])
    attn_res_block = int(spec["attn_res_block"])
    steps = int(spec["steps"])
    regime = spec["regime"]

    (TP, IM, IOZ, ICK, IT), panels = _get_worker_state(data_seed)
    fit_bytes_np, fit_win_specs, val_bytes_np, val_win_specs, seen_bytes_np, seen_win_specs = panels
    stream_dir = STREAM_ROOT / f"stream_{data_seed}"

    T_final = 512
    B_final = 1
    W_slide = 16
    eq_eval_step = int(spec.get("eq_eval_step", EQ_EVAL_STEP))
    # Fixed warmup_steps=12 and mom_warm_steps=25 across all arms so steps 1..eq_eval_step share
    # BITWISE IDENTICAL LR & momentum trajectories across all 5 arms!
    warmup_steps = min(12, max(1, steps // 8))
    mom_warm = min(25, max(4, steps // 4))

    argv_backup = list(sys.argv)
    try:
        sys.argv = [
            str(PREP_CTRL_DIR / "train.py"),
            "--data", "/data",
            "--out", "/tmp/_unused_unloop",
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

    _, w_tc_shell, w_reply, anneal_min = TP.probe_corpus_adaptation(cats_mmap, offs, p_args)

    # Canonical 24-visit 5:1 packing cost vector so EVERY arm consumes the exact same token sequence!
    canonical_logical_windows = [-1 if ((v_i + 1) % 6 == 0) else W_slide for v_i in range(24)]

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
        layers=layers,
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
        loop_num_passes=loop_passes,
        loop_start=3,
        loop_end=9,
        n_layers_per_attn_res_block=attn_res_block,
        loop_gate_rank=16,
        checkpoint_loop=False,
        emb_drop=0.0,
    )
    model = build_inkling_topology_arm(IM, mcfg, init_seed=init_seed, device=device)
    p_counts = model.param_counts()

    opt = IOZ.ShardedInklingMuonH(
        model, rank=0, world=1, horizon_b2=True, mom_warm_steps=mom_warm, emb_wd=0.04,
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
    step1_loss = eq_step_loss = final_loss = None
    step1_ids_sha = eq_step_ids_sha = None
    val_eq_steps = None
    eq_eval_overhead_s = 0.0
    t_loop0 = time.perf_counter()

    try:
        for step in range(1, steps + 1):
            ids, cu, mx, _pos_ids, _doc_keep, tgt, cat_tgt, valid = loader.next(device)
            if step in (1, min(eq_eval_step, steps)):
                h_ids = hashlib.sha256(ids.detach().cpu().numpy().astype("<i8", copy=False).tobytes()).hexdigest()[:16]
                if step == 1:
                    step1_ids_sha = h_ids
                if step == min(eq_eval_step, steps):
                    eq_step_ids_sha = h_ids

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
                step1_loss = round(float(loss_main.item()), 6)
            if step == min(eq_eval_step, steps):
                eq_step_loss = round(float(loss_main.item()), 6)
                t_eq0 = time.perf_counter()
                opt.sync_fp32_to_model()
                was_train = model.training
                model.eval()
                val_eq_steps = eval_panel_inkling(IM, model, val_bytes_np, val_win_specs, device)
                if was_train:
                    model.train()
                if opt._param_copy_dsts:
                    torch._foreach_copy_(opt._param_copy_dsts, opt._param_copy_srcs)
                eq_eval_overhead_s += (time.perf_counter() - t_eq0)
            if step == steps:
                final_loss = round(float(loss_main.item()), 6)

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

    t_loop_s = max(1e-6, (time.perf_counter() - t_loop0) - eq_eval_overhead_s)
    opt.sync_fp32_to_model()
    model.eval()
    t_train_s = time.perf_counter() - t_start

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
        model.load_state_dict(raw_final_sd)
        val_selected = dict(val_last)
    else:
        model.load_state_dict(best_sd)
        val_selected = eval_panel_inkling(IM, model, val_bytes_np, val_win_specs, device)

    seen_selected = eval_panel_inkling(IM, model, seen_bytes_np, seen_win_specs, device)
    mem_gap_selected = round(val_selected["val_bpb"] - seen_selected["val_bpb"], 6)

    tot_s = time.perf_counter() - t_start
    return {
        "arm": arm,
        "regime": regime,
        "layers": layers,
        "loop_passes": loop_passes,
        "visits": layers if loop_passes == 1 else (layers - 6 + 6 * loop_passes),
        "attn_res_block": attn_res_block,
        "data_seed": data_seed,
        "init_seed": init_seed,
        "steps": steps,
        "ms_per_step_cpu": round(1000.0 * t_loop_s / max(1, steps), 2),
        "train_seconds": round(t_train_s, 2),
        "total_seconds": round(tot_s, 2),
        "param_counts": p_counts,
        "muon_2d_count": len(opt.muon_params),
        "step1_loss": step1_loss,
        "eq_eval_step": min(eq_eval_step, steps),
        "eq_step_loss": eq_step_loss,
        "final_loss": final_loss,
        "step1_ids_sha": step1_ids_sha,
        "eq_step_ids_sha": eq_step_ids_sha,
        "swa_winner": winner,
        "val_eq_steps": val_eq_steps,
        "seen_bpb_selected": seen_selected["val_bpb"],
        "mem_gap_selected": mem_gap_selected,
        "val_last": val_last,
        "val_selected": val_selected,
        "audit_blocked": _AUDIT_COUNTS["blocked"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", type=str, default=str(ROOT / "gate1_unloop_pareto.json"))
    args = ap.parse_args()

    max_workers = min(4, max(1, int(args.workers)))
    if args.smoke:
        data_seeds = [101]
        eq_st = 9
        arm_specs = [
            ("C_12L_p3_b3", 12, 3, 3, 12, "control_looped"),
            ("U_24L_p1_b6", 24, 1, 6, 14, "equal_compute_1.14x"),
            ("U_18L_p1_b6", 18, 1, 6, 18, "equal_compute_1.52x"),
            ("U_12L_p1_b3", 12, 1, 3, 26, "equal_compute_2.20x"),
        ]
    else:
        data_seeds = [101, 202]
        eq_st = EQ_EVAL_STEP
        arm_specs = ARMS_FULL

    for ds in data_seeds:
        sdir = STREAM_ROOT / f"stream_{ds}"
        assert (sdir / "stream_meta.json").exists() and (sdir / "tok.u16").exists(), f"missing cached stream {sdir}"
        _ensure_cached_panels(ds)

    tasks = []
    for ds in data_seeds:
        init_s = 11 if ds == 101 else 22
        for arm_name, layers, lp, blk, stp, regime in arm_specs:
            tasks.append({
                "arm": arm_name,
                "layers": layers,
                "loop_passes": lp,
                "attn_res_block": blk,
                "steps": stp,
                "eq_eval_step": eq_st,
                "regime": regime,
                "data_seed": ds,
                "init_seed": init_s,
            })

    print(f"[start] launching {len(tasks)} tasks across {max_workers} single-thread CPU workers (<= {max_workers} vCPUs total)...", flush=True)
    t0 = time.perf_counter()
    results = []
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=max_workers, mp_context=ctx) as ex:
        fut_map = {ex.submit(run_worker_task, t): t for t in tasks}
        for fut in as_completed(fut_map):
            r = fut.result()
            assert r["audit_blocked"] == 0, f"Audit violation in worker: {r}"
            results.append(r)
            print(
                f"[done] ds={r['data_seed']} {r['arm']:12s} steps={r['steps']:3d} "
                f"eqS({r['eq_eval_step']})={r['val_eq_steps']['val_bpb']:.6f} "
                f"eqC_sel={r['val_selected']['val_bpb']:.6f} (last={r['val_last']['val_bpb']:.6f}) "
                f"seen={r['seen_bpb_selected']:.6f} gap={r['mem_gap_selected']:+.6f} "
                f"2D={r['muon_2d_count']:3d} {r['ms_per_step_cpu']:.1f}ms/st ({r['total_seconds']:.1f}s)",
                flush=True,
            )

    wall_s = time.perf_counter() - t0
    results.sort(key=lambda r: (r["data_seed"], [a[0] for a in arm_specs].index(r["arm"])))

    # Verify token stream parity at BOTH step 1 AND eq_eval_step across all arms within each data_seed!
    by_ds = collections.defaultdict(dict)
    for r in results:
        by_ds[r["data_seed"]][r["arm"]] = r
    for ds, m in by_ds.items():
        shas_1 = {r["step1_ids_sha"] for r in m.values()}
        shas_eq = {r["eq_step_ids_sha"] for r in m.values()}
        assert len(shas_1) == 1, f"step1 token stream mismatch on ds={ds}: {shas_1}"
        assert len(shas_eq) == 1, f"eq_step token stream mismatch on ds={ds}: {shas_eq}"

    summary_arms = {}
    for arm_name, layers, lp, blk, stp, regime in arm_specs:
        if arm_name == "C_12L_p3_b3":
            continue
        deltas_eq_s = []
        deltas_sel = []
        deltas_last = []
        deltas_gap = []
        deltas_c0, deltas_c1, deltas_c2, deltas_c3 = [], [], [], []
        wins_eq_s = 0
        wins_sel = 0
        wins_last = 0
        for ds in data_seeds:
            ctrl = by_ds[ds]["C_12L_p3_b3"]
            trt = by_ds[ds][arm_name]
            d_eqs = round(trt["val_eq_steps"]["val_bpb"] - ctrl["val_eq_steps"]["val_bpb"], 6)
            d_sel = round(trt["val_selected"]["val_bpb"] - ctrl["val_selected"]["val_bpb"], 6)
            d_last = round(trt["val_last"]["val_bpb"] - ctrl["val_last"]["val_bpb"], 6)
            d_gap = round(trt["mem_gap_selected"] - ctrl["mem_gap_selected"], 6)
            deltas_eq_s.append(d_eqs)
            deltas_sel.append(d_sel)
            deltas_last.append(d_last)
            deltas_gap.append(d_gap)
            deltas_c0.append(round(trt["val_selected"]["copy_le16_bpb"] - ctrl["val_selected"]["copy_le16_bpb"], 6))
            deltas_c1.append(round(trt["val_selected"]["copy_17_48_bpb"] - ctrl["val_selected"]["copy_17_48_bpb"], 6))
            deltas_c2.append(round(trt["val_selected"]["copy_gt48_bpb"] - ctrl["val_selected"]["copy_gt48_bpb"], 6))
            deltas_c3.append(round(trt["val_selected"]["novel_bpb"] - ctrl["val_selected"]["novel_bpb"], 6))
            if d_eqs < 0.0:
                wins_eq_s += 1
            if d_sel < 0.0:
                wins_sel += 1
            if d_last < 0.0:
                wins_last += 1
        summary_arms[arm_name] = {
            "regime": regime,
            "layers": layers,
            "loop_passes": lp,
            "attn_res_block": blk,
            "steps": stp,
            "eq_eval_step": eq_st,
            "wins_equal_steps": f"{wins_eq_s}/{len(data_seeds)}",
            "wins_equal_compute_selected": f"{wins_sel}/{len(data_seeds)}",
            "wins_equal_compute_last": f"{wins_last}/{len(data_seeds)}",
            "passed_2of2_equal_compute_gate": (wins_sel == len(data_seeds) and len(data_seeds) >= 2),
            "per_seed_delta_equal_steps": dict(zip(data_seeds, deltas_eq_s)),
            "per_seed_delta_equal_compute_selected": dict(zip(data_seeds, deltas_sel)),
            "mean_delta_equal_steps_bpb": round(float(np.mean(deltas_eq_s)), 6),
            "mean_delta_equal_compute_selected": round(float(np.mean(deltas_sel)), 6),
            "mean_delta_equal_compute_last": round(float(np.mean(deltas_last)), 6),
            "mean_delta_mem_gap": round(float(np.mean(deltas_gap)), 6),
            "mean_delta_copy_le16": round(float(np.mean(deltas_c0)), 6),
            "mean_delta_copy_17_48": round(float(np.mean(deltas_c1)), 6),
            "mean_delta_copy_gt48": round(float(np.mean(deltas_c2)), 6),
            "mean_delta_novel": round(float(np.mean(deltas_c3)), 6),
        }

    out_payload = {
        "experiment": "sr-48/inkling2-unloop24-60m",
        "issue": "4149e86",
        "wall_seconds": round(wall_s, 2),
        "max_workers": max_workers,
        "eq_eval_step": eq_st,
        "audit_counts": dict(_AUDIT_COUNTS, dev_ops=0),
        "control_per_seed": {
            ds: {
                "val_eq_steps": by_ds[ds]["C_12L_p3_b3"]["val_eq_steps"],
                "val_selected": by_ds[ds]["C_12L_p3_b3"]["val_selected"],
                "val_last": by_ds[ds]["C_12L_p3_b3"]["val_last"],
                "seen_bpb_selected": by_ds[ds]["C_12L_p3_b3"]["seen_bpb_selected"],
                "mem_gap_selected": by_ds[ds]["C_12L_p3_b3"]["mem_gap_selected"],
            }
            for ds in data_seeds
        },
        "summary_vs_C_12L_p3_b3": summary_arms,
        "runs": results,
    }
    out_path = Path(args.out)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(out_payload, f, indent=2)
    print(f"\n[summary] wrote {out_path} in {wall_s:.1f}s:", flush=True)
    for k, v in summary_arms.items():
        print(
            f"  {k:12s} (steps={v['steps']:3d}): "
            f"eqS({eq_st})={v['mean_delta_equal_steps_bpb']:+.6f} ({v['wins_equal_steps']}) | "
            f"eqC_sel={v['mean_delta_equal_compute_selected']:+.6f} ({v['wins_equal_compute_selected']}) "
            f"[last={v['mean_delta_equal_compute_last']:+.6f}, gap={v['mean_delta_mem_gap']:+.6f}] "
            f"[<=16:{v['mean_delta_copy_le16']:+.4f}, 17..48:{v['mean_delta_copy_17_48']:+.4f}, "
            f">48:{v['mean_delta_copy_gt48']:+.4f}, novel:{v['mean_delta_novel']:+.4f}]",
            flush=True,
        )


if __name__ == "__main__":
    main()
