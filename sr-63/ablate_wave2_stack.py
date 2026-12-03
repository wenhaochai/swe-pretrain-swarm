#!/usr/bin/env python3
"""2-seed unseen-repo CRN neural ablation for Wave-2 Data+Tok v2 Super-Stack (`exp15`).

Strictly reads ONLY `/data/train/sessions.jsonl.gz` (zero `/data/dev` reads).
Evaluates EVERY arm on IDENTICAL raw, un-elided unseen-repo `resolved=1` sessions using
exact `nanotb.bpb.plan` sliding windows (`L=T-1`, `[bos_id]` on continuation crops) and
exact `nanotb.score.model_output_mask` byte-weighted `<tool_args>` BPB (`dev_bpb_tool_args`).

Arms:
  W0_ctrl               : Stock data_ref v2 (`ISO_HOMO_COPY`, tc=0.10, uniform crops, 2-gram c8)
  W1_o200k              : `O200K_COPY_V2` + tc=0.30 alone
  W2_elide3g_inwin_qmc  : Line-aligned 3-gram Band-Safe Dead-Observation Elision + demote 2g c8->0
                          + Scorer-Exact <bos> crop + Win-Local 7->6 + Weyl QMC <tool_args> windowing
  W3_stack_o200k        : W2 + `O200K_COPY_V2` (tc=0.30) -- tests additive stacking!
  W4_stack_rawcut       : W3 without line-alignment / seam-mask -- tests our seam refinement!
"""
import collections
import gzip
import json
import math
import os
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/opt/start/data_ref")
sys.path.insert(1, "/workspace")
sys.path.insert(2, "/task")
import model as M
import train as T_ref
import lexical as LEX
from nanotb import bpb as NBPB, score as NSCORE
from data_track_ablate import fit_custom_tokenizer, build_proxy_model

O200K_COPY_V2_PAT = (
    r"[\r\n]+ *\p{N}{1,6}\t|"
    r"(?:\\\\[nrt])+[\t ]*|(?:\\[nrt])+[\t ]*|"
    r" ?(?:\\\\[\"\x27\\])+[^\s\\\p{L}\p{N}\"]*| ?(?:\\[\"\x27\\])+[^\s\\\p{L}\p{N}\"]*|\\u[0-9a-fA-F]{4}|"
    r"[^\r\n\t\"\p{L}\p{N}\\]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:\x27s|\x27t|\x27re|\x27ve|\x27m|\x27ll|\x27d)?|"
    r"[^\r\n\t\"\p{L}\p{N}\\]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:\x27s|\x27t|\x27re|\x27ve|\x27m|\x27ll|\x27d)?|"
    r"\p{N}{1,3}|"
    r"\"[:,] (?:\{\"|[\"\{\[])|"
    r" ?[^\s\\\p{L}\p{N}]+|\\+|[\r\n]+[\t ]*|\t+| +|\s+"
)


def wsd_lr_integral_frac(t_frac: float, wsd_decay: float = 0.78, min_lr_frac: float = 0.05) -> float:
    t = max(0.0, min(1.0, float(t_frac)))
    d = max(0.01, min(0.99, float(wsd_decay)))
    m = max(0.0, min(1.0, float(min_lr_frac)))
    tot = d + 0.5 * (1.0 - d) * (1.0 + m)
    if t <= d:
        num = t
    else:
        u = (t - d) / (1.0 - d)
        num = d + (1.0 - d) * (u - 0.5 * (1.0 - m) * u * u)
    return num / max(1e-12, tot)


def build_nl_lut(ctok) -> np.ndarray:
    V = len(ctok.pb)
    nl = np.zeros(V, dtype=bool)
    for tid, b in enumerate(ctok.pb):
        if b and b.endswith(b"\n"):
            nl[tid] = True
    return nl


def upgrade_3gram_c8_and_elide(
    ids: np.ndarray,
    cats: np.ndarray,
    tagger: T_ref.ToolArgsTokenTagger,
    nl_lut: np.ndarray,
    keep_side: int = 134,
    min_dead_run: int = 384,
    line_align: bool = True,
    seam_mask_len: int = 4,
):
    """Upgrades cat 8 to exact reachable 3-gram <tool_args> antecedents (demoting 2-gram speckle cat 8 -> 0)
    and elides interior tokens of contiguous dead `cat 0` runs >= `min_dead_run`, preserving `keep_side`
    verbatim tokens on BOTH sides so sliding-window layers remain 100% distribution-matched.
    Returns (elided_ids, elided_cats, elided_elig).
    """
    n = len(ids)
    cats = cats.copy()
    arg_pos = np.flatnonzero((cats == 6) | (cats == 7))
    if len(arg_pos) > 0 and n >= 4:
        canon = tagger.canon_lut[ids.astype(np.int64)].astype(np.uint64)
        q3 = (canon[:-2] << np.uint64(32)) | (canon[1:-1] << np.uint64(16)) | canon[2:]
        i_arg = arg_pos[arg_pos >= 2] - 2
        src3 = np.zeros(n, dtype=bool)
        if len(i_arg) > 0:
            ak = q3[i_arg]
            uk, inv = np.unique(ak, return_inverse=True)
            U = len(uk)
            last_i = np.full(U, -1, dtype=np.int64)
            np.maximum.at(last_i, inv, i_arg)
            idx = np.searchsorted(uk, q3)
            hit = (idx < U) & (uk[np.minimum(idx, U - 1)] == q3)
            qc = np.flatnonzero(hit)
            uc = idx[qc]
            if len(qc) > 0:
                occ_u = np.bincount(uc, minlength=U)
                valid = qc[(qc < last_i[uc]) & (occ_u[uc] <= 8)]
                for off in range(3):
                    src3[valid + off] = True
        # Demote 2-gram speckle cat 8 -> 0, keep true reachable rare 3-gram cat 8
        cats[(cats == 8) & (~src3)] = 0

    # Dead tokens are strictly cat == 0 (unreferenced <tool_response> body)
    is_dead = (cats == 0)
    if not np.any(is_dead):
        return ids, cats, np.ones(n, dtype=bool)

    # Find contiguous runs of is_dead == True
    pad = np.empty(n + 2, dtype=bool)
    pad[0] = False
    pad[1:-1] = is_dead
    pad[-1] = False
    d = np.diff(pad.view(np.int8))
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1)

    keep = np.ones(n, dtype=bool)
    seam_after = []
    for a, b in zip(starts, ends):
        a, b = int(a), int(b)
        if (b - a) < min_dead_run:
            continue
        c_lo = a + keep_side
        c_hi = b - keep_side
        if line_align:
            # Snap c_lo forward to first newline-ending token within +24
            nl_lo = np.flatnonzero(nl_lut[ids[c_lo:min(c_hi, c_lo + 24)]])
            if len(nl_lo) > 0:
                c_lo = c_lo + int(nl_lo[0]) + 1
            # Snap c_hi backward to last newline-ending token within -24
            scan_s = max(c_lo, c_hi - 24)
            nl_hi = np.flatnonzero(nl_lut[ids[scan_s:c_hi]])
            if len(nl_hi) > 0:
                c_hi = scan_s + int(nl_hi[-1]) + 1
        if c_hi - c_lo >= 32:
            keep[c_lo:c_hi] = False
            if line_align and seam_mask_len > 0:
                seam_after.append(c_hi)

    if np.all(keep):
        return ids, cats, np.ones(n, dtype=bool)

    elig = np.ones(n, dtype=bool)
    for c_hi in seam_after:
        elig[c_hi:min(n, c_hi + seam_mask_len)] = False
    return ids[keep], cats[keep], elig[keep]


def win_local_retag_7_to_6(win_ids: np.ndarray, win_cats: np.ndarray, canon_lut: np.ndarray) -> np.ndarray:
    """Vectorized window-scoped 2-gram prequential check: demotes cat 7 whose antecedent
    was cropped before window start back to cat 6 (args_synth)."""
    out = win_cats.copy()
    pos7 = np.flatnonzero(out == 7)
    if len(pos7) == 0 or len(win_ids) < 3:
        return out
    canon = canon_lut[win_ids.astype(np.int64)].astype(np.uint64)
    q2 = (canon[:-1] << np.uint64(16)) | canon[1:]
    valid = pos7 >= 1
    seen = np.zeros(len(pos7), dtype=bool)
    if np.any(valid):
        i_arg = pos7[valid] - 1
        ak = q2[i_arg]
        uk, inv = np.unique(ak, return_inverse=True)
        U = len(uk)
        idx = np.searchsorted(uk, q2)
        hit = (idx < U) & (uk[np.minimum(idx, U - 1)] == q2)
        qc = np.flatnonzero(hit)
        uc = idx[qc]
        first_q = np.full(U, len(win_ids) + 1, dtype=np.int64)
        if len(qc) > 0:
            np.minimum.at(first_q, uc, qc)
        seen[valid] = first_q[inv] < i_arg
    out[pos7[~seen]] = 6
    return out


def build_train_windows(
    docs,
    tagger: T_ref.ToolArgsTokenTagger,
    bos_id: int,
    T: int = 512,
    max_wins: int = 160,
    scorer_bos: bool = False,
    win_retag: bool = False,
    weyl_qmc: bool = False,
):
    """Builds training windows `(x, y, c, elig)` with either stock uniform slicing or
    Weyl QMC `<tool_args>`-density windowing + Scorer-Exact `<bos>` crop + Win-Local `7->6`."""
    PHI_INV = 0.6180339887498949
    wins = []
    for d_idx, (ids, cats, elig) in enumerate(docs):
        n = len(ids)
        if n < T + 1:
            continue
        arg_pos = np.flatnonzero((cats == 6) | (cats == 7))
        if len(arg_pos) == 0:
            continue
        # Pick 3 windows per doc
        if not weyl_qmc:
            # Stock uniform/strided slicing across doc
            los = np.linspace(0, n - T - 1, 3, dtype=int)
        else:
            # Weyl QMC <tool_args>-density windowing with Turn-0 anchor (lo=0 protected!)
            # Candidate grid of stride T//2, weighted by bounded <tool_args> density + Turn-0 floor
            cand_los = list(range(0, n - T, max(64, T // 2)))
            if (n - T - 1) not in cand_los:
                cand_los.append(n - T - 1)
            scores = []
            for lo in cand_los:
                cnt = int(np.count_nonzero((cats[lo:lo + T + 1] == 6) | (cats[lo:lo + T + 1] == 7)))
                dens = cnt / float(T)
                w_sc = min(0.35, dens) + (0.18 if lo == 0 else 0.04)
                scores.append(w_sc)
            cdf = np.cumsum(scores)
            cdf /= max(1e-12, cdf[-1])
            los = []
            u0 = ((d_idx + 1) * PHI_INV) % 1.0
            for k in range(3):
                uk = (u0 + k / 3.0) % 1.0
                ci = int(np.searchsorted(cdf, uk))
                ci = min(ci, len(cand_los) - 1)
                los.append(cand_los[ci])

        for lo in los:
            lo = int(lo)
            if scorer_bos and lo > 0:
                # Exact nanotb/bpb.py:72 continuation crop: prepend [bos_id] at position 0
                raw_ids = np.empty(T + 1, dtype=np.int64)
                raw_cats = np.empty(T + 1, dtype=np.uint8)
                raw_elig = np.empty(T + 1, dtype=bool)
                raw_ids[0] = bos_id
                raw_cats[0] = 1
                raw_elig[0] = False
                raw_ids[1:] = ids[lo:lo + T]
                raw_cats[1:] = cats[lo:lo + T]
                raw_elig[1:] = elig[lo:lo + T]
                raw_elig[:3] = False  # bos_id never predicts first cropped tokens
            else:
                raw_ids = ids[lo:lo + T + 1].copy()
                raw_cats = cats[lo:lo + T + 1].copy()
                raw_elig = elig[lo:lo + T + 1].copy()
            if win_retag:
                raw_cats = win_local_retag_7_to_6(raw_ids, raw_cats, tagger.canon_lut)
            wins.append((raw_ids[:-1], raw_ids[1:], raw_cats[1:], raw_elig[1:]))
            if len(wins) >= max_wins:
                return wins
    return wins


def eval_raw_unelided_bpb(mdl, ctok, val_texts, T=512):
    """Exact `nanotb.bpb.plan` + `nanotb.score.model_output_mask` + `nanotb.score.span_bytes`
    `<tool_args>` BPB (`dev_bpb_tool_args`) on RAW un-elided unseen-repo sessions."""
    mdl.eval()
    bos_id = ctok.bos_id
    tot_nats = 0.0
    tot_bytes = 0.0
    with torch.inference_mode():
        W_head = LEX.compose_vocab(mdl.lm_head.weight, mdl.head_surface_rows)
        for text in val_texts:
            asst_spans = NSCORE.assistant_spans(text)
            tc_spans = NSCORE.tool_call_spans(text, asst_spans)
            ta_spans = NSCORE.tool_args_spans(text, tc_spans)
            if not ta_spans:
                continue
            ids = ctok.encode(text)
            if len(ids) < 8:
                continue
            offs = np.asarray(ctok.token_offsets(text), dtype=np.int64)
            ma = NSCORE.model_output_mask(text, offs, ta_spans)
            tot_bytes += float(NSCORE.span_bytes(text, ta_spans))
            plans = NBPB.plan(len(ids), T - 1, bos_id, ids[0])
            for lo, hi, s_doc, add_bos in plans:
                seg = ([bos_id] if add_bos else []) + ids[lo:hi]
                if len(seg) < 2:
                    continue
                x = torch.tensor(seg[:-1], dtype=torch.long)
                y = torch.tensor(seg[1:], dtype=torch.long)
                L_seg = len(x)
                # Pre-filter scored positions BEFORE running hidden/lm_head!
                sel = []
                for j in range(L_seg):
                    doc_t = lo + j + 1 - int(add_bos)
                    if doc_t >= s_doc and doc_t < hi and ma[doc_t]:
                        sel.append(j)
                if not sel:
                    continue
                cu = torch.tensor([0, L_seg], dtype=torch.int32)
                h = mdl.hidden(x, cu, L_seg)
                sel_t = torch.tensor(sel, dtype=torch.long)
                logits = h.index_select(0, sel_t) @ W_head.t()
                nll = F.cross_entropy(logits, y.index_select(0, sel_t), reduction="sum")
                tot_nats += float(nll.item())
    return (tot_nats / max(1.0, tot_bytes)) / math.log(2.0), int(tot_bytes)


def load_data(n_fit_repos=64, n_val_repos=10):
    by_repo = collections.defaultdict(list)
    with gzip.open("/data/train/sessions.jsonl.gz", "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            obj = json.loads(line)
            if obj.get("resolved") not in (1, True):
                continue
            r = str(obj.get("repo") or "")
            txt = obj.get("text") or ""
            if not r or not txt or "<tool_call>" not in txt:
                continue
            if len(by_repo[r]) < 2:
                by_repo[r].append(txt)
            if len(by_repo) >= n_fit_repos + n_val_repos:
                break
    repos = sorted(by_repo.keys())
    train_texts = [t for r in repos[:n_fit_repos] for t in by_repo[r]]
    # Truncate val texts cleanly to <=6,500 chars ending at last </tool_call> so ALL tokenizers
    # score the EXACT SAME byte span across all windows!
    val_texts = []
    for r in repos[n_fit_repos:n_fit_repos + n_val_repos]:
        t = by_repo[r][0]
        if len(t) > 6500:
            p = t.rfind("</tool_call>", 0, 6500)
            if p > 1200:
                t = t[:p + 12]
        if "<tool_call>" in t:
            val_texts.append(t)
    return train_texts, val_texts


def build_fast_proxy(ctok, tagger, seq_len, seed):
    cfg = dict(
        M.CONFIG,
        vocab=ctok.vocab_size,
        bos_id=ctok.bos_id,
        eos_id=ctok.eos_id,
        eot_id=ctok.special_tokens.get("<|eot_id|>", -1),
        layers=3,
        hidden=96,
        inter=256,
        heads=3,
        kv_heads=1,
        head_dim=32,
        sliding_window_size=128,
        d_rel=16,
        rel_extent=128,
        sconv_kernel_size=4,
        n_layers_per_attn_res_block=1,
        loop_start=1,
        loop_end=2,
        loop_num_passes=1,
        full_attn_every=3,
        full_attn_offset=2,
        use_split_band=False,
        use_smear=True,
        indep_head=True,
        sublayer_scale=True,
        seq_len=seq_len,
    )
    mdl = M.Inkling2Mini(cfg)
    mdl.init_weights(seed)
    surf_specials = (
        *ctok.special_tokens.values(),
        *getattr(ctok, "system_bodies", {}).values(),
        ctok.bos_id,
        ctok.eos_id,
    )
    srows = LEX.surface_rows(ctok.pb, tagger.canon_lut, specials=surf_specials).long()
    mdl.surface_rows = srows
    mdl.head_surface_rows = srows
    LEX.zero_non_owner_(mdl.embed.weight.data, srows)
    LEX.zero_non_owner_(mdl.lm_head.weight.data, srows)
    return mdl, srows


def run_arm(name, train_wins, val_texts, ctok, tagger, steps=50, bs=2, seeds=(101, 202)):
    t0 = time.time()
    T_len = len(train_wins[0][0])
    bpb_seeds = []
    v_bytes = 0
    for sd in seeds:
        torch.manual_seed(sd)
        mdl, srows = build_fast_proxy(ctok, tagger, seq_len=T_len, seed=sd)
        opt = torch.optim.AdamW(mdl.parameters(), lr=3.5e-3, weight_decay=0.02, betas=(0.9, 0.95))
        rng = np.random.default_rng(sd + 777)
        mdl.train()

        s0 = wsd_lr_integral_frac(0.35, 0.78, 0.05)
        s1 = wsd_lr_integral_frac(0.76, 0.78, 0.05)
        sp0 = wsd_lr_integral_frac(0.45, 0.78, 0.05)
        cu_bs = torch.arange(0, (bs + 1) * T_len, T_len, dtype=torch.int32)

        for st in range(steps):
            tf = st / max(1, steps - 1)
            if tf < 0.08:
                lrm = (tf + 1e-4) / 0.08
            elif tf <= 0.78:
                lrm = 1.0
            else:
                lrm = max(0.05, 1.0 - (1.0 - 0.05) * (tf - 0.78) / 0.22)
            for pg in opt.param_groups:
                pg["lr"] = 3.5e-3 * lrm

            s = wsd_lr_integral_frac(tf, 0.78, 0.05)
            u_af = max(0.0, min(1.0, (s - s0) / max(1e-6, s1 - s0)))
            af = 0.03 + (1.0 - 0.03) * 0.5 * (1.0 + math.cos(math.pi * u_af))
            af_dead = 0.01 + (1.0 - 0.01) * 0.5 * (1.0 + math.cos(math.pi * u_af))
            af_src = 0.06 + (1.0 - 0.06) * 0.5 * (1.0 + math.cos(math.pi * u_af))
            p_cal = max(0.0, min(1.0, (s - sp0) / max(1e-6, s1 - sp0)))

            wt = torch.tensor([
                0.11 * af_dead,
                0.04 * af,
                0.28 * af,
                0.20 * af_dead,
                0.28 * af,
                0.36 * af,
                (1.0 - p_cal) * 1.36 + p_cal * 1.0,
                (1.0 - p_cal) * 0.96 + p_cal * 1.0,
                0.42 * af_src,
            ], dtype=torch.float32)

            idxs = rng.integers(0, len(train_wins), size=bs)
            x = torch.tensor(np.concatenate([train_wins[i][0] for i in idxs]), dtype=torch.long)
            y = torch.tensor(np.concatenate([train_wins[i][1] for i in idxs]), dtype=torch.long)
            c = torch.tensor(np.concatenate([train_wins[i][2] for i in idxs]), dtype=torch.long)
            el = torch.tensor(np.concatenate([train_wins[i][3] for i in idxs]), dtype=torch.float32)

            opt.zero_grad(set_to_none=True)
            h = mdl.hidden(x, cu_bs, T_len)
            W_head = LEX.compose_vocab(mdl.lm_head.weight, mdl.head_surface_rows)
            logits = h @ W_head.t()
            per_tok = F.cross_entropy(logits, y, reduction="none")
            w = wt[c] * el
            loss = (per_tok * w).sum() / w.sum().clamp_min(1e-6)
            loss.backward()
            LEX.zero_non_owner_(mdl.embed.weight.grad, srows)
            LEX.zero_non_owner_(mdl.lm_head.weight.grad, srows)
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            opt.step()

        bpb, v_bytes = eval_raw_unelided_bpb(mdl, ctok, val_texts, T=T_len)
        bpb_seeds.append(bpb)
    return {
        "name": name,
        "bpb": float(np.mean(bpb_seeds)),
        "seeds": bpb_seeds,
        "v_bytes": v_bytes,
        "dt": time.time() - t0,
    }


def main():
    torch.set_num_threads(2)
    print("Loading repo-disjoint /data/train split...", flush=True)
    train_texts, val_texts = load_data(n_fit_repos=64, n_val_repos=10)
    V = 4096
    print(f"Loaded train_docs={len(train_texts)}, val_docs={len(val_texts)}", flush=True)

    ctok_iso = fit_custom_tokenizer(train_texts[:96], V, M.ISO_HOMO_COPY_BPE_PAT, 0.10, True)
    tag_iso = T_ref.ToolArgsTokenTagger(ctok_iso)
    nl_iso = build_nl_lut(ctok_iso)

    ctok_o200k = fit_custom_tokenizer(train_texts[:96], V, O200K_COPY_V2_PAT, 0.30, True)
    tag_o200k = T_ref.ToolArgsTokenTagger(ctok_o200k)
    nl_o200k = build_nl_lut(ctok_o200k)

    print("Encoding + tagging train docs...", flush=True)
    iso_raw = []
    iso_elide = []
    for t in train_texts:
        ids = np.asarray(ctok_iso.encode(t), dtype=np.int64)
        cats = tag_iso.tag_session_slice(ids, 0, len(ids))
        iso_raw.append((ids, cats, np.ones(len(ids), dtype=bool)))
        iso_elide.append(upgrade_3gram_c8_and_elide(ids, cats, tag_iso, nl_iso, keep_side=70, min_dead_run=192, line_align=True, seam_mask_len=4))

    o2_raw = []
    o2_elide_line = []
    o2_elide_rawcut = []
    for t in train_texts:
        ids = np.asarray(ctok_o200k.encode(t), dtype=np.int64)
        cats = tag_o200k.tag_session_slice(ids, 0, len(ids))
        o2_raw.append((ids, cats, np.ones(len(ids), dtype=bool)))
        o2_elide_line.append(upgrade_3gram_c8_and_elide(ids, cats, tag_o200k, nl_o200k, keep_side=70, min_dead_run=192, line_align=True, seam_mask_len=4))
        o2_elide_rawcut.append(upgrade_3gram_c8_and_elide(ids, cats, tag_o200k, nl_o200k, keep_side=70, min_dead_run=192, line_align=False, seam_mask_len=0))

    raw_tot = sum(len(d[0]) for d in o2_raw)
    el_tot = sum(len(d[0]) for d in o2_elide_line)
    print(f"Dead-Observation Elision ratio (O200K): {el_tot}/{raw_tot} ({100.0*el_tot/raw_tot:.1f}% kept)", flush=True)

    tw_w0 = build_train_windows(iso_raw, tag_iso, ctok_iso.bos_id, T=256, max_wins=160, scorer_bos=False, win_retag=False, weyl_qmc=False)
    tw_w1 = build_train_windows(o2_raw, tag_o200k, ctok_o200k.bos_id, T=256, max_wins=160, scorer_bos=False, win_retag=False, weyl_qmc=False)
    tw_w2 = build_train_windows(iso_elide, tag_iso, ctok_iso.bos_id, T=256, max_wins=160, scorer_bos=True, win_retag=True, weyl_qmc=True)
    tw_w3 = build_train_windows(o2_elide_line, tag_o200k, ctok_o200k.bos_id, T=256, max_wins=160, scorer_bos=True, win_retag=True, weyl_qmc=True)
    tw_w4 = build_train_windows(o2_elide_rawcut, tag_o200k, ctok_o200k.bos_id, T=256, max_wins=160, scorer_bos=True, win_retag=True, weyl_qmc=True)

    arms = [
        ("W0_ctrl_iso",          tw_w0, ctok_iso,   tag_iso),
        ("W1_o200k_only",        tw_w1, ctok_o200k, tag_o200k),
        ("W2_elide3g_inwin_qmc", tw_w2, ctok_iso,   tag_iso),
        ("W3_stack_o200k_line",  tw_w3, ctok_o200k, tag_o200k),
        ("W4_stack_o200k_raw",   tw_w4, ctok_o200k, tag_o200k),
    ]
    ctrl = None
    for nm, tw, ctok, tag in arms:
        r = run_arm(nm, tw, val_texts, ctok, tag, steps=50, bs=2, seeds=(101, 202))
        if ctrl is None:
            ctrl = r
        d = r["bpb"] - ctrl["bpb"]
        wins = sum(a < b for a, b in zip(r["seeds"], ctrl["seeds"]))
        print(
            f"{nm:24s} | raw_val_bpb={r['bpb']:.5f} (d={d:+.5f}, {wins}/2W) "
            f"| seeds=({r['seeds'][0]:.4f},{r['seeds'][1]:.4f}) | bytes={r['v_bytes']} | {r['dt']:.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
