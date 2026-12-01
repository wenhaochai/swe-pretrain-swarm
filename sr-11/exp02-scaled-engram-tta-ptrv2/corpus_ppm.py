"""CoCoLex-Gated Multi-Order (`5/3`-gram) Resolved-Corpus `<tool_call>` Phrasebook (`CorpusPPM`).

Grounded in:
  - Liu et al. (2024, COLM, arXiv:2401.17377, DIGEST_01 §1.5): Infini-gram unbounded corpus n-gram LM
  - Khandelwal et al. (2019, ICLR 2020, arXiv:1911.00172, DIGEST_01 §1.3): kNN-LM interpolation
  - Santosh et al. (2025, ACL, arXiv:2508.05534, DIGEST_01 §1.12): CoCoLex confidence/entropy-gated lexical mixing
  - Gumaan (2026, arXiv:2608.23651, DIGEST_01 §1.12): resolved-session filtering & session deduplication

Strictly built from `--data/train` non-holdout sessions; strictly prefix-causal (`max_idx == pos`) and `<eos>`-isolated.
"""
import math
import time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

K_ORD = 4
K_TOT = 8  # 4 from 5-gram + 4 from 3-gram
NF_PPM = 9
HASH_MASK_45 = (1 << 45) - 1


def _hash3_torch(t2: torch.Tensor, t1: torch.Tensor, t0: torch.Tensor) -> torch.Tensor:
    h = (t2 * 1000003 + t1 * 2654435761 + t0 * 40503 + 97) & HASH_MASK_45
    return h  # order_tag = 0


def _hash5_torch(t4: torch.Tensor, t3: torch.Tensor, t2: torch.Tensor, t1: torch.Tensor, t0: torch.Tensor) -> torch.Tensor:
    h = (
        t4 * 1099511628211
        + t3 * 1469598103934665603
        + t2 * 1000003
        + t1 * 2654435761
        + t0 * 40503
        + 211
    ) & HASH_MASK_45
    return h | (1 << 45)  # order_tag = 1 at bit 45 of ctx_key


@torch.no_grad()
def build_corpus_ppm(
    toks: np.ndarray,
    cats: np.ndarray,
    offs: np.ndarray,
    meta,
    holdout_set: set,
    eos_id: int,
    seed: int,
    device: torch.device,
    smoke_mode: bool = False,
) -> dict:
    """Builds compact top-4 continuation tables for 3-gram and 5-gram `<tool_call>` contexts."""
    t_build0 = time.perf_counter()
    n_docs = len(offs)
    hold = set(int(x) for x in holdout_set)
    res_arr = meta[0] if (meta is not None and len(meta) >= 1 and meta[0] is not None) else None

    cand_docs = []
    if res_arr is not None and len(res_arr) == n_docs:
        for d in range(n_docs):
            if d not in hold and int(res_arr[d]) == 1:
                cand_docs.append(d)
    if len(cand_docs) < max(8, (n_docs - len(hold)) // 10):
        cand_docs = [d for d in range(n_docs) if d not in hold]
    if not cand_docs:
        cand_docs = list(range(n_docs))

    rng = np.random.default_rng((seed, 20261201))
    max_docs = 32 if smoke_mode else min(len(cand_docs), 14000)
    if len(cand_docs) > max_docs:
        sel_docs = np.sort(rng.choice(cand_docs, size=max_docs, replace=False))
    else:
        sel_docs = np.asarray(cand_docs, dtype=np.int64)

    min_pair_cnt = 1 if smoke_mode else 3
    min_ctx_tot = 2 if smoke_mode else 5
    max_entries = 4096 if smoke_mode else 450000

    packed_chunks5 = []
    packed_chunks3 = []
    tot_transitions = 0
    max_transitions = 200000 if smoke_mode else 14000000

    # Collect session-deduplicated `<tool_call>` transitions (`cats` in {5, 6, 7})
    batch_p5, batch_p3 = [], []
    batch_len = 0
    for d in sel_docs:
        lo, hi = int(offs[d, 0]), int(offs[d, 1])
        if hi - lo < 6:
            continue
        c_slice = cats[lo + 1:hi]
        # Target positions `p` (relative to `lo`, predicting `toks[lo + p + 1]`) inside `<tool_call>`
        q_rel = np.flatnonzero((c_slice == 5) | (c_slice == 6) | (c_slice == 7))
        if len(q_rel) == 0:
            continue
        seg = np.asarray(toks[lo:hi], dtype=np.int64)
        if eos_id >= 0 and len(seg) > 0 and seg[-1] == eos_id:
            seg = seg[:-1]
        q_rel = q_rel[q_rel + 1 < len(seg)]
        if len(q_rel) == 0:
            continue
        if eos_id >= 0 and np.any(seg == eos_id):
            continue
        nxt = seg[q_rel + 1] & 0xFFFF

        q3 = q_rel[q_rel >= 2]
        if len(q3) > 0:
            n3 = nxt[q_rel >= 2]
            t2, t1, t0 = seg[q3 - 2], seg[q3 - 1], seg[q3]
            h3 = ((t2 * 1000003 + t1 * 2654435761 + t0 * 40503 + 97) & HASH_MASK_45).astype(np.int64)
            p3 = np.unique((h3 << 16) | n3)  # per-session deduplication!
            batch_p3.append(p3)
            batch_len += len(p3)

        q5 = q_rel[q_rel >= 4]
        if len(q5) > 0:
            n5 = nxt[q_rel >= 4]
            t4, t3, t2, t1, t0 = seg[q5 - 4], seg[q5 - 3], seg[q5 - 2], seg[q5 - 1], seg[q5]
            h5 = (
                (
                    t4 * 1099511628211
                    + t3 * 1469598103934665603
                    + t2 * 1000003
                    + t1 * 2654435761
                    + t0 * 40503
                    + 211
                )
                & HASH_MASK_45
            ).astype(np.int64) | (np.int64(1) << 45)
            p5 = np.unique((h5 << 16) | n5)  # per-session deduplication!
            batch_p5.append(p5)
            batch_len += len(p5)

        if batch_len >= 1000000:
            if batch_p3:
                packed_chunks3.append(np.concatenate(batch_p3))
                batch_p3.clear()
            if batch_p5:
                packed_chunks5.append(np.concatenate(batch_p5))
                batch_p5.clear()
            tot_transitions += batch_len
            batch_len = 0
            if tot_transitions >= max_transitions:
                break

    if batch_p3:
        packed_chunks3.append(np.concatenate(batch_p3))
    if batch_p5:
        packed_chunks5.append(np.concatenate(batch_p5))
    tot_transitions += batch_len

    all_parts = packed_chunks3 + packed_chunks5
    if not all_parts:
        empty = {
            "keys": torch.zeros(0, dtype=torch.int64),
            "cands": torch.zeros((0, K_ORD), dtype=torch.int32),
            "probs": torch.zeros((0, K_ORD), dtype=torch.float16),
            "log_tot": torch.zeros(0, dtype=torch.float16),
            "wb_conc": torch.zeros(0, dtype=torch.float16),
            "stats": {"n_keys": 0, "build_s": round(time.perf_counter() - t_build0, 2)},
        }
        return empty

    arr_np = np.concatenate(all_parts)
    del all_parts, packed_chunks3, packed_chunks5
    sort_dev = device if device.type == "cuda" else torch.device("cpu")
    p_t = torch.from_numpy(arr_np).to(sort_dev)
    del arr_np
    p_t, _ = torch.sort(p_t)
    uniq_p, counts = torch.unique_consecutive(p_t, return_counts=True)
    del p_t

    keep = counts >= min_pair_cnt
    uniq_p = uniq_p[keep]
    counts = counts[keep]

    if uniq_p.numel() == 0:
        return {
            "keys": torch.zeros(0, dtype=torch.int64),
            "cands": torch.zeros((0, K_ORD), dtype=torch.int32),
            "probs": torch.zeros((0, K_ORD), dtype=torch.float16),
            "log_tot": torch.zeros(0, dtype=torch.float16),
            "wb_conc": torch.zeros(0, dtype=torch.float16),
            "stats": {"n_keys": 0, "build_s": round(time.perf_counter() - t_build0, 2)},
        }

    ctx_keys = uniq_p >> 16
    nxt_toks = (uniq_p & 0xFFFF).to(torch.int32)
    del uniq_p

    # Group consecutive identical `ctx_keys`
    u_keys, inv_idx, n_dist = torch.unique_consecutive(ctx_keys, return_inverse=True, return_counts=True)
    n_u = u_keys.numel()
    tot_cnt = torch.zeros(n_u, dtype=torch.int64, device=sort_dev)
    tot_cnt.scatter_add_(0, inv_idx, counts)

    valid_ctx = tot_cnt >= min_ctx_tot
    if int(valid_ctx.sum().item()) > max_entries:
        # Select exact top-`max_entries` contexts across both 5-grams and 3-grams without tie-induced hash truncation!
        is_5g_u = ((u_keys >> 45) == 1).float()
        score_u = torch.where(valid_ctx, tot_cnt.float() + 1.5 * is_5g_u, torch.full_like(is_5g_u, -1.0))
        _, top_idx = torch.topk(score_u, k=max_entries, largest=True, sorted=False)
        valid_ctx = torch.zeros_like(valid_ctx)
        valid_ctx[top_idx] = True

    # Sort pairs by (ctx_key ASC, count DESC) to extract top K_ORD per context cleanly
    pair_valid = valid_ctx[inv_idx]
    ctx_v = ctx_keys[pair_valid]
    nxt_v = nxt_toks[pair_valid]
    cnt_v = counts[pair_valid]

    if ctx_v.numel() == 0:
        return {
            "keys": torch.zeros(0, dtype=torch.int64),
            "cands": torch.zeros((0, K_ORD), dtype=torch.int32),
            "probs": torch.zeros((0, K_ORD), dtype=torch.float16),
            "log_tot": torch.zeros(0, dtype=torch.float16),
            "wb_conc": torch.zeros(0, dtype=torch.float16),
            "stats": {"n_keys": 0, "build_s": round(time.perf_counter() - t_build0, 2)},
        }

    # Secondary sort by count descending within each ctx_key
    order_cnt = torch.argsort(cnt_v, descending=True, stable=True)
    ctx_s = ctx_v[order_cnt]
    nxt_s = nxt_v[order_cnt]
    cnt_s = cnt_v[order_cnt]
    order_ctx = torch.argsort(ctx_s, descending=False, stable=True)
    ctx_s = ctx_s[order_ctx]
    nxt_s = nxt_s[order_ctx]
    cnt_s = cnt_s[order_ctx]

    final_keys, grp_counts = torch.unique_consecutive(ctx_s, return_counts=True)
    if final_keys.numel() > max_entries:
        keep_n = max_entries
        pair_end = int(grp_counts[:keep_n].sum().item())
        final_keys = final_keys[:keep_n]
        grp_counts = grp_counts[:keep_n]
        ctx_s = ctx_s[:pair_end]
        nxt_s = nxt_s[:pair_end]
        cnt_s = cnt_s[:pair_end]

    n_f = final_keys.numel()
    starts = torch.zeros(n_f, dtype=torch.int64, device=sort_dev)
    if n_f > 1:
        starts[1:] = grp_counts[:-1].cumsum(0)

    # Totals over all retained pairs per context
    grp_id = torch.repeat_interleave(torch.arange(n_f, device=sort_dev), grp_counts)
    tot_f = torch.zeros(n_f, dtype=torch.float32, device=sort_dev)
    tot_f.scatter_add_(0, grp_id, cnt_s.float())

    cands_out = torch.full((n_f, K_ORD), 0, dtype=torch.int32, device=sort_dev)
    probs_out = torch.zeros((n_f, K_ORD), dtype=torch.float32, device=sort_dev)
    for k in range(K_ORD):
        has_k = grp_counts > k
        idx_k = (starts + k).clamp_max(max(0, nxt_s.numel() - 1))
        cands_out[:, k] = torch.where(has_k, nxt_s[idx_k], torch.zeros_like(nxt_s[idx_k]))
        probs_out[:, k] = torch.where(has_k, cnt_s[idx_k].float() / tot_f.clamp_min(1.0), torch.zeros_like(tot_f))

    wb_conc = tot_f / (tot_f + grp_counts.float())
    log_tot = torch.log1p(tot_f)

    n_5g = int(((final_keys >> 45) == 1).sum().item())
    n_3g = n_f - n_5g
    return {
        "keys": final_keys.cpu().contiguous(),
        "cands": cands_out.cpu().contiguous(),
        "probs": probs_out.to(torch.float16).cpu().contiguous(),
        "log_tot": log_tot.to(torch.float16).cpu().contiguous(),
        "wb_conc": wb_conc.to(torch.float16).cpu().contiguous(),
        "stats": {
            "n_docs": int(len(sel_docs)),
            "raw_pairs": int(tot_transitions),
            "n_keys": int(n_f),
            "n_5g": n_5g,
            "n_3g": n_3g,
            "build_s": round(time.perf_counter() - t_build0, 2),
        },
    }


class CorpusPPMGate(nn.Module):
    """CoCoLex neural-confidence & Witten-Bell concentration gated log-bonus over CorpusPPM candidates."""

    def __init__(self):
        super().__init__()
        # NF_PPM (9) + 3 LM confidence features (cand_lp, max_lp_margin, lm_ent) = 12
        self.net = nn.Sequential(nn.Linear(NF_PPM + 3, 32), nn.SiLU(), nn.Linear(32, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, -5.5)

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        # f[:, :, 0] is valid indicator; f[:, :, 1] is log(prob + 1e-6); f[:, :, 2] is order_is_5
        b = self.net(f).squeeze(-1) + 0.65 * f[:, :, 1] + 0.35 * f[:, :, 2]
        return b.clamp(-24.0, 8.0).masked_fill(f[:, :, 0] <= 0.0, -80.0)


class CorpusPPMTable:
    """Device-resident sorted key table supporting sub-millisecond `torch.searchsorted` lookup."""

    def __init__(self, pkg: dict, device: torch.device):
        self.device = device
        self.keys = pkg["keys"].to(device=device, dtype=torch.int64).contiguous()
        self.cands = pkg["cands"].to(device=device, dtype=torch.int64).contiguous()
        self.probs = pkg["probs"].to(device=device, dtype=torch.float32).contiguous()
        self.log_tot = pkg["log_tot"].to(device=device, dtype=torch.float32).contiguous()
        self.wb_conc = pkg["wb_conc"].to(device=device, dtype=torch.float32).contiguous()
        self.n_keys = int(self.keys.numel())

    @torch.no_grad()
    def query(self, ids: torch.Tensor, qpos: torch.Tensor, eos_id: int = -1):
        """Strictly prefix-causal query at positions `qpos` (`[M]`, predicting `ids[qpos + 1]`)."""
        M_q = int(qpos.numel())
        dev = self.device
        if M_q == 0 or self.n_keys == 0:
            return (
                torch.zeros(0, dtype=torch.long, device=dev),
                torch.zeros((0, K_TOT), dtype=torch.long, device=dev),
                torch.zeros((0, K_TOT, NF_PPM), dtype=torch.float32, device=dev),
            )

        n_tok = int(ids.numel())
        if eos_id >= 0 and n_tok > 1:
            starts = torch.zeros(n_tok, dtype=torch.bool, device=dev)
            starts[0] = True
            starts[1:] = ids[:-1] == eos_id
            pos_starts = torch.nonzero(starts).reshape(-1)
            seg_id = torch.cumsum(starts.to(torch.long), dim=0) - 1
            doc_pos = torch.arange(n_tok, dtype=torch.long, device=dev) - pos_starts[seg_id]
        else:
            doc_pos = torch.arange(n_tok, dtype=torch.long, device=dev)

        dp_q = doc_pos.index_select(0, qpos)
        ok3 = dp_q >= 2
        ok5 = dp_q >= 4

        t0 = ids.index_select(0, qpos)
        t1 = ids.index_select(0, (qpos - 1).clamp_min(0))
        t2 = ids.index_select(0, (qpos - 2).clamp_min(0))
        t3 = ids.index_select(0, (qpos - 3).clamp_min(0))
        t4 = ids.index_select(0, (qpos - 4).clamp_min(0))

        k5 = _hash5_torch(t4, t3, t2, t1, t0)
        k3 = _hash3_torch(t2, t1, t0)

        idx5 = torch.searchsorted(self.keys, k5).clamp_max(self.n_keys - 1)
        hit5 = ok5 & (self.keys.index_select(0, idx5) == k5)

        idx3 = torch.searchsorted(self.keys, k3).clamp_max(self.n_keys - 1)
        hit3 = ok3 & (self.keys.index_select(0, idx3) == k3)

        any_hit = hit5 | hit3
        if not bool(any_hit.any()):
            return (
                torch.zeros(0, dtype=torch.long, device=dev),
                torch.zeros((0, K_TOT), dtype=torch.long, device=dev),
                torch.zeros((0, K_TOT, NF_PPM), dtype=torch.float32, device=dev),
            )

        sel = torch.nonzero(any_hit).reshape(-1)
        q_out = qpos.index_select(0, sel)
        idx5_s = idx5.index_select(0, sel)
        idx3_s = idx3.index_select(0, sel)
        h5_s = hit5.index_select(0, sel)
        h3_s = hit3.index_select(0, sel)

        c5 = self.cands.index_select(0, idx5_s)  # [S, 4]
        p5 = self.probs.index_select(0, idx5_s) * h5_s[:, None].float()
        lt5 = self.log_tot.index_select(0, idx5_s) * h5_s.float()
        wb5 = self.wb_conc.index_select(0, idx5_s) * h5_s.float()

        c3 = self.cands.index_select(0, idx3_s)  # [S, 4]
        p3 = self.probs.index_select(0, idx3_s) * h3_s[:, None].float()
        lt3 = self.log_tot.index_select(0, idx3_s) * h3_s.float()
        wb3 = self.wb_conc.index_select(0, idx3_s) * h3_s.float()

        c_all = torch.cat([c5, c3], dim=1)  # [S, 8]
        S = int(q_out.numel())
        feats = torch.zeros((S, K_TOT, NF_PPM), dtype=torch.float32, device=dev)

        v5 = p5 > 0.0
        v3 = p3 > 0.0
        # Deduplicate if a 3-gram candidate equals an active 5-gram candidate in the same row
        dup3 = (c3[:, :, None] == c5[:, None, :]) & v5[:, None, :]
        v3 = v3 & (~dup3.any(dim=-1))
        p3 = torch.where(v3, p3, torch.zeros_like(p3))

        v_all = torch.cat([v5, v3], dim=1)
        p_all = torch.cat([p5, p3], dim=1)
        ord5_flag = torch.cat([torch.ones_like(p5), torch.zeros_like(p3)], dim=1)
        lt_all = torch.cat([lt5[:, None].expand(-1, K_ORD), lt3[:, None].expand(-1, K_ORD)], dim=1)
        wb_all = torch.cat([wb5[:, None].expand(-1, K_ORD), wb3[:, None].expand(-1, K_ORD)], dim=1)
        both_hit = (h5_s & h3_s).float()[:, None].expand(-1, K_TOT)
        rank_feat = torch.tensor([0.0, 0.33, 0.67, 1.0, 0.0, 0.33, 0.67, 1.0], device=dev)[None, :].expand(S, -1)
        dp_log = (torch.log1p(dp_q.index_select(0, sel).float()) / 10.0)[:, None].expand(-1, K_TOT)

        feats[:, :, 0] = v_all.float()
        feats[:, :, 1] = torch.log(p_all.clamp_min(1e-5)) / 4.0
        feats[:, :, 2] = ord5_flag
        feats[:, :, 3] = p_all
        feats[:, :, 4] = lt_all / 8.0
        feats[:, :, 5] = wb_all
        feats[:, :, 6] = both_hit
        feats[:, :, 7] = rank_feat
        feats[:, :, 8] = dp_log
        return q_out, c_all, feats


def enrich_ppm(logits_rows: torch.Tensor, cands: torch.Tensor, feats: torch.Tensor):
    lse = torch.logsumexp(logits_rows, dim=-1, keepdim=True)
    lp = logits_rows.gather(1, cands) - lse
    max_lp = logits_rows.max(dim=1, keepdim=True).values - lse
    probs = (logits_rows - lse).exp()
    ent = -(probs * (logits_rows - lse)).sum(dim=-1, keepdim=True) / 6.0
    ff = torch.cat(
        [
            feats,
            (lp.clamp(min=-24.0) / 6.0)[:, :, None],
            (max_lp / 3.0)[:, None, :].expand(-1, K_TOT, -1),
            ent[:, None, :].expand(-1, K_TOT, -1),
        ],
        dim=2,
    )
    return ff, lse, lp


@torch.no_grad()
def apply_ppm_bonus(
    ids: torch.Tensor,
    call_pos: torch.Tensor,
    logits: torch.Tensor,
    table: CorpusPPMTable,
    gate: CorpusPPMGate,
    eos_id: int = -1,
    scale: float = 1.0,
):
    if table is None or gate is None or table.n_keys == 0 or call_pos.numel() == 0:
        return logits
    q_out, c_all, feats = table.query(ids, call_pos, eos_id=eos_id)
    if q_out.numel() == 0:
        return logits
    log_sc = math.log(max(1e-6, float(scale))) if abs(float(scale) - 1.0) > 1e-6 else 0.0
    for n in range(0, int(q_out.numel()), 1024):
        sl = slice(n, n + 1024)
        z = q_out[sl]
        c = c_all[sl]
        f = feats[sl]
        rows = logits.index_select(0, z)
        ff, lse, lp = enrich_ppm(rows, c, f)
        b = gate(ff) + log_sc
        good = f[:, :, 0] > 0.0
        r, k = torch.where(good)
        if r.numel() > 0:
            # Since c_all is deduplicated per row (v3 excludes active c5), direct update is exact!
            logits[z[r], c[r, k]] = lse[r, 0] + torch.logaddexp(lp[r, k], b[r, k])
    return logits
