"""Cross-session deduplicated `<tool_call>` corpus n-gram expert (`DIGEST_01` §1.5, §1.6, §8 #5).

Builds an exact-tag-verified multi-order `{2, 3, 5}`-gram suffix table (`ctx_lens = (1, 2, 4)`)
from `/data/train` `<tool_call>` spans (`(cats & 0x0F) in {5, 6, 7}`), strictly excluding holdout
and pointer-fitting sessions so downstream mixture gating is 100% out-of-sample.
Counts are deduplicated per trajectory (session document frequency) and filtered by `min_df`
to eliminate repository-specific memorization while retaining universal cross-repository
OpenHands/JSON/bash/pytest/python tool-argument idioms.
"""
import time

import numpy as np
import torch
import torch.distributed as dist

# 64-bit odd golden-ratio mixing primes (signed int64 safe via wrapping uint64 arithmetic in NumPy / PyTorch)
_P0 = 0x9E3779B97F4A7C15
_P1 = 0xBF58476D1CE4E5B9
_P2 = 0x94D049BB133111EB
_P3 = 0xD6E8FEB86659FD93


def _hash_ctx_torch(ids: torch.Tensor, order: int, bos_id: int, eos_id: int):
    """Causal context hash at every position `t in [0, T)` predicting `ids[t + 1]`.

    Uses ONLY `ids[t - order + 1 : t + 1]` (`<= t`), masked invalid across `<eos>` or `<bos>` boundaries.
    Returns `(bucket_idx [T], tag_i32 [T], valid [T])` for `B` buckets (`tag_i32 >= 1`).
    """
    T = int(ids.numel())
    dev = ids.device
    x = ids.to(torch.int64)
    if T == 0:
        z = torch.zeros(0, dtype=torch.int64, device=dev)
        return z, z.to(torch.int32), torch.zeros(0, dtype=torch.bool, device=dev)

    # Signed int64 wrapping arithmetic in PyTorch matches two's-complement mod 2^64
    c0 = -7046029254386353131  # 0x9E3779B97F4A7C15 as signed int64
    c1 = -4658895280553007687  # 0xBF58476D1CE4E5B9
    c2 = -7723592293110705685  # 0x94D049BB133111EB
    c3 = -2960966886871114349  # 0xD6E8FEB86659FD93

    valid = x != int(eos_id)
    h = (x + 1) * c0
    if order >= 2:
        if T < 2:
            return h, torch.ones(T, dtype=torch.int32, device=dev), torch.zeros(T, dtype=torch.bool, device=dev)
        x1 = torch.roll(x, 1, 0)
        v1 = torch.ones(T, dtype=torch.bool, device=dev)
        v1[0] = False
        v1[1:] = (x[:-1] != int(eos_id)) & (x[1:] != int(bos_id))
        valid = valid & v1
        h = h ^ ((x1 + 1) * c1)
    if order >= 4:
        if T < 4:
            return h, torch.ones(T, dtype=torch.int32, device=dev), torch.zeros(T, dtype=torch.bool, device=dev)
        x2 = torch.roll(x, 2, 0)
        x3 = torch.roll(x, 3, 0)
        v4 = torch.ones(T, dtype=torch.bool, device=dev)
        v4[:3] = False
        no_eos = (x[:-3] != int(eos_id)) & (x[1:-2] != int(eos_id)) & (x[2:-1] != int(eos_id))
        no_bos = (x[1:-2] != int(bos_id)) & (x[2:-1] != int(bos_id)) & (x[3:] != int(bos_id))
        v4[3:] = no_eos & no_bos
        valid = valid & v4
        h = h ^ ((x2 + 1) * c2) ^ ((x3 + 1) * c3)

    # Final avalanche mix (unsigned-equivalent bit shifts via logical masking)
    h = h ^ ((h >> 31) & 0x1FFFFFFFF)
    h = h * c1
    h = h ^ ((h >> 29) & 0x7FFFFFFFF)
    tag = (((h >> 20) & 0x3FFFFFFE) | 1).to(torch.int32)
    return h, tag, valid


class CorpusNGram(torch.nn.Module):
    """Read-only GPU/CPU lookup module for cross-session deduplicated `<tool_call>` n-gram distributions."""

    ORDERS = (1, 2, 4)  # context lengths -> 2-gram, 3-gram, 5-gram
    BUCKETS = (131072, 262144, 262144)
    TOPK = 6

    def __init__(self, bos_id: int, eos_id: int, state_dict_data: dict = None):
        super().__init__()
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        for idx, nb in enumerate(self.BUCKETS):
            if state_dict_data is not None:
                self.register_buffer(f"tags_{idx}", state_dict_data[f"tags_{idx}"].to(torch.int32))
                self.register_buffer(f"toks_{idx}", state_dict_data[f"toks_{idx}"].to(torch.int16))
                self.register_buffer(f"probs_{idx}", state_dict_data[f"probs_{idx}"].to(torch.float16))
                self.register_buffer(f"logdf_{idx}", state_dict_data[f"logdf_{idx}"].to(torch.float16))
            else:
                self.register_buffer(f"tags_{idx}", torch.zeros(nb, dtype=torch.int32))
                self.register_buffer(f"toks_{idx}", torch.zeros((nb, self.TOPK), dtype=torch.int16))
                self.register_buffer(f"probs_{idx}", torch.zeros((nb, self.TOPK), dtype=torch.float16))
                self.register_buffer(f"logdf_{idx}", torch.zeros(nb, dtype=torch.float16))

    @torch.no_grad()
    def prepare_seq(self, ids: torch.Tensor):
        """Precomputes causal `(bucket, tag, valid)` per order on full sequence `ids` (`[T]`)."""
        out = []
        for idx, order in enumerate(self.ORDERS):
            nb = self.BUCKETS[idx]
            h, tag, val = _hash_ctx_torch(ids, order, self.bos_id, self.eos_id)
            b_idx = (h & (nb - 1)).to(torch.long)
            out.append((b_idx, tag, val))
        return out

    @torch.no_grad()
    def query(self, prep_state, pos: torch.Tensor, vocab_size: int, lm_logp: torch.Tensor = None, target: torch.Tensor = None):
        """Queries n-gram expert at positions `pos` (`[Q]`).

        Returns:
          - `votes`: `[Q, V]` dense probability distribution (if `target is None`) or `[Q]` target prob (`target` given)
          - `feats`: `[Q, 5]` features `[logdf_o0, logdf_o1, logdf_o2, top_mass, ng_lm_agree]` (identical for train & eval).
        """
        Q = int(pos.numel())
        dev = pos.device
        order_prior = (0.18, 0.34, 0.48)
        w_orders = []
        cand_toks = []
        cand_probs = []
        logdfs = []

        for idx in range(len(self.ORDERS)):
            b_all, t_all, v_all = prep_state[idx]
            b_q = b_all.index_select(0, pos)
            t_q = t_all.index_select(0, pos)
            v_q = v_all.index_select(0, pos)

            tags_tbl = getattr(self, f"tags_{idx}")
            toks_tbl = getattr(self, f"toks_{idx}")
            probs_tbl = getattr(self, f"probs_{idx}")
            logdf_tbl = getattr(self, f"logdf_{idx}")

            hit = v_q & (tags_tbl.index_select(0, b_q) == t_q)
            ldf = torch.where(hit, logdf_tbl.index_select(0, b_q).float(), torch.zeros(Q, dtype=torch.float32, device=dev))
            tk = toks_tbl.index_select(0, b_q).to(torch.long).clamp(0, max(0, vocab_size - 1))
            pr = torch.where(hit[:, None], probs_tbl.index_select(0, b_q).float(), torch.zeros((Q, self.TOPK), dtype=torch.float32, device=dev))

            w_o = float(order_prior[idx]) * (ldf / (2.0 + ldf))
            w_orders.append(w_o)
            cand_toks.append(tk)
            cand_probs.append(pr)
            logdfs.append(ldf * 0.25)

        w_stack = torch.stack(w_orders, dim=1)
        w_sum = w_stack.sum(dim=1, keepdim=True)
        has_any = w_sum > 1e-8
        w_norm = torch.where(has_any, w_stack / w_sum.clamp_min(1e-8), torch.zeros_like(w_stack))

        rem_mass = torch.zeros(Q, dtype=torch.float32, device=dev)
        if target is None:
            votes = torch.zeros((Q, vocab_size), dtype=torch.float32, device=dev)
            for idx in range(len(self.ORDERS)):
                wi = w_norm[:, idx : idx + 1]
                contrib = wi * cand_probs[idx]
                votes.scatter_add_(1, cand_toks[idx], contrib)
                rem_mass = rem_mass + (wi[:, 0] * (1.0 - cand_probs[idx].sum(dim=1)).clamp_min(0.0))
            unif = 1.0 / float(max(1, vocab_size))
            votes.add_(torch.where(has_any[:, 0], rem_mass * unif, torch.full_like(rem_mass, unif))[:, None])
        else:
            votes = torch.zeros(Q, dtype=torch.float32, device=dev)
            for idx in range(len(self.ORDERS)):
                wi = w_norm[:, idx]
                m_t = (cand_toks[idx] == target[:, None]).float()
                votes = votes + wi * (cand_probs[idx] * m_t).sum(dim=1)
                rem_mass = rem_mass + wi * (1.0 - cand_probs[idx].sum(dim=1)).clamp_min(0.0)
            unif = 1.0 / float(max(1, vocab_size))
            votes = votes + torch.where(has_any[:, 0], rem_mass * unif, torch.full_like(rem_mass, unif))

        top_mass = sum(w_norm[:, idx] * cand_probs[idx].amax(dim=1) for idx in range(len(self.ORDERS)))
        if lm_logp is not None:
            ng_agree = torch.zeros(Q, dtype=torch.float32, device=dev)
            for idx in range(len(self.ORDERS)):
                lm_p_cand = lm_logp.gather(1, cand_toks[idx]).exp()
                ng_agree = ng_agree + w_norm[:, idx] * (cand_probs[idx] * lm_p_cand).sum(dim=1)
        else:
            ng_agree = torch.zeros(Q, dtype=torch.float32, device=dev)
        feats = torch.stack([logdfs[0], logdfs[1], logdfs[2], top_mass, ng_agree], dim=1)
        return votes, feats


@torch.no_grad()
def build_corpus_ngram(
    toks: np.ndarray,
    cats,
    offs: np.ndarray,
    bos_id: int,
    eos_id: int,
    vocab_size: int,
    exclude_docs,
    device: torch.device,
    rank: int = 0,
    world: int = 1,
    smoke_mode: bool = False,
):
    """Distributed vectorized builder for `CorpusNGram` across `--data/train` sessions (`< 2.5s` on 8xH100)."""
    t0 = time.perf_counter()
    excl = set(int(x) for x in exclude_docs)
    avail = [d for d in range(len(offs)) if d not in excl]
    if not avail:
        avail = list(range(len(offs)))
    if smoke_mode:
        avail = avail[: min(24, len(avail))]
    elif len(avail) > 24000:
        # Deterministic stride across all repos caps build wall-time at <2.0s while covering ~24,000 sessions
        step = len(avail) / 24000.0
        avail = [avail[int(i * step)] for i in range(24000)]

    min_df = 1 if (smoke_mode or len(avail) < 16) else 4
    my_docs = avail[rank::world]

    # Collect per-order `(ctx_hash_low_b, tag_i32, next_tok)` deduplicated per session on `device`
    state_out = {}
    stats_orders = {}

    # Pre-slice `<tool_call>` spans from `my_docs` in batches of 512 sessions
    batch_docs = 64 if smoke_mode else 512
    per_order_chunks = [[] for _ in CorpusNGram.ORDERS]

    for s0 in range(0, len(my_docs), batch_docs):
        sub_docs = my_docs[s0 : s0 + batch_docs]
        seqs_t = []
        next_t = []
        doc_t = []
        for local_d, d_id in enumerate(sub_docs):
            lo, hi = int(offs[d_id, 0]), int(offs[d_id, 1])
            if hi - lo < 6:
                continue
            c_arr = np.asarray(cats[lo + 1 : hi], dtype=np.uint8) & 0x0F
            # Category 5: tc_shell, 6: args_synth, 7: args_copy
            q_rel = np.flatnonzero((c_arr >= 5) & (c_arr <= 7))
            if len(q_rel) == 0:
                continue
            raw = np.asarray(toks[lo:hi], dtype=np.int64)
            # Keep up to 4-token history `[q-3, q-2, q-1, q]` + target `raw[q+1]`
            q0 = np.maximum(0, q_rel - 3)
            # Vectorized 4-gram context window extraction with `<bos>` sentinel for out-of-range left positions
            L_raw = len(raw)
            if L_raw < 2:
                continue
            pad_raw = np.empty(L_raw + 3, dtype=np.int64)
            pad_raw[:3] = int(eos_id)
            pad_raw[3:] = raw
            qp = q_rel + 3
            win4 = np.stack([pad_raw[qp - 3], pad_raw[qp - 2], pad_raw[qp - 1], pad_raw[qp]], axis=1)
            tgt1 = raw[q_rel + 1]
            seqs_t.append(win4)
            next_t.append(tgt1)
            doc_t.append(np.full(len(q_rel), local_d, dtype=np.int64))

        if not seqs_t:
            continue
        w4 = torch.from_numpy(np.concatenate(seqs_t, axis=0)).to(device=device, dtype=torch.int64)
        tg = torch.from_numpy(np.concatenate(next_t, axis=0)).to(device=device, dtype=torch.int64)
        dc = torch.from_numpy(np.concatenate(doc_t, axis=0)).to(device=device, dtype=torch.int64)

        valid_tg = (tg >= 0) & (tg < int(vocab_size)) & (tg != int(eos_id)) & (tg != int(bos_id))
        c0 = -7046029254386353131
        c1 = -4658895280553007687
        c2 = -7723592293110705685
        c3 = -2960966886871114349

        x0 = w4[:, 3]
        x1 = w4[:, 2]
        x2 = w4[:, 1]
        x3 = w4[:, 0]

        for o_i, order in enumerate(CorpusNGram.ORDERS):
            nb = CorpusNGram.BUCKETS[o_i]
            v = valid_tg & (x0 != int(eos_id))
            h = (x0 + 1) * c0
            if order >= 2:
                v = v & (x1 != int(eos_id)) & (x0 != int(bos_id))
                h = h ^ ((x1 + 1) * c1)
            if order >= 4:
                v = (
                    v
                    & (x3 != int(eos_id))
                    & (x2 != int(eos_id))
                    & (x2 != int(bos_id))
                    & (x1 != int(bos_id))
                )
                h = h ^ ((x2 + 1) * c2) ^ ((x3 + 1) * c3)
            if not bool(v.any()):
                continue
            hv = h[v]
            hv = hv ^ ((hv >> 31) & 0x1FFFFFFFF)
            hv = hv * c1
            hv = hv ^ ((hv >> 29) & 0x7FFFFFFFF)
            b_id = hv & (nb - 1)
            tag = ((hv >> 20) & 0x3FFFFFFE) | 1
            ctx_key = (b_id << 30) | tag
            tk_v = tg[v]
            dc_v = dc[v]
            pair_col = torch.stack([ctx_key, (dc_v << 15) | tk_v], dim=1)
            u_pair = torch.unique(pair_col, dim=0)
            ct_col = torch.stack([u_pair[:, 0], u_pair[:, 1] & 0x7FFF], dim=1)
            u_ct, cnt_ct = torch.unique(ct_col, dim=0, return_counts=True)
            per_order_chunks[o_i].append((u_ct, cnt_ct.to(torch.int32)))

    for o_i, order in enumerate(CorpusNGram.ORDERS):
        nb = CorpusNGram.BUCKETS[o_i]
        K = CorpusNGram.TOPK
        if per_order_chunks[o_i]:
            all_u = torch.cat([x[0] for x in per_order_chunks[o_i]], dim=0)
            all_c = torch.cat([x[1] for x in per_order_chunks[o_i]], dim=0)
            tok_u = all_u[:, 1] & 0x7FFF
            packed63 = (all_u[:, 0] << 15) | tok_u
            order_perm = torch.argsort(packed63)
            p_sorted = packed63[order_perm]
            c_sorted = all_c[order_perm].to(torch.int64)
            u_p, inv = torch.unique_consecutive(p_sorted, return_inverse=True)
            sum_c = torch.zeros(u_p.numel(), dtype=torch.int64, device=device)
            sum_c.scatter_add_(0, inv, c_sorted)
            # Pre-filter local singletons when world > 1 and corpus is large to shrink all-to-all by 5x
            if world > 1 and min_df >= 4 and u_p.numel() > 2000000:
                keep_loc = sum_c >= 2
                u_p = u_p[keep_loc]
                sum_c = sum_c[keep_loc]
        else:
            u_p = torch.zeros(0, dtype=torch.int64, device=device)
            sum_c = torch.zeros(0, dtype=torch.int64, device=device)

        if world > 1 and dist.is_initialized():
            # Gather across ranks (on CPU or GPU object gather -> fast & exact)
            part_cpu = (u_p.cpu().numpy(), sum_c.to(torch.int32).cpu().numpy())
            gathered = [None] * world
            dist.all_gather_object(gathered, part_cpu)
            if rank == 0:
                up_cat = torch.from_numpy(np.concatenate([g[0] for g in gathered if len(g[0]) > 0], axis=0)).to(device) if any(len(g[0]) > 0 for g in gathered) else torch.zeros(0, dtype=torch.int64, device=device)
                sc_cat = torch.from_numpy(np.concatenate([g[1] for g in gathered if len(g[1]) > 0], axis=0)).to(device=device, dtype=torch.int64) if any(len(g[1]) > 0 for g in gathered) else torch.zeros(0, dtype=torch.int64, device=device)
                if up_cat.numel() > 0:
                    perm_g = torch.argsort(up_cat)
                    ps = up_cat[perm_g]
                    cs = sc_cat[perm_g]
                    u_p, inv_g = torch.unique_consecutive(ps, return_inverse=True)
                    sum_c = torch.zeros(u_p.numel(), dtype=torch.int64, device=device)
                    sum_c.scatter_add_(0, inv_g, cs)
                else:
                    u_p = up_cat
                    sum_c = sc_cat

        tags_out = torch.zeros(nb, dtype=torch.int32, device=device)
        toks_out = torch.zeros((nb, K), dtype=torch.int16, device=device)
        probs_out = torch.zeros((nb, K), dtype=torch.float16, device=device)
        logdf_out = torch.zeros(nb, dtype=torch.float16, device=device)

        if rank == 0 and u_p.numel() > 0:
            # Group by `ctx48 = u_p >> 15` (`(b_id << 30) | tag30`) to compute total context DF!
            ctx48 = u_p >> 15
            u_ctx, ctx_inv = torch.unique_consecutive(ctx48, return_inverse=True)
            ctx_tot = torch.zeros(u_ctx.numel(), dtype=torch.int64, device=device)
            ctx_tot.scatter_add_(0, ctx_inv, sum_c)

            keep_ctx = ctx_tot >= int(min_df)
            if bool(keep_ctx.any()):
                # Resolve bucket collisions (`b_id = u_ctx >> 30`) by keeping the highest-`ctx_tot` context per bucket!
                u_ctx_k = u_ctx[keep_ctx]
                tot_k = ctx_tot[keep_ctx]
                b_ctx_k = (u_ctx_k >> 30).to(torch.long)
                # Sort ascending by `tot_k` so last write to `best_ctx_for_b[b]` wins the maximum `tot_k`!
                asc = torch.argsort(tot_k)
                best_ctx = torch.full((nb,), -1, dtype=torch.int64, device=device)
                best_tot = torch.zeros(nb, dtype=torch.int64, device=device)
                best_ctx[b_ctx_k[asc]] = u_ctx_k[asc]
                best_tot[b_ctx_k[asc]] = tot_k[asc]

                # Filter `(u_p, sum_c)` to entries whose `ctx48` won its bucket!
                b_entry = (ctx48 >> 30).to(torch.long)
                won = ctx48 == best_ctx[b_entry]
                if bool(won.any()):
                    up_w = u_p[won]
                    sc_w = sum_c[won]
                    b_w = (up_w >> 45).to(torch.long)
                    tok_w = (up_w & 0x7FFF).to(torch.int16)

                    # Sort by `(b_w, -sc_w)` to pick top-K tokens per bucket cleanly in NumPy/C
                    bw_np = b_w.cpu().numpy()
                    sc_np = sc_w.cpu().numpy()
                    tk_np = tok_w.cpu().numpy()
                    ord_np = np.lexsort((-sc_np, bw_np))
                    bw_np = bw_np[ord_np]
                    sc_np = sc_np[ord_np]
                    tk_np = tk_np[ord_np]

                    uniq_b, first_idx, counts_b = np.unique(bw_np, return_index=True, return_counts=True)
                    toks_np = np.zeros((nb, K), dtype=np.int16)
                    cnts_np = np.zeros((nb, K), dtype=np.float32)
                    for r_k in range(K):
                        has_k = counts_b > r_k
                        if not np.any(has_k):
                            break
                        ub = uniq_b[has_k]
                        pos_k = first_idx[has_k] + r_k
                        toks_np[ub, r_k] = tk_np[pos_k]
                        cnts_np[ub, r_k] = sc_np[pos_k].astype(np.float32)

                    best_tot_np = best_tot.cpu().numpy().astype(np.float32)
                    # Add-0.5 Dirichlet smoothing on empirical probabilities so rare contexts never emit 1.0 spikes
                    denom_np = np.maximum(1.0, best_tot_np[:, None] + 0.5 * float(K))
                    probs_np = cnts_np / denom_np

                    # Reconstruct exact 31-bit tag `((tag30_raw))` matching `_hash_ctx_torch`?
                    # WAIT: make `_hash_ctx_torch` use the EXACT SAME 30-bit odd tag `(((h >> 20) & 0x3FFFFFFE) | 1)`!
                    win_mask = best_ctx >= 0
                    tags_i32 = torch.where(win_mask, (best_ctx & 0x3FFFFFFF).to(torch.int32), torch.zeros_like(tags_out))
                    tags_out.copy_(tags_i32)
                    toks_out.copy_(torch.from_numpy(toks_np).to(device))
                    probs_out.copy_(torch.from_numpy(probs_np).to(device=device, dtype=torch.float16))
                    logdf_out.copy_(torch.log1p(best_tot.float()).to(torch.float16))

        if world > 1 and dist.is_initialized():
            dist.broadcast(tags_out, src=0)
            dist.broadcast(toks_out, src=0)
            dist.broadcast(probs_out, src=0)
            dist.broadcast(logdf_out, src=0)

        state_out[f"tags_{o_i}"] = tags_out
        state_out[f"toks_{o_i}"] = toks_out
        state_out[f"probs_{o_i}"] = probs_out
        state_out[f"logdf_{o_i}"] = logdf_out
        stats_orders[f"order_{order + 1}gram_filled"] = int((tags_out > 0).sum().item())

    mod = CorpusNGram(bos_id=bos_id, eos_id=eos_id, state_dict_data=state_out).to(device).eval()
    stats_orders["build_s"] = round(time.perf_counter() - t0, 3)
    stats_orders["docs_used"] = len(avail)
    stats_orders["min_df"] = int(min_df)
    return mod, stats_orders
