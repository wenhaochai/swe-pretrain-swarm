"""Out-of-Fold Ensemble-Stacked PointerV2: 4-Head Zone-Aware Dual-Hash SessionPointer over (raw, esc, flip, unesc).

Builds on:
  - `sr-45/scaled-pointer-stack@c63d73f` & `sr-46/synthesis-specialist`: SessionPointer copy mechanism (`Merity et al. 2017`; `Grave et al. 2017`).
  - `sr-68/exp01-hybrid-ptrv2-swigluttt-900s`: 4-head (raw, esc, flip, unesc) x 10-hash x 5-zone PointerV2.
  - Out-of-Fold Stacking (`Wolpert 1992`, `DIGEST_01 §2` / `sr-40 #b2d76a9`): fits ensemble temperatures,
    mixture weights, and PointerV2 strictly on repo-stratified `/data/train` sessions held out from trunk
    gradient steps so multi-epoch trunk memorization cannot bias pointer gate calibration.
"""
import math
import os
import re
import time
from typing import List, Sequence, Tuple

import numpy as np
import torch
from torch import nn
import torch.distributed as dist
import torch.nn.functional as F


CANON_NGRAMS = (1, 2, 3, 4, 6, 10)
EXACT_NGRAMS = (1, 2, 4, 8)
N_HASHES = len(CANON_NGRAMS) + len(EXACT_NGRAMS)  # 10
N_VIEWS = 4  # raw, esc, flip, unesc
N_ZONES = 5  # 0:other/user, 1:think, 2:tool_call, 3:tool_response, 4:pre-first-eot(system)
CTRL_PER_HEAD = N_HASHES + 3 + N_ZONES  # 18
_GUT_RE = re.compile(rb"^(\n)? *\d+\t")


def concat_ensemble_hidden(hs_list: Sequence[torch.Tensor], eps: float = 1e-5) -> torch.Tensor:
    """Unit-RMS normalizes each trunk's hidden state before concatenation for balanced multi-trunk geometry."""
    if len(hs_list) == 1:
        h0 = hs_list[0]
        hf = h0.float()
        return (hf * torch.rsqrt(hf.square().mean(dim=-1, keepdim=True) + eps)).to(h0.dtype)
    dt = hs_list[0].dtype
    normed = []
    for h in hs_list:
        hf = h.float()
        normed.append((hf * torch.rsqrt(hf.square().mean(dim=-1, keepdim=True) + eps)).to(dt))
    return torch.cat(normed, dim=-1)


def combine_ensemble_logits_chunked(
    logits_list: Sequence[torch.Tensor],
    inv_temps: Sequence[float],
    mix_weights: Sequence[float],
    chunk_rows: int = 4096,
) -> torch.Tensor:
    """Probability-space log-mixture `log sum_k pi_k softmax(logits_k * inv_T_k)` in bounded-memory row chunks."""
    K = len(logits_list)
    assert K >= 1
    if K == 1:
        inv_t0 = float(inv_temps[0]) if inv_temps else 1.0
        lg0 = logits_list[0].float()
        return lg0 if abs(inv_t0 - 1.0) <= 1e-6 else (lg0 * inv_t0)

    N, V = logits_list[0].shape
    dev = logits_list[0].device
    out = torch.empty((N, V), dtype=torch.float32, device=dev)
    log_pis = [math.log(max(1e-8, float(w))) for w in mix_weights]
    inv_ts = [float(t) for t in inv_temps]

    for a in range(0, N, chunk_rows):
        b = min(a + chunk_rows, N)
        acc = F.log_softmax(logits_list[0][a:b].float() * inv_ts[0], dim=-1) + log_pis[0]
        for k in range(1, K):
            lpk = F.log_softmax(logits_list[k][a:b].float() * inv_ts[k], dim=-1) + log_pis[k]
            acc = torch.logaddexp(acc, lpk)
        out[a:b].copy_(acc)
    return out


def build_tables(tok, canon):
    """Build canonical key lookup + 4 emission tables (raw, esc, flip, unesc) from fitted CopyTikTok."""
    V = tok.vocab_size
    raw = torch.arange(V, dtype=torch.long)
    esc = raw.clone()
    flip = raw.clone()
    unesc = raw.clone()
    keys = torch.as_tensor(canon, dtype=torch.long).clone()
    mr = tok.mergeable_ranks
    for raw_b, i in mr.items():
        b = _GUT_RE.sub(lambda m: m.group(1) or b"", raw_b)
        src = _GUT_RE.sub(lambda m: m.group(1) or b"", tok.pb[int(keys[i])])
        raw[i] = mr.get(b, i)
        e = (
            src.replace(b"\\", b"\\\\")
            .replace(b'"', b'\\"')
            .replace(b"\n", b"\\n")
            .replace(b"\r", b"\\r")
            .replace(b"\t", b"\\t")
        )
        esc[i] = mr.get(e, int(raw[i]))
        flip[i] = mr.get(b[1:] if b.startswith(b" ") else b" " + b, int(raw[i]))
        u = (
            b.replace(b"\\n", b"\n")
            .replace(b"\\r", b"\r")
            .replace(b"\\t", b"\t")
            .replace(b'\\"', b'"')
            .replace(b"\\\\", b"\\")
        )
        unesc[i] = mr.get(u, int(raw[i]))
        if src.strip():
            keys[i] = mr.get(src.strip().lower(), int(keys[i]))
    return keys, torch.stack((raw, esc, flip, unesc))


def extract_special_ids(tok, eos_id: int, eot_id: int) -> dict:
    def _tid(s):
        v = tok.token_to_id(s)
        return -1 if v is None else int(v)

    return {
        "eos": int(eos_id),
        "eot": int(eot_id) if eot_id >= 0 else _tid("<|eot_id|>"),
        "think_en": _tid("<think>"),
        "think_ex": _tid("</think>"),
        "call_en": _tid("<tool_call>"),
        "call_ex": _tid("</tool_call>"),
        "resp_en": _tid("<tool_response>"),
        "resp_ex": _tid("</tool_response>"),
    }


def call_positions(ids: torch.Tensor, enter: int, leave: int, eot: int, eos: int = -1) -> torch.Tensor:
    """Strictly causal `<tool_call>` token positions via cummax, resetting cleanly at `<|eot_id|>` / `<eos>`."""
    if enter < 0 or ids.numel() == 0:
        return torch.empty(0, dtype=torch.long, device=ids.device)
    idx = torch.arange(1, len(ids) + 1, device=ids.device)
    start = torch.where(ids == enter, idx, 0).cummax(0).values
    end_mask = torch.zeros_like(ids, dtype=torch.bool)
    if leave >= 0:
        end_mask = end_mask | (ids == leave)
    if eot >= 0:
        end_mask = end_mask | (ids == eot)
    if eos >= 0:
        end_mask = end_mask | (ids == eos)
    end = torch.where(end_mask, idx, 0).cummax(0).values
    return torch.nonzero(start > end).flatten()


def _causal_doc_ids(ids: torch.Tensor, eos_id: int) -> torch.Tensor:
    """Strictly causal document segment ID matching `doc_boundaries_and_pos` (`doc_id[t]` depends only on `ids[:t]`)."""
    T = ids.shape[0]
    if T == 0:
        return torch.empty(0, dtype=torch.long, device=ids.device)
    starts = torch.zeros(T, dtype=torch.long, device=ids.device)
    starts[0] = 1
    if T > 1 and eos_id >= 0:
        starts[1:] = (ids[:-1] == int(eos_id)).to(torch.long)
    return torch.cumsum(starts, dim=0) - 1


def causal_zone_ids(ids: torch.Tensor, sids: dict) -> torch.Tensor:
    """Strictly causal O(T) GPU zone classifier per position j in {0..4}."""
    T = ids.shape[0]
    dev = ids.device
    if T == 0:
        return torch.empty(0, dtype=torch.long, device=dev)
    idx = torch.arange(1, T + 1, device=dev)
    eot = sids.get("eot", -1)
    eos = sids.get("eos", -1)
    doc_starts = torch.zeros(T, dtype=torch.bool, device=dev)
    doc_starts[0] = True
    if T > 1 and eos >= 0:
        doc_starts[1:] = ids[:-1] == eos
    t_doc = torch.where(doc_starts, idx, 0).cummax(0).values

    rst = doc_starts.clone()
    if eot >= 0:
        rst = rst | (ids == eot)
    if eos >= 0:
        rst = rst | (ids == eos)
    t_rst = torch.where(rst, idx, 0).cummax(0).values

    def _in_span(en_k: str, ex_k: str) -> torch.Tensor:
        en = sids.get(en_k, -1)
        ex = sids.get(ex_k, -1)
        if en < 0:
            return torch.zeros(T, dtype=torch.bool, device=dev)
        s = torch.where(ids == en, idx, 0).cummax(0).values
        em = rst | (ids == ex) if ex >= 0 else rst
        e = torch.where(em, idx, 0).cummax(0).values
        return s > e

    in_think = _in_span("think_en", "think_ex")
    in_call = _in_span("call_en", "call_ex")
    in_resp = _in_span("resp_en", "resp_ex")

    z = torch.zeros(T, dtype=torch.long, device=dev)
    z = torch.where(t_rst <= t_doc, torch.full_like(z, 4), z)
    z = torch.where(in_think, torch.full_like(z, 1), z)
    z = torch.where(in_call, torch.full_like(z, 2), z)
    z = torch.where(in_resp, torch.full_like(z, 3), z)
    return z


def _prefix_hashes(seq: torch.Tensor, doc_id: torch.Tensor, orders: tuple) -> list:
    """Strictly causal intra-document polynomial rolling hashes (`0` leakage across `<eos>`)."""
    L = len(seq)
    SENT = 131071
    out = []
    for n in orders:
        u = seq + 1
        for lag in range(1, n):
            if lag < L:
                prev_tok = torch.where(doc_id[lag:] == doc_id[:-lag], seq[:-lag] + 1, SENT)
                padded = torch.cat([torch.full((lag,), SENT, dtype=seq.dtype, device=seq.device), prev_tok], dim=0)
                u = u * 1000003 + padded
            else:
                u = u * 1000003 + SENT
        out.append(u)
    return out


class SessionPointerV2(nn.Module):
    def __init__(self, d: int, canon: torch.Tensor, emissions: torch.Tensor, head_dim: int = 64):
        super().__init__()
        self.d = int(d)
        self.head_dim = int(head_dim)
        self.register_buffer("canon", canon.long())
        self.register_buffer("emissions", emissions.long())  # [4, V]
        h_tot = N_VIEWS * self.head_dim
        self.key = nn.Linear(self.d, h_tot, bias=False)
        self.valkey = nn.Linear(self.d, h_tot, bias=False)
        self.query = nn.Linear(self.d, h_tot, bias=False)
        self.ctrl_in = nn.Linear(self.d, 96)
        self.ctrl_out = nn.Linear(96, N_VIEWS * CTRL_PER_HEAD)
        self.mix = nn.Sequential(nn.Linear(96 + 2 + N_VIEWS * 3, 64), nn.SiLU(), nn.Linear(64, 1 + N_VIEWS))

        nn.init.zeros_(self.ctrl_out.weight)
        per_head_init = torch.tensor(
            [1.8, 1.4, 1.0, 1.0, 1.0, 1.0]
            + [0.6, 0.8, 0.8, 0.8]
            + [0.2, 0.0, 0.0]
            + [0.0, 0.0, 0.0, 0.0, 0.0],
            dtype=torch.float32,
        )
        self.ctrl_out.bias.data.copy_(per_head_init.repeat(N_VIEWS))
        nn.init.zeros_(self.mix[-1].weight)
        self.mix[-1].bias.data.copy_(torch.tensor([2.0, 0.0, -0.8, -1.8, -1.8], dtype=torch.float32))

    def prepare(self, ids: torch.Tensor, h: torch.Tensor, sids: dict):
        hf = h.float()
        T = len(ids)
        doc_id = _causal_doc_ids(ids, int(sids.get("eos", -1)))
        k_prev = F.pad(self.key(hf)[:-1], (0, 0, 1, 0)) if T > 1 else torch.zeros_like(self.valkey(hf))
        if T > 1:
            same_prev = (doc_id[1:] == doc_id[:-1]).unsqueeze(-1)
            k_prev[1:] = torch.where(same_prev, k_prev[1:], torch.zeros_like(k_prev[1:]))
            k_prev[0].zero_()
        z = self.valkey(hf) + k_prev
        z = F.normalize(z.view(T, N_VIEWS, self.head_dim), dim=-1).permute(1, 0, 2).contiguous()  # [4, T, hd]
        c = self.canon[ids]
        hashes = _prefix_hashes(c, doc_id, CANON_NGRAMS) + _prefix_hashes(ids, doc_id, EXACT_NGRAMS)
        orders = CANON_NGRAMS + EXACT_NGRAMS
        zones = causal_zone_ids(ids, sids)
        return z, hashes, orders, zones, doc_id, self.emissions[:, ids]

    def forward(self, ids: torch.Tensor, h: torch.Tensor, pos: torch.Tensor, lm: torch.Tensor, state, target=None):
        keys, hashes, orders, zones, doc_id, emissions = state
        T = len(ids)
        Q = len(pos)
        if Q == 0:
            return lm if target is None else (torch.zeros(0, device=ids.device), torch.zeros(0, device=ids.device))
        dev = ids.device

        hq = h[pos].float()
        u = F.silu(self.ctrl_in(hq))  # [Q, 96]
        ctrl = self.ctrl_out(u).view(Q, N_VIEWS, CTRL_PER_HEAD)
        qp = F.normalize(self.query(hq).view(Q, N_VIEWS, self.head_dim), dim=-1)  # [Q, 4, hd]

        j = torch.arange(T, device=dev)
        lag = pos[:, None] - j[None, :]  # [Q, T]
        lag_log = torch.log1p(lag.clamp_min(0).float())
        same_doc = doc_id[pos, None] == doc_id[None, :]
        future_mask = (lag < 0) | (~same_doc)

        same_masks = []
        same_prev_doc = torch.zeros(T, dtype=torch.bool, device=dev)
        if T > 1:
            same_prev_doc[1:] = doc_id[1:] == doc_id[:-1]
        for n, hx in zip(orders, hashes):
            hx_prev = F.pad(hx[:-1], (1, 0)) if T > 1 else torch.zeros_like(hx)
            same = (
                (hx[pos, None] == hx_prev[None, :])
                & same_doc
                & same_prev_doc[None, :]
                & (j[None, :] >= n)
                & (pos[:, None] >= n - 1)
            )
            same_masks.append(same)

        lm_lp = F.log_softmax(lm.float(), dim=-1).clamp(min=-80.0)
        lm_top = lm_lp.amax(1, keepdim=True)
        lm_ent = -(lm_lp.exp() * lm_lp).sum(1, keepdim=True)
        features = [u, lm_top, lm_ent]
        experts = []

        for e in range(N_VIEWS):
            fe = ctrl[:, e, :]
            temp = 12.0 + 8.0 * fe[:, N_HASHES + 1 : N_HASHES + 2].tanh()
            s = (qp[:, e, :] @ keys[e].T) * temp
            for k, same in enumerate(same_masks):
                s = s + fe[:, k : k + 1] * same
            s = s - F.softplus(fe[:, N_HASHES : N_HASHES + 1]) * 0.4 * lag_log
            zb = fe[:, N_HASHES + 3 :]
            s = s + zb[:, zones]
            emit = emissions[e]
            lm_emit = lm_lp[:, emit]
            s = s + torch.sigmoid(fe[:, N_HASHES + 2 : N_HASHES + 3]) * lm_emit
            s = s.masked_fill(future_mask, -1e5)

            w = s.softmax(-1)
            peak = s.amax(1, keepdim=True)
            lse = s.logsumexp(1, keepdim=True)
            features.append(peak - lse)
            features.append(peak * 0.1)
            features.append((w * lm_emit).sum(1, keepdim=True))

            if target is None:
                votes = torch.zeros_like(lm_lp).scatter_add_(1, emit.expand(Q, -1), w)
            else:
                votes = (w * (target[:, None] == emit[None, :])).sum(1)
            experts.append(votes)

        gates = self.mix(torch.cat(features, dim=1)).softmax(dim=1)
        if target is None:
            c_mix = sum(gates[:, i + 1 : i + 2] * p for i, p in enumerate(experts))
            return torch.logaddexp(lm_lp + gates[:, :1].clamp_min(1e-15).log(), c_mix.clamp_min(1e-38).log())
        base = lm_lp.gather(1, target[:, None])[:, 0]
        p = gates[:, 0] * base.exp() + sum(gates[:, i + 1] * v for i, v in enumerate(experts))
        return -p.clamp_min(1e-36).log(), -base


def _extract_doc_windows(doc_list: Sequence[int], offs: np.ndarray, T: int, max_windows_per_doc: int = 2) -> List[Tuple[int, int, int]]:
    """Extracts up to `max_windows_per_doc` 32K windows per doc (always including tail window where tool_args concentrate),
    sorted longest-first so `windows[rank::world]` balances sequence lengths across all DDP ranks (`KNOWN_FAILURES.md` #2).
    """
    wins = []
    for d in doc_list:
        lo, hi = int(offs[d, 0]), int(offs[d, 1])
        L = hi - lo
        if L < 4:
            continue
        if L <= T:
            wins.append((L, lo, hi))
        else:
            wins.append((T, hi - T, hi))
            if max_windows_per_doc >= 2 and L >= int(1.5 * T):
                mid_lo = max(lo, (lo + hi - T) // 2)
                if abs(mid_lo - (hi - T)) >= T // 4:
                    wins.append((T, mid_lo, mid_lo + T))
    wins.sort(key=lambda x: (-x[0], x[1]))
    return wins


def fit_ensemble_temp_and_pointer_v2(
    models: Sequence[nn.Module],
    ctok,
    toks: np.ndarray,
    cats: np.ndarray,
    offs: np.ndarray,
    tagger,
    rank: int,
    world: int,
    seed: int,
    ptr_fit_docs: Sequence[int],
    ptr_val_docs: Sequence[int],
    out_dir: str,
    n_steps: int = 360,
    q_per_step: int = 256,
    lr_peak: float = 2.2e-3,
    lr_min: float = 2.0e-4,
    smoke_mode: bool = False,
):
    """Out-of-fold calibration of (1) K-model probability-space temperatures + mixture weights and
    (2) SessionPointerV2 on unseen `/data/train` sessions (`ptr_fit_docs`), validated on `ptr_val_docs`.
    """
    import model as M

    t0 = time.perf_counter()
    K = len(models)
    assert K >= 1
    device = models[0].embed.weight.device
    use_ddp = dist.is_initialized() and world > 1
    T = int(models[0].c["seq_len"])
    d_cat = sum(int(m.c["hidden"]) for m in models)
    sids = extract_special_ids(ctok, int(models[0].c.get("eos_id", M.EOS_ID)), int(models[0].c.get("eot_id", -1)))
    et = sids["eot"]
    bos_align = bool(models[0].c.get("use_bos_align", True))
    bos_id = int(ctok.bos_id)

    ropes = [
        M.rope_tables(T, int(m.c.get("rope_dim", m.c["head_dim"] // 2)), m.c["rope_theta"], device)
        for m in models
    ]

    fit_wins_all = _extract_doc_windows(ptr_fit_docs, offs, T, max_windows_per_doc=(1 if smoke_mode else 2))
    val_wins_all = _extract_doc_windows(ptr_val_docs, offs, T, max_windows_per_doc=1)
    my_fit_wins = fit_wins_all[rank::world]
    my_val_wins = val_wins_all[rank::world]

    def _cache_windows(win_list, cap_qi: int = 768):
        cache = []
        rng_c = np.random.default_rng((seed, 8123, rank))
        for _, lo, hi in win_list:
            ids_np = np.array(toks[lo:hi], dtype=np.int64)
            tags_np = np.array(cats[lo + 1 : hi], dtype=np.uint8)
            if bos_align and len(ids_np) > 0 and int(ids_np[0]) != bos_id:
                if len(ids_np) >= T:
                    ids_np = np.concatenate([[bos_id], ids_np[:-1]])
                    tags_np = np.concatenate([[1], tags_np[:-1]])
                else:
                    ids_np = np.concatenate([[bos_id], ids_np])
                    tags_np = np.concatenate([[1], tags_np])
            if len(ids_np) < 4:
                continue
            qi_arg = np.flatnonzero((tags_np == 6) | (tags_np == 7))
            is_real_args = len(qi_arg) > 0
            if not is_real_args:
                qi_arg = np.arange(min(len(ids_np) - 1, 64), dtype=np.int64)
            if len(qi_arg) > cap_qi:
                sel = np.sort(rng_c.choice(len(qi_arg), size=cap_qi, replace=False))
                qi_use = qi_arg[sel]
            else:
                qi_use = qi_arg

            ids_t = torch.from_numpy(ids_np).to(device=device, dtype=torch.long)
            qi_t = torch.from_numpy(qi_use).to(device=device, dtype=torch.long)
            tgt_t = ids_t[qi_t + 1]
            b_bytes = float(ctok.pb_lens[ids_np[qi_use + 1]].sum()) if is_real_args else 0.0

            with torch.no_grad():
                cu, _, pos, dk = M.doc_boundaries_and_pos(ids_t[None], ctok.eos_id)
                lp = torch.log1p(pos.float() * (1.0 / 16.0))
                sl = (~dk) | (ids_t == et) if et >= 0 else (~dk)
                hs_k = []
                lgs_qi_k = []
                for k_m, m in enumerate(models):
                    hk = m.hidden(
                        ids_t, ropes[k_m][0][pos], ropes[k_m][1][pos], dk, cu, len(ids_t),
                        log_pos=lp, sink_local=sl,
                    ).detach()
                    hs_k.append(hk)
                    Wk = m.lm_head.weight.detach().to(hk.dtype)
                    lgs_qi_k.append((hk.index_select(0, qi_t) @ Wk.t()).float().cpu())
                h_cat = concat_ensemble_hidden(hs_k).detach().cpu()
                del hs_k
            cache.append({
                "ids_cpu": ids_t.cpu(),
                "h_cat_cpu": h_cat,
                "qi_cpu": qi_t.cpu(),
                "tgt_cpu": tgt_t.cpu(),
                "lgs_qi_cpu": lgs_qi_k,
                "is_real_args": is_real_args,
                "arg_bytes": b_bytes,
            })
        return cache

    fit_cache = _cache_windows(my_fit_wins, cap_qi=(128 if smoke_mode else 768))
    val_cache = _cache_windows(my_val_wins, cap_qi=(128 if smoke_mode else 1024))

    # Stage 1: Calibrate K-model probability-space temperatures & mixture weights on unseen `tool_args` tokens!
    inv_temps = [1.0] * K
    mix_weights = [1.0 / float(K)] * K
    ens_cal_info = {"inv_temps": inv_temps, "mix_weights": mix_weights, "ens_cal_gain_bpb": 0.0}

    # Gather per-model logits on real `tool_args` positions (subsampled to <= 4096 rows/rank for <0.5s optimization)
    rng_ens = np.random.default_rng((seed, 5511, rank))
    fit_lg_parts = [[] for _ in range(K)]
    fit_tgts = []
    fit_bytes_loc = 0.0
    for rec in fit_cache:
        if not rec["is_real_args"]:
            continue
        m_q = len(rec["tgt_cpu"])
        take = min(m_q, 96 if not smoke_mode else 32)
        sel = np.sort(rng_ens.choice(m_q, size=take, replace=False)) if take < m_q else np.arange(m_q)
        sel_t = torch.as_tensor(sel, dtype=torch.long)
        for k_m in range(K):
            fit_lg_parts[k_m].append(rec["lgs_qi_cpu"][k_m].index_select(0, sel_t))
        tg_s = rec["tgt_cpu"].index_select(0, sel_t)
        fit_tgts.append(tg_s)
        fit_bytes_loc += float(ctok.pb_lens[tg_s.numpy()].sum())

    val_lg_parts = [[] for _ in range(K)]
    val_tgts = []
    val_bytes_loc = 0.0
    for rec in val_cache:
        if not rec["is_real_args"]:
            continue
        for k_m in range(K):
            val_lg_parts[k_m].append(rec["lgs_qi_cpu"][k_m])
        val_tgts.append(rec["tgt_cpu"])
        val_bytes_loc += rec["arg_bytes"]

    def _eval_ens_nll(lg_k_gpu, tgt_gpu, log_it_p, mix_logit_p):
        if tgt_gpu.numel() == 0:
            return torch.zeros((), dtype=torch.float32, device=device)
        it_v = torch.exp(log_it_p.clamp(-0.5, 0.5))
        log_pi = F.log_softmax(mix_logit_p, dim=0)
        total = torch.zeros((), dtype=torch.float32, device=device)
        for a in range(0, tgt_gpu.numel(), 1024):
            b = min(a + 1024, tgt_gpu.numel())
            tg = tgt_gpu[a:b, None]
            lp0 = F.log_softmax(lg_k_gpu[0][a:b] * it_v[0], dim=-1).gather(1, tg) + log_pi[0]
            for k_m in range(1, K):
                lpk = F.log_softmax(lg_k_gpu[k_m][a:b] * it_v[k_m], dim=-1).gather(1, tg) + log_pi[k_m]
                lp0 = torch.logaddexp(lp0, lpk)
            total = total - lp0.sum()
        return total

    fit_tgt_gpu = torch.cat(fit_tgts, dim=0).to(device) if fit_tgts else torch.empty(0, dtype=torch.long, device=device)
    fit_lgs_gpu = [torch.cat(p, dim=0).to(device) if p else torch.empty((0, ctok.vocab_size), device=device) for p in fit_lg_parts]
    val_tgt_gpu = torch.cat(val_tgts, dim=0).to(device) if val_tgts else torch.empty(0, dtype=torch.long, device=device)
    val_lgs_gpu = [torch.cat(p, dim=0).to(device) if p else torch.empty((0, ctok.vocab_size), device=device) for p in val_lg_parts]

    cnt_vec = torch.tensor([float(fit_tgt_gpu.numel()), fit_bytes_loc, float(val_tgt_gpu.numel()), val_bytes_loc], dtype=torch.float64, device=device)
    if use_ddp:
        dist.all_reduce(cnt_vec, op=dist.ReduceOp.SUM)
    tot_fit_toks, tot_fit_bytes, tot_val_toks, tot_val_bytes = [float(x) for x in cnt_vec.tolist()]

    if tot_fit_toks >= 32:
        log_it = nn.Parameter(torch.zeros(K, dtype=torch.float32, device=device))
        mix_lg = nn.Parameter(torch.zeros(K, dtype=torch.float32, device=device))
        with torch.no_grad():
            base_pair = torch.zeros(2, dtype=torch.float64, device=device)
            base_pair[0] = _eval_ens_nll(fit_lgs_gpu, fit_tgt_gpu, log_it, mix_lg).double()
            base_pair[1] = _eval_ens_nll(val_lgs_gpu, val_tgt_gpu, log_it, mix_lg).double()
            if use_ddp:
                dist.all_reduce(base_pair, op=dist.ReduceOp.SUM)
            per_model_val = []
            for k_m in range(K):
                nll_k = F.cross_entropy(val_lgs_gpu[k_m], val_tgt_gpu, reduction="sum").double() if val_tgt_gpu.numel() > 0 else torch.zeros((), dtype=torch.float64, device=device)
                if use_ddp:
                    dist.all_reduce(nll_k, op=dist.ReduceOp.SUM)
                per_model_val.append(round(float(nll_k.item()) / math.log(2.0) / max(1.0, tot_val_bytes), 6))
            ens_cal_info["per_model_val_bpb"] = per_model_val
            ens_cal_info["uniform_ens_val_bpb"] = round(float(base_pair[1].item()) / math.log(2.0) / max(1.0, tot_val_bytes), 6)

        opt_e = torch.optim.Adam([log_it, mix_lg], lr=0.025)
        e_steps = 12 if smoke_mode else 45
        for _ in range(e_steps):
            opt_e.zero_grad()
            loss_loc = _eval_ens_nll(fit_lgs_gpu, fit_tgt_gpu, log_it, mix_lg) / max(1.0, tot_fit_toks)
            reg = 1e-3 * (log_it.square().sum() + mix_lg.square().sum()) / float(max(1, world))
            (loss_loc + reg).backward()
            if use_ddp:
                dist.all_reduce(log_it.grad, op=dist.ReduceOp.SUM)
                if K > 1:
                    dist.all_reduce(mix_lg.grad, op=dist.ReduceOp.SUM)
                else:
                    mix_lg.grad.zero_()
            elif K == 1 and mix_lg.grad is not None:
                mix_lg.grad.zero_()
            opt_e.step()

        with torch.no_grad():
            new_pair = torch.zeros(2, dtype=torch.float64, device=device)
            new_pair[0] = _eval_ens_nll(fit_lgs_gpu, fit_tgt_gpu, log_it, mix_lg).double()
            new_pair[1] = _eval_ens_nll(val_lgs_gpu, val_tgt_gpu, log_it, mix_lg).double()
            if use_ddp:
                dist.all_reduce(new_pair, op=dist.ReduceOp.SUM)
            fg = (float(base_pair[0].item()) - float(new_pair[0].item())) / math.log(2.0) / max(1.0, tot_fit_bytes)
            vg = (float(base_pair[1].item()) - float(new_pair[1].item())) / math.log(2.0) / max(1.0, tot_val_bytes)
            if fg > 0.0 and (vg >= 0.0 or tot_val_toks < 16):
                inv_temps = [round(float(x), 6) for x in torch.exp(log_it.clamp(-0.5, 0.5)).cpu().tolist()]
                mix_weights = [round(float(x), 6) for x in F.softmax(mix_lg, dim=0).cpu().tolist()]
                ens_cal_info["inv_temps"] = inv_temps
                ens_cal_info["mix_weights"] = mix_weights
                ens_cal_info["ens_cal_gain_bpb"] = round(vg, 6)

    del fit_lgs_gpu, fit_tgt_gpu, val_lgs_gpu, val_tgt_gpu

    # Precompute combined ensemble log-probs on each cached window's `qi` positions (`0` extra matmuls during pointer fit!)
    for cache_set in (fit_cache, val_cache):
        for rec in cache_set:
            rec["ens_lp_cpu"] = combine_ensemble_logits_chunked(
                [t.to(device) for t in rec["lgs_qi_cpu"]], inv_temps, mix_weights, chunk_rows=1024
            ).cpu()
            del rec["lgs_qi_cpu"]

    # Stage 2: Fit SessionPointerV2 (`d = sum(D_k)`) on out-of-fold cached windows (`n_steps` synchronized steps across all ranks!)
    keys, emissions = build_tables(ctok, tagger.canon_lut)
    head = SessionPointerV2(d_cat, keys, emissions).to(device)
    if use_ddp:
        for p in head.parameters():
            dist.broadcast(p.data, src=0)

    optim = torch.optim.AdamW(head.parameters(), lr=lr_peak, weight_decay=8e-3, fused=(device.type == "cuda"))
    rng = np.random.default_rng((seed, 4321, rank))
    total_steps = 16 if smoke_mode else int(n_steps)
    p_numels = [p.numel() for p in head.parameters()]

    head.train()
    last_nll = 0.0
    last_base = 0.0
    for it in range(total_steps):
        frac = float(it) / float(max(1, total_steps - 1))
        lr_cur = lr_min + 0.5 * (lr_peak - lr_min) * (1.0 + math.cos(math.pi * frac))
        optim.param_groups[0]["lr"] = lr_cur

        optim.zero_grad(set_to_none=True)
        if len(fit_cache) > 0:
            rec = fit_cache[int(rng.integers(len(fit_cache)))]
            ids = rec["ids_cpu"].to(device, non_blocking=True)
            h_c = rec["h_cat_cpu"].to(device, non_blocking=True)
            qi_all = rec["qi_cpu"]
            m_q = len(qi_all)
            qsz = min(q_per_step, m_q)
            sel = torch.as_tensor(
                rng.choice(m_q, size=qsz, replace=(m_q < qsz)), dtype=torch.long
            )
            ix = qi_all.index_select(0, sel).to(device, non_blocking=True)
            lm = rec["ens_lp_cpu"].index_select(0, sel).to(device, non_blocking=True)
            tgt = rec["tgt_cpu"].index_select(0, sel).to(device, non_blocking=True)
            state = head.prepare(ids, h_c, sids)
            nll, base = head(ids, h_c, ix, lm, state, tgt)
            loss = nll.mean()
            loss.backward()
            last_nll = float(nll.detach().mean().item())
            last_base = float(base.detach().mean().item())
        else:
            dummy = sum(p.sum() * 0.0 for p in head.parameters())
            dummy.backward()

        if use_ddp:
            grad_flat = torch.cat([
                p.grad.flatten() if p.grad is not None else torch.zeros_like(p).flatten()
                for p in head.parameters()
            ])
            dist.all_reduce(grad_flat, op=dist.ReduceOp.AVG)
            for p, g in zip(head.parameters(), grad_flat.split(p_numels)):
                if p.grad is None:
                    p.grad = g.view_as(p).clone()
                else:
                    p.grad.copy_(g.view_as(p))
        torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
        optim.step()

        if (it % 120 == 0 or it == total_steps - 1) and rank == 0:
            print(
                f"[pointer_v2 oof] step={it+1}/{total_steps} lr={lr_cur:.5f} "
                f"nll={last_nll:.4f} base={last_base:.4f} t={time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    # Evaluate exact out-of-fold validation BPB on `val_cache`
    head.eval()
    stats = torch.zeros(4, dtype=torch.float64, device=device)
    with torch.no_grad():
        for rec in val_cache:
            if not rec["is_real_args"]:
                continue
            ids = rec["ids_cpu"].to(device)
            h_c = rec["h_cat_cpu"].to(device)
            qi_t = rec["qi_cpu"].to(device)
            lm_all = rec["ens_lp_cpu"].to(device)
            tgt_all = rec["tgt_cpu"].to(device)
            state = head.prepare(ids, h_c, sids)
            for a in range(0, len(qi_t), 256):
                b = min(a + 256, len(qi_t))
                nll, base = head(ids, h_c, qi_t[a:b], lm_all[a:b], state, tgt_all[a:b])
                stats[0] += nll.double().sum()
                stats[1] += base.double().sum()
                stats[2] += float(b - a)
            stats[3] += rec["arg_bytes"]

    if use_ddp:
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)

    nll_s, base_s, ntok_s, nbyt_s = [float(x) for x in stats.tolist()]
    bpb_ptr = (nll_s / math.log(2.0)) / max(1.0, nbyt_s)
    bpb_base = (base_s / math.log(2.0)) / max(1.0, nbyt_s)
    ptr_gain = bpb_base - bpb_ptr
    enabled_ptr = bool(ptr_gain > 0.0 or smoke_mode or nbyt_s < 16.0)

    info = dict(ens_cal_info)
    info.update({
        "fit_s": round(time.perf_counter() - t0, 2),
        "oof_fit_windows": len(fit_wins_all),
        "oof_val_windows": len(val_wins_all),
        "val_bpb_ens_base": round(bpb_base, 6),
        "val_bpb_ens_ptr": round(bpb_ptr, 6),
        "val_ptr_delta": round(bpb_ptr - bpb_base, 6),
        "val_tokens": int(ntok_s),
        "val_bytes": int(nbyt_s),
        "pointer_enabled": enabled_ptr,
    })

    if rank == 0:
        print(
            f"[pointer_v2 oof done] t={info['fit_s']:.2f}s K={K} d_cat={d_cat} "
            f"inv_T={inv_temps} mix_w={mix_weights} | "
            f"val_base={bpb_base:.5f} -> val_ptr={bpb_ptr:.5f} ({info['val_ptr_delta']:+.5f}, enabled={enabled_ptr})",
            flush=True,
        )
        if enabled_ptr:
            os.makedirs(out_dir, exist_ok=True)
            torch.save(
                {"d_cat": d_cat, "head_dim": head.head_dim, "state_dict": head.state_dict()},
                os.path.join(out_dir, "pointer_v2.pt"),
            )
    if use_ddp:
        dist.barrier()
    return (head if enabled_ptr else None), inv_temps, mix_weights, sids, info
