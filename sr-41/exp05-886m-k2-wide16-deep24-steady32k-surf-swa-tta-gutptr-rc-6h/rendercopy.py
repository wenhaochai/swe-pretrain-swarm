"""Dataset-Agnostic `<eos>`-Isolated Multi-Gutter-Stripping Causal `RenderCopyV2`.

Strictly causal prefix-only suffix retrieval over ordinary session history and JSON-escaped
rendered spans (`<tool_response>`, `<think>`, `user` turns) after stripping `cat -n`, `grep -n`,
and unified-diff `+/-` line gutters. Zero hardcoded tool or argument field names; uses 14
purely structural match/recency/JSON-lexical features + 2 model-confidence features (609 params).
"""
import collections
import json
import math
import os
import re
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

K = 12
NF = 14
GUTTER_CAT = re.compile(r"(?m)^ {0,8}[0-9]{1,7}\t")
GUTTER_GREP = re.compile(r"(?m)^ {0,8}[0-9]{1,7}[:|] ?")
GUTTER_DIFF = re.compile(r"(?m)^[+-](?![+-]{2})")


def _tok_pb_bytes(tok):
    """Returns list of per-token byte strings for either `CopyTikTok` or HF tokenizers."""
    if hasattr(tok, "pb"):
        return tok.pb
    V = int(getattr(tok, "vocab_size", 32768))
    return [tok.decode([i]).encode("utf-8", errors="ignore") for i in range(V)]


def _tok_special_id(tok, name: str, default: int = -1) -> int:
    st = getattr(tok, "special_tokens", None)
    if isinstance(st, dict) and name in st:
        return int(st[name])
    if hasattr(tok, "token_to_id"):
        v = tok.token_to_id(name)
        if v is not None:
            return int(v)
    return int(default)


def candidates(ids, tok):
    """Return query positions, candidate ids `[Q, K]`, and structural features `[Q, K, NF]`.

    100% strictly causal and stateless across calls; resets all tables on `<eos>`.
    """
    raw = [int(x) for x in (ids.tolist() if hasattr(ids, "tolist") else ids)]
    pb = _tok_pb_bytes(tok)

    response = _tok_special_id(tok, "<tool_response>", -1)
    endresp = _tok_special_id(tok, "</tool_response>", -1)
    think = _tok_special_id(tok, "<think>", -1)
    endthink = _tok_special_id(tok, "</think>", -1)
    call = _tok_special_id(tok, "<tool_call>", -1)
    endcall = _tok_special_id(tok, "</tool_call>", -1)
    shdr = _tok_special_id(tok, "<|start_header_id|>", -1)
    ehdr = _tok_special_id(tok, "<|end_header_id|>", -1)
    eot = _tok_special_id(tok, "<|eot_id|>", -1)
    eos = int(getattr(tok, "eos_id", _tok_special_id(tok, "<|end_of_text|>", -1)))

    streams = [raw]
    closed = [-1]
    tables = [[{}, {}], [{}, {}]]
    seg_start = 0

    def add(seqno: int, j: int):
        s = streams[seqno]
        t1, t3 = tables[int(seqno != 0)]
        key = s[j - 1]
        q = t1.get(key)
        if q is None:
            q = t1[key] = collections.deque(maxlen=5)
        q.append((seqno, j))
        if j >= (seg_start + 3 if seqno == 0 else 3):
            key3 = (s[j - 3], s[j - 2], key)
            q = t3.get(key3)
            if q is None:
                q = t3[key3] = collections.deque(maxlen=30)
            q.append((seqno, j))

    def render(lo: int, hi: int):
        if hi <= lo:
            return
        text = tok.decode(raw[lo:hi])
        variants = [text]
        seen_v = {text}
        for pat in (GUTTER_CAT, GUTTER_GREP, GUTTER_DIFF):
            st = pat.sub("", text)
            if st and st not in seen_v:
                seen_v.add(st)
                variants.append(st)
        for s in variants:
            z = json.dumps(s, ensure_ascii=False)[1:-1]
            if z == text:
                continue
            src = tok.encode(z)
            if len(src) < 2:
                continue
            no = len(streams)
            streams.append(src)
            closed.append(hi)
            for j in range(1, len(src)):
                add(no, j)

    in_call = False
    lo_call = 0
    in_str = False
    esc_next = False
    last_struct = 0  # 1: colon, 2: comma/brace/bracket
    tail = b""

    qpos, cands, feats = [], [], []
    span_start = None
    hdr_start = None
    user_start = None

    for i, tid in enumerate(raw):
        if tid == eos and eos >= 0:
            tables = [[{}, {}], [{}, {}]]
            streams = [raw]
            closed = [-1]
            seg_start = i + 1
            in_call = False
            lo_call = i + 1
            in_str = False
            esc_next = False
            last_struct = 0
            tail = b""
            span_start = None
            hdr_start = None
            user_start = None
            continue

        if i > seg_start:
            add(0, i)  # continuation at `i` is already observed now; never insert `i+1`

        if tid == shdr and shdr >= 0:
            hdr_start = i + 1
        elif tid == ehdr and ehdr >= 0 and hdr_start is not None:
            role_b = b"".join(pb[t] for t in raw[hdr_start:i] if 0 <= t < len(pb)).strip()
            user_start = (i + 1) if role_b == b"user" else None
            hdr_start = None
        elif tid == eot and eot >= 0 and user_start is not None:
            render(user_start, i)
            user_start = None

        if (tid == response and response >= 0) or (tid == think and think >= 0):
            span_start = i + 1
        if (tid == endresp and endresp >= 0) or (tid == endthink and endthink >= 0):
            render(seg_start if span_start is None else span_start, i)
            span_start = None

        if tid == call and call >= 0:
            in_call = True
            lo_call = i
            in_str = False
            esc_next = False
            last_struct = 0
            tail = b""
        if tid == endcall and endcall >= 0:
            in_call = False
        if not in_call:
            continue

        tb = pb[tid] if 0 <= tid < len(pb) else b""
        for bch in tb:
            if in_str:
                if esc_next:
                    esc_next = False
                elif bch == 92:  # '\\'
                    esc_next = True
                elif bch == 34:  # '"'
                    in_str = False
            else:
                if bch == 34:
                    in_str = True
                    esc_next = False
                elif bch == 58:  # ':'
                    last_struct = 1
                elif bch in (44, 123, 125, 91, 93):  # , { } [ ]
                    last_struct = 2
        tail = (tail + tb)[-48:]

        # Purely structural, dataset-agnostic JSON/code context flags
        f_in_str = 1.0 if in_str else 0.0
        f_after_colon = 1.0 if last_struct == 1 else 0.0
        f_after_nl_esc = 1.0 if (
            tail.endswith(b"\\n") or tail.endswith(b"\\t") or tail.endswith(b"\n") or tail.endswith(b"\t")
        ) else 0.0
        f_after_delim = 1.0 if (
            len(tail) > 0 and tail[-1] in (32, 9, 10, 34, 47, 46, 58, 44, 40, 91, 123, 61)
        ) else 0.0
        f_has_esc_seq = 1.0 if (b"\\n" in tail or b"\\t" in tail or b'\\"' in tail) else 0.0

        best = {}
        for role, (t1, t3) in enumerate(tables):
            seen = set()
            q3 = t3.get((raw[i - 2], raw[i - 1], tid), ()) if (i - seg_start) >= 2 else ()
            q1 = t1.get(tid, ())
            for q in (q3, q1):
                for no, j in reversed(q):
                    if (no, j) in seen:
                        continue
                    seen.add((no, j))
                    s = streams[no]
                    n = 1
                    limit = min(120, i - seg_start + 1, j - (seg_start if no == 0 else 0))
                    while n < limit and s[j - 1 - n] == raw[i - n]:
                        n += 1
                    age = i - (closed[no] if no else j)
                    nxt = s[j]
                    score = math.log1p(n) - 0.025 * math.log1p(max(0, age))
                    entry = best.get(nxt)
                    if entry is None:
                        entry = [(-9.0, 0, 0), (-9.0, 0, 0), 0, 0]
                        best[nxt] = entry
                    entry[2 + role] += 1
                    if score > entry[role][0]:
                        entry[role] = (score, n, max(0, age))
        if not best:
            continue

        ordered = sorted(best, key=lambda x: max(best[x][0][0], best[x][1][0]), reverse=True)[:K]
        ii = [0] * K
        ff = np.zeros((K, NF), dtype=np.float32)
        log_nb = math.log1p(len(best)) / 3.0
        log_off = min(1.0, math.log1p(max(0, i - lo_call)) / 6.0)
        for k, t_id in enumerate(ordered):
            r, e, rc, ec = best[t_id]
            ii[k] = t_id
            ff[k] = [
                1.0,
                math.log1p(r[1]),
                math.log1p(e[1]),
                math.log1p(rc),
                math.log1p(ec),
                math.log1p(r[2]) / 10.0,
                math.log1p(e[2]) / 10.0,
                log_nb,
                log_off,
                f_in_str,
                f_after_colon,
                f_after_nl_esc,
                f_after_delim,
                f_has_esc_seq,
            ]
        qpos.append(i)
        cands.append(ii)
        feats.append(ff)

    if not qpos:
        return (
            np.zeros((0,), dtype=np.int64),
            np.zeros((0, K), dtype=np.int64),
            np.zeros((0, K, NF), dtype=np.float32),
        )
    return (
        np.asarray(qpos, dtype=np.int64),
        np.asarray(cands, dtype=np.int64).reshape(-1, K),
        np.asarray(feats, dtype=np.float32).reshape(-1, K, NF),
    )


class RenderCopyBonus(nn.Module):
    """609-parameter strictly causal log-probability residual for multi-gutter rendered spans."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(NF + 2, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, -4.0)

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        b = self.net(f).squeeze(-1) + 1.5 * torch.maximum(f[:, :, 1], f[:, :, 2])
        return b.clamp(-20.0, 12.0).masked_fill(f[:, :, 0] == 0, -80.0)


def enrich(logits: torch.Tensor, c: torch.Tensor, f: torch.Tensor):
    lse = torch.logsumexp(logits, dim=-1, keepdim=True)
    lp = logits.gather(1, c) - lse
    max_lp = ((logits.max(1, keepdim=True).values - lse) / 3.0)[:, None, :].expand(-1, K, -1)
    ff = torch.cat([f, (lp.clamp(min=-24.0) / 6.0)[:, :, None], max_lp], dim=2)
    return ff, lse, lp


def apply_bonus_inplace(ids, tok, logits: torch.Tensor, net: RenderCopyBonus) -> torch.Tensor:
    """Applies `RenderCopyBonus` causally in-place to 2D logits `[T, V]`."""
    pos, cc, ff = candidates(ids, tok)
    if len(pos) == 0:
        return logits
    dev = logits.device
    for n in range(0, len(pos), 512):
        sl = slice(n, n + 512)
        z = torch.as_tensor(pos[sl], device=dev, dtype=torch.long)
        c = torch.as_tensor(cc[sl], device=dev, dtype=torch.long)
        f = torch.as_tensor(ff[sl], device=dev, dtype=torch.float32)
        rows = logits.index_select(0, z).float()
        fe, lse, lp = enrich(rows, c, f)
        b = net(fe)
        good = fe[:, :, 0] != 0
        r_idx, k_idx = torch.where(good)
        if r_idx.numel() > 0:
            logits[z[r_idx], c[r_idx, k_idx]] = (lse[r_idx, 0] + torch.logaddexp(lp[r_idx, k_idx], b[r_idx, k_idx])).to(
                logits.dtype
            )
    return logits


def _eval_doc_bonus_nll(logits_2d: torch.Tensor, ids_np: np.ndarray, am: np.ndarray, pos, cc, ff, net, pb_lens):
    """Exact tool-arg NLL and byte count for a single doc, returning `(base_nll, bonus_nll, n_bytes)`."""
    dev = logits_2d.device
    ids_t = torch.from_numpy(ids_np).to(dev)
    am_t = torch.from_numpy(am).to(dev)
    tgt = ids_t[1:]
    with torch.no_grad():
        base_lg = logits_2d[:-1].float()
        base_nll = float(F.cross_entropy(base_lg[am_t], tgt[am_t], reduction="sum").item())
        mod_lg = base_lg.clone()
        if len(pos) > 0:
            for n in range(0, len(pos), 512):
                sl = slice(n, n + 512)
                valid_p = pos[sl] < mod_lg.shape[0]
                if not valid_p.any():
                    continue
                p_sub = pos[sl][valid_p]
                c_sub = cc[sl][valid_p]
                f_sub = ff[sl][valid_p]
                z = torch.as_tensor(p_sub, device=dev, dtype=torch.long)
                c = torch.as_tensor(c_sub, device=dev, dtype=torch.long)
                f = torch.as_tensor(f_sub, device=dev, dtype=torch.float32)
                rows = mod_lg.index_select(0, z)
                fe, lse, lp = enrich(rows, c, f)
                b = net(fe)
                good = fe[:, :, 0] != 0
                r_idx, k_idx = torch.where(good)
                if r_idx.numel() > 0:
                    mod_lg[z[r_idx], c[r_idx, k_idx]] = lse[r_idx, 0] + torch.logaddexp(lp[r_idx, k_idx], b[r_idx, k_idx])
        bonus_nll = float(F.cross_entropy(mod_lg[am_t], tgt[am_t], reduction="sum").item())
        n_bytes = float(pb_lens[ids_np[1:][am]].sum())
    return base_nll, bonus_nll, n_bytes


def fit_rendercopy_oos(
    ens_model,
    ctok,
    toks,
    cats_mmap,
    offs,
    fit_docs,
    val_docs,
    out_dir: str,
    device,
    rank: int = 0,
    world: int = 1,
    T_max: int = 32768,
    smoke_mode: bool = False,
):
    """Fits 609-param `RenderCopyBonus` on disjoint `fit_docs` and strictly gates on untouched `val_docs`."""
    t0 = time.perf_counter()
    use_ddp = dist.is_initialized() and world > 1
    fit_list = list(fit_docs)[: (2 if smoke_mode else min(32, len(fit_docs)))]
    val_list = list(val_docs)[: (2 if smoke_mode else min(16, len(val_docs)))]
    if not fit_list or not val_list:
        return None, {"enabled": False, "reason": "no_holdout_docs"}

    # 1. Distributed extraction of post-ensemble candidate rows on `fit_list`
    my_fit = fit_list[rank::world]
    loc_feats, loc_lse, loc_lp, loc_tgt_in, loc_base_lp = [], [], [], [], []
    for d_i in my_fit:
        lo, hi = int(offs[d_i, 0]), int(offs[d_i, 1])
        if hi - lo > T_max:
            hi = lo + T_max
        if hi - lo < 8:
            continue
        ids_np = np.array(toks[lo:hi], dtype=np.int64)
        cat_t = np.array(cats_mmap[lo + 1 : hi], dtype=np.uint8)
        am = (cat_t == 6) | (cat_t == 7)
        if not am.any():
            am = np.ones_like(cat_t, dtype=bool)
        pos, cc, ff = candidates(ids_np, ctok)
        if len(pos) == 0:
            continue
        keep = (pos < len(ids_np) - 1) & am[np.minimum(pos, len(am) - 1)]
        if not keep.any():
            continue
        pos, cc, ff = pos[keep], cc[keep], ff[keep]
        ids_t = torch.from_numpy(ids_np[None]).to(device)
        lg = ens_model.logits(ids_t)[0].float()
        with torch.no_grad():
            z = torch.as_tensor(pos, device=device, dtype=torch.long)
            c = torch.as_tensor(cc, device=device, dtype=torch.long)
            f = torch.as_tensor(ff, device=device, dtype=torch.float32)
            rows = lg.index_select(0, z)
            fe, lse, lp = enrich(rows, c, f)
            tgt = torch.as_tensor(ids_np[pos + 1], device=device, dtype=torch.long)
            base_tgt_lp = rows.gather(1, tgt[:, None])[:, 0] - lse[:, 0]
            eq = (c == tgt[:, None]) & (fe[:, :, 0] != 0)
            loc_feats.append(fe.cpu())
            loc_lp.append(lp.cpu())
            loc_tgt_in.append(eq.cpu())
            loc_base_lp.append(base_tgt_lp.cpu())
        del lg

    # Gather extracted compact training rows onto rank 0
    loc_pack = {
        "fe": torch.cat(loc_feats, dim=0) if loc_feats else torch.zeros((0, K, NF + 2), dtype=torch.float32),
        "lp": torch.cat(loc_lp, dim=0) if loc_lp else torch.zeros((0, K), dtype=torch.float32),
        "eq": torch.cat(loc_tgt_in, dim=0) if loc_tgt_in else torch.zeros((0, K), dtype=torch.bool),
        "blp": torch.cat(loc_base_lp, dim=0) if loc_base_lp else torch.zeros((0,), dtype=torch.float32),
    }
    if use_ddp:
        gathered = [None] * world if rank == 0 else None
        dist.gather_object(loc_pack, gathered, dst=0)
    else:
        gathered = [loc_pack]

    net = RenderCopyBonus().to(device)
    n_rows = 0
    if rank == 0:
        all_fe = torch.cat([g["fe"] for g in gathered if g["fe"].shape[0] > 0], dim=0) if any(g["fe"].shape[0] > 0 for g in gathered) else torch.zeros((0, K, NF + 2))
        all_lp = torch.cat([g["lp"] for g in gathered if g["lp"].shape[0] > 0], dim=0) if all_fe.shape[0] > 0 else torch.zeros((0, K))
        all_eq = torch.cat([g["eq"] for g in gathered if g["eq"].shape[0] > 0], dim=0) if all_fe.shape[0] > 0 else torch.zeros((0, K), dtype=torch.bool)
        all_blp = torch.cat([g["blp"] for g in gathered if g["blp"].shape[0] > 0], dim=0) if all_fe.shape[0] > 0 else torch.zeros((0,))
        n_rows = int(all_fe.shape[0])
        if n_rows >= (4 if smoke_mode else 64):
            fe_d = all_fe.to(device)
            lp_d = all_lp.to(device)
            eq_d = all_eq.to(device)
            blp_d = all_blp.to(device)
            opt_r = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
            n_steps = 25 if smoke_mode else 180
            bs = min(n_rows, 2048)
            g_rng = torch.Generator(device=device)
            g_rng.manual_seed(4105)
            for st in range(n_steps):
                if n_rows > bs:
                    idx = torch.randint(0, n_rows, (bs,), generator=g_rng, device=device)
                    fe_b, lp_b, eq_b, blp_b = fe_d[idx], lp_d[idx], eq_d[idx], blp_d[idx]
                else:
                    fe_b, lp_b, eq_b, blp_b = fe_d, lp_d, eq_d, blp_d
                b = net(fe_b)  # [B, K]
                # Exact partition shift: Z_new / Z_old = 1 + sum_{k valid} exp(b_k)
                # since exp(lse + logaddexp(lp_k, b_k)) = exp(lse + lp_k) + exp(lse + b_k)
                sum_eb = torch.exp(b).sum(dim=-1)
                log_z_ratio = torch.log1p(sum_eb)
                # Target log-prob shift: if target == c_k, new_num = logaddexp(blp, b_k), else blp
                has_hit = eq_b.any(dim=-1)
                b_hit = (b.masked_fill(~eq_b, -80.0)).logsumexp(dim=-1)
                tgt_num = torch.where(has_hit, torch.logaddexp(blp_b, b_hit), blp_b)
                loss = -(tgt_num - log_z_ratio).mean()
                opt_r.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt_r.step()
            net.eval()

    if use_ddp:
        n_rows_t = torch.tensor([n_rows], dtype=torch.long, device=device)
        dist.broadcast(n_rows_t, src=0)
        n_rows = int(n_rows_t.item())
        for p in net.parameters():
            dist.broadcast(p.data, src=0)
    net.eval()

    if n_rows < (4 if smoke_mode else 64):
        return None, {"enabled": False, "n_rows": n_rows, "reason": "insufficient_rows"}

    # 2. Strictly untouched OOS validation on `val_list`
    my_val = val_list[rank::world]
    loc_base_nll = 0.0
    loc_mod_nll = 0.0
    loc_bytes = 0.0
    loc_wins = 0
    loc_docs = 0
    for d_i in my_val:
        lo, hi = int(offs[d_i, 0]), int(offs[d_i, 1])
        if hi - lo > T_max:
            hi = lo + T_max
        if hi - lo < 8:
            continue
        ids_np = np.array(toks[lo:hi], dtype=np.int64)
        cat_t = np.array(cats_mmap[lo + 1 : hi], dtype=np.uint8)
        am = (cat_t == 6) | (cat_t == 7)
        if not am.any():
            am = np.ones_like(cat_t, dtype=bool)
        pos, cc, ff = candidates(ids_np, ctok)
        ids_t = torch.from_numpy(ids_np[None]).to(device)
        lg = ens_model.logits(ids_t)[0].float()
        with torch.no_grad():
            bn, mn, nb = _eval_doc_bonus_nll(lg, ids_np, am, pos, cc, ff, net, ctok.pb_lens)
        loc_base_nll += bn
        loc_mod_nll += mn
        loc_bytes += nb
        loc_docs += 1
        if mn < bn:
            loc_wins += 1
        del lg

    st_t = torch.tensor([loc_base_nll, loc_mod_nll, loc_bytes, float(loc_wins), float(loc_docs)], dtype=torch.float64, device=device)
    if use_ddp:
        dist.all_reduce(st_t)
    ln2 = math.log(2.0)
    tot_b = max(1.0, float(st_t[2].item()))
    base_bpb = (float(st_t[0].item()) / ln2) / tot_b
    mod_bpb = (float(st_t[1].item()) / ln2) / tot_b
    gain = base_bpb - mod_bpb
    n_docs_eval = int(st_t[4].item())
    win_rate = float(st_t[3].item()) / max(1, n_docs_eval)

    min_gain = 1e-6 if smoke_mode else 1e-4
    min_wr = 0.0 if smoke_mode else 0.55
    accepted = (gain >= min_gain) and (win_rate >= min_wr)

    info = {
        "enabled": bool(accepted),
        "n_fit_rows": int(n_rows),
        "n_val_docs": n_docs_eval,
        "base_bpb": round(base_bpb, 6),
        "mod_bpb": round(mod_bpb, 6),
        "gain": round(gain, 6),
        "win_rate": round(win_rate, 4),
        "fit_s": round(time.perf_counter() - t0, 2),
    }
    if accepted and rank == 0:
        torch.save({k: v.detach().cpu() for k, v in net.state_dict().items()}, os.path.join(out_dir, "rendercopy.pt"))
    if rank == 0:
        print(
            f"[rendercopy] rows={n_rows} val_docs={n_docs_eval} base={base_bpb:.5f} mod={mod_bpb:.5f} "
            f"gain={gain:+.5f} wr={win_rate:.2f} -> enabled={accepted} ({info['fit_s']:.1f}s)",
            flush=True,
        )
    return (net if accepted else None), info
