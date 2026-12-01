"""<eos>-Safe Multi-Format RenderCopyV2: Causal Prefix-Only Transducer Copy Bonus.

Upgrades sr-67/rendercopy.py with:
  1. Strict `<eos>` / `<bos>` state reset: clears all streams, hash tables, span/header trackers,
     and in_call state on document boundaries -> 0% cross-document bleed, 100% causal.
  2. Multi-format gutter strippers for coding-agent tool outputs -> RFC-8259 JSON-escaped BPE stream:
       - `cat -n` / `nl`: leading `   123\t` line-number gutters
       - `grep -n` / `rg -n`: leading `path/to/file.py:123:` prefixes
       - Unified diff (`git diff` / `diff -u`): leading `+`/`-` non-header markers
  3. OOS Wolpert calibration: fitted on unseen-repo `wolpert_docs` ON TOP of full ensemble
     (TTT + PointerV2) logits, monotonically guarded on disjoint unseen-repo `holdout_docs`.
"""
import collections
import json
import math
import re
import time
from typing import Optional

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

K_CAND = 12
N_FEAT = 14

_RE_CAT_GUTTER = re.compile(r"(?m)^ {0,8}[0-9]{1,7}\t")
_RE_GREP_GUTTER = re.compile(r"(?m)^[A-Za-z0-9_./-]{1,120}:[0-9]{1,7}:")
_RE_DIFF_GUTTER = re.compile(r"(?m)^[+-](?![+-]{2})")


def _tok_pb(tok):
    if hasattr(tok, "pb"):
        return tok.pb
    return [tok.decode([i]).encode("utf-8", errors="ignore") for i in range(tok.get_vocab_size())]


def _tok_specials(tok) -> dict:
    if hasattr(tok, "special_tokens"):
        return dict(tok.special_tokens)
    out = {}
    for s in (
        "<|begin_of_text|>", "<|end_of_text|>", "<|start_header_id|>", "<|end_header_id|>",
        "<|eot_id|>", "<think>", "</think>", "<tool_call>", "</tool_call>",
        "<tool_response>", "</tool_response>",
    ):
        tid = tok.token_to_id(s)
        if tid is not None:
            out[s] = int(tid)
    return out


def _tok_encode(tok, s: str):
    if hasattr(tok, "special_tokens"):
        return tok.encode(s)
    return tok.encode(s, add_special_tokens=False).ids


def _tok_decode(tok, ids):
    if hasattr(tok, "special_tokens"):
        return tok.decode(ids)
    return tok.decode(list(ids), skip_special_tokens=False)


def candidates(ids, tok):
    """Strictly causal, stateless, `<eos>`-safe multi-format copy candidate extraction.

    Returns `(qpos [M], cands [M, K_CAND], feats [M, K_CAND, N_FEAT])`.
    Invariant: at position `i`, only continuations `j <= i` (tokens already observed in the current doc)
    and rendered spans whose closing tag occurred at `<= i` are present in the hash tables.
    """
    raw = [int(x) for x in (ids.tolist() if hasattr(ids, "tolist") else ids)]
    n_seq = len(raw)
    if n_seq < 4:
        return (
            np.zeros((0,), dtype=np.int64),
            np.zeros((0, K_CAND), dtype=np.int64),
            np.zeros((0, K_CAND, N_FEAT), dtype=np.float32),
        )

    pb = _tok_pb(tok)
    starts = _tok_specials(tok)
    eos_id = int(getattr(tok, "eos_id", starts.get("<|end_of_text|>", -1)))
    bos_id = int(getattr(tok, "bos_id", starts.get("<|begin_of_text|>", -1)))
    response = int(starts.get("<tool_response>", -1))
    endresp = int(starts.get("</tool_response>", -1))
    think = int(starts.get("<think>", -1))
    endthink = int(starts.get("</think>", -1))
    call = int(starts.get("<tool_call>", -1))
    endcall = int(starts.get("</tool_call>", -1))
    shdr = int(starts.get("<|start_header_id|>", -1))
    ehdr = int(starts.get("<|end_header_id|>", -1))
    eot = int(starts.get("<|eot_id|>", -1))

    streams = [raw]
    closed = [-1]
    tables = [[{}, {}], [{}, {}]]  # [raw_role, rendered_role] x [t1, t3]
    doc_start = 0

    def reset_doc(cur_i: int):
        nonlocal doc_start, in_call, call_lo, last_field, tail, span_start, hdr_start, user_start
        streams[:] = [raw]
        closed[:] = [-1]
        tables[0][0].clear()
        tables[0][1].clear()
        tables[1][0].clear()
        tables[1][1].clear()
        doc_start = cur_i + 1
        in_call = False
        call_lo = cur_i + 1
        last_field = 0
        tail = b""
        span_start = None
        hdr_start = None
        user_start = None

    def add(seqno: int, j: int, min_j: int = 0):
        s = streams[seqno]
        if j <= min_j:
            return
        t1, t3 = tables[int(seqno != 0)]
        key = s[j - 1]
        q = t1.get(key)
        if q is None:
            q = t1[key] = collections.deque(maxlen=6)
        q.append((seqno, j))
        if j - min_j >= 3:
            key3 = (s[j - 3], s[j - 2], key)
            q3 = t3.get(key3)
            if q3 is None:
                q3 = t3[key3] = collections.deque(maxlen=32)
            q3.append((seqno, j))

    def render(lo: int, hi: int):
        if hi <= lo:
            return
        # Cap giant spans to keep CPU render latency O(T) tiny
        if hi - lo > 16384:
            lo = hi - 16384
        text = _tok_decode(tok, raw[lo:hi])
        variants = [text]
        s_cat = _RE_CAT_GUTTER.sub("", text)
        if s_cat != text:
            variants.append(s_cat)
        s_grep = _RE_GREP_GUTTER.sub("", text)
        if s_grep != text and s_grep != s_cat:
            variants.append(s_grep)
        if "\n+" in text or "\n-" in text:
            s_diff = _RE_DIFF_GUTTER.sub("", text)
            if s_diff != text and s_diff not in variants:
                variants.append(s_diff)
        seen_z = set()
        for s in variants:
            z = json.dumps(s, ensure_ascii=False)[1:-1]
            if z == text or z in seen_z:
                continue
            seen_z.add(z)
            src = _tok_encode(tok, z)
            if len(src) < 2:
                continue
            no = len(streams)
            streams.append(src)
            closed.append(hi)
            for j in range(1, len(src)):
                add(no, j, 0)

    in_call = False
    call_lo = 0
    last_field = 0
    tail = b""
    span_start = None
    hdr_start = None
    user_start = None
    qpos, cands, feats = [], [], []

    for i, tid in enumerate(raw):
        if tid == eos_id or tid == bos_id:
            reset_doc(i)
            continue
        if i > doc_start:
            add(0, i, doc_start)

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
        elif (tid == endresp and endresp >= 0) or (tid == endthink and endthink >= 0):
            render(doc_start if span_start is None else span_start, i)
            span_start = None

        if tid == call and call >= 0:
            in_call = True
            call_lo = i
            last_field = 0
            tail = b""
        elif tid == endcall and endcall >= 0:
            in_call = False
        if not in_call:
            continue

        if 0 <= tid < len(pb):
            tail = (tail + pb[tid])[-48:]
        for f_idx, key_b in enumerate((b'"old_str":', b'"new_str":', b'"path":', b'"command":', b'"file_text":'), 1):
            if key_b in tail:
                last_field = f_idx

        best = {}
        key3_cur = (raw[i - 2], raw[i - 1], tid) if (i - doc_start) >= 2 else None
        for role, (t1, t3) in enumerate(tables):
            seen = set()
            q_list = (t3.get(key3_cur, ()) if key3_cur is not None else (), t1.get(tid, ()))
            for q in q_list:
                for no, j in reversed(q):
                    if (no, j) in seen:
                        continue
                    seen.add((no, j))
                    s = streams[no]
                    n = 1
                    min_src = doc_start if no == 0 else 0
                    limit = min(120, i - doc_start + 1, j - min_src)
                    while n < limit and s[j - 1 - n] == raw[i - n]:
                        n += 1
                    age = i - (closed[no] if no else j)
                    nxt = s[j]
                    score = math.log1p(n) - 0.025 * math.log1p(max(0, age))
                    ent = best.get(nxt)
                    if ent is None:
                        ent = [(-9.0, 0, 0), (-9.0, 0, 0), 0, 0]
                        best[nxt] = ent
                    ent[2 + role] += 1
                    if score > ent[role][0]:
                        ent[role] = (score, n, max(0, age))
        if not best:
            continue

        ordered = sorted(best, key=lambda x: max(best[x][0][0], best[x][1][0]), reverse=True)[:K_CAND]
        ii = [0] * K_CAND
        ff = np.zeros((K_CAND, N_FEAT), dtype=np.float32)
        n_best_log = math.log1p(len(best)) / 3.0
        pos_in_call = min(1.0, math.log1p(max(0, i - call_lo)) / 6.0)
        for k_i, t_cand in enumerate(ordered):
            r, e, rc, ec = best[t_cand]
            ii[k_i] = t_cand
            ff[k_i] = [
                1.0,
                math.log1p(r[1]),
                math.log1p(e[1]),
                math.log1p(rc),
                math.log1p(ec),
                math.log1p(r[2]) / 10.0,
                math.log1p(e[2]) / 10.0,
                n_best_log,
                pos_in_call,
                float(last_field == 1),
                float(last_field == 2),
                float(last_field == 3),
                float(last_field == 4),
                float(last_field == 5),
            ]
        qpos.append(i)
        cands.append(ii)
        feats.append(ff)

    return (
        np.asarray(qpos, dtype=np.int64),
        np.asarray(cands, dtype=np.int64).reshape(-1, K_CAND),
        np.asarray(feats, dtype=np.float32).reshape(-1, K_CAND, N_FEAT),
    )


class RenderCopyBonus(nn.Module):
    """Lightweight 576-param strictly causal log-linear copy bonus over RenderCopyV2 candidates."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(N_FEAT + 2, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, -4.0)

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        b = self.net(f).squeeze(-1) + 1.5 * torch.maximum(f[:, :, 1], f[:, :, 2])
        return b.clamp(-20.0, 12.0).masked_fill(f[:, :, 0] == 0.0, -80.0)


def enrich_features(rows: torch.Tensor, c: torch.Tensor, f: torch.Tensor):
    lse = torch.logsumexp(rows, dim=-1, keepdim=True)
    lp = rows.gather(1, c) - lse
    max_lp = (rows.max(dim=1, keepdim=True).values - lse) / 3.0
    ff = torch.cat(
        [
            f,
            (lp.clamp(min=-24.0) / 6.0).unsqueeze(-1),
            max_lp.unsqueeze(1).expand(-1, K_CAND, -1),
        ],
        dim=2,
    )
    return ff, lse, lp


@torch.no_grad()
def apply_rendercopy_v2(ids_1d: torch.Tensor, tok, logits_2d: torch.Tensor, net: RenderCopyBonus) -> torch.Tensor:
    """Apply `<eos>`-safe RenderCopyV2 bonus in-place on `logits_2d` (`[T, V]`, float32)."""
    pos, cc, ff = candidates(ids_1d.detach().cpu().numpy(), tok)
    if len(pos) == 0:
        return logits_2d
    dev = logits_2d.device
    for n in range(0, len(pos), 512):
        sl = slice(n, min(n + 512, len(pos)))
        z = torch.as_tensor(pos[sl], dtype=torch.long, device=dev)
        c = torch.as_tensor(cc[sl], dtype=torch.long, device=dev)
        f = torch.as_tensor(ff[sl], dtype=torch.float32, device=dev)
        rows = logits_2d.index_select(0, z)
        f_en, lse, lp = enrich_features(rows, c, f)
        b = net(f_en)
        good = f[:, :, 0] != 0.0
        r_idx, k_idx = torch.where(good)
        if r_idx.numel() > 0:
            logits_2d[z[r_idx], c[r_idx, k_idx]] = lse[r_idx, 0] + torch.logaddexp(lp[r_idx, k_idx], b[r_idx, k_idx])
    return logits_2d


def fit_and_gate_rendercopy_v2(
    runner,
    ctok,
    toks,
    cats,
    offs,
    wolpert_docs,
    holdout_docs,
    device: torch.device,
    rank: int,
    world: int,
    out_path: str,
    epochs: int = 40,
    lr: float = 1.5e-2,
) -> dict:
    """Fit RenderCopyBonus strictly OOS on `wolpert_docs` ON TOP of `runner.logits()`, and gate on `holdout_docs`."""
    from ensemble_cal import shard_docs_balanced

    t0 = time.perf_counter()
    T_ctx = int(runner.context)

    def _collect_doc_cache(doc_list):
        my_docs = shard_docs_balanced(doc_list, offs, rank, world, max_len=T_ctx)
        cache = []
        tot_base_nll = 0.0
        tot_bytes = 0.0
        for doc in my_docs:
            lo, hi = int(offs[doc, 0]), int(offs[doc, 1])
            if hi - lo > T_ctx:
                lo = hi - T_ctx
            if hi - lo < 8:
                continue
            ids_np = np.array(toks[lo:hi], dtype=np.int64)
            tags_np = np.array(cats[lo + 1 : hi], dtype=np.uint8)
            arg_mask = (tags_np == 6) | (tags_np == 7)
            if not arg_mask.any():
                continue
            ids_t = torch.from_numpy(ids_np).to(device)
            with torch.no_grad():
                lg = runner.logits(ids_t.unsqueeze(0))[0].float()  # [L, V]
            # Base BPB on all arg positions
            arg_pos = np.flatnonzero(arg_mask)
            arg_pos_t = torch.from_numpy(arg_pos).to(device=device, dtype=torch.long)
            arg_tgt_t = ids_t[arg_pos_t + 1]
            with torch.no_grad():
                base_nll_doc = float(F.cross_entropy(lg[arg_pos_t], arg_tgt_t, reduction="sum").item())
            tot_base_nll += base_nll_doc
            tot_bytes += float(ctok.pb_lens[ids_np[arg_pos + 1]].sum())

            # Extract RenderCopyV2 candidates restricted to valid arg positions
            pos, cc, ff = candidates(ids_np, ctok)
            if len(pos) > 0:
                keep = (pos < len(ids_np) - 1) & arg_mask[np.minimum(pos, len(ids_np) - 2)]
                pos = pos[keep]
                cc = cc[keep]
                ff = ff[keep]
            if len(pos) > 0:
                z = torch.as_tensor(pos, dtype=torch.long, device=device)
                c = torch.as_tensor(cc, dtype=torch.long, device=device)
                f = torch.as_tensor(ff, dtype=torch.float32, device=device)
                tgt = ids_t[z + 1]
                rows = lg.index_select(0, z)
                with torch.no_grad():
                    f_en, lse, lp = enrich_features(rows, c, f)
                    tgt_lp = rows.gather(1, tgt[:, None]).squeeze(1) - lse.squeeze(1)
                    # Which candidate index matches target (if any)?
                    hit = (c == tgt[:, None]) & (f[:, :, 0] != 0.0)
                cache.append((f_en.detach(), lp.detach(), tgt_lp.detach(), hit.detach(), (f[:, :, 0] != 0.0).detach()))
            del lg
        return cache, tot_base_nll, tot_bytes

    tr_cache, tr_base_nll, tr_bytes = _collect_doc_cache(wolpert_docs)
    va_cache, va_base_nll, va_bytes = _collect_doc_cache(holdout_docs)

    def _cache_delta_nll(net, cache):
        """Exact NLL delta (new_nll - base_nll) over cached positions!

        Notice: replacing `logits[z, c] = lse + logaddexp(lp, b)` shifts the normalizing constant by:
            Z_new / Z_old = 1 + sum_{k good} exp(b_k)
        and shifts the target log-prob by:
            delta_num = log(1 + exp(b_hit - tgt_lp))  if target is in cands else 0
            delta_nll = log(1 + sum_{k good} exp(b_k)) - delta_num
        This is 100% EXACT and avoids materializing any `[N, V]` tensor during training!
        """
        tot_d = torch.zeros((), dtype=torch.float32, device=device)
        n_pos = 0
        for f_en, lp, tgt_lp, hit, good in cache:
            b = net(f_en)  # [M, K]
            # log(1 + sum_k exp(b_k)) = logaddexp(0, logsumexp(b, dim=-1))
            lse_b = torch.logsumexp(b, dim=-1)
            d_z = F.softplus(lse_b)  # log(1 + exp(lse_b))
            has_hit = hit.any(dim=-1)
            b_hit = (b.masked_fill(~hit, -1e9)).max(dim=-1).values
            d_num = torch.where(has_hit, F.softplus(b_hit - tgt_lp), torch.zeros_like(d_z))
            tot_d = tot_d + (d_z - d_num).sum()
            n_pos += int(f_en.shape[0])
        return tot_d, n_pos

    net = RenderCopyBonus().to(device)
    if world > 1 and dist.is_initialized():
        for p in net.parameters():
            dist.broadcast(p.data, src=0)

    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
    params = list(net.parameters())

    for ep in range(epochs):
        net.train()
        opt.zero_grad(set_to_none=True)
        d_tr, n_tr = _cache_delta_nll(net, tr_cache)
        st = torch.tensor([float(n_tr)], dtype=torch.float32, device=device)
        if world > 1 and dist.is_initialized():
            dist.all_reduce(st)
        tot_n = max(1.0, float(st[0].item()))
        loss = d_tr / tot_n
        if n_tr > 0:
            loss.backward()
        if world > 1 and dist.is_initialized():
            for p in params:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                dist.all_reduce(p.grad)
        torch.nn.utils.clip_grad_norm_(params, 2.0)
        opt.step()

    net.eval()
    with torch.no_grad():
        d_va, _ = _cache_delta_nll(net, va_cache)
    va_st = torch.tensor([va_base_nll, float(d_va.item()), va_bytes], dtype=torch.float64, device=device)
    if world > 1 and dist.is_initialized():
        dist.all_reduce(va_st)
    base_nll, delta_nll, byt = [float(x) for x in va_st.tolist()]
    bpb_base = (base_nll / math.log(2.0)) / max(1.0, byt)
    bpb_rc = ((base_nll + delta_nll) / math.log(2.0)) / max(1.0, byt)
    keep = (delta_nll < -1e-4) and (byt > 0.0)
    if world > 1 and dist.is_initialized():
        kf = torch.tensor([1 if keep else 0], dtype=torch.int32, device=device)
        dist.broadcast(kf, src=0)
        keep = bool(int(kf.item()) == 1)

    if keep and rank == 0:
        torch.save(net.state_dict(), out_path)
    if world > 1 and dist.is_initialized():
        dist.barrier()

    info = {
        "fit_s": round(time.perf_counter() - t0, 2),
        "holdout_bpb_base": round(bpb_base, 6),
        "holdout_bpb_rc": round(bpb_rc, 6),
        "holdout_delta": round(bpb_rc - bpb_base, 6),
        "holdout_bytes": int(byt),
        "kept": bool(keep),
    }
    if rank == 0:
        print(
            f"[rendercopy_v2] fit={info['fit_s']:.1f}s holdout: "
            f"base={bpb_base:.5f} -> rc_v2={bpb_rc:.5f} (delta={bpb_rc - bpb_base:+.5f}) kept={keep}",
            flush=True,
        )
    return info
