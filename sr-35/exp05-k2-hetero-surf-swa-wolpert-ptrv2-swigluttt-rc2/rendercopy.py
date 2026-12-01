"""RenderCopy-V2: strictly causal, <eos>-safe prefix-only retrieval over raw + JSON-rendered/de-guttered
completed spans (<tool_response>, <think>, and user turns), LPT-balanced for ensemble-level OOS fitting.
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

K, NF = 12, 17
T1_MAXLEN = 16
GUTTER = re.compile(r'(?m)^ {0,8}[0-9]{1,7}\t')
GREP_GUTTER = re.compile(r'(?m)^(?: {0,8}[0-9]{1,7}\t|[^\n\t:]{1,120}:[0-9]{1,6}[:-])')
DIFF_HUNK = re.compile(r'(?m)^@@ -[0-9]')
DIFF_LINE = re.compile(r'(?m)^[+-](?![+-]{2})')
_LOG1P_LUT = tuple(math.log1p(i) for i in range(65537))
_LOG1P_MAX = len(_LOG1P_LUT) - 1


def candidates(ids, tok):
    """Return query positions, candidate ids, match features. Stateless & strictly prefix-only."""
    raw = list(map(int, ids))
    streams = [raw]
    closed = [-1]
    starts = tok.special_tokens
    response = starts.get('<tool_response>', -1)
    endresp = starts.get('</tool_response>', -1)
    think = starts.get('<think>', -1)
    endthink = starts.get('</think>', -1)
    call = starts.get('<tool_call>', -1)
    endcall = starts.get('</tool_call>', -1)
    start_hdr = starts.get('<|start_header_id|>', -1)
    end_hdr = starts.get('<|end_header_id|>', -1)
    eot = starts.get('<|eot_id|>', -1)
    eos_id = getattr(tok, 'eos_id', starts.get('<|end_of_text|>', -1))

    tables = [[{}, {}, {}], [{}, {}, {}]]
    doc_start = 0

    _deque = collections.deque
    _lut = _LOG1P_LUT
    _lut_max = _LOG1P_MAX
    _math_log1p = math.log1p

    def add(seqno, j):
        s = streams[seqno]
        t1, t2, t3 = tables[int(seqno != 0)]
        min_j = doc_start if seqno == 0 else 0
        if j <= min_j:
            return
        entry = (seqno << 24) | j
        k1 = s[j - 1]
        q = t1.get(k1)
        if q is None:
            t1[k1] = entry
        elif type(q) is int:
            t1[k1] = _deque((q, entry), maxlen=T1_MAXLEN)
        else:
            q.append(entry)
        if j >= min_j + 2:
            p1 = s[j - 2]
            k2 = (p1 << 20) | k1
            q = t2.get(k2)
            if q is None:
                t2[k2] = entry
            elif type(q) is int:
                t2[k2] = _deque((q, entry), maxlen=12)
            else:
                q.append(entry)
            if j >= min_j + 3:
                k3 = (((s[j - 3] << 20) | p1) << 20) | k1
                q = t3.get(k3)
                if q is None:
                    t3[k3] = entry
                elif type(q) is int:
                    t3[k3] = _deque((q, entry), maxlen=30)
                else:
                    q.append(entry)

    def render(lo, hi):
        if hi <= lo:
            return
        text = tok.decode(raw[lo:hi])
        stripped = GUTTER.sub('', text)
        grep_stripped = GREP_GUTTER.sub('', text)
        views = [text]
        if stripped != text:
            views.append(stripped)
        if grep_stripped != text and grep_stripped != stripped:
            views.append(grep_stripped)
        if DIFF_HUNK.search(text):
            diff_stripped = DIFF_LINE.sub('', grep_stripped)
            if diff_stripped != grep_stripped and diff_stripped not in views:
                views.append(diff_stripped)
        for s in views:
            z = json.dumps(s, ensure_ascii=False)[1:-1]
            if z == text:
                continue
            src = tok.encode(z)
            no = len(streams)
            streams.append(src)
            closed.append(hi)
            for j in range(1, len(src)):
                add(no, j)

    in_call = False
    lo = 0
    last_field = 0
    tail = b''
    qpos, cands, feats = [], [], []
    span_start = None
    in_hdr = False
    hdr_bytes = b''
    user_start = None
    user_saw_resp = False

    for i, tid in enumerate(raw):
        if tid == eos_id:
            tables = [[{}, {}, {}], [{}, {}, {}]]
            streams = [raw]
            closed = [-1]
            in_call = False
            lo = i + 1
            last_field = 0
            span_start = None
            user_start = None
            user_saw_resp = False
            in_hdr = False
            hdr_bytes = b''
            tail = b''
            doc_start = i + 1
            continue
        if i > doc_start:
            add(0, i)
        if tid == start_hdr:
            in_hdr = True
            hdr_bytes = b''
        elif tid == end_hdr and in_hdr:
            in_hdr = False
            if hdr_bytes.strip() == b'user':
                user_start = i + 1
                user_saw_resp = False
            else:
                user_start = None
                user_saw_resp = False
        elif in_hdr and 0 <= tid < len(tok.pb):
            hdr_bytes += tok.pb[tid]
        elif tid == eot and user_start is not None:
            if not user_saw_resp:
                render(user_start, i)
            user_start = None
            user_saw_resp = False

        if tid == response or tid == think:
            span_start = i + 1
            if tid == response:
                user_saw_resp = True
        if tid == endresp or tid == endthink:
            render(doc_start if span_start is None else span_start, i)
            span_start = None
        if tid == call:
            in_call = True
            lo = i
            last_field = 0
            tail = b''
        if tid == endcall or tid == eot:
            in_call = False
        if not in_call:
            continue
        if 0 <= tid < len(tok.pb):
            tail = (tail + tok.pb[tid])[-48:]
        for f, key in enumerate((b'"old_str":', b'"new_str":', b'"path":', b'"command":', b'"file_text":'), 1):
            if key in tail:
                last_field = f
        best = {}
        has_2 = i >= doc_start + 1
        has_3 = i >= doc_start + 2
        if has_2:
            r_m1 = raw[i - 1]
            qk2 = (r_m1 << 20) | tid
            qk3 = (((raw[i - 2] << 20) | r_m1) << 20) | tid if has_3 else -1
        else:
            qk2 = -1
            qk3 = -1
        for role, (t1, t2, t3) in enumerate(tables):
            seen = set()
            for q in (
                t3.get(qk3) if has_3 else None,
                t2.get(qk2) if has_2 else None,
                t1.get(tid),
            ):
                if q is None:
                    continue
                it = (q,) if type(q) is int else reversed(q)
                for packed in it:
                    if packed in seen:
                        continue
                    seen.add(packed)
                    no = packed >> 24
                    j = packed & 0xFFFFFF
                    s = streams[no]
                    n = 1
                    min_j = doc_start if no == 0 else 0
                    limit = 120
                    d1 = i - doc_start + 1
                    if d1 < limit:
                        limit = d1
                    d2 = j - min_j
                    if d2 < limit:
                        limit = d2
                    while n < limit and s[j - 1 - n] == raw[i - n]:
                        n += 1
                    age = i - (closed[no] if no else j)
                    if age < 0:
                        age = 0
                    nxt = s[j]
                    ln_n = _lut[n] if n <= _lut_max else _math_log1p(n)
                    ln_age = _lut[age] if age <= _lut_max else _math_log1p(age)
                    score = ln_n - 0.025 * ln_age
                    entry = best.get(nxt)
                    if entry is None:
                        entry = [(-9.0, 0, 0), (-9.0, 0, 0), 0, 0]
                        best[nxt] = entry
                    entry[2 + role] += 1
                    if score > entry[role][0]:
                        entry[role] = (score, n, age)
        if not best:
            continue
        ordered = sorted(best, key=lambda x: max(best[x][0][0], best[x][1][0]), reverse=True)[:K]
        tot_rc = 0
        tot_ec = 0
        top1_len = 0
        top2_len = 0
        for v in best.values():
            tot_rc += v[2]
            tot_ec += v[3]
            bl = v[0][1] if v[0][1] >= v[1][1] else v[1][1]
            if bl >= top1_len:
                top2_len = top1_len
                top1_len = bl
            elif bl > top2_len:
                top2_len = bl
        inv_rc = 1.0 / max(1, tot_rc)
        inv_ec = 1.0 / max(1, tot_ec)
        ii = [0] * K
        ff = np.zeros((K, NF), dtype=np.float32)
        n_best = len(best)
        ln_nbest = (_lut[n_best] if n_best <= _lut_max else _math_log1p(n_best)) / 3.0
        d_lo = i - lo
        ln_lo = min(1.0, (_lut[d_lo] if 0 <= d_lo <= _lut_max else _math_log1p(max(0, d_lo))) / 6.0)
        lf1 = float(last_field == 1)
        lf2 = float(last_field == 2)
        lf3 = float(last_field == 3)
        lf4 = float(last_field == 4)
        lf5 = float(last_field == 5)
        for k, t in enumerate(ordered):
            r, e, rc, ec = best[t]
            r1, r2 = r[1], r[2]
            e1, e2 = e[1], e[2]
            bl = r1 if r1 >= e1 else e1
            other_l = top2_len if bl == top1_len else top1_len
            ii[k] = t
            ff[k] = [
                1.0,
                _lut[r1] if r1 <= _lut_max else _math_log1p(r1),
                _lut[e1] if e1 <= _lut_max else _math_log1p(e1),
                _lut[rc] if rc <= _lut_max else _math_log1p(rc),
                _lut[ec] if ec <= _lut_max else _math_log1p(ec),
                (_lut[r2] if r2 <= _lut_max else _math_log1p(r2)) / 10.0,
                (_lut[e2] if e2 <= _lut_max else _math_log1p(e2)) / 10.0,
                ln_nbest,
                ln_lo,
                lf1, lf2, lf3, lf4, lf5,
                rc * inv_rc,
                ec * inv_ec,
                (_lut[bl] if bl <= _lut_max else _math_log1p(bl)) - (_lut[other_l] if other_l <= _lut_max else _math_log1p(other_l)),
            ]
        qpos.append(i)
        cands.append(ii)
        feats.append(ff)
    return (
        np.asarray(qpos, np.int64),
        np.asarray(cands, np.int64).reshape(-1, K),
        np.asarray(feats, np.float32).reshape(-1, K, NF),
    )


class Bonus(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(NF + 2, 32),
            torch.nn.SiLU(),
            torch.nn.Linear(32, 1),
        )
        torch.nn.init.zeros_(self.net[-1].weight)
        torch.nn.init.constant_(self.net[-1].bias, -4.0)

    def forward(self, f):
        b = self.net(f).squeeze(-1) + 1.5 * torch.maximum(f[:, :, 1], f[:, :, 2])
        return b.clamp(-20.0, 12.0).masked_fill(f[:, :, 0] == 0, -80.0)


def enrich(logits, c, f):
    lse = torch.logsumexp(logits, dim=-1, keepdim=True)
    lp = logits.gather(1, c) - lse
    ff = torch.cat(
        [
            f,
            (lp.clamp(min=-24.0) / 6.0)[:, :, None],
            ((logits.max(1, keepdim=True).values - lse) / 3.0)[:, None, :].expand(-1, K, -1),
        ],
        dim=2,
    )
    return ff, lse, lp


def apply_bonus(ids_list, tok, logits, net):
    pos, cc, ff = candidates(ids_list, tok)
    if len(pos) == 0:
        return logits
    for n in range(0, len(pos), 512):
        sl = slice(n, n + 512)
        z = torch.as_tensor(pos[sl], device=logits.device, dtype=torch.long)
        c = torch.as_tensor(cc[sl], device=logits.device, dtype=torch.long)
        f = torch.as_tensor(ff[sl], device=logits.device, dtype=torch.float32)
        rows = logits.index_select(0, z)
        f_en, lse, lp = enrich(rows, c, f)
        b = net(f_en)
        good = f_en[:, :, 0] != 0
        r, k = torch.where(good)
        logits[z[r], c[r, k]] = lse[r, 0] + torch.logaddexp(lp[r, k], b[r, k])
    return logits


def fit_rendercopy_on_runner(
    runner,
    ctok,
    toks,
    cats,
    offs,
    fit_doc_ids,
    val_doc_ids,
    device,
    rank: int,
    world: int,
    out_dir: str,
    min_gain_bpb: float = 0.00010,
    smoke_mode: bool = False,
):
    """Fit RenderCopy-V2 Bonus strictly on OOS `fit_doc_ids` on top of `runner` (single or ensemble),
    and gate strictly on disjoint `val_doc_ids` using LPT-balanced tail-32K windows.
    """
    from ensemble_cal import shard_docs_balanced

    t0 = time.perf_counter()
    use_ddp = dist.is_initialized() and world > 1
    T_ctx = int(runner.context)

    my_fit = [(0, int(d)) for d in shard_docs_balanced(fit_doc_ids, offs, rank, world, max_len=T_ctx)]
    my_val = [(1, int(d)) for d in shard_docs_balanced(val_doc_ids, offs, rank, world, max_len=T_ctx)]

    samples = [[], []]
    totals = np.zeros((2, 2), dtype=np.float64)

    with torch.no_grad():
        for part, doc in my_fit + my_val:
            lo, hi = int(offs[doc, 0]), int(offs[doc, 1])
            if hi - lo > T_ctx:
                lo = hi - T_ctx
            if hi - lo < 4:
                continue
            ids_np = np.array(toks[lo:hi], dtype=np.int64)
            tags_np = np.array(cats[lo + 1 : hi], dtype=np.uint8)
            idx = np.flatnonzero((tags_np == 6) | (tags_np == 7))
            if len(idx) == 0:
                continue
            totals[part, 1] += float(ctok.pb_lens[ids_np[idx + 1]].sum())
            y_t = torch.from_numpy(ids_np).to(device=device, dtype=torch.long)
            logits = runner.logits(y_t[None])[0]
            p, c, f = candidates(ids_np.tolist(), ctok)
            sel = np.isin(p, idx)
            p, c, f = p[sel], c[sel], f[sel]
            for i in range(0, len(idx), 512):
                z = torch.from_numpy(idx[i : i + 512]).to(device=device, dtype=torch.long)
                lg = logits.index_select(0, z)
                totals[part, 0] += float(torch.nn.functional.cross_entropy(lg, y_t[z + 1], reduction='sum').item())
            for i in range(0, len(p), 512):
                z = torch.from_numpy(p[i : i + 512]).to(device=device, dtype=torch.long)
                ck = torch.from_numpy(c[i : i + 512]).to(device=device, dtype=torch.long)
                fk = torch.from_numpy(f[i : i + 512]).to(device=device, dtype=torch.float32)
                lg = logits.index_select(0, z)
                g, lse, _ = enrich(lg, ck, fk)
                tgt = y_t[z + 1, None]
                ll = lg.gather(1, tgt) - lse
                hit = (ck == tgt) & (fk[:, :, 0] != 0)
                samples[part].append((g.cpu(), ll.cpu(), hit.cpu()))
            del logits

    def flatten(rows):
        if not rows:
            return None
        return tuple(torch.cat(v) for v in zip(*rows))

    local = (flatten(samples[0]), flatten(samples[1]), totals)
    if use_ddp:
        allparts = [None] * world
        dist.all_gather_object(allparts, local)
    else:
        allparts = [local]

    bonus_sd = None
    info = {"enabled": False, "fit_s": round(time.perf_counter() - t0, 2)}
    if rank == 0:
        train = flatten([s[0] for s in allparts if s[0] is not None])
        valid = flatten([s[1] for s in allparts if s[1] is not None])
        raw = np.sum([s[2] for s in allparts], axis=0)
        if train is not None and valid is not None and len(train[0]) > 0 and len(valid[0]) > 0:
            data = tuple(v.to(device) for v in train)
            vdata = tuple(v.to(device) for v in valid)
            net = Bonus().to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=0.007, weight_decay=1e-3)

            def cost(features, ll, hit):
                b = net(features)
                return torch.log1p(torch.exp(b).sum(1)) - torch.log1p((torch.exp((b - ll).clamp(max=50.0)) * hit).sum(1))

            n_steps = 80 if smoke_mode else 450
            bs = min(512, len(data[0]))
            with torch.enable_grad():
                for st in range(n_steps):
                    frac = float(st) / float(max(1, n_steps - 1))
                    opt.param_groups[0]["lr"] = 0.0007 + 0.00315 * (1.0 + math.cos(math.pi * frac))
                    ind = torch.randint(len(data[0]), (bs,), device=device)
                    loss = cost(*(v[ind] for v in data)).mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            with torch.no_grad():
                gain = -sum(
                    cost(*(v[i : i + 1024] for v in vdata)).sum().item()
                    for i in range(0, len(vdata[0]), 1024)
                )
            val_bpb = raw[1, 0] / max(1.0, raw[1, 1]) / math.log(2.0)
            gain_bpb = gain / max(1.0, raw[1, 1]) / math.log(2.0)
            enabled = (gain_bpb >= min_gain_bpb) or (smoke_mode and gain_bpb > -0.01)
            info = {
                "enabled": bool(enabled),
                "fit_s": round(time.perf_counter() - t0, 2),
                "fit_docs": len(fit_doc_ids),
                "val_docs": len(val_doc_ids),
                "val_base_bpb": round(float(val_bpb), 6),
                "val_gain_bpb": round(float(gain_bpb), 6),
                "fit_positions": int(len(data[0])),
                "val_positions": int(len(vdata[0])),
            }
            print("[rendercopy_v2]", info, flush=True)
            if enabled:
                bonus_sd = {k: v.detach().cpu() for k, v in net.state_dict().items()}
                os.makedirs(out_dir, exist_ok=True)
                torch.save(bonus_sd, os.path.join(out_dir, "rendercopy.pt"))

    if use_ddp:
        obj = [bonus_sd, info]
        dist.broadcast_object_list(obj, src=0)
        bonus_sd, info = obj

    if bonus_sd is not None:
        net_out = Bonus().to(device)
        net_out.load_state_dict({k: v.to(device) for k, v in bonus_sd.items()})
        net_out.eval()
        return net_out, info
    return None, info
