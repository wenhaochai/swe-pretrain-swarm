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
GUTTER = re.compile(r'(?m)^ {0,8}[0-9]{1,7}\t')
UNIX_PREFIX = re.compile(r'(?m)^(?: {0,8}[0-9]{1,7}\t|[^\n\t:]{1,120}:[0-9]{1,6}[:-]|[+-](?![+-]{2}))')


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

    def add(seqno, j):
        s = streams[seqno]
        t1, t2, t3 = tables[int(seqno != 0)]
        min_j = doc_start if seqno == 0 else 0
        if j <= min_j:
            return
        key = s[j - 1]
        q = t1.get(key)
        if q is None:
            q = t1[key] = collections.deque(maxlen=5)
        q.append((seqno, j))
        if j >= min_j + 2:
            key2 = (s[j - 2], key)
            q = t2.get(key2)
            if q is None:
                q = t2[key2] = collections.deque(maxlen=12)
            q.append((seqno, j))
        if j >= min_j + 3:
            key3 = (s[j - 3], s[j - 2], key)
            q = t3.get(key3)
            if q is None:
                q = t3[key3] = collections.deque(maxlen=30)
            q.append((seqno, j))

    def render(lo, hi):
        if hi <= lo:
            return
        text = tok.decode(raw[lo:hi])
        stripped = GUTTER.sub('', text)
        unix_stripped = UNIX_PREFIX.sub('', text)
        views = [text]
        if stripped != text:
            views.append(stripped)
        if unix_stripped != text and unix_stripped != stripped:
            views.append(unix_stripped)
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
        for role, (t1, t2, t3) in enumerate(tables):
            seen = set()
            for q in (
                t3.get(tuple(raw[i - 2:i + 1]), ()) if i >= doc_start + 2 else (),
                t2.get((raw[i - 1], tid), ()) if i >= doc_start + 1 else (),
                t1.get(tid, ()),
            ):
                for no, j in reversed(q):
                    if (no, j) in seen:
                        continue
                    seen.add((no, j))
                    s = streams[no]
                    n = 1
                    min_j = doc_start if no == 0 else 0
                    limit = min(120, i - doc_start + 1, j - min_j)
                    while n < limit and s[j - 1 - n] == raw[i - n]:
                        n += 1
                    age = i - (closed[no] if no else j)
                    nxt = s[j]
                    score = math.log1p(n) - 0.025 * math.log1p(max(0, age))
                    if nxt not in best:
                        best[nxt] = [(-9.0, 0, 0), (-9.0, 0, 0), 0, 0]
                    entry = best[nxt]
                    entry[2 + role] += 1
                    if score > entry[role][0]:
                        entry[role] = (score, n, max(0, age))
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
        for k, t in enumerate(ordered):
            r, e, rc, ec = best[t]
            bl = r[1] if r[1] >= e[1] else e[1]
            other_l = top2_len if bl == top1_len else top1_len
            ii[k] = t
            ff[k] = [
                1.0,
                math.log1p(r[1]),
                math.log1p(e[1]),
                math.log1p(rc),
                math.log1p(ec),
                math.log1p(r[2]) / 10.0,
                math.log1p(e[2]) / 10.0,
                math.log1p(len(best)) / 3.0,
                min(1.0, math.log1p(i - lo) / 6.0),
                *[float(last_field == v) for v in range(1, 6)],
                rc * inv_rc,
                ec * inv_ec,
                math.log1p(bl) - math.log1p(other_l),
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
