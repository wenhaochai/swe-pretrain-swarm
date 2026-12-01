"""RenderCopy-V2: strictly causal prefix-only retrieval over raw + JSON-rendered/de-guttered completed spans.

Extends sr-45/scaled-pointer-stack's rendercopy.py to also render completed `user` turns
(bug reports, pasted stack traces, code snippets) in addition to `<tool_response>` and `<think>`.
Zero cross-call state; 100% prefix-only (never inserts token i+1 while scoring position i).
"""
import collections
import json
import math
import os
import re

import numpy as np
import torch
import torch.distributed as dist

K, NF = 12, 14
GUTTER = re.compile(r'(?m)^ {0,8}[0-9]{1,7}\t')
UNIX_PREFIX = re.compile(r'(?m)^(?: {0,8}[0-9]{1,7}\t|[^\n\t:]{1,120}:[0-9]{1,6}[:-]|[+-](?![+-]{2}))')


def candidates(ids, tok):
    """Return query positions, candidate ids, match features. No state between windows."""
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

    tables = [[{}, {}], [{}, {}]]

    def add(seqno, j, seg_lo=0):
        s = streams[seqno]
        t1, t3 = tables[int(seqno != 0)]
        key = s[j - 1]
        q = t1.get(key)
        if q is None:
            q = t1[key] = collections.deque(maxlen=5)
        q.append((seqno, j))
        if (j - seg_lo) >= 3:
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

    eos_id = getattr(tok, 'eos_id', starts.get('<|end_of_text|>', -1))
    seg_start = 0
    in_call = False
    lo = 0
    last_field = 0
    tail = b''
    qpos, cands, feats = [], [], []
    span_start = None
    in_hdr = False
    hdr_bytes = b''
    user_start = None

    for i, tid in enumerate(raw):
        if tid == eos_id:
            tables = [[{}, {}], [{}, {}]]
            seg_start = i + 1
            in_call = False
            span_start = None
            user_start = None
            in_hdr = False
            hdr_bytes = b''
            tail = b''
            continue
        if i > seg_start:
            add(0, i, seg_start)  # continuation at i is known now; never peeks at i+1 or crosses <eos>
        if tid == start_hdr:
            in_hdr = True
            hdr_bytes = b''
        elif tid == end_hdr and in_hdr:
            in_hdr = False
            if hdr_bytes.strip() == b'user':
                user_start = i + 1
            else:
                user_start = None
        elif in_hdr and 0 <= tid < len(tok.pb):
            hdr_bytes += tok.pb[tid]
        elif tid == eot and user_start is not None:
            render(user_start, i)
            user_start = None

        if tid == response or tid == think:
            span_start = i + 1
        if tid == endresp or tid == endthink:
            render(seg_start if span_start is None else span_start, i)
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
        for role, (t1, t3) in enumerate(tables):
            seen = set()
            for q in (t3.get(tuple(raw[i - 2:i + 1]), ()) if (i - seg_start) >= 2 else (), t1.get(tid, ())):
                for no, j in reversed(q):
                    if (no, j) in seen:
                        continue
                    seen.add((no, j))
                    s = streams[no]
                    n = 1
                    j_avail = (j - seg_start) if no == 0 else j
                    limit = min(120, i - seg_start + 1, j_avail)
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
        ii = [0] * K
        ff = np.zeros((K, NF), dtype=np.float32)
        for k, t in enumerate(ordered):
            r, e, rc, ec = best[t]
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


def fit_rendercopy(
    model, ctok, pointer, fit_texts, val_texts, seq_len, device, rank, world, use_ddp, out_dir,
    smoke_mode=False, wrap_override=None,
):
    """Fit RenderCopy-V2 Bonus strictly on unseen-repo `fit_texts` AFTER `pointer`, validate on `val_texts`."""
    import model as M
    from nanotb.score import assistant_spans, tool_call_spans, tool_args_spans, model_output_mask, span_bytes

    wrap = wrap_override if wrap_override is not None else M._M(model, ctok, device, seq_len, pointer=pointer)
    samples = [[], []]
    totals = np.zeros((2, 2), dtype=np.float64)
    all_pairs = [(0, t) for t in fit_texts] + [(1, t) for t in val_texts]

    with torch.no_grad():
        for idx_doc in range(rank, len(all_pairs), world):
            part, txt = all_pairs[idx_doc]
            ids = ctok.encode(txt)
            asst = assistant_spans(txt)
            tc = tool_call_spans(txt, asst)
            spans = tool_args_spans(txt, tc)
            mask = model_output_mask(txt, np.asarray(ctok.token_offsets(txt)), spans)
            totals[part, 1] += span_bytes(txt, spans)
            prev = 0
            stride = max(1, seq_len // 2)
            for lo in range(0, len(ids), stride):
                hi = min(lo + seq_len, len(ids))
                y = ids[lo:hi]
                idx = np.nonzero(mask[lo + 1:hi])[0]
                idx = idx[idx + lo + 1 >= prev]
                prev = hi
                if len(idx):
                    y_t = torch.as_tensor(y, device=device, dtype=torch.long)
                    logits = wrap.logits(y_t[None])[0]
                    p, c, f = candidates(y, ctok)
                    sel = np.isin(p, idx)
                    p, c, f = p[sel], c[sel], f[sel]
                    for i in range(0, len(idx), 256):
                        z = torch.as_tensor(idx[i:i + 256], device=device, dtype=torch.long)
                        lg = logits.index_select(0, z)
                        totals[part, 0] += torch.nn.functional.cross_entropy(lg, y_t[z + 1], reduction='sum').item()
                    for i in range(0, len(p), 512):
                        z = torch.as_tensor(p[i:i + 512], device=device, dtype=torch.long)
                        ck = torch.as_tensor(c[i:i + 512], device=device, dtype=torch.long)
                        fk = torch.as_tensor(f[i:i + 512], device=device, dtype=torch.float32)
                        lg = logits.index_select(0, z)
                        g, lse, _ = enrich(lg, ck, fk)
                        tgt = y_t[z + 1, None]
                        ll = lg.gather(1, tgt) - lse
                        hit = (ck == tgt) & (fk[:, :, 0] != 0)
                        samples[part].append((g.cpu(), ll.cpu(), hit.cpu()))
                    del logits
                if hi == len(ids):
                    break

    def flatten(rows):
        if not rows:
            return None
        return tuple(torch.cat(v) for v in zip(*rows))

    local = (flatten(samples[0]), flatten(samples[1]), totals)
    if use_ddp and world > 1:
        allparts = [None] * world
        dist.all_gather_object(allparts, local)
    else:
        allparts = [local]

    bonus_sd = None
    info = {}
    if rank == 0:
        train = flatten([s[0] for s in allparts if s[0] is not None])
        valid = flatten([s[1] for s in allparts if s[1] is not None])
        raw = np.sum([s[2] for s in allparts], axis=0)
        if train is not None and valid is not None and len(train[0]) > 0 and len(valid[0]) > 0:
            data = tuple(v.to(device) for v in train)
            vdata = tuple(v.to(device) for v in valid)
            net = Bonus().to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=0.007, weight_decay=1e-4)

            def cost(features, ll, hit):
                b = net(features)
                return torch.log1p(torch.exp(b).sum(1)) - torch.log1p((torch.exp((b - ll).clamp(max=50.0)) * hit).sum(1))

            n_steps = 80 if smoke_mode else 500
            bs = min(512, len(data[0]))
            with torch.enable_grad():
                for _ in range(n_steps):
                    ind = torch.randint(len(data[0]), (bs,), device=device)
                    loss = cost(*(v[ind] for v in data)).mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            with torch.no_grad():
                gain = -sum(
                    cost(*(v[i:i + 1024] for v in vdata)).sum().item()
                    for i in range(0, len(vdata[0]), 1024)
                )
            val_bpb = raw[1, 0] / max(1.0, raw[1, 1]) / math.log(2.0)
            gain_bpb = gain / max(1.0, raw[1, 1]) / math.log(2.0)
            info = {
                'fit_docs': len(fit_texts),
                'val_docs': len(val_texts),
                'val_pointer_bpb': round(float(val_bpb), 6),
                'val_gain_bpb': round(float(gain_bpb), 6),
                'fit_positions': int(len(data[0])),
                'val_positions': int(len(vdata[0])),
                'enabled': bool(gain_bpb > 0.0),
            }
            print('[rendercopy_v2]', info, flush=True)
            if gain_bpb > 0.0:
                bonus_sd = {k: v.detach().cpu() for k, v in net.state_dict().items()}
                os.makedirs(out_dir, exist_ok=True)
                torch.save(bonus_sd, os.path.join(out_dir, 'rendercopy.pt'))

    if use_ddp and world > 1:
        obj = [bonus_sd, info]
        dist.broadcast_object_list(obj, src=0)
        bonus_sd, info = obj

    if bonus_sd is not None:
        net_out = Bonus().to(device)
        net_out.load_state_dict({k: v.to(device) for k, v in bonus_sd.items()})
        net_out.eval()
        return net_out, info
    return None, info
