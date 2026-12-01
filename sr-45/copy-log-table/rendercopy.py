"""Doc-isolated, strictly causal prefix-only retrieval over raw history and escaped/gutter-stripped completed spans.

Builds on sr-45/scaled-pointer-stack (`rendercopy.py` / `calibrate.py`), adding:
  - Strict `<eos>` reset so multi-doc windows and `causal_check` never leak across document boundaries.
  - Safe missing-special-token handling and zero cross-call state.
  - Strictly disjoint 80/20 unseen-holdout fitting and out-of-sample gain gating.
"""
import collections
import json
import math
import re

import numpy as np
import torch
import torch.distributed as dist

K, NF = 12, 14
GUTTER = re.compile(r"(?m)^ {0,8}[0-9]{1,7}\t")


# Fixed scoring windows use only data-independent arithmetic lookup tables.
_LOG = tuple(math.log1p(i) for i in range(32769))
_AGE_PENALTY = tuple(0.025 * x for x in _LOG)
_AGE_FEATURE = tuple(x / 10.0 for x in _LOG)


def candidates(ids, tok, eos_id: int = -1):
    """Return query positions, top-K candidate next token ids, and match features. Strictly causal, zero cross-call state."""
    raw = [int(x) for x in (ids.tolist() if isinstance(ids, torch.Tensor) else ids)]
    log, age_penalty, age_feature = _LOG, _AGE_PENALTY, _AGE_FEATURE
    if len(raw) > len(log):
        extra = tuple(math.log1p(i) for i in range(len(log), len(raw)))
        log += extra
        age_penalty += tuple(0.025 * x for x in extra)
        age_feature += tuple(x / 10.0 for x in extra)
    starts = getattr(tok, "special_tokens", {})
    response = starts.get("<tool_response>", -1)
    endresp = starts.get("</tool_response>", -1)
    think = starts.get("<think>", -1)
    endthink = starts.get("</think>", -1)
    call = starts.get("<tool_call>", -1)
    endcall = starts.get("</tool_call>", -1)
    eot = starts.get("<|eot_id|>", -1)
    if eos_id < 0:
        eos_id = getattr(tok, "eos_id", -1)

    streams = [raw]
    closed = [-1]
    tables = [[{}, {}], [{}, {}]]
    doc_lo = 0

    def reset_doc(start_idx: int):
        nonlocal streams, closed, tables, doc_lo, in_call, lo, last_field, tail, span_start
        streams = [raw]
        closed = [-1]
        tables = [[{}, {}], [{}, {}]]
        doc_lo = start_idx
        in_call = False
        lo = start_idx
        last_field = 0
        tail = b""
        span_start = None

    def add(seqno: int, j: int, min_j: int = 1):
        s = streams[seqno]
        t1, t3 = tables[int(seqno != 0)]
        key = s[j - 1]
        q = t1.get(key)
        if q is None:
            q = t1[key] = collections.deque(maxlen=20)
        q.append((seqno, j))
        if j >= min_j + 2:
            key3 = (s[j - 3], s[j - 2], key)
            q3 = t3.get(key3)
            if q3 is None:
                t3[key3] = ((seqno, j),)
            else:
                if isinstance(q3, tuple):
                    q3 = t3[key3] = collections.deque(q3, maxlen=30)
                q3.append((seqno, j))

    def render(r_lo: int, r_hi: int):
        if r_hi <= r_lo:
            return
        text = tok.decode(raw[r_lo:r_hi])
        stripped = GUTTER.sub("", text)
        for s in ([text, stripped] if stripped != text else [text]):
            z = json.dumps(s, ensure_ascii=False)[1:-1]
            if z == text:
                continue
            src = tok.encode(z)
            no = len(streams)
            streams.append(src)
            closed.append(r_hi)
            for j in range(1, len(src)):
                add(no, j, min_j=1)

    in_call = False
    lo = 0
    last_field = 0
    tail = b""
    qpos, cands, feats = [], [], []
    span_start = None
    pb = tok.pb
    n_pb = len(pb)

    for i, tid in enumerate(raw):
        if eos_id >= 0 and tid == eos_id:
            reset_doc(i + 1)
            continue
        if i > doc_lo:
            add(0, i, min_j=doc_lo + 1)  # continuation at i is observed now; never reads i+1
        if tid == response or tid == think:
            span_start = i + 1
        if tid == endresp or tid == endthink:
            render(doc_lo if span_start is None else span_start, i)
            span_start = None
        if tid == call:
            in_call = True
            lo = i
            last_field = 0
            tail = b""
        if tid == endcall or (eot >= 0 and tid == eot):
            in_call = False
        if not in_call:
            continue
        if 0 <= tid < n_pb:
            tail = (tail + pb[tid])[-48:]
        for f_idx, f_key in enumerate((b'"old_str":', b'"new_str":', b'"path":', b'"command":', b'"file_text":'), 1):
            if f_key in tail:
                last_field = f_idx

        best = {}
        k3 = (raw[i - 2], raw[i - 1], tid) if (i - doc_lo) >= 2 else None
        for role, (t1, t3) in enumerate(tables):
            q_list = (t3.get(k3, ()) if k3 is not None else (), t1.get(tid, ()))
            for horizon, q in zip((3, 1), q_list):
                for no, j in reversed(q):
                    s = streams[no]
                    min_src = doc_lo if no == 0 else 0
                    n = horizon
                    if horizon == 3:
                        limit = min(120, i - doc_lo + 1, j - min_src)
                        while n < limit and s[j - 1 - n] == raw[i - n]:
                            n += 1
                    elif j - min_src >= 2 and i > doc_lo and s[j - 2] == raw[i - 1]:
                        # The 30-deep trigram list contains every matching entry
                        # among the latest 20 unigram occurrences of this role.
                        if j - min_src >= 3 and k3 is not None and s[j - 3] == raw[i - 2]:
                            continue
                        n = 2
                    age = max(0, i - (closed[no] if no else j))
                    nxt = s[j]
                    score = log[n] - age_penalty[age]
                    if nxt not in best:
                        best[nxt] = [(-9.0, 0, 0), (-9.0, 0, 0), 0, 0]
                    entry = best[nxt]
                    entry[2 + role] += 1
                    if score > entry[role][0]:
                        entry[role] = (score, n, age)
        if not best:
            continue
        ordered = sorted(best, key=lambda x: max(best[x][0][0], best[x][1][0]), reverse=True)[:K]
        ii = [0] * K
        ff = np.zeros((K, NF), dtype=np.float32)
        breadth = log[len(best)] / 3.0
        progress = min(1.0, log[i - lo] / 6.0)
        for k_i, t_id in enumerate(ordered):
            r, e, rc, ec = best[t_id]
            ii[k_i] = t_id
            ff[k_i] = [
                1.0,
                log[r[1]],
                log[e[1]],
                log[rc],
                log[ec],
                age_feature[r[2]],
                age_feature[e[2]],
                breadth,
                progress,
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

        self.margin_weight = torch.nn.Parameter(torch.zeros(()))

    @staticmethod
    def margin(f: torch.Tensor) -> torch.Tensor:
        length = torch.maximum(f[:, :, 1], f[:, :, 2])
        valid = f[:, :, 0] != 0
        values, indices = length.masked_fill(~valid, -1.0).topk(2, dim=1)
        rival = values[:, :1].expand_as(length).scatter(1, indices[:, :1], values[:, 1:2])
        return torch.where(valid & (rival >= 0), length - rival, 0.0)

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        b = self.net(f).squeeze(-1) + 1.5 * torch.maximum(f[:, :, 1], f[:, :, 2])
        b = b + self.margin_weight * self.margin(f)
        return b.clamp(-20.0, 12.0).masked_fill(f[:, :, 0] == 0, -80.0)


def enrich(logits: torch.Tensor, c: torch.Tensor, f: torch.Tensor):
    lse = torch.logsumexp(logits, dim=-1, keepdim=True)
    lp = logits.gather(1, c) - lse
    max_lp = (logits.max(1, keepdim=True).values - lse) / 3.0
    ff = torch.cat(
        [
            f,
            (lp.clamp(min=-24.0) / 6.0)[:, :, None],
            max_lp[:, None, :].expand(-1, K, -1),
        ],
        dim=2,
    )
    return ff, lse, lp


@torch.no_grad()
def apply_bonus(ids, tok, logits: torch.Tensor, net: Bonus, eos_id: int = -1) -> torch.Tensor:
    pos, cc, ff = candidates(ids, tok, eos_id=eos_id)
    if len(pos) == 0:
        return logits
    out = logits.clone()
    dev = logits.device
    for n in range(0, len(pos), 512):
        sl = slice(n, n + 512)
        z = torch.as_tensor(pos[sl], dtype=torch.long, device=dev)
        c = torch.as_tensor(cc[sl], dtype=torch.long, device=dev)
        f = torch.as_tensor(ff[sl], dtype=torch.float32, device=dev)
        rows = out.index_select(0, z)
        fe, lse, lp = enrich(rows, c, f)
        b = net(fe)
        good = f[:, :, 0] != 0
        r, k = torch.where(good)
        out[z[r], c[r, k]] = lse[r, 0] + torch.logaddexp(lp[r, k], b[r, k])
    return out


def fit_rendercopy_bonus(
    wrap_model,
    ctok,
    holdout_texts: list,
    seq_len: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    eos_id: int = -1,
    smoke_mode: bool = False,
):
    """Fit RenderCopy Bonus MLP on 80% of unseen holdout docs (d%5!=0) and gate strictly on disjoint 20% (d%5==0)."""
    from nanotb.score import assistant_spans, model_output_mask, span_bytes, tool_args_spans, tool_call_spans

    # LPT-balanced doc sharding across ranks by text length
    order = sorted(range(len(holdout_texts)), key=lambda i: len(holdout_texts[i]), reverse=True)
    loads = [0] * world
    buckets = [[] for _ in range(world)]
    for d in order:
        r_min = min(range(world), key=lambda r: loads[r])
        buckets[r_min].append(d)
        loads[r_min] += len(holdout_texts[d])
    my_docs = buckets[rank]

    samples = [[], []]
    totals = np.zeros((2, 2), dtype=np.float64)
    with torch.no_grad():
        for d in my_docs:
            txt = holdout_texts[d]
            if not txt:
                continue
            if smoke_mode and len(txt) > seq_len * 12:
                txt = txt[:seq_len * 12]
            ids = ctok.encode(txt)
            if len(ids) < 8:
                continue
            spans = tool_args_spans(txt, tool_call_spans(txt, assistant_spans(txt)))
            sb = span_bytes(txt, spans)
            if sb <= 0:
                continue
            mask = model_output_mask(txt, np.asarray(ctok.token_offsets(txt), dtype=np.int64), spans)
            part = int((d % 5) == 0)
            totals[part, 1] += float(sb)
            prev = 0
            S = max(1, seq_len // 2)
            for lo in range(0, len(ids), S):
                hi = min(lo + seq_len, len(ids))
                y = ids[lo:hi]
                idx = np.nonzero(mask[lo + 1:hi])[0]
                idx = idx[idx + lo + 1 >= prev]
                prev = hi
                if len(idx):
                    y_t = torch.as_tensor(y, dtype=torch.long, device=device)
                    logits = wrap_model.logits(y_t[None])[0]
                    p, c, f = candidates(y, ctok, eos_id=eos_id)
                    sel = np.isin(p, idx)
                    p, c, f = p[sel], c[sel], f[sel]
                    for i in range(0, len(idx), 256):
                        z = torch.as_tensor(idx[i:i + 256], dtype=torch.long, device=device)
                        lg = logits.index_select(0, z)
                        totals[part, 0] += float(torch.nn.functional.cross_entropy(lg, y_t[z + 1], reduction="sum").item())
                    for i in range(0, len(p), 512):
                        z = torch.as_tensor(p[i:i + 512], dtype=torch.long, device=device)
                        ck = torch.as_tensor(c[i:i + 512], dtype=torch.long, device=device)
                        fk = torch.as_tensor(f[i:i + 512], dtype=torch.float32, device=device)
                        lg = logits.index_select(0, z)
                        g, lse, _ = enrich(lg, ck, fk)
                        tgt = y_t[z + 1, None]
                        ll = lg.gather(1, tgt) - lse
                        hit = (ck == tgt) & (fk[:, :, 0] != 0)
                        samples[part].append((g.cpu(), ll.cpu(), hit.cpu()))
                    del logits
                if hi == len(ids):
                    break

    def _flatten(rows):
        if not rows:
            return None
        return tuple(torch.cat(v, dim=0) for v in zip(*rows))

    local = (_flatten(samples[0]), _flatten(samples[1]), totals)
    if use_ddp:
        allparts = [None] * world
        dist.all_gather_object(allparts, local)
    else:
        allparts = [local]

    bonus_sd = None
    info = {"enabled": False}
    if rank == 0:
        tr_parts = [s[0] for s in allparts if s[0] is not None]
        va_parts = [s[1] for s in allparts if s[1] is not None]
        train_d = _flatten(tr_parts) if tr_parts else None
        val_d = _flatten(va_parts) if va_parts else None
        raw = np.sum([s[2] for s in allparts], axis=0)
        if train_d is not None and val_d is not None and len(train_d[0]) >= 32 and len(val_d[0]) >= 8:
            data = tuple(v.to(device) for v in train_d)
            valid = tuple(v.to(device) for v in val_d)
            net = Bonus().to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=7e-3, weight_decay=1e-4)

            def cost(features, ll, hit):
                b = net(features)
                return torch.log1p(torch.exp(b).sum(1)) - torch.log1p((torch.exp((b - ll).clamp(max=50.0)) * hit).sum(1))

            n_tr = int(data[0].shape[0])
            bs = min(512, n_tr)
            n_it = 120 if smoke_mode else 450
            with torch.enable_grad():
                for _ in range(n_it):
                    ind = torch.randint(n_tr, (bs,), device=device)
                    loss = cost(data[0][ind], data[1][ind], data[2][ind]).mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()

            with torch.no_grad():
                gain_nats = -sum(
                    float(cost(valid[0][i:i + 1024], valid[1][i:i + 1024], valid[2][i:i + 1024]).sum().item())
                    for i in range(0, int(valid[0].shape[0]), 1024)
                )
            val_bytes = max(1.0, float(raw[1, 1]))
            ln2 = math.log(2.0)
            base_val_bpb = float(raw[1, 0]) / val_bytes / ln2
            gain_bpb = gain_nats / val_bytes / ln2
            info = {
                "enabled": bool(gain_bpb > 1e-4),
                "val_docs": int(sum(1 for i in range(len(holdout_texts)) if i % 5 == 0)),
                "val_base_bpb": round(base_val_bpb, 6),
                "val_gain_bpb": round(gain_bpb, 6),
                "val_after_bpb": round(base_val_bpb - max(0.0, gain_bpb), 6),
                "fit_positions": int(n_tr),
                "val_positions": int(valid[0].shape[0]),
            }
            print(f"[rendercopy] {info}", flush=True)
            if gain_bpb > 1e-4:
                bonus_sd = {k: v.detach().cpu().tolist() for k, v in net.state_dict().items()}

    if use_ddp:
        pkg = [bonus_sd, info]
        dist.broadcast_object_list(pkg, src=0)
        bonus_sd, info = pkg
    return bonus_sd, info
