"""Prefix-only JSON-rendered span retrieval bonus (`RenderCopyV2+user+margin`).

Strictly causal, `<eos>`-isolated, and stateless across windows:
  - Waits until `<tool_response>...</tool_response>`, `<think>...</think>`, or `user` message spans close.
  - Strips `cat -n`, `grep -n`, and hunk-gated `git diff` (`@@ -`) line gutters to recover clean source lines.
  - Re-renders the completed span as JSON-escaped text (`json.dumps(s)[1:-1]`), re-tokenizes into target BPE
    tokens, indexes 1-gram (`maxlen=18`), 2-gram (`maxlen=12`), and 3-gram (`maxlen=30`) suffix matches up to
    length 120 using deferred `int -> deque` promotion and packed integer keys/entries, and adds a lightweight
    learned residual logit bonus (with explicit nearest-rival suffix margin) to the top-12 continuation
    candidates inside `<tool_call>` spans.
"""
import collections
import json
import math
import re

import numpy as np
import torch
import torch.distributed as dist

K, NF = 12, 17
T1_MAXLEN = 18
GUTTER = re.compile(r"(?m)^ {0,8}[0-9]{1,7}\t")
GREP_GUTTER = re.compile(r"(?m)^(?: {0,8}[0-9]{1,7}\t|[^\n:\t]{1,200}:[0-9]{1,7}[:-])")
DIFF_HUNK = re.compile(r"(?m)^@@ -[0-9]")
DIFF_LINE = re.compile(r"(?m)^[+-](?![+-]{2})")
_LOG1P_LUT = tuple(math.log1p(i) for i in range(65537))
_LOG1P_MAX = len(_LOG1P_LUT) - 1


def candidates(ids, tok, eos_id: int = -1):
    """Return `(qpos [M], cands [M, K], feats [M, K, NF])`. Strictly prefix-only and `<eos>`-isolated."""
    raw = [int(x) for x in (ids.tolist() if isinstance(ids, torch.Tensor) else ids)]
    streams = [raw]
    closed = [-1]
    starts = getattr(tok, "special_tokens", {})
    response = starts.get("<tool_response>", -1)
    endresp = starts.get("</tool_response>", -1)
    think = starts.get("<think>", -1)
    endthink = starts.get("</think>", -1)
    call = starts.get("<tool_call>", -1)
    endcall = starts.get("</tool_call>", -1)
    shdr = starts.get("<|start_header_id|>", -1)
    ehdr = starts.get("<|end_header_id|>", -1)
    eot = starts.get("<|eot_id|>", -1)
    im_start = starts.get("<|im_start|>", -1)
    im_end = starts.get("<|im_end|>", -1)
    tok_eos = getattr(tok, "eos_id", None)
    eos = int(eos_id) if int(eos_id) >= 0 else (int(tok_eos) if tok_eos is not None else -1)
    if call < 0:
        return (
            np.empty((0,), dtype=np.int64),
            np.empty((0, K), dtype=np.int64),
            np.empty((0, K, NF), dtype=np.float32),
        )

    tables = [[{}, {}, {}], [{}, {}, {}]]
    _deque = collections.deque
    _lut = _LOG1P_LUT
    _lut_max = _LOG1P_MAX
    _math_log1p = math.log1p

    def add(seqno, j, min_lo=0):
        s = streams[seqno]
        t1, t2, t3 = tables[int(seqno != 0)]
        if j <= min_lo:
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
        if j - min_lo >= 2:
            p1 = s[j - 2]
            k2 = (p1 << 20) | k1
            q2 = t2.get(k2)
            if q2 is None:
                t2[k2] = entry
            elif type(q2) is int:
                t2[k2] = _deque((q2, entry), maxlen=12)
            else:
                q2.append(entry)
            if j - min_lo >= 3:
                k3 = (((s[j - 3] << 20) | p1) << 20) | k1
                q3 = t3.get(k3)
                if q3 is None:
                    t3[k3] = entry
                elif type(q3) is int:
                    t3[k3] = _deque((q3, entry), maxlen=30)
                else:
                    q3.append(entry)

    def render(lo, hi):
        if hi <= lo:
            return
        text = tok.decode(raw[lo:hi])
        stripped = GUTTER.sub("", text)
        grep_stripped = GREP_GUTTER.sub("", text)
        views = [text]
        if stripped != text:
            views.append(stripped)
        if grep_stripped != text and grep_stripped != stripped:
            views.append(grep_stripped)
        if DIFF_HUNK.search(text):
            diff_stripped = DIFF_LINE.sub("", grep_stripped)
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
                add(no, j, 0)

    in_call = False
    lo = 0
    sess_lo = 0
    last_field = 0
    tail = b""
    qpos, cands, feats = [], [], []
    span_start = None
    hdr_start = None
    user_start = None
    user_saw_resp = False
    im_hdr_start = None
    pb = tok.pb
    n_pb = len(pb)

    for i, tid in enumerate(raw):
        if eos >= 0 and tid == eos:
            tables = [[{}, {}, {}], [{}, {}, {}]]
            streams = [raw]
            closed = [-1]
            in_call = False
            span_start = None
            hdr_start = None
            user_start = None
            user_saw_resp = False
            im_hdr_start = None
            sess_lo = i + 1
            lo = i + 1
            last_field = 0
            tail = b""
            continue
        if i > sess_lo:
            add(0, i, sess_lo)
        # Llama-3 `<|start_header_id|>user<|end_header_id|>...<|eot_id|>` user spans
        if shdr >= 0 and tid == shdr:
            hdr_start = i + 1
            user_start = None
            user_saw_resp = False
        elif ehdr >= 0 and tid == ehdr and hdr_start is not None:
            if i - hdr_start <= 6 and tok.decode(raw[hdr_start:i]).strip() == "user":
                user_start = i + 1
                user_saw_resp = False
            hdr_start = None
        elif eot >= 0 and tid == eot and user_start is not None:
            if not user_saw_resp:
                render(user_start, i)
            user_start = None
            user_saw_resp = False
        # ChatML `<|im_start|>user\n...<|im_end|>` fallback
        if im_start >= 0 and tid == im_start:
            im_hdr_start = i + 1
            user_start = None
            user_saw_resp = False
        elif im_hdr_start is not None and (i - im_hdr_start) <= 3:
            if 0 <= tid < n_pb and b"\n" in pb[tid]:
                role_txt = tok.decode(raw[im_hdr_start : i + 1]).split("\n", 1)[0].strip()
                if role_txt == "user":
                    user_start = i + 1
                    user_saw_resp = False
                im_hdr_start = None
        elif im_end >= 0 and tid == im_end and user_start is not None:
            if not user_saw_resp:
                render(user_start, i)
            user_start = None
            user_saw_resp = False

        if tid == response or tid == think:
            span_start = i + 1
            if tid == response:
                user_saw_resp = True
        if tid == endresp or tid == endthink:
            render(sess_lo if span_start is None else span_start, i)
            span_start = None
        if tid == call:
            in_call = True
            lo = i
            last_field = 0
            tail = b""
        if tid == endcall or (eot >= 0 and tid == eot) or (im_end >= 0 and tid == im_end):
            in_call = False
        if not in_call:
            continue
        if 0 <= tid < n_pb:
            tail = (tail + pb[tid])[-48:]
        for f, key in enumerate((b'"old_str":', b'"new_str":', b'"path":', b'"command":', b'"file_text":'), 1):
            if key in tail:
                last_field = f
        best = {}
        has_2 = (i - sess_lo) >= 1
        has_3 = (i - sess_lo) >= 2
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
                    min_j = sess_lo if no == 0 else 0
                    limit = 120
                    d1 = i + 1 - sess_lo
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
        n_best = len(best)
        ln_nbest = (_lut[n_best] if n_best <= _lut_max else _math_log1p(n_best)) / 3.0
        d_lo = max(0, i - lo)
        ln_lo = min(1.0, (_lut[d_lo] if d_lo <= _lut_max else _math_log1p(d_lo)) / 6.0)
        lf1 = float(last_field == 1)
        lf2 = float(last_field == 2)
        lf3 = float(last_field == 3)
        lf4 = float(last_field == 4)
        lf5 = float(last_field == 5)
        ii = [0] * K
        ff = np.zeros((K, NF), dtype=np.float32)
        for k, t in enumerate(ordered):
            r, e, rc, ec = best[t]
            r1, r2 = r[1], r[2]
            e1, e2 = e[1], e[2]
            bl = r1 if r1 >= e1 else e1
            ln_r1 = _lut[r1] if r1 <= _lut_max else _math_log1p(r1)
            ln_e1 = _lut[e1] if e1 <= _lut_max else _math_log1p(e1)
            if n_best >= 2:
                other_l = top2_len if bl == top1_len else top1_len
                ln_bl = ln_r1 if r1 >= e1 else ln_e1
                ln_oth = _lut[other_l] if other_l <= _lut_max else _math_log1p(other_l)
                riv_margin = ln_bl - ln_oth
            else:
                riv_margin = 0.0
            ii[k] = t
            ff[k] = [
                1.0,
                ln_r1,
                ln_e1,
                _lut[rc] if rc <= _lut_max else _math_log1p(rc),
                _lut[ec] if ec <= _lut_max else _math_log1p(ec),
                (_lut[r2] if r2 <= _lut_max else _math_log1p(r2)) / 10.0,
                (_lut[e2] if e2 <= _lut_max else _math_log1p(e2)) / 10.0,
                ln_nbest,
                ln_lo,
                lf1,
                lf2,
                lf3,
                lf4,
                lf5,
                rc * inv_rc,
                ec * inv_ec,
                riv_margin,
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
        f_f = f.float()
        b = self.net(f_f).squeeze(-1) + 1.5 * torch.maximum(f_f[:, :, 1], f_f[:, :, 2])
        b = b + self.margin_weight * self.margin(f_f)
        return b.clamp(-20.0, 12.0).masked_fill(f_f[:, :, 0] == 0, -80.0)


def enrich(logits: torch.Tensor, c: torch.Tensor, f: torch.Tensor):
    logits_f = logits.float()
    f_f = f.float()
    lse = torch.logsumexp(logits_f, dim=-1, keepdim=True)
    lp = logits_f.gather(1, c) - lse
    top = (logits_f.max(1, keepdim=True).values - lse) / 3.0
    ff = torch.cat(
        [f_f, (lp.clamp(min=-24.0) / 6.0)[:, :, None], top[:, None, :].expand(-1, K, -1)],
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
        rows = out.index_select(0, z).float()
        f_en, lse, lp = enrich(rows, c, f)
        b = net(f_en)
        good = f[:, :, 0] != 0
        r, k = torch.where(good)
        if r.numel() > 0:
            upd = (lse[r, 0] + torch.logaddexp(lp[r, k], b[r, k])).to(out.dtype)
            out[z[r], c[r, k]] = upd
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
    val_texts: list = None,
):
    """Fit RenderCopy Bonus MLP on unseen fit docs and gate strictly on disjoint unseen val docs."""
    from nanotb.score import assistant_spans, model_output_mask, span_bytes, tool_args_spans, tool_call_spans

    if val_texts is not None:
        tagged_docs = [(0, t) for t in holdout_texts] + [(1, t) for t in val_texts]
        n_val_docs = len(val_texts)
    else:
        tagged_docs = [(int((d % 5) == 0), holdout_texts[d]) for d in range(len(holdout_texts))]
        n_val_docs = sum(1 for d in range(len(holdout_texts)) if d % 5 == 0)

    order = sorted(range(len(tagged_docs)), key=lambda i: len(tagged_docs[i][1]), reverse=True)
    loads = [0] * world
    buckets = [[] for _ in range(world)]
    for d in order:
        r_min = min(range(world), key=lambda r: loads[r])
        buckets[r_min].append(d)
        loads[r_min] += max(1, len(tagged_docs[d][1]))
    my_docs = buckets[rank]

    samples = [[], []]
    totals = np.zeros((2, 2), dtype=np.float64)
    with torch.no_grad():
        for d in my_docs:
            part, txt = tagged_docs[d]
            if not txt:
                continue
            if smoke_mode and len(txt) > seq_len * 12:
                txt = txt[: seq_len * 12]
            ids = ctok.encode(txt)
            if len(ids) < 8:
                continue
            spans = tool_args_spans(txt, tool_call_spans(txt, assistant_spans(txt)))
            sb = span_bytes(txt, spans)
            if sb <= 0:
                continue
            mask = model_output_mask(txt, np.asarray(ctok.token_offsets(txt), dtype=np.int64), spans)
            totals[part, 1] += float(sb)
            prev = 0
            S = max(1, seq_len // 2)
            for lo in range(0, len(ids), S):
                hi = min(lo + seq_len, len(ids))
                y = ids[lo:hi]
                idx = np.nonzero(mask[lo + 1 : hi])[0]
                idx = idx[idx + lo + 1 >= prev]
                prev = hi
                if len(idx):
                    y_t = torch.as_tensor(y, dtype=torch.long, device=device)
                    logits = wrap_model.logits(y_t[None])[0].float()
                    p, c, f = candidates(y, ctok, eos_id=eos_id)
                    sel = np.isin(p, idx)
                    p, c, f = p[sel], c[sel], f[sel]
                    for i in range(0, len(idx), 256):
                        z = torch.as_tensor(idx[i : i + 256], dtype=torch.long, device=device)
                        lg = logits.index_select(0, z)
                        totals[part, 0] += float(
                            torch.nn.functional.cross_entropy(lg, y_t[z + 1], reduction="sum").item()
                        )
                    for i in range(0, len(p), 512):
                        z = torch.as_tensor(p[i : i + 512], dtype=torch.long, device=device)
                        ck = torch.as_tensor(c[i : i + 512], dtype=torch.long, device=device)
                        fk = torch.as_tensor(f[i : i + 512], dtype=torch.float32, device=device)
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
        min_tr = 4 if smoke_mode else 32
        min_va = 2 if smoke_mode else 8
        if train_d is not None and val_d is not None and len(train_d[0]) >= min_tr and len(val_d[0]) >= min_va:
            data = tuple(v.to(device) for v in train_d)
            valid = tuple(v.to(device) for v in val_d)
            net = Bonus().to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=6e-3, weight_decay=2e-4)

            def cost(features, ll, hit):
                b = net(features)
                return torch.log1p(torch.exp(b).sum(1)) - torch.log1p(
                    (torch.exp((b - ll).clamp(max=50.0)) * hit).sum(1)
                )

            n_tr = int(data[0].shape[0])
            bs = min(512, n_tr)
            n_it = 120 if smoke_mode else 450
            best_gain_nats = -1e18
            best_sd = None
            eval_pts = {n_it} if smoke_mode else {150, 300, n_it}
            with torch.enable_grad():
                for it in range(1, n_it + 1):
                    ind = torch.randint(n_tr, (bs,), device=device)
                    loss = cost(data[0][ind], data[1][ind], data[2][ind]).mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    if it in eval_pts:
                        with torch.no_grad():
                            gn = -sum(
                                float(
                                    cost(
                                        valid[0][i : i + 1024],
                                        valid[1][i : i + 1024],
                                        valid[2][i : i + 1024],
                                    ).sum().item()
                                )
                                for i in range(0, int(valid[0].shape[0]), 1024)
                            )
                        if gn > best_gain_nats:
                            best_gain_nats = gn
                            best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            if best_sd is not None:
                net.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
            gain_nats = best_gain_nats if best_sd is not None else 0.0
            val_bytes = max(1.0, float(raw[1, 1]))
            ln2 = math.log(2.0)
            base_val_bpb = float(raw[1, 0]) / val_bytes / ln2
            gain_bpb = gain_nats / val_bytes / ln2
            info = {
                "enabled": bool(gain_bpb > 1e-4),
                "val_docs": int(n_val_docs),
                "val_base_bpb": round(base_val_bpb, 6),
                "val_gain_bpb": round(gain_bpb, 6),
                "val_after_bpb": round(base_val_bpb - max(0.0, gain_bpb), 6),
                "margin_weight": round(float(net.margin_weight.detach().item()), 5),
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
