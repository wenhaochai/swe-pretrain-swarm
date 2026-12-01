"""Causally isolated multi-transducer rendered-span copy residual (`RenderCopyV2`).

Recovers exact multi-token copy spans across `cat -n` gutters, `grep -n` prefixes, and
unified-diff (`git diff` pre/post hunks) after RFC-8259 `json.dumps` re-tokenization,
where quotes/escapes shift BPE token counts relative to raw tool outputs.

Strictly stateless across `M.logits` calls and strictly `<eos>` / `<bos>` isolated within packed sequences.
"""
import collections
import json
import math
import re

import numpy as np
import torch
import torch.nn as nn

K_CAND = 12
N_FEAT = 16

_RE_CAT_GUTTER = re.compile(r"(?m)^ {0,8}[0-9]{1,7}\t")
_RE_PIPE_GUTTER = re.compile(r"(?m)^ {0,6}[0-9]{1,6} ?\| ?")
_RE_GREP_GUTTER = re.compile(r"(?m)^(?:[A-Za-z0-9_./\-]{1,120}:)?[0-9]{1,7}:")


def _extract_source_views(text: str) -> list:
    """Pure string transducers mapping raw tool/think output to clean code views before json.dumps."""
    views = [text]
    if "\t" in text:
        s_cat = _RE_CAT_GUTTER.sub("", text)
        if s_cat != text:
            views.append(s_cat)
    if "|" in text:
        s_pipe = _RE_PIPE_GUTTER.sub("", text)
        if s_pipe != text and s_pipe not in views:
            views.append(s_pipe)
    if ":" in text and len(_RE_GREP_GUTTER.findall(text)) >= 2:
        s_grep = _RE_GREP_GUTTER.sub("", text)
        if s_grep != text and s_grep not in views:
            views.append(s_grep)
    if "@@ " in text:
        pre_lines, post_lines = [], []
        has_hunk = False
        for ln in text.splitlines(keepends=True):
            if ln.startswith(("diff --git ", "index ", "--- ", "+++ ")):
                continue
            if ln.startswith("@@ "):
                has_hunk = True
                continue
            if not has_hunk:
                continue
            if ln.startswith("-") and len(ln) > 1:
                pre_lines.append(ln[1:])
            elif ln.startswith("+") and len(ln) > 1:
                post_lines.append(ln[1:])
            elif ln.startswith(" "):
                pre_lines.append(ln[1:])
                post_lines.append(ln[1:])
            else:
                pre_lines.append(ln)
                post_lines.append(ln)
        if has_hunk:
            for cand_lines in (pre_lines, post_lines):
                if cand_lines:
                    s_d = "".join(cand_lines)
                    if s_d and s_d not in views:
                        views.append(s_d)
    return views


def extract_render_candidates(
    ids_1d, tok, bos_id: int = -1, eos_id: int = -1, eot_id: int = -1, max_span_toks: int = 12288
):
    """Strictly causal candidate & feature extraction over a single 1D token sequence.

    At position `i`, only `ids_1d[:i+1]` is observed, predicting target `ids_1d[i+1]`.
    Resets all state at `eos_id` and `bos_id` (`i > 0`) for exact packed-document isolation.
    """
    raw = [int(x) for x in ids_1d]
    sp = getattr(tok, "special_tokens", {})
    resp_s = sp.get("<tool_response>", -2)
    resp_e = sp.get("</tool_response>", -2)
    thk_s = sp.get("<think>", -2)
    thk_e = sp.get("</think>", -2)
    call_s = sp.get("<tool_call>", -2)
    call_e = sp.get("</tool_call>", -2)
    shdr_s = sp.get("<|start_header_id|>", -2)
    ehdr_s = sp.get("<|end_header_id|>", -2)
    im_s = sp.get("<|im_start|>", -2)
    im_e = sp.get("<|im_end|>", -2)
    eot_tok = eot_id if eot_id >= 0 else sp.get("<|eot_id|>", -2)
    pb = tok.pb

    streams = [raw]
    closed = [-1]
    stream_kind = [0]  # 0: raw history, 1: json-escaped raw, 2: de-guttered json-escaped
    # role 0: raw stream, role 1: rendered streams; (t2, t4) bit-packed int keys
    tables = [({}, {}), ({}, {})]

    def reset_doc(cur_pos: int):
        nonlocal span_start, hdr_start, im_hdr_start, user_start, in_call, call_lo, last_field, tail
        tables[0][0].clear(); tables[0][1].clear()
        tables[1][0].clear(); tables[1][1].clear()
        del streams[1:]
        del closed[1:]
        del stream_kind[1:]
        span_start = None
        hdr_start = None
        im_hdr_start = None
        user_start = None
        in_call = False
        call_lo = cur_pos
        last_field = 0
        tail = b""

    def index_pos_raw(j: int, lo_bound: int):
        if j - 2 < lo_bound:
            return
        t2, t4 = tables[0]
        k2 = (raw[j - 2] << 16) | raw[j - 1]
        q2 = t2.get(k2)
        if q2 is None:
            t2[k2] = [(0, j)]
        else:
            q2.append((0, j))
            if len(q2) > 16:
                del q2[:8]
        if j - 4 >= lo_bound:
            k4 = (raw[j - 4] << 48) | (raw[j - 3] << 32) | (raw[j - 2] << 16) | raw[j - 1]
            q4 = t4.get(k4)
            if q4 is None:
                t4[k4] = [(0, j)]
            else:
                q4.append((0, j))
                if len(q4) > 24:
                    del q4[:8]

    def index_rendered_stream(seqno: int):
        s = streams[seqno]
        n_s = len(s)
        t2, t4 = tables[1]
        t2_get, t4_get = t2.get, t4.get
        for j in range(2, n_s):
            k2 = (s[j - 2] << 16) | s[j - 1]
            q2 = t2_get(k2)
            if q2 is None:
                t2[k2] = [(seqno, j)]
            else:
                q2.append((seqno, j))
                if len(q2) > 16:
                    del q2[:8]
            if j >= 4:
                k4 = (s[j - 4] << 48) | (s[j - 3] << 32) | (s[j - 2] << 16) | s[j - 1]
                q4 = t4_get(k4)
                if q4 is None:
                    t4[k4] = [(seqno, j)]
                else:
                    q4.append((seqno, j))
                    if len(q4) > 32:
                        del q4[:8]

    def render_span(lo_idx: int, hi_idx: int):
        if hi_idx <= lo_idx or len(streams) >= 512:
            return
        if hi_idx - lo_idx > max_span_toks:
            lo_idx = hi_idx - max_span_toks
        text = tok.decode(raw[lo_idx:hi_idx])
        if not text:
            return
        views = _extract_source_views(text)
        seen_z = set()
        for v_i, sv in enumerate(views):
            z = json.dumps(sv, ensure_ascii=False)[1:-1]
            if z == text or z in seen_z or not z:
                continue
            seen_z.add(z)
            src = tok.encode(z)
            if len(src) < 3:
                continue
            no = len(streams)
            streams.append(src)
            closed.append(hi_idx)
            stream_kind.append(1 if v_i == 0 else 2)
            index_rendered_stream(no)

    doc_floor = 0
    span_start = None
    hdr_start = None
    im_hdr_start = None
    user_start = None
    in_call = False
    call_lo = 0
    last_field = 0
    tail = b""
    qpos, cands, feats = [], [], []

    for i, tid in enumerate(raw):
        if tid == eos_id or (i > 0 and tid == bos_id):
            doc_floor = i + 1
            reset_doc(i + 1)
            continue

        if i > doc_floor:
            index_pos_raw(i, doc_floor)

        if im_hdr_start is not None:
            if i == im_hdr_start and 0 <= tid < len(pb) and pb[tid].strip().startswith(b"user"):
                user_start = i + 1
            im_hdr_start = None

        if tid == shdr_s:
            hdr_start = i + 1
            user_start = None
        elif tid == ehdr_s and hdr_start is not None:
            if hdr_start >= doc_floor and 0 < i - hdr_start <= 4 and tok.decode(raw[hdr_start:i]).strip() == "user":
                user_start = i + 1
            hdr_start = None
        elif tid == im_s:
            im_hdr_start = i + 1
            user_start = None

        if tid == resp_s or tid == thk_s:
            span_start = i + 1
        elif tid == resp_e or tid == thk_e:
            if span_start is not None and span_start >= doc_floor:
                render_span(span_start, i)
            span_start = None
        elif tid == call_s:
            in_call = True
            call_lo = i
            last_field = 0
            tail = b""
        elif tid == call_e or (eot_tok >= 0 and tid == eot_tok) or (im_e >= 0 and tid == im_e):
            if (tid == eot_tok or tid == im_e) and user_start is not None and user_start >= doc_floor:
                render_span(user_start, i)
                user_start = None
            in_call = False

        if not in_call:
            continue

        if 0 <= tid < len(pb):
            tail = (tail + pb[tid])[-56:]
            for f_id, key_b in enumerate((b'"old_str":', b'"new_str":', b'"path":', b'"command":', b'"file_text":'), 1):
                if key_b in tail:
                    last_field = f_id

        avail_raw = i - doc_floor + 1
        if avail_raw < 2:
            continue

        best = {}
        k4_q = ((raw[i - 3] << 48) | (raw[i - 2] << 32) | (raw[i - 1] << 16) | tid) if avail_raw >= 4 else None
        k2_q = (raw[i - 1] << 16) | tid

        for role, (t2, t4) in enumerate(tables):
            seen = set()
            q4 = t4.get(k4_q) if k4_q is not None else None
            q2 = t2.get(k2_q) if (q4 is None or len(q4) < 4) else None
            for q in (q4, q2):
                if not q:
                    continue
                for no, j in reversed(q):
                    if (no, j) in seen:
                        continue
                    seen.add((no, j))
                    s = streams[no]
                    s_floor = doc_floor if no == 0 else 0
                    limit = min(128, avail_raw, j - s_floor)
                    n = 2
                    while n < limit and s[j - 1 - n] == raw[i - n]:
                        n += 1
                    age = max(1, i - (closed[no] if no else j))
                    nxt = s[j]
                    if nxt == eos_id or nxt == bos_id:
                        continue
                    degut = 1.0 if stream_kind[no] == 2 else 0.0
                    score = math.log1p(n) + 0.08 * degut - 0.022 * math.log1p(age)
                    entry = best.get(nxt)
                    if entry is None:
                        entry = [(-9.0, 0, 0, 0.0), (-9.0, 0, 0, 0.0), 0, 0]
                        best[nxt] = entry
                    entry[2 + role] += 1
                    if score > entry[role][0]:
                        entry[role] = (score, n, age, degut)

        if not best:
            continue

        ordered = sorted(best, key=lambda x: max(best[x][0][0], best[x][1][0]), reverse=True)[:K_CAND]
        ii = [0] * K_CAND
        ff = np.zeros((K_CAND, N_FEAT), dtype=np.float32)
        n_best_f = math.log1p(len(best)) / 3.0
        call_off_f = min(1.0, math.log1p(max(0, i - call_lo)) / 6.0)
        for k_i, tok_cand in enumerate(ordered):
            r_ent, e_ent, rc, ec = best[tok_cand]
            ii[k_i] = tok_cand
            max_len = max(r_ent[1], e_ent[1])
            ff[k_i] = [
                1.0,
                math.log1p(r_ent[1]),
                math.log1p(e_ent[1]),
                float(e_ent[1] >= 4),
                float(max_len >= 8),
                e_ent[3],  # de-guttered match indicator
                math.log1p(rc),
                math.log1p(ec),
                math.log1p(r_ent[2]) / 10.0,
                math.log1p(e_ent[2]) / 10.0,
                n_best_f,
                call_off_f,
                float(last_field == 1),
                float(last_field == 2),
                float(last_field == 4),
                float(last_field in (3, 5)),
            ]
        qpos.append(i)
        cands.append(ii)
        feats.append(ff)

    return (
        np.asarray(qpos, dtype=np.int64),
        np.asarray(cands, dtype=np.int64).reshape(-1, K_CAND),
        np.asarray(feats, dtype=np.float32).reshape(-1, K_CAND, N_FEAT),
    )


class RenderBonus(nn.Module):
    """Lightweight confidence-aware log-probability copy residual over rendered candidate matches."""

    def __init__(self, hidden: int = 48):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(N_FEAT + 3, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, -5.0)
        self.log_scale = nn.Parameter(torch.tensor(0.0))

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        scale = torch.sigmoid(self.log_scale) * 2.0
        max_len_feat = torch.maximum(f[:, :, 1], f[:, :, 2])
        b = (self.net(f).squeeze(-1) + 1.35 * max_len_feat) * scale
        return b.clamp(-22.0, 11.0).masked_fill(f[:, :, 0] == 0.0, -80.0)


def enrich_render_features(rows_logits: torch.Tensor, c: torch.Tensor, f: torch.Tensor):
    """Appends model candidate log-prob, top-1 confidence, and top-8 entropy proxy without [N, V] softmax."""
    lse = torch.logsumexp(rows_logits, dim=-1, keepdim=True)
    lp = rows_logits.gather(1, c) - lse
    tk_lp = rows_logits.topk(min(8, rows_logits.shape[-1]), dim=-1).values - lse
    max_lp = tk_lp[:, 0:1]
    tk_p = tk_lp.exp()
    rem_p = (1.0 - tk_p.sum(dim=-1, keepdim=True)).clamp(min=0.0)
    ent = (-(tk_p * tk_lp).sum(dim=-1, keepdim=True) + rem_p * 3.5) / 6.0
    n_q, k_c, _ = f.shape
    ff = torch.cat(
        [
            f,
            (lp.clamp(min=-24.0) / 6.0).unsqueeze(-1),
            (max_lp / 3.0).unsqueeze(1).expand(n_q, k_c, 1),
            ent.unsqueeze(1).expand(n_q, k_c, 1),
        ],
        dim=-1,
    )
    return ff, lse, lp


@torch.no_grad()
def apply_render_bonus(
    ids_1d,
    tok,
    logits_2d: torch.Tensor,
    net: RenderBonus,
    bos_id: int = -1,
    eos_id: int = -1,
    eot_id: int = -1,
    inplace: bool = False,
):
    """Causal logaddexp residual update on `logits_2d [T, V]`."""
    pos, cc, ff = extract_render_candidates(ids_1d, tok, bos_id=bos_id, eos_id=eos_id, eot_id=eot_id)
    if len(pos) == 0:
        return logits_2d
    dev = logits_2d.device
    out = logits_2d if inplace else logits_2d.clone()
    z = torch.as_tensor(pos, dtype=torch.long, device=dev)
    c = torch.as_tensor(cc, dtype=torch.long, device=dev)
    f = torch.as_tensor(ff, dtype=torch.float32, device=dev)
    for n in range(0, len(pos), 1024):
        sl = slice(n, n + 1024)
        zn, cn, fn = z[sl], c[sl], f[sl]
        rows = out.index_select(0, zn).float()
        f_enr, lse, lp = enrich_render_features(rows, cn, fn)
        b = net(f_enr)
        good = fn[:, :, 0] != 0.0
        r_idx, k_idx = torch.where(good)
        if r_idx.numel() > 0:
            new_vals = (lse[r_idx, 0] + torch.logaddexp(lp[r_idx, k_idx], b[r_idx, k_idx])).to(out.dtype)
            out[zn[r_idx], cn[r_idx, k_idx]] = new_vals
    return out


def fit_render_bonus_samples(
    f_enr_all: torch.Tensor,
    lp_all: torch.Tensor,
    y_lp_base: torch.Tensor,
    hit_col: torch.Tensor,
    weights: torch.Tensor,
    val_mask: torch.Tensor,
    steps: int = 240,
    lr: float = 1.5e-2,
    seed: int = 0,
):
    """Fits `RenderBonus` on pre-extracted query rows `(f_enr, lp, y_lp_base, hit_col, weights)` with OOS split.

    For any position `i` with base target log-prob `y_lp_base[i]`:
      - New partition shift: `delta_Z = log1p(sum_k (exp(logaddexp(lp_k, b_k)) - exp(lp_k)))`
      - New unnormalized target log-prob: `logaddexp(y_lp_base, b_{hit})` if target is at `hit_col >= 0`, else `y_lp_base`.
      - Exact NLL after `apply_render_bonus`: `-(new_target_lp - delta_Z)`.
    """
    torch.manual_seed(seed)
    dev = f_enr_all.device
    net = RenderBonus().to(dev)
    tr_m = ~val_mask
    if int(tr_m.sum()) < 32 or int(val_mask.sum()) < 16:
        return None, 0.0

    def loss_subset(mask: torch.Tensor) -> torch.Tensor:
        fe = f_enr_all[mask]
        lp = lp_all[mask]
        yb = y_lp_base[mask]
        hc = hit_col[mask]
        w = weights[mask]
        good = fe[:, :, 0] != 0.0
        b = net(fe)
        new_lp_c = torch.where(good, torch.logaddexp(lp, b), lp)
        # Partition shift in probability space: 1 + sum_k (exp(new_lp_c) - exp(lp))
        diff_mass = (new_lp_c.exp() - lp.exp()).masked_fill(~good, 0.0).sum(dim=-1)
        log_z = torch.log1p(diff_mass.clamp(min=-0.999999))
        has_hit = hc >= 0
        safe_hc = hc.clamp(min=0)
        b_hit = b.gather(1, safe_hc.unsqueeze(1)).squeeze(1)
        new_y = torch.where(has_hit, torch.logaddexp(yb, b_hit), yb) - log_z
        nll = -new_y
        return (nll * w).sum() / w.sum().clamp(min=1e-8)

    with torch.no_grad():
        base_val = float(((-y_lp_base[val_mask]) * weights[val_mask]).sum() / weights[val_mask].sum().clamp(min=1e-8))
    best_val = base_val
    best_sd = None

    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3)
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = loss_subset(tr_m)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if (step + 1) % 20 == 0 or step == steps - 1:
            with torch.no_grad():
                vl = float(loss_subset(val_mask))
                if vl < best_val - 1e-5:
                    best_val = vl
                    best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    gain_nats = base_val - best_val
    if best_sd is None or gain_nats < 2e-4:
        return None, 0.0
    net.load_state_dict(best_sd)
    net.eval()
    return net.cpu(), gain_nats

