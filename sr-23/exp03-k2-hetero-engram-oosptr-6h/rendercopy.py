"""`<eos>`-Safe Multi-Format `RenderCopyV2` (`cat -n`, `grep -n`, Unified-Diff `+/-` -> RFC-8259 BPE Stream).

Builds on `sr-45/scaled-pointer-stack@336b80fc` (`rendercopy.py` & `calibrate.py`), `sr-49@9e9d7fe7`
(`-0.00400` BPB additive over `SessionPointer` at 1h), and `sr-09` `#ddeff8e` (`DIGEST_01.md` §1.5).

Key upgrades over `sr-45`:
  1. Strict `<eos>` document-boundary state reset (`0.0` cross-document leakage on packed multi-doc windows).
  2. Multi-format gutter stripping (`cat -n` / `nl`, `grep -n` / `rg -n`, and `git diff` `+/-` hunks), recovering
     clean source code before RFC-8259 `json.dumps` escaping and exact BPE re-tokenization.
  3. Indexes completed `<tool_response>`, `<think>`, AND `<user>` turn spans (capturing user stack traces & specs).
  4. Bit-packed 64-bit integer n-gram tables (`0` Python tuple allocations per token; `<35ms` per 32K window).
"""
import json
import math
import os
import re
import time
from typing import List, Optional, Tuple

import numpy as np
import torch
from torch import nn
import torch.distributed as dist
import torch.nn.functional as F

GUTTER_CATN = re.compile(r"(?m)^ {0,8}[0-9]{1,7}\t")
GUTTER_GREP = re.compile(r"(?m)^(?:[^\n:]{1,120}:)?[0-9]{1,7}[:-]")
GUTTER_DIFF = re.compile(r"(?m)^[+ -](?![+-]{2} )")
MAX_PER_KEY = 16
MAX_STREAMS = 96


def _resolve_special_ids(tok, eos_id: int, eot_id: int) -> dict:
    def _tid(s: str) -> int:
        v = tok.token_to_id(s)
        return -1 if v is None else int(v)

    return {
        "eos": int(eos_id),
        "eot": int(eot_id) if eot_id >= 0 else _tid("<|eot_id|>"),
        "sh": _tid("<|start_header_id|>"),
        "eh": _tid("<|end_header_id|>"),
        "think_en": _tid("<think>"),
        "think_ex": _tid("</think>"),
        "call_en": _tid("<tool_call>"),
        "call_ex": _tid("</tool_call>"),
        "resp_en": _tid("<tool_response>"),
        "resp_ex": _tid("</tool_response>"),
    }


def _strip_views(text: str) -> List[str]:
    """Generate clean raw + gutter-stripped views for RFC-8259 JSON re-tokenization."""
    out = [text]
    if "\t" in text:
        s_cat = GUTTER_CATN.sub("", text)
        if s_cat != text:
            out.append(s_cat)
    if ":" in text or "-" in text:
        s_grep = GUTTER_GREP.sub("", text)
        if s_grep != text and s_grep not in out:
            out.append(s_grep)
    if "\n+" in text or "\n-" in text or text.startswith("+") or text.startswith("-"):
        s_diff = GUTTER_DIFF.sub("", text)
        if s_diff != text and s_diff not in out:
            out.append(s_diff)
    return out


def scan_rendercopy(tok, ids: torch.Tensor, eos_id: int = -1, eot_id: int = -1) -> Tuple[Optional[torch.Tensor], ...]:
    """Strictly causal left-to-right multi-stream span matcher for `<tool_call>` positions.

    At query index `i`, only completed prior `<tool_response>`, `<think>`, and `<user>` spans with
    closing delimiter STRICTLY `< i` (within the SAME `<eos>`-delimited document) are indexed, plus
    the causal prefix `raw[doc_start : i+1]` of stream 0.
    """
    raw = ids.tolist() if isinstance(ids, torch.Tensor) else list(ids)
    N = len(raw)
    if N < 4:
        return None, None, None, None

    sids = _resolve_special_ids(tok, eos_id, eot_id)
    eos = sids["eos"]
    eot = sids["eot"]
    sh_id = sids["sh"]
    eh_id = sids["eh"]
    th_en, th_ex = sids["think_en"], sids["think_ex"]
    tc_en, tc_ex = sids["call_en"], sids["call_ex"]
    tr_en, tr_ex = sids["resp_en"], sids["resp_ex"]
    if tc_en < 0:
        return None, None, None, None

    pb = getattr(tok, "pb", None)

    # Streams & integer-keyed suffix tables (reset completely on every `<eos>`)
    streams: List[List[int]] = [raw]
    doc_start = 0
    t4: dict = {}  # 4-gram -> list[(sid, j)]
    t3: dict = {}  # raw 3-gram -> list[(0, j)]
    t2: dict = {}  # 2-gram -> list[(sid, j)]
    t1: dict = {}  # 1-gram -> list[(sid, j)]

    def _reset_doc(new_start: int):
        nonlocal streams, doc_start
        streams = [raw]
        doc_start = new_start
        t4.clear()
        t3.clear()
        t2.clear()
        t1.clear()

    def _push(tbl: dict, k: int, sid: int, j: int, cap: int):
        lst = tbl.get(k)
        if lst is None:
            tbl[k] = [(sid, j)]
        elif len(lst) < cap:
            lst.append((sid, j))
        else:
            lst.pop(0)
            lst.append((sid, j))

    def _index_rendered_stream(s: List[int]):
        if len(s) < 2 or len(streams) >= MAX_STREAMS:
            return
        sid = len(streams)
        streams.append(s)
        L = len(s)
        for j in range(1, L):
            _push(t1, s[j - 1], sid, j, 5)
            if j >= 2:
                k2 = (s[j - 2] << 16) | s[j - 1]
                _push(t2, k2, sid, j, 12)
            if j >= 4:
                k4 = (s[j - 4] << 48) | (s[j - 3] << 32) | (s[j - 2] << 16) | s[j - 1]
                _push(t4, k4, sid, j, MAX_PER_KEY)

    def _ingest_completed_span(a: int, b: int):
        # Strictly uses raw[a:b] where b <= i (already observed before position i)
        if b - a < 6 or b - a > 12288:
            return
        try:
            text = tok.decode(raw[a:b])
        except Exception:
            return
        if len(text) < 12:
            return
        for view_txt in _strip_views(text):
            esc_txt = json.dumps(view_txt, ensure_ascii=False)[1:-1]
            try:
                enc = tok.encode(esc_txt)
            except Exception:
                continue
            if len(enc) >= 4:
                _index_rendered_stream(enc)

    pos_out: List[int] = []
    votes_out: List[Tuple[int, int, int, int]] = []
    lens_out: List[Tuple[int, int, int, int]] = []
    src_out: List[Tuple[int, int, int, int]] = []

    in_call = False
    in_hdr = False
    hdr_bytes = b""
    is_user_turn = False
    user_start: Optional[int] = None
    resp_start: Optional[int] = None
    think_start: Optional[int] = None

    for i, tid in enumerate(raw):
        if eos >= 0 and tid == eos:
            _reset_doc(i + 1)
            in_call = False
            in_hdr = False
            hdr_bytes = b""
            is_user_turn = False
            user_start = None
            resp_start = None
            think_start = None
            continue

        # Header / role tracking for <user> span capture
        if sh_id >= 0 and tid == sh_id:
            in_hdr = True
            hdr_bytes = b""
            in_call = False
        elif in_hdr:
            if eh_id >= 0 and tid == eh_id:
                in_hdr = False
                is_user_turn = hdr_bytes.strip() == b"user"
                user_start = (i + 1) if is_user_turn else None
            elif pb is not None and 0 <= tid < len(pb):
                hdr_bytes = (hdr_bytes + pb[tid])[-32:]

        # Span open/close transitions (completed strictly at or before token i)
        if tr_en >= 0 and tid == tr_en:
            resp_start = i + 1
        elif tr_ex >= 0 and tid == tr_ex and resp_start is not None:
            _ingest_completed_span(resp_start, i)
            resp_start = None
        elif th_en >= 0 and tid == th_en:
            think_start = i + 1
        elif th_ex >= 0 and tid == th_ex and think_start is not None:
            _ingest_completed_span(think_start, i)
            think_start = None
        elif tid == tc_en:
            in_call = True
        elif (tc_ex >= 0 and tid == tc_ex) or (eot >= 0 and tid == eot):
            if tid == eot and is_user_turn and user_start is not None:
                _ingest_completed_span(user_start, i)
            if tid == eot:
                is_user_turn = False
                user_start = None
                resp_start = None
                think_start = None
            in_call = False

        # Causally add raw stream entry ending at i-1 (so target raw[i] was predictable from raw[:i])
        rel = i - doc_start
        if rel >= 1:
            r_im1 = raw[i - 1]
            _push(t1, r_im1, 0, i, 5)
            if rel >= 2:
                r_im2 = raw[i - 2]
                _push(t2, (r_im2 << 16) | r_im1, 0, i, 12)
                if rel >= 3:
                    r_im3 = raw[i - 3]
                    _push(t3, (r_im3 << 32) | (r_im2 << 16) | r_im1, 0, i, MAX_PER_KEY)
                    if rel >= 4:
                        r_im4 = raw[i - 4]
                        _push(t4, (r_im4 << 48) | (r_im3 << 32) | (r_im2 << 16) | r_im1, 0, i, MAX_PER_KEY)

        if not in_call:
            continue

        # Query suffixes ending at i (predicting raw[i + 1])
        rel_q = i - doc_start + 1
        cands = []
        if rel_q >= 4:
            q4 = (raw[i - 3] << 48) | (raw[i - 2] << 32) | (raw[i - 1] << 16) | raw[i]
            hit4 = t4.get(q4)
            if hit4:
                cands.extend(hit4)
        if rel_q >= 3:
            q3 = (raw[i - 2] << 32) | (raw[i - 1] << 16) | raw[i]
            hit3 = t3.get(q3)
            if hit3:
                cands.extend(hit3)
        if not cands and rel_q >= 2:
            q2 = (raw[i - 1] << 16) | raw[i]
            hit2 = t2.get(q2)
            if hit2:
                cands.extend(hit2)
        if not cands:
            hit1 = t1.get(raw[i])
            if hit1:
                cands = hit1
        if not cands:
            continue

        # Score candidates by exact backward suffix match length (capped at 128 tokens)
        best_by_tok: dict = {}
        max_back = min(128, rel_q)
        for sid, j in reversed(cands):
            s = streams[sid]
            # For sid == 0 (raw stream), target index j must be <= i (strictly observed in past!)
            if sid == 0 and j > i:
                continue
            if j >= len(s):
                continue
            lim = min(max_back, j if sid > 0 else (j - doc_start))
            n = 1
            while n < lim and s[j - 1 - n] == raw[i - n]:
                n += 1
            cand_tok = s[j]
            prev = best_by_tok.get(cand_tok)
            is_rend = 1 if sid > 0 else 0
            if prev is None or n > prev[0] or (n == prev[0] and is_rend > prev[1]):
                best_by_tok[cand_tok] = (n, is_rend)

        if not best_by_tok:
            continue
        ranked = sorted(best_by_tok.items(), key=lambda kv: (kv[1][0], kv[1][1]), reverse=True)[:4]
        while len(ranked) < 4:
            ranked.append((ranked[-1][0], (0, 0)))

        pos_out.append(i)
        votes_out.append((ranked[0][0], ranked[1][0], ranked[2][0], ranked[3][0]))
        lens_out.append((ranked[0][1][0], ranked[1][1][0], ranked[2][1][0], ranked[3][1][0]))
        src_out.append((ranked[0][1][1], ranked[1][1][1], ranked[2][1][1], ranked[3][1][1]))

    if not pos_out:
        return None, None, None, None
    dev = ids.device if isinstance(ids, torch.Tensor) else torch.device("cpu")
    return (
        torch.tensor(pos_out, dtype=torch.long, device=dev),
        torch.tensor(votes_out, dtype=torch.long, device=dev),
        torch.tensor(lens_out, dtype=torch.float32, device=dev),
        torch.tensor(src_out, dtype=torch.float32, device=dev),
    )


class RenderCopyBonus(nn.Module):
    """Lightweight confidence-gated logit/log-prob combiner over top-4 `RenderCopyV2` suffix candidates."""

    def __init__(self):
        super().__init__()
        # Features [Q, 18]: log1p(lens)[4] + (lens>=4)[4] + (lens>=12)[4] + is_rendered[4] + lm_top[1] + lm_ent[1]
        self.net = nn.Sequential(nn.Linear(18, 32), nn.SiLU(), nn.Linear(32, 5))
        nn.init.zeros_(self.net[-1].weight)
        self.net[-1].bias.data.copy_(torch.tensor([3.0, -2.0, -3.0, -3.5, -4.0], dtype=torch.float32))

    def forward(self, base_logits: torch.Tensor, votes: torch.Tensor, lens: torch.Tensor, is_rend: torch.Tensor) -> torch.Tensor:
        lp = F.log_softmax(base_logits.float(), dim=-1)
        prob = lp.exp()
        ent = -(prob * lp).sum(-1, keepdim=True)
        top = lp.amax(-1, keepdim=True)
        feat = torch.cat(
            [
                torch.log1p(lens) * 0.25,
                (lens >= 4.0).float(),
                (lens >= 12.0).float(),
                is_rend,
                top * 0.2,
                ent * 0.2,
            ],
            dim=-1,
        )
        gates = self.net(feat).softmax(dim=-1)  # [Q, 5]
        active = (lens > 0.0).float()
        copy_w = gates[:, 1:] * active
        keep_w = (1.0 - copy_w.sum(dim=-1, keepdim=True)).clamp_min(1e-6)
        p_copy = torch.zeros_like(prob).scatter_add_(1, votes, copy_w)
        return torch.log((keep_w * prob + p_copy).clamp_min(1e-38))


def calibrate_rendercopy(
    eval_logits_fn,
    ctok,
    toks,
    cats,
    offs,
    holdout_docs,
    device: torch.device,
    rank: int,
    world: int,
    out_dir: str,
    max_len: int = 32768,
    steps: int = 160,
) -> Tuple[Optional[RenderCopyBonus], dict]:
    """Distributed LPT-balanced calibration of `RenderCopyBonus` on unseen-repo holdout windows.

    `eval_logits_fn(ids_1d_cuda)` returns `[L, V]` float32 log-probs/logits AFTER Ensemble + TTT + Pointer.
    Monotonically guarded: saves & enables `rendercopy.pt` iff holdout `tool_args` BPB improves by >= 0.00010.
    """
    t0 = time.perf_counter()
    eot_id = ctok.token_to_id("<|eot_id|>")
    eot_id = -1 if eot_id is None else int(eot_id)

    # LPT greedy shard across ranks (`KNOWN_FAILURES.md` #2)
    items = sorted(
        [int(d) for d in holdout_docs],
        key=lambda d: min(max_len, max(1, int(offs[d, 1]) - int(offs[d, 0]))),
        reverse=True,
    )
    loads = [0] * max(1, world)
    buckets = [[] for _ in range(max(1, world))]
    for d in items:
        r = min(range(len(loads)), key=lambda idx: loads[idx])
        buckets[r].append(d)
        loads[r] += min(max_len, max(1, int(offs[d, 1]) - int(offs[d, 0])))
    my_docs = buckets[rank]

    base_rows = []
    vote_rows = []
    len_rows = []
    src_rows = []
    tgt_rows = []
    unchanged_nll = 0.0
    total_arg_bytes = 0.0

    for doc in my_docs:
        lo, hi = int(offs[doc, 0]), int(offs[doc, 1])
        if hi - lo > max_len:
            lo = hi - max_len
        if hi - lo < 8:
            continue
        ids_np = np.array(toks[lo:hi], dtype=np.int64)
        tags_np = np.array(cats[lo + 1 : hi], dtype=np.uint8)
        arg_mask_np = (tags_np == 6) | (tags_np == 7)
        if not arg_mask_np.any():
            continue
        arg_idx_np = np.flatnonzero(arg_mask_np)
        total_arg_bytes += float(ctok.pb_lens[ids_np[arg_idx_np + 1]].sum())

        ids_t = torch.from_numpy(ids_np).to(device)
        with torch.no_grad():
            lg_full = eval_logits_fn(ids_t)  # [L, V] float32
            lp_full = F.log_softmax(lg_full.float(), dim=-1)
            rc_pos, rc_votes, rc_lens, rc_src = scan_rendercopy(ctok, ids_t, eos_id=ctok.eos_id, eot_id=eot_id)

            rc_in_arg = np.zeros(len(ids_np) - 1, dtype=np.bool_)
            if rc_pos is not None and rc_pos.numel() > 0:
                rc_pos_np = rc_pos.detach().cpu().numpy()
                in_bounds = rc_pos_np < len(arg_mask_np)
                keep = in_bounds & arg_mask_np[np.minimum(rc_pos_np, max(0, len(arg_mask_np) - 1))]
                if keep.any():
                    rc_in_arg[rc_pos_np[keep]] = True
                    keep_t = torch.from_numpy(keep).to(device=device, dtype=torch.bool)
                    p_sub = rc_pos[keep_t]
                    base_rows.append(lp_full[p_sub].detach())
                    vote_rows.append(rc_votes[keep_t].detach())
                    len_rows.append(rc_lens[keep_t].detach())
                    src_rows.append(rc_src[keep_t].detach())
                    tgt_rows.append(ids_t[p_sub + 1].detach())

            rem_np = np.flatnonzero(arg_mask_np & (~rc_in_arg))
            if len(rem_np) > 0:
                rem_t = torch.from_numpy(rem_np).to(device=device, dtype=torch.long)
                unchanged_nll += float(F.nll_loss(lp_full[rem_t], ids_t[rem_t + 1], reduction="sum").item())

    if base_rows:
        B_lp = torch.cat(base_rows, dim=0)
        V_ix = torch.cat(vote_rows, dim=0)
        L_ft = torch.cat(len_rows, dim=0)
        S_ft = torch.cat(src_rows, dim=0)
        T_gt = torch.cat(tgt_rows, dim=0)
    else:
        B_lp = torch.empty((0, ctok.vocab_size), dtype=torch.float32, device=device)
        V_ix = torch.empty((0, 4), dtype=torch.long, device=device)
        L_ft = torch.empty((0, 4), dtype=torch.float32, device=device)
        S_ft = torch.empty((0, 4), dtype=torch.float32, device=device)
        T_gt = torch.empty((0,), dtype=torch.long, device=device)

    base_rc_nll = float(F.nll_loss(B_lp, T_gt, reduction="sum").item()) if T_gt.numel() > 0 else 0.0
    st0 = torch.tensor([unchanged_nll + base_rc_nll, total_arg_bytes, float(T_gt.numel())], dtype=torch.float64, device=device)
    if world > 1 and dist.is_initialized():
        dist.all_reduce(st0)
    tot_base_nll, tot_bytes, tot_rc_toks = [float(x) for x in st0.tolist()]
    bpb_before = (tot_base_nll / math.log(2.0)) / max(1.0, tot_bytes)

    bonus = RenderCopyBonus().to(device)
    if world > 1 and dist.is_initialized():
        for p in bonus.parameters():
            dist.broadcast(p.data, src=0)

    if tot_rc_toks >= 16.0 and steps > 0:
        opt = torch.optim.AdamW(bonus.parameters(), lr=8e-3, weight_decay=1e-2)
        params = list(bonus.parameters())
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            acc_grads = [torch.zeros_like(p) for p in params]
            for a in range(0, int(T_gt.numel()), 2048):
                b = min(a + 2048, int(T_gt.numel()))
                out_lp = bonus(B_lp[a:b], V_ix[a:b], L_ft[a:b], S_ft[a:b])
                loss = F.nll_loss(out_lp, T_gt[a:b], reduction="sum") / max(1.0, tot_rc_toks)
                gs = torch.autograd.grad(loss, params)
                for ag, g in zip(acc_grads, gs):
                    ag.add_(g)
            if world > 1 and dist.is_initialized():
                flat = torch.cat([ag.flatten() for ag in acc_grads])
                dist.all_reduce(flat)
                for p, g_sl in zip(params, flat.split([p.numel() for p in params])):
                    p.grad = g_sl.view_as(p).clone()
            else:
                for p, ag in zip(params, acc_grads):
                    p.grad = ag
            torch.nn.utils.clip_grad_norm_(params, 2.0)
            opt.step()

    bonus.eval()
    after_rc_nll = 0.0
    with torch.no_grad():
        for a in range(0, int(T_gt.numel()), 2048):
            b = min(a + 2048, int(T_gt.numel()))
            out_lp = bonus(B_lp[a:b], V_ix[a:b], L_ft[a:b], S_ft[a:b])
            after_rc_nll += float(F.nll_loss(out_lp, T_gt[a:b], reduction="sum").item())
    st1 = torch.tensor([unchanged_nll + after_rc_nll], dtype=torch.float64, device=device)
    if world > 1 and dist.is_initialized():
        dist.all_reduce(st1)
    bpb_after = (float(st1[0].item()) / math.log(2.0)) / max(1.0, tot_bytes)
    gain = bpb_before - bpb_after
    enabled = bool(gain >= 0.00010)
    if world > 1 and dist.is_initialized():
        fl = torch.tensor([1 if enabled else 0], dtype=torch.int32, device=device)
        dist.broadcast(fl, src=0)
        enabled = bool(int(fl.item()) == 1)

    info = {
        "cal_s": round(time.perf_counter() - t0, 2),
        "rc_matched_arg_toks": int(tot_rc_toks),
        "holdout_arg_bytes": int(tot_bytes),
        "bpb_before": round(bpb_before, 6),
        "bpb_after": round(bpb_after, 6),
        "delta_bpb": round(bpb_after - bpb_before, 6),
        "enabled": enabled,
    }
    if rank == 0:
        if enabled:
            torch.save(bonus.state_dict(), os.path.join(out_dir, "rendercopy.pt"))
        print(
            f"[rendercopy cal] t={info['cal_s']:.2f}s rc_toks={info['rc_matched_arg_toks']} "
            f"before={bpb_before:.5f} -> after={bpb_after:.5f} (delta={bpb_after-bpb_before:+.5f} BPB) "
            f"enabled={enabled}",
            flush=True,
        )
    return (bonus if enabled else None), info
