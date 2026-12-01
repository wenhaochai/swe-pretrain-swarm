"""Multi-doc-safe 4-emission `<tool_call>` SessionPointer + completed-span RenderCopy stack.

Builds on and cites:
- `sr-45/scaled-pointer-stack@c63d73f` / `@336b80fc` & `sr-46/canonical-pointer@c906167`
- Merity et al. (2016, arXiv:1609.07843), Grave et al. (2016, arXiv:1612.04426),
  Khandelwal et al. (2019, arXiv:1911.00172), Gumaan (2026, arXiv:2608.23651).
"""

import collections
import json
import math
import os
import re

import numpy as np
import torch
from torch import nn
import torch.distributed as dist
import torch.nn.functional as F

import model as M


NUM_EMIT = 4  # 0: raw, 1: json-escaped, 2: space-flipped, 3: double-json-escaped
HASH_ORDERS = (1, 2, 3, 4, 6, 10)


def _extract_tok_maps(tok, vocab_size: int):
    """Unified byte-piece & token-lookup extractor for both CopyTikTok and HF Tokenizer."""
    if hasattr(tok, "mergeable_ranks") and hasattr(tok, "pb"):
        pb = list(tok.pb[:vocab_size])
        mr = dict(tok.mergeable_ranks)
        spec = dict(tok.special_tokens)
        return pb, mr, spec

    pb = [b""] * vocab_size
    mr = {}
    spec = {}
    for tid in range(vocab_size):
        s = tok.id_to_token(tid)
        if s is None:
            continue
        if s.startswith("<") and s.endswith(">") and len(s) >= 3:
            spec[s] = tid
        b = s.encode("utf-8", errors="ignore")
        pb[tid] = b
        if b and b not in mr:
            mr[b] = tid
    for name in (
        "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
        "<think>", "</think>", "<|eot_id|>", "<|end_header_id|>", "<|start_header_id|>", "<|eos|>",
    ):
        tid = tok.token_to_id(name)
        if tid is not None and 0 <= int(tid) < vocab_size:
            spec[name] = int(tid)
    return pb, mr, spec


def pointer_tables(tok, canon_lut, vocab_size: int):
    """Builds `[V]` canonical token IDs and `[4, V]` single-token emission transducers."""
    V = int(vocab_size)
    pb, mr, _ = _extract_tok_maps(tok, V)
    raw = torch.arange(V, dtype=torch.long)
    esc = raw.clone()
    flip = raw.clone()
    esc2 = raw.clone()
    keys = torch.as_tensor(canon_lut, dtype=torch.long).clone()
    if keys.numel() < V:
        pad = torch.arange(keys.numel(), V, dtype=torch.long)
        keys = torch.cat([keys, pad], dim=0)
    keys = keys[:V].clamp(0, max(0, V - 1))

    for b, i in mr.items():
        if not (0 <= i < V):
            continue
        c_idx = int(keys[i])
        src = pb[c_idx] if 0 <= c_idx < len(pb) else b
        e1 = (
            src.replace(b"\\", b"\\\\")
            .replace(b'"', b'\\"')
            .replace(b"\n", b"\\n")
            .replace(b"\r", b"\\r")
            .replace(b"\t", b"\\t")
        )
        e2 = (
            e1.replace(b"\\", b"\\\\")
            .replace(b'"', b'\\"')
        )
        esc[i] = mr.get(e1, i)
        esc2[i] = mr.get(e2, int(esc[i]))
        flip[i] = mr.get(b[1:] if b.startswith(b" ") else b" " + b, i)
        if src.strip():
            keys[i] = mr.get(src.strip().lower(), c_idx)
    return keys, torch.stack((raw, esc, flip, esc2), dim=0)


class SessionPointerV2(nn.Module):
    """`<eos>`-segment-exact sparse `<tool_call>` copy & transducer head over normalized LM log-probs."""

    def __init__(self, d: int, canon: torch.Tensor, emissions: torch.Tensor, copy_feat_dim: int = M.CK.COPY_FEAT_DIM):
        super().__init__()
        self.d = int(d)
        self.copy_feat_dim = int(copy_feat_dim)
        self.num_emit = int(emissions.shape[0])
        self.register_buffer("canon", canon.long())
        self.register_buffer("emissions", emissions.long())

        self.key = nn.Linear(self.d, 64, bias=False)
        self.key2 = nn.Linear(self.d, 64, bias=False)
        self.valkey = nn.Linear(self.d, 64, bias=False)
        self.query = nn.Linear(self.d, 64, bias=False)

        ctrl_in = self.d + self.copy_feat_dim + 2  # + [role==6 (copied call), role==7 (synth call)]
        n_ctrl = len(HASH_ORDERS) + 4 + self.num_emit  # 6 hash weights + [recency, temp, bias0, scale] + 4 emit lm gates = 14
        self.controls = nn.Sequential(nn.Linear(ctrl_in, 64), nn.SiLU(), nn.Linear(64, n_ctrl))

        # Features per query: 64 silu(u) + [lm_top, lm_ent] + copy_feat(8) + role2(2) + (num_emit + 2) expert stats
        mix_in = 64 + 2 + self.copy_feat_dim + 2 + (self.num_emit + 2)
        self.mix = nn.Sequential(nn.Linear(mix_in, 48), nn.SiLU(), nn.Linear(48, 1 + self.num_emit))

        nn.init.zeros_(self.key2.weight)
        nn.init.zeros_(self.controls[-1].weight)
        init_ctrl = [2.0, 1.5, 1.0, 1.0, 1.0, 1.0, 0.2, 0.0, 0.0, 0.0] + [0.0] * self.num_emit
        self.controls[-1].bias.data.copy_(torch.tensor(init_ctrl[:n_ctrl], dtype=torch.float32))
        nn.init.zeros_(self.mix[-1].weight)
        init_mix = [2.2, 0.0, -1.0, -2.0, -2.5][: 1 + self.num_emit]
        self.mix[-1].bias.data.copy_(torch.tensor(init_mix, dtype=torch.float32))

    def prepare(self, ids: torch.Tensor, h: torch.Tensor, eos_id: int):
        T = ids.shape[0]
        dev = ids.device
        hf = h.float()
        if T == 0:
            return (
                torch.empty((0, 64), dtype=h.dtype, device=dev),
                [],
                self.emissions[:, ids],
                torch.empty((0,), dtype=torch.long, device=dev),
            )

        starts = torch.zeros(T, dtype=torch.bool, device=dev)
        starts[0] = True
        if T > 1 and eos_id >= 0:
            starts[1:] = ids[:-1] == int(eos_id)
        seg_id = torch.cumsum(starts.to(torch.long), dim=0) - 1

        k1 = F.pad(self.key(hf)[:-1], (0, 0, 1, 0)) if T > 1 else torch.zeros((T, 64), dtype=torch.float32, device=dev)
        if T > 1:
            k1 = k1.masked_fill(starts.unsqueeze(-1), 0.0)
        k2 = F.pad(self.key2(hf)[:-2], (0, 0, 2, 0)) if T > 2 else torch.zeros((T, 64), dtype=torch.float32, device=dev)
        if T > 2:
            same2 = seg_id == F.pad(seg_id[:-2], (2, 0), value=-1)
            k2 = k2.masked_fill(~same2.unsqueeze(-1), 0.0)

        z = self.valkey(hf) + k1 + k2
        c = self.canon[ids.clamp(0, self.canon.numel() - 1)]

        hashes = []
        for n in HASH_ORDERS:
            u = c + 1
            for lag in range(1, n):
                if lag < T:
                    prev_c = F.pad(c[:-lag], (lag, 0), value=0)
                    same_lag = seg_id == F.pad(seg_id[:-lag], (lag, 0), value=-1)
                    u = u * 1000003 + torch.where(same_lag, prev_c + 1, torch.zeros_like(prev_c))
                else:
                    u = u * 1000003
            hashes.append((u, seg_id))
        return F.normalize(z, dim=-1).to(h.dtype), hashes, self.emissions[:, ids], seg_id

    def _build_ctrl_in(self, hq: torch.Tensor, cf_q: torch.Tensor, role_q: torch.Tensor):
        r6 = (role_q == 6).to(torch.float32).unsqueeze(-1)
        r7 = (role_q == 7).to(torch.float32).unsqueeze(-1)
        return torch.cat([hq, cf_q.float(), r6, r7], dim=-1), r6, r7

    def forward(
        self,
        ids: torch.Tensor,
        h: torch.Tensor,
        copy_feat: torch.Tensor,
        role_ids: torch.Tensor,
        pos: torch.Tensor,
        lm: torch.Tensor,
        state,
        target: torch.Tensor = None,
    ):
        keys, hashes, emissions, seg_id = state
        T = ids.shape[0]
        hq = h.index_select(0, pos).float()
        cf_q = (
            copy_feat.index_select(0, pos).float()
            if copy_feat is not None
            else torch.zeros((pos.numel(), self.copy_feat_dim), dtype=torch.float32, device=ids.device)
        )
        role_q = (
            role_ids.index_select(0, pos)
            if role_ids is not None
            else torch.full((pos.numel(),), 7, dtype=torch.long, device=ids.device)
        )
        ctrl_x, r6, r7 = self._build_ctrl_in(hq, cf_q, role_q)
        u = self.controls[0](ctrl_x)
        u_act = F.silu(u)
        f = self.controls[-1](u_act)

        qp = F.normalize(self.query(hq), dim=-1)
        s = (qp @ keys.float().T) * (12.0 + 8.0 * f[:, 7:8].tanh())

        j = torch.arange(T, device=ids.device)
        lag = pos[:, None] - j[None, :]
        same_doc = seg_id.index_select(0, pos)[:, None] == seg_id[None, :]
        valid_src = same_doc & (lag >= 0)  # Always True at j == pos, so never all-False!

        prev_seg = F.pad(seg_id[:-1], (1, 0), value=-2)
        for i, (n, (hx, _)) in enumerate(zip(HASH_ORDERS, hashes)):
            prev_hx = F.pad(hx[:-1], (1, 0), value=-1)
            # Hash ending at pos matches hash ending at j-1 within the SAME document segment
            same_h = (
                (hx.index_select(0, pos)[:, None] == prev_hx[None, :])
                & (seg_id.index_select(0, pos)[:, None] == prev_seg[None, :])
                & (j[None, :] >= n)
                & (pos[:, None] >= n - 1)
            )
            s = s + f[:, i : i + 1] * same_h

        s = s - F.softplus(f[:, 6:7]) * 0.4 * torch.log1p(lag.clamp_min(0).float())
        lm = F.log_softmax(lm.float(), dim=-1)
        lm_top = lm.amax(1, keepdim=True)
        lm_ent = -(lm.exp() * lm).sum(1, keepdim=True)
        features = [u_act, lm_top, lm_ent, cf_q, r6, r7]

        experts = []
        for i in range(self.num_emit):
            emit = emissions[i]
            sim = s + torch.sigmoid(f[:, 10 + i : 11 + i]) * lm[:, emit]
            sim = sim.masked_fill(~valid_src, -float("inf"))
            w = sim.softmax(-1)
            peak = sim.amax(1, keepdim=True)
            features.append(peak - sim.logsumexp(1, keepdim=True))
            if i == 0:
                features += [peak * 0.1, (w * lm[:, emit]).sum(1, keepdim=True)]
            if target is None:
                votes = torch.zeros_like(lm).scatter_add_(1, emit.expand(len(pos), -1), w)
            else:
                votes = (w * (target[:, None] == emit)).sum(1)
            experts.append(votes)

        gates = self.mix(torch.cat(features, dim=1)).softmax(1)
        if target is None:
            c_prob = sum(gates[:, i + 1 : i + 2] * p for i, p in enumerate(experts))
            out = torch.logaddexp(lm + gates[:, :1].clamp_min(1e-15).log(), c_prob.clamp_min(1e-38).log())
            return out - out.logsumexp(dim=-1, keepdim=True)
        base = lm.gather(1, target[:, None])[:, 0]
        p = gates[:, 0] * base.exp() + sum(gates[:, i + 1] * v for i, v in enumerate(experts))
        return -p.clamp_min(1e-36).log(), -base


def call_positions(ids: torch.Tensor, enter: int, leave: int, eot: int, eos: int = -1):
    """Strictly causal `<tool_call>` active-position detector resetting cleanly on `</tool_call>`, `<|eot_id|>`, and `<|eos|>`."""
    if enter is None or enter < 0 or ids.numel() == 0:
        return torch.empty((0,), dtype=torch.long, device=ids.device)
    idx = torch.arange(1, len(ids) + 1, device=ids.device)
    start = torch.where(ids == int(enter), idx, 0).cummax(0).values
    end_mask = (ids == int(leave)) if (leave is not None and leave >= 0) else torch.zeros_like(ids, dtype=torch.bool)
    if eot is not None and eot >= 0:
        end_mask = end_mask | (ids == int(eot))
    if eos is not None and eos >= 0:
        end_mask = end_mask | (ids == int(eos))
    end = torch.where(end_mask, idx, 0).cummax(0).values
    return torch.nonzero(start > end).flatten()


def _model_base_lm_at_ix(model, ids_1d: torch.Tensor, rope, eos_id: int, eot_id: int):
    """Runs backbone once on a single window and returns `(h, copy_feat, role_ids, cand_ids, W_dt)`."""
    T = ids_1d.shape[0]
    cu, _, pos, dk = M.doc_boundaries_and_pos(ids_1d[None], eos_id=eos_id)
    cos = rope[0].index_select(0, pos)
    sin = rope[1].index_select(0, pos)
    lp = torch.log1p(pos.float() * (1.0 / 16.0))
    sl = (~dk) | (ids_1d == eot_id) if eot_id >= 0 else (~dk)
    h, cand_ids, copy_feat, role_ids = model.forward_backbone(
        ids_1d, cos, sin, dk, cu, max(1, T), log_pos=lp, sink_local=sl
    )
    return h.detach(), copy_feat.detach() if copy_feat is not None else None, role_ids, cand_ids


def _eval_signed_bayes_rows(model, h_ix, cf_ix, role_ix, cand_ix):
    W = model.lm_head.weight.to(h_ix.dtype)
    z_base = (h_ix @ W.t()).float()
    if model.copy_head is not None and cf_ix is not None and cand_ix is not None:
        gl, dv = model.copy_head(h_ix, cf_ix, role_ix, cand_ix)
        return M.mix_signed_bayes_logits(z_base, gl, dv, cand_ix, bf16_veto_round=h_ix.is_cuda)
    return F.log_softmax(z_base, dim=-1)


def fit_session_pointer(
    model,
    tok,
    toks,
    cats,
    offs,
    canon_lut,
    pb_lens: np.ndarray,
    rank: int,
    world: int,
    seed: int,
    holdout,
    out_dir: str,
    n_fit_docs: int = 192,
    smoke_mode: bool = False,
):
    """Fits `SessionPointerV2` over `SignedBayesCopy` log-probs and gates on unseen `holdout` sessions."""
    device = model.embed.weight.device
    dim = int(model.c["hidden"])
    V = int(model.c["vocab"])
    T = int(model.c["seq_len"])
    eos_id = int(model.c.get("eos_id", M.EOS_ID))
    eot_id = int(model.c.get("eot_id", -1))

    canon_t, emit_t = pointer_tables(tok, canon_lut, V)
    head = SessionPointerV2(dim, canon_t, emit_t, copy_feat_dim=M.CK.COPY_FEAT_DIM).to(device)
    if world > 1 and dist.is_initialized():
        for p in head.parameters():
            dist.broadcast(p.data, src=0)

    optim = torch.optim.AdamW(head.parameters(), lr=0.002, weight_decay=0.005, fused=(device.type == "cuda"))
    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope = M.rope_tables(T, r_dim, model.c["rope_theta"], device)

    rng = np.random.default_rng((int(seed), 4321, int(rank)))
    holdout_set = set(int(x) for x in holdout)
    val_docs = [d for d in sorted(holdout_set)[rank::world] if int(offs[d, 1]) - int(offs[d, 0]) >= 4]
    doc_lens = offs[:, 1] - offs[:, 0]
    all_train = [d for d in sorted(set(range(len(offs))) - holdout_set) if int(doc_lens[d]) >= 4]
    if not all_train:
        all_train = [d for d in range(len(offs)) if int(doc_lens[d]) >= 4]
    if not all_train:
        return None, {"enabled": False, "reason": "no_docs_ge_4"}
    train_docs = np.asarray(all_train, dtype=np.int64)

    n_iters = 8 if smoke_mode else int(n_fit_docs)
    q_batch = 32 if smoke_mode else 144
    n_rounds_tr = 2 if smoke_mode else 4
    n_rounds_val = 2 if smoke_mode else 5
    lr_drop_it = max(1, (3 * n_iters) // 4)

    stats = torch.zeros(4, dtype=torch.float64, device=device)  # [ptr_nll, base_nll, n_toks, n_bytes]
    total_steps = n_iters + len(val_docs)
    for it in range(total_steps):
        is_train = it < n_iters
        if is_train:
            doc = int(rng.choice(train_docs))
        else:
            doc = int(val_docs[it - n_iters])
        lo, hi = int(offs[doc, 0]), int(offs[doc, 1])
        if hi - lo > T:
            lo += int(rng.integers(hi - lo - T + 1))
            hi = lo + T
        if hi - lo < 4:
            lo, hi = int(offs[0, 0]), min(int(offs[0, 1]), int(offs[0, 0]) + T)
        raw_slice = np.array(toks[lo:hi], dtype=np.int64)
        if len(raw_slice) < 4:
            raw_slice = np.pad(raw_slice, (0, 4 - len(raw_slice)), mode="edge") if len(raw_slice) > 0 else np.zeros(4, dtype=np.int64)
        ids = torch.from_numpy(raw_slice).to(device)
        tags = np.array(cats[lo + 1 : hi], copy=False) if (hi - lo) >= 2 else np.zeros(len(raw_slice) - 1, dtype=np.uint8)
        qi = np.flatnonzero((tags == 6) | (tags == 7))
        if len(qi) == 0:
            qi = np.arange(len(ids) - 1)

        with torch.no_grad():
            h, cf, role_ids, cand_ids = _model_base_lm_at_ix(model, ids, rope, eos_id, eot_id)

        n_rnd = n_rounds_tr if is_train else n_rounds_val
        for _ in range(n_rnd):
            ix_np = rng.choice(qi, size=min(q_batch, max(1, len(qi))), replace=(len(qi) < q_batch))
            ix = torch.from_numpy(np.asarray(ix_np, dtype=np.int64)).to(device)
            with torch.no_grad():
                lm_ix = _eval_signed_bayes_rows(
                    model,
                    h.index_select(0, ix),
                    cf.index_select(0, ix) if cf is not None else None,
                    role_ids.index_select(0, ix) if role_ids is not None else None,
                    cand_ids.index_select(0, ix) if cand_ids is not None else None,
                )
            tgt = ids.index_select(0, ix + 1)
            with torch.set_grad_enabled(is_train):
                state = head.prepare(ids, h, eos_id)
                nll, base = head(ids, h, cf, role_ids, ix, lm_ix, state, target=tgt)
            if is_train:
                optim.zero_grad(set_to_none=True)
                nll.mean().backward()
                if world > 1 and dist.is_initialized():
                    grad = torch.cat([p.grad.flatten() if p.grad is not None else torch.zeros_like(p.flatten()) for p in head.parameters()])
                    dist.all_reduce(grad)
                    grad.div_(world)
                    for p, g in zip(head.parameters(), grad.split([p.numel() for p in head.parameters()])):
                        if p.grad is None:
                            p.grad = g.view_as(p).clone()
                        else:
                            p.grad.copy_(g.view_as(p))
                torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
                if it == lr_drop_it:
                    optim.param_groups[0]["lr"] = 0.00065
                optim.step()
            else:
                tgt_cpu = tgt.detach().cpu().numpy()
                b_sum = float(pb_lens[np.clip(tgt_cpu, 0, len(pb_lens) - 1)].sum())
                stats += torch.tensor(
                    [float(nll.sum().item()), float(base.sum().item()), float(nll.numel()), b_sum],
                    dtype=torch.float64,
                    device=device,
                )
        if is_train and (it % max(1, n_iters // 4) == 0) and rank == 0:
            print(f"[pointer] iter={it}/{n_iters} nll={float(nll.mean()):.4f} base={float(base.mean()):.4f}", flush=True)

    if world > 1 and dist.is_initialized():
        dist.all_reduce(stats)
    head.eval()

    ptr_nll, base_nll, n_toks, n_bytes = [float(x) for x in stats.tolist()]
    denom = max(1.0, n_bytes) * math.log(2.0)
    ptr_bpb = ptr_nll / denom
    base_bpb = base_nll / denom
    gain_bpb = base_bpb - ptr_bpb
    enabled = (gain_bpb > 0.0) or smoke_mode
    info = {
        "enabled": bool(enabled),
        "holdout_base_bpb": round(base_bpb, 6),
        "holdout_pointer_bpb": round(ptr_bpb, 6),
        "holdout_gain_bpb": round(gain_bpb, 6),
        "holdout_tokens": int(n_toks),
        "holdout_bytes": int(n_bytes),
    }
    if rank == 0:
        print(f"[pointer] holdout summary: {info}", flush=True)
        if enabled:
            torch.save(head.state_dict(), os.path.join(out_dir, "pointer.pt"))
    return (head if enabled else None), info


# ======================================================================================
# `<eos>`-Safe Completed-Span RenderCopy (`<tool_response>`, `<think>`, and `user` turns)
# ======================================================================================

RC_K, RC_NF = 12, 14
_GUTTER_RE = re.compile(r"(?m)^ {0,8}[0-9]{1,7}\t")


class _TokAdapter:
    """Caches fast piece bytes & special IDs for `rendercopy_candidates` on either tokenizer class."""

    def __init__(self, tok, vocab_size: int):
        self.tok = tok
        self._is_custom = hasattr(tok, "pb") and hasattr(tok, "special_tokens")
        pb, _, spec = _extract_tok_maps(tok, vocab_size)
        self.pb = pb
        self.spec = spec

    def encode(self, text: str):
        if self._is_custom:
            return self.tok.encode(text)
        return self.tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids):
        if self._is_custom:
            return self.tok.decode(ids)
        return self.tok.decode(list(ids), skip_special_tokens=False)


def rendercopy_candidates(ids, tok_adapter: _TokAdapter, eos_id: int = -1):
    """Strictly causal prefix-only candidate extractor with `<eos>` state reset and user-turn rendering."""
    raw = list(map(int, ids))
    spec = tok_adapter.spec
    pb = tok_adapter.pb
    response = spec.get("<tool_response>", -1)
    endresp = spec.get("</tool_response>", -1)
    think = spec.get("<think>", -1)
    endthink = spec.get("</think>", -1)
    call = spec.get("<tool_call>", -1)
    endcall = spec.get("</tool_call>", -1)
    sh_id = spec.get("<|start_header_id|>", -1)
    eh_id = spec.get("<|end_header_id|>", -1)
    eot_id = spec.get("<|eot_id|>", -1)

    streams = [raw]
    closed = [-1]
    tables = [[{}, {}], [{}, {}]]
    seg_start = 0

    def reset_doc(new_start: int):
        nonlocal streams, closed, tables, seg_start
        streams = [raw]
        closed = [-1]
        tables = [[{}, {}], [{}, {}]]
        seg_start = new_start

    def add(seqno: int, j: int):
        s = streams[seqno]
        min_j = (seg_start + 1) if seqno == 0 else 1
        if j < min_j:
            return
        t1, t3 = tables[int(seqno != 0)]
        key = s[j - 1]
        q = t1.get(key)
        if q is None:
            q = t1[key] = collections.deque(maxlen=6)
        q.append((seqno, j))
        min_j3 = (seg_start + 3) if seqno == 0 else 3
        if j >= min_j3:
            key3 = (s[j - 3], s[j - 2], key)
            q3 = t3.get(key3)
            if q3 is None:
                q3 = t3[key3] = collections.deque(maxlen=32)
            q3.append((seqno, j))

    def render(lo: int, hi: int):
        lo = max(lo, seg_start)
        if hi <= lo or (hi - lo) > 16384:
            return
        text = tok_adapter.decode(raw[lo:hi])
        stripped = _GUTTER_RE.sub("", text)
        variants = [text, stripped] if stripped != text else [text]
        for s in variants:
            z = json.dumps(s, ensure_ascii=False)[1:-1]
            if z == text:
                continue
            src = tok_adapter.encode(z)
            if len(src) < 2:
                continue
            no = len(streams)
            streams.append(src)
            closed.append(hi)
            for j in range(1, len(src)):
                add(no, j)

    in_call = False
    lo_call = 0
    last_field = 0
    tail = b""
    span_start = None
    in_hdr = False
    hdr_bytes = b""
    in_user = False
    user_start = None

    qpos, cands, feats = [], [], []
    V_pb = len(pb)

    for i, tid in enumerate(raw):
        if i > seg_start:
            add(0, i)
        if eos_id >= 0 and tid == eos_id:
            reset_doc(i + 1)
            in_call = False
            span_start = None
            in_hdr = False
            in_user = False
            user_start = None
            continue

        if tid == sh_id:
            in_hdr = True
            hdr_bytes = b""
            in_call = False
        elif in_hdr:
            if tid == eh_id:
                in_hdr = False
                if b"user" in hdr_bytes:
                    in_user = True
                    user_start = i + 1
                else:
                    in_user = False
                    user_start = None
            elif 0 <= tid < V_pb:
                hdr_bytes = (hdr_bytes + pb[tid])[-24:]

        if tid == response or tid == think:
            span_start = i + 1
        elif tid == endresp or tid == endthink:
            render(seg_start if span_start is None else span_start, i)
            span_start = None
        elif tid == eot_id:
            if in_user and user_start is not None:
                render(user_start, i)
            in_user = False
            user_start = None
            in_call = False

        if tid == call:
            in_call = True
            lo_call = i
            last_field = 0
            tail = b""
        elif tid == endcall:
            in_call = False
        if not in_call:
            continue

        if 0 <= tid < V_pb:
            tail = (tail + pb[tid])[-48:]
        for f_idx, key in enumerate((b'"old_str":', b'"new_str":', b'"path":', b'"command":', b'"file_text":'), 1):
            if key in tail:
                last_field = f_idx

        best = {}
        can_tri = (i - seg_start) >= 2
        tri_key = (raw[i - 2], raw[i - 1], tid) if can_tri else None
        for role, (t1, t3) in enumerate(tables):
            seen = set()
            q_list = (t3.get(tri_key, ()) if can_tri else (), t1.get(tid, ()))
            for q in q_list:
                for no, j in reversed(q):
                    if (no, j) in seen:
                        continue
                    seen.add((no, j))
                    s = streams[no]
                    n = 1
                    max_i_back = (i - seg_start) + 1
                    max_j_back = (j - seg_start) if no == 0 else j
                    limit = min(120, max_i_back, max_j_back)
                    while n < limit and s[j - 1 - n] == raw[i - n]:
                        n += 1
                    age = i - (closed[no] if no else j)
                    nxt = s[j]
                    score = math.log1p(n) - 0.025 * math.log1p(max(0, age))
                    ent = best.get(nxt)
                    if ent is None:
                        ent = best[nxt] = [(-9.0, 0, 0), (-9.0, 0, 0), 0, 0]
                    ent[2 + role] += 1
                    if score > ent[role][0]:
                        ent[role] = (score, n, max(0, age))
        if not best:
            continue
        ordered = sorted(best, key=lambda x: max(best[x][0][0], best[x][1][0]), reverse=True)[:RC_K]
        ii = [0] * RC_K
        ff = np.zeros((RC_K, RC_NF), dtype=np.float32)
        for k, t_cand in enumerate(ordered):
            r, e, rc, ec = best[t_cand]
            ii[k] = t_cand
            ff[k] = [
                1.0,
                math.log1p(r[1]),
                math.log1p(e[1]),
                math.log1p(rc),
                math.log1p(ec),
                math.log1p(r[2]) / 10.0,
                math.log1p(e[2]) / 10.0,
                math.log1p(len(best)) / 3.0,
                min(1.0, math.log1p(max(0, i - lo_call)) / 6.0),
                float(last_field == 1),
                float(last_field == 2),
                float(last_field == 3),
                float(last_field == 4),
                float(last_field == 5),
            ]
        qpos.append(i)
        cands.append(ii)
        feats.append(ff)

    if not qpos:
        return (
            np.empty((0,), dtype=np.int64),
            np.empty((0, RC_K), dtype=np.int64),
            np.empty((0, RC_K, RC_NF), dtype=np.float32),
        )
    return (
        np.asarray(qpos, dtype=np.int64),
        np.asarray(cands, dtype=np.int64).reshape(-1, RC_K),
        np.asarray(feats, dtype=np.float32).reshape(-1, RC_K, RC_NF),
    )


class RenderCopyBonus(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(RC_NF + 2, 32), nn.SiLU(), nn.Linear(32, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, -4.0)

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        b = self.net(f).squeeze(-1) + 1.5 * torch.maximum(f[:, :, 1], f[:, :, 2])
        return b.clamp(-20.0, 12.0).masked_fill(f[:, :, 0] == 0, -80.0)


def enrich_rc(logits: torch.Tensor, c: torch.Tensor, f: torch.Tensor):
    lse = torch.logsumexp(logits, dim=-1, keepdim=True)
    lp = logits.gather(1, c) - lse
    peak_gap = ((logits.max(1, keepdim=True).values - lse) / 3.0)[:, None, :].expand(-1, RC_K, -1)
    ff = torch.cat([f, (lp.clamp(min=-24.0) / 6.0)[:, :, None], peak_gap], dim=2)
    return ff, lse, lp


def apply_rendercopy_bonus(ids_list, tok_adapter: _TokAdapter, logits_2d: torch.Tensor, net: RenderCopyBonus, eos_id: int = -1):
    """Zero-loop-sync GPU batched bonus application preserving exact normalization (`logsumexp == 0`)."""
    pos, cc, ff = rendercopy_candidates(ids_list, tok_adapter, eos_id=eos_id)
    if len(pos) == 0:
        return logits_2d
    dev = logits_2d.device
    z_all = torch.from_numpy(pos).to(device=dev, dtype=torch.long)
    c_all = torch.from_numpy(cc).to(device=dev, dtype=torch.long)
    f_all = torch.from_numpy(ff).to(device=dev, dtype=torch.float32)

    for n in range(0, len(pos), 512):
        sl = slice(n, n + 512)
        z = z_all[sl]
        c = c_all[sl]
        f = f_all[sl]
        rows = logits_2d.index_select(0, z)
        f_en, lse, lp = enrich_rc(rows, c, f)
        b = net(f_en)
        # Re-normalize row log-probs exactly: p'(v) = (p(v) + 1[v in c]*exp(b)) / (1 + sum_k exp(b_k))
        log_denom = torch.log1p(torch.exp(b).sum(dim=-1, keepdim=True))
        upd_rows = (rows - lse) - log_denom
        lp_upd = torch.where(f[:, :, 0] != 0, torch.logaddexp(lp, b) - log_denom, upd_rows.gather(1, c))
        upd_rows = upd_rows.scatter(1, c, lp_upd)
        logits_2d.index_copy_(0, z, upd_rows)
    return logits_2d


def _greedy_assign_docs(docs, rank: int, world: int):
    if world <= 1:
        return list(range(len(docs)))
    import heapq
    heap = [(0, r) for r in range(world)]
    heapq.heapify(heap)
    buckets = [[] for _ in range(world)]
    for i in sorted(range(len(docs)), key=lambda k: -len(docs[k])):
        w, r = heapq.heappop(heap)
        buckets[r].append(i)
        heapq.heappush(heap, (w + max(1, len(docs[i])), r))
    return buckets[rank]


def fit_rendercopy_bonus(
    runner,
    holdout_texts,
    seq_len: int,
    device,
    rank: int,
    world: int,
    use_ddp: bool,
    smoke_mode: bool = False,
):
    """Fits `RenderCopyBonus` on top of `(trunk + PostAttnTTT + SessionPointer)` and validates on unseen holdout docs."""
    import time
    from nanotb.score import assistant_spans, tool_call_spans, tool_args_spans, model_output_mask, span_bytes

    t0_rc = time.perf_counter()
    sub_docs = holdout_texts[: (6 if smoke_mode else min(32, len(holdout_texts)))]
    my_docs = _greedy_assign_docs(sub_docs, rank, world)
    tok_adapter = runner._rc_tok_adapter
    eos_id = runner.eos_id
    samples = [[], []]
    totals = np.zeros((2, 2), dtype=np.float64)

    with torch.no_grad():
        for d in my_docs:
            if not smoke_mode and (time.perf_counter() - t0_rc) > 40.0:
                break
            txt = sub_docs[d]
            ids = runner.tokenize(txt)
            if len(ids) < 2:
                continue
            spans = tool_args_spans(txt, tool_call_spans(txt, assistant_spans(txt)))
            offs = np.asarray(runner.token_offsets(txt))
            mask = model_output_mask(txt, offs, spans)
            part = int(d % 4 == 0)  # 75% fit / 25% held-out validation across unseen singleton-repo sessions
            prev = 0
            stride = max(1, seq_len // 2)
            max_hi = min(len(ids), seq_len + stride)
            if max_hi < len(ids):
                char_cap = int(offs[max_hi - 1, 1])
                capped_spans = [(a, min(b, char_cap)) for (a, b) in spans if a < char_cap]
                totals[part, 1] += span_bytes(txt, capped_spans)
            else:
                totals[part, 1] += span_bytes(txt, spans)
            for lo in range(0, max_hi, stride):
                hi = min(lo + seq_len, max_hi)
                y = ids[lo:hi]
                idx = np.nonzero(mask[lo + 1 : hi])[0]
                idx = idx[idx + lo + 1 >= prev]
                prev = hi
                if len(idx):
                    y_t = torch.as_tensor(y, dtype=torch.long, device=device)
                    logits = runner.logits(y_t[None])[0]
                    p, c, f = rendercopy_candidates(y, tok_adapter, eos_id=eos_id)
                    sel = np.isin(p, idx)
                    p, c, f = p[sel], c[sel], f[sel]
                    for i in range(0, len(idx), 256):
                        z = torch.as_tensor(idx[i : i + 256], dtype=torch.long, device=device)
                        lg = logits.index_select(0, z)
                        totals[part, 0] += F.cross_entropy(lg, y_t[z + 1], reduction="sum").item()
                    for i in range(0, len(p), 512):
                        z = torch.as_tensor(p[i : i + 512], dtype=torch.long, device=device)
                        ck = torch.as_tensor(c[i : i + 512], dtype=torch.long, device=device)
                        fk = torch.as_tensor(f[i : i + 512], dtype=torch.float32, device=device)
                        lg = logits.index_select(0, z)
                        g, lse, _ = enrich_rc(lg, ck, fk)
                        tgt = y_t[z + 1, None]
                        ll = lg.gather(1, tgt) - lse
                        hit = (ck == tgt) & (fk[:, :, 0] != 0)
                        samples[part].append((g.cpu(), ll.cpu(), hit.cpu()))
                    del logits
                if hi == max_hi:
                    break

    def _flatten(rows):
        if not rows:
            return None
        return tuple(torch.cat(v, dim=0) for v in zip(*rows))

    local = (_flatten(samples[0]), _flatten(samples[1]), totals)
    if use_ddp and dist.is_initialized():
        allparts = [None] * world
        dist.all_gather_object(allparts, local)
    else:
        allparts = [local]

    rc_state = None
    info = {"enabled": False}
    if rank == 0:
        train_d = _flatten([s[0] for s in allparts if s[0] is not None])
        val_d = _flatten([s[1] for s in allparts if s[1] is not None])
        raw_tot = np.sum([s[2] for s in allparts], axis=0)
        if train_d is not None and val_d is not None and len(train_d[0]) >= 8 and len(val_d[0]) >= 4:
            data = tuple(v.to(device) for v in train_d)
            valid = tuple(v.to(device) for v in val_d)
            net = RenderCopyBonus().to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=0.007)

            def _cost(features, ll, hit):
                b = net(features)
                return torch.log1p(torch.exp(b).sum(1)) - torch.log1p((torch.exp((b - ll).clamp(max=50.0)) * hit).sum(1))

            n_it = 40 if smoke_mode else 400
            bs = min(512, len(data[0]))
            with torch.enable_grad():
                for _ in range(n_it):
                    ind = torch.randint(len(data[0]), (bs,), device=device)
                    loss = _cost(*(v[ind] for v in data)).mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
            with torch.no_grad():
                gain_nats = -sum(
                    _cost(*(v[i : i + 1024] for v in valid)).sum().item()
                    for i in range(0, len(valid[0]), 1024)
                )
            val_gain_bpb = gain_nats / max(1.0, raw_tot[1, 1]) / math.log(2.0)
            base_val_bpb = raw_tot[1, 0] / max(1.0, raw_tot[1, 1]) / math.log(2.0)
            min_rc_gain = 0.0 if smoke_mode else 0.0008
            enabled = (val_gain_bpb >= min_rc_gain)
            info = {
                "enabled": bool(enabled),
                "val_baseline_bpb": round(float(base_val_bpb), 6),
                "val_gain_bpb": round(float(val_gain_bpb), 6),
                "fit_positions": int(len(data[0])),
                "val_positions": int(len(valid[0])),
            }
            print(f"[rendercopy] {info}", flush=True)
            if enabled:
                rc_state = {k: v.detach().cpu().tolist() for k, v in net.state_dict().items()}

    if use_ddp and dist.is_initialized():
        obj = [rc_state, info]
        dist.broadcast_object_list(obj, src=0)
        rc_state, info = obj
    return rc_state, info
