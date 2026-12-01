"""Strictly causal multi-view semantic + hashed n-gram + key-role SessionPointer-v2 with cached unseen-doc fitting."""
import math
import os
import time
import numpy as np
import torch
from torch import nn
import torch.distributed as dist
import torch.nn.functional as F


def build_pointer_tables(tok, canon_lut):
    """Build canonical key lookup + 4-view emission table (raw, json-escaped, leading-space-flipped, json-unescaped)."""
    V = int(tok.vocab_size)
    raw = torch.arange(V, dtype=torch.long)
    esc = raw.clone()
    flip = raw.clone()
    unesc = raw.clone()
    keys = torch.as_tensor(canon_lut, dtype=torch.long).clone()
    mr = getattr(tok, "mergeable_ranks", None)
    pb = getattr(tok, "pb", None)
    if mr is not None and pb is not None:
        for b, i in mr.items():
            ii = int(i)
            if ii < 0 or ii >= V:
                continue
            src = pb[int(keys[ii])]
            e = (
                src.replace(b"\\", b"\\\\")
                .replace(b'"', b'\\"')
                .replace(b"\n", b"\\n")
                .replace(b"\r", b"\\r")
                .replace(b"\t", b"\\t")
            )
            esc[ii] = int(mr.get(e, ii))
            fb = b[1:] if b.startswith(b" ") else (b" " + b)
            flip[ii] = int(mr.get(fb, ii))
            u = (
                b.replace(b"\\n", b"\n")
                .replace(b"\\r", b"\r")
                .replace(b"\\t", b"\t")
                .replace(b'\\"', b'"')
                .replace(b"\\\\", b"\\")
            )
            unesc[ii] = int(mr.get(u, ii))
            st = src.strip()
            if st:
                keys[ii] = int(mr.get(st.lower(), int(keys[ii])))
    return keys, torch.stack((raw, esc, flip, unesc), dim=0)


def scan_pointer_roles(ids_list, role_tbl: dict, device):
    """Single-pass strictly causal byte-accurate scanner (`0` lookahead).
    Returns:
      - `pos_call` (`LongTensor [M]`): indices currently inside `<tool_call> ... (</tool_call> | <|eot_id|>)`.
      - `key_roles` (`FloatTensor [N, 3]`): causal one-hot indicators `[is_tool_or_user, is_in_call, is_in_think]`
        at each position `i`, depending ONLY on `ids_list[:i+1]`.
    """
    n = len(ids_list)
    if n == 0 or role_tbl is None:
        return (
            torch.empty((0,), dtype=torch.long, device=device),
            torch.zeros((n, 3), dtype=torch.float32, device=device),
        )
    pb = role_tbl["pb"]
    has_lt_gt = role_tbl["has_lt_gt"]
    eh_id = int(role_tbl.get("eh_id", -1))
    eot_id = int(role_tbl.get("eot_id", -1))
    bos_id = int(role_tbl.get("bos_id", -1))
    eos_id = int(role_tbl.get("eos_id", -1))
    V = len(pb)

    role = 0   # 0=unk, 1=asst, 2=user, 3=sys, 4=tool
    sub = 0    # 0=none, 1=think, 2=tool_call, 3=tool_resp
    in_hdr = False
    tag_win = 0
    tail = b""
    call_idx = []
    kr_np = np.zeros((n, 3), dtype=np.float32)

    for i in range(n):
        tid = int(ids_list[i])
        if tid < 0 or tid >= V or tid == eos_id or tid == bos_id:
            role = 0
            sub = 0
            in_hdr = False
            tag_win = 0
            tail = b""
            continue
        if has_lt_gt[tid] or in_hdr:
            tag_win = 10 if has_lt_gt[tid] else max(tag_win, 4)
        if tag_win > 0:
            b_tok = pb[tid]
            tail = (tail + b_tok)[-64:]
            tag_win -= 1
            if tail.endswith(b"<|start_header_id|>"):
                in_hdr = True
            elif tid == eot_id or tail.endswith(b"<|im_end|>"):
                role = 0
                sub = 0
                in_hdr = False
            elif tid == eh_id:
                in_hdr = False
                if tail.endswith(b"assistant<|end_header_id|>"):
                    role = 1
                    sub = 0
                elif tail.endswith(b"user<|end_header_id|>"):
                    role = 2
                    sub = 0
                elif tail.endswith(b"system<|end_header_id|>"):
                    role = 3
                    sub = 0
                else:
                    role = 4
                    sub = 0
            elif not in_hdr:
                recent = tail[-(len(b_tok) + 16):]
                if b"<|im_start|>system" in recent:
                    role = 3
                    sub = 0
                elif b"<|im_start|>assistant" in recent:
                    role = 1
                    sub = 0
                elif b"<|im_start|>user" in recent:
                    role = 2
                    sub = 0
                elif b"<|im_start|>tool" in recent:
                    role = 4
                    sub = 0
                elif b"<think>" in recent:
                    sub = 1
                elif sub == 1 and b"</think>" in recent:
                    sub = 0
                elif b"<tool_call>" in recent:
                    sub = 2
                elif sub == 2 and b"</tool_call>" in recent:
                    sub = 0
                elif b"<tool_response>" in recent:
                    sub = 3
                elif sub == 3 and b"</tool_response>" in recent:
                    sub = 0

        if sub == 2:
            call_idx.append(i)
            kr_np[i, 1] = 1.0
        elif sub == 1:
            kr_np[i, 2] = 1.0
        elif sub == 3 or role == 4 or role == 2:
            kr_np[i, 0] = 1.0

    pos_t = torch.tensor(call_idx, dtype=torch.long, device=device) if call_idx else torch.empty((0,), dtype=torch.long, device=device)
    return pos_t, torch.from_numpy(kr_np).to(device=device)


def call_positions(ids_list, role_tbl: dict, device) -> torch.Tensor:
    pos_t, _ = scan_pointer_roles(ids_list, role_tbl, device)
    return pos_t


class SessionPointer(nn.Module):
    """Causal multi-view + key-role attention copy head over all earlier session positions, gated against LM log-probs."""

    NGRAMS = (1, 2, 3, 4, 6, 10)
    N_VIEWS = 4  # raw, json-escaped, space-flipped, json-unescaped

    def __init__(self, d: int, canon: torch.Tensor, emissions: torch.Tensor, dk: int = 96):
        super().__init__()
        self.d = int(d)
        self.dk = int(dk)
        self.register_buffer("canon", canon.to(torch.long))
        self.register_buffer("emissions", emissions.to(torch.long))
        self.key = nn.Linear(self.d, self.dk, bias=False)
        self.valkey = nn.Linear(self.d, self.dk, bias=False)
        self.query = nn.Linear(self.d, self.dk, bias=False)
        # 15 controls: [0..5] 6 n-grams, [6] recency, [7..9] 3 key-role biases, [10] sem scale, [11..14] 4 LM-emit weights
        self.controls = nn.Sequential(nn.Linear(self.d, 64), nn.SiLU(), nn.Linear(64, 15))
        # mix inputs: 64 (silu(u)) + 2 (lm_top, lm_ent) + 4 (peak-lse per view) + 2 (raw peak*0.1, raw w*lm_emit) = 72
        self.mix = nn.Sequential(nn.Linear(64 + 4 + self.N_VIEWS, 32), nn.SiLU(), nn.Linear(32, 1 + self.N_VIEWS))
        nn.init.zeros_(self.controls[-1].weight)
        self.controls[-1].bias.data.copy_(
            torch.tensor([2.0, 1.5, 1.0, 1.0, 1.0, 1.0, 0.2, 0.15, 0.05, -0.05, 0.0, 0.0, 0.0, 0.0, 0.0])
        )
        nn.init.zeros_(self.mix[-1].weight)
        self.mix[-1].bias.data.copy_(torch.tensor([2.0, 0.0, -1.0, -2.0, -2.0]))

    def prepare(self, ids: torch.Tensor, h: torch.Tensor, key_roles=None):
        hf = h.float()
        N = int(ids.numel())
        if N > 1:
            z = self.valkey(hf) + F.pad(self.key(hf[:-1]), (0, 0, 1, 0))
        else:
            z = self.valkey(hf)
        c = self.canon[ids]
        hashes = []
        for n in self.NGRAMS:
            u = c + 1
            for lag in range(1, n):
                if lag < N:
                    u = u * 1000003 + F.pad(c[:-lag], (lag, 0))[:N] + 1
                else:
                    u = u * 1000003
            hashes.append(u)
        if key_roles is None:
            key_roles = torch.zeros((N, 3), dtype=torch.float32, device=ids.device)
        return F.normalize(z, dim=-1), hashes, self.emissions[:, ids], key_roles

    def forward(self, ids, h, pos, lm, state, target=None):
        keys_all, hashes_all, emissions_all, roles_all = state
        if pos.numel() == 0:
            if target is None:
                return lm
            z0 = lm.new_zeros((0,), dtype=torch.float32)
            return z0, z0
        # Physical prefix slice up to max(pos)+1 guarantees structural strict causality & 2x speedup
        k_lim = int(pos.max().item()) + 1
        keys = keys_all[:k_lim]
        emissions = emissions_all[:, :k_lim]
        roles = roles_all[:k_lim]

        hq = h[pos].float()
        u = self.controls[0](hq)
        f = self.controls[-1](F.silu(u))
        qp = F.normalize(self.query(hq), dim=-1)
        s = (qp @ keys.T) * (12.0 + 8.0 * f[:, 10:11].tanh())
        j = torch.arange(k_lim, device=ids.device)
        lag = pos[:, None] - j[None, :]
        for i, (n, hx_full) in enumerate(zip(self.NGRAMS, hashes_all)):
            hx_k = hx_full[:k_lim]
            hx_prev = F.pad(hx_k[:-1], (1, 0)) if k_lim > 1 else torch.zeros_like(hx_k)
            same = (hx_full[pos, None] == hx_prev[None, :]) & (j >= n) & (pos[:, None] >= (n - 1))
            s = s + f[:, i:i + 1] * same
        # Causal key-role bias: [Q, 3] @ [3, k_lim]
        s = s + (f[:, 7:10] @ roles.T)
        s = s - F.softplus(f[:, 6:7]) * 0.4 * torch.log1p(lag.clamp_min(0).float())

        lm_lp = F.log_softmax(lm.float(), dim=-1)
        lm_top = lm_lp.amax(1, keepdim=True)
        lm_ent = -(lm_lp.exp() * lm_lp).sum(1, keepdim=True)
        features = [F.silu(u), lm_top, lm_ent]
        experts = []
        for i in range(self.N_VIEWS):
            emit = emissions[i]
            lm_emit = lm_lp[:, emit]
            sim = s + torch.sigmoid(f[:, 11 + i:12 + i]) * lm_emit
            sim = sim.masked_fill(lag < 0, -1e5)
            w = sim.softmax(-1)
            peak = sim.amax(1, keepdim=True)
            features.append(peak - sim.logsumexp(1, keepdim=True))
            if i == 0:
                features.append(peak * 0.1)
                features.append((w * lm_emit).sum(1, keepdim=True))
            if target is None:
                votes = torch.zeros_like(lm_lp).scatter_add_(1, emit.expand(len(pos), -1), w)
            else:
                votes = (w * (target[:, None] == emit)).sum(1)
            experts.append(votes)
        gates = self.mix(torch.cat(features, dim=1)).softmax(dim=1)
        if target is None:
            c_prob = sum(gates[:, i + 1:i + 2] * p for i, p in enumerate(experts))
            return torch.logaddexp(
                lm_lp + gates[:, :1].clamp_min(1e-15).log(),
                c_prob.clamp_min(1e-38).log(),
            )
        base = lm_lp.gather(1, target[:, None])[:, 0]
        p = gates[:, 0] * base.exp() + sum(gates[:, i + 1] * v for i, v in enumerate(experts))
        return -p.clamp_min(1e-36).log(), -base

    @torch.no_grad()
    def apply_causal(
        self,
        ids: torch.Tensor,
        h: torch.Tensor,
        logits: torch.Tensor,
        role_tbl: dict,
        ids_list=None,
        q_chunk: int = 512,
    ) -> torch.Tensor:
        """In-place strictly causal update of logits[pos] for positions inside <tool_call>."""
        if ids_list is None:
            ids_list = ids.detach().cpu().tolist()
        pos_all, key_roles = scan_pointer_roles(ids_list, role_tbl, ids.device)
        if pos_all.numel() == 0:
            return logits
        state = self.prepare(ids, h, key_roles=key_roles)
        qc = max(32, int(q_chunk))
        for a in range(0, int(pos_all.numel()), qc):
            p_sl = pos_all[a:a + qc]
            logits[p_sl] = self.forward(ids, h, p_sl, logits[p_sl], state, target=None).to(logits.dtype)
        return logits


def fit_session_pointer(
    model,
    ctok,
    canon_lut,
    toks,
    cats,
    offs,
    ptr_docs,
    cal_docs,
    rank: int,
    world: int,
    seed: int,
    out_dir: str,
    trunk_tta_cfg=None,
    dyn_cfg=None,
    head_fisher=None,
    bij_lut=None,
    role_tbl=None,
    n_steps: int = 256,
    q_batch: int = 192,
    lr: float = 2.0e-3,
    bos_align: bool = False,
    model_b=None,
    trunk_tta_b=None,
    dyn_b=None,
    head_fisher_b=None,
    ens_cfg=None,
):
    """Fit SessionPointer-v2 on cached 100%-unseen held-train docs (single-model or 2-model ensemble)."""
    import model as M

    t0 = time.perf_counter()
    device = model.embed.weight.device
    is_ens = model_b is not None
    dim = int(model.c["hidden"]) + (int(model_b.c["hidden"]) if is_ens else 0)
    T = int(model.c["seq_len"])
    eos_id = int(model.c.get("eos_id", M.EOS_ID))
    bos_id = int(model.c.get("bos_id", M.BOS_ID))
    cfg_eot = int(model.c.get("eot_id", -1))
    eot_id = cfg_eot if cfg_eot >= 0 else (int(role_tbl.get("eot_id", -1)) if role_tbl else -1)

    keys_tbl, emit_tbl = build_pointer_tables(ctok, canon_lut)
    head = SessionPointer(dim, keys_tbl, emit_tbl).to(device)
    if world > 1:
        for p in head.parameters():
            dist.broadcast(p.data, src=0)

    rope = M.rope_tables(T, int(model.c["rope_dim"]), float(model.c["rope_theta"]), device)
    rope_b = M.rope_tables(T, int(model_b.c["rope_dim"]), float(model_b.c["rope_theta"]), device) if is_ens else None
    use_tta = bool(trunk_tta_cfg and trunk_tta_cfg.get("enabled", False))
    tta_updates_head = use_tta and (float(trunk_tta_cfg.get("lr_head", 0.0)) > 0.0)
    eta_sum_d = (
        float(dyn_cfg.get("eta_ultra", 0.0))
        + float(dyn_cfg.get("eta_fast", 0.0))
        + float(dyn_cfg.get("eta_slow", 0.0))
        + float(dyn_cfg.get("lr_head", 0.0))
    ) if dyn_cfg else 0.0
    use_dyn = (not tta_updates_head) and bool(dyn_cfg and dyn_cfg.get("enabled", False)) and (eta_sum_d > 0.0)
    dyn_chunk = int(dyn_cfg.get("chunk", 128)) if dyn_cfg else 128
    W_head = model.lm_head.weight.detach()
    Wh0_f32 = W_head.float() if use_dyn else None
    tta_a_eff = trunk_tta_cfg if trunk_tta_cfg else {"enabled": False}
    dyn_a_eff = dyn_cfg if dyn_cfg else {"enabled": False, "lr_head": 0.0}
    tta_b_eff = trunk_tta_b if trunk_tta_b else {"enabled": False}
    dyn_b_eff = dyn_b if dyn_b else {"enabled": False, "lr_head": 0.0}
    ens_cfg_eff = ens_cfg if ens_cfg else {"enabled": True, "w_a": 0.5, "beta_geo": 0.0, "temp": 1.0}

    def _extract_doc(doc_idx, rng_local):
        lo, hi = int(offs[doc_idx, 0]), int(offs[doc_idx, 1])
        if hi - lo < 4:
            return None
        L_eff = T - (1 if bos_align else 0)
        if hi - lo > L_eff:
            c_doc = np.asarray(cats[lo:hi])
            arg_pos = np.flatnonzero((c_doc == 6) | (c_doc == 7))
            if len(arg_pos) > 0:
                anchor = int(arg_pos[int(rng_local.integers(len(arg_pos)))])
                w_lo = max(0, min(hi - lo - L_eff, anchor - int(rng_local.integers(L_eff // 4, (3 * L_eff) // 4))))
            else:
                w_lo = int(rng_local.integers(0, hi - lo - L_eff + 1))
            lo_w, hi_w = lo + w_lo, lo + w_lo + L_eff
        else:
            lo_w, hi_w = lo, hi
        raw_ids = np.asarray(toks[lo_w:hi_w], dtype=np.int64)
        raw_cats = np.asarray(cats[lo_w:hi_w], dtype=np.uint8)
        if bos_align and (lo_w > lo or (len(raw_ids) > 0 and int(raw_ids[0]) != bos_id)):
            ids_np = np.concatenate([[bos_id], raw_ids])
            cats_np = np.concatenate([[0], raw_cats])
        else:
            ids_np = raw_ids
            cats_np = raw_cats
        qi = np.flatnonzero((cats_np[1:] == 6) | (cats_np[1:] == 7))
        if len(qi) < 8:
            qi = np.arange(max(1, len(ids_np) - 1), dtype=np.int64)
        ids_list = ids_np.tolist()
        ids_t = torch.from_numpy(ids_np).to(device)
        cpos_t, kr_t = scan_pointer_roles(ids_list, role_tbl, device)
        qi_t = torch.from_numpy(qi).to(device=device, dtype=torch.long)
        if is_ens:
            ids_2d = ids_t.unsqueeze(0)
            lp_a, h_a = M.run_member_causal(
                model, rope[0], rope[1], ids_2d, ids_list,
                role_tbl, bij_lut, eos_id, eot_id, tta_a_eff, dyn_a_eff, head_fisher, need_h=True,
            )
            lp_b, h_b = M.run_member_causal(
                model_b, rope_b[0], rope_b[1], ids_2d, ids_list,
                role_tbl, bij_lut, eos_id, eot_id, tta_b_eff, dyn_b_eff, head_fisher_b, need_h=True,
            )
            logits_d = M.blend_ensemble_logprobs(lp_a, lp_b, ens_cfg_eff)
            del lp_a, lp_b
            h_d = M.concat_norm_hidden(h_a, h_b)
            del h_a, h_b
            lm_q = logits_d.index_select(0, qi_t).to(torch.bfloat16).detach()
            del logits_d
            return (ids_t, h_d.to(torch.bfloat16).detach(), qi_t, lm_q, True, cpos_t, kr_t)
        _tta_first = M.tta_first_boundary(trunk_tta_cfg) if use_tta else 4096
        _is_last_swiglu = use_tta and (str(trunk_tta_cfg.get("scope", "")) == "last_swiglu")
        logits_d = None
        if use_tta and (_is_last_swiglu or len(ids_np) > _tta_first) and role_tbl is not None:
            w_np, reset_np = M.compute_causal_role_and_reset(
                ids_list, role_tbl,
                w_think_ident=float(trunk_tta_cfg.get("w_think_ident", 0.15)),
                w_tool_ident=float(trunk_tta_cfg.get("w_tool_ident", 0.90)),
                w_tool_other=float(trunk_tta_cfg.get("w_tool_other", 0.65)),
            )
            logits_d, h_d = M.dyn_trunk_logits(
                model, ids_t.unsqueeze(0), rope[0], rope[1],
                w_np, reset_np, trunk_tta_cfg, eos_id, eot_id, return_hidden=True,
            )
        else:
            with torch.no_grad():
                ids_2d = ids_t.unsqueeze(0)
                cu, _, pos, dk = M.doc_boundaries_and_pos(ids_2d, eos_id=eos_id)
                lp = torch.log1p(pos.to(torch.float32) * (1.0 / 16.0))
                sl = (~dk) | (ids_t == eot_id) if eot_id >= 0 else (~dk)
                h_d = model.hidden(ids_t, rope[0].index_select(0, pos), rope[1].index_select(0, pos), dk, cu, max(1, len(ids_np)), log_pos=lp, sink_local=sl).detach()
        if use_dyn and len(ids_np) > dyn_chunk and role_tbl is not None:
            with torch.no_grad():
                w_np_d, reset_np_d = M.compute_causal_role_and_reset(
                    ids_list, role_tbl, w_think_ident=float(dyn_cfg.get("w_think_ident", 0.12))
                )
                w_tgt_d = torch.from_numpy(w_np_d).to(device=device, dtype=torch.float32)
                logits_d = M.dyn_logits_from_h_static(
                    Wh0_f32, h_d, ids_t, w_tgt_d, w_np_d, reset_np_d, head_fisher, dyn_cfg,
                    bij_lut=bij_lut,
                )
        if logits_d is not None:
            lm_q = logits_d.index_select(0, qi_t).to(torch.bfloat16).detach()
            del logits_d
            return (ids_t, h_d.to(torch.bfloat16).detach(), qi_t, lm_q, True, cpos_t, kr_t)
        return (ids_t, h_d.to(torch.bfloat16).detach(), qi_t, None, False, cpos_t, kr_t)

    rng = np.random.default_rng((int(seed), 4321, int(rank)))
    sorted_ptr = sorted([int(d) for d in list(ptr_docs)], key=lambda d: min(T, int(offs[d, 1] - offs[d, 0])), reverse=True)
    my_ptr_docs = sorted_ptr[rank::world]
    if not my_ptr_docs and len(sorted_ptr) > 0:
        my_ptr_docs = [sorted_ptr[rank % len(sorted_ptr)]]

    cache = []
    for d in my_ptr_docs:
        item = _extract_doc(d, rng)
        if item is not None:
            cache.append(item)
    if not cache:
        item = _extract_doc(0, rng)
        if item is not None:
            cache.append(item)

    optim = torch.optim.AdamW(head.parameters(), lr=float(lr), weight_decay=0.005, fused=(device.type == "cuda"))
    head.train()
    n_steps = max(16, int(n_steps))
    for step in range(n_steps):
        frac = float(step) / float(max(1, n_steps - 1))
        cur_lr = float(lr) * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        optim.param_groups[0]["lr"] = cur_lr

        ids_t, h_bf16, qi_t, lm_q_bf16, has_lm_q, _, kr_t = cache[step % len(cache)]
        nq = int(qi_t.numel())
        qb = min(int(q_batch), max(16, nq))
        sel = torch.randint(0, nq, (qb,), device=device)
        ix = qi_t.index_select(0, sel)
        tgt = ids_t.index_select(0, ix + 1)
        if has_lm_q:
            lm = lm_q_bf16.index_select(0, sel).float()
        else:
            lm = M._fp32_lm_head(h_bf16.index_select(0, ix), W_head)

        state = head.prepare(ids_t, h_bf16, key_roles=kr_t)
        nll, base = head(ids_t, h_bf16, ix, lm, state, target=tgt)
        loss = nll.mean()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        if world > 1:
            g_flat = torch.cat([p.grad.flatten() for p in head.parameters()])
            dist.all_reduce(g_flat, op=dist.ReduceOp.AVG)
            off = 0
            for p in head.parameters():
                ne = p.numel()
                p.grad.copy_(g_flat[off:off + ne].view_as(p))
                off += ne
        torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
        optim.step()
        if rank == 0 and (step % 64 == 0 or step == n_steps - 1):
            print(
                f"[pointer] step {step + 1}/{n_steps} nll={float(nll.detach().mean()):.4f} base={float(base.detach().mean()):.4f} lr={cur_lr:.5f}",
                flush=True,
            )

    del cache
    head.eval()

    pb_lens = getattr(ctok, "pb_lens", None)
    sorted_cal = sorted([int(d) for d in list(cal_docs)], key=lambda d: min(T, int(offs[d, 1] - offs[d, 0])), reverse=True)
    my_cal = sorted_cal[rank::world]
    stats = torch.zeros(4, dtype=torch.float64, device=device)
    with torch.no_grad():
        for d in my_cal:
            item = _extract_doc(d, np.random.default_rng((int(seed), 9999, int(d))))
            if item is None:
                continue
            ids_t, h_bf16, qi_t, lm_q_bf16, has_lm_q, cpos_t, kr_t = item
            if cpos_t.numel() == 0:
                continue
            in_call = torch.zeros(int(ids_t.numel()), dtype=torch.bool, device=device)
            in_call[cpos_t] = True
            keep_mask = in_call[qi_t]
            if not bool(keep_mask.any()):
                continue
            sel_idx = torch.nonzero(keep_mask, as_tuple=False).flatten()
            ix_all = qi_t.index_select(0, sel_idx)
            state = head.prepare(ids_t, h_bf16, key_roles=kr_t)
            for a in range(0, int(ix_all.numel()), 512):
                ix_c = ix_all[a:a + 512]
                sel_c = sel_idx[a:a + 512]
                tgt_c = ids_t.index_select(0, ix_c + 1)
                if has_lm_q:
                    lm_c = lm_q_bf16.index_select(0, sel_c).float()
                else:
                    lm_c = M._fp32_lm_head(h_bf16.index_select(0, ix_c), W_head)
                nll_c, base_c = head(ids_t, h_bf16, ix_c, lm_c, state, target=tgt_c)
                if pb_lens is not None:
                    b_cnt = float(pb_lens[tgt_c.cpu().numpy()].sum())
                else:
                    b_cnt = float(tgt_c.numel())
                stats[0] += nll_c.double().sum()
                stats[1] += base_c.double().sum()
                stats[2] += float(tgt_c.numel())
                stats[3] += b_cnt

    if world > 1:
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)

    inv_ln2 = 1.0 / math.log(2.0)
    n_bytes = max(1.0, float(stats[3].item()))
    bpb_ptr = float(stats[0].item()) * inv_ln2 / n_bytes
    bpb_base = float(stats[1].item()) * inv_ln2 / n_bytes
    delta = bpb_ptr - bpb_base
    enabled = bool(stats[2].item() > 0 and delta < -1e-4)
    dt_s = time.perf_counter() - t0
    if rank == 0:
        print(
            f"[pointer] cal_tool_args: base={bpb_base:.5f} ptr={bpb_ptr:.5f} delta={delta:+.5f} "
            f"enabled={enabled} ({dt_s:.1f}s)",
            flush=True,
        )
        if enabled:
            torch.save(head.state_dict(), os.path.join(out_dir, "pointer.pt"))

    cfg = {
        "enabled": enabled,
        "d_in": int(dim),
        "q_chunk": 512,
        "dk": 96,
        "n_views": 4,
        "cal_base_bpb": round(bpb_base, 6),
        "cal_ptr_bpb": round(bpb_ptr, 6),
        "cal_delta": round(delta, 6),
        "fit_s": round(dt_s, 2),
    }
    return (head if enabled else None), cfg
