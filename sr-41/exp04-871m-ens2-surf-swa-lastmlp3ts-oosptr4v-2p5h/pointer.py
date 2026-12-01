r"""Upgraded 4-View Semantic + Canonical N-Gram Hash + Bayes-LM SessionPointer.

Builds on `sr-46/canonical-pointer` & `sr-45/scaled-pointer-stack`:
  - 4 emission surfaces instead of 3:
      0: `raw`        (exact token reuse)
      1: `esc`        (RFC-8259 JSON escape: `\n -> \\n`, `" -> \"`, `\ -> \\`, `\t -> \\t`)
      2: `double_esc` (nested bash/python-in-JSON double escape: `\n -> \\\\n`, `" -> \\\"`, `\ -> \\\\`)
      3: `flip`       (leading space added or stripped)
  - Canonical keys strip leading/trailing whitespace, lowercase, and collapse `cat -n` gutters + escapes
    via `canon_lut`, aligning `SuperHomo_Aligned` code lines across raw file views and JSON tool arguments.
  - Fast BF16 semantic similarity + chunk-256 inference only at strictly causal `<tool_call>` positions.
"""
import os
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist

import model as M


def build_pointer_tables(tok, canon_lut):
    """Builds `(canon_keys [V], emissions [4, V])` for `(raw, esc, double_esc, flip)`."""
    V = int(tok.vocab_size)
    raw = torch.arange(V, dtype=torch.long)
    esc = raw.clone()
    desc = raw.clone()
    flip = raw.clone()
    keys = torch.as_tensor(canon_lut, dtype=torch.long).clone()
    mr = tok.mergeable_ranks

    for b, i in mr.items():
        if i >= V:
            continue
        k_id = int(keys[i].item())
        src = tok.pb[k_id] if 0 <= k_id < len(tok.pb) else b
        e1 = (
            src.replace(b"\\", b"\\\\")
            .replace(b'"', b'\\"')
            .replace(b"\n", b"\\n")
            .replace(b"\r", b"\\r")
            .replace(b"\t", b"\\t")
        )
        esc[i] = mr.get(e1, i)
        e2 = (
            e1.replace(b"\\", b"\\\\")
            .replace(b'"', b'\\"')
        )
        desc[i] = mr.get(e2, int(esc[i].item()))
        flip[i] = mr.get(b[1:] if b.startswith(b" ") else (b" " + b), i)
        st = src.strip()
        if st:
            keys[i] = mr.get(st.lower(), k_id)
    return keys, torch.stack((raw, esc, desc, flip), dim=0)


class SessionPointer4V(nn.Module):
    """4-view semantic + multi-order canonical hash (1..16-gram) + Bayes LM-reweighted probability-mixture pointer."""

    ORDERS = (1, 2, 3, 4, 6, 10, 16)
    N_VIEWS = 4

    def __init__(self, d: int, canon: torch.Tensor, emissions: torch.Tensor):
        super().__init__()
        self.register_buffer("canon", canon.long())
        self.register_buffer("emissions", emissions.long())
        self.key = nn.Linear(d, 64, bias=False)
        self.valkey = nn.Linear(d, 64, bias=False)
        self.query = nn.Linear(d, 64, bias=False)
        # 7 hash weights + 1 lag decay + 2 extra + 1 temp + 4 bayes lm weights = 15
        self.controls = nn.Sequential(nn.Linear(d, 64), nn.SiLU(), nn.Linear(64, 15))
        # features: u(64) + lm_top(1) + lm_ent(1) + 4 peak_sharpness + peak_score(1) + exp_lm_ll(1) = 72
        self.mix = nn.Sequential(nn.Linear(64 + 8, 32), nn.SiLU(), nn.Linear(32, 1 + self.N_VIEWS))
        nn.init.zeros_(self.controls[-1].weight)
        self.controls[-1].bias.data.copy_(
            torch.tensor([2.0, 1.5, 1.0, 1.0, 1.0, 1.0, 1.0, 0.2, 0.1, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0])
        )
        nn.init.zeros_(self.mix[-1].weight)
        self.mix[-1].bias.data.copy_(torch.tensor([2.0, 0.0, -1.0, -1.8, -2.0]))

    def prepare(self, ids: torch.Tensor, h: torch.Tensor):
        hf = h.float()
        z = self.valkey(hf) + F.pad(self.key(hf)[:-1], (0, 0, 1, 0))
        c = self.canon[ids]
        T = int(ids.shape[0])
        hashes = []
        for n in self.ORDERS:
            u = c + 1
            for lag in range(1, n):
                if lag < T:
                    u = u * 1000003 + F.pad(c[:-lag], (lag, 0)) + 1
                else:
                    u = u * 1000003
            hashes.append(u)
        return F.normalize(z, dim=-1).to(h.dtype), hashes, self.emissions[:, ids]

    def forward(self, ids: torch.Tensor, h: torch.Tensor, pos: torch.Tensor, lm: torch.Tensor, state, target=None):
        keys, hashes, emissions = state
        T = int(ids.shape[0])
        Q = int(pos.shape[0])
        hq = h[pos].float()
        u = self.controls[0](hq)
        f = self.controls[-1](F.silu(u))
        qp = F.normalize(self.query(hq), dim=-1)
        # Fast matmul in keys.dtype (BF16 on GPU, FP32 on CPU), upcast to FP32
        s = (qp.to(keys.dtype) @ keys.T).float() * (12.0 + 8.0 * f[:, 10:11].tanh())

        j = torch.arange(T, device=ids.device)
        lag = pos[:, None] - j[None, :]
        for i, (n, hx) in enumerate(zip(self.ORDERS, hashes)):
            hx_prev = F.pad(hx[:-1], (1, 0))
            same = (hx[pos, None] == hx_prev[None, :]) & (j[None, :] >= n) & (pos[:, None] >= n - 1)
            s = s + f[:, i : i + 1] * same

        s = s - F.softplus(f[:, 7:8]) * 0.4 * torch.log1p(lag.clamp_min(0).float())
        lm_lp = F.log_softmax(lm.float(), dim=-1)
        lm_top = lm_lp.amax(dim=1, keepdim=True)
        lm_ent = -(lm_lp.exp() * lm_lp).sum(dim=1, keepdim=True)

        features = [F.silu(u), lm_top, lm_ent]
        experts = []
        causal_mask = lag < 0
        for i in range(self.N_VIEWS):
            emit = emissions[i]  # [T]
            lm_emit = lm_lp[:, emit]  # [Q, T]
            sim = s + torch.sigmoid(f[:, 11 + i : 12 + i]) * lm_emit
            sim = sim.masked_fill(causal_mask, -1e5)
            w = sim.softmax(dim=-1)
            peak = sim.amax(dim=1, keepdim=True)
            features.append(peak - sim.logsumexp(dim=1, keepdim=True))
            if i == 0:
                features.extend([peak * 0.1, (w * lm_emit).sum(dim=1, keepdim=True)])
            if target is None:
                votes = torch.zeros_like(lm_lp).scatter_add_(1, emit.unsqueeze(0).expand(Q, -1), w)
            else:
                votes = (w * (target[:, None] == emit[None, :])).sum(dim=1)
            experts.append(votes)

        gates = self.mix(torch.cat(features, dim=1)).softmax(dim=1)
        if target is None:
            c = sum(gates[:, i + 1 : i + 2] * p for i, p in enumerate(experts))
            return torch.logaddexp(lm_lp + gates[:, :1].clamp_min(1e-15).log(), c.clamp_min(1e-38).log())
        base = lm_lp.gather(1, target[:, None])[:, 0]
        p = gates[:, 0] * base.exp() + sum(gates[:, i + 1] * v for i, v in enumerate(experts))
        return -p.clamp_min(1e-36).log(), -base


def call_positions(ids: torch.Tensor, enter: int, leave: int, eot: int) -> torch.Tensor:
    """Strictly causal mask of token positions inside `<tool_call> ... </tool_call>`."""
    if enter is None or enter < 0:
        return torch.arange(len(ids), device=ids.device)
    idx = torch.arange(1, len(ids) + 1, device=ids.device)
    start = torch.where(ids == enter, idx, 0).cummax(0).values
    leave_m = (ids == leave) if (leave is not None and leave >= 0) else torch.zeros_like(ids, dtype=torch.bool)
    if eot is not None and eot >= 0:
        leave_m = leave_m | (ids == eot)
    end = torch.where(leave_m, idx, 0).cummax(0).values
    return torch.nonzero(start > end).flatten()


def apply_pointer_to_logits(
    pointer: SessionPointer4V,
    ids_1d: torch.Tensor,
    h_1d: torch.Tensor,
    logits_1d: torch.Tensor,
    enter_id: int,
    leave_id: int,
    eot_id: int,
    chunk_q: int = 256,
) -> torch.Tensor:
    """Applies `SessionPointer4V` in-place to `logits_1d [T, V]` at strictly causal call positions."""
    all_ix = call_positions(ids_1d, enter_id, leave_id, eot_id)
    if all_ix.numel() == 0:
        return logits_1d
    state = pointer.prepare(ids_1d, h_1d)
    for ix in all_ix.split(chunk_q):
        n = int(ix.numel())
        if n > 0:
            lm = logits_1d.index_select(0, ix)
            mixed = pointer(ids_1d, h_1d, ix, lm, state)
            logits_1d.index_copy_(0, ix, mixed)
    return logits_1d


def fit_session_pointer(
    model,
    ctok,
    toks,
    cats,
    offs,
    canon_lut,
    rank: int,
    world: int,
    seed: int,
    holdout: list,
    out_dir: str,
    n_train_docs: int = 128,
    n_rounds: int = 3,
    q_batch: int = 128,
    canon_lut_gpu=None,
    esc_lut_gpu=None,
    tta_cfg=None,
    tta_rms=None,
    dyn_cfg=None,
    head_fisher=None,
    ptr_fit_docs=None,
):
    """Fits `SessionPointer4V` across `world` GPUs on trunk (or Trunk-TTA + 3TS-Head adapted) states (`~15-25s` on 8xH100)."""
    device = model.embed.weight.device
    dim = int(model.c["hidden"])
    T = int(model.c["seq_len"])
    V = int(model.c["vocab"])
    head = SessionPointer4V(dim, *build_pointer_tables(ctok, canon_lut)).to(device)
    if world > 1:
        for p in head.parameters():
            dist.broadcast(p.data, src=0)

    optim = torch.optim.AdamW(
        head.parameters(), lr=2e-3, weight_decay=5e-3, fused=(device.type == "cuda")
    )
    rope = M.rope_tables(T, model.c["rope_dim"], model.c["rope_theta"], device)
    et = ctok.token_to_id("<|eot_id|>")
    et_i = int(et) if et is not None else -1

    rng = np.random.default_rng((int(seed), 4321, int(rank)))
    val = list(holdout)[rank::world]
    holdout_set = set(holdout)
    unseen_ptr = list(ptr_fit_docs) if (ptr_fit_docs is not None and len(ptr_fit_docs) >= max(4, world * 2)) else None
    if unseen_ptr is not None:
        holdout_set = holdout_set | set(unseen_ptr)
        my_oos = np.asarray(unseen_ptr[rank::world] or [unseen_ptr[0]], dtype=np.int64)
        use_two_stage_oos = True
    else:
        my_oos = np.empty(0, dtype=np.int64)
        use_two_stage_oos = False
    train_docs = np.asarray([i for i in range(len(offs)) if i not in holdout_set], dtype=np.int64)
    if len(train_docs) == 0:
        train_docs = np.arange(len(offs), dtype=np.int64)

    has_copy_gate = (
        getattr(model, "copy_gate", None) is not None
        and canon_lut_gpu is not None
        and esc_lut_gpu is not None
    )
    if has_copy_gate:
        import copysam as CS

    use_tta = bool(tta_cfg and tta_cfg.get("enabled", False))
    eta_sum_dyn = (
        float(dyn_cfg.get("eta_ultra", 0.0))
        + float(dyn_cfg.get("eta_fast", 0.0))
        + float(dyn_cfg.get("eta_slow", 0.0))
        + float(dyn_cfg.get("lr_head", 0.0))
    ) if dyn_cfg else 0.0
    use_dyn = bool(dyn_cfg and dyn_cfg.get("enabled", False) and eta_sum_dyn > 0.0)

    role_tbl = None
    bij_lut = None
    hf_dev = None
    Wh0_fp32 = None
    if use_tta or use_dyn:
        role_tbl = M.build_vocab_role_tables(ctok, V, model.c.get("bos_id", M.BOS_ID), ctok.eos_id)
    if use_tta:
        import tta as TTA
        w_think_ident_tta = float(tta_cfg.get("w_think_ident", 0.25))
        # Stage 1: fit key/valkey/query/controls/mix on diverse train docs (512+ docs across 8 GPUs)
        eff_stage1_docs = min(int(n_train_docs), 64)
        eff_rounds = int(n_rounds) if int(n_train_docs) <= 8 else max(int(n_rounds), 5)
    else:
        w_think_ident_tta = 0.25
        eff_stage1_docs = int(n_train_docs)
        eff_rounds = int(n_rounds)
    # Stage 2 (Wolpert OOS): freeze key/valkey/query/controls and recalibrate `mix` strictly on unseen-repo holdout!
    # Derive `eff_stage2_docs` from global `len(unseen_ptr) // world` so all ranks run identical all_reduce counts!
    oos_per_rank = max(1, len(unseen_ptr) // max(1, world)) if use_two_stage_oos else 0
    eff_stage2_docs = min(24, oos_per_rank * (2 if oos_per_rank <= 12 else 1)) if use_two_stage_oos else 0
    if use_dyn:
        w_think_ident_dyn = float(dyn_cfg.get("w_think_ident", 0.12))
        hf_dev = head_fisher.to(device=device, dtype=torch.float32) if head_fisher is not None else None
        _, bij_np, _, _ = M.build_transducer_conjugate_tables(ctok, V)
        bij_lut = torch.from_numpy(bij_np).to(device=device, dtype=torch.long) if bool((bij_np >= 0).any()) else None
        Wh0_fp32 = model.lm_head.weight.detach().float()
    else:
        w_think_ident_dyn = 0.12

    mix_optim = torch.optim.AdamW(
        head.mix.parameters(), lr=1.5e-3, weight_decay=2e-3, fused=(device.type == "cuda")
    )
    stats = torch.zeros(4, dtype=torch.float64, device=device)
    total_iters = eff_stage1_docs + eff_stage2_docs + len(val)
    for it in range(total_iters):
        is_stage1 = it < eff_stage1_docs
        is_stage2 = (not is_stage1) and (it < eff_stage1_docs + eff_stage2_docs)
        is_train = is_stage1 or is_stage2
        if is_stage1:
            doc = int(rng.choice(train_docs))
        elif is_stage2:
            doc = int(my_oos[(it - eff_stage1_docs) % len(my_oos)])
        else:
            doc = int(val[it - eff_stage1_docs - eff_stage2_docs])
        lo, hi = int(offs[doc, 0]), int(offs[doc, 1])
        if hi - lo > T:
            lo += int(rng.integers(0, hi - lo - T + 1))
            hi = lo + T
        if hi - lo < 4:
            lo, hi = int(offs[0, 0]), min(int(offs[0, 1]), int(offs[0, 0]) + T)

        ids_np = np.array(toks[lo:hi], dtype=np.int64)
        ids = torch.from_numpy(ids_np).to(device)
        tags = np.array(cats[lo + 1 : hi])
        qi = np.flatnonzero((tags == 6) | (tags == 7))
        if len(qi) == 0:
            qi = np.arange(len(ids) - 1)

        cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], ctok.eos_id)
        cos = rope[0][pos]
        sin = rope[1][pos]
        lp = torch.log1p(pos.float() * (1.0 / 16.0))
        sl = (~dk) | (ids == et_i) if et_i >= 0 else (~dk)
        c_ids = c_feats = None
        if has_copy_gate:
            with torch.no_grad():
                c_ids, c_feats = CS.extract_canon_sam_candidates(
                    ids, (~dk).to(torch.int32).cumsum(0), canon_lut_gpu, esc_lut_gpu
                )

        logits_full = None
        ids_list = ids_np.tolist() if (use_tta or use_dyn) else None
        do_tta_doc = use_tta and len(ids) > int(tta_cfg.get("chunk", 512))
        do_dyn_doc = use_dyn and len(ids) > int(dyn_cfg.get("chunk", 128))
        if do_tta_doc:
            w_np, _ = M.compute_causal_role_and_reset(ids_list, role_tbl, w_think_ident=w_think_ident_tta)
            w_t = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)
            h, logits_full = TTA.deep_causal_tta_session(
                model, ids, cos, sin, dk, cu, lp, sl, w_t, tta_cfg,
                tta_rms=tta_rms, cand_ids=c_ids, cand_feats=c_feats, role_w_np=w_np,
                return_logits=(not do_dyn_doc),
            )
            h = h.detach()
            if logits_full is not None:
                logits_full = logits_full.detach()
        else:
            with torch.no_grad():
                h = model.hidden(ids, cos, sin, dk, cu, len(ids), log_pos=lp, sink_local=sl).detach()
                W = model.lm_head.weight.to(h.dtype)

        if do_dyn_doc:
            with torch.no_grad():
                w_np_d, rst_np_d = M.compute_causal_role_and_reset(ids_list, role_tbl, w_think_ident=w_think_ident_dyn)
                w_t_d = torch.from_numpy(w_np_d).to(device=device, dtype=torch.float32)
                logits_full = M.dyn_logits_from_h_static(
                    Wh0_fp32, h, ids, w_t_d, w_np_d, rst_np_d, hf_dev, dyn_cfg, bij_lut=bij_lut,
                ).detach()

        if is_stage2 and it == eff_stage1_docs:
            for p in head.parameters():
                p.requires_grad_(False)
            for p in head.mix.parameters():
                p.requires_grad_(True)
        rounds = (max(6, eff_rounds) if is_stage2 else eff_rounds) if is_train else 5
        active_params = list(head.mix.parameters()) if is_stage2 else list(head.parameters())
        active_opt = mix_optim if is_stage2 else optim
        for _ in range(rounds):
            ix_np = rng.choice(qi, size=q_batch, replace=(len(qi) < q_batch))
            ix = torch.tensor(ix_np, dtype=torch.long, device=device)
            with torch.no_grad():
                if logits_full is not None:
                    lm = logits_full.index_select(0, ix)
                else:
                    lm = (h[ix] @ W.t()).float()
                    if has_copy_gate:
                        d_cg = model.copy_gate(h[ix], c_ids[ix], c_feats[ix])
                        cid_q = c_ids[ix].long()
                        v_q = cid_q >= 0
                        safe_q = torch.where(v_q, cid_q, torch.zeros_like(cid_q))
                        lm = lm.scatter_add(1, safe_q, torch.where(v_q, d_cg, torch.zeros_like(d_cg)))
            tgt = ids[ix + 1]
            with torch.set_grad_enabled(is_train):
                state = head.prepare(ids, h)
                nll, base = head(ids, h, ix, lm, state, tgt)
            if is_train:
                active_opt.zero_grad(set_to_none=True)
                nll.mean().backward()
                if world > 1:
                    grad = torch.cat([p.grad.flatten() for p in active_params])
                    dist.all_reduce(grad)
                    grad.div_(world)
                    for p, g in zip(active_params, grad.split([p.numel() for p in active_params])):
                        p.grad.copy_(g.view_as(p))
                torch.nn.utils.clip_grad_norm_(active_params, 2.0)
                if is_stage1 and it == int(0.75 * eff_stage1_docs):
                    optim.param_groups[0]["lr"] = 6.5e-4
                elif is_stage2 and (it - eff_stage1_docs) == int(0.70 * eff_stage2_docs):
                    mix_optim.param_groups[0]["lr"] = 5.0e-4
                active_opt.step()
            else:
                nb = float(ctok.pb_lens[tgt.detach().cpu().numpy()].sum())
                stats[0] += float(nll.sum().item())
                stats[1] += float(base.sum().item())
                stats[2] += float(nll.numel())
                stats[3] += nb

    for p in head.parameters():
        p.requires_grad_(True)
    if world > 1:
        dist.all_reduce(stats)

    ln2 = float(np.log(2.0))
    nll_s, base_s, n_tok, n_bytes = [float(x) for x in stats.tolist()]
    ptr_bpb = (nll_s / ln2) / max(1.0, n_bytes)
    base_bpb = (base_s / ln2) / max(1.0, n_bytes)
    gain_bpb = base_bpb - ptr_bpb
    if rank == 0:
        print(
            f"[pointer4v] 2stage_oos={use_two_stage_oos}(s1={eff_stage1_docs},s2={eff_stage2_docs}/{len(unseen_ptr) if unseen_ptr else 0}) "
            f"holdout_sampled base_bpb={base_bpb:.5f} ptr_bpb={ptr_bpb:.5f} "
            f"gain={gain_bpb:+.5f} toks={int(n_tok)} bytes={int(n_bytes)}",
            flush=True,
        )
        if gain_bpb > 0.0002:
            torch.save(head.state_dict(), os.path.join(out_dir, "pointer.pt"))
    return head.eval(), {"base_bpb": base_bpb, "ptr_bpb": ptr_bpb, "gain_bpb": gain_bpb, "enabled": gain_bpb > 0.0002}
