"""PointerV2: 4-Head Zone-Aware Dual-Hash SessionPointer over (raw, esc, flip, unesc) views
with strict <eos> document-boundary masking and Wolpert 2-Stage Out-of-Sample Stacking.

Upgrades over sr-45 SessionPointer & sr-68 PointerV2:
  1. 4 dedicated 64-dim attention heads (raw, esc, flip, unesc) + 10 dual-granularity rolling hashes
     (6 canonical (1,2,3,4,6,10) + 4 exact raw (1,2,4,8)) + 5 strictly causal zone biases.
  2. Strict <eos> document-boundary mask (`doc_id[j] != doc_id[pos] -> -1e5`) prevents cross-doc
     copy leakage on packed training windows while remaining bit-identical on single-session dev eval.
  3. Deterministic full-arg tail-32K holdout evaluation (zero random-crop noise) on disjoint `cal_docs`
     for the Wolpert Stage-2 monotonic gate.
"""
import math
import os
import time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist


CANON_NGRAMS = (1, 2, 3, 4, 6, 10)
EXACT_NGRAMS = (1, 2, 4, 8)
N_HASHES = len(CANON_NGRAMS) + len(EXACT_NGRAMS)  # 10
N_VIEWS = 4  # raw, esc, flip, unesc
N_ZONES = 5  # 0:other/user, 1:think, 2:tool_call, 3:tool_response, 4:pre-first-eot(system)
CTRL_PER_HEAD = N_HASHES + 3 + N_ZONES  # 18


def build_tables(tok, canon):
    """Build canonical key lookup + 4 emission tables (raw, esc, flip, unesc) from fitted tokenizer."""
    V = tok.vocab_size
    raw = torch.arange(V, dtype=torch.long)
    esc = raw.clone()
    flip = raw.clone()
    unesc = raw.clone()
    keys = torch.as_tensor(canon, dtype=torch.long).clone()
    mr = tok.mergeable_ranks
    for b, i in mr.items():
        src = tok.pb[int(keys[i])]
        e = (
            src.replace(b"\\", b"\\\\")
            .replace(b'"', b'\\"')
            .replace(b"\n", b"\\n")
            .replace(b"\r", b"\\r")
            .replace(b"\t", b"\\t")
        )
        esc[i] = mr.get(e, i)
        flip[i] = mr.get(b[1:] if b.startswith(b" ") else b" " + b, i)
        u = (
            b.replace(b"\\n", b"\n")
            .replace(b"\\r", b"\r")
            .replace(b"\\t", b"\t")
            .replace(b'\\"', b'"')
            .replace(b"\\\\", b"\\")
        )
        unesc[i] = mr.get(u, i)
        if src.strip():
            keys[i] = mr.get(src.strip().lower(), int(keys[i]))
    return keys, torch.stack((raw, esc, flip, unesc))


def extract_special_ids(tok, eos_id: int, eot_id: int) -> dict:
    def _tid(s):
        v = tok.token_to_id(s)
        return -1 if v is None else int(v)

    return {
        "eos": int(eos_id),
        "eot": int(eot_id) if eot_id >= 0 else _tid("<|eot_id|>"),
        "think_en": _tid("<think>"),
        "think_ex": _tid("</think>"),
        "call_en": _tid("<tool_call>"),
        "call_ex": _tid("</tool_call>"),
        "resp_en": _tid("<tool_response>"),
        "resp_ex": _tid("</tool_response>"),
    }


def call_positions(ids: torch.Tensor, enter: int, leave: int, eot: int) -> torch.Tensor:
    """Strictly causal <tool_call> token positions via cummax."""
    if enter < 0 or ids.numel() == 0:
        return torch.empty(0, dtype=torch.long, device=ids.device)
    idx = torch.arange(1, len(ids) + 1, device=ids.device)
    start = torch.where(ids == enter, idx, 0).cummax(0).values
    end_mask = torch.zeros_like(ids, dtype=torch.bool)
    if leave >= 0:
        end_mask = end_mask | (ids == leave)
    if eot >= 0:
        end_mask = end_mask | (ids == eot)
    end = torch.where(end_mask, idx, 0).cummax(0).values
    return torch.nonzero(start > end).flatten()


def causal_zone_ids(ids: torch.Tensor, sids: dict) -> torch.Tensor:
    """Strictly causal O(T) GPU zone classifier per position j in {0..4}."""
    T = ids.shape[0]
    dev = ids.device
    if T == 0:
        return torch.empty(0, dtype=torch.long, device=dev)
    idx = torch.arange(1, T + 1, device=dev)
    eot = sids.get("eot", -1)
    eos = sids.get("eos", -1)
    rst = torch.zeros(T, dtype=torch.bool, device=dev)
    if eot >= 0:
        rst = rst | (ids == eot)
    if eos >= 0:
        rst = rst | (ids == eos)
    t_rst = torch.where(rst, idx, 0).cummax(0).values

    def _in_span(en_k: str, ex_k: str) -> torch.Tensor:
        en = sids.get(en_k, -1)
        ex = sids.get(ex_k, -1)
        if en < 0:
            return torch.zeros(T, dtype=torch.bool, device=dev)
        s = torch.where(ids == en, idx, 0).cummax(0).values
        em = rst | (ids == ex) if ex >= 0 else rst
        e = torch.where(em, idx, 0).cummax(0).values
        return s > e

    in_think = _in_span("think_en", "think_ex")
    in_call = _in_span("call_en", "call_ex")
    in_resp = _in_span("resp_en", "resp_ex")

    z = torch.zeros(T, dtype=torch.long, device=dev)
    z = torch.where(t_rst == 0, torch.full_like(z, 4), z)
    z = torch.where(in_think, torch.full_like(z, 1), z)
    z = torch.where(in_call, torch.full_like(z, 2), z)
    z = torch.where(in_resp, torch.full_like(z, 3), z)
    return z


def _prefix_hashes(seq: torch.Tensor, orders: tuple) -> list:
    """Prefix-only polynomial rolling hashes; strictly causal."""
    L = len(seq)
    out = []
    for n in orders:
        u = seq + 1
        for lag in range(1, n):
            if lag < L:
                u = u * 1000003 + F.pad(seq[:-lag], (lag, 0))[:L] + 1
            else:
                u = u * 1000003 + 1
        out.append(u)
    return out


class SessionPointerV2(nn.Module):
    def __init__(self, d: int, canon: torch.Tensor, emissions: torch.Tensor, head_dim: int = 64):
        super().__init__()
        self.head_dim = int(head_dim)
        self.register_buffer("canon", canon.long())
        self.register_buffer("emissions", emissions.long())  # [4, V]
        h_tot = N_VIEWS * self.head_dim
        self.key = nn.Linear(d, h_tot, bias=False)
        self.valkey = nn.Linear(d, h_tot, bias=False)
        self.query = nn.Linear(d, h_tot, bias=False)
        self.ctrl_in = nn.Linear(d, 96)
        self.ctrl_out = nn.Linear(96, N_VIEWS * CTRL_PER_HEAD)
        self.mix = nn.Sequential(nn.Linear(96 + 2 + N_VIEWS * 5, 64), nn.SiLU(), nn.Linear(64, 1 + N_VIEWS))

        nn.init.zeros_(self.ctrl_out.weight)
        per_head_init = torch.tensor(
            [1.8, 1.4, 1.0, 1.0, 1.0, 1.0]
            + [0.6, 0.8, 0.8, 0.8]
            + [0.2, 0.0, 0.0]
            + [0.0, 0.0, 0.0, 0.0, 0.0],
            dtype=torch.float32,
        )
        self.ctrl_out.bias.data.copy_(per_head_init.repeat(N_VIEWS))
        nn.init.zeros_(self.mix[-1].weight)
        self.mix[-1].bias.data.copy_(torch.tensor([2.0, 0.0, -0.8, -1.8, -1.8], dtype=torch.float32))

    def prepare(self, ids: torch.Tensor, h: torch.Tensor, sids: dict):
        hf = h.float()
        T = len(ids)
        z = self.valkey(hf) + F.pad(self.key(hf)[:-1], (0, 0, 1, 0))
        z = F.normalize(z.view(T, N_VIEWS, self.head_dim), dim=-1).permute(1, 0, 2).contiguous()  # [4, T, hd]
        c = self.canon[ids]
        hashes = _prefix_hashes(c, CANON_NGRAMS) + _prefix_hashes(ids, EXACT_NGRAMS)
        orders = CANON_NGRAMS + EXACT_NGRAMS
        zones = causal_zone_ids(ids, sids)
        eos = sids.get("eos", -1)
        if eos >= 0 and T > 1:
            is_eos_prev = F.pad((ids[:-1] == eos).to(torch.int32), (1, 0))
            doc_ids = is_eos_prev.cumsum(0)
        else:
            doc_ids = torch.zeros(T, dtype=torch.int32, device=ids.device)
        return z, hashes, orders, zones, self.emissions[:, ids], doc_ids

    def forward(self, ids: torch.Tensor, h: torch.Tensor, pos: torch.Tensor, lm: torch.Tensor, state, target=None):
        keys, hashes, orders, zones, emissions, doc_ids = state
        T = len(ids)
        Q = len(pos)
        dev = ids.device

        hq = h[pos].float()
        u = F.silu(self.ctrl_in(hq))  # [Q, 96]
        ctrl = self.ctrl_out(u).view(Q, N_VIEWS, CTRL_PER_HEAD)
        qp = F.normalize(self.query(hq).view(Q, N_VIEWS, self.head_dim), dim=-1)  # [Q, 4, hd]

        j = torch.arange(T, device=dev)
        lag = pos[:, None] - j[None, :]  # [Q, T]
        lag_log = torch.log1p(lag.clamp_min(0).float())
        invalid_mask = (lag < 0) | (doc_ids[pos, None] != doc_ids[None, :])

        same_masks = []
        for n, hx in zip(orders, hashes):
            hx_prev = F.pad(hx[:-1], (1, 0)) if T > 1 else torch.zeros_like(hx)
            same = (hx[pos, None] == hx_prev[None, :]) & (j[None, :] >= n) & (pos[:, None] >= n - 1) & (~invalid_mask)
            same_masks.append(same)
        ngram_all = torch.bmm(ctrl[:, :, :N_HASHES], torch.stack(same_masks, dim=1).float())  # [Q, 4, T]
        del same_masks

        lm_lp = F.log_softmax(lm.float(), dim=-1)
        lm_top = lm_lp.amax(1, keepdim=True)
        lm_ent = -(lm_lp.exp() * lm_lp).sum(1, keepdim=True)
        features = [u, lm_top, lm_ent]
        experts = []

        for e in range(N_VIEWS):
            fe = ctrl[:, e, :]  # [Q, 18]
            temp = 12.0 + 8.0 * fe[:, N_HASHES + 1 : N_HASHES + 2].tanh()
            s = (qp[:, e, :] @ keys[e].T) * temp + ngram_all[:, e, :]  # [Q, T]
            s = s - F.softplus(fe[:, N_HASHES : N_HASHES + 1]) * 0.4 * lag_log
            zb = fe[:, N_HASHES + 3 :]  # [Q, 5]
            s = s + zb[:, zones]
            emit = emissions[e]  # [T]
            lm_emit = lm_lp[:, emit]  # [Q, T]
            s = s + torch.sigmoid(fe[:, N_HASHES + 2 : N_HASHES + 3]) * lm_emit
            s = s.masked_fill(invalid_mask, -1e5)

            w = s.softmax(-1)
            peak = s.amax(1, keepdim=True)
            lse = s.logsumexp(1, keepdim=True)
            peak_log = peak - lse
            votes_full = torch.zeros_like(lm_lp).scatter_add(1, emit.expand(Q, -1), w)
            modal_p = votes_full.amax(1, keepdim=True)
            agree = (modal_p - peak_log.exp()).clamp_min(0.0)
            features.append(peak_log)
            features.append(peak * 0.1)
            features.append((w * lm_emit).sum(1, keepdim=True))
            features.append(modal_p.clamp_min(1e-12).log())
            features.append(agree)

            if target is None:
                votes = votes_full
            else:
                votes = votes_full.gather(1, target[:, None])[:, 0]
            experts.append(votes)

        gates = self.mix(torch.cat(features, dim=1)).softmax(dim=1)  # [Q, 5]
        if target is None:
            c_mix = sum(gates[:, i + 1 : i + 2] * p for i, p in enumerate(experts))
            return torch.logaddexp(lm_lp + gates[:, :1].clamp_min(1e-15).log(), c_mix.clamp_min(1e-38).log())
        base = lm_lp.gather(1, target[:, None])[:, 0]
        p = gates[:, 0] * base.exp() + sum(gates[:, i + 1] * v for i, v in enumerate(experts))
        return -p.clamp_min(1e-36).log(), -base


def fit_pointer_v2(
    model,
    ctok,
    toks,
    cats,
    offs,
    tagger,
    rank: int,
    world: int,
    seed: int,
    cal_docs,
    out: str,
    exclude_all=None,
    ptr_unseen_docs=None,
    dyn_cfg=None,
    head_fisher=None,
    n_train_docs: int = 256,
    q_per_round: int = 256,
    rounds_train: int = 3,
    lr_peak: float = 2.0e-3,
    lr_min: float = 2.0e-4,
    wolpert_epochs: int = 3,
    wolpert_lr: float = 5.0e-4,
    stage1_base_temp: float = 1.40,
    smoke_mode: bool = False,
):
    """Wolpert 2-Stage OOS fitting of SessionPointerV2 with Stage-1 early stopping and exact Post-DynEval Stage-2 & gating."""
    import model as M
    from ensemble_cal import shard_docs_balanced

    t0 = time.perf_counter()
    device = model.embed.weight.device
    use_ddp = dist.is_initialized() and world > 1
    dim = int(model.c["hidden"])
    T = int(model.c["seq_len"])
    sids = extract_special_ids(ctok, int(model.c.get("eos_id", M.EOS_ID)), int(model.c.get("eot_id", -1)))
    et = sids["eot"]

    keys, emissions = build_tables(ctok, tagger.canon_lut)
    head = SessionPointerV2(dim, keys, emissions).to(device)
    if use_ddp:
        for p in head.parameters():
            dist.broadcast(p.data, src=0)

    optim = torch.optim.AdamW(head.parameters(), lr=lr_peak, weight_decay=2e-2, fused=(device.type == "cuda"))
    rope = M.rope_tables(T, int(model.c.get("rope_dim", model.c["head_dim"] // 2)), float(model.c["rope_theta"]), device)
    rng = np.random.default_rng((seed, 4321, rank))

    val_docs = shard_docs_balanced(cal_docs, offs, rank, world, max_len=T)
    unseen_list = list(ptr_unseen_docs) if ptr_unseen_docs is not None else []
    excl = set(int(x) for x in cal_docs) | set(int(x) for x in unseen_list)
    if exclude_all is not None:
        excl |= set(int(x) for x in exclude_all)
    train_docs = np.asarray([i for i in range(len(offs)) if i not in excl], dtype=np.int64)
    if len(train_docs) == 0:
        train_docs = np.arange(len(offs), dtype=np.int64)

    if smoke_mode:
        n_train_docs = 4
        rounds_train = 2
        q_per_round = 64
        wolpert_epochs = 1
        unseen_list = unseen_list[: max(2, world)]

    use_dyn_cal = bool(dyn_cfg is not None and dyn_cfg.get("enabled", False))
    use_mlp_dyn_cal = bool(use_dyn_cal and float(dyn_cfg.get("eta_mlp", 0.0)) > 0.0 and model.layers[-1].mlp_dim > 0)
    w_helper = M._M(model, ctok, device, T, dyn_cfg=(dyn_cfg if use_dyn_cal else None), head_fisher=head_fisher) if use_dyn_cal else None
    w_think_ident = float(dyn_cfg.get("w_think_ident", 0.12)) if use_dyn_cal else 0.12
    W_f32 = model.lm_head.weight.detach().float()
    lm_store_dt = torch.bfloat16 if device.type == "cuda" else torch.float32

    def _load_doc_hidden(doc: int, doc_rng, tail_only: bool = False, with_dyn: bool = False):
        lo, hi = int(offs[doc, 0]), int(offs[doc, 1])
        if hi - lo > T:
            if tail_only:
                lo = hi - T
            else:
                lo += int(doc_rng.integers(hi - lo - T + 1))
                hi = lo + T
        if hi - lo < 2:
            lo, hi = int(offs[0, 0]), min(int(offs[0, 1]), int(offs[0, 0]) + T)
        ids_np = np.array(toks[lo:hi], dtype=np.int64)
        ids = torch.from_numpy(ids_np).to(device)
        tags = np.array(cats[lo + 1 : hi])
        qi = np.flatnonzero((tags == 6) | (tags == 7))
        if len(qi) == 0:
            qi = np.arange(len(ids) - 1, dtype=np.int64)
        lm_dyn_qi = None
        with torch.no_grad():
            cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], ctok.eos_id)
            sl = (~dk) | (ids == et) if et >= 0 else (~dk)
            lp = torch.log1p(pos.float() * (1.0 / 16.0))
            if with_dyn and use_dyn_cal:
                w_np, reset_np = M.compute_causal_role_and_reset(
                    ids_np.tolist(), w_helper._role_tbl, w_think_ident=w_think_ident
                )
                w_tgt = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)
                if use_mlp_dyn_cal:
                    x_mid, h_mlp = model.hidden(
                        ids, rope[0][pos], rope[1][pos], dk, cu, len(ids),
                        log_pos=lp, sink_local=sl, return_pre_last_mlp=True,
                    )
                    h = model.finish_last_mlp(x_mid, h_mlp).detach()
                    lg_dyn = M.dyn_logits_from_pre_mlp(
                        model, x_mid, h_mlp, ids, w_tgt, w_np, reset_np,
                        head_fisher, dyn_cfg, bij_lut=w_helper._bij_lut, return_h=False,
                    )
                else:
                    h = model.hidden(
                        ids, rope[0][pos], rope[1][pos], dk, cu, len(ids),
                        log_pos=lp, sink_local=sl,
                    ).detach()
                    lg_dyn = M.dyn_logits_from_h_static(
                        W_f32, h, ids, w_tgt, w_np, reset_np, head_fisher, dyn_cfg,
                        bij_lut=w_helper._bij_lut,
                    )
                qi_t = torch.from_numpy(qi).to(device=device, dtype=torch.long)
                lm_dyn_qi = lg_dyn.index_select(0, qi_t).to(dtype=lm_store_dt).cpu()
                del lg_dyn, qi_t
            else:
                h = model.hidden(
                    ids, rope[0][pos], rope[1][pos], dk, cu, len(ids),
                    log_pos=lp, sink_local=sl,
                ).detach()
        return ids, qi, h, lm_dyn_qi

    def _allreduce_grads(params):
        if not use_ddp:
            return
        grads = [p.grad.flatten() if p.grad is not None else torch.zeros_like(p).flatten() for p in params]
        grad = torch.cat(grads)
        dist.all_reduce(grad, op=dist.ReduceOp.AVG)
        for p, g in zip(params, grad.split([p.numel() for p in params])):
            if p.grad is None:
                p.grad = g.view_as(p).clone()
            else:
                p.grad.copy_(g.view_as(p))

    # Cache deterministic tail-32K hidden states + exact post-DynEval arg logits for cal_docs once
    cal_cache = []
    for doc in val_docs:
        cal_cache.append(_load_doc_hidden(int(doc), None, tail_only=True, with_dyn=use_dyn_cal))
    inv_s1_temp = 1.0 / max(1.0, float(stage1_base_temp))

    def _eval_holdout_det():
        head.eval()
        st = torch.zeros(4, dtype=torch.float64, device=device)
        with torch.no_grad():
            for ids, qi, h, lm_dyn_qi in cal_cache:
                state = head.prepare(ids, h, sids)
                for a in range(0, len(qi), 128):
                    ix_np = qi[a : a + 128]
                    ix = torch.from_numpy(ix_np).to(device=device, dtype=torch.long)
                    if lm_dyn_qi is not None:
                        lm = lm_dyn_qi[a : a + 128].to(device=device, dtype=torch.float32)
                    else:
                        lm = torch.mm(h[ix].float(), W_f32.t())
                    tgt = ids[ix + 1]
                    nll, base = head(ids, h, ix, lm, state, tgt)
                    b_sum = float(ctok.pb_lens[tgt.detach().cpu().numpy()].sum())
                    st[0] += nll.double().sum()
                    st[1] += base.double().sum()
                    st[2] += float(nll.numel())
                    st[3] += b_sum
        if use_ddp:
            dist.all_reduce(st)
        nll_s, base_s, ntok_s, nbyt_s = [float(x) for x in st.tolist()]
        bpb_ptr = (nll_s / math.log(2.0)) / max(1.0, nbyt_s)
        bpb_base = (base_s / math.log(2.0)) / max(1.0, nbyt_s)
        return bpb_base, bpb_ptr, ntok_s, nbyt_s

    # Stage 1: Full SessionPointerV2 fit on training docs with base-logit softening (`stage1_base_temp=1.40`)
    # + mid-training early-stopping checkpoints at {1/2, 3/4, 1} on cached post-DynEval `cal_docs`.
    head_params = list(head.parameters())
    s1_check_its = sorted({max(0, n_train_docs // 2 - 1), max(0, (3 * n_train_docs) // 4 - 1), max(0, n_train_docs - 1)})
    s1_best_sd = None
    s1_best_bpb = float("inf")
    s1_best_it = n_train_docs - 1
    bpb_base = 0.0
    ntok_s = 0.0
    nbyt_s = 0.0
    head.train()
    for it in range(n_train_docs):
        doc = int(rng.choice(train_docs))
        ids, qi, h, _ = _load_doc_hidden(doc, rng, tail_only=False, with_dyn=False)
        frac = float(it) / float(max(1, n_train_docs - 1))
        lr_cur = lr_min + 0.5 * (lr_peak - lr_min) * (1.0 + math.cos(math.pi * frac))
        optim.param_groups[0]["lr"] = lr_cur

        for _ in range(rounds_train):
            ix = torch.tensor(rng.choice(qi, size=q_per_round, replace=(len(qi) < q_per_round)), dtype=torch.long, device=device)
            lm = torch.mm(h[ix].float(), W_f32.t()) * inv_s1_temp
            tgt = ids[ix + 1]
            state = head.prepare(ids, h, sids)
            nll, base = head(ids, h, ix, lm, state, tgt)
            optim.zero_grad(set_to_none=True)
            nll.mean().backward()
            _allreduce_grads(head_params)
            torch.nn.utils.clip_grad_norm_(head_params, 2.0)
            optim.step()

        if (it % 64 == 0 or it == n_train_docs - 1) and rank == 0:
            print(
                f"[pointer_v2] it={it}/{n_train_docs} lr={lr_cur:.5f} T1={stage1_base_temp:.2f} "
                f"nll={float(nll.detach().mean()):.4f} base={float(base.detach().mean()):.4f} "
                f"t={time.perf_counter()-t0:.1f}s",
                flush=True,
            )

        if it in s1_check_its:
            bpb_base, bpb_ck, ntok_s, nbyt_s = _eval_holdout_det()
            better_s1 = (bpb_ck < s1_best_bpb) or (s1_best_sd is None)
            if use_ddp:
                fl = torch.tensor([1 if better_s1 else 0], dtype=torch.int32, device=device)
                dist.broadcast(fl, src=0)
                better_s1 = bool(int(fl.item()) == 1)
            if better_s1:
                s1_best_bpb = bpb_ck
                s1_best_it = it
                s1_best_sd = {k: v.detach().clone() for k, v in head.state_dict().items()}
            head.train()

    if s1_best_sd is not None:
        head.load_state_dict(s1_best_sd)
        del s1_best_sd
    bpb_ptr_s1 = s1_best_bpb
    bpb_ptr = bpb_ptr_s1
    bpb_ptr_s2 = bpb_ptr_s1
    wolpert_used = False

    # Stage 2: Wolpert OOS calibration of `mix + ctrl_out` at exact inference distribution (post-DynEval if enabled)
    # on strictly trunk-unseen `ptr_unseen_docs` (cached once per rank -> 3x faster & exact DynEval match!).
    if len(unseen_list) > 0 and wolpert_epochs > 0:
        my_unseen = shard_docs_balanced(unseen_list, offs, rank, world, max_len=T)
        if not my_unseen:
            my_unseen = [int(unseen_list[rank % len(unseen_list)])]
        oos_cache = [_load_doc_hidden(int(d), None, tail_only=True, with_dyn=use_dyn_cal) for d in my_unseen]

        best_mix = {k: v.detach().clone() for k, v in head.mix.state_dict().items()}
        best_ctrl = {k: v.detach().clone() for k, v in head.ctrl_out.state_dict().items()}
        best_bpb = bpb_ptr_s1
        for p in head.parameters():
            p.requires_grad_(False)
        cal_params = list(head.mix.parameters()) + list(head.ctrl_out.parameters())
        for p in cal_params:
            p.requires_grad_(True)
        mix_optim = torch.optim.AdamW(cal_params, lr=wolpert_lr, weight_decay=2e-2, fused=(device.type == "cuda"))
        n_per_rank = max(1, (len(unseen_list) + world - 1) // world)
        total_w_steps = wolpert_epochs * n_per_rank
        w_rng = np.random.default_rng((seed, 7777, rank))
        w_step = 0
        for ep in range(wolpert_epochs):
            head.train()
            ep_order = w_rng.permutation(len(oos_cache))
            for s_i in range(n_per_rank):
                ids, qi, h, lm_dyn_qi = oos_cache[int(ep_order[s_i % len(oos_cache)])]
                frac = float(w_step) / float(max(1, total_w_steps - 1))
                w_lr = (wolpert_lr * 0.1) + 0.5 * (wolpert_lr * 0.9) * (1.0 + math.cos(math.pi * frac))
                mix_optim.param_groups[0]["lr"] = w_lr
                with torch.no_grad():
                    state = head.prepare(ids, h, sids)
                for _ in range(rounds_train):
                    qi_pos = w_rng.choice(len(qi), size=q_per_round, replace=(len(qi) < q_per_round))
                    ix = torch.as_tensor(qi[qi_pos], dtype=torch.long, device=device)
                    if lm_dyn_qi is not None:
                        lm = lm_dyn_qi[qi_pos].to(device=device, dtype=torch.float32)
                    else:
                        lm = torch.mm(h[ix].float(), W_f32.t())
                    tgt = ids[ix + 1]
                    nll, _ = head(ids, h, ix, lm, state, tgt)
                    mix_optim.zero_grad(set_to_none=True)
                    nll.mean().backward()
                    _allreduce_grads(cal_params)
                    torch.nn.utils.clip_grad_norm_(cal_params, 2.0)
                    mix_optim.step()
                w_step += 1
            _, bpb_ep, _, _ = _eval_holdout_det()
            better = (bpb_ep < best_bpb) if nbyt_s > 0.0 else True
            if use_ddp:
                flag_t = torch.tensor([1 if better else 0], dtype=torch.int32, device=device)
                dist.broadcast(flag_t, src=0)
                better = bool(int(flag_t.item()) == 1)
            if better:
                best_bpb = bpb_ep
                best_mix = {k: v.detach().clone() for k, v in head.mix.state_dict().items()}
                best_ctrl = {k: v.detach().clone() for k, v in head.ctrl_out.state_dict().items()}
                wolpert_used = True
        for p in head.parameters():
            p.requires_grad_(True)

        head.mix.load_state_dict(best_mix)
        head.ctrl_out.load_state_dict(best_ctrl)
        bpb_ptr_s2 = best_bpb
        bpb_ptr = best_bpb
        del oos_cache

    del cal_cache, w_helper
    enabled = (bpb_ptr < bpb_base) or smoke_mode
    if use_ddp:
        en_t = torch.tensor([1 if enabled else 0], dtype=torch.int32, device=device)
        dist.broadcast(en_t, src=0)
        enabled = bool(int(en_t.item()) == 1)

    info = {
        "enabled": bool(enabled),
        "post_dyneval_matched": bool(use_dyn_cal),
        "s1_best_it": int(s1_best_it),
        "fit_s": round(time.perf_counter() - t0, 2),
        "holdout_bpb_base": round(bpb_base, 6),
        "holdout_bpb_ptr": round(bpb_ptr, 6),
        "holdout_delta": round(bpb_ptr - bpb_base, 6),
        "holdout_tokens": int(ntok_s),
        "holdout_bytes": int(nbyt_s),
        "wolpert_n_docs": int(len(unseen_list)),
        "wolpert_s1_bpb": round(bpb_ptr_s1, 6),
        "wolpert_s2_bpb": round(bpb_ptr_s2, 6),
        "wolpert_delta": round(bpb_ptr_s2 - bpb_ptr_s1, 6),
        "wolpert_used": bool(wolpert_used),
    }
    if rank == 0:
        print(
            f"[pointer_v2 done] fit={info['fit_s']:.1f}s post_dyn={use_dyn_cal} s1_it={s1_best_it} det_holdout: "
            f"base={bpb_base:.5f} -> ptr_v2={bpb_ptr:.5f} (delta={bpb_ptr-bpb_base:+.5f} BPB) "
            f"wolpert({len(unseen_list)} docs): s1={bpb_ptr_s1:.5f} s2={bpb_ptr_s2:.5f} used={wolpert_used} enabled={enabled}",
            flush=True,
        )
        if enabled:
            os.makedirs(out, exist_ok=True)
            torch.save(head.state_dict(), os.path.join(out, "pointer_v2.pt"))
    return (head.eval() if enabled else None), info
