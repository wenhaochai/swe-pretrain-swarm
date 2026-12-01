"""8-GPU parallel fitting & unseen-repo validation for FiveViewSessionPointer and RenderedSpanBonus."""

import math
import os
import time
import numpy as np
import torch
import torch.nn.functional as F
import torch.distributed as dist

import model as M
from pointer import FiveViewSessionPointer, build_pointer_tables, call_positions
from rendercopy import (
    K_CANDS,
    RenderedSpanBonus,
    apply_render_bonus_1d,
    enrich_render_features,
    extract_render_candidates,
)


def _extract_bos_aligned_slice(
    toks: np.ndarray,
    cats: np.ndarray,
    lo: int,
    hi: int,
    bos_id: int | None,
    bos_align: bool,
    eos_id: int | None = None,
):
    if not bos_align and bos_id is not None and hi > lo and int(toks[lo]) == int(bos_id):
        lo += 1
    if eos_id is not None and hi > lo and int(toks[hi - 1]) == int(eos_id):
        hi -= 1
    L = int(hi - lo)
    if L < 2:
        return None, None
    if bos_align and bos_id is not None and int(toks[lo]) != int(bos_id):
        ids_np = np.empty(L, dtype=np.int64)
        ids_np[0] = int(bos_id)
        ids_np[1:] = toks[lo : hi - 1]
        tags_np = np.asarray(cats[lo : hi - 1], dtype=np.uint8)
    else:
        ids_np = np.asarray(toks[lo:hi], dtype=np.int64)
        tags_np = np.asarray(cats[lo + 1 : hi], dtype=np.uint8)
    return ids_np, tags_np


@torch.no_grad()
def compute_stage1_window_state(
    model: M.MHGAU,
    ids: torch.Tensor,
    ids_list: list[int],
    rope,
    eos_id: int,
    eff_bos: int | None,
    eot_id: int,
    role_tbl: dict,
    dyn_cfg: dict | None = None,
    head_fisher: torch.Tensor | None = None,
    bij_lut: torch.Tensor | None = None,
    extra_models: list | None = None,
    need_dense_logits: bool = False,
):
    """Compute `(h_static [L, D], logits_1d_or_None [L, V])` matching `_M.logits` Stage P1."""
    L = int(ids.numel())
    cu, max_len, pos, dk = M.doc_boundaries_and_pos(ids[None], eos_id=eos_id, bos_id=eff_bos)
    cos = rope[0].index_select(0, pos)
    sin = rope[1].index_select(0, pos)
    lp = torch.log1p(pos.float() * (1.0 / 16.0))
    sl = (~dk) | (ids == eot_id) if eot_id >= 0 else (~dk)
    h = model.hidden(ids, cos, sin, dk, cu, max(1, max_len), log_pos=lp, sink_local=sl).detach()

    cfg = dyn_cfg or {}
    eta_sum = (
        float(cfg.get("eta_ultra", 0.0))
        + float(cfg.get("eta_fast", 0.0))
        + float(cfg.get("eta_slow", 0.0))
        + float(cfg.get("lr_head", 0.0))
    )
    use_dyn = bool(cfg.get("enabled", False)) and eta_sum > 0.0 and L > int(cfg.get("chunk", 256))
    has_ens = bool(extra_models)

    if not use_dyn and not has_ens and not need_dense_logits:
        return h, None

    V = int(model.c["vocab"])
    Wh0 = model.lm_head.weight.detach().float()
    if use_dyn:
        w_think = float(cfg.get("w_think_ident", 0.12))
        w_np, reset_np = M.compute_causal_role_and_reset(ids_list, role_tbl, w_think_ident=w_think)
        w_tgt = torch.from_numpy(w_np).to(device=ids.device, dtype=torch.float32)
        out_r = M.dyn_logits_from_h_static(
            Wh0, h, ids, w_tgt, w_np, reset_np, head_fisher, cfg, bij_lut=bij_lut
        )
        if has_ens:
            for i in range(0, L, 4096):
                s0 = slice(i, i + 4096)
                out_r[s0] = out_r[s0] - torch.logsumexp(out_r[s0], dim=-1, keepdim=True)
            for em, ef in extra_models:
                he = em.hidden(ids, cos, sin, dk, cu, max(1, max_len), log_pos=lp, sink_local=sl).detach()
                ef_dev = ef.to(device=ids.device, dtype=torch.float32) if ef is not None else None
                out_e = M.dyn_logits_from_h_static(
                    em.lm_head.weight.detach().float(), he, ids, w_tgt, w_np, reset_np,
                    ef_dev, cfg, bij_lut=bij_lut,
                )
                M._logprob_mix_pair(out_r, out_e)
            out_r.sub_(math.log(1 + len(extra_models)))
        return h, out_r

    W_dt = Wh0.to(h.dtype)
    out_r = torch.empty((L, V), dtype=torch.float32, device=ids.device)
    for i in range(0, L, 4096):
        out_r[i : i + 4096] = (h[i : i + 4096] @ W_dt.t()).float()
    if has_ens:
        for i in range(0, L, 4096):
            s0 = slice(i, i + 4096)
            out_r[s0] = out_r[s0] - torch.logsumexp(out_r[s0], dim=-1, keepdim=True)
        for em, _ in extra_models:
            he = em.hidden(ids, cos, sin, dk, cu, max(1, max_len), log_pos=lp, sink_local=sl).detach()
            We_dt = em.lm_head.weight.detach().to(he.dtype)
            out_e = torch.empty((L, V), dtype=torch.float32, device=ids.device)
            for i in range(0, L, 4096):
                out_e[i : i + 4096] = (he[i : i + 4096] @ We_dt.t()).float()
            M._logprob_mix_pair(out_r, out_e)
        out_r.sub_(math.log(1 + len(extra_models)))
    return h, out_r


def _allreduce_grads(module: torch.nn.Module, world: int):
    if world <= 1 or not dist.is_initialized():
        return
    params = [p for p in module.parameters() if p.requires_grad]
    if not params:
        return
    flat_parts = [
        p.grad.flatten() if p.grad is not None else torch.zeros(p.numel(), dtype=p.dtype, device=p.device)
        for p in params
    ]
    flat_g = torch.cat(flat_parts)
    dist.all_reduce(flat_g)
    flat_g.div_(float(world))
    off_g = 0
    for p in params:
        n_p = p.numel()
        g_slice = flat_g[off_g : off_g + n_p].view_as(p)
        if p.grad is None:
            p.grad = g_slice.clone()
        else:
            p.grad.copy_(g_slice)
        off_g += n_p


def fit_five_view_pointer(
    model: M.MHGAU,
    ctok: M.CopyTikTok,
    toks: np.ndarray,
    cats: np.ndarray,
    offs: np.ndarray,
    rank: int,
    world: int,
    seed: int,
    holdout_docs: set[int] | list[int],
    out_dir: str,
    unseen_fit_docs: list[int] | None = None,
    extra_exclude_docs: set[int] | list[int] | None = None,
    dyn_cfg: dict | None = None,
    head_fisher: torch.Tensor | None = None,
    bij_lut: torch.Tensor | None = None,
    extra_models: list | None = None,
    n_train_iters: int = 160,
    min_gain_bpb: float = 0.00010,
    force_enable: bool = False,
):
    """Two-phase `FiveViewSessionPointer` fitting stacked on Stage P1 (`Conj3TSDynEval` / ensemble):
      - Phase A (`0 .. 0.75 * N`): train full `proj + scorer + gate` across all `~3,350` repos.
      - Phase B (`0.75 * N .. N`): freeze `proj` (`D -> 32`) and calibrate `scorer + gate + temp`
        on `unseen_fit_docs` (`0` trunk epochs) so multi-epoch memorization never under-gates copy mass.
      - Validation: evaluate on disjoint `holdout_docs` (`0` trunk epochs, `0` pointer epochs).
    """
    t0 = time.perf_counter()
    device = model.embed.weight.device
    dim = int(model.c["hidden"])
    T = int(model.c["seq_len"])
    V = int(model.c["vocab"])
    bos_align = bool(model.c.get("bos_align", False))
    eff_bos = int(ctok.bos_id) if (bos_align and ctok.bos_id is not None) else None
    bos_arg = int(eff_bos) if eff_bos is not None else -1
    eos_id = int(ctok.eos_id)

    keys_lut, emissions = build_pointer_tables(ctok, V)
    head = FiveViewSessionPointer(dim, keys_lut, emissions).to(device)
    if world > 1 and dist.is_initialized():
        for p in head.parameters():
            dist.broadcast(p.data, src=0)

    optim = torch.optim.AdamW(
        head.parameters(), lr=0.0022, weight_decay=0.006, fused=(device.type == "cuda")
    )
    rope = M.rope_tables(T, int(model.c["rope_dim"]), float(model.c["rope_theta"]), device)
    role_tbl = M.build_vocab_role_tables(ctok, V, model.c.get("bos_id", M.BOS_ID), eos_id)
    tc_en = ctok.token_to_id("<tool_call>")
    tc_ex = ctok.token_to_id("</tool_call>")
    et_id = ctok.token_to_id("<|eot_id|>")
    enter_id = int(tc_en) if tc_en is not None else -1
    leave_id = int(tc_ex) if tc_ex is not None else -1
    eot_id = int(et_id) if et_id is not None else -1

    n_docs = int(len(offs))
    doc_lens = (offs[:, 1] - offs[:, 0]).astype(np.int64, copy=False) if n_docs > 0 else np.zeros(0, dtype=np.int64)
    val_sorted = sorted(
        (int(d) for d in holdout_docs if 0 <= int(d) < n_docs and int(doc_lens[int(d)]) >= 8),
        key=lambda d: (-int(doc_lens[d]), d),
    )
    val_set = set(val_sorted)
    ufit_sorted = sorted(
        int(d) for d in (unseen_fit_docs or [])
        if 0 <= int(d) < n_docs and int(d) not in val_set and int(doc_lens[int(d)]) >= 16
    )
    excluded = val_set | set(ufit_sorted) | set(int(d) for d in (extra_exclude_docs or []))
    train_pool = np.asarray(
        [d for d in range(n_docs) if d not in excluded and int(doc_lens[d]) >= 16],
        dtype=np.int64,
    )
    if len(train_pool) == 0:
        train_pool = np.asarray([d for d in range(n_docs) if int(doc_lens[d]) >= 8], dtype=np.int64)
    if len(train_pool) == 0:
        return None, {"enabled": False, "reason": "no_valid_docs"}
    fallback_doc = int(train_pool[int(np.argmax(doc_lens[train_pool]))])
    if len(val_sorted) == 0:
        val_sorted = [fallback_doc]
    ufit_arr = np.asarray(ufit_sorted, dtype=np.int64)
    has_unseen_phase_b = len(ufit_arr) >= 16 and int(n_train_iters) >= 16

    val_docs = val_sorted[rank::world]
    rng = np.random.default_rng((int(seed), 43210, int(rank)))
    lr_drop_it = max(1, int(round(0.75 * n_train_iters)))
    stats = torch.zeros(4, dtype=torch.float64, device=device)
    W_static = model.lm_head.weight.detach().to(model.embed.weight.dtype)

    total_iters = int(n_train_iters) + len(val_docs)
    for it in range(total_iters):
        is_train = it < int(n_train_iters)
        if is_train:
            if it == lr_drop_it:
                optim.param_groups[0]["lr"] = 0.00065
                if has_unseen_phase_b:
                    for mod_p in (head.key, head.valkey, head.query, head.controls[0]):
                        mod_p.requires_grad_(False)
                        for p in mod_p.parameters():
                            p.grad = None
            if it >= lr_drop_it and has_unseen_phase_b:
                doc = int(rng.choice(ufit_arr))
            elif len(ufit_arr) >= 8 and float(rng.random()) < 0.20:
                doc = int(rng.choice(ufit_arr))
            else:
                doc = int(rng.choice(train_pool))
        else:
            doc = int(val_docs[it - int(n_train_iters)])

        if doc < 0 or doc >= len(offs) or (int(offs[doc, 1]) - int(offs[doc, 0])) < 8:
            if not is_train:
                continue
            doc = fallback_doc
        d_lo, d_hi = int(offs[doc, 0]), int(offs[doc, 1])
        d_len = d_hi - d_lo

        if is_train:
            span = max(1, d_len - T + 1)
            lo = d_lo + int(rng.integers(span))
            hi = min(d_hi, lo + T)
        else:
            hi = d_hi
            lo = max(d_lo, hi - T)

        ids_np, tags_np = _extract_bos_aligned_slice(toks, cats, lo, hi, ctok.bos_id, bos_align, eos_id=eos_id)
        if ids_np is None or len(ids_np) < 8:
            if not is_train:
                continue
            fb_lo, fb_hi = int(offs[fallback_doc, 0]), int(offs[fallback_doc, 1])
            ids_np, tags_np = _extract_bos_aligned_slice(
                toks, cats, fb_lo, min(fb_hi, fb_lo + T), ctok.bos_id, bos_align, eos_id=eos_id
            )

        ids = torch.from_numpy(ids_np).to(device=device, dtype=torch.long)
        h, out_stage1 = compute_stage1_window_state(
            model, ids, ids_np.tolist(), rope, eos_id, eff_bos, eot_id, role_tbl,
            dyn_cfg=dyn_cfg, head_fisher=head_fisher, bij_lut=bij_lut,
            extra_models=extra_models, need_dense_logits=False,
        )

        call_ix_gpu = call_positions(ids, enter_id, leave_id, eot_id, eos=eos_id, bos=bos_arg)
        call_ix_np = call_ix_gpu.cpu().numpy()
        call_ix_np = call_ix_np[call_ix_np < (len(ids_np) - 1)]
        arg_mask = (tags_np == 6) | (tags_np == 7)
        if len(call_ix_np) > 0:
            arg_call_np = call_ix_np[arg_mask[call_ix_np]]
            qi = arg_call_np if len(arg_call_np) > 0 else call_ix_np
        else:
            qi = np.flatnonzero(arg_mask)
        if len(qi) == 0:
            if not is_train:
                continue
            qi = np.arange(len(ids_np) - 1, dtype=np.int64)

        if is_train:
            head.train()
            for _ in range(3):
                ix_np = rng.choice(qi, size=128, replace=(len(qi) < 128))
                ix = torch.from_numpy(ix_np.astype(np.int64)).to(device)
                if out_stage1 is not None:
                    lm = out_stage1.index_select(0, ix)
                else:
                    lm = (h.index_select(0, ix) @ W_static.t()).float()
                tgt = ids.index_select(0, ix + 1)
                with torch.enable_grad():
                    state = head.prepare(ids, h, eos_id=eos_id, bos_id=bos_arg)
                    nll, base = head(ids, h, ix, lm, state, target=tgt)
                    loss = nll.mean()
                optim.zero_grad(set_to_none=True)
                loss.backward()
                _allreduce_grads(head, world)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in head.parameters() if p.requires_grad], 2.0
                )
                optim.step()
        else:
            head.eval()
            with torch.no_grad():
                state = head.prepare(ids, h, eos_id=eos_id, bos_id=bos_arg)
                all_q = torch.from_numpy(qi.astype(np.int64)).to(device)
                for q_chunk in all_q.split(128):
                    nq = int(q_chunk.numel())
                    if nq == 0:
                        continue
                    q_pad = F.pad(q_chunk, (0, 128 - nq))
                    if out_stage1 is not None:
                        lm = out_stage1.index_select(0, q_pad)
                    else:
                        lm = (h.index_select(0, q_pad) @ W_static.t()).float()
                    tgt_pad = ids.index_select(0, (q_pad + 1).clamp_max(len(ids) - 1))
                    nll, base = head(ids, h, q_pad, lm, state, target=tgt_pad)
                    nll_v = nll[:nq].double()
                    base_v = base[:nq].double()
                    tgt_cpu = tgt_pad[:nq].cpu().numpy()
                    nb = float(ctok.pb_lens[tgt_cpu].sum())
                    stats[0] += nll_v.sum()
                    stats[1] += base_v.sum()
                    stats[2] += float(nq)
                    stats[3] += nb

        if is_train and (it % 32 == 0 or it == n_train_iters - 1) and rank == 0 and n_train_iters >= 8:
            print(
                f"[pointer] iter={it+1}/{n_train_iters} nll={float(nll.detach().mean().item()):.4f} "
                f"base={float(base.detach().mean().item()):.4f} dt={time.perf_counter()-t0:.2f}s",
                flush=True,
            )

    for mod_p in (head.key, head.valkey, head.query, head.controls[0]):
        mod_p.requires_grad_(True)
    if world > 1 and dist.is_initialized():
        dist.all_reduce(stats)

    nll_sum, base_sum, n_tok, n_bytes = [float(x) for x in stats.tolist()]
    ln2_bytes = max(1.0, n_bytes * math.log(2.0))
    stage1_bpb = base_sum / ln2_bytes
    pointer_bpb = nll_sum / ln2_bytes
    gain_bpb = stage1_bpb - pointer_bpb
    enabled = bool(force_enable or (n_bytes >= 64.0 and gain_bpb >= float(min_gain_bpb)))

    head.eval()
    if rank == 0:
        os.makedirs(out_dir, exist_ok=True)
        if enabled:
            torch.save(head.state_dict(), os.path.join(out_dir, "pointer.pt"))
        print(
            f"[pointer holdout] stage1_bpb={stage1_bpb:.6f} pointer_bpb={pointer_bpb:.6f} "
            f"gain={gain_bpb:+.6f} tokens={int(n_tok)} bytes={int(n_bytes)} "
            f"unseen_phase_b={has_unseen_phase_b} enabled={enabled} dt={time.perf_counter()-t0:.2f}s",
            flush=True,
        )

    info = {
        "enabled": enabled,
        "stage1_bpb": round(stage1_bpb, 6),
        "pointer_bpb": round(pointer_bpb, 6),
        "gain_bpb": round(gain_bpb, 6),
        "tokens": int(n_tok),
        "bytes": int(n_bytes),
        "unseen_phase_b": bool(has_unseen_phase_b),
        "fit_s": round(time.perf_counter() - t0, 2),
    }
    return (head if enabled else None), info


def _closed_form_render_bonus_nll(
    bonus_net: RenderedSpanBonus,
    feats_en: torch.Tensor,
    lp_cand: torch.Tensor,
    base_nll: torch.Tensor,
    hit_mask: torch.Tensor,
) -> torch.Tensor:
    """Exact $O(K)$ per-token NLL matching `log_softmax(apply_render_bonus_1d)` to machine precision."""
    b = bonus_net(feats_en)  # [N, K]
    good = feats_en[:, :, 0] != 0.0
    added = torch.where(good, b, torch.full_like(b, float("-inf")))
    log_z = torch.logaddexp(
        torch.zeros((feats_en.shape[0],), dtype=torch.float32, device=feats_en.device),
        torch.logsumexp(added, dim=-1),
    )
    has_hit = hit_mask.any(dim=-1)
    if bool(has_hit.any()):
        upd_cand = torch.logaddexp(lp_cand, b)
        hit_lp = torch.where(hit_mask, upd_cand, torch.zeros_like(upd_cand)).sum(dim=-1)
        new_unnorm_lp = torch.where(has_hit, hit_lp, -base_nll)
    else:
        new_unnorm_lp = -base_nll
    return log_z - new_unnorm_lp


def fit_rendered_span_bonus(
    model: M.MHGAU,
    ctok: M.CopyTikTok,
    toks: np.ndarray,
    cats: np.ndarray,
    offs: np.ndarray,
    rank: int,
    world: int,
    seed: int,
    fit_docs: list[int],
    val_docs: list[int],
    out_dir: str,
    pointer=None,
    dyn_cfg: dict | None = None,
    head_fisher: torch.Tensor | None = None,
    bij_lut: torch.Tensor | None = None,
    extra_models: list | None = None,
    n_steps: int = 160,
    min_gain_bpb: float = 0.00008,
):
    """Fit `RenderedSpanBonus` (685 params) stacked on Stage P1 + Stage P2 using unseen-repo docs."""
    t0 = time.perf_counter()
    device = model.embed.weight.device
    T = int(model.c["seq_len"])
    V = int(model.c["vocab"])
    bos_align = bool(model.c.get("bos_align", False))
    eff_bos = int(ctok.bos_id) if (bos_align and ctok.bos_id is not None) else None
    bos_arg = int(eff_bos) if eff_bos is not None else -1
    eos_id = int(ctok.eos_id)
    tc_en = ctok.token_to_id("<tool_call>")
    tc_ex = ctok.token_to_id("</tool_call>")
    et_id = ctok.token_to_id("<|eot_id|>")
    enter_id = int(tc_en) if tc_en is not None else -1
    leave_id = int(tc_ex) if tc_ex is not None else -1
    eot_id = int(et_id) if et_id is not None else -1

    n_docs = len(offs)
    val_clean = sorted(int(d) for d in val_docs if 0 <= int(d) < n_docs)
    fit_clean = sorted(int(d) for d in fit_docs if 0 <= int(d) < n_docs and int(d) not in set(val_clean))
    if len(fit_clean) < 4:
        fallback = sorted(set(range(n_docs)) - set(val_clean))
        fit_clean = fallback[: min(32, len(fallback))]
    if not fit_clean or not val_clean:
        return None, {"enabled": False, "reason": "no_fit_or_val_docs"}

    rope = M.rope_tables(T, int(model.c["rope_dim"]), float(model.c["rope_theta"]), device)
    role_tbl = M.build_vocab_role_tables(ctok, V, model.c.get("bos_id", M.BOS_ID), eos_id)

    def _collect_pack(doc_list: list[int]):
        f_list, lp_list, bnll_list, hit_list = [], [], [], []
        extra_base_nll = 0.0
        tot_arg_bytes = 0.0
        tot_arg_toks = 0
        ordered_docs = sorted(
            doc_list,
            key=lambda d: (-(int(offs[d, 1]) - int(offs[d, 0])), int(d)),
        )
        for doc in ordered_docs[rank::world]:
            d_lo, d_hi = int(offs[doc, 0]), int(offs[doc, 1])
            if d_hi - d_lo < 8:
                continue
            hi = d_hi
            lo = max(d_lo, hi - T)
            ids_np, tags_np = _extract_bos_aligned_slice(toks, cats, lo, hi, ctok.bos_id, bos_align, eos_id=eos_id)
            if ids_np is None or len(ids_np) < 8:
                continue
            arg_mask = (tags_np == 6) | (tags_np == 7)
            if not arg_mask.any():
                continue

            ids_list = ids_np.tolist()
            ids = torch.from_numpy(ids_np).to(device=device, dtype=torch.long)
            with torch.no_grad():
                h, out_1d = compute_stage1_window_state(
                    model, ids, ids_list, rope, eos_id, eff_bos, eot_id, role_tbl,
                    dyn_cfg=dyn_cfg, head_fisher=head_fisher, bij_lut=bij_lut,
                    extra_models=extra_models, need_dense_logits=True,
                )
                if pointer is not None and enter_id >= 0:
                    all_ix = call_positions(ids, enter_id, leave_id, eot_id, eos=eos_id, bos=bos_arg)
                    if all_ix.numel() > 0:
                        st = pointer.prepare(ids, h, eos_id=eos_id, bos_id=bos_arg)
                        for ix in all_ix.split(128):
                            n_ix = int(ix.numel())
                            if n_ix > 0:
                                ix_pad = F.pad(ix, (0, 128 - n_ix))
                                out_1d[ix] = pointer(ids, h, ix_pad, out_1d.index_select(0, ix_pad), st)[:n_ix]

                all_arg_q = np.flatnonzero(arg_mask)
                all_arg_q = all_arg_q[all_arg_q < (len(ids_np) - 1)]
                if len(all_arg_q) == 0:
                    continue
                tgt_all_np = ids_np[all_arg_q + 1]
                tot_arg_bytes += float(ctok.pb_lens[tgt_all_np].sum())
                tot_arg_toks += int(len(all_arg_q))

                qpos_np, cands_np, feats_np = extract_render_candidates(ids_list, ctok)
                if len(qpos_np) > 0:
                    in_lim = qpos_np < (len(ids_np) - 1)
                    keep = in_lim.copy()
                    keep[in_lim] = arg_mask[qpos_np[in_lim]]
                else:
                    keep = np.zeros(0, dtype=bool)

                cand_arg_set = set(int(x) for x in qpos_np[keep]) if keep.any() else set()
                non_cand_q = np.asarray([q for q in all_arg_q if int(q) not in cand_arg_set], dtype=np.int64)
                if len(non_cand_q) > 0:
                    nq_t = torch.from_numpy(non_cand_q).to(device=device, dtype=torch.long)
                    ntgt_t = ids.index_select(0, nq_t + 1)
                    nrows = out_1d.index_select(0, nq_t)
                    extra_base_nll += float(
                        (torch.logsumexp(nrows, dim=-1) - nrows.gather(1, ntgt_t[:, None])[:, 0]).double().sum().item()
                    )

                if keep.any():
                    q_k = torch.from_numpy(qpos_np[keep]).to(device=device, dtype=torch.long)
                    c_k = torch.from_numpy(cands_np[keep]).to(device=device, dtype=torch.long)
                    f_k = torch.from_numpy(feats_np[keep]).to(device=device, dtype=torch.float32)
                    tgt_k = ids.index_select(0, q_k + 1)
                    rows_k = out_1d.index_select(0, q_k)
                    f_en, lse_k, lp_k = enrich_render_features(rows_k, c_k, f_k)
                    bnll_k = lse_k[:, 0] - rows_k.gather(1, tgt_k[:, None])[:, 0]
                    good_k = f_k[:, :, 0] != 0.0
                    hit_k = good_k & (c_k == tgt_k[:, None])
                    f_list.append(f_en)
                    lp_list.append(lp_k)
                    bnll_list.append(bnll_k)
                    hit_list.append(hit_k)

        if f_list:
            pack = (
                torch.cat(f_list, dim=0),
                torch.cat(lp_list, dim=0),
                torch.cat(bnll_list, dim=0),
                torch.cat(hit_list, dim=0),
                extra_base_nll,
                tot_arg_bytes,
                tot_arg_toks,
            )
        else:
            pack = (
                torch.empty((0, K_CANDS, 17), dtype=torch.float32, device=device),
                torch.empty((0, K_CANDS), dtype=torch.float32, device=device),
                torch.empty((0,), dtype=torch.float32, device=device),
                torch.empty((0, K_CANDS), dtype=torch.bool, device=device),
                extra_base_nll,
                tot_arg_bytes,
                tot_arg_toks,
            )
        return pack

    tr_f, tr_lp, tr_bnll, tr_hit, _, _, _ = _collect_pack(fit_clean)
    va_f, va_lp, va_bnll, va_hit, va_extra_nll, va_bytes, va_toks = _collect_pack(val_clean)

    cnt_t = torch.tensor([float(tr_f.shape[0]), float(va_f.shape[0]), float(va_bytes)], dtype=torch.float64, device=device)
    if world > 1 and dist.is_initialized():
        dist.all_reduce(cnt_t)
    tot_tr_rows, tot_va_rows, tot_va_bytes = [float(x) for x in cnt_t.tolist()]
    if tot_tr_rows < 16.0 or tot_va_rows < 4.0 or tot_va_bytes < 64.0:
        return None, {"enabled": False, "reason": "insufficient_render_candidates", "tr_rows": int(tot_tr_rows)}

    torch.manual_seed(int(seed) + 9191)
    bonus_net = RenderedSpanBonus().to(device)
    if world > 1 and dist.is_initialized():
        for p in bonus_net.parameters():
            dist.broadcast(p.data, src=0)

    opt = torch.optim.AdamW(bonus_net.parameters(), lr=0.006, weight_decay=0.01)
    bonus_net.train()
    for step_i in range(int(n_steps)):
        if step_i == int(0.70 * n_steps):
            opt.param_groups[0]["lr"] = 0.0018
        opt.zero_grad(set_to_none=True)
        if tr_f.shape[0] > 0:
            nll_vec = _closed_form_render_bonus_nll(bonus_net, tr_f, tr_lp, tr_bnll, tr_hit)
            loss = nll_vec.mean()
        else:
            loss = sum(p.sum() * 0.0 for p in bonus_net.parameters())
        loss.backward()
        _allreduce_grads(bonus_net, world)
        torch.nn.utils.clip_grad_norm_(bonus_net.parameters(), 2.0)
        opt.step()

    bonus_net.eval()
    with torch.no_grad():
        local_base_nll = va_extra_nll + (float(va_bnll.double().sum().item()) if va_bnll.numel() > 0 else 0.0)
        if va_f.shape[0] > 0:
            va_after = _closed_form_render_bonus_nll(bonus_net, va_f, va_lp, va_bnll, va_hit)
            local_rb_nll = va_extra_nll + float(va_after.double().sum().item())
        else:
            local_rb_nll = local_base_nll

    eval_t = torch.tensor([local_base_nll, local_rb_nll, float(va_bytes), float(va_toks)], dtype=torch.float64, device=device)
    if world > 1 and dist.is_initialized():
        dist.all_reduce(eval_t)
    sum_base, sum_rb, sum_bytes, sum_toks = [float(x) for x in eval_t.tolist()]
    ln2_b = max(1.0, sum_bytes * math.log(2.0))
    base_bpb = sum_base / ln2_b
    rb_bpb = sum_rb / ln2_b
    gain_bpb = base_bpb - rb_bpb
    enabled = bool(gain_bpb >= float(min_gain_bpb))

    if rank == 0:
        os.makedirs(out_dir, exist_ok=True)
        if enabled:
            torch.save(bonus_net.state_dict(), os.path.join(out_dir, "render_bonus.pt"))
        print(
            f"[render bonus holdout] stage2_bpb={base_bpb:.6f} rb_bpb={rb_bpb:.6f} "
            f"gain={gain_bpb:+.6f} cand_rows={int(tot_va_rows)} bytes={int(sum_bytes)} "
            f"enabled={enabled} dt={time.perf_counter()-t0:.2f}s",
            flush=True,
        )

    info = {
        "enabled": enabled,
        "stage2_bpb": round(base_bpb, 6),
        "rb_bpb": round(rb_bpb, 6),
        "gain_bpb": round(gain_bpb, 6),
        "train_cand_rows": int(tot_tr_rows),
        "val_cand_rows": int(tot_va_rows),
        "bytes": int(sum_bytes),
        "tokens": int(sum_toks),
        "fit_s": round(time.perf_counter() - t0, 2),
    }
    return (bonus_net if enabled else None), info
