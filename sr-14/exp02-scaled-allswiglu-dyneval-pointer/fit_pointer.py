"""Distributed post-hoc fitting of 2-Head 8-Order `SessionPointer` + out-of-fold `CorpusNGram`
on `/data/train` sessions, with paired holdout gating (`dense -> +PPM* -> +Pointer -> +CorpusNGram`).
"""
import math
import os

import numpy as np
import torch
import torch.distributed as dist

from corpus_ngram import build_corpus_ngram
import model as M
from pointer import SessionPointer, tables


def fit(
    model,
    ctok,
    toks,
    cats,
    offs,
    tagger,
    rank,
    world,
    seed,
    holdout,
    out,
    smoke_mode=False,
    use_corpus_ngram=True,
):
    device = model.embed.weight.device
    dim = int(model.c["hidden"])
    T = int(model.c["seq_len"])
    bos_align = bool(model.c.get("use_bos_align", False))
    bos_id = int(ctok.bos_id)
    eos_id = int(ctok.eos_id)
    et_tok = ctok.token_to_id("<|eot_id|>")
    et = -1 if et_tok is None else int(et_tok)

    holdout_list = sorted(int(x) for x in holdout) if holdout else [0]
    if smoke_mode:
        holdout_list = holdout_list[: max(1, min(2, len(holdout_list)))]
    val = holdout_list[rank::world]

    avail_train = sorted(set(range(len(offs))) - set(holdout_list))
    if not avail_train:
        avail_train = list(range(len(offs)))

    # Deterministically partition `avail_train` into `ptr_fit_pool` (excluded from `CorpusNGram`) and `ngram_pool`
    rng_split = np.random.default_rng((seed, 98765))
    perm_avail = rng_split.permutation(np.asarray(avail_train, dtype=np.int64))
    if len(perm_avail) >= 16:
        n_ptr_pool = max(8, min(1600, len(perm_avail) // 4))
        ptr_fit_docs = perm_avail[:n_ptr_pool]
    else:
        ptr_fit_docs = perm_avail

    ng_mod = None
    ng_build_info = {"enabled": False}
    if use_corpus_ngram and len(avail_train) >= 4:
        excl_ng = set(holdout_list) | set(int(x) for x in ptr_fit_docs.tolist())
        if len(excl_ng) >= len(offs):
            excl_ng = set(holdout_list)
        ng_mod, ng_build_info = build_corpus_ngram(
            toks=toks,
            cats=cats,
            offs=offs,
            bos_id=bos_id,
            eos_id=eos_id,
            vocab_size=int(ctok.vocab_size),
            exclude_docs=excl_ng,
            device=device,
            rank=rank,
            world=world,
            smoke_mode=smoke_mode,
        )
        if rank == 0:
            print(f"[corpus_ngram build] {ng_build_info}", flush=True)

    can_np, _, gut_np, gnl_np = M.build_escape_forward_lut(ctok, ctok.vocab_size)
    head = SessionPointer(dim, *tables(ctok, can_np, gut_np, gnl_np)).to(device)
    if world > 1:
        for p in head.parameters():
            dist.broadcast(p.data, src=0)

    optim = torch.optim.AdamW(head.parameters(), lr=0.002, weight_decay=0.006, fused=(device.type == "cuda"))
    rope = M.rope_tables(T, int(model.c.get("rope_dim", model.c["head_dim"] // 2)), model.c["rope_theta"], device)

    rng = np.random.default_rng((seed, 4321, rank))
    train_docs = ptr_fit_docs if len(ptr_fit_docs) > 0 else np.asarray(avail_train, dtype=np.int64)

    n_train_iters = 4 if smoke_mode else 192
    n_train_rnd = 1 if smoke_mode else 4
    n_val_rnd = 1 if smoke_mode else 5
    # stats: [ptr_ng_nll, ptr_only_nll, ppm_nll, dense_nll, count_toks, count_bytes]
    stats = torch.zeros(6, dtype=torch.float64, device=device)

    for it in range(n_train_iters + len(val)):
        is_train = it < n_train_iters
        doc = int(rng.choice(train_docs)) if is_train else int(val[it - n_train_iters])
        doc_lo, doc_hi = int(offs[doc, 0]), int(offs[doc, 1])
        lo = doc_lo + int(rng.integers(max(1, doc_hi - doc_lo - T + 1)))
        prep = bool(bos_align and lo > doc_lo and T >= 4)
        span_cap = (T - 1) if prep else T
        hi = min(doc_hi, lo + span_cap)
        if hi - lo < 2:
            doc_lo, doc_hi = int(offs[0, 0]), int(offs[0, 1])
            lo, prep = doc_lo, False
            hi = min(doc_hi, lo + T)

        raw_np = np.array(toks[lo:hi], dtype=np.int64)
        tags_raw = np.asarray(cats[lo + 1 : hi], dtype=np.uint8) & 0x0F
        if prep:
            ids_np = np.empty(len(raw_np) + 1, dtype=np.int64)
            ids_np[0] = bos_id
            ids_np[1:] = raw_np
            qi = np.flatnonzero((tags_raw == 6) | (tags_raw == 7)) + 1
        else:
            ids_np = raw_np
            qi = np.flatnonzero((tags_raw == 6) | (tags_raw == 7))
        if len(qi) == 0:
            qi = np.arange(1 if prep else 0, max(1, len(ids_np) - 1))

        ids = torch.from_numpy(ids_np).to(device)
        with torch.no_grad():
            cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], eos_id)
            sink_l = (~dk) | (ids == et) if et >= 0 else (~dk)
            h, cand_ids, cand_delta = model.forward_backbone(
                ids,
                rope[0][pos],
                rope[1][pos],
                dk,
                cu,
                len(ids),
                log_pos=torch.log1p(pos.float() / 16.0),
                sink_local=sink_l,
            )
            h = h.detach()
            if cand_ids is not None:
                cand_ids = cand_ids.detach()
                cand_delta = cand_delta.detach()
            W = model.lm_head.weight.to(h.dtype)

        val_state_ng = None
        val_state_no_ng = None
        if not is_train:
            with torch.no_grad():
                val_state_ng = head.prepare(ids, h, corpus_ngram=ng_mod)
                val_state_no_ng = (
                    val_state_ng[:5] + (None,)
                    if ng_mod is not None
                    else val_state_ng
                )

        n_rnd = n_train_rnd if is_train else n_val_rnd
        q_batch = min(32 if smoke_mode else 128, max(1, len(qi)))
        for _ in range(n_rnd):
            ix = torch.tensor(rng.choice(qi, size=q_batch, replace=(len(qi) < q_batch)), device=device, dtype=torch.long)
            tgt = ids[ix + 1]
            with torch.no_grad():
                lm_dense = (h[ix] @ W.T).float()
                if cand_ids is not None and cand_delta is not None:
                    lm = lm_dense.clone()
                    lm.scatter_add_(1, cand_ids[ix].clamp(min=0), cand_delta[ix].float())
                else:
                    lm = lm_dense
                if not is_train:
                    dense_nll = torch.nn.functional.cross_entropy(lm_dense, tgt, reduction="sum")

            with torch.set_grad_enabled(is_train):
                state = head.prepare(ids, h, corpus_ngram=ng_mod) if is_train else val_state_ng
                nll_ng, base_ppm = head(ids, h, ix, lm, state, tgt, corpus_ngram=ng_mod)

            if is_train:
                optim.zero_grad(set_to_none=True)
                nll_ng.mean().backward()
                if world > 1:
                    grad = torch.cat([p.grad.flatten() for p in head.parameters()])
                    dist.all_reduce(grad)
                    grad.div_(world)
                    for p, g in zip(head.parameters(), grad.split([p.numel() for p in head.parameters()])):
                        p.grad.copy_(g.view_as(p))
                torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
                if it == (n_train_iters * 3) // 4:
                    optim.param_groups[0]["lr"] = 0.00065
                optim.step()
            else:
                with torch.no_grad():
                    if ng_mod is not None:
                        nll_only, _ = head(ids, h, ix, lm, val_state_no_ng, tgt, corpus_ngram=None)
                    else:
                        nll_only = nll_ng
                b_cnt = float(ctok.pb_lens[tgt.cpu().numpy()].sum())
                stats[0] += float(nll_ng.double().sum().item())
                stats[1] += float(nll_only.double().sum().item())
                stats[2] += float(base_ppm.double().sum().item())
                stats[3] += float(dense_nll.double().item())
                stats[4] += float(nll_ng.numel())
                stats[5] += b_cnt

        if is_train and (it % 48 == 0) and rank == 0:
            print(
                f"[pointer] doc_iter={it} mean_nll={float(nll_ng.detach().mean()):.4f} base_ppm={float(base_ppm.detach().mean()):.4f}",
                flush=True,
            )

    if world > 1:
        dist.all_reduce(stats)
    ln2 = math.log(2.0)
    tot_b = max(1.0, float(stats[5].item()))
    bpb_ng = float(stats[0].item()) / tot_b / ln2
    bpb_only = float(stats[1].item()) / tot_b / ln2
    bpb_ppm = float(stats[2].item()) / tot_b / ln2
    bpb_dense = float(stats[3].item()) / tot_b / ln2
    keep_ng = bool(ng_mod is not None and (bpb_ng < bpb_only - 1e-6))
    if not keep_ng:
        ng_mod = None

    ptr_info = {
        "tokens": int(round(float(stats[4].item()))),
        "bytes": int(round(float(stats[5].item()))),
        "dense_trunk_bpb": round(bpb_dense, 6),
        "trunk_plus_ppm_bpb": round(bpb_ppm, 6),
        "plus_pointer_only_bpb": round(bpb_only, 6),
        "plus_pointer_ngram_bpb": round(bpb_ng, 6),
        "ppm_gain_bpb": round(bpb_dense - bpb_ppm, 6),
        "pointer_gain_bpb": round(bpb_ppm - bpb_only, 6),
        "ngram_gain_bpb": round(bpb_only - bpb_ng, 6),
        "ngram_enabled": keep_ng,
        "ngram_build": ng_build_info,
    }
    if rank == 0:
        os.makedirs(out, exist_ok=True)
        print(f"[pointer holdout ablation] {ptr_info}", flush=True)
        torch.save(head.state_dict(), os.path.join(out, "pointer.pt"))
        ng_path = os.path.join(out, "corpus_ngram.pt")
        if keep_ng and ng_mod is not None:
            torch.save(ng_mod.state_dict(), ng_path)
        elif os.path.exists(ng_path):
            os.remove(ng_path)

    return head.eval(), ng_mod, ptr_info
