"""Exact distributed unseen-repo trunk `tool_args` BPB evaluator (`eval_trunk_bpb` & `eval_trunk_bpb_breakdown`)."""
import math
import numpy as np
import torch
import torch.distributed as dist

import model as M


def _run_trunk_hidden(model, ids_np: np.ndarray, eos_id: int, eot_id, rope, device: torch.device):
    ids = torch.from_numpy(ids_np).to(device)
    if str(model.c.get("arch", "")) == "inkling2" or isinstance(model, M.Inkling2Mini):
        cu, mx = M.doc_boundaries(ids[None], eos_id)
        h = model.hidden(ids, cu, mx)
    else:
        cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], eos_id)
        sl = (~dk) | (ids == eot_id) if (eot_id is not None and eot_id >= 0) else (~dk)
        h = model.hidden(
            ids, rope[0][pos], rope[1][pos], dk, cu, len(ids),
            log_pos=torch.log1p(pos.float() * (1.0 / 16.0)),
            sink_local=sl,
        )
    return ids, h


@torch.no_grad()
def eval_trunk_bpb(model, ctok, toks, cats, offs, val_docs, rank: int, world: int) -> tuple[float, int]:
    """Exact distributed unseen-repo `tool_args` BPB (`cats in {6, 7}`) in ~0.35s on 8xH100."""
    device = model.embed.weight.device
    T = int(model.c["seq_len"])
    S = max(1, T // 2)
    is_inkling = str(model.c.get("arch", "")) == "inkling2" or isinstance(model, M.Inkling2Mini)
    rope = (
        None
        if is_inkling
        else M.rope_tables(T, int(model.c.get("rope_dim", model.c["head_dim"] // 2)), model.c["rope_theta"], device)
    )
    eot_id = ctok.token_to_id("<|eot_id|>")
    eos_id = int(ctok.eos_id)
    pb_lens = ctok.pb_lens
    W = model.effective_lm_head_weight()
    hb = getattr(model, "head_bias", None)
    hb_f = hb.detach().float() if hb is not None else None

    my_docs = list(val_docs)[rank::world]
    tot_nll = 0.0
    tot_bytes = 0
    for doc in my_docs:
        slo, shi = int(offs[doc, 0]), int(offs[doc, 1])
        has_eos = (shi > slo) and (int(toks[shi - 1]) == eos_id)
        shi_ne = shi - int(has_eos)
        n = shi_ne - slo
        if n < 2:
            continue
        lo, prev_hi = 0, 0
        while True:
            hi = min(n, lo + T)
            ids_np = np.asarray(toks[slo + lo : slo + hi], dtype=np.int64)
            cats_np = np.asarray(cats[slo + lo : slo + hi], dtype=np.uint8)
            score_from = max(1, prev_hi - lo)
            arg_mask = (cats_np[score_from:] == 6) | (cats_np[score_from:] == 7)
            if np.any(arg_mask):
                q_pos_np = np.flatnonzero(arg_mask) + (score_from - 1)
                ids, h = _run_trunk_hidden(model, ids_np, eos_id, eot_id, rope, device)
                q_ix = torch.from_numpy(q_pos_np).to(device=device, dtype=torch.long)
                tgt = ids.index_select(0, q_ix + 1)
                W_dt = W.to(h.dtype)
                for c0 in range(0, len(q_ix), 512):
                    qc = q_ix[c0 : c0 + 512]
                    tc = tgt[c0 : c0 + 512]
                    logits = (h.index_select(0, qc) @ W_dt.t()).float()
                    if hb_f is not None:
                        logits = logits + hb_f
                    lse = torch.logsumexp(logits, dim=-1)
                    nll = lse - logits.gather(1, tc[:, None])[:, 0]
                    tot_nll += float(nll.sum().item())
                tot_bytes += int(pb_lens[ids_np[q_pos_np + 1]].sum())
            if hi >= n:
                break
            prev_hi = hi
            lo += S

    stats = torch.tensor([tot_nll, float(tot_bytes)], dtype=torch.float64, device=device)
    if world > 1 and dist.is_initialized():
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    all_nll = float(stats[0].item())
    all_bytes = int(round(float(stats[1].item())))
    if all_bytes <= 0:
        return 99.0, 0
    return (all_nll / math.log(2.0)) / float(all_bytes), all_bytes


@torch.no_grad()
def eval_trunk_bpb_breakdown(model, ctok, toks, cats, offs, doc_list, rank: int, world: int) -> dict:
    """Exact distributed 32K sliding-window (`L=T, S=T//2`) `tool_args` BPB split into `total`, `synth` (cat=6), and `copy` (cat=7)."""
    was_train = model.training
    model.eval()
    try:
        device = model.embed.weight.device
        T = int(model.c["seq_len"])
        S = max(1, T // 2)
        is_inkling = str(model.c.get("arch", "")) == "inkling2" or isinstance(model, M.Inkling2Mini)
        rope = (
            None
            if is_inkling
            else M.rope_tables(T, int(model.c.get("rope_dim", model.c["head_dim"] // 2)), model.c["rope_theta"], device)
        )
        eot_id = ctok.token_to_id("<|eot_id|>")
        eos_id = int(ctok.eos_id)
        pb_lens = ctok.pb_lens
        W = model.effective_lm_head_weight()
        hb = getattr(model, "head_bias", None)
        hb_f = hb.detach().float() if hb is not None else None

        my_docs = list(doc_list)[rank::world]
        nll_6, bytes_6 = 0.0, 0
        nll_7, bytes_7 = 0.0, 0
        for doc in my_docs:
            slo, shi = int(offs[doc, 0]), int(offs[doc, 1])
            has_eos = (shi > slo) and (int(toks[shi - 1]) == eos_id)
            shi_ne = shi - int(has_eos)
            n = shi_ne - slo
            if n < 2:
                continue
            lo, prev_hi = 0, 0
            while True:
                hi = min(n, lo + T)
                ids_np = np.asarray(toks[slo + lo : slo + hi], dtype=np.int64)
                cats_np = np.asarray(cats[slo + lo : slo + hi], dtype=np.uint8)
                score_from = max(1, prev_hi - lo)
                c_sub = cats_np[score_from:]
                arg_mask = (c_sub == 6) | (c_sub == 7)
                if np.any(arg_mask):
                    q_pos_np = np.flatnonzero(arg_mask) + (score_from - 1)
                    c_tgt_np = cats_np[q_pos_np + 1]
                    b_tgt_np = pb_lens[ids_np[q_pos_np + 1]]
                    ids, h = _run_trunk_hidden(model, ids_np, eos_id, eot_id, rope, device)
                    q_ix = torch.from_numpy(q_pos_np).to(device=device, dtype=torch.long)
                    tgt = ids.index_select(0, q_ix + 1)
                    W_dt = W.to(h.dtype)
                    nll_parts = []
                    for c0 in range(0, len(q_ix), 512):
                        qc = q_ix[c0 : c0 + 512]
                        tc = tgt[c0 : c0 + 512]
                        logits = (h.index_select(0, qc) @ W_dt.t()).float()
                        if hb_f is not None:
                            logits = logits + hb_f
                        lse = torch.logsumexp(logits, dim=-1)
                        nll = lse - logits.gather(1, tc[:, None])[:, 0]
                        nll_parts.append(nll.cpu().numpy())
                    nll_np = np.concatenate(nll_parts) if nll_parts else np.zeros(0, dtype=np.float32)
                    is6 = (c_tgt_np == 6)
                    is7 = (c_tgt_np == 7)
                    nll_6 += float(nll_np[is6].sum())
                    bytes_6 += int(b_tgt_np[is6].sum())
                    nll_7 += float(nll_np[is7].sum())
                    bytes_7 += int(b_tgt_np[is7].sum())
                if hi >= n:
                    break
                prev_hi = hi
                lo += S

        stats = torch.tensor([nll_6, float(bytes_6), nll_7, float(bytes_7)], dtype=torch.float64, device=device)
        if world > 1 and dist.is_initialized():
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        all_n6, all_b6, all_n7, all_b7 = [float(x) for x in stats.tolist()]
        tot_b = int(round(all_b6 + all_b7))
        ln2 = math.log(2.0)
        tot_bpb = ((all_n6 + all_n7) / ln2) / float(max(1, tot_b)) if tot_b > 0 else 99.0
        syn_bpb = (all_n6 / ln2) / float(max(1.0, all_b6)) if all_b6 > 0 else 99.0
        cpy_bpb = (all_n7 / ln2) / float(max(1.0, all_b7)) if all_b7 > 0 else 99.0
        return {
            "bpb": round(tot_bpb, 6),
            "synth_bpb": round(syn_bpb, 6),
            "copy_bpb": round(cpy_bpb, 6),
            "bytes": tot_b,
        }
    finally:
        if was_train:
            model.train()
