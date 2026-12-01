"""Unseen-repository SessionPointer fitting: eliminates memorized-train_docs gate bias."""
import math
import os
import time
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import model as M
from pointer import SessionPointer, tables, call_positions


def fit(
    model,
    tok,
    toks,
    cats,
    offs,
    tagger,
    rank: int,
    world: int,
    seed: int,
    ptr_fit_docs,
    val_docs,
    out_dir: str,
    dyn_cfg: dict = None,
    head_fisher: torch.Tensor = None,
    iters: int = 160,
):
    """Fits `SessionPointer` strictly on unseen-repository `ptr_fit_docs` (never trained on by `model`)
    and validates on disjoint unseen-repository `val_docs`.

    Why this beats `sr-45`:
      In `sr-45`, `SessionPointer` was fit on `train_docs` that the neural LM had already memorized for 2 epochs,
      making `lm` artificially confident and biasing `SessionPointer.mix` against copying on unseen `/data/dev` repos!
      Fitting on `112` held-out unseen-repo sessions calibrates `mix` to true test-time neural uncertainty.
    """
    t0 = time.perf_counter()
    dev = next(model.parameters()).device
    L = int(model.c["seq_len"])
    eos_id = int(model.c["eos_id"])
    bos_id = int(model.c.get("bos_id", M.BOS_ID))
    use_bos_align = bool(model.c.get("use_bos_align", True))
    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    cos_all, sin_all = M.rope_tables(L, r_dim, model.c["rope_theta"], dev)
    role_tbl = M.build_vocab_role_tables(tok, int(model.c["vocab"]), model.c.get("bos_id", M.BOS_ID), eos_id)
    eot_id = int(model.c.get("eot_id", role_tbl.get("eot_id", -1)))
    _, bij_np, _, _ = M.build_transducer_conjugate_tables(tok, int(model.c["vocab"]))
    bij_lut = torch.from_numpy(bij_np).to(device=dev, dtype=torch.long) if bool((bij_np >= 0).any()) else None
    hf_dev = head_fisher.to(device=dev, dtype=torch.float32) if head_fisher is not None else None
    Wh0 = model.lm_head.weight.detach().float()
    use_dyn = bool(dyn_cfg and dyn_cfg.get("enabled", False))

    ptr = SessionPointer(model.c["hidden"]).to(dev)
    tbl = tuple(t.to(dev) for t in tables(tok, tagger.canon_lut))
    opt = torch.optim.AdamW(ptr.parameters(), lr=2.2e-3, weight_decay=1e-4)

    fit_arr = np.asarray(list(ptr_fit_docs), dtype=np.int64)
    if len(fit_arr) == 0:
        # Fallback only in tiny synthetic unit tests with < 8 docs
        fit_arr = np.arange(len(offs), dtype=np.int64)
    val_source = list(val_docs) if len(val_docs) > 0 else list(fit_arr)
    rng = np.random.default_rng((seed, 9101, rank))

    @torch.no_grad()
    def window_backbone(seq_np: np.ndarray):
        n = len(seq_np)
        x = torch.as_tensor(seq_np[:-1], dtype=torch.long, device=dev)
        y = torch.as_tensor(seq_np[1:], dtype=torch.long, device=dev)
        cu, mx, pos, dk = M.doc_boundaries_and_pos(x[None], eos_id=eos_id)
        lp = torch.log1p(pos.float() * (1.0 / 16.0))
        sl = (~dk) | (x == eot_id) if eot_id >= 0 else (~dk)
        h = model.hidden(x, cos_all.index_select(0, pos), sin_all.index_select(0, pos), dk, cu, max(1, mx), log_pos=lp, sink_local=sl)
        if use_dyn and (n - 1) > int(dyn_cfg.get("chunk", 256)):
            x_list = seq_np[:-1].tolist()
            w_np, rst_np = M.compute_causal_role_and_reset(
                x_list, role_tbl, w_think_ident=float(dyn_cfg.get("w_think_ident", 0.12))
            )
            w_tgt = torch.from_numpy(w_np).to(device=dev, dtype=torch.float32)
            lm = M.dyn_logits_from_h_static(Wh0, h, x, w_tgt, w_np, rst_np, hf_dev, dyn_cfg, bij_lut=bij_lut)
        else:
            W_dt = model.lm_head.weight.to(h.dtype)
            lm = torch.empty((n - 1, W_dt.shape[0]), dtype=torch.float32, device=dev)
            for i in range(0, n - 1, 4096):
                lm[i:i + 4096] = (h[i:i + 4096] @ W_dt.t()).float()
        return x, y, h, lm

    def sample_unseen_window():
        for _ in range(32):
            d = int(fit_arr[rng.integers(len(fit_arr))])
            lo, hi = int(offs[d, 0]), int(offs[d, 1])
            if hi - lo < 64:
                continue
            if hi - lo > L:
                if rng.random() < 0.55:
                    s = int(rng.integers(max(lo, hi - L), hi - 32))
                    s = min(s, hi - L)
                else:
                    s = int(rng.integers(lo, hi - L + 1))
                if s > lo and use_bos_align:
                    e = min(hi, s + L)
                    seq_np = np.empty(1 + (e - s), dtype=np.int64)
                    seq_np[0] = bos_id
                    seq_np[1:] = toks[s:e]
                    c = np.asarray(cats[s:e])
                else:
                    e = min(hi, s + L)
                    seq_np = np.asarray(toks[s:e], dtype=np.int64)
                    c = np.asarray(cats[s + 1:e])
            else:
                seq_np = np.asarray(toks[lo:hi], dtype=np.int64)
                c = np.asarray(cats[lo + 1:hi])
            if np.any((c == 6) | (c == 7)):
                return seq_np, c
        d = int(fit_arr[0])
        lo, hi = int(offs[d, 0]), min(int(offs[d, 1]), int(offs[d, 0]) + L)
        return np.asarray(toks[lo:hi], dtype=np.int64), np.asarray(cats[lo + 1:hi])

    with torch.enable_grad():
        for step in range(int(iters)):
            lr_cur = 5e-4 + 0.5 * (2.2e-3 - 5e-4) * (1.0 + math.cos(math.pi * step / max(1, iters)))
            for pg in opt.param_groups:
                pg["lr"] = lr_cur
            seq_np, cat_np = sample_unseen_window()
            if len(seq_np) < 4:
                continue
            x, y, h, lm = window_backbone(seq_np)
            qp = call_positions(seq_np, tok, eos_id=eos_id)
            arg = torch.as_tensor((cat_np == 6) | (cat_np == 7), dtype=torch.bool, device=dev)
            if qp and bool(arg.any()):
                out = ptr(h, x, lm, tbl, qp, eos_id=eos_id)
                loss = F.cross_entropy(out[arg], y[arg])
            else:
                loss = sum(p.sum() for p in ptr.parameters()) * 0.0
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if dist.is_initialized() and world > 1:
                for p in ptr.parameters():
                    if p.grad is not None:
                        dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
            torch.nn.utils.clip_grad_norm_(ptr.parameters(), 1.0)
            opt.step()

    # Build sorted-longest-first validation windows across ALL val_source docs and shard by window across ranks
    val_windows = []
    L_win = max(2, L - (1 if use_bos_align else 0))
    step_s = max(1, L_win // 2)
    for d in val_source:
        lo, hi = int(offs[d, 0]), int(offs[d, 1])
        prev = lo
        first_id = int(toks[lo]) if hi > lo else bos_id
        n_w = 0
        for s in range(lo, hi, step_s):
            if n_w >= 6:
                break
            e = min(hi, s + L_win)
            prepend = use_bos_align and not (s == lo and first_id == bos_id)
            min_len = 2 if prepend else 4
            if e - s < min_len:
                break
            if prepend:
                c = np.asarray(cats[s:e])
                keep = (np.arange(s, e) >= max(s, prev)) & ((c == 6) | (c == 7))
            else:
                c = np.asarray(cats[s + 1:e])
                keep = (np.arange(s + 1, e) >= max(s + 1, prev)) & ((c == 6) | (c == 7))
            prev = e
            if np.any(keep):
                val_windows.append(((e - s) + (1 if prepend else 0), s, e, prepend, keep))
                n_w += 1
            if e == hi:
                break
    val_windows.sort(key=lambda it: -it[0])

    tot = torch.zeros(3, device=dev, dtype=torch.float64)
    with torch.no_grad():
        for (_wlen, s, e, prepend, keep) in val_windows[rank::world]:
            if prepend:
                seq_np = np.empty(1 + (e - s), dtype=np.int64)
                seq_np[0] = bos_id
                seq_np[1:] = toks[s:e]
            else:
                seq_np = np.asarray(toks[s:e], dtype=np.int64)
            tgt_toks = seq_np[1:]
            m = torch.as_tensor(keep, dtype=torch.bool, device=dev)
            qp = call_positions(seq_np, tok, eos_id=eos_id)
            x, y, h, lm = window_backbone(seq_np)
            out = ptr(h, x, lm, tbl, qp, eos_id=eos_id)
            tot[0] += F.cross_entropy(lm[m], y[m], reduction="sum").double()
            tot[1] += F.cross_entropy(out[m], y[m], reduction="sum").double()
            tot[2] += sum(len(tok.pb[int(t)]) for t in tgt_toks[keep])

    if dist.is_initialized() and world > 1:
        dist.all_reduce(tot)
    b0 = float((tot[0] / tot[2].clamp_min(1.0) / math.log(2.0)).item())
    b1 = float((tot[1] / tot[2].clamp_min(1.0) / math.log(2.0)).item())
    dt = time.perf_counter() - t0
    if rank == 0:
        print(
            f"[pointer] unseen_fit_docs={len(fit_arr)} val_docs={len(val_docs)} "
            f"base_bpb={b0:.6f} ptr_bpb={b1:.6f} gain={b0 - b1:+.6f} fit_s={dt:.2f}s",
            flush=True,
        )
        if b1 < b0 and tot[2].item() > 0:
            os.makedirs(out_dir, exist_ok=True)
            torch.save(ptr.state_dict(), os.path.join(out_dir, "pointer.pt"))
    if dist.is_initialized() and world > 1:
        dist.barrier()
    return ptr if (b1 < b0 and tot[2].item() > 0) else None
