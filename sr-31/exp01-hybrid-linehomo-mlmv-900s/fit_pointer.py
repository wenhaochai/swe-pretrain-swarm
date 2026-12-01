"""Post-trunk 8-GPU DDP fitting of `MLMVPointer` strictly on `--data/train` (excluding `holdout_docs`)."""
import os
import time
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

import model as M
from pointer import MLMVPointer, tables


def fit(
    trunk,
    tok,
    toks,
    cats,
    offs,
    tagger,
    rank: int,
    world: int,
    seed: int,
    holdout,
    out_dir: str,
    n_docs_per_rank: int = 80,
    queries_per_step: int = 256,
    steps_per_doc: int = 5,
):
    t0 = time.perf_counter()
    dev = next(trunk.parameters()).device
    canon, em = tables(tok, tagger.canon_lut)
    net = MLMVPointer(trunk.c["hidden"], canon, em).to(dev)
    use_ddp = dist.is_available() and dist.is_initialized() and world > 1
    ddp = DDP(net, device_ids=[dev.index]) if (use_ddp and dev.type == "cuda") else (DDP(net) if use_ddp else net)
    opt = torch.optim.AdamW(ddp.parameters(), lr=2.5e-3, weight_decay=0.01)

    seq_len = int(trunk.c["seq_len"])
    r_dim = int(trunk.c.get("rope_dim", trunk.c["head_dim"] // 2))
    cos_all, sin_all = M.rope_tables(seq_len, r_dim, trunk.c["rope_theta"], dev)
    W_head = trunk.lm_head.weight.detach()
    eos_id = int(trunk.c.get("eos_id", tok.eos_id))
    eot_id = tok.token_to_id("<|eot_id|>")
    if eot_id is None:
        eot_id = -1

    hold_set = set(int(x) for x in holdout)
    lens = offs[:, 1] - offs[:, 0]
    pool = [i for i in range(len(offs)) if i not in hold_set and lens[i] >= min(1024, max(64, seq_len // 4))]
    if not pool:
        pool = [i for i in range(len(offs)) if i not in hold_set and lens[i] >= 16]
    if not pool:
        pool = list(range(len(offs)))

    rng = np.random.default_rng(seed + 1907 + rank * 9973)
    n_sel = min(int(n_docs_per_rank), max(1, len(pool)))
    chosen = rng.choice(pool, size=n_sel, replace=(len(pool) < n_sel))
    total_steps = max(1, n_sel * int(steps_per_doc))
    step_idx = 0
    losses = []

    for doc in chosen:
        a, b = int(offs[doc, 0]), int(offs[doc, 1])
        L = b - a
        if L > seq_len:
            a = int(rng.integers(a, b - seq_len + 1))
            b = a + seq_len
        seq_np = np.asarray(toks[a:b], dtype=np.int64)
        cat_np = np.asarray(cats[a:b], dtype=np.uint8)
        T = len(seq_np)
        # Category 6 (args_synth) or 7 (args_copy) at target index pos+1
        arg_q = np.flatnonzero((cat_np[1:] == 6) | (cat_np[1:] == 7)) if T >= 2 else np.empty(0, dtype=np.int64)

        if len(arg_q) >= 8:
            seq = torch.as_tensor(seq_np, dtype=torch.long, device=dev)
            with torch.no_grad():
                cu, mx, pos_ids, keep = M.doc_boundaries_and_pos(seq[None], eos_id)
                cos = cos_all.index_select(0, pos_ids)
                sin = sin_all.index_select(0, pos_ids)
                lp = torch.log1p(pos_ids.float() * (1.0 / 16.0))
                sink = (~keep) | (seq == eot_id) if eot_id >= 0 else (~keep)
                h_mid, h_fin = trunk.hidden(
                    seq, cos, sin, keep, cu, max(1, mx),
                    log_pos=lp, sink_local=sink, return_mid=True,
                )
        else:
            seq = None
            h_mid = h_fin = None

        for _ in range(int(steps_per_doc)):
            frac = step_idx / float(total_steps)
            lr_cur = 2.5e-3 * (0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * frac)))
            for g in opt.param_groups:
                g["lr"] = lr_cur
            step_idx += 1
            opt.zero_grad(set_to_none=True)

            if seq is not None:
                pick = rng.choice(arg_q, size=min(int(queries_per_step), len(arg_q)), replace=False)
                q = torch.as_tensor(pick, dtype=torch.long, device=dev)
                with torch.no_grad():
                    lm = (h_fin.index_select(0, q) @ W_head.to(h_fin.dtype).t()).float()
                state = net.prepare(seq, h_fin, h_mid=h_mid, eos_id=eos_id)
                logp = ddp(seq, h_fin, q, lm, state)
                loss = F.nll_loss(logp, seq[q + 1])
            else:
                # Zero-valued DDP sync term so all ranks execute identical collective counts
                loss = sum(p.sum() for p in ddp.parameters()) * 0.0

            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            if seq is not None:
                losses.append(float(loss.detach().item()))

    net.eval()
    if rank == 0:
        os.makedirs(out_dir, exist_ok=True)
        torch.save(net.state_dict(), os.path.join(out_dir, "pointer.pt"))
        tail = float(np.mean(losses[-40:])) if losses else 0.0
        head = float(np.mean(losses[:20])) if losses else 0.0
        print(
            f"[pointer] steps={step_idx} head_nll={head:.4f} tail_nll={tail:.4f} fit_s={time.perf_counter()-t0:.2f}s",
            flush=True,
        )
    if use_ddp:
        dist.barrier()
    return net
