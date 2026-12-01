"""Fitting routines for SessionPointer V2 and stacked RenderCopy residual bonus."""
import math
import os
import numpy as np
import torch
import torch.distributed as dist

import model as M
from pointer import SessionPointer, tables
import rendercopy as R


def fit(model, ctok, toks, cats, offs, tagger, rank, world, seed, holdout, out, n_train_docs: int = 224):
    device = model.embed.weight.device
    dim = model.c['hidden']
    T = model.c['seq_len']
    head = SessionPointer(dim, *tables(ctok, tagger.canon_lut)).to(device)
    if world > 1:
        for p in head.parameters():
            dist.broadcast(p.data, src=0)
    lr_max = 0.0025
    lr_min = 0.0003
    optim = torch.optim.AdamW(head.parameters(), lr=lr_max, weight_decay=0.005, fused=(device.type == 'cuda'))
    rope = M.rope_tables(T, model.c['rope_dim'], model.c['rope_theta'], device)
    et = ctok.token_to_id('<|eot_id|>')
    et_val = -1 if et is None else int(et)
    rng = np.random.default_rng((seed, 4321, rank))
    val = list(holdout)[rank::world]
    train_docs = np.asarray(sorted(set(range(len(offs))) - set(holdout)))
    stats = torch.zeros(4, device=device)
    # Anti-gate-collapse Stage-1 logit softening (verified in #e3aa28b / #fa557ca):
    # After 3-4 epochs, in-sample LM logits are overconfident (base NLL ~0.2 vs OOS ~0.5),
    # which drives lm_gate -> 0.999 and starves key/valkey/query/controls of gradient.
    # Dividing Stage-1 train logits by 1.40 restores OOS-like entropy during Stage 1,
    # then Stage 2 recalibrates (head.mix + head.controls[-1]) on exact T=1.0 unseen-repo logits.
    stage_a_temp = 1.40 if len(holdout) >= 16 else 1.0

    for it in range(n_train_docs + len(val)):
        train = it < n_train_docs
        if train:
            doc = int(rng.choice(train_docs))
            prog = float(it) / float(max(1, n_train_docs - 1))
            lr_now = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
            optim.param_groups[0]['lr'] = lr_now
        else:
            doc = val[it - n_train_docs]
        lo, hi = map(int, offs[doc])
        lo += int(rng.integers(max(1, hi - lo - T + 1)))
        hi = min(hi, lo + T)
        if hi - lo < 2:
            lo, hi = map(int, offs[0])
            hi = min(hi, lo + T)
        ids = torch.from_numpy(np.array(toks[lo:hi], dtype=np.int64)).to(device)
        tags = np.array(cats[lo + 1:hi])
        qi = np.flatnonzero((tags == 6) | (tags == 7))
        if not len(qi):
            qi = np.arange(len(ids) - 1)
        with torch.no_grad():
            cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], ctok.eos_id)
            sl = (~dk) | (ids == et_val) if et_val >= 0 else (~dk)
            h = model.hidden(
                ids, rope[0][pos], rope[1][pos], dk, cu, len(ids),
                log_pos=torch.log1p(pos.float() / 16.0), sink_local=sl,
            ).detach()
            W = model.lm_head.weight.to(h.dtype)
        for _ in range(4 if train else 5):
            ix = torch.tensor(rng.choice(qi, size=128, replace=len(qi) < 128), device=device)
            lm = (h[ix] @ W.T).float()
            tgt = ids[ix + 1]
            lm_in = (lm * (1.0 / stage_a_temp)) if (train and stage_a_temp != 1.0) else lm
            with torch.set_grad_enabled(train):
                state = head.prepare(ids, h)
                nll, base = head(ids, h, ix, lm_in, state, tgt)
            if train:
                optim.zero_grad(set_to_none=True)
                nll.mean().backward()
                if world > 1:
                    grad = torch.cat([p.grad.flatten() for p in head.parameters()])
                    dist.all_reduce(grad)
                    grad.div_(world)
                    for p, g in zip(head.parameters(), grad.split([p.numel() for p in head.parameters()])):
                        p.grad.copy_(g.view_as(p))
                torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
                optim.step()
            else:
                stats += torch.stack((
                    nll.sum(),
                    base.sum(),
                    torch.as_tensor(nll.numel(), device=device),
                    torch.as_tensor(ctok.pb_lens[tgt.cpu().numpy()].sum(), device=device),
                ))
        if it % 56 == 0 and rank == 0:
            print(f"[pointer_v2] doc batch {it}/{n_train_docs} mean nll={float(nll.mean()):.4f} base={float(base.mean()):.4f}", flush=True)
    if world > 1:
        dist.all_reduce(stats)
    if rank == 0:
        bpb_ptr = float(stats[0] / stats[3].clamp(min=1.0)) / math.log(2.0)
        bpb_base = float(stats[1] / stats[3].clamp(min=1.0)) / math.log(2.0)
        print(
            f"[pointer_v2 holdout sampled] base_bpb={bpb_base:.5f} ptr_bpb={bpb_ptr:.5f} "
            f"gain={bpb_base - bpb_ptr:+.5f} toks={int(stats[2])} bytes={int(stats[3])}",
            flush=True,
        )

    # Stage 2 (Wolpert OOS Mix-Gate Calibration):
    # Train ONLY `head.mix` (~5.2K params) on the second half of unseen-repo holdout docs (`holdout[mid:]`),
    # fixing in-sample trunk overconfidence from Stage 1, with a strict monotonic guard on disjoint `holdout[:mid]`.
    if len(holdout) >= 16:
        mid = len(holdout) // 2
        oos_val_docs = list(holdout)[:mid]
        oos_cal_docs = list(holdout)[mid:]

        def _extract_doc_cache(doc_idx, n_batches, rng_loc):
            lo, hi = map(int, offs[doc_idx])
            lo += int(rng_loc.integers(max(1, hi - lo - T + 1)))
            hi = min(hi, lo + T)
            if hi - lo < 2:
                lo, hi = map(int, offs[0])
                hi = min(hi, lo + T)
            ids_d = torch.from_numpy(np.array(toks[lo:hi], dtype=np.int64)).to(device)
            tags_d = np.array(cats[lo + 1:hi])
            qi_d = np.flatnonzero((tags_d == 6) | (tags_d == 7))
            if not len(qi_d):
                qi_d = np.arange(len(ids_d) - 1)
            with torch.no_grad():
                cu_d, _, pos_d, dk_d = M.doc_boundaries_and_pos(ids_d[None], ctok.eos_id)
                sl_d = (~dk_d) | (ids_d == et_val) if et_val >= 0 else (~dk_d)
                h_d = model.hidden(
                    ids_d, rope[0][pos_d], rope[1][pos_d], dk_d, cu_d, len(ids_d),
                    log_pos=torch.log1p(pos_d.float() / 16.0), sink_local=sl_d,
                ).detach()
                W_d = model.lm_head.weight.to(h_d.dtype)
                batches = []
                for _ in range(n_batches):
                    ix_d = torch.tensor(rng_loc.choice(qi_d, size=128, replace=len(qi_d) < 128), device=device)
                    lm_d = (h_d[ix_d] @ W_d.T).float()
                    tgt_d = ids_d[ix_d + 1]
                    b_cnt = float(ctok.pb_lens[tgt_d.cpu().numpy()].sum())
                    batches.append((ix_d, lm_d, tgt_d, b_cnt))
            return ids_d, h_d, batches

        def _eval_oos_val(val_cache):
            st_v = torch.zeros(3, dtype=torch.float64, device=device)
            head.eval()
            with torch.no_grad():
                for ids_d, h_d, batches in val_cache:
                    state_d = head.prepare(ids_d, h_d)
                    for ix_d, lm_d, tgt_d, b_cnt in batches:
                        nll_d, base_d = head(ids_d, h_d, ix_d, lm_d, state_d, tgt_d)
                        st_v[0] += float(nll_d.double().sum().item())
                        st_v[1] += float(base_d.double().sum().item())
                        st_v[2] += b_cnt
            if world > 1:
                dist.all_reduce(st_v)
            denom = max(1.0, float(st_v[2].item())) * math.log(2.0)
            return float(st_v[0].item()) / denom, float(st_v[1].item()) / denom

        rng_s2 = np.random.default_rng((seed, 9876, rank))
        val_cache = [_extract_doc_cache(d, 5, rng_s2) for d in oos_val_docs[rank::world]]
        pre_val_bpb, base_val_bpb = _eval_oos_val(val_cache)

        # Equal synchronized step count per rank so DDP all_reduce never hangs
        n_cal_steps = max(1, (len(oos_cal_docs) + world - 1) // world)
        cal_docs_rank = [oos_cal_docs[(rank + s * world) % len(oos_cal_docs)] for s in range(n_cal_steps)]
        cal_cache = [_extract_doc_cache(d, 8, rng_s2) for d in cal_docs_rank]

        pre_mix_state = {k: v.detach().clone() for k, v in head.mix.state_dict().items()}
        pre_ctrl_state = {k: v.detach().clone() for k, v in head.controls[-1].state_dict().items()}
        for p in head.parameters():
            p.requires_grad_(False)
        for p in head.mix.parameters():
            p.requires_grad_(True)
        for p in head.controls[-1].parameters():
            p.requires_grad_(True)
        s2_params = list(head.mix.parameters()) + list(head.controls[-1].parameters())
        opt_mix = torch.optim.AdamW(s2_params, lr=2.0e-3, weight_decay=0.02, fused=(device.type == 'cuda'))

        head.train()
        n_epochs_s2 = 5
        tot_s2 = max(1, n_epochs_s2 * len(cal_cache) * 8)
        step_s2 = 0
        for ep_s2 in range(n_epochs_s2):
            for ids_d, h_d, batches in cal_cache:
                with torch.no_grad():
                    state_d = head.prepare(ids_d, h_d)
                for ix_d, lm_d, tgt_d, _ in batches:
                    prog_s2 = float(step_s2) / float(max(1, tot_s2 - 1))
                    opt_mix.param_groups[0]['lr'] = 2e-4 + 0.5 * (2.0e-3 - 2e-4) * (1.0 + math.cos(math.pi * prog_s2))
                    step_s2 += 1
                    nll_d, _ = head(ids_d, h_d, ix_d, lm_d, state_d, tgt_d)
                    opt_mix.zero_grad(set_to_none=True)
                    nll_d.mean().backward()
                    if world > 1:
                        grad_m = torch.cat([p.grad.flatten() for p in s2_params])
                        dist.all_reduce(grad_m)
                        grad_m.div_(world)
                        for p, g in zip(s2_params, grad_m.split([p.numel() for p in s2_params])):
                            p.grad.copy_(g.view_as(p))
                    torch.nn.utils.clip_grad_norm_(s2_params, 1.0)
                    opt_mix.step()

        post_val_bpb, _ = _eval_oos_val(val_cache)
        accepted = post_val_bpb < pre_val_bpb - 5e-5
        if not accepted:
            head.mix.load_state_dict(pre_mix_state)
            head.controls[-1].load_state_dict(pre_ctrl_state)
        for p in head.parameters():
            p.requires_grad_(True)
        if rank == 0:
            tag_s2 = "ACCEPTED" if accepted else "REVERTED"
            best_val = post_val_bpb if accepted else pre_val_bpb
            print(
                f"[pointer_v2 stage2_wolpert] {tag_s2} base_oos_val={base_val_bpb:.5f} "
                f"pre_oos_val={pre_val_bpb:.5f} post_oos_val={post_val_bpb:.5f} "
                f"s2_gain={pre_val_bpb - post_val_bpb:+.5f} total_ptr_gain={base_val_bpb - best_val:+.5f} "
                f"(stage_a_temp={stage_a_temp:.2f} cal_docs={len(oos_cal_docs)} val_docs={len(oos_val_docs)})",
                flush=True,
            )
        del val_cache, cal_cache

    if rank == 0:
        torch.save(head.state_dict(), os.path.join(out, 'pointer.pt'))
    return head.eval()


def fit_rendercopy(
    model, ctok, pointer, trunk_tta_cfg, holdout_texts, seq_len, device, rank, world, use_ddp, out,
    head_fisher=None,
):
    """Fit RenderCopy residual bonus on top of exact (BoundaryTrunkTTA+3TS + SessionPointer V2) logits.

    Uses window-balanced 8-GPU sharding + 4:1 doc-level train/val split over unseen holdout repos;
    enabled only if val_gain_bpb > 5e-5.
    """
    from nanotb.score import assistant_spans, tool_call_spans, tool_args_spans, model_output_mask, span_bytes

    if not holdout_texts or len(holdout_texts) < 5:
        return None, {"status": "too_few_docs"}

    wrap = M._M(model, ctok, device, seq_len, head_fisher=head_fisher, trunk_tta_cfg=trunk_tta_cfg, pointer=pointer)
    samples = [[], []]
    totals = np.zeros((2, 2), dtype=np.float64)
    n_use = min(len(holdout_texts), 20)

    # Window-balanced sharding across all ranks (zero long-doc rank stall!)
    all_wins = []
    for d in range(n_use):
        txt = holdout_texts[d]
        if not txt:
            continue
        ids = ctok.encode(txt)
        if len(ids) < 64:
            continue
        spans = tool_args_spans(txt, tool_call_spans(txt, assistant_spans(txt)))
        mask = model_output_mask(txt, np.asarray(ctok.token_offsets(txt)), spans)
        part = int(d % 5 == 0)
        if rank == 0:
            totals[part, 1] += span_bytes(txt, spans)
        prev = 0
        for lo in range(0, len(ids), max(1, seq_len // 2)):
            hi = min(lo + seq_len, len(ids))
            y = ids[lo:hi]
            idx = np.nonzero(mask[lo + 1:hi])[0]
            idx = idx[idx + lo + 1 >= prev]
            prev = hi
            if len(idx):
                all_wins.append((len(y), part, y, idx))
            if hi == len(ids):
                break

    all_wins.sort(key=lambda x: -x[0])
    for (_, part, y, idx) in all_wins[rank::world]:
        y_t = torch.as_tensor(y, dtype=torch.long, device=device)
        logits = wrap.logits(y_t[None])[0]
        p, c, f = R.candidates(y, ctok)
        sel = np.isin(p, idx)
        p, c, f = p[sel], c[sel], f[sel]
        with torch.no_grad():
            for i in range(0, len(idx), 256):
                z = torch.as_tensor(idx[i:i + 256], device=device)
                lg = logits.index_select(0, z)
                totals[part, 0] += torch.nn.functional.cross_entropy(lg, y_t[z + 1], reduction='sum').item()
            for i in range(0, len(p), 512):
                z = torch.as_tensor(p[i:i + 512], device=device)
                ck = torch.as_tensor(c[i:i + 512], device=device)
                fk = torch.as_tensor(f[i:i + 512], device=device)
                lg = logits.index_select(0, z)
                g, lse, _ = R.enrich(lg, ck, fk)
                tgt = y_t[z + 1, None]
                ll = lg.gather(1, tgt) - lse
                hit = (ck == tgt) & (fk[:, :, 0] != 0)
                samples[part].append((g.cpu(), ll.cpu(), hit.cpu()))
        del logits

    def _flatten(rows):
        if not rows:
            return None
        return tuple(torch.cat(v) for v in zip(*rows))

    local = (_flatten(samples[0]), _flatten(samples[1]), totals)
    if use_ddp:
        allparts = [None] * world
        dist.all_gather_object(allparts, local)
    else:
        allparts = [local]

    bonus_state = None
    info = {"status": "disabled"}
    if rank == 0:
        train_d = _flatten([s[0] for s in allparts if s[0] is not None])
        val_d = _flatten([s[1] for s in allparts if s[1] is not None])
        raw = np.sum([s[2] for s in allparts], axis=0)
        if train_d is not None and val_d is not None and len(train_d[0]) >= 64 and len(val_d[0]) >= 32:
            data = tuple(v.to(device) for v in train_d)
            valid = tuple(v.to(device) for v in val_d)
            net = R.Bonus().to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=0.007)

            def _cost(features, ll, hit):
                b = net(features)
                return torch.log1p(torch.exp(b).sum(1)) - torch.log1p((torch.exp((b - ll).clamp(max=50)) * hit).sum(1))

            with torch.enable_grad():
                for _ in range(400):
                    ind = torch.randint(len(data[0]), (512,), device=device)
                    loss = _cost(*(v[ind] for v in data)).mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            with torch.no_grad():
                gain = -sum(_cost(*(v[i:i + 1024] for v in valid)).sum().item() for i in range(0, len(valid[0]), 1024))
            val_bpb = raw[1, 0] / max(1.0, raw[1, 1]) / math.log(2.0)
            gain_bpb = gain / max(1.0, raw[1, 1]) / math.log(2.0)
            info = {
                "status": "enabled" if gain_bpb > 5e-5 else "rejected",
                "val_baseline_bpb": round(val_bpb, 6),
                "val_gain_bpb": round(gain_bpb, 6),
                "fit_positions": int(len(data[0])),
                "val_positions": int(len(valid[0])),
            }
            print(f"[rendercopy] {info}", flush=True)
            if gain_bpb > 5e-5:
                bonus_state = {k: v.detach().cpu() for k, v in net.state_dict().items()}
                torch.save(bonus_state, os.path.join(out, 'rendercopy.pt'))
    return bonus_state, info
