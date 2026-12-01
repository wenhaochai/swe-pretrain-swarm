import math
import os
import numpy as np
import torch
import torch.distributed as dist
import model as M
from pointer import SessionPointer, tables, extract_field_ids


def fit(
    model, ctok, toks, cats, offs, tagger, rank, world, seed, holdout, out,
    n_iters=384, ptr_cal_docs=None, val_docs=None, n_cal_iters=32,
):
    device = model.embed.weight.device
    dim = model.c['hidden']
    T = model.c['seq_len']
    head = SessionPointer(dim, *tables(ctok, tagger.canon_lut)).to(device)
    if world > 1:
        for p in head.parameters():
            dist.broadcast(p.data, src=0)
    lr_max = 0.0025
    lr_min = 0.00025
    optim = torch.optim.AdamW(head.parameters(), lr=lr_max, weight_decay=0.005, fused=device.type == 'cuda')
    rope = M.rope_tables(T, model.c['rope_dim'], model.c['rope_theta'], device)
    en = ctok.token_to_id('<tool_call>')
    ex = ctok.token_to_id('</tool_call>')
    et = ctok.token_to_id('<|eot_id|>')
    en_i = -1 if en is None else int(en)
    ex_i = -1 if ex is None else int(ex)
    et_i = -1 if et is None else int(et)
    rng = np.random.default_rng((seed, 4321, rank))
    val_all = list(val_docs) if val_docs else list(holdout)
    val = val_all[rank::world]
    train_docs = np.asarray(sorted(set(range(len(offs))) - set(holdout)))
    if len(train_docs) == 0:
        train_docs = np.arange(len(offs))

    def _run_doc(doc, n_rnds, grad_enabled, step_opt=None, step_params=None, lr_cur=None):
        lo, hi = map(int, offs[doc])
        lo += int(rng.integers(max(1, hi - lo - T + 1)))
        hi = min(hi, lo + T)
        if hi - lo < 2:
            lo, hi = map(int, offs[0])
            hi = min(hi, lo + T)
        ids_np = np.array(toks[lo:hi], dtype=np.int64)
        ids = torch.from_numpy(ids_np).to(device)
        field_ids = extract_field_ids(ids_np.tolist(), ctok.pb, en_i, ex_i, et_i).to(device)
        tags = np.array(cats[lo + 1:hi])
        qi = np.flatnonzero((tags == 6) | (tags == 7))
        if not len(qi):
            qi = np.arange(len(ids) - 1)
        with torch.no_grad():
            cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], ctok.eos_id)
            h = model.hidden(
                ids, rope[0][pos], rope[1][pos], dk, cu, len(ids),
                log_pos=torch.log1p(pos.float() / 16.0),
                sink_local=(~dk) | (ids == et_i) if et_i >= 0 else (~dk),
            ).detach()
            W = model.lm_head.weight.to(h.dtype)
        doc_stats = torch.zeros(4, device=device)
        last_nll = last_base = 0.0
        for _ in range(n_rnds):
            ix = torch.tensor(rng.choice(qi, size=128, replace=len(qi) < 128), device=device)
            lm = (h[ix] @ W.T).float()
            tgt = ids[ix + 1]
            with torch.set_grad_enabled(grad_enabled):
                state = head.prepare(ids, h)
                nll, base = head(ids, h, ix, lm, state, tgt, field_ids=field_ids)
            last_nll, last_base = float(nll.detach().mean()), float(base.detach().mean())
            if grad_enabled and step_opt is not None:
                step_opt.zero_grad(set_to_none=True)
                nll.mean().backward()
                if world > 1:
                    grad = torch.cat([p.grad.flatten() for p in step_params])
                    dist.all_reduce(grad)
                    grad.div_(world)
                    for p, g in zip(step_params, grad.split([p.numel() for p in step_params])):
                        p.grad.copy_(g.view_as(p))
                torch.nn.utils.clip_grad_norm_(step_params, 2.0)
                if lr_cur is not None:
                    step_opt.param_groups[0]['lr'] = lr_cur
                step_opt.step()
            else:
                doc_stats += torch.stack((
                    nll.sum(),
                    base.sum(),
                    torch.as_tensor(nll.numel(), device=device, dtype=torch.float32),
                    torch.as_tensor(ctok.pb_lens[tgt.cpu().numpy()].sum(), device=device, dtype=torch.float32),
                ))
        return doc_stats, last_nll, last_base

    def _eval_val():
        s = torch.zeros(4, device=device)
        rng_save = rng.bit_generator.state
        rng.bit_generator.state = np.random.default_rng((seed, 9876, rank)).bit_generator.state
        for doc in val:
            ds, _, _ = _run_doc(doc, 5, False)
            s += ds
        rng.bit_generator.state = rng_save
        if world > 1:
            dist.all_reduce(s)
        nll_s, base_s, tok_s, byt_s = s.tolist()
        return nll_s / max(1.0, byt_s) / math.log(2.0), base_s / max(1.0, byt_s) / math.log(2.0), int(tok_s), int(byt_s)

    all_params = list(head.parameters())
    for it in range(n_iters):
        doc = int(rng.choice(train_docs))
        prog = float(it) / max(1.0, float(n_iters - 1))
        lr_cur = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
        _, lnll, lbase = _run_doc(doc, 3, True, optim, all_params, lr_cur)
        if it % 64 == 0 and rank == 0:
            print('[pointer_v2] doc batch', it, 'mean nll/base', lnll, lbase, flush=True)

    ptr_bpb, base_bpb, tok_s, byt_s = _eval_val()

    # Phase-2 Wolpert (1992) Out-of-Sample Gate Calibration on disjoint unseen-repo `ptr_cal_docs`
    cal_pool = list(ptr_cal_docs) if ptr_cal_docs else []
    if len(cal_pool) >= 2 and n_cal_iters > 0:
        mix_pre = {k: v.detach().clone() for k, v in head.mix.state_dict().items()}
        for p in all_params:
            p.requires_grad_(False)
        mix_params = list(head.mix.parameters())
        for p in mix_params:
            p.requires_grad_(True)
        mix_opt = torch.optim.AdamW(mix_params, lr=8e-4, weight_decay=0.02, fused=device.type == 'cuda')
        for it_c in range(n_cal_iters):
            doc = int(cal_pool[int(rng.integers(len(cal_pool)))])
            prog_c = float(it_c) / max(1.0, float(n_cal_iters - 1))
            lr_c = 1e-4 + 0.5 * (8e-4 - 1e-4) * (1.0 + math.cos(math.pi * prog_c))
            _run_doc(doc, 3, True, mix_opt, mix_params, lr_c)
        for p in all_params:
            p.requires_grad_(True)
        ptr_bpb_cal, _, _, _ = _eval_val()
        if ptr_bpb_cal < ptr_bpb:
            if rank == 0:
                print(f'[pointer_v2 wolpert_cal] ACCEPTED mix cal: {ptr_bpb:.5f} -> {ptr_bpb_cal:.5f} ({ptr_bpb_cal - ptr_bpb:+.5f})', flush=True)
            ptr_bpb = ptr_bpb_cal
        else:
            head.mix.load_state_dict(mix_pre)
            if rank == 0:
                print(f'[pointer_v2 wolpert_cal] kept pre-cal mix: pre={ptr_bpb:.5f} cal={ptr_bpb_cal:.5f}', flush=True)

    if rank == 0:
        os.makedirs(out, exist_ok=True)
        print(
            f'[pointer_v2 holdout sampled] base_bpb={base_bpb:.5f} ptr_bpb={ptr_bpb:.5f} '
            f'gain={ptr_bpb - base_bpb:+.5f} toks={tok_s} bytes={byt_s}',
            flush=True,
        )
        torch.save(head.state_dict(), os.path.join(out, 'pointer.pt'))

    return head.eval()
