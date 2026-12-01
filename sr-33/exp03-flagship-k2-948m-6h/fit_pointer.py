import os
import numpy as np
import torch
import torch.distributed as dist
import model as M
from pointer import SessionPointer, tables


def fit(model, ctok, toks, cats, offs, tagger, rank, world, seed, holdout, out, n_steps=128, ptr_fit_docs=None):
    device = model.embed.weight.device
    dim = model.c['hidden']
    T = model.c['seq_len']
    head = SessionPointer(dim,*tables(ctok,tagger.canon_lut)).to(device)
    if world > 1:
        for p in head.parameters():
            dist.broadcast(p.data,src=0)
    optim = torch.optim.AdamW(head.parameters(), lr=.002, weight_decay=.005, fused=device.type=='cuda')
    rope = M.rope_tables(T, model.c['rope_dim'],model.c['rope_theta'],device)
    en = ctok.token_to_id('<tool_call>')
    ex = ctok.token_to_id('</tool_call>')
    et = ctok.token_to_id('<|eot_id|>')
    rng = np.random.default_rng((seed,4321,rank))
    val = list(holdout)[rank::world]
    excl = set(int(x) for x in holdout)
    has_oos = ptr_fit_docs is not None and len(ptr_fit_docs) >= 16
    if has_oos:
        oos_docs = np.asarray(sorted(int(x) for x in ptr_fit_docs))
        excl.update(int(x) for x in oos_docs)
    else:
        oos_docs = np.asarray([], dtype=np.int64)
    train_docs = np.asarray(sorted(set(range(len(offs))) - excl))
    if len(train_docs) == 0:
        train_docs = np.arange(len(offs))
    if rank == 0:
        print(f'[pointer] fit_mode={"2stage_wolpert_oos" if has_oos else "in_sample"} n_train_docs={len(train_docs)} n_oos_docs={len(oos_docs)} n_val_docs={len(holdout)} n_steps={n_steps}', flush=True)

    def _eval_val():
        val_rng = np.random.default_rng((seed, 98765, rank))
        st = torch.zeros(4, device=device)
        for doc in val:
            lo, hi = map(int, offs[doc]); lo += int(val_rng.integers(max(1, hi - lo - T + 1))); hi = min(hi, lo + T)
            if hi - lo < 2:
                lo, hi = map(int, offs[0]); hi = min(hi, lo + T)
            ids = torch.from_numpy(np.array(toks[lo:hi], dtype=np.int64)).to(device)
            tags = np.array(cats[lo + 1 : hi]); qi = np.flatnonzero((tags == 6) | (tags == 7))
            if not len(qi): qi = np.arange(len(ids) - 1)
            with torch.no_grad():
                cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], ctok.eos_id)
                h, h_mid = model.hidden(ids, rope[0][pos], rope[1][pos], dk, cu, len(ids), log_pos=torch.log1p(pos.float() / 16.), sink_local=(~dk) | (ids == et), return_mid=True)
                h = h.detach()
                h_mid = h_mid.detach()
                W = model.lm_head.weight.float()
                state = head.prepare(ids, h, h_mid, eos_id=ctok.eos_id)
                for _ in range(5):
                    ix = torch.tensor(val_rng.choice(qi, size=128, replace=len(qi) < 128), device=device)
                    lm = M.fp32_linear(h[ix], W)
                    tgt = ids[ix + 1]
                    nll, base = head(ids, h, ix, lm, state, tgt)
                    st += torch.stack((nll.sum(), base.sum(), torch.as_tensor(nll.numel(), device=device), torch.as_tensor(ctok.pb_lens[tgt.cpu().numpy()].sum(), device=device)))
        if world > 1:
            dist.all_reduce(st)
        return st

    decay_it = max(1, (3 * n_steps) // 4)
    # Stage 1: train full Dual-Depth MultiScaleSessionPointer on diverse train_docs (zero overfitting!)
    for it in range(n_steps):
        doc = int(rng.choice(train_docs))
        lo,hi = map(int,offs[doc]); lo += int(rng.integers(max(1,hi-lo-T+1))); hi=min(hi,lo+T)
        if hi-lo<2:
            lo,hi=map(int,offs[0]); hi=min(hi,lo+T)
        ids = torch.from_numpy(np.array(toks[lo:hi], dtype=np.int64)).to(device)
        tags = np.array(cats[lo+1:hi]); qi = np.flatnonzero((tags==6)|(tags==7))
        if not len(qi): qi = np.arange(len(ids)-1)
        with torch.no_grad():
            cu,_,pos,dk = M.doc_boundaries_and_pos(ids[None],ctok.eos_id)
            h, h_mid = model.hidden(ids,rope[0][pos],rope[1][pos],dk,cu,len(ids),log_pos=torch.log1p(pos.float()/16.),sink_local=(~dk)|(ids==et),return_mid=True)
            h = h.detach()
            h_mid = h_mid.detach()
            W = model.lm_head.weight.float()
        for rnd in range(3):
            ix=torch.tensor(rng.choice(qi,size=128,replace=len(qi)<128),device=device)
            lm=M.fp32_linear(h[ix],W)
            tgt=ids[ix+1]
            state=head.prepare(ids,h,h_mid,eos_id=ctok.eos_id)
            nll,base=head(ids,h,ix,lm,state,tgt)
            optim.zero_grad(set_to_none=True); nll.mean().backward()
            if world>1:
                grad=torch.cat([p.grad.flatten() for p in head.parameters()]); dist.all_reduce(grad); grad.div_(world)
                for p,g in zip(head.parameters(),grad.split([p.numel() for p in head.parameters()])): p.grad.copy_(g.view_as(p))
            torch.nn.utils.clip_grad_norm_(head.parameters(),2.)
            if it==decay_it:
                optim.param_groups[0]['lr']=.00065
            optim.step()
        if it%32==0 and rank==0: print('[pointer] doc batch',it,'mean nll/base',float(nll.detach().mean()),float(base.detach().mean()),flush=True)

    stats = _eval_val()
    # Stage 2 (Wolpert OOS Mix + Control-Head Calibration): freeze key/valkey/query/controls[0]
    # and recalibrate head.mix + head.controls[-1] (the 17 control gates incl. lm_emit priors)
    # on unseen OOS ptr_fit_docs so copy gates match out-of-sample LM confidence;
    # monotonically gated on paired holdout val!
    if has_oos:
        s1_sd = {k: v.detach().clone() for k, v in head.state_dict().items()}
        s1_nll = float(stats[0].item())
        oos_params = list(head.mix.parameters()) + list(head.controls[-1].parameters())
        for p in head.parameters():
            p.requires_grad_(False)
        for p in oos_params:
            p.requires_grad_(True)
        opt_mix = torch.optim.AdamW(oos_params, lr=0.001, weight_decay=0.01, fused=device.type == 'cuda')
        n_oos_steps = max(4, min(36, (n_steps * 3) // 10))
        for it2 in range(n_oos_steps):
            doc = int(rng.choice(oos_docs))
            lo, hi = map(int, offs[doc]); lo += int(rng.integers(max(1, hi - lo - T + 1))); hi = min(hi, lo + T)
            if hi - lo < 2:
                lo, hi = map(int, offs[0]); hi = min(hi, lo + T)
            ids = torch.from_numpy(np.array(toks[lo:hi], dtype=np.int64)).to(device)
            tags = np.array(cats[lo + 1 : hi]); qi = np.flatnonzero((tags == 6) | (tags == 7))
            if not len(qi): qi = np.arange(len(ids) - 1)
            with torch.no_grad():
                cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], ctok.eos_id)
                h, h_mid = model.hidden(ids, rope[0][pos], rope[1][pos], dk, cu, len(ids), log_pos=torch.log1p(pos.float() / 16.), sink_local=(~dk) | (ids == et), return_mid=True)
                h = h.detach()
                h_mid = h_mid.detach()
                W = model.lm_head.weight.float()
                state = head.prepare(ids, h, h_mid, eos_id=ctok.eos_id)
            for _ in range(3):
                ix = torch.tensor(rng.choice(qi, size=128, replace=len(qi) < 128), device=device)
                lm = M.fp32_linear(h[ix], W)
                tgt = ids[ix + 1]
                nll, _ = head(ids, h, ix, lm, state, tgt)
                opt_mix.zero_grad(set_to_none=True); nll.mean().backward()
                if world > 1:
                    grad = torch.cat([p.grad.flatten() for p in oos_params]); dist.all_reduce(grad); grad.div_(world)
                    for p, g in zip(oos_params, grad.split([p.numel() for p in oos_params])): p.grad.copy_(g.view_as(p))
                torch.nn.utils.clip_grad_norm_(oos_params, 1.0)
                if it2 == (3 * n_oos_steps) // 4:
                    opt_mix.param_groups[0]['lr'] = 0.0003
                opt_mix.step()
        for p in head.parameters():
            p.requires_grad_(True)
        stats2 = _eval_val()
        s2_nll = float(stats2[0].item())
        kept_s2 = s2_nll < s1_nll
        if not kept_s2:
            head.load_state_dict(s1_sd)
        else:
            stats = stats2
        if rank == 0:
            print(f'[pointer oos_stage2a_mix] kept={kept_s2} s1_nll={s1_nll:.1f} s2_nll={s2_nll:.1f} n_oos_steps={n_oos_steps}', flush=True)

        # Stage 2b (Full-Pointer OOS Fine-Tune): adapt all parameters (key/valkey/query/controls/mix)
        # on unseen OOS repos where base NLL is unmemorized (2.5x stronger copy signal, sr-61 #856a0f6);
        # monotonically gated against the Stage-1 / Stage-2a winner on disjoint unseen holdout!
        best_sd = {k: v.detach().clone() for k, v in head.state_dict().items()}
        best_nll = float(stats[0].item())
        opt_full = torch.optim.AdamW(head.parameters(), lr=0.00045, weight_decay=0.02, fused=device.type == 'cuda')
        n_oos_full = max(4, min(48, (n_steps * 3) // 8))
        for it3 in range(n_oos_full):
            doc = int(rng.choice(oos_docs))
            lo, hi = map(int, offs[doc]); lo += int(rng.integers(max(1, hi - lo - T + 1))); hi = min(hi, lo + T)
            if hi - lo < 2:
                lo, hi = map(int, offs[0]); hi = min(hi, lo + T)
            ids = torch.from_numpy(np.array(toks[lo:hi], dtype=np.int64)).to(device)
            tags = np.array(cats[lo + 1 : hi]); qi = np.flatnonzero((tags == 6) | (tags == 7))
            if not len(qi): qi = np.arange(len(ids) - 1)
            with torch.no_grad():
                cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], ctok.eos_id)
                h, h_mid = model.hidden(ids, rope[0][pos], rope[1][pos], dk, cu, len(ids), log_pos=torch.log1p(pos.float() / 16.), sink_local=(~dk) | (ids == et), return_mid=True)
                h = h.detach()
                h_mid = h_mid.detach()
                W = model.lm_head.weight.float()
            for _ in range(3):
                ix = torch.tensor(rng.choice(qi, size=128, replace=len(qi) < 128), device=device)
                lm = M.fp32_linear(h[ix], W)
                tgt = ids[ix + 1]
                state = head.prepare(ids, h, h_mid, eos_id=ctok.eos_id)
                nll, _ = head(ids, h, ix, lm, state, tgt)
                opt_full.zero_grad(set_to_none=True); nll.mean().backward()
                if world > 1:
                    grad = torch.cat([p.grad.flatten() for p in head.parameters()]); dist.all_reduce(grad); grad.div_(world)
                    for p, g in zip(head.parameters(), grad.split([p.numel() for p in head.parameters()])): p.grad.copy_(g.view_as(p))
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1.5)
                if it3 == (3 * n_oos_full) // 4:
                    opt_full.param_groups[0]['lr'] = 0.00015
                opt_full.step()
        stats3 = _eval_val()
        s3_nll = float(stats3[0].item())
        kept_s3 = s3_nll < best_nll
        if not kept_s3:
            head.load_state_dict(best_sd)
        else:
            stats = stats3
        if rank == 0:
            print(f'[pointer oos_stage2b_full] kept={kept_s3} prev_nll={best_nll:.1f} s3_nll={s3_nll:.1f} n_oos_full={n_oos_full}', flush=True)
    if float(stats[2].item()) > 0 and float(stats[0].item()) >= float(stats[1].item()):
        if rank == 0:
            stale_ptr = os.path.join(out, 'pointer.pt')
            if os.path.isfile(stale_ptr):
                os.remove(stale_ptr)
            print(f'[pointer] disabled on holdout (nll={float(stats[0].item()):.1f} >= base={float(stats[1].item()):.1f})', flush=True)
        return None
    if rank==0:
        os.makedirs(out, exist_ok=True)
        print('[pointer train-holdout sampled] nll/base/tokens/bytes',stats.tolist(),flush=True)
        torch.save(head.state_dict(),os.path.join(out,'pointer.pt'))

    return head.eval()
