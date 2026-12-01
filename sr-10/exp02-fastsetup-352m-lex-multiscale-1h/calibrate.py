import math
import time
import numpy as np
import torch
import torch.nn.functional as F
import torch.distributed as dist
import rendercopy as R
import model as M
from pointer import call_positions
from nanotb.score import assistant_spans, tool_call_spans, tool_args_spans, model_output_mask, span_bytes


@torch.no_grad()
def _verify_stack_causality(model, ctok, device, seq_len, dyn_cfg, head_fisher, pointer, sample_ids):
    """Verify strict causality (`max_diff <= 1e-4`) of the full composite `_M.logits` stack."""
    T_chk = min(len(sample_ids), max(256, min(seq_len, 1024)))
    if T_chk < 16:
        return 0.0
    x = torch.as_tensor(sample_ids[:T_chk], dtype=torch.long, device=device)
    runner = M._M(model, ctok, device, seq_len, dyn_cfg=dyn_cfg, head_fisher=head_fisher)
    if pointer is not None:
        runner.pointer = pointer
    base = runner.logits(x[None])[0]
    worst = 0.0
    for frac in (0.25, 0.55, 0.80):
        p = max(2, min(T_chk - 2, int(T_chk * frac)))
        x2 = x.clone()
        x2[p + 1 :] = x[torch.remainder(torch.arange(T_chk - p - 1, device=device) * 7 + 3, T_chk)]
        if bool((x2[p + 1 :] == x[p + 1 :]).all()):
            x2[p + 1] = (x[p + 1] + 1) % ctok.vocab_size
        out = runner.logits(x2[None])[0]
        d = float((out[: p + 1].float() - base[: p + 1].float()).abs().max().item())
        worst = max(worst, d)
    return worst


def _eval_logits_from_h(
    h_static,
    h_mid,
    y_t,
    w_np,
    reset_np,
    Wh0,
    W_bf16,
    head_fisher,
    c_cfg,
    bij_lut,
    pointer,
    ptr_state,
    ptr_ix,
):
    eta_sum = (
        float(c_cfg.get("eta_ultra", 0.0))
        + float(c_cfg.get("eta_fast", 0.0))
        + float(c_cfg.get("eta_slow", 0.0))
        + float(c_cfg.get("lr_head", 0.0))
    )
    use_dyn = bool(c_cfg.get("enabled", False)) and eta_sum > 0.0 and len(y_t) > int(c_cfg.get("chunk", 128))
    if not use_dyn:
        T_w = len(y_t)
        out = torch.empty((T_w, Wh0.shape[0]), dtype=torch.float32, device=h_static.device)
        for i in range(0, T_w, 4096):
            out[i : i + 4096] = h_static[i : i + 4096].float() @ Wh0.t()
    else:
        w_tgt = torch.from_numpy(w_np).to(device=h_static.device, dtype=torch.float32)
        out = M.dyn_logits_from_h_static(
            Wh0, h_static, y_t, w_tgt, w_np, reset_np, head_fisher, c_cfg, bij_lut=bij_lut,
        )
    if pointer is not None and ptr_state is not None and ptr_ix is not None and ptr_ix.numel() > 0:
        for ix in ptr_ix.split(128):
            n = ix.numel()
            if n > 0:
                ix_pad = F.pad(ix, (0, 128 - n)) if n < 128 else ix
                lm = out.index_select(0, ix_pad)
                mixed = pointer(y_t, ix_pad, lm, ptr_state)
                out[ix] = mixed[:n]
    return out


def calibrate_dynamic_eval(
    model, ctok, head_fisher, holdout_texts, seq_len, dyn_chunk, device, rank, world, use_ddp, smoke_mode=False, pointer=None
):
    t0 = time.perf_counter()
    static_cfg = {
        "name": "static",
        "enabled": False,
        "head_mode": "sph_multits",
        "chunk": int(dyn_chunk),
        "eta_ultra": 0.0,
        "eta_fast": 0.0,
        "eta_slow": 0.0,
        "gamma_conj": 0.0,
        "gamma_neg": 1.0,
        "r0_pow": 1.0,
        "lr_head": 0.0,
    }
    dyn_candidates = [
        static_cfg,
        {"name": "2ts_256_mid", "enabled": True, "head_mode": "sph_multits", "chunk": 256, "eta_ultra": 0.0, "eta_fast": 0.28, "eta_slow": 0.12, "dec_ultra": 0.42, "dec_fast": 0.12, "dec_slow": 0.010, "max_rel_tan": 0.28, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "2ts_512_mid", "enabled": True, "head_mode": "sph_multits", "chunk": 512, "eta_ultra": 0.0, "eta_fast": 0.30, "eta_slow": 0.14, "dec_ultra": 0.58, "dec_fast": 0.20, "dec_slow": 0.020, "max_rel_tan": 0.28, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "3ts_256_conserv_conj", "enabled": True, "head_mode": "sph_multits", "chunk": 256, "eta_ultra": 0.18, "eta_fast": 0.22, "eta_slow": 0.09, "dec_ultra": 0.42, "dec_fast": 0.12, "dec_slow": 0.010, "max_rel_tan": 0.26, "gamma_conj": 0.12, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "3ts_256_bal_conj", "enabled": True, "head_mode": "sph_multits", "chunk": 256, "eta_ultra": 0.24, "eta_fast": 0.30, "eta_slow": 0.12, "dec_ultra": 0.42, "dec_fast": 0.12, "dec_slow": 0.010, "max_rel_tan": 0.28, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "3ts_512_bal_conj", "enabled": True, "head_mode": "sph_multits", "chunk": 512, "eta_ultra": 0.22, "eta_fast": 0.32, "eta_slow": 0.14, "dec_ultra": 0.58, "dec_fast": 0.20, "dec_slow": 0.020, "max_rel_tan": 0.28, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0},
    ]
    if smoke_mode:
        dyn_candidates = [dyn_candidates[0], dyn_candidates[2]]
    if head_fisher is None:
        dyn_candidates = [static_cfg]

    n_cand = len(dyn_candidates)
    wrap = M._M(model, ctok, device, seq_len, dyn_cfg=static_cfg, head_fisher=head_fisher)
    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope_cos, rope_sin = M.rope_tables(seq_len, r_dim, model.c["rope_theta"], device)
    eos_id = int(model.c["eos_id"])
    eot_id = int(wrap.eot_id)
    en_id = ctok.token_to_id("<tool_call>")
    ex_id = ctok.token_to_id("</tool_call>")
    Wh0 = model.lm_head.weight.detach().float()
    W_bf16 = model.lm_head.weight.detach().to(torch.bfloat16 if device.type == "cuda" else torch.float32)

    # Pre-enumerate windows across all holdout_texts and shard by window sorted longest-first (0 NCCL skew)
    all_windows = []
    fit_bytes_global = 0.0
    val_bytes_global = 0.0
    sample_ids_local = None

    for d, txt in enumerate(holdout_texts):
        if not txt:
            continue
        if smoke_mode and len(txt) > max(49152, seq_len * 8):
            txt = txt[: max(49152, seq_len * 8)]
        ids = ctok.encode(txt)
        if len(ids) < 8:
            continue
        if sample_ids_local is None or len(ids) > len(sample_ids_local):
            sample_ids_local = ids[:seq_len]
        spans = tool_args_spans(txt, tool_call_spans(txt, assistant_spans(txt)))
        sb = span_bytes(txt, spans)
        if sb <= 0:
            continue
        mask = model_output_mask(txt, np.asarray(ctok.token_offsets(txt)), spans)
        part = int(d % 5 == 0) if len(holdout_texts) >= 5 else int(d % 2 == 0)
        if part == 0:
            fit_bytes_global += float(sb)
        else:
            val_bytes_global += float(sb)
        prev = 0
        for lo in range(0, len(ids), max(1, seq_len // 2)):
            hi = min(lo + seq_len, len(ids))
            y = ids[lo:hi]
            idx = np.nonzero(mask[lo + 1 : hi])[0]
            idx = idx[idx + lo + 1 >= prev]
            prev = hi
            if len(idx):
                all_windows.append((len(y), part, y, idx))
            if hi == len(ids):
                break

    all_windows.sort(key=lambda w_item: -w_item[0])
    my_windows = all_windows[rank::world]

    ce_totals = torch.zeros((n_cand, 2), dtype=torch.float64, device=device)
    win_cache_cpu = []
    need_mid = pointer is not None

    with torch.no_grad():
        for _, part, y, idx in my_windows:
            y_t = torch.as_tensor(y, dtype=torch.long, device=device)
            cu_r, _, pos_r, dk_r = M.doc_boundaries_and_pos(y_t[None], eos_id=eos_id)
            cos_r = rope_cos.index_select(0, pos_r)
            sin_r = rope_sin.index_select(0, pos_r)
            lp_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
            sl_r = (~dk_r) | (y_t == eot_id) if eot_id >= 0 else (~dk_r)
            if need_mid:
                h_static, h_mid = model.hidden(
                    y_t, cos_r, sin_r, dk_r, cu_r, max(1, len(y)),
                    log_pos=lp_r, sink_local=sl_r, return_mid=True,
                )
                ptr_state = pointer.prepare(y_t, h_static, h_mid, eos_id=eos_id)
                ptr_ix = call_positions(y_t, en_id, ex_id, eot_id, eos=eos_id)
            else:
                h_static = model.hidden(
                    y_t, cos_r, sin_r, dk_r, cu_r, max(1, len(y)),
                    log_pos=lp_r, sink_local=sl_r,
                )
                h_mid = None
                ptr_state = None
                ptr_ix = None

            w_np, reset_np = M.compute_causal_role_and_reset(y, wrap._role_tbl)
            z_all = torch.as_tensor(idx, dtype=torch.long, device=device)
            for c_i, c_cfg in enumerate(dyn_candidates):
                lg = _eval_logits_from_h(
                    h_static, h_mid, y_t, w_np, reset_np, Wh0, W_bf16, head_fisher, c_cfg,
                    wrap._bij_lut, pointer, ptr_state, ptr_ix,
                )
                nll_sum = 0.0
                for i in range(0, len(z_all), 256):
                    zi = z_all[i : i + 256]
                    nll_sum += F.cross_entropy(lg.index_select(0, zi), y_t[zi + 1], reduction="sum").item()
                ce_totals[c_i, part] += nll_sum
                del lg
            win_cache_cpu.append((
                part, y, idx,
                h_static.detach().cpu(),
                h_mid.detach().cpu() if h_mid is not None else None,
                w_np, reset_np,
            ))
            del h_static, h_mid, ptr_state

    if use_ddp:
        dist.all_reduce(ce_totals, op=dist.ReduceOp.SUM)

    ln2 = math.log(2.0)
    fit_bytes = max(1.0, fit_bytes_global)
    val_bytes = max(1.0, val_bytes_global)
    fit_bpb = (ce_totals[:, 0] / fit_bytes / ln2).cpu().tolist()
    val_bpb = (ce_totals[:, 1] / val_bytes / ln2).cpu().tolist()

    best_c_idx = 0
    best_fit_gain = 0.0
    for c_i in range(1, n_cand):
        fg = fit_bpb[0] - fit_bpb[c_i]
        vg = val_bpb[0] - val_bpb[c_i]
        min_fg = -1.0 if smoke_mode else 0.00012
        min_vg = -1.0 if smoke_mode else 0.00004
        if fg >= min_fg and vg >= min_vg and fg > best_fit_gain:
            best_c_idx = c_i
            best_fit_gain = fg

    chosen_cfg = dict(dyn_candidates[best_c_idx])
    if best_c_idx > 0:
        for k_lr in ("eta_ultra", "eta_fast", "eta_slow", "lr_head"):
            if k_lr in chosen_cfg and float(chosen_cfg[k_lr]) > 0.0:
                chosen_cfg[k_lr] = round(float(chosen_cfg[k_lr]) * 0.94, 6)
        if rank == 0 and sample_ids_local is not None:
            cdiff = _verify_stack_causality(model, ctok, device, seq_len, chosen_cfg, head_fisher, pointer, sample_ids_local)
        else:
            cdiff = 0.0
        cdiff_t = torch.tensor([cdiff], dtype=torch.float32, device=device)
        if use_ddp:
            dist.broadcast(cdiff_t, src=0)
        if not (math.isfinite(float(cdiff_t.item())) and float(cdiff_t.item()) <= 1e-4):
            chosen_cfg = dict(static_cfg)
            best_c_idx = 0

    # Stage 2: Extract rendercopy features on top of winning (chosen_cfg + pointer) logits (0 trunk forward passes!)
    samples = [[], []]
    raw_totals = np.zeros((2, 2), dtype=np.float64)
    raw_totals[0, 1] = fit_bytes_global / max(1, world)
    raw_totals[1, 1] = val_bytes_global / max(1, world)

    with torch.no_grad():
        for (part, y, idx, h_cpu, hm_cpu, w_np, reset_np) in win_cache_cpu:
            y_t = torch.as_tensor(y, dtype=torch.long, device=device)
            h_s = h_cpu.to(device)
            hm_s = hm_cpu.to(device) if hm_cpu is not None else None
            if pointer is not None:
                ptr_state = pointer.prepare(y_t, h_s, hm_s, eos_id=eos_id)
                ptr_ix = call_positions(y_t, en_id, ex_id, eot_id, eos=eos_id)
            else:
                ptr_state = None
                ptr_ix = None
            logits = _eval_logits_from_h(
                h_s, hm_s, y_t, w_np, reset_np, Wh0, W_bf16, head_fisher, chosen_cfg,
                wrap._bij_lut, pointer, ptr_state, ptr_ix,
            )
            for i in range(0, len(idx), 256):
                z = torch.as_tensor(idx[i : i + 256], dtype=torch.long, device=device)
                lg = logits.index_select(0, z)
                raw_totals[part, 0] += F.cross_entropy(lg, y_t[z + 1], reduction="sum").item()
            p, c, f = R.candidates(y, ctok)
            sel = np.isin(p, idx)
            p, c, f = p[sel], c[sel], f[sel]
            for i in range(0, len(p), 512):
                z = torch.as_tensor(p[i : i + 512], dtype=torch.long, device=device)
                ck = torch.as_tensor(c[i : i + 512], dtype=torch.long, device=device)
                fk = torch.as_tensor(f[i : i + 512], dtype=torch.float32, device=device)
                lg = logits.index_select(0, z)
                g, lse, _ = R.enrich(lg, ck, fk)
                tgt = y_t[z + 1, None]
                ll = lg.gather(1, tgt) - lse
                hit = (ck == tgt) & (fk[:, :, 0] != 0)
                samples[part].append((g.cpu(), ll.cpu(), hit.cpu()))
            del logits, h_s, hm_s, ptr_state
    del win_cache_cpu

    def flatten(rows):
        if not rows:
            return None
        return tuple(torch.cat(v) for v in zip(*rows))

    local = (flatten(samples[0]), flatten(samples[1]), raw_totals)
    allparts = [None] * world
    if use_ddp:
        dist.all_gather_object(allparts, local)
    else:
        allparts = [local]

    cfg = dict(chosen_cfg)
    info = {
        "dyn_selected": str(chosen_cfg.get("name", "static")),
        "dyn_fit_bpb": {str(c.get("name", i)): round(fit_bpb[i], 6) for i, c in enumerate(dyn_candidates)},
        "dyn_val_bpb": {str(c.get("name", i)): round(val_bpb[i], 6) for i, c in enumerate(dyn_candidates)},
    }
    if rank == 0:
        train_s = flatten([s[0] for s in allparts if s[0] is not None])
        val_s = flatten([s[1] for s in allparts if s[1] is not None])
        raw = np.sum([s[2] for s in allparts], axis=0)
        if train_s is not None and val_s is not None and len(train_s[0]) > 0 and len(val_s[0]) > 0:
            data = tuple(v.to(device) for v in train_s)
            valid = tuple(v.to(device) for v in val_s)
            net = R.Bonus().to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=0.007)

            def cost(features, ll, hit):
                b = net(features)
                return torch.log1p(torch.exp(b).sum(1)) - torch.log1p((torch.exp((b - ll).clamp(max=50)) * hit).sum(1))

            n_steps = 40 if smoke_mode else 450
            bsz = min(512, len(data[0]))
            with torch.enable_grad():
                for _ in range(n_steps):
                    ind = torch.randint(len(data[0]), (bsz,), device=device)
                    loss = cost(*(v[ind] for v in data)).mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            with torch.no_grad():
                gain = -sum(cost(*(v[i : i + 1024] for v in valid)).sum().item() for i in range(0, len(valid[0]), 1024))
            rc_info = {
                "val_docs": int(sum((i % 5 == 0 if len(holdout_texts) >= 5 else i % 2 == 0) for i in range(len(holdout_texts)))),
                "val_pointer_baseline_bpb": round(float(raw[1, 0]) / max(1.0, val_bytes) / ln2, 6),
                "val_gain_bpb": round(float(gain) / max(1.0, val_bytes) / ln2, 6),
                "fit_positions": int(len(data[0])),
                "val_positions": int(len(valid[0])),
                "cal_s": round(time.perf_counter() - t0, 2),
            }
            info.update(rc_info)
            if gain > 0 or smoke_mode:
                cand_cfg = dict(cfg)
                cand_cfg["bonus"] = {k: v.detach().cpu().tolist() for k, v in net.state_dict().items()}
                cdiff_full = (
                    _verify_stack_causality(model, ctok, device, seq_len, cand_cfg, head_fisher, pointer, sample_ids_local)
                    if sample_ids_local is not None else 0.0
                )
                info["causal_max_diff"] = round(float(cdiff_full), 8)
                if math.isfinite(cdiff_full) and cdiff_full <= 1e-4 and gain > 0:
                    cfg = cand_cfg
            print("[calibrate]", info, flush=True)

    if use_ddp:
        pkg = [cfg, info]
        dist.broadcast_object_list(pkg, src=0)
        cfg, info = pkg[0], pkg[1]
    return cfg, info
