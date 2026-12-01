import math
import numpy as np
import torch
import torch.distributed as dist
import rendercopy as R
import model as M
from pointer import call_positions
from nanotb.score import assistant_spans, tool_call_spans, tool_args_spans, model_output_mask, span_bytes


def _build_dyn_candidates(seq_len: int, smoke_mode: bool):
    if smoke_mode:
        chk = max(64, min(128, seq_len // 2))
        return [
            {"name": "static", "enabled": False, "lr_head": 0.0},
            {
                "name": "sph_smoke",
                "enabled": True,
                "head_mode": "sph_multits",
                "chunk": chk,
                "eta_ultra": 0.015,
                "eta_fast": 0.050,
                "eta_slow": 0.016,
                "dec_ultra": 0.28,
                "dec_fast": 0.065,
                "dec_slow": 0.005,
                "gamma_conj": 0.10,
                "gamma_neg": 0.92,
                "r0_pow": 0.90,
                "w_think_ident": 0.12,
            },
        ]
    return [
        {"name": "static", "enabled": False, "lr_head": 0.0},
        {
            "name": "sph_c512_pure",
            "enabled": True,
            "head_mode": "sph_multits",
            "chunk": 512,
            "eta_ultra": 0.015,
            "eta_fast": 0.048,
            "eta_slow": 0.016,
            "dec_ultra": 0.28,
            "dec_fast": 0.065,
            "dec_slow": 0.005,
            "gamma_conj": 0.10,
            "gamma_neg": 1.00,
            "r0_pow": 1.00,
            "w_think_ident": 0.12,
        },
        {
            "name": "sph_c1024_pure",
            "enabled": True,
            "head_mode": "sph_multits",
            "chunk": 1024,
            "eta_ultra": 0.022,
            "eta_fast": 0.070,
            "eta_slow": 0.024,
            "dec_ultra": 0.28,
            "dec_fast": 0.065,
            "dec_slow": 0.005,
            "gamma_conj": 0.10,
            "gamma_neg": 1.00,
            "r0_pow": 1.00,
            "w_think_ident": 0.12,
        },
        {
            "name": "sph_c512_mild",
            "enabled": True,
            "head_mode": "sph_multits",
            "chunk": 512,
            "eta_ultra": 0.012,
            "eta_fast": 0.040,
            "eta_slow": 0.014,
            "dec_ultra": 0.28,
            "dec_fast": 0.065,
            "dec_slow": 0.005,
            "gamma_conj": 0.10,
            "gamma_neg": 0.94,
            "r0_pow": 0.92,
            "w_think_ident": 0.12,
        },
        {
            "name": "sph_c1024_med",
            "enabled": True,
            "head_mode": "sph_multits",
            "chunk": 1024,
            "eta_ultra": 0.020,
            "eta_fast": 0.065,
            "eta_slow": 0.022,
            "dec_ultra": 0.28,
            "dec_fast": 0.065,
            "dec_slow": 0.005,
            "gamma_conj": 0.10,
            "gamma_neg": 0.94,
            "r0_pow": 0.92,
            "w_think_ident": 0.12,
        },
        {
            "name": "frob_c512",
            "enabled": True,
            "head_mode": "frob",
            "chunk": 512,
            "lr_head": 0.030,
            "decay": 0.05,
            "min_w_denom": 8.0,
            "w_think_ident": 0.12,
        },
    ]


def calibrate_dynamic_eval(
    model, ctok, head_fisher, holdout_texts, seq_len, dyn_chunk,
    device, rank, world, use_ddp, smoke_mode=False, pointer=None,
):
    wrap = M._M(model, ctok, device, seq_len, head_fisher=head_fisher, pointer=pointer)
    Wh0 = model.lm_head.weight.detach().float()
    fsh = wrap.head_fisher
    bij_lut = wrap._bij_lut
    tc_en = wrap._tc_enter
    tc_ex = wrap._tc_leave
    eot_id = wrap.eot_id
    has_ptr = (pointer is not None) and (tc_en is not None) and (tc_ex is not None)

    cands = _build_dyn_candidates(seq_len, smoke_mode)
    n_cands = len(cands)
    nll_mat = np.zeros((n_cands, 2), dtype=np.float64)
    byte_vec = np.zeros(2, dtype=np.float64)
    cached_windows = []

    def _eval_window_logits(h_st, ids_t, w_t, w_np, rst_np, ptr_mask_idx, ptr_pos_t, c_cfg):
        if not c_cfg.get("enabled", False):
            W_dt = model.lm_head.weight.to(h_st.dtype)
            T_w = h_st.shape[0]
            lg = torch.empty((T_w, Wh0.shape[0]), dtype=torch.float32, device=device)
            for a in range(0, T_w, 4096):
                lg[a : a + 4096] = (h_st[a : a + 4096] @ W_dt.t()).float()
        else:
            lg = M.dyn_logits_from_h_static(
                Wh0, h_st, ids_t, w_t, w_np, rst_np, fsh, c_cfg, bij_lut=bij_lut
            )
        if has_ptr and ptr_pos_t is not None and ptr_pos_t.numel() > 0:
            st = pointer.prepare(ids_t, h_st)
            for ix in ptr_pos_t.split(256):
                lg[ix] = pointer(ids_t, h_st, ix, lg[ix], st)
        return lg

    stride = max(1, seq_len // 2)
    with torch.no_grad():
        for d in range(rank, len(holdout_texts), world):
            txt = holdout_texts[d]
            ids = ctok.encode(txt)
            if len(ids) < 2:
                continue
            spans = tool_args_spans(txt, tool_call_spans(txt, assistant_spans(txt)))
            mask = model_output_mask(txt, np.asarray(ctok.token_offsets(txt)), spans)
            part = int(d % 5 == 0)
            byte_vec[part] += span_bytes(txt, spans)
            prev = 0
            for lo in range(0, len(ids), stride):
                hi = min(lo + seq_len, len(ids))
                y = ids[lo:hi]
                idx = np.nonzero(mask[lo + 1 : hi])[0]
                idx = idx[idx + lo + 1 >= prev]
                prev = hi
                if len(idx) > 0:
                    y_t = torch.as_tensor(y, dtype=torch.long, device=device)
                    cu_r, _, pos_r, dk_r = M.doc_boundaries_and_pos(y_t[None], eos_id=wrap.eos_id)
                    cos_r = wrap._rope[0].index_select(0, pos_r)
                    sin_r = wrap._rope[1].index_select(0, pos_r)
                    lp_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
                    sl_r = (~dk_r) | (y_t == eot_id) if eot_id >= 0 else (~dk_r)
                    h_st = model.hidden(
                        y_t, cos_r, sin_r, dk_r, cu_r, max(1, len(y)), log_pos=lp_r, sink_local=sl_r
                    )
                    w_np, rst_np = M.compute_causal_role_and_reset(y, wrap._role_tbl, w_think_ident=0.12)
                    w_t = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)

                    idx_t = torch.as_tensor(idx, dtype=torch.long, device=device)
                    tgt_idx = y_t[idx_t + 1]
                    if has_ptr:
                        all_call_ix = call_positions(y_t, tc_en, tc_ex, eot_id)
                        if all_call_ix.numel() > 0:
                            in_call = torch.zeros(len(y), dtype=torch.bool, device=device)
                            in_call[all_call_ix] = True
                            ptr_pos_t = idx_t[in_call[idx_t]]
                        else:
                            ptr_pos_t = None
                    else:
                        ptr_pos_t = None

                    for k_idx, c_cfg in enumerate(cands):
                        lg = _eval_window_logits(h_st, y_t, w_t, w_np, rst_np, idx_t, ptr_pos_t, c_cfg)
                        nll_sum = 0.0
                        for a in range(0, len(idx), 256):
                            z = idx_t[a : a + 256]
                            nll_sum += torch.nn.functional.cross_entropy(
                                lg.index_select(0, z), y_t[z + 1], reduction="sum"
                            ).item()
                        nll_mat[k_idx, part] += nll_sum
                        del lg

                    keep_gpu = len(cached_windows) < 20
                    cached_windows.append(
                        (
                            part,
                            y,
                            idx,
                            h_st if keep_gpu else h_st.cpu(),
                            w_np,
                            rst_np,
                        )
                    )
                if hi == len(ids):
                    break

    if use_ddp and dist.is_initialized():
        sync_buf = torch.zeros((n_cands * 2 + 2,), dtype=torch.float64, device=device)
        sync_buf[: n_cands * 2] = torch.from_numpy(nll_mat.reshape(-1)).to(device)
        sync_buf[n_cands * 2 :] = torch.from_numpy(byte_vec).to(device)
        dist.all_reduce(sync_buf)
        sync_np = sync_buf.cpu().numpy()
        nll_tot = sync_np[: n_cands * 2].reshape(n_cands, 2)
        bytes_tot = sync_np[n_cands * 2 :]
    else:
        nll_tot = nll_mat
        bytes_tot = byte_vec

    fit_denom = max(1.0, bytes_tot[0]) * math.log(2.0)
    val_denom = max(1.0, bytes_tot[1]) * math.log(2.0)
    fit_bpb = nll_tot[:, 0] / fit_denom
    val_bpb = nll_tot[:, 1] / val_denom

    win_k = 0
    if n_cands > 1 and bytes_tot[0] > 0:
        best_k = 1 + int(np.argmin(fit_bpb[1:]))
        fit_gain = float(fit_bpb[0] - fit_bpb[best_k])
        val_gain_dyn = float(val_bpb[0] - val_bpb[best_k]) if bytes_tot[1] > 0 else fit_gain
        min_req = 0.0 if smoke_mode else 0.00025
        if fit_gain >= min_req and val_gain_dyn > 0.0:
            win_k = best_k

    win_cfg = dict(cands[win_k])
    win_name = win_cfg.pop("name", "static")
    if rank == 0:
        cand_report = {
            cands[k]["name"]: (round(float(fit_bpb[k]), 5), round(float(val_bpb[k]), 5))
            for k in range(n_cands)
        }
        print(
            f"[dyneval+pointer] selected={win_name} fit_bpb={fit_bpb[win_k]:.5f} "
            f"(vs static {fit_bpb[0]:.5f}, delta={fit_bpb[win_k] - fit_bpb[0]:+.5f}) "
            f"val_bpb={val_bpb[win_k]:.5f} (vs static {val_bpb[0]:.5f}, delta={val_bpb[win_k] - val_bpb[0]:+.5f}) "
            f"grid={cand_report}",
            flush=True,
        )

    # Second pass on cached h_static: collect rendercopy features under winning (DynEval + Pointer) logits!
    samples = [[], []]
    totals = np.zeros((2, 2), dtype=np.float64)
    totals[0, 1] = byte_vec[0]
    totals[1, 1] = byte_vec[1]

    with torch.no_grad():
        for part, y, idx, h_cached, w_np, rst_np in cached_windows:
            h_st = h_cached.to(device) if h_cached.device != device else h_cached
            y_t = torch.as_tensor(y, dtype=torch.long, device=device)
            w_t = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)
            idx_t = torch.as_tensor(idx, dtype=torch.long, device=device)
            if has_ptr:
                all_call_ix = call_positions(y_t, tc_en, tc_ex, eot_id)
                if all_call_ix.numel() > 0:
                    in_call = torch.zeros(len(y), dtype=torch.bool, device=device)
                    in_call[all_call_ix] = True
                    ptr_pos_t = idx_t[in_call[idx_t]]
                else:
                    ptr_pos_t = None
            else:
                ptr_pos_t = None

            logits = _eval_window_logits(h_st, y_t, w_t, w_np, rst_np, idx_t, ptr_pos_t, win_cfg)
            p, c, f = R.candidates(y, ctok)
            sel = np.isin(p, idx)
            p, c, f = p[sel], c[sel], f[sel]
            for i in range(0, len(idx), 256):
                z = idx_t[i : i + 256]
                lg = logits.index_select(0, z)
                totals[part, 0] += torch.nn.functional.cross_entropy(lg, y_t[z + 1], reduction="sum").item()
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
            del logits
    cached_windows.clear()

    def flatten(rows):
        if not rows:
            return None
        return tuple(torch.cat(v) for v in zip(*rows))

    local = (flatten(samples[0]), flatten(samples[1]), totals)
    allparts = [None] * world
    if use_ddp and dist.is_initialized():
        dist.all_gather_object(allparts, local)
    else:
        allparts = [local]

    cfg = dict(win_cfg)
    info = {
        "dyn_selected": win_name,
        "dyn_fit_bpb": float(fit_bpb[win_k]),
        "dyn_val_bpb": float(val_bpb[win_k]),
        "static_ptr_val_bpb": float(val_bpb[0]),
    }
    if rank == 0:
        train = flatten([s[0] for s in allparts if s[0] is not None])
        val = flatten([s[1] for s in allparts if s[1] is not None])
        raw = np.sum([s[2] for s in allparts], axis=0)
        if train is not None and val is not None and len(train[0]) > 0 and len(val[0]) > 0:
            data = tuple(v.to(device) for v in train)
            valid = tuple(v.to(device) for v in val)
            net = R.Bonus().to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=0.007)

            def cost(features, ll, hit):
                b = net(features)
                return torch.log1p(torch.exp(b).sum(1)) - torch.log1p(
                    (torch.exp((b - ll).clamp(max=50)) * hit).sum(1)
                )

            n_bonus_it = 40 if smoke_mode else 400
            bsz = min(512, max(16, len(data[0])))
            with torch.enable_grad():
                for _ in range(n_bonus_it):
                    ind = torch.randint(len(data[0]), (bsz,), device=device)
                    loss = cost(*(v[ind] for v in data)).mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            with torch.no_grad():
                gain = -sum(
                    cost(*(v[i : i + 1024] for v in valid)).sum().item()
                    for i in range(0, len(valid[0]), 1024)
                )
            rc_info = {
                "val_docs": sum(i % 5 == 0 for i in range(len(holdout_texts))),
                "val_dyn_ptr_baseline_bpb": float(raw[1, 0] / max(1.0, raw[1, 1]) / math.log(2.0)),
                "val_gain_bpb": float(gain / max(1.0, raw[1, 1]) / math.log(2.0)),
                "fit_positions": int(len(data[0])),
                "val_positions": int(len(valid[0])),
            }
            info.update(rc_info)
            print("[rendercopy]", rc_info, flush=True)
            if gain > 0:
                cfg["bonus"] = {k: v.detach().cpu().tolist() for k, v in net.state_dict().items()}
    return cfg, info
