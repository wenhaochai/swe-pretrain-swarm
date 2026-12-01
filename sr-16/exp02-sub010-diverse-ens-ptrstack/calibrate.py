"""Window-sharded 8-GPU DDP calibration of per-member `3TS Krause-RMS Spherical DynEval` +
ensemble mixing weights `(w_A, w_B)` + `RenderCopy` (`Bonus`) on held-out `/data/train`
singleton-repo trajectories, with automatic strict 2-cut `<eos>` causality verification.

Follows `/opt/start/KNOWN_FAILURES.md` #2 & #3:
  - Imports `assistant_spans, model_output_mask, span_bytes, tool_args_spans, tool_call_spans` from `nanotb.score`.
  - Pre-enumerates all `(part, doc_idx, y, idx)` windows across holdout docs, sorts longest-first,
    and shards by window (`all_windows[rank::world]`) so all 8 ranks have balanced work (`0` NCCL timeout risk).
"""
import math
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import model as M
import pointer as PTR
import rendercopy as RC
from nanotb.score import (
    assistant_spans,
    model_output_mask,
    span_bytes,
    tool_args_spans,
    tool_call_spans,
)


def verify_stack_causality(
    models,
    ctok: M.CopyTikTok,
    seq_len: int,
    dyn_cfgs,
    head_fishers,
    pointer,
    ens_weights,
    bonus_sd,
    device: torch.device,
    ptr_norm_views: bool = True,
) -> float:
    """Runs a 2-cut strict causality & multi-doc `<eos>` isolation check on the complete `_M.logits` stack."""
    T_chk = min(int(seq_len), 640)
    if T_chk < 64:
        return 0.0
    model_list = list(models) if isinstance(models, (list, tuple)) else [models]
    wrap = M._M(
        model_list,
        ctok,
        device,
        seq_len,
        dyn_cfgs=dyn_cfgs,
        head_fishers=head_fishers,
        pointer=pointer,
        ens_weights=ens_weights,
        bonus_sd=bonus_sd,
        ptr_norm_views=ptr_norm_views,
    )
    V = int(model_list[0].c["vocab"])
    g = torch.Generator(device="cpu").manual_seed(4242)
    x = torch.randint(0, max(2, min(V - 8, 4096)), (1, T_chk), generator=g, dtype=torch.long)
    eos_id = int(getattr(ctok, "eos_id", model_list[0].c.get("eos_id", M.EOS_ID)))
    if hasattr(ctok, "token_to_id"):
        tc = ctok.token_to_id("<tool_call>")
        tr = ctok.token_to_id("<tool_response>")
        etr = ctok.token_to_id("</tool_response>")
        if tr is not None and etr is not None and T_chk >= 200:
            x[0, 20] = int(tr)
            x[0, 90] = int(etr)
        if tc is not None and T_chk >= 200:
            x[0, 110] = int(tc)
            x[0, T_chk // 2 + 40] = int(tc)
    if T_chk >= 240 and 0 <= eos_id < V:
        x[0, T_chk // 2 - 12] = eos_id

    max_diff = 0.0
    for cut in (T_chk // 3 + 7, (2 * T_chk) // 3 + 5):
        if cut >= T_chk - 2:
            continue
        y = x.clone()
        y[:, cut:] = torch.randint(0, max(2, min(V - 8, 4096)), (1, T_chk - cut), generator=g, dtype=torch.long)
        lx = wrap.logits(x)[:, :cut]
        ly = wrap.logits(y)[:, :cut]
        d = float((lx - ly).abs().max().item())
        if d > max_diff:
            max_diff = d
    return max_diff


def _eval_member_dyn(
    m: M.MHGAU,
    Wh0: torch.Tensor,
    m_state,
    y_t: torch.Tensor,
    w_tgt: torch.Tensor,
    w_np: np.ndarray,
    reset_np: np.ndarray,
    hf_dev,
    dcfg: dict,
    bij_lut,
) -> torch.Tensor:
    h0, h1, log_pi, cand_ids, ptr_logp, is_mos = m_state
    if is_mos:
        return M.dyn_mos_logits_from_static(
            Wh0, h0, h1, log_pi, cand_ids, ptr_logp,
            y_t, w_tgt, w_np, reset_np, hf_dev, dcfg, bij_lut=bij_lut,
        )
    lg = M.dyn_logits_from_h_static(
        Wh0, h0, y_t, w_tgt, w_np, reset_np, hf_dev, dcfg, bij_lut=bij_lut,
    )
    return F.log_softmax(lg, dim=-1)


def calibrate_dynamic_eval(
    models,
    ctok: M.CopyTikTok,
    head_fishers,
    holdout_texts: list,
    seq_len: int,
    dyn_chunk: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    smoke_mode: bool = False,
    pointer=None,
    ptr_norm_views: bool = True,
):
    t0 = time.perf_counter()
    model_list = list(models) if isinstance(models, (list, tuple)) else [models]
    n_models = len(model_list)
    if not isinstance(head_fishers, (list, tuple)):
        head_fishers = [head_fishers for _ in range(n_models)]

    m0 = model_list[0]
    V = int(m0.c["vocab"])
    eos_id = int(getattr(ctok, "eos_id", m0.c.get("eos_id", M.EOS_ID)))
    role_tbl = M.build_vocab_role_tables(ctok, V, m0.c.get("bos_id", M.BOS_ID), eos_id)
    cfg_eot = int(m0.c.get("eot_id", -1))
    eot_id = cfg_eot if cfg_eot >= 0 else int(role_tbl.get("eot_id", -1))
    call_tid = ctok.token_to_id("<tool_call>") if hasattr(ctok, "token_to_id") else None
    endcall_tid = ctok.token_to_id("</tool_call>") if hasattr(ctok, "token_to_id") else None
    call_id = -1 if call_tid is None else int(call_tid)
    endcall_id = -1 if endcall_tid is None else int(endcall_tid)
    _, bij_np, _, _ = M.build_transducer_conjugate_tables(ctok, V)
    bij_lut = (
        torch.from_numpy(bij_np).to(device=device, dtype=torch.long)
        if bool((bij_np >= 0).any())
        else None
    )
    hf_devs = [
        hf.to(device=device, dtype=torch.float32) if hf is not None else None for hf in head_fishers
    ]
    ropes = [
        M.rope_tables(seq_len, int(m.c.get("rope_dim", m.c["head_dim"] // 2)), m.c["rope_theta"], device)
        for m in model_list
    ]
    Wh0_list = [m.lm_head.weight.detach().float() for m in model_list]

    chunk_eff = max(128, int(dyn_chunk))
    base_dyn = {
        "enabled": False,
        "head_mode": "sph_multits",
        "chunk": chunk_eff,
        "eta_ultra": 0.0,
        "eta_fast": 0.0,
        "eta_slow": 0.0,
        "dec_ultra": 0.28,
        "dec_fast": 0.065,
        "dec_slow": 0.005,
        "max_rel_tan": 0.25,
        "step_clip_rel": 0.30,
        "gamma_conj": 0.08,
        "gamma_neg": 1.0,
        "r0_pow": 1.0,
        "w_think_ident": 0.12,
        "lr_head": 0.0,
    }
    if smoke_mode:
        cand_cfgs = [
            dict(base_dyn, enabled=False),
            dict(base_dyn, enabled=True, eta_ultra=0.18, eta_fast=0.20, eta_slow=0.08, gamma_conj=0.12),
        ]
    else:
        cand_cfgs = [
            dict(base_dyn, enabled=False),
            dict(base_dyn, enabled=True, eta_ultra=0.10, eta_fast=0.12, eta_slow=0.05, gamma_conj=0.08),
            dict(base_dyn, enabled=True, eta_ultra=0.18, eta_fast=0.20, eta_slow=0.08, gamma_conj=0.12),
            dict(base_dyn, enabled=True, eta_ultra=0.26, eta_fast=0.28, eta_slow=0.11, gamma_conj=0.14),
            dict(base_dyn, enabled=True, eta_ultra=0.36, eta_fast=0.36, eta_slow=0.14, gamma_conj=0.14),
        ]
    n_cands = len(cand_cfgs)

    # Pre-enumerate ALL windows across `docs_eff` first and sort longest-first (`KNOWN_FAILURES.md` #2)
    docs_eff = holdout_texts[:4] if smoke_mode else holdout_texts
    tot_part_bytes = np.zeros(2, dtype=np.float64)
    all_windows = []
    step_win = max(1, seq_len // 2)
    for d, txt in enumerate(docs_eff):
        ids = ctok.encode(txt)
        if len(ids) < 2:
            continue
        spans = tool_args_spans(txt, tool_call_spans(txt, assistant_spans(txt)))
        sb = float(span_bytes(txt, spans))
        if sb <= 0.0:
            continue
        mask = model_output_mask(txt, np.asarray(ctok.token_offsets(txt)), spans)
        part = int(d % 4 == 0)  # 75% fit (part=0), 25% val (part=1)
        tot_part_bytes[part] += sb
        prev = 0
        for lo in range(0, len(ids), step_win):
            hi = min(lo + seq_len, len(ids))
            y = ids[lo:hi]
            idx = np.nonzero(mask[lo + 1 : hi])[0]
            idx = idx[idx + lo + 1 >= prev]
            prev = hi
            if len(idx) > 0 and len(y) >= 2:
                all_windows.append((part, d, y, idx, lo))
            if hi == len(ids):
                break

    all_windows.sort(key=lambda w: (-len(w[2]), w[1], w[4]))
    local_windows = all_windows[rank::world] if (use_ddp and world > 1) else all_windows

    cand_nll = np.zeros((n_models, 2, n_cands), dtype=np.float64)
    cached_windows = []

    with torch.no_grad():
        for part, _, y, idx, _ in local_windows:
            y_t = torch.as_tensor(y, dtype=torch.long, device=device)
            cu, _, pos, dk = M.doc_boundaries_and_pos(y_t[None], eos_id=eos_id)
            lp = torch.log1p(pos.float() * (1.0 / 16.0))
            sl = (~dk) | (y_t == eot_id) if eot_id >= 0 else (~dk)
            w_np, reset_np = M.compute_causal_role_and_reset(y, role_tbl, w_think_ident=0.12)
            w_tgt = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)
            idx_t = torch.as_tensor(idx, dtype=torch.long, device=device)
            tgt_eval = y_t.index_select(0, idx_t + 1)

            m_states_cpu = []
            for mi, m in enumerate(model_list):
                cos = ropes[mi][0].index_select(0, pos)
                sin = ropes[mi][1].index_select(0, pos)
                if m.use_mos_ptr:
                    h0, h1, log_pi, cand_ids, ptr_logp = m.forward_mos_ptr(
                        y_t, cos, sin, dk, cu, len(y), log_pos=lp, sink_local=sl
                    )
                    m_st_gpu = (h0, h1, log_pi, cand_ids, ptr_logp, True)
                    m_st_cpu = (h0.cpu(), h1.cpu(), log_pi.cpu(), cand_ids.cpu(), ptr_logp.cpu(), True)
                else:
                    h0 = m.hidden(y_t, cos, sin, dk, cu, len(y), log_pos=lp, sink_local=sl)
                    m_st_gpu = (h0, None, None, None, None, False)
                    m_st_cpu = (h0.cpu(), None, None, None, None, False)

                for ci, dcfg in enumerate(cand_cfgs):
                    lg = _eval_member_dyn(
                        m, Wh0_list[mi], m_st_gpu, y_t, w_tgt, w_np, reset_np, hf_devs[mi], dcfg, bij_lut
                    )
                    nll_sum = 0.0
                    for i0 in range(0, len(idx_t), 256):
                        zz = idx_t[i0 : i0 + 256]
                        tt = tgt_eval[i0 : i0 + 256]
                        nll_sum += float(F.cross_entropy(lg.index_select(0, zz), tt, reduction="sum").item())
                    cand_nll[mi, part, ci] += nll_sum
                    del lg
                m_states_cpu.append(m_st_cpu)
                del m_st_gpu

            cached_windows.append((part, y, idx, m_states_cpu, w_np, reset_np))

    sync_t = torch.from_numpy(cand_nll.reshape(-1).copy()).to(device=device, dtype=torch.float64)
    if use_ddp and world > 1:
        dist.all_reduce(sync_t)
    tot_cand_nll = sync_t.cpu().numpy().reshape(n_models, 2, n_cands)

    fit_denom = max(1.0, tot_part_bytes[0]) * math.log(2.0)
    val_denom = max(1.0, tot_part_bytes[1]) * math.log(2.0)

    chosen_cfgs = []
    chosen_cis = []
    dyn_val_gains = []
    fit_grids = []
    val_grids = []
    for mi in range(n_models):
        fb = tot_cand_nll[mi, 0] / fit_denom
        vb = tot_cand_nll[mi, 1] / val_denom
        best_ci = int(np.argmin(fb[1:]) + 1) if n_cands > 1 else 0
        fg = float(fb[0] - fb[best_ci])
        vg = float(vb[0] - vb[best_ci])
        ci = best_ci if (fg > 1e-4 and vg > 0.0) else 0
        chosen_cis.append(ci)
        chosen_cfgs.append(dict(cand_cfgs[ci]))
        dyn_val_gains.append(round(vg if ci > 0 else 0.0, 6))
        fit_grids.append([round(float(x), 6) for x in fb.tolist()])
        val_grids.append([round(float(x), 6) for x in vb.tolist()])

    # Pass 2: Calibrate ensemble weight `w_A` (when `n_models == 2`) with `SessionPointerV2` in the loop
    w_grid = [0.5] if (n_models == 1 or smoke_mode) else [0.35, 0.425, 0.50, 0.575, 0.65]
    w_nll = np.zeros((2, len(w_grid)), dtype=np.float64)

    if n_models == 2 and len(w_grid) > 1:
        with torch.no_grad():
            for part, y, idx, m_states_cpu, w_np, reset_np in cached_windows:
                y_t = torch.as_tensor(y, dtype=torch.long, device=device)
                w_tgt = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)
                idx_t = torch.as_tensor(idx, dtype=torch.long, device=device)
                tgt_eval = y_t.index_select(0, idx_t + 1)

                h_views = []
                lps = []
                for mi, m in enumerate(model_list):
                    ms_c = m_states_cpu[mi]
                    ms_g = tuple(t.to(device) if torch.is_tensor(t) else t for t in ms_c)
                    h_views.append(ms_g[0])
                    lg_m = _eval_member_dyn(
                        m, Wh0_list[mi], ms_g, y_t, w_tgt, w_np, reset_np, hf_devs[mi], chosen_cfgs[mi], bij_lut
                    )
                    lps.append(lg_m.index_select(0, idx_t))
                    del lg_m, ms_g

                h_ptr = PTR.concat_pointer_views(h_views) if ptr_norm_views else torch.cat(h_views, dim=-1)
                del h_views

                ptr_sub_mask = None
                pst = None
                if pointer is not None and call_id >= 0:
                    p_pos = PTR.call_positions(y_t, call_id, endcall_id, eot_id, eos=eos_id)
                    if len(p_pos) > 0:
                        pst = pointer.prepare(y_t, h_ptr, eos_id=eos_id)
                        ptr_sub_mask = torch.isin(idx_t, p_pos)

                for wi, w0 in enumerate(w_grid):
                    lw0 = math.log(w0)
                    lw1 = math.log(1.0 - w0)
                    mix_idx = torch.logaddexp(lps[0] + lw0, lps[1] + lw1)
                    if pst is not None and ptr_sub_mask is not None and bool(ptr_sub_mask.any()):
                        sub_rows = torch.nonzero(ptr_sub_mask, as_tuple=False).squeeze(-1)
                        sub_pos = idx_t.index_select(0, sub_rows)
                        for n0 in range(0, len(sub_rows), 128):
                            sr = sub_rows[n0 : n0 + 128]
                            sp = sub_pos[n0 : n0 + 128]
                            mix_idx[sr] = pointer(y_t, h_ptr, sp, mix_idx[sr], pst)
                    nll_sum = float(F.cross_entropy(mix_idx, tgt_eval, reduction="sum").item())
                    w_nll[part, wi] += nll_sum
                del lps, h_ptr

        w_sync = torch.from_numpy(w_nll.reshape(-1).copy()).to(device=device, dtype=torch.float64)
        if use_ddp and world > 1:
            dist.all_reduce(w_sync)
        tot_w_nll = w_sync.cpu().numpy().reshape(2, len(w_grid))
        w_fit_bpb = tot_w_nll[0] / fit_denom
        w_val_bpb = tot_w_nll[1] / val_denom
        mid_idx = w_grid.index(0.50)
        best_wi = int(np.argmin(w_fit_bpb))
        if (w_fit_bpb[mid_idx] - w_fit_bpb[best_wi] > 5e-5) and (w_val_bpb[mid_idx] - w_val_bpb[best_wi] >= 0.0):
            w_a = float(w_grid[best_wi])
        else:
            w_a = 0.50
        ens_weights = [w_a, round(1.0 - w_a, 6)]
    else:
        ens_weights = [1.0 / float(n_models) for _ in range(n_models)]

    # Pass 3: Extract `RenderCopy` candidate features on top of the final `(chosen_cfgs, ens_weights, SessionPointer)`
    samples = [[], []]
    local_raw_nll = np.zeros(2, dtype=np.float64)

    with torch.no_grad():
        for part, y, idx, m_states_cpu, w_np, reset_np in cached_windows:
            y_t = torch.as_tensor(y, dtype=torch.long, device=device)
            w_tgt = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)

            logits = None
            h_views = []
            for mi, m in enumerate(model_list):
                ms_c = m_states_cpu[mi]
                ms_g = tuple(t.to(device) if torch.is_tensor(t) else t for t in ms_c)
                h_views.append(ms_g[0])
                lg_m = _eval_member_dyn(
                    m, Wh0_list[mi], ms_g, y_t, w_tgt, w_np, reset_np, hf_devs[mi], chosen_cfgs[mi], bij_lut
                )
                if n_models == 1:
                    logits = lg_m
                else:
                    lw = math.log(max(1e-8, float(ens_weights[mi])))
                    lg_m.add_(lw)
                    if logits is None:
                        logits = lg_m
                    else:
                        torch.logaddexp(logits, lg_m, out=logits)
                        del lg_m
                del ms_g

            h_ptr = PTR.concat_pointer_views(h_views) if ptr_norm_views else torch.cat(h_views, dim=-1)
            del h_views

            if pointer is not None and call_id >= 0:
                p_pos = PTR.call_positions(y_t, call_id, endcall_id, eot_id, eos=eos_id)
                if len(p_pos) > 0:
                    pst = pointer.prepare(y_t, h_ptr, eos_id=eos_id)
                    for n0 in range(0, len(p_pos), 128):
                        pp = p_pos[n0 : n0 + 128]
                        logits[pp] = pointer(y_t, h_ptr, pp, logits[pp], pst)
            del h_ptr

            for i0 in range(0, len(idx), 256):
                zz = torch.as_tensor(idx[i0 : i0 + 256], dtype=torch.long, device=device)
                local_raw_nll[part] += float(
                    F.cross_entropy(logits.index_select(0, zz), y_t.index_select(0, zz + 1), reduction="sum").item()
                )

            p, c, f = RC.candidates(y, ctok, eos_id=eos_id)
            sel = np.isin(p, idx)
            p, c, f = p[sel], c[sel], f[sel]
            for i0 in range(0, len(p), 512):
                zz = torch.as_tensor(p[i0 : i0 + 512], dtype=torch.long, device=device)
                ck = torch.as_tensor(c[i0 : i0 + 512], dtype=torch.long, device=device)
                fk = torch.as_tensor(f[i0 : i0 + 512], dtype=torch.float32, device=device)
                lg = logits.index_select(0, zz)
                g_feat, lse, _ = RC.enrich(lg, ck, fk)
                tgt = y_t.index_select(0, zz + 1)[:, None]
                ll = lg.gather(1, tgt) - lse
                hit = (ck == tgt) & (fk[:, :, 0] != 0)
                samples[part].append((g_feat.cpu(), ll.cpu(), hit.cpu()))
            del logits

    cached_windows.clear()

    def _flatten(rows):
        if not rows:
            return None
        return tuple(torch.cat(v, dim=0) for v in zip(*rows))

    local_pack = (_flatten(samples[0]), _flatten(samples[1]), local_raw_nll)
    if use_ddp and world > 1:
        allparts = [None] * world
        dist.all_gather_object(allparts, local_pack)
    else:
        allparts = [local_pack]

    bonus_sd = None
    rc_gain_bpb = 0.0
    fit_pos = 0
    val_pos = 0
    causal_diff = 0.0
    tot_raw_nll = np.sum([s[2] for s in allparts], axis=0)
    pre_rc_val_bpb = float(tot_raw_nll[1] / val_denom)

    if rank == 0:
        tr_pack = _flatten([s[0] for s in allparts if s[0] is not None])
        va_pack = _flatten([s[1] for s in allparts if s[1] is not None])
        if tr_pack is not None and va_pack is not None and len(tr_pack[0]) >= 8 and len(va_pack[0]) >= 4:
            data = tuple(v.to(device) for v in tr_pack)
            valid = tuple(v.to(device) for v in va_pack)
            fit_pos = len(data[0])
            val_pos = len(valid[0])
            net = RC.Bonus().to(device)
            opt_b = torch.optim.AdamW(net.parameters(), lr=0.007)

            def _cost(features, ll, hit):
                b = net(features)
                return torch.log1p(torch.exp(b).sum(1)) - torch.log1p(
                    (torch.exp((b - ll).clamp(max=50.0)) * hit).sum(1)
                )

            n_b_iters = 40 if smoke_mode else 400
            bsz = min(512, len(data[0]))
            with torch.enable_grad():
                for _ in range(n_b_iters):
                    ind = torch.randint(len(data[0]), (bsz,), device=device)
                    loss_b = _cost(*(v.index_select(0, ind) for v in data)).mean()
                    opt_b.zero_grad()
                    loss_b.backward()
                    opt_b.step()

            with torch.no_grad():
                gain_nats = -sum(
                    float(_cost(*(v[i0 : i0 + 1024] for v in valid)).sum().item())
                    for i0 in range(0, len(valid[0]), 1024)
                )
            rc_gain_bpb = gain_nats / val_denom
            if rc_gain_bpb > 0.0:
                bonus_sd = {k: v.detach().cpu().tolist() for k, v in net.state_dict().items()}

        causal_diff = verify_stack_causality(
            model_list, ctok, seq_len, chosen_cfgs, head_fishers,
            pointer, ens_weights, bonus_sd, device, ptr_norm_views=ptr_norm_views,
        )
        if causal_diff > 8e-4:
            print(f"[calibrate] WARNING causal_diff={causal_diff:.6f} > 8e-4; disabling DynEval", flush=True)
            for dc in chosen_cfgs:
                dc["enabled"] = False
                dc["eta_ultra"] = 0.0
                dc["eta_fast"] = 0.0
                dc["eta_slow"] = 0.0
            causal_diff = verify_stack_causality(
                model_list, ctok, seq_len, chosen_cfgs, head_fishers,
                pointer, ens_weights, bonus_sd, device, ptr_norm_views=ptr_norm_views,
            )

    if bonus_sd is not None and chosen_cfgs:
        chosen_cfgs[0]["bonus"] = bonus_sd

    post_rc_val_bpb = pre_rc_val_bpb - max(0.0, rc_gain_bpb)
    info = {
        "n_models": int(n_models),
        "n_windows": int(len(all_windows)),
        "chosen_dyn_indices": chosen_cis,
        "ens_weights": [round(float(w), 4) for w in ens_weights],
        "fit_bpb_grids": fit_grids,
        "val_bpb_grids": val_grids,
        "dyn_val_gains_bpb": dyn_val_gains,
        "pre_rc_val_bpb": round(float(pre_rc_val_bpb), 6),
        "rendercopy_val_gain_bpb": round(float(max(0.0, rc_gain_bpb)), 6),
        "final_cal_val_bpb": round(float(post_rc_val_bpb), 6),
        "rendercopy_enabled": bool(bonus_sd is not None),
        "fit_positions": int(fit_pos),
        "val_positions": int(val_pos),
        "causal_max_diff": round(float(causal_diff), 6),
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    if rank == 0:
        print(f"[calibrate] {info}", flush=True)

    if use_ddp and world > 1:
        obj_list = [
            chosen_cfgs if rank == 0 else None,
            ens_weights if rank == 0 else None,
            bonus_sd if rank == 0 else None,
            info if rank == 0 else None,
        ]
        dist.broadcast_object_list(obj_list, src=0)
        chosen_cfgs, ens_weights, bonus_sd, info = obj_list[0], obj_list[1], obj_list[2], obj_list[3]

    return chosen_cfgs, ens_weights, bonus_sd, info
