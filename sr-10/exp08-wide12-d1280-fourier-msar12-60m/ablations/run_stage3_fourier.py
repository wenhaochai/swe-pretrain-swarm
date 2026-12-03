"""Stage-3 Final Interaction & Stability Verification (`sr-10/exp08`)
on top of Stage-2 champion `S2b_blend75_plus_msar12 = 2.60238` (`s101=2.62147, s202=2.58328`):

  S5_s2b_subscale_lr100         : `S2b` + `SublayerScale(2.0, 0.5)` (`lr_mult=1.00`, `wsd_decay=0.22`)
  S6_s2b_subscale_lr085         : `S2b` + `SublayerScale(2.0, 0.5)` (`lr_mult=0.85`, `wsd_decay=0.22`)
  S7_s2b_fourier_nosub_lr100    : `S2b` + Orthonormal DCT-II `Fourier-RelLag` (`near=6, nfreq=6` on `rel_ext=24`, `lr_mult=1.00`)
  S8_s2b_fourier_subscale_lr085 : `S2b` + Orthonormal DCT-II `Fourier-RelLag` + `SublayerScale(2.0, 0.5)` (`lr_mult=0.85`, exact `exp08` recipe)
  S9_s2b_fourier_subscale_lr100 : `S2b` + Orthonormal DCT-II `Fourier-RelLag` + `SublayerScale(2.0, 0.5)` (`lr_mult=1.00`)

Strict 2-seed (`101, 202`) unseen-repo `/data/train` benchmark (`0` `/data/dev` reads).
"""
import json
import math
import multiprocessing as mp
import os
import sys
import time

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

sys.path.insert(0, "/workspace/exp08_ablate")
import run_stage1_screen as S1


def _init_w():
    S1._init_worker()


def run_arm_s3(task):
    arm_name, kw = task
    np = S1._G["np"]
    torch = S1._G["torch"]
    F = torch.nn.functional
    M = S1._G["M"]
    LEX = S1._G["LEX"]
    OZ = S1._G["OZ"]
    bundle = S1._G["bundle"]

    V = int(bundle["V"])
    bos_id = int(bundle["bos_id"])
    eos_id = int(bundle["eos_id"])
    eot_id = int(bundle["eot_id"])
    T = int(bundle["T"])
    surf_rows = bundle["surf_rows"]
    g_disp = bundle["g_disp"]
    cnt_all_sq = bundle["cnt_all_sqrt_repo"].numpy()
    cnt_args_sq = bundle["cnt_args_sqrt_repo"].numpy()
    train_arrs = bundle["train"]["arrs"].numpy()
    train_wms = bundle["train"]["wms"].numpy()

    STEPS = int(kw.get("steps", 56))
    B = 4
    LN2 = math.log(2.0)
    D, INTER, LAYERS, H, KV, HD, D_REL, BLOCK = 32, 96, 12, 4, 1, 8, 8, 6
    INV_SQRT5 = 1.0 / math.sqrt(5.0)

    use_subscale = bool(kw.get("use_subscale", False))
    use_fourier = bool(kw.get("use_fourier", False))
    lr_mult = float(kw.get("lr_mult", 1.0))
    wsd_decay = float(kw.get("wsd_decay", 0.22))

    alpha = 0.5
    p_args = (cnt_args_sq + alpha) / (cnt_args_sq.sum() + alpha * V)
    p_all = (cnt_all_sq + alpha) / (cnt_all_sq.sum() + alpha * V)
    log_pa = np.log(p_args)
    log_pall = np.log(p_all)
    pmi = (log_pa - log_pall).astype(np.float64)

    def shift_lse0(v64):
        mx = float(np.max(v64))
        lse = mx + float(np.log(np.sum(np.exp(v64 - mx))))
        return torch.from_numpy((v64 - lse).astype(np.float32))

    blend75_vec = shift_lse0(0.75 * log_pa + 0.25 * log_pall)
    raw_pmi_vec = torch.from_numpy(pmi.astype(np.float32))

    idx_1_1_T = S1._G["idx_1_1_T"]
    gather_base = S1._G["gather_base"]
    rel_oob = S1._G["rel_oob"]
    causal_oob = S1._G["causal_oob"]
    slide_oob = S1._G["slide_oob"]

    def sconv_fast(x, w3, s1, s2, s3, scale: float = INV_SQRT5):
        xf = x.float()
        wf = w3.squeeze(1).float()
        y = xf * (1.0 + wf[0])
        N = xf.shape[0]
        if N > 1:
            y[1:] = y[1:] + (xf[:-1] * s1) * wf[1]
        if N > 2:
            y[2:] = y[2:] + (xf[:-2] * s2) * wf[2]
        if N > 3:
            y[3:] = y[3:] + (xf[:-3] * s3) * wf[3]
        return (y * scale).to(x.dtype)

    def msar12_fast(x, w12, doc_start):
        xf = x.float()
        wf = w12.squeeze(1).float()
        N = xf.shape[0]
        idx_n = torch.arange(N, dtype=torch.int32)
        y = xf * (1.0 + wf[0])
        for r in range(1, min(12, N)):
            valid = ((idx_n[r:] - r) >= doc_start[r:]).to(torch.float32).unsqueeze(-1)
            y[r:] = y[r:] + (xf[:-r] * valid) * wf[r]
        return y.to(x.dtype)

    def dyn_sconv_fast(x, dyn_in, static_w3, w_proj_2d, s1, s2, s3, num_heads, scale: float = 1.0 / 3.0):
        N, C = x.shape
        hd_ = C // num_heads
        xf = x.float()
        dyn_w = F.linear(dyn_in, w_proj_2d).float().view(N, num_heads, 1, 4)
        st_w = static_w3.squeeze(1).float().view(4, num_heads, hd_).permute(1, 2, 0).unsqueeze(0)
        w = (st_w + dyn_w).permute(3, 0, 1, 2).reshape(4, N, C)
        y = xf * (1.0 + w[0])
        if N > 1:
            y[1:] = y[1:] + (xf[:-1] * s1) * w[1, 1:]
        if N > 2:
            y[2:] = y[2:] + (xf[:-2] * s2) * w[2, 2:]
        if N > 3:
            y[3:] = y[3:] + (xf[:-3] * s3) * w[3, 3:]
        return (y * scale).to(x.dtype)

    def batched_attn(q, k, v, rel_states, rel_proj_w, sinks, ds_local, is_sliding: bool, B_seq: int, T_seq: int):
        N, H_, hd_ = q.shape
        KV_ = k.shape[1]
        rep = H_ // KV_
        scale = hd_ ** -0.5
        eff_rel_w = M._projected_rel_proj(rel_proj_w, 6, 6) if use_fourier else rel_proj_w
        rel_logits_all = F.linear(rel_states.float(), eff_rel_w.float()).view(B_seq, T_seq, H_, 24).permute(0, 2, 1, 3)
        qh = q.float().view(B_seq, T_seq, H_, hd_).permute(0, 2, 1, 3)
        kh = k.float().repeat_interleave(rep, dim=1).view(B_seq, T_seq, H_, hd_).permute(0, 2, 3, 1)
        vh = v.float().repeat_interleave(rep, dim=1).view(B_seq, T_seq, H_, hd_).permute(0, 2, 1, 3)
        scores = torch.matmul(qh, kh) * scale
        pos_bias = rel_logits_all.gather(-1, gather_base.expand(B_seq, H_, T_seq, T_seq)).masked_fill(rel_oob, 0.0)
        scores = scores + pos_bias
        base_oob = slide_oob if is_sliding else causal_oob
        invalid = base_oob | (idx_1_1_T < ds_local)
        scores = scores.masked_fill(invalid.unsqueeze(1), float("-inf"))
        s_col = sinks.float().view(B_seq, T_seq, H_).permute(0, 2, 1).unsqueeze(-1)
        probs = F.softmax(torch.cat([scores, s_col], dim=-1), dim=-1)[..., :-1]
        return torch.matmul(probs, vh).permute(0, 2, 1, 3).reshape(N, H_, hd_).to(q.dtype)

    def build_net(seed: int):
        c = dict(
            vocab=V, bos_id=bos_id, eos_id=eos_id, eot_id=eot_id,
            hidden=D, inter=INTER, layers=LAYERS,
            heads=H, kv_heads=KV, head_dim=HD,
            sliding_window_size=24, d_rel=D_REL, rel_extent=24,
            log_scaling_n_floor=24, log_scaling_alpha=0.1,
            qk_l2_clip_threshold=2.0 * math.sqrt(HD),
            rel_l2_clip_threshold=2.0 * math.sqrt(D_REL),
            sconv_kernel_size=4, sconv_init_std=0.02,
            n_layers_per_attn_res_block=BLOCK,
            mlp_gate_softcap=4.0, mlp_up_softcap=25.0,
            loop_start=6, loop_end=12,
            loop_num_passes=1, loop_gate_rank=8,
            use_smear=True, use_canon_d=True,
            use_msar12=True,
            sublayer_scale=use_subscale,
            fourier_rel_near=6 if use_fourier else 0,
            fourier_rel_freqs=6,
            head_bias=True, disp_mode="pos_excess",
            full_attn_offset=5,
            eps=1e-6, seq_len=T, checkpoint_loop=False,
        )
        net = M.Inkling2Mini(c)
        net.init_weights(seed)
        net.surface_rows = surf_rows.clone()
        LEX.zero_non_owner_(net.embed.weight.data, net.surface_rows)
        net.head_surface_rows = surf_rows.clone()
        LEX.zero_non_owner_(net.lm_head.weight.data, net.head_surface_rows)
        net.disp_gate = g_disp.clone()
        net.disp_mode = "pos_excess"
        with torch.no_grad():
            net.lm_head.bias.copy_(blend75_vec)
        return net

    def custom_block_fwd(blk, hidden_states, normed_blocks, meta, ds_local, B_seq: int, T_seq: int):
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens = meta
        dtype = hidden_states.dtype
        N = hidden_states.shape[0]

        if blk.is_sliding:
            h_in = hidden_states if blk.attn_res_query is None else M._block_attn_res_impl(
                normed_blocks, hidden_states, blk.attn_res_query, blk.eps
            )
            q_in = k_in = v_in = M.rms_norm_f32(h_in, blk.input_layernorm, blk.eps).to(dtype)
            q = M.scaled_l2_clip(F.linear(q_in, blk.q_proj.weight.to(dtype)).view(N, blk.H, blk.hd), blk.q_scale.view(blk.H, blk.hd), blk.qk_clip)
            k = M.l2_clip(sconv_fast(F.linear(k_in, blk.k_proj.weight.to(dtype)), blk.k_sconv, same1, same2, same3).view(N, blk.KV, blk.hd), blk.qk_clip)
            v_conv = sconv_fast(F.linear(v_in, blk.v_proj.weight.to(dtype)), blk.v_sconv, same1, same2, same3).view(N, blk.KV, blk.hd)
            v = M.unweighted_rms_norm_f32(v_conv, blk.eps).to(dtype)
            sinks = F.linear(q_in, blk.sink_proj.weight.to(dtype)).float()
            rel_raw = F.linear(q_in, blk.rel_linear.weight.to(dtype)).view(N, blk.H, blk.d_rel)
            rel_states = M.scaled_l2_clip(rel_raw, blk.rel_scale.view(blk.H, blk.d_rel), blk.rel_clip)
        else:
            qh, kh, vh = M._block_attn_res_impl(normed_blocks, hidden_states, blk.attn_res_query, blk.eps)
            q_in = M.rms_norm_f32(qh, blk.q_input_layernorm, blk.eps).to(dtype)
            k_in = M.rms_norm_f32(kh, blk.k_input_layernorm, blk.eps).to(dtype)
            v_in = M.rms_norm_f32(vh, blk.v_input_layernorm, blk.eps).to(dtype)
            ls = log_scale[:, None, None]
            q = (M.scaled_l2_clip(F.linear(q_in, blk.q_proj.weight.to(dtype)).view(N, blk.H, blk.hd), blk.q_scale.view(blk.H, blk.hd), blk.qk_clip).float() * ls).to(dtype)
            k_conv = dyn_sconv_fast(F.linear(k_in, blk.k_proj.weight.to(dtype)), k_in, blk.k_sconv_static, blk.k_sconv_proj.weight, same1, same2, same3, blk.KV).view(N, blk.KV, blk.hd)
            k = M.l2_clip(k_conv, blk.qk_clip)
            v_conv = dyn_sconv_fast(F.linear(v_in, blk.v_proj.weight.to(dtype)), v_in, blk.v_sconv_static, blk.v_sconv_proj.weight, same1, same2, same3, blk.KV).view(N, blk.KV, blk.hd)
            v = M.unweighted_rms_norm_f32(v_conv, blk.eps).to(dtype)
            sinks = F.linear(q_in, blk.sink_proj.weight.to(dtype)).float()
            rel_raw = F.linear(q_in, blk.rel_linear.weight.to(dtype)).view(N, blk.H, blk.d_rel)
            rel_states = (M.scaled_l2_clip(rel_raw, blk.rel_scale.view(blk.H, blk.d_rel), blk.rel_clip).float() * ls).to(dtype)

        attn_out = batched_attn(q, k, v, rel_states, blk.rel_proj.weight, sinks, ds_local, blk.is_sliding, B_seq, T_seq)
        gate_o = torch.sigmoid(F.linear(q_in, blk.o_gate_proj.weight.to(dtype)).float())
        proj_o = F.linear((attn_out.reshape(N, -1).float() * gate_o).to(dtype), blk.o_proj.weight.to(dtype))
        a_f32 = sconv_fast(proj_o, blk.post_attn_sconv, same1, same2, same3).float()
        if blk.post_attn_scale is not None:
            a_f32 = a_f32 * blk.post_attn_scale.float()

        if blk.is_block_boundary:
            normed_br = M.unweighted_rms_norm_f32(hidden_states, blk.eps).to(dtype)
            u_msar = msar12_fast(normed_br, blk.msar_w12, doc_start)
            normed_br_msar = M.unweighted_rms_norm_f32(u_msar, blk.eps).to(dtype)
            mlp_blocks = [*normed_blocks, normed_br, normed_br_msar]
            residual = a_f32
        else:
            normed_br, normed_br_msar = None, None
            mlp_blocks = normed_blocks
            residual = hidden_states.float() + a_f32

        m_in = M._block_attn_res_impl(mlp_blocks, residual, blk.mlp_res_query, blk.eps)
        h_m = M.rms_norm_f32(m_in, blk.post_attention_layernorm, blk.eps).to(dtype)
        gate = F.linear(h_m, blk.gate_proj.weight.to(dtype))
        up = F.linear(h_m, blk.up_proj.weight.to(dtype))
        gu = sconv_fast(torch.cat([gate, up], dim=-1), blk.mlp_gu_sconv, same1, same2, same3, scale=1.0).float()
        gate_f, up_f = gu[:, :INTER], gu[:, INTER:]
        act = (M.softcap(gate_f, blk.gate_cap) * torch.sigmoid(gate_f) * M.softcap(up_f, blk.up_cap)).to(dtype)
        m_out = F.linear(act, blk.down_proj.weight.to(dtype))
        m_f32 = sconv_fast(m_out, blk.post_mlp_sconv, same1, same2, same3).float()
        if blk.post_mlp_scale is not None:
            m_f32 = m_f32 * blk.post_mlp_scale.float()
        return (residual + m_f32).to(dtype), normed_br, normed_br_msar

    def custom_hidden(net, ids_2d):
        B_seq, T_seq = ids_2d.shape
        cu_seqlens, _ = M.doc_boundaries(ids_2d, eos_id=eos_id)
        ids_1d = ids_2d.reshape(-1)
        eps = net.c["eps"]
        n_toks = ids_1d.numel()
        doc_start, doc_end, log_scale, same1, same2, same3 = M.build_doc_meta(
            cu_seqlens, n_toks, net.c["log_scaling_n_floor"], net.c["log_scaling_alpha"]
        )
        ds_local = (doc_start.view(B_seq, T_seq).to(torch.int64) - (torch.arange(B_seq, dtype=torch.int64)[:, None] * T_seq)).unsqueeze(-1)
        meta = (doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens)
        x_emb = LEX.embed(ids_1d, net.embed.weight, net.surface_rows)
        x0 = M.rms_norm(x_emb.float() * float(D), net.embed_norm, eps)
        h0 = x0
        if net.use_smear and net.smear_proj is not None and n_toks > 1:
            g_smear = torch.sigmoid((h0.float() * net.smear_proj.float()).sum(dim=-1, keepdim=True) + net.smear_bias.float())
            prev_h0 = F.pad(h0[:-1].float() * same1, (0, 0, 1, 0))
            h0 = h0.float() + g_smear * prev_h0
        hidden_states = h0
        normed_blocks = []
        for blk in net.layers:
            hidden_states, nbr, nbr_msar = custom_block_fwd(blk, hidden_states, normed_blocks, meta, ds_local, B_seq, T_seq)
            if nbr is not None:
                normed_blocks.extend([nbr, nbr_msar])
        final_h = M._block_attn_res_impl(normed_blocks, hidden_states, net.final_input_query, eps)
        return M.rms_norm_f32(final_h, net.norm, eps)

    def eval_pack_logits(net, pack, eb: int = 16):
        arrs = pack["arrs"]
        W = LEX.compose_vocab(net.lm_head.weight, net.head_surface_rows).float()
        eb_vec = net.effective_bias().float()
        chunks = []
        for i in range(0, len(arrs), eb):
            x = arrs[i : i + eb, :-1]
            h = custom_hidden(net, x)
            chunks.append(F.linear(h.float(), W, eb_vec))
        return torch.cat(chunks, dim=0), arrs[:, 1:].reshape(-1)

    def score_from_logits(logits_2d, y_flat, pack, inv_tau: float = 1.0, add_vec=None):
        lg = logits_2d
        if add_vec is not None:
            lg = lg + add_vec
        if inv_tau != 1.0:
            lg = lg * inv_tau
        ce = F.cross_entropy(lg, y_flat, reduction="none").view_as(pack["syn_ms"])
        syn_nll = float((ce * pack["syn_ms"]).sum().item())
        cpy_nll = float((ce * pack["cpy_ms"]).sum().item())
        all_nll = float((ce * pack["all_ms"]).sum().item())
        return {
            "args_bpb": (syn_nll + cpy_nll) / (pack["args_bytes"] * LN2),
            "syn_bpb": syn_nll / (pack["syn_bytes"] * LN2),
            "cpy_bpb": cpy_nll / (pack["cpy_bytes"] * LN2),
            "all_bpb": all_nll / (pack["all_bytes"] * LN2),
        }

    out = {}
    pmi_gated = (g_disp * raw_pmi_vec).float()
    taus_grid = [0.92, 0.96, 1.00, 1.04, 1.08]
    deltas_grid = [0.0, 0.08, 0.16, 0.25, 0.35, 0.50]

    for seed in [101, 202]:
        rng = np.random.default_rng(seed * 1009 + 17)
        batch_indices = [rng.integers(0, len(train_arrs), size=B) for _ in range(STEPS)]
        net = build_net(seed)

        if seed == 101:
            with torch.no_grad():
                x_chk = torch.from_numpy(train_arrs[:2, :-1])
                ref_lg = net(x_chk).reshape(-1, V)
                W_chk = LEX.compose_vocab(net.lm_head.weight, net.head_surface_rows).float()
                our_lg = F.linear(custom_hidden(net, x_chk).float(), W_chk, net.effective_bias().float())
                max_diff = float((ref_lg - our_lg).abs().max().item())
                assert max_diff < 1e-5, f"{arm_name} equivalence mismatch vs Inkling2Mini.forward: {max_diff}"

        opt = OZ.ShardedInklingMuonH(
            net, rank=0, world=1, momentum=0.95, beta1=0.9, beta2=0.98, muon_beta2=0.95,
            mom_warm_steps=max(4, int(round(0.16 * STEPS))),
            wd_emb=0.04, head_row_eq=0.15,
            head_bias_lr_scale=1.0, head_bias_wd=0.0,
            canon_d_lr_scale=3.0,
        )
        net.train()
        t0 = time.perf_counter()
        warm_st = max(4, int(round(0.12 * STEPS)))
        hold_st = int(round((1.0 - wsd_decay) * STEPS))

        for st in range(1, STEPS + 1):
            opt.zero_grads()
            b_idx = batch_indices[st - 1]
            arr = train_arrs[b_idx]
            w_m = train_wms[b_idx]
            x = torch.from_numpy(arr[:, :-1])
            y = torch.from_numpy(arr[:, 1:]).reshape(-1)
            wm = torch.from_numpy(w_m).reshape(-1)
            wm = wm / wm.sum().clamp(min=1e-6)

            h = custom_hidden(net, x)
            W_eff = opt.head_act.detach().float().requires_grad_(True)
            eb = net.effective_bias()
            logits = F.linear(h, W_eff, eb)
            loss = (F.cross_entropy(logits, y, reduction="none") * wm).sum()
            loss.backward()

            gW = W_eff.grad.detach().clone()
            LEX.scatter_surface_grad_(gW, net.head_surface_rows)

            if st <= warm_st:
                sched, cd = st / float(warm_st), 0.0
            elif st <= hold_st:
                sched, cd = 1.0, 0.0
            else:
                cd = (st - hold_st) / float(max(1, STEPS - hold_st))
                sched = max(0.05, 1.0 - 0.95 * cd)

            opt.step(0.022 * lr_mult * sched, 0.004 * lr_mult * sched, gW, [], mom_cd_frac=cd)
            if st >= hold_st:
                opt.pema_update(t_cur=float(st), gamma=1.94, t_origin=float(0.95 * hold_st))

        dt_train = time.perf_counter() - t0
        net.eval()
        opt.sync_fp32_to_model()
        with torch.no_grad():
            cal_lg_live, cal_y = eval_pack_logits(net, bundle["cal"])
            bpb_live_p = score_from_logits(cal_lg_live, cal_y, bundle["cal"])["args_bpb"]
            live_bak = opt.sync_avg_to_model(mode="pema", alpha=1.0)
            cal_lg_pema, _ = eval_pack_logits(net, bundle["cal"])
            bpb_pema_p = score_from_logits(cal_lg_pema, cal_y, bundle["cal"])["args_bpb"]
            if bpb_pema_p <= bpb_live_p:
                cal_lg, sel_avg = cal_lg_pema, "pema"
            else:
                opt.restore_live_model(live_bak)
                cal_lg, sel_avg = cal_lg_live, "live"

            best_tau1, best_cal1 = 1.0, 1e9
            for tau in taus_grid:
                sc = score_from_logits(cal_lg, cal_y, bundle["cal"], inv_tau=1.0 / tau)["args_bpb"]
                if sc < best_cal1:
                    best_tau1, best_cal1 = tau, sc

            best_tau2, best_dpmi2, best_cal2 = 1.0, 0.0, 1e9
            for dpmi in deltas_grid:
                avec = (dpmi * pmi_gated) if dpmi > 0.0 else None
                for tau in taus_grid:
                    sc = score_from_logits(cal_lg, cal_y, bundle["cal"], inv_tau=1.0 / tau, add_vec=avec)["args_bpb"]
                    if sc < best_cal2:
                        best_cal2, best_tau2, best_dpmi2 = sc, tau, dpmi

            test_lg, test_y = eval_pack_logits(net, bundle["test"])
            test_tau = score_from_logits(test_lg, test_y, bundle["test"], inv_tau=1.0 / best_tau1)
            avec2 = (best_dpmi2 * pmi_gated) if best_dpmi2 > 0.0 else None
            test_joint = score_from_logits(test_lg, test_y, bundle["test"], inv_tau=1.0 / best_tau2, add_vec=avec2)

        out[str(seed)] = {
            "test_args_bpb": round(test_tau["args_bpb"], 5),
            "test_syn_bpb": round(test_tau["syn_bpb"], 5),
            "test_cpy_bpb": round(test_tau["cpy_bpb"], 5),
            "test_joint_args_bpb": round(test_joint["args_bpb"], 5),
            "sel_avg": sel_avg,
            "train_s": round(dt_train, 1),
        }
    return arm_name, out


def main():
    arms = [
        ("S4b_s2b_wsd22_ctrl",          {"use_subscale": False, "use_fourier": False, "lr_mult": 1.00, "wsd_decay": 0.22}),
        ("S5_s2b_subscale_lr100",       {"use_subscale": True,  "use_fourier": False, "lr_mult": 1.00, "wsd_decay": 0.22}),
        ("S6_s2b_subscale_lr085",       {"use_subscale": True,  "use_fourier": False, "lr_mult": 0.85, "wsd_decay": 0.22}),
        ("S7_s2b_fourier_nosub_lr100",  {"use_subscale": False, "use_fourier": True,  "lr_mult": 1.00, "wsd_decay": 0.22}),
        ("S8_s2b_fourier_subscale_085", {"use_subscale": True,  "use_fourier": True,  "lr_mult": 0.85, "wsd_decay": 0.22}),
        ("S9_s2b_fourier_subscale_100", {"use_subscale": True,  "use_fourier": True,  "lr_mult": 1.00, "wsd_decay": 0.22}),
    ]
    out_json = "/workspace/exp08_ablate/stage3_results.json"
    rows = {}
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=6, initializer=_init_w) as pool:
        for arm_name, res in pool.imap_unordered(run_arm_s3, arms):
            rows[arm_name] = res
            with open(out_json, "w") as f:
                json.dump(rows, f, indent=2)
            r1, r2 = res["101"], res["202"]
            m_args = 0.5 * (r1["test_args_bpb"] + r2["test_args_bpb"])
            m_joint = 0.5 * (r1["test_joint_args_bpb"] + r2["test_joint_args_bpb"])
            print(
                f"[done] {arm_name:30s} | args={m_args:.5f} (s101={r1['test_args_bpb']:.5f}, s202={r2['test_args_bpb']:.5f}) "
                f"| joint={m_joint:.5f} | avg={r1['sel_avg']}/{r2['sel_avg']}",
                flush=True,
            )


if __name__ == "__main__":
    main()
