"""Stage-2 Additive & Interaction Ablation on 1-Pass `12L` (`block = 6`, `5:1`-Macro-Aligned `BlockAttnRes`) across 2 Seeds on Unseen `/data/train` Repos."""
import json, os, subprocess, sys, time

WORKER = r'''
import json, math, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
torch.set_num_threads(1)
sys.path.insert(0, "/workspace/exp06_wide18_inkling2_60m")
import model as M, optim_zero1 as OZ

arm_name = sys.argv[1]
kw = json.loads(sys.argv[2])
d = torch.load("/tmp/inkling_ablation_bundle.pt", weights_only=True)
V, bos_id, eos_id, eot_id, T = d["V"], d["bos_id"], d["eos_id"], d["eot_id"], d["T"]
train_arrs, train_wms = d["train_arrs"].numpy(), d["train_wms"].numpy()

STEPS = int(kw.get("steps", 48))
B = 2
LN2 = math.log(2.0)
D = int(kw.get("D", 40))
INTER = 3 * D
LAYERS = int(kw.get("layers", 12))
H = D // 8
BLOCK = int(kw.get("block", 6))
INV_SQRT5 = 1.0 / math.sqrt(5.0)

quiet_aux = bool(kw.get("quiet_aux", False))
dyn_scale = float(kw.get("dyn_scale", 1.0 / 3.0))
far_docrope = bool(kw.get("far_docrope", False))
canon_d = bool(kw.get("canon_d", False))
use_backout = bool(kw.get("backout", False))


def sconv_fast(x, w3, s1, s2, s3, scale=INV_SQRT5):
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


def dyn_sconv_fast(x, dyn_in, static_w3, w_proj_2d, s1, s2, s3, num_heads, scale=1.0 / 3.0):
    N, C = x.shape
    hd = C // num_heads
    xf = x.float()
    dyn_w = F.linear(dyn_in, w_proj_2d).float().view(N, num_heads, 1, 4)
    st_w = static_w3.squeeze(1).float().view(4, num_heads, hd).permute(1, 2, 0).unsqueeze(0)
    w = (st_w + dyn_w).permute(3, 0, 1, 2).reshape(4, N, C)
    y = xf * (1.0 + w[0])
    if N > 1:
        y[1:] = y[1:] + (xf[:-1] * s1) * w[1, 1:]
    if N > 2:
        y[2:] = y[2:] + (xf[:-2] * s2) * w[2, 2:]
    if N > 3:
        y[3:] = y[3:] + (xf[:-3] * s3) * w[3, 3:]
    return (y * scale).to(x.dtype)


def apply_partial_doc_rope(x_nhd, doc_start, rope_dim=4, base=256.0):
    N, H_, hd_ = x_nhd.shape
    pos = (torch.arange(N, device=x_nhd.device, dtype=torch.float32) - doc_start.float())
    half = rope_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=x_nhd.device, dtype=torch.float32) / float(half)))
    angles = pos[:, None] * inv_freq[None, :]
    cos = torch.cos(angles)[:, None, :]
    sin = torch.sin(angles)[:, None, :]
    xr = x_nhd[:, :, :rope_dim].float()
    x_pass = x_nhd[:, :, rope_dim:]
    x1, x2 = xr[:, :, 0::2], xr[:, :, 1::2]
    y1 = x1 * cos - x2 * sin
    y2 = x1 * sin + x2 * cos
    yr = torch.stack([y1, y2], dim=-1).reshape(N, H_, rope_dim).to(x_nhd.dtype)
    return torch.cat([yr, x_pass], dim=-1)


def build_net(seed: int):
    l_end = max(BLOCK, LAYERS - BLOCK) if LAYERS > BLOCK else LAYERS
    c = dict(
        vocab=V, bos_id=bos_id, eos_id=eos_id, eot_id=eot_id,
        hidden=D, inter=INTER, layers=LAYERS,
        heads=H, kv_heads=1, head_dim=8,
        sliding_window_size=16, d_rel=8, rel_extent=16,
        log_scaling_n_floor=16, log_scaling_alpha=0.1,
        qk_l2_clip_threshold=2.0 * math.sqrt(8.0), rel_l2_clip_threshold=2.0 * math.sqrt(8.0),
        sconv_kernel_size=4, sconv_init_std=0.02,
        n_layers_per_attn_res_block=BLOCK,
        mlp_gate_softcap=4.0, mlp_up_softcap=25.0,
        loop_start=min(BLOCK, LAYERS - 1), loop_end=l_end,
        loop_num_passes=1, loop_gate_rank=8,
        eps=1e-6, seq_len=T, checkpoint_loop=False,
        use_smear=True, head_bias=False,
    )
    net = M.Inkling2Mini(c)
    net.init_weights(seed)
    g_aux = torch.Generator(device="cpu").manual_seed(seed + 55555)
    for blk in net.layers:
        if quiet_aux:
            if not blk.is_sliding:
                kw_shape = blk.k_sconv_proj.weight.shape
                del blk.k_sconv_proj
                del blk.v_sconv_proj
                blk.k_sconv_dyn_w = nn.Parameter(torch.zeros(1, kw_shape[0], kw_shape[1]))
                blk.v_sconv_dyn_w = nn.Parameter(torch.zeros(1, kw_shape[0], kw_shape[1]))
                with torch.no_grad():
                    tk = torch.empty_like(blk.k_sconv_static)
                    tv = torch.empty_like(blk.v_sconv_static)
                    nn.init.trunc_normal_(tk, 0.0, 1.0, -3.0, 3.0, generator=g_aux)
                    nn.init.trunc_normal_(tv, 0.0, 1.0, -3.0, 3.0, generator=g_aux)
                    blk.k_sconv_static.copy_(tk * 0.02)
                    blk.v_sconv_static.copy_(tv * 0.02)
            rp_s = blk.rel_proj.weight.shape
            sp_s = blk.sink_proj.weight.shape
            del blk.rel_proj
            del blk.sink_proj
            t_rp = torch.empty(1, rp_s[0], rp_s[1])
            nn.init.trunc_normal_(t_rp, 0.0, 1.0, -3.0, 3.0, generator=g_aux)
            blk.rel_proj_w3 = nn.Parameter(t_rp * 0.02)
            blk.sink_proj_w3 = nn.Parameter(torch.zeros(1, sp_s[0], sp_s[1]))
            blk.sink_bias = nn.Parameter(torch.zeros(sp_s[0]))
        if canon_d:
            blk.mlp_gu_sconv = nn.Parameter(torch.zeros(4, 1, 2 * INTER))
    if use_backout:
        net.backout_lambda = nn.Parameter(torch.zeros(D))
    else:
        net.register_parameter("backout_lambda", None)
    return net


def custom_block_fwd(blk, hidden_states, normed_blocks, meta):
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens = meta
    dtype = hidden_states.dtype
    N = hidden_states.shape[0]
    sink_w = blk.sink_proj_w3.squeeze(0) if quiet_aux else blk.sink_proj.weight
    rel_w = blk.rel_proj_w3.squeeze(0) if quiet_aux else blk.rel_proj.weight

    if blk.is_sliding:
        h_in = hidden_states if blk.attn_res_query is None else M._block_attn_res_impl(
            normed_blocks, hidden_states, blk.attn_res_query, blk.eps
        )
        q_in = k_in = v_in = M.rms_norm_f32(h_in, blk.input_layernorm, blk.eps).to(dtype)
        q = M.scaled_l2_clip(F.linear(q_in, blk.q_proj.weight.to(dtype)).view(N, blk.H, blk.hd), blk.q_scale.view(blk.H, blk.hd), blk.qk_clip)
        k = M.l2_clip(sconv_fast(F.linear(k_in, blk.k_proj.weight.to(dtype)), blk.k_sconv, same1, same2, same3).view(N, blk.KV, blk.hd), blk.qk_clip)
        v = M.unweighted_rms_norm_f32(sconv_fast(F.linear(v_in, blk.v_proj.weight.to(dtype)), blk.v_sconv, same1, same2, same3).view(N, blk.KV, blk.hd), blk.eps).to(dtype)
        sinks = F.linear(q_in, sink_w.to(dtype)).float()
        if quiet_aux:
            sinks = sinks + blk.sink_bias.float()
        rel_raw = F.linear(q_in, blk.rel_linear.weight.to(dtype)).view(N, blk.H, blk.d_rel)
        rel_states = M.scaled_l2_clip(rel_raw, blk.rel_scale.view(blk.H, blk.d_rel), blk.rel_clip)
    else:
        qh, kh, vh = M._block_attn_res_impl(normed_blocks, hidden_states, blk.attn_res_query, blk.eps)
        q_in = M.rms_norm_f32(qh, blk.q_input_layernorm, blk.eps).to(dtype)
        k_in = M.rms_norm_f32(kh, blk.k_input_layernorm, blk.eps).to(dtype)
        v_in = M.rms_norm_f32(vh, blk.v_input_layernorm, blk.eps).to(dtype)
        ls = log_scale[:, None, None]
        q = M.scaled_l2_clip(F.linear(q_in, blk.q_proj.weight.to(dtype)).view(N, blk.H, blk.hd), blk.q_scale.view(blk.H, blk.hd), blk.qk_clip)
        if quiet_aux:
            k_conv = dyn_sconv_fast(F.linear(k_in, blk.k_proj.weight.to(dtype)), k_in, blk.k_sconv_static, blk.k_sconv_dyn_w.squeeze(0), same1, same2, same3, blk.KV, scale=dyn_scale).view(N, blk.KV, blk.hd)
            v_conv = dyn_sconv_fast(F.linear(v_in, blk.v_proj.weight.to(dtype)), v_in, blk.v_sconv_static, blk.v_sconv_dyn_w.squeeze(0), same1, same2, same3, blk.KV, scale=dyn_scale).view(N, blk.KV, blk.hd)
        else:
            k_conv = dyn_sconv_fast(F.linear(k_in, blk.k_proj.weight.to(dtype)), k_in, blk.k_sconv_static, blk.k_sconv_proj.weight, same1, same2, same3, blk.KV, scale=1.0 / 3.0).view(N, blk.KV, blk.hd)
            v_conv = dyn_sconv_fast(F.linear(v_in, blk.v_proj.weight.to(dtype)), v_in, blk.v_sconv_static, blk.v_sconv_proj.weight, same1, same2, same3, blk.KV, scale=1.0 / 3.0).view(N, blk.KV, blk.hd)
        k = M.l2_clip(k_conv, blk.qk_clip)
        if far_docrope:
            q = apply_partial_doc_rope(q, doc_start, rope_dim=4, base=256.0)
            k = apply_partial_doc_rope(k, doc_start, rope_dim=4, base=256.0)
        q = (q.float() * ls).to(dtype)
        v = M.unweighted_rms_norm_f32(v_conv, blk.eps).to(dtype)
        sinks = F.linear(q_in, sink_w.to(dtype)).float()
        if quiet_aux:
            sinks = sinks + blk.sink_bias.float()
        rel_raw = F.linear(q_in, blk.rel_linear.weight.to(dtype)).view(N, blk.H, blk.d_rel)
        rel_states = (M.scaled_l2_clip(rel_raw, blk.rel_scale.view(blk.H, blk.d_rel), blk.rel_clip).float() * ls).to(dtype)

    attn_out = M.inkling_attn_ref(q, k, v, rel_states, rel_w, sinks, cu_seqlens, blk.is_sliding, blk.window, blk.rel_ext)
    gate_o = torch.sigmoid(F.linear(q_in, blk.o_gate_proj.weight.to(dtype)).float())
    proj_o = F.linear((attn_out.reshape(N, -1).float() * gate_o).to(dtype), blk.o_proj.weight.to(dtype))
    a_f32 = sconv_fast(proj_o, blk.post_attn_sconv, same1, same2, same3).float()

    if blk.is_block_boundary:
        normed_br = M.unweighted_rms_norm_f32(hidden_states, blk.eps).to(dtype)
        mlp_blocks = [*normed_blocks, normed_br]
        residual = a_f32
    else:
        normed_br = None
        mlp_blocks = normed_blocks
        residual = hidden_states.float() + a_f32

    m_in = M._block_attn_res_impl(mlp_blocks, residual, blk.mlp_res_query, blk.eps)
    h_m = M.rms_norm_f32(m_in, blk.post_attention_layernorm, blk.eps).to(dtype)
    gate = F.linear(h_m, blk.gate_proj.weight.to(dtype))
    up = F.linear(h_m, blk.up_proj.weight.to(dtype))
    if canon_d:
        gu = sconv_fast(torch.cat([gate, up], dim=-1), blk.mlp_gu_sconv, same1, same2, same3, scale=1.0).float()
        gate_f, up_f = gu[:, :INTER], gu[:, INTER:]
    else:
        gate_f, up_f = gate.float(), up.float()
    act = (M.softcap(gate_f, blk.gate_cap) * torch.sigmoid(gate_f) * M.softcap(up_f, blk.up_cap)).to(dtype)
    m_out = F.linear(act, blk.down_proj.weight.to(dtype))
    m_f32 = sconv_fast(m_out, blk.post_mlp_sconv, same1, same2, same3).float()
    return (residual + m_f32).to(dtype), normed_br


def custom_hidden(net, ids_1d, cu_seqlens):
    eps = net.c["eps"]
    n_toks = ids_1d.numel()
    work_dt = torch.float32
    doc_start, doc_end, log_scale, same1, same2, same3 = M.build_doc_meta(
        cu_seqlens, n_toks, net.c["log_scaling_n_floor"], net.c["log_scaling_alpha"]
    )
    meta = (doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens)
    x_emb = net.embed(ids_1d)
    h0 = M.rms_norm(x_emb.float() * float(D), net.embed_norm, eps)
    if net.use_smear and net.smear_proj is not None and n_toks > 1:
        g_smear = torch.sigmoid((h0.float() * net.smear_proj.float()).sum(dim=-1, keepdim=True) + net.smear_bias.float())
        prev_h0 = F.pad(h0[:-1].float() * same1, (0, 0, 1, 0))
        h0 = h0.float() + g_smear * prev_h0
    hidden_states = h0.to(work_dt)
    normed_blocks = []
    mid_h = None
    for idx_l, blk in enumerate(net.layers):
        hidden_states, nbr = custom_block_fwd(blk, hidden_states, normed_blocks, meta)
        if nbr is not None:
            normed_blocks.append(nbr)
        if idx_l + 1 == len(net.layers) // 2:
            mid_h = hidden_states
    final_h = M._block_attn_res_impl(normed_blocks, hidden_states, net.final_input_query, eps)
    if use_backout and mid_h is not None:
        final_h = final_h - net.backout_lambda.float() * mid_h.float()
    return M.rms_norm_f32(final_h, net.norm, eps).to(work_dt)


out = {}
base_scale = (32.0 / float(D)) ** 0.5
for seed in (10, 11):
    rng = np.random.default_rng(seed * 1009 + 7)
    batch_indices = [rng.integers(0, len(train_arrs), size=B) for _ in range(STEPS)]
    net = build_net(seed)
    opt = OZ.ShardedInklingMuonH(
        net, rank=0, world=1, momentum=0.95, beta1=0.9, beta2=0.98, muon_beta2=0.95,
        mom_warm_steps=max(4, int(round(0.16 * STEPS))), wd_emb=0.005, head_row_eq=0.0,
    )
    canon_params = [blk.mlp_gu_sconv for blk in net.layers if hasattr(blk, "mlp_gu_sconv")]
    if canon_params:
        canon_ids = {id(p) for p in canon_params}
        opt.adam.param_groups[1]["params"] = [p for p in opt.adam.param_groups[1]["params"] if id(p) not in canon_ids]
        opt.adam.add_param_group({"params": canon_params, "lr": 0.0, "lr_scale": 3.0, "weight_decay": 0.0})

    quiet_fanin_params = []
    for blk in net.layers:
        for nm in ("k_sconv_dyn_w", "v_sconv_dyn_w", "sink_proj_w3"):
            if hasattr(blk, nm):
                quiet_fanin_params.append(getattr(blk, nm))
    if quiet_fanin_params:
        q_ids = {id(p) for p in quiet_fanin_params}
        opt.adam.param_groups[1]["params"] = [p for p in opt.adam.param_groups[1]["params"] if id(p) not in q_ids]
        opt.adam.add_param_group({"params": quiet_fanin_params, "lr": 0.0, "lr_scale": 2.0 / math.sqrt(D), "weight_decay": 0.0})

    n_muon_buckets = len(opt.groups)
    net.train()
    t0 = time.perf_counter()
    none_grads = None
    warm_st = max(4, int(round(0.12 * STEPS))
    )
    hold_st = int(round(0.76 * STEPS))
    for st in range(1, STEPS + 1):
        opt.zero_grads()
        b_idx = batch_indices[st - 1]
        arr = train_arrs[b_idx]
        w_m = train_wms[b_idx]
        x = torch.from_numpy(arr[:, :-1])
        y = torch.from_numpy(arr[:, 1:]).reshape(-1)
        wm = torch.from_numpy(w_m).reshape(-1)
        wm = wm / wm.sum().clamp(min=1e-6)
        cu, _ = M.doc_boundaries(x, eos_id=eos_id)
        h = custom_hidden(net, x.reshape(-1), cu)
        W_eff = opt.head_act.detach().requires_grad_(True)
        logits = F.linear(h, W_eff)
        loss = (F.cross_entropy(logits, y, reduction="none") * wm).sum()
        loss.backward()
        if st == 1:
            none_grads = [n for n, p in net.named_parameters() if n != "lm_head.weight" and p.grad is None]
        gW = W_eff.grad.detach().clone()
        if st <= warm_st:
            sched, cd = st / float(warm_st), 0.0
        elif st <= hold_st:
            sched, cd = 1.0, 0.0
        else:
            cd = (st - hold_st) / float(max(1, STEPS - hold_st))
            sched = max(0.05, 1.0 - 0.95 * cd)
        opt.step(0.022 * base_scale * sched, 0.004 * base_scale * sched, gW, [], mom_cd_frac=cd)
    dt = time.perf_counter() - t0
    opt.sync_fp32_to_model()
    net.eval()
    with torch.no_grad():
        vi = d["val_inps_t"]
        B_v, T_v = vi.shape
        cu_v, _ = M.doc_boundaries(vi, eos_id=eos_id)
        h_v = custom_hidden(net, vi.reshape(-1), cu_v)
        logits_raw = F.linear(h_v, net.lm_head.weight).view(B_v, T_v, V)
        ce_raw = F.cross_entropy(logits_raw.reshape(-1, V), d["val_tgts_t"].reshape(-1), reduction="none").view_as(d["val_tgts_t"])
        tbpb = float((ce_raw * d["val_tms_t"]).sum().item()) / (d["val_tool_bytes"] * LN2)
    out[str(seed)] = {
        "tool_bpb": round(tbpb, 5),
        "ms_per_step": round(1000.0 * dt / STEPS, 2),
        "muon_buckets": n_muon_buckets,
        "none_grads": none_grads,
    }
print(json.dumps({"arm": arm_name, "res": out}))
'''

if __name__ == "__main__":
    with open("/tmp/inkling12_s2_worker.py", "w") as f:
        f.write(WORKER)
    arms = [
        ("B1_b6_quiet_s3",    {"layers": 12, "block": 6, "steps": 48, "quiet_aux": True, "dyn_scale": 1.0 / 3.0}),
        ("B2_b6_quiet_s5",    {"layers": 12, "block": 6, "steps": 48, "quiet_aux": True, "dyn_scale": 1.0 / (5.0 ** 0.5)}),
        ("B3_b6_canonD",      {"layers": 12, "block": 6, "steps": 48, "canon_d": True}),
        ("B4_b6_quiet_canD",  {"layers": 12, "block": 6, "steps": 48, "quiet_aux": True, "dyn_scale": 1.0 / 3.0, "canon_d": True}),
        ("B5_b6_quiet_rope",  {"layers": 12, "block": 6, "steps": 48, "quiet_aux": True, "dyn_scale": 1.0 / 3.0, "far_docrope": True}),
        ("B6_b6_all3",        {"layers": 12, "block": 6, "steps": 48, "quiet_aux": True, "dyn_scale": 1.0 / 3.0, "canon_d": True, "far_docrope": True}),
        ("B7_b6_backout",     {"layers": 12, "block": 6, "steps": 48, "backout": True}),
        ("B8_W18_b6_s32",     {"layers": 18, "block": 6, "steps": 32}),
    ]
    t0 = time.perf_counter()
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    rows = {
        "B0_W12_b6_ctrl": {
            "10": {"tool_bpb": 2.18026, "ms_per_step": 759.5, "muon_buckets": 6, "none_grads": []},
            "11": {"tool_bpb": 2.22358, "ms_per_step": 759.5, "muon_buckets": 6, "none_grads": []},
        }
    }
    for i in range(0, len(arms), 4):
        batch = arms[i:i + 4]
        procs = [
            (n, subprocess.Popen([sys.executable, "/tmp/inkling12_s2_worker.py", n, json.dumps(cfg)],
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env))
            for n, cfg in batch
        ]
        for n, p in procs:
            so, se = p.communicate()
            if p.returncode != 0:
                print("ERR", n, se)
                sys.exit(1)
            rows[n] = json.loads(so.strip().splitlines()[-1])["res"]
            r10, r11 = rows[n]["10"], rows[n]["11"]
            print(f"[done {time.perf_counter()-t0:5.1f}s] {n:18s} | s10={r10['tool_bpb']:.5f} s11={r11['tool_bpb']:.5f} | mean={0.5*(r10['tool_bpb']+r11['tool_bpb']):.5f} | buckets={r10['muon_buckets']} | {0.5*(r10['ms_per_step']+r11['ms_per_step']):6.1f} ms/st | none={r10['none_grads']}", flush=True)
    with open("/tmp/inkling12_stage2_results.json", "w") as f:
        json.dump(rows, f, indent=2)
    base_m = 2.20192
    print("\n=== STAGE 2 SUMMARY (vs `B0_W12_b6_ctrl` = 2.20192, `A0_W12_b3_ctrl` = 2.27381) ===")
    for n in ["B0_W12_b6_ctrl"] + [a[0] for a in arms]:
        r10, r11 = rows[n]["10"], rows[n]["11"]
        m = 0.5 * (r10["tool_bpb"] + r11["tool_bpb"])
        wins = int(r10["tool_bpb"] < 2.18026) + int(r11["tool_bpb"] < 2.22358)
        print(f"  {n:18s} | s10={r10['tool_bpb']:.5f} s11={r11['tool_bpb']:.5f} | mean={m:.5f} (Δ_b6={m-base_m:+.5f} [{wins}/2], Δ_b3={m-2.27381:+.5f}) | buckets={r10['muon_buckets']} | none={r10['none_grads']}")
