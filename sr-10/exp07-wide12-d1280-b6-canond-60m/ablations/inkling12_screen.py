"""10-Arm x 2-Seed Unseen-Repo `/data/train` Single-Factor Screen on 1-Pass `12L x D=1280` Inkling 2 Mini:
  A0_W12_b3_ctrl   : 12L x 1p, D=40 (->1280), I=120 (->3840), H=5, KV=1, hd=8, block=3, Smear=True, 48 steps
  A1_W12_b6_ctrl   : 12L x 1p, block=6 (tests block=3 vs block=6 on 12L x 1p)
  A2_quiet_dynsconv: A0 + QuietDynSConv (zero-init 3D Adam [KV, 4, D] on Full-32K k/v_sconv_proj, /sqrt(5) gain; fixes NorMuonH std=1.0 K/V scrambling)
  A3_quiet_relsink : A0 + QuietRelSink (rel_proj std=0.02 + sink_proj zero-init in unconstrained Adam; fixes NorMuonH PolarExpress lag-table sphere lock)
  A4_far_docrope   : A0 + Partial <eos>-isolated DocRoPE (50% hd) on Full-32K layers (L5, L11) ONLY (disambiguates lag >= 1024 recency)
  A5_canonD_lr3    : A0 + <eos>-isolated zero-init 4-tap Pre-SwiGLU Canon-D (lr_scale=3.0, wd=0.0)
  A6_hydra_mem     : A0 + <eos>-isolated Hydra {2,3}-gram depth source (zero-init tanh gate * rms_norm(proj(norm(cat))))
  A7_backout       : A0 + NextTransformer zero-init mid-trunk Backout before final RMSNorm
  A8_key_rmsnorm   : A0 + KeyRMSNorm (unweighted_rms_norm_f32(k_conv) matching V & NextTransformer QK-norm)
  A9_W18_b3_s32    : 18L x 1p, D=40, block=3, 32 iso-wall steps (12L vs 18L iso-wall-time check)
"""
import json, math, os, subprocess, sys, time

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
BLOCK = int(kw.get("block", 3))
INV_SQRT5 = 1.0 / math.sqrt(5.0)

quiet_dynsconv = bool(kw.get("quiet_dynsconv", False))
quiet_relsink = bool(kw.get("quiet_relsink", False))
far_docrope = bool(kw.get("far_docrope", False))
canon_d = bool(kw.get("canon_d", False))
hydra_mem = bool(kw.get("hydra_mem", False))
use_backout = bool(kw.get("backout", False))
key_rmsnorm = bool(kw.get("key_rmsnorm", False))


def sconv_fast(x: torch.Tensor, w3: torch.Tensor, s1: torch.Tensor, s2: torch.Tensor, s3: torch.Tensor, scale: float = INV_SQRT5) -> torch.Tensor:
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


def dyn_sconv_fast(x, dyn_in, static_w3, w_proj_2d, s1, s2, s3, num_heads, scale: float = 1.0 / 3.0):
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


# Verify exact 0.00e+00 parity with reference M.static_sconv and M.dynamic_sconv
with torch.no_grad():
    _tx = torch.randn(17, 16)
    _tw = torch.randn(4, 1, 16) * 0.05
    _s1 = torch.ones(16, 1); _s1[5] = 0.0
    _s2 = torch.ones(15, 1); _s2[4:6] = 0.0
    _s3 = torch.ones(14, 1); _s3[3:6] = 0.0
    assert (sconv_fast(_tx, _tw, _s1, _s2, _s3) - M.static_sconv(_tx, _tw, _s1, _s2, _s3)).abs().max().item() < 1e-6
    _di = torch.randn(17, 24)
    _dpw = torch.randn(8, 24) * 0.05
    assert (dyn_sconv_fast(_tx, _di, _tw, _dpw, _s1, _s2, _s3, 2) - M.dynamic_sconv(_tx, _di, _tw, _dpw, _s1, _s2, _s3, 2)).abs().max().item() < 1e-6


def apply_partial_doc_rope(x_nhd: torch.Tensor, doc_start: torch.Tensor, rope_dim: int = 4, base: float = 10000.0) -> torch.Tensor:
    """<eos>-isolated Partial RoPE on first `rope_dim` even/odd dims of [N, H, hd] (preserves L2 norm identically!)."""
    N, H_, hd_ = x_nhd.shape
    pos = (torch.arange(N, device=x_nhd.device, dtype=torch.float32) - doc_start.float())  # [N], resets to 0 at every <eos>!
    half = rope_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=x_nhd.device, dtype=torch.float32) / float(half)))
    angles = pos[:, None] * inv_freq[None, :]  # [N, half]
    cos = torch.cos(angles)[:, None, :]
    sin = torch.sin(angles)[:, None, :]
    xr = x_nhd[:, :, :rope_dim].float()
    x_pass = x_nhd[:, :, rope_dim:]
    x1, x2 = xr[:, :, 0::2], xr[:, :, 1::2]
    y1 = x1 * cos - x2 * sin
    y2 = x1 * sin + x2 * cos
    yr = torch.stack([y1, y2], dim=-1).reshape(N, H_, rope_dim).to(x_nhd.dtype)
    return torch.cat([yr, x_pass], dim=-1)


MULTIPLIERS = (
    (1000003, 999983, 999979),
    (1300021, 1299989, 1299971),
    (1600033, 1599997, 1599991),
    (1900009, 1899997, 1899991),
)


def _largest_prime_at_most(n: int) -> int:
    while n >= 2:
        i = 2
        ok = True
        while i * i <= n:
            if n % i == 0:
                ok = False
                break
            i += 1
        if ok:
            return n
        n -= 1
    raise ValueError(n)


class HydraNgramSource(nn.Module):
    def __init__(self, vocab: int, width: int, orders=(2, 3), heads: int = 2, rows: int = 4096, head_dim: int = 8, eps: float = 1e-6):
        super().__init__()
        self.orders = tuple(orders)
        self.heads = int(heads)
        self.head_dim = int(head_dim)
        self.total_ng_dim = len(self.orders) * self.heads * self.head_dim
        self.pad_id = int(vocab)
        self.eps = float(eps)
        sizes = []
        sz = int(rows)
        for _ in range(len(self.orders) * self.heads):
            sz = _largest_prime_at_most(sz)
            sizes.append(sz)
            sz -= 1
        self.sizes = tuple(sizes)
        self.tables = nn.ModuleList([nn.Embedding(s, self.head_dim) for s in self.sizes])
        self.proj = nn.Linear(self.total_ng_dim, width, bias=False)
        self.gate = nn.Parameter(torch.zeros(width))

    def forward(self, ids_1d: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, work_dt: torch.dtype):
        N = ids_1d.shape[0]
        id0 = ids_1d.long()
        if N > 1:
            s1_b = same1.squeeze(-1) > 0.5
            prev1 = torch.where(s1_b, id0[:-1], torch.full_like(id0[:-1], self.pad_id))
            id1 = torch.cat([id0.new_full((1,), self.pad_id), prev1], dim=0)
        else:
            id1 = torch.full_like(id0, self.pad_id)
        if N > 2:
            s2_b = same2.squeeze(-1) > 0.5
            prev2 = torch.where(s2_b, id0[:-2], torch.full_like(id0[:-2], self.pad_id))
            id2 = torch.cat([id0.new_full((2,), self.pad_id), prev2], dim=0)
        else:
            id2 = torch.full_like(id0, self.pad_id)
        parts = []
        slot = 0
        for order in self.orders:
            for _ in range(self.heads):
                m = MULTIPLIERS[slot]
                code = id0 * m[0] + (id1 + 1) * m[1]
                if order >= 3:
                    code = code + (id2 + 1) * m[2]
                parts.append(self.tables[slot](torch.remainder(code, self.sizes[slot])))
                slot += 1
        cat_ng = torch.cat(parts, dim=-1).float() * float(self.total_ng_dim)
        normed_ng = M.unweighted_rms_norm_f32(cat_ng, self.eps).to(work_dt)
        mem = F.linear(normed_ng, self.proj.weight.to(work_dt))
        normed_mem = M.unweighted_rms_norm_f32(mem, self.eps).float()
        return (torch.tanh(self.gate.float()) * normed_mem).to(work_dt)


def build_net(seed: int):
    l_end = max(BLOCK, LAYERS - BLOCK)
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
        loop_start=BLOCK, loop_end=l_end,
        loop_num_passes=1, loop_gate_rank=8,
        eps=1e-6, seq_len=T, checkpoint_loop=False,
        use_smear=True, head_bias=False,
    )
    net = M.Inkling2Mini(c)
    net.init_weights(seed)

    # Apply strictly isolated 1-factor modifications AFTER base init_weights(seed) so base RNG draws are 100% identical!
    sconv_std = 0.02
    g_aux = torch.Generator(device="cpu").manual_seed(seed + 55555)
    for blk in net.layers:
        if quiet_dynsconv and not blk.is_sliding:
            # Replace 2D NorMuonH k/v_sconv_proj with 3D zero-init Adam parameter [1, KV*4, D] & sconv_std static taps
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
                blk.k_sconv_static.copy_(tk * sconv_std)
                blk.v_sconv_static.copy_(tv * sconv_std)
        if quiet_relsink:
            # Store rel_proj [1, rel_ext, d_rel] (std=0.02 per HF Inkling) & sink_proj [1, H, D] (zero-init) + sink_bias [H] in Adam!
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
        if hydra_mem and blk.layer_idx == 0 and blk.attn_res_query is None:
            blk.attn_res_query = nn.Parameter(torch.zeros(D))

    if hydra_mem:
        net.hydra_mem = HydraNgramSource(V, D, orders=(2, 3), heads=2, rows=2048, head_dim=8, eps=1e-6)
        with torch.no_grad():
            d_ng = float(net.hydra_mem.total_ng_dim)
            for tbl in net.hydra_mem.tables:
                t = torch.empty_like(tbl.weight)
                nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g_aux)
                tbl.weight.copy_(t / d_ng)
            tp = torch.empty_like(net.hydra_mem.proj.weight)
            nn.init.trunc_normal_(tp, 0.0, 1.0, -3.0, 3.0, generator=g_aux)
            net.hydra_mem.proj.weight.copy_(tp / math.sqrt(d_ng))
            net.hydra_mem.gate.zero_()
        net.layers[0]._hydra_proj_ref = net.hydra_mem.proj
    else:
        net.hydra_mem = None

    if use_backout:
        net.backout_lambda = nn.Parameter(torch.zeros(D))
    else:
        net.register_parameter("backout_lambda", None)
    return net


def custom_block_fwd(blk, hidden_states, normed_blocks, meta):
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens = meta
    dtype = hidden_states.dtype
    N = hidden_states.shape[0]
    sink_w = blk.sink_proj_w3.squeeze(0) if quiet_relsink else blk.sink_proj.weight
    rel_w = blk.rel_proj_w3.squeeze(0) if quiet_relsink else blk.rel_proj.weight

    if blk.is_sliding:
        h_in = hidden_states if blk.attn_res_query is None else M._block_attn_res_impl(
            normed_blocks, hidden_states, blk.attn_res_query, blk.eps
        )
        q_in = k_in = v_in = M.rms_norm_f32(h_in, blk.input_layernorm, blk.eps).to(dtype)
        q = M.scaled_l2_clip(F.linear(q_in, blk.q_proj.weight.to(dtype)).view(N, blk.H, blk.hd), blk.q_scale.view(blk.H, blk.hd), blk.qk_clip)
        k_conv = sconv_fast(F.linear(k_in, blk.k_proj.weight.to(dtype)), blk.k_sconv, same1, same2, same3).view(N, blk.KV, blk.hd)
        k = M.unweighted_rms_norm_f32(k_conv, blk.eps).to(dtype) if key_rmsnorm else M.l2_clip(k_conv, blk.qk_clip)
        v_conv = sconv_fast(F.linear(v_in, blk.v_proj.weight.to(dtype)), blk.v_sconv, same1, same2, same3).view(N, blk.KV, blk.hd)
        v = M.unweighted_rms_norm_f32(v_conv, blk.eps).to(dtype)
        sinks = F.linear(q_in, sink_w.to(dtype)).float()
        if quiet_relsink:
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
        if quiet_dynsconv:
            k_conv = dyn_sconv_fast(F.linear(k_in, blk.k_proj.weight.to(dtype)), k_in, blk.k_sconv_static, blk.k_sconv_dyn_w.squeeze(0), same1, same2, same3, blk.KV, scale=INV_SQRT5).view(N, blk.KV, blk.hd)
            v_conv = dyn_sconv_fast(F.linear(v_in, blk.v_proj.weight.to(dtype)), v_in, blk.v_sconv_static, blk.v_sconv_dyn_w.squeeze(0), same1, same2, same3, blk.KV, scale=INV_SQRT5).view(N, blk.KV, blk.hd)
        else:
            k_conv = dyn_sconv_fast(F.linear(k_in, blk.k_proj.weight.to(dtype)), k_in, blk.k_sconv_static, blk.k_sconv_proj.weight, same1, same2, same3, blk.KV, scale=1.0 / 3.0).view(N, blk.KV, blk.hd)
            v_conv = dyn_sconv_fast(F.linear(v_in, blk.v_proj.weight.to(dtype)), v_in, blk.v_sconv_static, blk.v_sconv_proj.weight, same1, same2, same3, blk.KV, scale=1.0 / 3.0).view(N, blk.KV, blk.hd)
        k = M.unweighted_rms_norm_f32(k_conv, blk.eps).to(dtype) if key_rmsnorm else M.l2_clip(k_conv, blk.qk_clip)
        if far_docrope:
            q = apply_partial_doc_rope(q, doc_start, rope_dim=4, base=256.0)
            k = apply_partial_doc_rope(k, doc_start, rope_dim=4, base=256.0)
        q = (q.float() * ls).to(dtype)
        v = M.unweighted_rms_norm_f32(v_conv, blk.eps).to(dtype)
        sinks = F.linear(q_in, sink_w.to(dtype)).float()
        if quiet_relsink:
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
    if net.hydra_mem is not None:
        normed_blocks.append(net.hydra_mem(ids_1d, same1, same2, work_dt))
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
    extra_adam = []
    if net.hydra_mem is not None:
        ng_tbl_params = [t.weight for t in net.hydra_mem.tables]
        opt.adam.add_param_group({"params": ng_tbl_params, "lr": 0.0, "lr_scale": 1.0, "weight_decay": 0.005})
        extra_adam.extend(ng_tbl_params)
    else:
        ng_tbl_params = []

    # Give Canon-D 3.0x lr_scale per sr-08 (#45e5edb) finding
    canon_params = [blk.mlp_gu_sconv for blk in net.layers if hasattr(blk, "mlp_gu_sconv")]
    # Note: canon_params are already in opt.non_2d at lr_scale=1.0; multiply their grad by 3.0 before step for exact lr_scale=3.0 in Adam?
    # Wait: Adam is scale-invariant to constant grad scaling! To give lr_scale=3.0 in Adam, move them to their own param_group with lr_scale=3.0:
    if canon_params:
        canon_ids = {id(p) for p in canon_params}
        opt.adam.param_groups[1]["params"] = [p for p in opt.adam.param_groups[1]["params"] if id(p) not in canon_ids]
        opt.adam.add_param_group({"params": canon_params, "lr": 0.0, "lr_scale": 3.0, "weight_decay": 0.0})

    # For QuietDynSConv (`[1, KV*4, D]`) and QuietRelSink (`sink_proj_w3 [1, H, D]`), muP fan-in coherent-sign Adam lr_scale = 2.0 / sqrt(D) -> ~0.316 at D=40
    quiet_fanin_params = []
    for blk in net.layers:
        for nm in ("k_sconv_dyn_w", "v_sconv_dyn_w", "sink_proj_w3"):
            if hasattr(blk, nm):
                quiet_fanin_params.append(getattr(blk, nm))
    if quiet_fanin_params:
        q_ids = {id(p) for p in quiet_fanin_params}
        opt.adam.param_groups[1]["params"] = [p for p in opt.adam.param_groups[1]["params"] if id(p) not in q_ids]
        opt.adam.add_param_group({"params": quiet_fanin_params, "lr": 0.0, "lr_scale": 2.0 / math.sqrt(D), "weight_decay": 0.0})

    total_params = sum(p.numel() for p in net.parameters())
    emb_like = net.embed.weight.numel() + net.lm_head.weight.numel() + sum(p.numel() for p in ng_tbl_params)
    non_emb_params = total_params - emb_like
    n_muon_buckets = len(opt.groups)

    net.train()
    t0 = time.perf_counter()
    none_grads = None
    warm_st = max(4, int(round(0.12 * STEPS)))
    hold_st = int(round(0.76 * STEPS))
    for st in range(1, STEPS + 1):
        opt.zero_grads()
        for p in extra_adam:
            p.grad = None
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
        if extra_adam:
            torch.nn.utils.clip_grad_norm_(extra_adam, 1.0)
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
        "non_embed_params": non_emb_params,
        "muon_buckets": n_muon_buckets,
        "none_grads": none_grads,
    }
print(json.dumps({"arm": arm_name, "res": out}))
'''

if __name__ == "__main__":
    with open("/tmp/inkling12_worker.py", "w") as f:
        f.write(WORKER)
    arms = [
        ("A0_W12_b3_ctrl",    {"layers": 12, "block": 3, "steps": 48}),
        ("A1_W12_b6_ctrl",    {"layers": 12, "block": 6, "steps": 48}),
        ("A2_quiet_dynsconv", {"layers": 12, "block": 3, "steps": 48, "quiet_dynsconv": True}),
        ("A3_quiet_relsink",  {"layers": 12, "block": 3, "steps": 48, "quiet_relsink": True}),
        ("A4_far_docrope",    {"layers": 12, "block": 3, "steps": 48, "far_docrope": True}),
        ("A5_canonD_lr3",     {"layers": 12, "block": 3, "steps": 48, "canon_d": True}),
        ("A6_hydra_mem",      {"layers": 12, "block": 3, "steps": 48, "hydra_mem": True}),
        ("A7_backout",        {"layers": 12, "block": 3, "steps": 48, "backout": True}),
        ("A8_key_rmsnorm",    {"layers": 12, "block": 3, "steps": 48, "key_rmsnorm": True}),
        ("A9_W18_b3_s32",     {"layers": 18, "block": 3, "steps": 32}),
    ]
    t0 = time.perf_counter()
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    rows = {}
    for i in range(0, len(arms), 4):
        batch = arms[i:i + 4]
        procs = [
            (n, subprocess.Popen([sys.executable, "/tmp/inkling12_worker.py", n, json.dumps(cfg)],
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
    with open("/tmp/inkling12_screen_results.json", "w") as f:
        json.dump(rows, f, indent=2)
    base_m = 0.5 * (rows["A0_W12_b3_ctrl"]["10"]["tool_bpb"] + rows["A0_W12_b3_ctrl"]["11"]["tool_bpb"])
    print("\n=== SUMMARY (Unseen `/data/train` Repos, 2 Seeds vs `A0_W12_b3_ctrl`) ===")
    for n, _ in arms:
        r10, r11 = rows[n]["10"], rows[n]["11"]
        m = 0.5 * (r10["tool_bpb"] + r11["tool_bpb"])
        ms = 0.5 * (r10["ms_per_step"] + r11["ms_per_step"])
        wins = int(r10["tool_bpb"] < rows["A0_W12_b3_ctrl"]["10"]["tool_bpb"]) + int(r11["tool_bpb"] < rows["A0_W12_b3_ctrl"]["11"]["tool_bpb"])
        print(f"  {n:18s} | s10={r10['tool_bpb']:.5f} s11={r11['tool_bpb']:.5f} | mean={m:.5f} (Δ={m-base_m:+.5f}, {wins}/2) | buckets={r10['muon_buckets']} | {ms:6.1f} ms/st | non_emb={r10['non_embed_params']} | none={r10['none_grads']}")
