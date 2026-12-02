"""SM90 ZeRO-1 Optimizer Engine for `sr-23/exp04` Group B Data-Efficiency Screen.

Supports:
  1. `muon_mode="normuonh"` (Arm 0/3/4/5/6/7): Exact `sr-37/exp03` True-Axis PolarExpress NorMuonH + Global-Frobenius
     `lm_head` AdamH + decoupled `AdamW(weight_decay=emb_wd)` on `[embed] + surface_embed` (`0.0` WD on 1D norms/gates).
  2. `muon_mode="muon_sw_block"` (Arm 1 — Qiu et al. 2025 + Apte 2026 `Muon-SW` + Su 2025):
     Per-subblock `[D, D]` PolarExpress orthogonalization on stacked `(D, 2*D)` (`w_u^T, w_o`) + schedule-scaled
     decoupled sliding-horizon matrix decay (`gamma_t = gamma_max * (lr_t / lr_max)^2`, ~2-pass forgetting horizon,
     cooldown-invariant stationary norm).
  3. `muon_mode="aurora_radial_brake"` (Arm 2 — Abrahamsen 2026 Radial Brake + Dewulf et al. 2026 Aurora):
     Square-root Ruiz column-leverage equilibration before PolarExpress on wide rectangular `(D, d_ff)` / `(D, 2*D)`
     matrices + `0.5x` outward-only Radial Brake (100% inward contraction, `0.5x` outward radial damping).
"""
import os
import torch
import torch.distributed as dist

PE_COEFFS = (
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
)


def polar_express_fp32(G, eps: float = 1e-6):
    tr = G.shape[-2] > G.shape[-1]
    X = (G.mT if tr else G).float()
    X = X / (torch.linalg.matrix_norm(X, keepdim=True) * 1.02 + eps)
    for a, b, c in PE_COEFFS:
        S = X @ X.mT
        X = a * X + (b * S + c * (S @ S)) @ X
    return X.mT if tr else X


def norm_preserving(P, U, lr):
    pn = torch.linalg.matrix_norm(P, keepdim=True)
    un = torch.linalg.matrix_norm(U, keepdim=True).clamp(min=1e-10)
    newp = P - lr * U * pn / un
    return newp / torch.linalg.matrix_norm(newp, keepdim=True).clamp(min=1e-10) * pn


def radial_brake_step(P, U, P_s0, lr, out_damp: float = 0.5, min_mult: float = 0.70, max_mult: float = 1.30):
    """Abrahamsen (2026) outward-only Radial Brake: 100% inward contraction, `0.5x` outward radial growth."""
    r = torch.linalg.matrix_norm(P, keepdim=True).clamp(min=1e-10)
    un = torch.linalg.matrix_norm(U, keepdim=True).clamp(min=1e-10)
    cand = P - lr * U * (r / un)
    r_cand = torch.linalg.matrix_norm(cand, keepdim=True).clamp(min=1e-10)
    dr = r_cand - r
    r_braked = torch.where(dr > 0.0, r + out_damp * dr, r_cand)
    r_target = torch.minimum(torch.maximum(r_braked, P_s0 * min_mult), P_s0 * max_mult)
    return cand * (r_target / r_cand)


def muon_sw_contracted_step(P, U, P_s0, lr, sw_gamma, min_mult: float = 0.72, max_mult: float = 1.28):
    """Apte (2026) `Muon-SW` + Su (2025) schedule-scaled sliding-horizon contraction anchored to HyperP `s_0`."""
    un = torch.linalg.matrix_norm(U, keepdim=True).clamp(min=1e-10)
    cand = P * (1.0 - sw_gamma) - lr * U * (P_s0 / un)
    r_cand = torch.linalg.matrix_norm(cand, keepdim=True).clamp(min=1e-10)
    r_clamped = torch.minimum(torch.maximum(r_cand, P_s0 * min_mult), P_s0 * max_mult)
    return cand * (r_clamped / r_cand)


# ---- Mode 0: NorMuonH (Arm 0, 3, 4, 5, 6, 7) ----

def _muon_shard_step_row(P_sh, P_s0, g_raw_sh, buf_sh, v_buf_sh, clip_coef, mom, lr, v_alpha, bc2, sw_gamma, act_dtype: torch.dtype):
    g_sh = g_raw_sh.float() * clip_coef
    buf_sh.mul_(mom).add_(g_sh)
    U_sh = g_sh + mom * buf_sh
    O = polar_express_fp32(U_sh)
    v_mean = O.square().mean(dim=-1, keepdim=True)
    v_buf_sh.lerp_(v_mean, v_alpha)
    v_hat = v_buf_sh / bc2
    O_eq = O * v_hat.clamp(min=1e-12).rsqrt()
    newP = norm_preserving(P_sh, O_eq, lr)
    P_sh.copy_(newP)
    return newP.to(act_dtype)


def _muon_shard_step_col(P_sh, P_s0, g_raw_sh, buf_sh, v_buf_sh, clip_coef, mom, lr, v_alpha, bc2, sw_gamma, act_dtype: torch.dtype):
    g_sh = g_raw_sh.float() * clip_coef
    buf_sh.mul_(mom).add_(g_sh)
    U_sh = g_sh + mom * buf_sh
    O = polar_express_fp32(U_sh)
    v_mean = O.square().mean(dim=-2, keepdim=True)
    v_buf_sh.lerp_(v_mean, v_alpha)
    v_hat = v_buf_sh / bc2
    O_eq = O * v_hat.clamp(min=1e-12).rsqrt()
    newP = norm_preserving(P_sh, O_eq, lr)
    P_sh.copy_(newP)
    return newP.to(act_dtype)


# ---- Mode 1: Muon-SW + Subblock PolarExpress (Arm 1: Qiu et al. 2025 + Apte 2026) ----

def _muon_sw_step_row(P_sh, P_s0, g_raw_sh, buf_sh, v_buf_sh, clip_coef, mom, lr, v_alpha, bc2, sw_gamma, act_dtype: torch.dtype):
    g_sh = g_raw_sh.float() * clip_coef
    buf_sh.mul_(mom).add_(g_sh)
    U_sh = g_sh + mom * buf_sh
    B_n, d_out, d_in = U_sh.shape
    if d_out > d_in and (d_out % d_in == 0):
        k_blk = d_out // d_in
        U_blk = U_sh.reshape(B_n * k_blk, d_in, d_in)
        O = polar_express_fp32(U_blk).reshape(B_n, d_out, d_in)
    else:
        O = polar_express_fp32(U_sh)
    v_mean = O.square().mean(dim=-1, keepdim=True)
    v_buf_sh.lerp_(v_mean, v_alpha)
    v_hat = v_buf_sh / bc2
    O_eq = O * v_hat.clamp(min=1e-12).rsqrt()
    newP = muon_sw_contracted_step(P_sh, O_eq, P_s0, lr, sw_gamma)
    P_sh.copy_(newP)
    return newP.to(act_dtype)


def _muon_sw_step_col(P_sh, P_s0, g_raw_sh, buf_sh, v_buf_sh, clip_coef, mom, lr, v_alpha, bc2, sw_gamma, act_dtype: torch.dtype):
    g_sh = g_raw_sh.float() * clip_coef
    buf_sh.mul_(mom).add_(g_sh)
    U_sh = g_sh + mom * buf_sh
    B_n, d_out, d_in = U_sh.shape
    if d_in > d_out and (d_in % d_out == 0):
        # Qiu et al. (2025): independent square `[D, D]` PolarExpress per GAU `(k=2)` and `3*D` SwiGLU `(k=3)` subblock
        k_blk = d_in // d_out
        U_blk = U_sh.reshape(B_n, d_out, k_blk, d_out).permute(0, 2, 1, 3).reshape(B_n * k_blk, d_out, d_out)
        O_blk = polar_express_fp32(U_blk)
        O = O_blk.reshape(B_n, k_blk, d_out, d_out).permute(0, 2, 1, 3).reshape(B_n, d_out, d_in)
    else:
        O = polar_express_fp32(U_sh)
    v_mean = O.square().mean(dim=-2, keepdim=True)
    v_buf_sh.lerp_(v_mean, v_alpha)
    v_hat = v_buf_sh / bc2
    O_eq = O * v_hat.clamp(min=1e-12).rsqrt()
    newP = muon_sw_contracted_step(P_sh, O_eq, P_s0, lr, sw_gamma)
    P_sh.copy_(newP)
    return newP.to(act_dtype)


# ---- Mode 2: Aurora Rectangular Balancing + Outward Radial Brake (Arm 2: Abrahamsen 2026 + Dewulf et al. 2026) ----

def _aurora_rb_step_row(P_sh, P_s0, g_raw_sh, buf_sh, v_buf_sh, clip_coef, mom, lr, v_alpha, bc2, sw_gamma, act_dtype: torch.dtype):
    g_sh = g_raw_sh.float() * clip_coef
    buf_sh.mul_(mom).add_(g_sh)
    U_sh = g_sh + mom * buf_sh
    O = polar_express_fp32(U_sh)
    v_mean = O.square().mean(dim=-1, keepdim=True)
    v_buf_sh.lerp_(v_mean, v_alpha)
    v_hat = v_buf_sh / bc2
    O_eq = O * v_hat.clamp(min=1e-12).rsqrt()
    newP = radial_brake_step(P_sh, O_eq, P_s0, lr, out_damp=0.5)
    P_sh.copy_(newP)
    return newP.to(act_dtype)


def _aurora_rb_step_col(P_sh, P_s0, g_raw_sh, buf_sh, v_buf_sh, clip_coef, mom, lr, v_alpha, bc2, sw_gamma, act_dtype: torch.dtype):
    g_sh = g_raw_sh.float() * clip_coef
    buf_sh.mul_(mom).add_(g_sh)
    U_sh = g_sh + mom * buf_sh
    # Dewulf et al. (2026) Aurora: pre-Polar square-root Ruiz column-RMS equilibration across wide `d_in` neurons
    col_rms = (U_sh.square().mean(dim=-2, keepdim=True) + 1e-12).sqrt()
    mean_rms = col_rms.mean(dim=-1, keepdim=True).clamp(min=1e-12)
    rel_rms = (col_rms / mean_rms).clamp(min=0.25, max=4.0)
    U_bal = U_sh * rel_rms.rsqrt()
    O = polar_express_fp32(U_bal)
    v_mean = O.square().mean(dim=-2, keepdim=True)
    v_buf_sh.lerp_(v_mean, v_alpha)
    v_hat = v_buf_sh / bc2
    O_eq = O * v_hat.clamp(min=1e-12).rsqrt()
    newP = radial_brake_step(P_sh, O_eq, P_s0, lr, out_damp=0.5)
    # Gentle per-neuron column runaway cap (`<= 1.65x` mean column RMS) preventing dead/dominant SwiGLU pairs
    p_col_rms = (newP.square().mean(dim=-2, keepdim=True) + 1e-12).sqrt()
    p_cap = 1.65 * p_col_rms.mean(dim=-1, keepdim=True)
    newP = newP * torch.clamp(p_cap / p_col_rms, max=1.0)
    P_sh.copy_(newP)
    return newP.to(act_dtype)


def _adamh_sharded_part1(W_sh, g_sh, mu_sh, nu_sh, clip_coef, b1: float, one_m_b2_t, bc1, bc2, eps: float):
    gf = g_sh.float() * clip_coef
    mu_sh.lerp_(gf, 1.0 - b1)
    nu_sh.lerp_(gf * gf, one_m_b2_t)
    u_sh = (mu_sh / bc1) / ((nu_sh / bc2).sqrt() + eps)
    wf = W_sh.double()
    uf = u_sh.double()
    scalars = torch.stack((uf.square().sum(), (wf * uf).sum(), wf.square().sum()))
    return u_sh, scalars


def _adamh_sharded_part2(W_sh, u_sh, scalars_tot, lr, act_dtype: torch.dtype):
    u_sq = scalars_tot[0]
    wu_dot = scalars_tot[1]
    w_sq = scalars_tot[2]
    pn = w_sq.clamp(min=1e-24).sqrt()
    un = u_sq.clamp(min=1e-20).sqrt()
    alpha = lr.double() * pn / un
    new_sq = (w_sq - 2.0 * alpha * wu_dot + alpha * alpha * u_sq).clamp(min=1e-24)
    scale = (pn / new_sq.sqrt()).float()
    alpha_f = alpha.float()
    newW = (W_sh - alpha_f * u_sh) * scale
    W_sh.copy_(newW)
    return newW.to(act_dtype)


_MODE_FNS = {
    "normuonh": (_muon_shard_step_row, _muon_shard_step_col),
    "muon_sw_block": (_muon_sw_step_row, _muon_sw_step_col),
    "aurora_radial_brake": (_aurora_rb_step_row, _aurora_rb_step_col),
}
_COMPILED_MODE_FNS = {}
_adamh_sh1_c = _adamh_sharded_part1
_adamh_sh2_c = _adamh_sharded_part2


def compile_optim_helpers(muon_mode: str = "normuonh", **kw):
    global _adamh_sh1_c, _adamh_sh2_c
    if muon_mode not in _MODE_FNS:
        raise ValueError(f"Unknown muon_mode={muon_mode!r}")
    if muon_mode not in _COMPILED_MODE_FNS:
        fn_r, fn_c = _MODE_FNS[muon_mode]
        _COMPILED_MODE_FNS[muon_mode] = (torch.compile(fn_r, **kw), torch.compile(fn_c, **kw))
    if _adamh_sh1_c is _adamh_sharded_part1:
        _adamh_sh1_c = torch.compile(_adamh_sharded_part1, **kw)
        _adamh_sh2_c = torch.compile(_adamh_sharded_part2, **kw)


enable_compiled_helpers = compile_optim_helpers


class ShardedSplitMuonH:
    """SM90 ZeRO-1 Optimizer with Decoupled `emb_wd` + Switchable `{normuonh, muon_sw_block, aurora_radial_brake}`."""

    def __init__(
        self,
        model,
        rank: int = 0,
        world: int = 1,
        momentum: float = 0.95,
        beta1: float = 0.9,
        beta2: float = 0.98,
        muon_beta2: float = 0.95,
        horizon_b2: bool = True,
        eps: float = 1e-20,
        max_grad_norm: float = 1.0,
        mom_warm_steps: int = 200,
        emb_wd: float = 0.03,
        muon_mode: str = "normuonh",
        muon_sw_gamma_max: float = 4.5e-4,
        peak_lr_ref: float = 0.02,
    ):
        if muon_mode not in _MODE_FNS:
            raise ValueError(f"Unsupported muon_mode: {muon_mode}")
        self.model = model
        self.rank, self.world = rank, world
        self.m_target, self.b1, self.b2, self.eps, self.mgn = momentum, beta1, beta2, eps, max_grad_norm
        self.muon_b2 = float(muon_beta2)
        self.horizon_b2 = bool(horizon_b2)
        self.mom_warm_steps = int(mom_warm_steps)
        self.emb_wd = float(emb_wd)
        self.muon_mode = str(muon_mode)
        self.muon_sw_gamma_max = float(muon_sw_gamma_max)
        self.peak_lr_ref = max(1e-8, float(peak_lr_ref))
        dev = model.embed.weight.device
        self.dev = dev
        self.act_dtype = (
            torch.bfloat16
            if (dev.type == "cuda" or os.environ.get("NANOTB_CPU_BF16_TEST") == "1")
            else torch.float32
        )

        L = len(model.layers)
        self.muon_params = []
        self._layer_base = []
        self._layer_has_mlp = []
        for blk in model.layers:
            self._layer_base.append(len(self.muon_params))
            self.muon_params.extend([
                blk.w_u.weight, blk.w_v.weight, blk.w_q.weight, blk.w_k.weight, blk.w_o.weight
            ])
            has_mlp = bool(getattr(blk, "mlp_dim", 0) > 0 and blk.w_gate is not None)
            self._layer_has_mlp.append(has_mlp)
            if has_mlp:
                self.muon_params.extend([blk.w_gate.weight, blk.w_up.weight, blk.w_down.weight])
        self._ve_base = len(self.muon_params)
        for blk in model.layers:
            self.muon_params.append(blk.w_ve.weight)

        self.is_transposed = [False] * len(self.muon_params)
        for l_idx in range(L):
            b = self._layer_base[l_idx]
            wu_idx = b + 0
            wo_idx = b + 4
            if tuple(self.muon_params[wu_idx].shape) == (
                self.muon_params[wo_idx].shape[1],
                self.muon_params[wo_idx].shape[0],
            ):
                self.is_transposed[wu_idx] = True
            if self._layer_has_mlp[l_idx]:
                wg_idx, wup_idx, wd_idx = b + 5, b + 6, b + 7
                if tuple(self.muon_params[wg_idx].shape) == (
                    self.muon_params[wd_idx].shape[1],
                    self.muon_params[wd_idx].shape[0],
                ):
                    self.is_transposed[wg_idx] = True
                    self.is_transposed[wup_idx] = True

        self.groups = {}
        self.param_to_slot = {}
        for i, p in enumerate(self.muon_params):
            key = (p.shape[1], p.shape[0]) if self.is_transposed[i] else tuple(p.shape)
            pos = len(self.groups.setdefault(key, []))
            self.groups[key].append(i)
            self.param_to_slot[i] = (key, pos)

        for l_idx in range(L):
            b = self._layer_base[l_idx]
            kv, pv = self.param_to_slot[b + 1]
            kq, pq = self.param_to_slot[b + 2]
            kk, pk = self.param_to_slot[b + 3]
            assert kv == kq == kk and pq == pv + 1 and pk == pv + 2, "Expected contiguous (w_v, w_q, w_k)"

        self.n_ve = L
        if L > 0:
            kve0, pve0 = self.param_to_slot[self._ve_base]
            for j in range(L):
                kj, pj = self.param_to_slot[self._ve_base + j]
                assert kj == kve0 and pj == pve0 + j, "Expected contiguous w_ve slots"
            self.ve_slot = (kve0, pve0, L)
        else:
            self.ve_slot = None

        self.P_sh = {}
        self.P_s0 = {}
        self.buf_sh = {}
        self.v_bufs = {}
        self.valid_mask_sh = {}
        self.has_padding = {}
        self.w_act_tot = {}
        self.g_tot_buf = {}
        self.g_sh_buf = {}
        self.padded_idx = {}

        def _canon(orig_i):
            p = self.muon_params[orig_i]
            return p.t() if self.is_transposed[orig_i] else p

        for key, idx in self.groups.items():
            d_out, d_in = key
            v_shape_2d = (1, d_in) if d_out < d_in else (d_out, 1)
            cnt = len(idx)
            per = (cnt + world - 1) // world if world > 1 else cnt
            tot = per * world if world > 1 else cnt
            p_idx = idx + [idx[0]] * (tot - cnt)
            self.padded_idx[key] = p_idx
            self.has_padding[key] = (tot != cnt)

            s0, s1 = (rank * per, (rank + 1) * per) if world > 1 else (0, cnt)
            self.P_sh[key] = torch.stack(
                [_canon(p_idx[k]).detach().float().clone() for k in range(s0, s1)]
            ).contiguous()
            self.P_s0[key] = torch.linalg.matrix_norm(self.P_sh[key], keepdim=True).clamp(min=1e-10).contiguous()
            self.buf_sh[key] = torch.zeros_like(self.P_sh[key])
            self.v_bufs[key] = torch.zeros((per,) + v_shape_2d, dtype=torch.float32, device=dev)
            vm = [1.0 if (s0 + k) < cnt else 0.0 for k in range(per)]
            self.valid_mask_sh[key] = torch.tensor(vm, dtype=torch.float32, device=dev).view(per, 1, 1)

            w_tot = torch.stack(
                [_canon(p_idx[k]).detach().to(self.act_dtype) for k in range(tot)]
            ).contiguous()
            self.w_act_tot[key] = w_tot
            self.g_tot_buf[key] = torch.zeros((tot, d_out, d_in), dtype=torch.float32, device=dev)
            self.g_sh_buf[key] = torch.zeros((per, d_out, d_in), dtype=torch.float32, device=dev)

        self.bf16_layer_views = [None] * L
        self.w_ve_all_leaf = None
        self.leaf_records = []
        self._g_dst_by_key = {key: [] for key in self.groups}
        self._uvqk_pack_dsts = []
        self._uvqk_pack_srcs = []
        self._build_persistent_leaf_views()

        self.head = model.lm_head.weight
        V, D = self.head.shape
        self.head_vocab = V
        self.head_per_rank = (V + world - 1) // world if world > 1 else V
        self.head_vocab_pad = self.head_per_rank * world if world > 1 else V
        self.head_r0 = rank * self.head_per_rank if world > 1 else 0
        self.head_r1 = min(V, self.head_r0 + self.head_per_rank)
        self.head_valid_rows = max(0, self.head_r1 - self.head_r0)
        self.head_has_pad = (self.head_vocab_pad != V)

        self.head_act_pad = torch.zeros((self.head_vocab_pad, D), dtype=self.act_dtype, device=dev)
        self.head_act_pad[:V].copy_(self.head.detach().to(self.act_dtype))
        self.head_act = self.head_act_pad[:V]

        self.head_sh = torch.zeros((self.head_per_rank, D), dtype=torch.float32, device=dev)
        if self.head_valid_rows > 0:
            self.head_sh[:self.head_valid_rows].copy_(self.head.detach()[self.head_r0:self.head_r1].float())
        self.h_mu_sh = torch.zeros_like(self.head_sh)
        self.h_nu_sh = torch.zeros_like(self.head_sh)
        self.g_head_sh = torch.zeros_like(self.head_sh)
        self.t = 0
        self.cum_b1 = 1.0
        self.cum_b2_head = 1.0
        self.cum_b2_muon = 1.0

        # [lr, mom, v_alpha_muon, bc2_muon, one_m_b2_head, bc1_h, bc2_h, sw_gamma]
        pin_sched = (dev.type == "cuda")
        self._sched_cpu = torch.zeros(8, dtype=torch.float32, pin_memory=pin_sched)
        self._sched_gpu = torch.zeros(8, dtype=torch.float32, device=dev)

        self.emb = model.embed.weight
        fast_p, slow_p, base_1d = [], [], [model.emb_norm, model.norm]
        for blk in model.layers:
            fast_p.extend([blk.x0_scale, blk.ve_gate])
            if blk.ss_gain is not None:
                fast_p.append(blk.ss_gain)
            if blk.rec_lin is not None:
                fast_p.extend([blk.rec_lin, blk.rec_log])
            if getattr(blk, "holo_logit", None) is not None:
                fast_p.extend([blk.holo_logit, blk.atom_q, blk.atom_k])
            if blk.s_iso is not None:
                fast_p.append(blk.s_iso)
            slow_p.append(blk.resid_scale)
            if blk.skip_scale is not None:
                slow_p.append(blk.skip_scale)
            base_1d.extend([
                blk.diag_beta, blk.q_norm, blk.k_norm, blk.input_layernorm, blk.post_gau_layernorm
            ])
            if getattr(blk, "mlp_layernorm", None) is not None:
                base_1d.extend([blk.mlp_layernorm, blk.post_mlp_layernorm])
            if getattr(blk, "holo_scale_q", None) is not None:
                base_1d.extend([blk.holo_scale_q, blk.holo_scale_k])
            if blk.k_sink is not None:
                base_1d.append(blk.k_sink)
            if blk.w_ctw0 is not None:
                base_1d.extend([blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1])

        if getattr(model, "use_engram", False):
            fast_p.extend([model.engram_early_bg, model.engram_late_bg])
            base_1d.extend([
                model.engram_early_norm,
                model.engram_early_wg,
                model.engram_early_proj.weight,
                model.engram_late_wg,
                model.engram_late_proj.weight,
            ])

        surf_p = list(model.surface_embed.parameters()) if getattr(model, "surface_embed", None) is not None else []
        emb_p = [self.emb] + surf_p
        self._vocab_adam_count = len(emb_p)
        self.oned = fast_p + slow_p + base_1d
        # Separate `emb_p` (decoupled `weight_decay=self.emb_wd`, matching `sr-37/exp03`) from `oned` (`weight_decay=0.0`)
        self._adam_groups_spec = [
            {"params": emb_p, "lr": 0.0, "lr_scale": 1.0, "weight_decay": self.emb_wd},
            {"params": base_1d, "lr": 0.0, "lr_scale": 1.0, "weight_decay": 0.0},
            {"params": fast_p, "lr": 0.0, "lr_scale": 3.0, "weight_decay": 0.0},
            {"params": slow_p, "lr": 0.0, "lr_scale": 0.25, "weight_decay": 0.0},
        ]
        self.adam_params = emb_p + self.oned
        self.adam_flat_numel = sum(p.numel() for p in self.adam_params)
        self.adam_flat_buf = torch.zeros(self.adam_flat_numel, dtype=torch.float32, device=dev)
        self._adam_flat_views = []
        off = 0
        for p in self.adam_params:
            n = p.numel()
            fv = self.adam_flat_buf[off:off + n].view_as(p)
            self._adam_flat_views.append(fv)
            p.grad = fv
            off += n
        emb_n = sum(p.numel() for p in emb_p)
        self._adam_clip_slices = [self.adam_flat_buf[:emb_n], self.adam_flat_buf[emb_n:]]

        n_all = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert sum(p.numel() for p in self.muon_params + [self.head] + self.adam_params) == n_all, (
            "Parameter accounting mismatch in ShardedSplitMuonH!"
        )
        self._ema_P_sh = None
        self._ema_P_norm_sh = None
        self._ema_head_sh = None
        self._ema_adam = None
        self._final_adam = None
        self._ema_count = 0
        self._init_adam()

    def _get_muon_fns(self):
        if self.muon_mode in _COMPILED_MODE_FNS:
            return _COMPILED_MODE_FNS[self.muon_mode]
        return _MODE_FNS[self.muon_mode]

    def _init_adam(self):
        self.adam = torch.optim.AdamW(
            [dict(g) for g in self._adam_groups_spec],
            betas=(self.b1, self.b2),
            eps=1e-8,
            fused=torch.cuda.is_available(),
        )

    def _build_persistent_leaf_views(self):
        self.leaf_records.clear()
        self._uvqk_pack_dsts.clear()
        self._uvqk_pack_srcs.clear()
        for key in self.groups:
            self._g_dst_by_key[key].clear()
        L = len(self.model.layers)
        for l_idx in range(L):
            b = self._layer_base[l_idx]
            wu_idx = b + 0
            ku, pu = self.param_to_slot[wu_idx]
            kv, pv = self.param_to_slot[b + 1]
            ko, po = self.param_to_slot[b + 4]
            is_u_tr = self.is_transposed[wu_idx]
            d_u_out = ku[1] if is_u_tr else ku[0]
            d_u_in = ku[0] if is_u_tr else ku[1]
            d_kv_out, d_kv_in = kv
            assert d_u_in == d_kv_in

            w_uvqk_leaf = torch.empty(
                (d_u_out + 3 * d_kv_out, d_u_in), dtype=self.act_dtype, device=self.dev, requires_grad=True
            )
            w_u_src = self.w_act_tot[ku][pu].t() if is_u_tr else self.w_act_tot[ku][pu]
            w_vqk_src = self.w_act_tot[kv][pv:pv + 3].view(3 * d_kv_out, d_kv_in)
            self._uvqk_pack_dsts.append(w_uvqk_leaf.data[:d_u_out])
            self._uvqk_pack_srcs.append(w_u_src)
            self._uvqk_pack_dsts.append(w_uvqk_leaf.data[d_u_out:])
            self._uvqk_pack_srcs.append(w_vqk_src)

            wo_leaf = self.w_act_tot[ko][po].detach().requires_grad_(True)

            self.leaf_records.append((ku, pu, 1, w_uvqk_leaf))
            self.leaf_records.append((ko, po, 1, wo_leaf))
            self._g_dst_by_key[ku].append((self.g_tot_buf[ku][pu], w_uvqk_leaf, 0, d_u_out, is_u_tr))
            self._g_dst_by_key[kv].append(
                (self.g_tot_buf[kv][pv:pv + 3].view(3 * d_kv_out, d_kv_in), w_uvqk_leaf, d_u_out, d_u_out + 3 * d_kv_out, False)
            )
            self._g_dst_by_key[ko].append((self.g_tot_buf[ko][po], wo_leaf, None, None, False))

            if self._layer_has_mlp[l_idx]:
                wg_idx, wup_idx, wd_idx = b + 5, b + 6, b + 7
                kg, pg = self.param_to_slot[wg_idx]
                kup, pup = self.param_to_slot[wup_idx]
                kd, pd = self.param_to_slot[wd_idx]
                is_g_tr = self.is_transposed[wg_idx]
                is_up_tr = self.is_transposed[wup_idx]
                d_ff = kg[1] if is_g_tr else kg[0]
                d_m_in = kg[0] if is_g_tr else kg[1]
                w_gu_leaf = torch.empty(
                    (2 * d_ff, d_m_in), dtype=self.act_dtype, device=self.dev, requires_grad=True
                )
                w_g_src = self.w_act_tot[kg][pg].t() if is_g_tr else self.w_act_tot[kg][pg]
                w_up_src = self.w_act_tot[kup][pup].t() if is_up_tr else self.w_act_tot[kup][pup]
                self._uvqk_pack_dsts.append(w_gu_leaf.data[:d_ff])
                self._uvqk_pack_srcs.append(w_g_src)
                self._uvqk_pack_dsts.append(w_gu_leaf.data[d_ff:])
                self._uvqk_pack_srcs.append(w_up_src)
                w_down_leaf = self.w_act_tot[kd][pd].detach().requires_grad_(True)
                self.leaf_records.append((kg, pg, 1, w_gu_leaf))
                self.leaf_records.append((kd, pd, 1, w_down_leaf))
                self._g_dst_by_key[kg].append((self.g_tot_buf[kg][pg], w_gu_leaf, 0, d_ff, is_g_tr))
                self._g_dst_by_key[kup].append((self.g_tot_buf[kup][pup], w_gu_leaf, d_ff, 2 * d_ff, is_up_tr))
                self._g_dst_by_key[kd].append((self.g_tot_buf[kd][pd], w_down_leaf, None, None, False))
                self.bf16_layer_views[l_idx] = (w_uvqk_leaf, wo_leaf, w_gu_leaf, w_down_leaf)
            else:
                self.bf16_layer_views[l_idx] = (w_uvqk_leaf, wo_leaf, None, None)

        if self.ve_slot is not None:
            kve, pve, n_ve = self.ve_slot
            d_kv_out, d_kv_in = kve
            self.w_ve_all_leaf = (
                self.w_act_tot[kve][pve:pve + n_ve]
                .view(n_ve * d_kv_out, d_kv_in)
                .detach()
                .requires_grad_(True)
            )
            self.leaf_records.append((kve, pve, n_ve, self.w_ve_all_leaf))
            self._g_dst_by_key[kve].append(
                (self.g_tot_buf[kve][pve:pve + n_ve].view(n_ve * d_kv_out, d_kv_in), self.w_ve_all_leaf, None, None, False)
            )
        else:
            self.w_ve_all_leaf = None
        self._refresh_uvqk_leaves()

    @torch.no_grad()
    def _refresh_uvqk_leaves(self):
        if self._uvqk_pack_dsts:
            torch._foreach_copy_(self._uvqk_pack_dsts, self._uvqk_pack_srcs)

    @torch.no_grad()
    def warmup_compiled_helpers(self):
        one = torch.ones((), dtype=torch.float32, device=self.dev)
        zero = torch.zeros((), dtype=torch.float32, device=self.dev)
        mom = torch.tensor(0.90, dtype=torch.float32, device=self.dev)
        va = torch.tensor(0.05, dtype=torch.float32, device=self.dev)
        omb2 = torch.tensor(1.0 - self.b2, dtype=torch.float32, device=self.dev)
        fn_row, fn_col = self._get_muon_fns()
        for key in self.groups:
            d_out, d_in = key
            fn = fn_col if d_out < d_in else fn_row
            p_tmp = self.P_sh[key].clone()
            s0_tmp = self.P_s0[key].clone()
            g_tmp = torch.zeros_like(self.g_sh_buf[key])
            b_tmp = torch.zeros_like(self.buf_sh[key])
            v_tmp = torch.zeros_like(self.v_bufs[key])
            _ = fn(p_tmp, s0_tmp, g_tmp, b_tmp, v_tmp, one, mom, zero, va, one, zero, self.act_dtype)
        h_tmp = self.head_sh.clone()
        gh_tmp = torch.zeros_like(self.g_head_sh)
        hm_tmp = torch.zeros_like(self.h_mu_sh)
        hn_tmp = torch.zeros_like(self.h_nu_sh)
        u_tmp, sc_tmp = _adamh_sh1_c(h_tmp, gh_tmp, hm_tmp, hn_tmp, one, self.b1, omb2, one, one, self.eps)
        _ = _adamh_sh2_c(h_tmp, u_tmp, sc_tmp, zero, self.act_dtype)

    @torch.no_grad()
    def reset_from_model(self):
        for key in self.groups:
            per = self.P_sh[key].shape[0]
            p_idx = self.padded_idx[key]
            s0 = self.rank * per if self.world > 1 else 0
            for k in range(per):
                oi = p_idx[s0 + k]
                src = self.muon_params[oi].t() if self.is_transposed[oi] else self.muon_params[oi]
                self.P_sh[key][k].copy_(src.float())
            self.P_s0[key].copy_(torch.linalg.matrix_norm(self.P_sh[key], keepdim=True).clamp(min=1e-10))
            for k, m_i in enumerate(p_idx):
                src = self.muon_params[m_i].t() if self.is_transposed[m_i] else self.muon_params[m_i]
                self.w_act_tot[key][k].copy_(src.to(self.act_dtype))
            self.buf_sh[key].zero_()
            self.v_bufs[key].zero_()
        self._refresh_uvqk_leaves()
        self.head_act_pad.zero_()
        self.head_act_pad[:self.head_vocab].copy_(self.head.detach().to(self.act_dtype))
        self.head_sh.zero_()
        if self.head_valid_rows > 0:
            self.head_sh[:self.head_valid_rows].copy_(self.head.detach()[self.head_r0:self.head_r1].float())
        self.h_mu_sh.zero_()
        self.h_nu_sh.zero_()
        self.g_head_sh.zero_()
        self.t = 0
        self.cum_b1 = 1.0
        self.cum_b2_head = 1.0
        self.cum_b2_muon = 1.0
        self._ema_P_sh = None
        self._ema_P_norm_sh = None
        self._ema_head_sh = None
        self._ema_adam = None
        self._final_adam = None
        self._ema_count = 0
        self._init_adam()

    def has_tail_ema(self) -> bool:
        return self._ema_P_sh is not None and self._ema_count >= 2

    @torch.no_grad()
    def clear_swa_snapshots(self):
        self._ema_P_sh = None
        self._ema_P_norm_sh = None
        self._ema_head_sh = None
        self._ema_adam = None
        self._final_adam = None
        self._ema_count = 0

    @torch.no_grad()
    def update_tail_ema(self, decay: float = -1.0):
        self._final_adam = None
        if self._ema_P_sh is None:
            self._ema_P_sh = {k: v.detach().clone() for k, v in self.P_sh.items()}
            self._ema_P_norm_sh = {
                k: v.detach().norm(dim=(-2, -1), keepdim=True).clamp(min=1e-12) for k, v in self.P_sh.items()
            }
            self._ema_head_sh = self.head_sh.detach().clone()
            self._ema_adam = [p.detach().float().clone() for p in self.adam_params]
            self._ema_count = 1
            return
        one_m = (1.0 / float(self._ema_count + 1)) if float(decay) < 0.0 else (1.0 - float(decay))
        for k, v in self.P_sh.items():
            self._ema_P_sh[k].lerp_(v, one_m)
            self._ema_P_norm_sh[k].lerp_(v.norm(dim=(-2, -1), keepdim=True).clamp(min=1e-12), one_m)
        self._ema_head_sh.lerp_(self.head_sh, one_m)
        for ea, p in zip(self._ema_adam, self.adam_params):
            ea.lerp_(p.detach().float(), one_m)
        self._ema_count += 1

    @torch.no_grad()
    def apply_tail_ema_to_shards(self):
        if not self.has_tail_ema():
            return False
        for k, v in self.P_sh.items():
            tgt_n = self._ema_P_norm_sh[k]
            ema_v = self._ema_P_sh[k]
            ema_n = ema_v.norm(dim=(-2, -1), keepdim=True).clamp(min=1e-12)
            v.copy_(ema_v * (tgt_n / ema_n))
        if self.head_valid_rows > 0:
            hs = self.head_sh[:self.head_valid_rows]
            eh = self._ema_head_sh[:self.head_valid_rows]
            cur_rn = hs.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            ema_rn = eh.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            hs.copy_(eh * (cur_rn / ema_rn))
        for ea, p in zip(self._ema_adam, self.adam_params):
            p.copy_(ea.to(p.dtype))
        if getattr(self.model, "surface_embed", None) is not None:
            self.model.surface_embed.zero_pad_rows_()
        return True

    @torch.no_grad()
    def sync_variant_to_model(self, use_trunk_swa: bool = False, use_vocab_swa: bool = False):
        has_swa = self.has_tail_ema()
        t_swa = bool(use_trunk_swa and has_swa)
        v_swa = bool(use_vocab_swa and has_swa)
        if self._final_adam is None:
            self._final_adam = [p.detach().float().clone() for p in self.adam_params]

        for idx_p, p in enumerate(self.adam_params):
            pick_swa = v_swa if idx_p < self._vocab_adam_count else t_swa
            src_a = self._ema_adam[idx_p] if pick_swa else self._final_adam[idx_p]
            p.copy_(src_a.to(p.dtype))
        if getattr(self.model, "surface_embed", None) is not None:
            self.model.surface_embed.zero_pad_rows_()

        use_dist = dist.is_initialized() and self.world > 1
        for key, idx in self.groups.items():
            cnt = len(idx)
            v_fin = self.P_sh[key]
            if t_swa:
                tgt_n = self._ema_P_norm_sh[key]
                ema_v = self._ema_P_sh[key]
                ema_n = ema_v.norm(dim=(-2, -1), keepdim=True).clamp(min=1e-12)
                sh_src = (ema_v * (tgt_n / ema_n)).contiguous()
            else:
                sh_src = v_fin
            if use_dist:
                tot = len(self.padded_idx[key])
                d_out, d_in = key
                full_fp32 = torch.empty((tot, d_out, d_in), dtype=torch.float32, device=self.dev)
                dist.all_gather_into_tensor(full_fp32, sh_src)
                src = full_fp32[:cnt]
            else:
                src = sh_src[:cnt]
            for pos_in_grp, orig_i in enumerate(idx):
                mat = src[pos_in_grp].t() if self.is_transposed[orig_i] else src[pos_in_grp]
                self.muon_params[orig_i].copy_(mat)

        V, D = self.head_vocab, self.head.shape[1]
        if v_swa:
            h_sh_src = self.head_sh.clone()
            if self.head_valid_rows > 0:
                hs = self.head_sh[:self.head_valid_rows]
                eh = self._ema_head_sh[:self.head_valid_rows]
                cur_rn = hs.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                ema_rn = eh.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                h_sh_src[:self.head_valid_rows].copy_(eh * (cur_rn / ema_rn))
        else:
            h_sh_src = self.head_sh

        if use_dist:
            full_head = torch.empty((self.head_vocab_pad, D), dtype=torch.float32, device=self.dev)
            dist.all_gather_into_tensor(full_head, h_sh_src)
            self.head.copy_(full_head[:V])
            nu_row_sh = self.h_nu_sh.mean(dim=-1).contiguous()
            full_nu = torch.empty((self.head_vocab_pad,), dtype=torch.float32, device=self.dev)
            dist.all_gather_into_tensor(full_nu, nu_row_sh)
            row_nu = full_nu[:V].clone()
        else:
            self.head.copy_(h_sh_src[:V])
            row_nu = self.h_nu_sh[:V].mean(dim=-1).clone()
        self.model._ws_dirty = True
        return row_nu

    @torch.no_grad()
    def zero_grads(self):
        for _, _, _, v_leaf in self.leaf_records:
            v_leaf.grad = None
        if self.dev.type != "cuda":
            for p in self.muon_params:
                p.grad = None
        self.adam_flat_buf.zero_()
        for fv, p in zip(self._adam_flat_views, self.adam_params):
            if p.grad is not fv:
                p.grad = fv

    @torch.no_grad()
    def sync_fp32_to_model(self):
        use_dist = dist.is_initialized() and self.world > 1
        for key, idx in self.groups.items():
            cnt = len(idx)
            if use_dist:
                tot = len(self.padded_idx[key])
                d_out, d_in = key
                full_fp32 = torch.empty((tot, d_out, d_in), dtype=torch.float32, device=self.dev)
                dist.all_gather_into_tensor(full_fp32, self.P_sh[key])
                src = full_fp32[:cnt]
            else:
                src = self.P_sh[key][:cnt]
            for pos_in_grp, orig_i in enumerate(idx):
                mat = src[pos_in_grp].t() if self.is_transposed[orig_i] else src[pos_in_grp]
                self.muon_params[orig_i].copy_(mat)

        V, D = self.head_vocab, self.head.shape[1]
        if use_dist:
            full_head = torch.empty((self.head_vocab_pad, D), dtype=torch.float32, device=self.dev)
            dist.all_gather_into_tensor(full_head, self.head_sh)
            self.head.copy_(full_head[:V])
            nu_row_sh = self.h_nu_sh.mean(dim=-1).contiguous()
            full_nu = torch.empty((self.head_vocab_pad,), dtype=torch.float32, device=self.dev)
            dist.all_gather_into_tensor(full_nu, nu_row_sh)
            row_nu = full_nu[:V].clone()
        else:
            self.head.copy_(self.head_sh[:V])
            row_nu = self.h_nu_sh[:V].mean(dim=-1).clone()
        self.model._ws_dirty = True
        return row_nu

    @torch.no_grad()
    def step(
        self,
        lr: float,
        adam_lr: float,
        gW_full_or_pad,
        head_works_list,
        mom_cd_frac: float = 0.0,
        batch_mult: float = 1.0,
    ):
        self.t += 1
        stats = {}
        dev = self.dev
        use_dist = dist.is_initialized() and self.world > 1
        is_gloo = use_dist and dist.get_backend() == "gloo"

        eff_pow = max(0.25, float(batch_mult)) if self.horizon_b2 else 1.0
        b2_head_eff = self.b2 ** eff_pow
        b2_muon_eff = self.muon_b2 ** eff_pow
        self.cum_b1 *= self.b1
        self.cum_b2_head *= b2_head_eff
        self.cum_b2_muon *= b2_muon_eff

        cool_m = self.m_target - (self.m_target - 0.85) * max(0.0, min(1.0, float(mom_cd_frac)))
        w_t = min(1.0, float(self.t) / max(1.0, float(self.mom_warm_steps)))
        mom_val = (1.0 - w_t) * 0.85 + w_t * cool_m

        lr_ratio = max(0.0, min(1.0, float(lr) / self.peak_lr_ref))
        sw_gamma_val = self.muon_sw_gamma_max * (lr_ratio * lr_ratio) if self.muon_mode == "muon_sw_block" else 0.0

        self._sched_cpu[0] = float(lr)
        self._sched_cpu[1] = float(mom_val)
        self._sched_cpu[2] = float(1.0 - b2_muon_eff)
        self._sched_cpu[3] = float(max(1e-8, 1.0 - self.cum_b2_muon))
        self._sched_cpu[4] = float(1.0 - b2_head_eff)
        self._sched_cpu[5] = float(max(1e-8, 1.0 - self.cum_b1))
        self._sched_cpu[6] = float(max(1e-8, 1.0 - self.cum_b2_head))
        self._sched_cpu[7] = float(sw_gamma_val)
        self._sched_gpu.copy_(self._sched_cpu, non_blocking=True)
        lr_t = self._sched_gpu[0]
        mom_t = self._sched_gpu[1]
        v_alpha_muon = self._sched_gpu[2]
        bc2_muon = self._sched_gpu[3]
        one_m_b2_h = self._sched_gpu[4]
        bc1_h = self._sched_gpu[5]
        bc2_h = self._sched_gpu[6]
        sw_gamma_t = self._sched_gpu[7]

        adam_work = None
        for fv, p in zip(self._adam_flat_views, self.adam_params):
            if p.grad is not fv:
                if p.grad is not None:
                    fv.copy_(p.grad)
                p.grad = fv
        if use_dist:
            adam_work = dist.all_reduce(self.adam_flat_buf, op=dist.ReduceOp.AVG, async_op=True)

        used_direct_leaf = bool(self.leaf_records and self.leaf_records[0][3].grad is not None)
        if used_direct_leaf:
            for key, pairs in self._g_dst_by_key.items():
                if self.has_padding[key]:
                    self.g_tot_buf[key].zero_()
                dsts, srcs = [], []
                for dst_v, leaf_v, r0, r1, is_tr in pairs:
                    if leaf_v.grad is not None:
                        g = leaf_v.grad
                        if r0 is not None:
                            g = g[r0:r1]
                        if is_tr:
                            g = g.t()
                        dsts.append(dst_v)
                        srcs.append(g)
                    elif not self.has_padding[key]:
                        dst_v.zero_()
                if dsts:
                    torch._foreach_copy_(dsts, srcs)
        else:
            for key, idx in self.groups.items():
                self.g_tot_buf[key].zero_()
                for pos, oi in enumerate(idx):
                    pg = self.muon_params[oi].grad
                    if pg is not None:
                        self.g_tot_buf[key][pos].copy_(pg.t() if self.is_transposed[oi] else pg)

        rs_works = []
        for key in self.groups:
            if use_dist and not is_gloo:
                rs_works.append(
                    dist.reduce_scatter_tensor(
                        self.g_sh_buf[key], self.g_tot_buf[key], op=dist.ReduceOp.AVG, async_op=True
                    )
                )
            elif is_gloo:
                dist.all_reduce(self.g_tot_buf[key], op=dist.ReduceOp.AVG)
                per = self.g_sh_buf[key].shape[0]
                s0 = self.rank * per
                self.g_sh_buf[key].copy_(self.g_tot_buf[key][s0:s0 + per])
            else:
                self.g_sh_buf[key].copy_(self.g_tot_buf[key])

        if head_works_list:
            for wk in head_works_list:
                wk.wait()
            head_works_list.clear()
        if is_gloo and gW_full_or_pad is not None:
            self.g_head_sh.zero_()
            if self.head_valid_rows > 0:
                self.g_head_sh[:self.head_valid_rows].copy_(gW_full_or_pad[self.head_r0:self.head_r1])
        elif not use_dist and gW_full_or_pad is not None and gW_full_or_pad.data_ptr() != self.g_head_sh.data_ptr():
            self.g_head_sh[:self.head_vocab].copy_(gW_full_or_pad[:self.head_vocab])

        sq_head = self.g_head_sh.float().square().sum()
        if use_dist:
            dist.all_reduce(sq_head, op=dist.ReduceOp.SUM)
        gnorm_head = sq_head.sqrt()
        stats["gnorm_head"] = gnorm_head
        clip_head = torch.clamp(self.mgn / gnorm_head.clamp(min=1e-12), max=1.0)

        u_head_sh, head_scalars = _adamh_sh1_c(
            self.head_sh, self.g_head_sh, self.h_mu_sh, self.h_nu_sh,
            clip_head, self.b1, one_m_b2_h, bc1_h, bc2_h, self.eps,
        )
        head_sc_work = dist.all_reduce(head_scalars, op=dist.ReduceOp.SUM, async_op=True) if use_dist else None

        for wk in rs_works:
            wk.wait()
        sq_muon = torch.zeros((), dtype=torch.float32, device=dev)
        for key in self.groups:
            gm = self.g_sh_buf[key].float()
            if self.has_padding[key]:
                gm = gm * self.valid_mask_sh[key]
            sq_muon = sq_muon + gm.square().sum()
        if use_dist:
            dist.all_reduce(sq_muon, op=dist.ReduceOp.SUM)
        gnorm_muon = sq_muon.sqrt()
        stats["gnorm_muon"] = gnorm_muon
        clip_muon = torch.clamp(self.mgn / gnorm_muon.clamp(min=1e-12), max=1.0)

        ag_works = []
        ag_srcs = []
        if head_sc_work is not None:
            head_sc_work.wait()
        head_bf16_sh = _adamh_sh2_c(self.head_sh, u_head_sh, head_scalars, lr_t, self.act_dtype).contiguous()
        if use_dist:
            ag_srcs.append(head_bf16_sh)
            ag_works.append(dist.all_gather_into_tensor(self.head_act_pad, head_bf16_sh, async_op=True))
        else:
            self.head_act_pad[:self.head_vocab].copy_(head_bf16_sh[:self.head_vocab])

        fn_row, fn_col = self._get_muon_fns()
        for key in self.groups:
            d_out, d_in = key
            fn = fn_col if d_out < d_in else fn_row
            newP_bf16_sh = fn(
                self.P_sh[key], self.P_s0[key], self.g_sh_buf[key], self.buf_sh[key], self.v_bufs[key],
                clip_muon, mom_t, lr_t, v_alpha_muon, bc2_muon, sw_gamma_t, self.act_dtype,
            ).contiguous()
            if use_dist:
                ag_srcs.append(newP_bf16_sh)
                ag_works.append(dist.all_gather_into_tensor(self.w_act_tot[key], newP_bf16_sh, async_op=True))
            else:
                self.w_act_tot[key].copy_(newP_bf16_sh)

        if adam_work is not None:
            adam_work.wait()
        clip_norms = torch._foreach_norm(self._adam_clip_slices)
        for sl, n in zip(self._adam_clip_slices, clip_norms):
            sl.mul_(torch.clamp(self.mgn / n.clamp(min=1e-12), max=1.0))
        stats["gnorm_emb"] = clip_norms[0]
        stats["gnorm_adam"] = clip_norms[1]

        for grp in self.adam.param_groups:
            grp["lr"] = adam_lr * float(grp.get("lr_scale", 1.0))
            grp["betas"] = (self.b1, b2_head_eff)
        self.adam.step()
        if getattr(self.model, "surface_embed", None) is not None:
            self.model.surface_embed.zero_pad_rows_()

        for wk in ag_works:
            wk.wait()
        self._refresh_uvqk_leaves()
        if not used_direct_leaf:
            for key, idx in self.groups.items():
                for pos, oi in enumerate(idx):
                    w = self.w_act_tot[key][pos]
                    self.muon_params[oi].copy_(w.t() if self.is_transposed[oi] else w)
            self.head.copy_(self.head_act[:self.head_vocab])
        return stats
