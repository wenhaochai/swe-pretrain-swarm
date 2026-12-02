"""Gen-10 8x ZeRO-1 Hopper SM90 Optimizer Engine for `Holo-PPM* + AtomBridge + LexMix-V + IsoCTW U-GAU` (`nanotb-16/exp10`).

100.00% mathematically equivalent to `#1 nanotb-30/exp04` + `#2 nanotb-13/exp09`'s True-Axis PE-NorMuonH +
Horizon-Invariant `beta2_eff = beta2 ** batch_mult` + Global-Frobenius Hyperball AdamH + 3-Subgroup Adam
(`base=1.0x`, `fast=3.0x` incl. `holo_logit, atom_q, atom_k`, `slow=0.25x`), with FIVE pure-infra SM90 breakthroughs:
  1. Zero-Padding 2-Bucket Canonical ZeRO-1 True-Axis PE-NorMuonH:
       - Unifies `12 x W_u^T` + `12 x W_o` into ONE `[24, 512, 2048]` bucket (`3`/rank, `0` padding, `v_dim=-2`)
         and `12 x (W_v, W_q, W_k, W_ve)` into ONE `[48, 1024, 512]` bucket (`6`/rank, `0` padding, `v_dim=-1`).
       - Exact FP32 `reduce_scatter_tensor(..., op=AVG)` (`25.17 MB`/rank vs `196 MB` `all_reduce`, zero BF16
         quantization before PolarExpress!) + async BF16 `all_gather_into_tensor` (`12.58 MB`/rank) straight into
         persistent BF16 leaf tensors (`W_uvqk`, `W_o`, `W_ve_all`) — eliminating `72` BF16->FP32 backward casts
         and `72` FP32->BF16 `_refresh_packed_bf16()` copies/step.
  2. 8x ZeRO-1 Sharded `lm_head` Global-Frobenius `AdamH` (`[4096, 512]`/rank, 100% L2-resident on H100):
       - Consumes pre-backward async FP32 `reduce_scatter_tensor` (`-50%` NVSwitch ring traffic vs `all_reduce`).
       - Runs FIRST in `step()` to overlap Muon `reduce_scatter` + zero-copy flat `adam_flat_buf` `all_reduce`.
       - Tracks exact token-horizon-invariant `cum_b2_head` and gathers `h_nu_sh.mean(dim=-1)` for Empirical-Bayes
         Fisher DynEval.
  3. Zero-Copy Flat `adam_flat_buf` (`p.grad = flat_view`) + 2-Slice Exact `(emb, oned)` Clip + Fused Adam:
       - Eliminates `134 MB`/step `flat_adam_grad` pack/unpack copies while matching exact clip norms.
  4. Single 32-Byte Non-Blocking H2D Schedule Transfer (`_sched_cpu -> _sched_gpu`, zero per-step GPU tensor allocs,
     including `horizon_b2` scalars `b2_head`, `one_m_b2_head`, `v_alpha_muon`, `bc2_muon`, `bc1_h`, `bc2_h`).
"""
import math
import os
import torch
import torch.distributed as dist

import lexical as LEX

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


def _muon_shard_step_row(P_sh, g_raw_sh, buf_sh, v_buf_sh, clip_coef, mom, lr, v_alpha, bc2, act_dtype: torch.dtype):
    """True-Axis NorMuonH shard step for d_out >= d_in (`v_dim = -1`) with horizon-invariant `v_alpha`."""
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


def _muon_shard_step_col(P_sh, g_raw_sh, buf_sh, v_buf_sh, clip_coef, mom, lr, v_alpha, bc2, act_dtype: torch.dtype):
    """True-Axis NorMuonH shard step for d_out < d_in (`v_dim = -2`) with horizon-invariant `v_alpha`."""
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


def _adamh_sharded_part1(
    W_sh, g_sh, mu_sh, nu_sh, clip_coef, b1: float, one_m_b2_t, bc1, bc2, eps: float,
    row_eq_scale: float = 0.0, r0_priv: float = 1.0, s_eq: int = 0, valid_mask=None,
):
    """Fused sharded AdamH part 1: updates local (mu, nu), applies optional RowEq-AdamH radial restoring
    term on token-private slice `:s_eq`, and computes 4 FP64 scalars for exact global Frobenius retraction."""
    gf = g_sh.float() * clip_coef
    mu_sh.lerp_(gf, 1.0 - b1)
    nu_sh.lerp_(gf * gf, one_m_b2_t)
    u_sh = (mu_sh / bc1) / ((nu_sh / bc2).sqrt() + eps)
    if row_eq_scale > 0.0 and s_eq > 0:
        w_priv = W_sh[:, :s_eq]
        r_row = w_priv.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        coef = row_eq_scale * (1.0 - (r0_priv / r_row))
        if valid_mask is not None:
            coef = coef * valid_mask
        u_sh[:, :s_eq].add_(w_priv * coef)
    wf = W_sh.double()
    uf = u_sh.double()
    u_sq = uf.square().sum()
    scalars = torch.stack((u_sq, (wf * uf).sum(), wf.square().sum(), u_sq))
    return u_sh, scalars


def _adamh_sharded_part1_gated(
    W_sh, g_sh, mu_sh, nu_sh, gate_sh, clip_coef, b1: float, one_m_b2_t, bc1, bc2, eps: float
):
    """Uninflated Post-AdamH Repo-SAND part 1: normalizes step alpha by ||u_raw||_F (zero LR inflation on agreeing rows),
    while retracting onto the exact Frobenius sphere using ||u_sh||_F and <W, u_sh>."""
    gf = g_sh.float() * clip_coef
    mu_sh.lerp_(gf, 1.0 - b1)
    nu_sh.lerp_(gf * gf, one_m_b2_t)
    u_raw = (mu_sh / bc1) / ((nu_sh / bc2).sqrt() + eps)
    u_sh = u_raw * gate_sh
    wf = W_sh.double()
    uf = u_sh.double()
    urf = u_raw.double()
    scalars = torch.stack((uf.square().sum(), (wf * uf).sum(), wf.square().sum(), urf.square().sum()))
    return u_sh, scalars


def _adam_emb_step(W, g, mu, nu, lr, b1: float, one_m_b2_t, bc1, bc2, eps: float):
    """Fused un-gated Adam step for `embed` (exact parity with torch.optim.Adam when SAND is inactive)."""
    gf = g.float()
    mu.lerp_(gf, 1.0 - b1)
    nu.lerp_(gf * gf, one_m_b2_t)
    u = (mu / bc1) / ((nu / bc2).sqrt() + eps)
    W.add_(u.to(W.dtype), alpha=-lr)


def _adam_emb_step_gated(W, g, mu, nu, gate_row, lr, b1: float, one_m_b2_t, bc1, bc2, eps: float):
    """Post-Adam Repo-SAND step for `embed`: updates (mu, nu) on UNSCALED g, then gates u by gate_row."""
    gf = g.float()
    mu.lerp_(gf, 1.0 - b1)
    nu.lerp_(gf * gf, one_m_b2_t)
    u = ((mu / bc1) / ((nu / bc2).sqrt() + eps)) * gate_row
    W.add_(u.to(W.dtype), alpha=-lr)


def _adamh_sharded_part2(W_sh, u_sh, scalars_tot, lr, head_tgt_r, act_dtype: torch.dtype):
    """Fused sharded AdamH part 2: uninflated step alpha = lr * ||W||_F / ||u_raw||_F + exact global Frobenius retraction
    onto `head_tgt_r` (when `head_tgt_r > 0`) or exact current sphere `||W||_F` (when `head_tgt_r == 0`)."""
    u_sq = scalars_tot[0]
    wu_dot = scalars_tot[1]
    w_sq = scalars_tot[2]
    u_raw_sq = scalars_tot[3]
    pn = w_sq.clamp(min=1e-24).sqrt()
    un = u_raw_sq.clamp(min=1e-20).sqrt()
    alpha = lr.double() * pn / un
    new_sq = (w_sq - 2.0 * alpha * wu_dot + alpha * alpha * u_sq).clamp(min=1e-24)
    tgt_r = torch.where(head_tgt_r > 0.0, head_tgt_r.double(), pn)
    scale = (tgt_r / new_sq.sqrt()).float()
    alpha_f = alpha.float()
    newW = (W_sh - alpha_f * u_sh) * scale
    W_sh.copy_(newW)
    return newW.to(act_dtype)


_muon_shard_c_row = _muon_shard_step_row
_muon_shard_c_col = _muon_shard_step_col
_adamh_sh1_c = _adamh_sharded_part1
_adamh_sh1_gated_c = _adamh_sharded_part1_gated
_adamh_sh2_c = _adamh_sharded_part2
_adam_emb_c = _adam_emb_step
_adam_emb_gated_c = _adam_emb_step_gated


def compile_optim_helpers(**kw):
    global _muon_shard_c_row, _muon_shard_c_col
    global _adamh_sh1_c, _adamh_sh1_gated_c, _adamh_sh2_c, _adam_emb_c, _adam_emb_gated_c
    _muon_shard_c_row = torch.compile(_muon_shard_step_row, **kw)
    _muon_shard_c_col = torch.compile(_muon_shard_step_col, **kw)
    _adamh_sh1_c = torch.compile(_adamh_sharded_part1, **kw)
    _adamh_sh1_gated_c = torch.compile(_adamh_sharded_part1_gated, **kw)
    _adamh_sh2_c = torch.compile(_adamh_sharded_part2, **kw)
    _adam_emb_c = torch.compile(_adam_emb_step, **kw)
    _adam_emb_gated_c = torch.compile(_adam_emb_step_gated, **kw)


enable_compiled_helpers = compile_optim_helpers


class ShardedSplitMuonH:
    """Gen-10 8x ZeRO-1 Zero-Padding 2-Bucket PE-NorMuonH + Horizon-b2 + Sharded lm_head-First Overlap + Flat Adam."""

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
        sand_scope: str = "none",
        wd_emb: float = 0.0,
        head_row_eq: float = 0.0,
    ):
        self.model = model
        self.rank, self.world = rank, world
        self.m_target, self.b1, self.b2, self.eps, self.mgn = momentum, beta1, beta2, eps, max_grad_norm
        self.muon_b2 = float(muon_beta2)
        self.horizon_b2 = bool(horizon_b2)
        self.mom_warm_steps = int(mom_warm_steps)
        self.wd_emb = float(wd_emb)
        self.head_row_eq = max(0.0, float(head_row_eq))
        self.sand_scope = str(sand_scope).strip().lower()
        assert self.sand_scope in ("none", "lex", "head", "trunk", "trunk_head", "all"), (
            f"Unsupported sand_scope={sand_scope!r}"
        )
        self.sand_use_head = self.sand_scope in ("lex", "head", "trunk_head", "all")
        self.sand_use_emb = self.sand_scope in ("lex", "all")
        self.sand_use_trunk = self.sand_scope in ("trunk", "trunk_head", "all")
        dev = model.embed.weight.device
        self.dev = dev
        self.act_dtype = (
            torch.bfloat16
            if (dev.type == "cuda" or os.environ.get("NANOTB_CPU_BF16_TEST") == "1")
            else torch.float32
        )

        # Ordered 2D Muon parameters: per layer (w_u, w_v, w_q, w_k, w_o [, w_gate, w_up, w_down]), then all L (w_ve)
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

        # Canonical 2-bucket grouping (auto-transposes tall projection matrices into matching wide buckets):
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

        # Persistent BF16 forward leaf tensors (`W_uvqk [5120, 512]`, zero-copy `W_o [512, 2048]`, `W_ve_all [12288, 512]`)
        self.bf16_layer_views = [None] * L
        self.w_ve_all_leaf = None
        self.leaf_records = []
        self._g_dst_by_key = {key: [] for key in self.groups}
        self._uvqk_pack_dsts = []
        self._uvqk_pack_srcs = []
        self._build_persistent_leaf_views()

        # 8x ZeRO-1 Sharded `lm_head` Global-Frobenius AdamH (`[4096, 512]`/rank -> 100% L2-resident!)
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
        self.head_surface_rows = getattr(model, "head_surface_rows", None)
        if self.head_surface_rows is not None:
            LEX.fold_surface_rows_(self.head_act, self.head_surface_rows)
        self.head_priv_dim = (D // 2) if (self.head_surface_rows is not None) else D
        self.head_r0_priv = max(
            1e-8,
            float(self.head.detach()[:, :self.head_priv_dim].float().norm().item()) / math.sqrt(max(1, V)),
        )
        self.head_row_eq_scale = (
            self.head_row_eq * math.sqrt(float(max(1, self.head_priv_dim))) / self.head_r0_priv
            if self.head_row_eq > 0.0
            else 0.0
        )
        self.head_valid_mask = torch.zeros((self.head_per_rank, 1), dtype=torch.float32, device=dev)
        if self.head_valid_rows > 0:
            self.head_valid_mask[:self.head_valid_rows] = 1.0

        self.head_sh = torch.zeros((self.head_per_rank, D), dtype=torch.float32, device=dev)
        if self.head_valid_rows > 0:
            self.head_sh[:self.head_valid_rows].copy_(self.head.detach()[self.head_r0:self.head_r1].float())
        self.head_r0_norm = float(self.head.detach().double().square().sum().clamp(min=1e-24).sqrt().item())
        self.h_mu_sh = torch.zeros_like(self.head_sh)
        self.h_nu_sh = torch.zeros_like(self.head_sh)
        self.g_head_sh = torch.zeros_like(self.head_sh)
        self.sand_head_s_sh = (
            torch.zeros(self.g_head_sh.shape, dtype=self.act_dtype, device=dev)
            if self.sand_use_head else None
        )
        self._sand_muon_tot = {}
        self._sand_muon_sh = {}
        if self.sand_use_trunk:
            for key in self.groups:
                self._sand_muon_tot[key] = torch.zeros(self.g_tot_buf[key].shape, dtype=self.act_dtype, device=dev)
                self._sand_muon_sh[key] = torch.zeros(self.g_sh_buf[key].shape, dtype=self.act_dtype, device=dev)
        self.t = 0
        self.cum_b1 = 1.0
        self.cum_b2_head = 1.0
        self.cum_b2_muon = 1.0

        # Preallocated single 36-byte non-blocking H2D schedule buffer:
        # [lr, mom, v_alpha_muon, bc2_muon, one_m_b2_head, bc1_h, bc2_h, adam_lr, head_tgt_r]
        pin_sched = (dev.type == "cuda")
        self._sched_cpu = torch.zeros(9, dtype=torch.float32, pin_memory=pin_sched)
        self._sched_gpu = torch.zeros(9, dtype=torch.float32, device=dev)

        # Exact 3-Subgroup Adam matching `#2 nanotb-13/exp09` (`base=1.0x`, `fast=3.0x`, `slow=0.25x`)
        # and exact 2-group clip (`emb` vs `oned`)!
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

        self.oned = fast_p + slow_p + base_1d
        # When `sand_use_emb` is enabled, step `self.emb` via dedicated Post-Adam `(e_mu, e_nu)`
        # so moments track unscaled gradients (zero `sqrt(nu)` cancellation & zero extra state!).
        base_p = list(base_1d) if self.sand_use_emb else ([self.emb] + base_1d)
        self.e_mu = torch.zeros_like(self.emb, dtype=torch.float32) if self.sand_use_emb else None
        self.e_nu = torch.zeros_like(self.emb, dtype=torch.float32) if self.sand_use_emb else None
        self._adam_groups_spec = [
            {"params": base_p, "lr": 0.0, "lr_scale": 1.0},
            {"params": fast_p, "lr": 0.0, "lr_scale": 3.0},
            {"params": slow_p, "lr": 0.0, "lr_scale": 0.25},
        ]
        # Order flat buffer as `[emb, oned...]` so 2-slice clip `[emb_slice, oned_slice]` is 100% contiguous!
        self.adam_params = [self.emb] + self.oned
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
        emb_n = self.emb.numel()
        self._adam_clip_slices = [self.adam_flat_buf[:emb_n], self.adam_flat_buf[emb_n:]]
        self._sand_emb_s = (
            torch.zeros(emb_n, dtype=self.act_dtype, device=dev)
            if self.sand_use_emb else None
        )

        n_all = sum(p.numel() for p in model.parameters())
        assert sum(p.numel() for p in self.muon_params + [self.head] + self.adam_params) == n_all, (
            "Parameter accounting mismatch in ShardedSplitMuonH!"
        )
        self._init_adam()
        self.swa_n = 0
        self.swa_P_sh = None
        self.swa_head_sh = None
        self.swa_adam = None
        self.pema_n = 0
        self.pema_P_sh = None
        self.pema_head_sh = None
        self.pema_adam = None
        self.pema2_n = 0
        self.pema2_P_sh = None
        self.pema2_head_sh = None
        self.pema2_adam = None
        self._final_adam_backup = None
        self._final_muon_norms = None
        self._final_head_norm = None

    def _init_adam(self):
        self.adam = torch.optim.Adam(
            [dict(g) for g in self._adam_groups_spec],
            betas=(self.b1, self.b2),
            eps=1e-8,
            weight_decay=0.0,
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
        for key in self.groups:
            d_out, d_in = key
            fn = _muon_shard_c_col if d_out < d_in else _muon_shard_c_row
            p_tmp = self.P_sh[key].clone()
            g_tmp = torch.zeros_like(self.g_sh_buf[key])
            b_tmp = torch.zeros_like(self.buf_sh[key])
            v_tmp = torch.zeros_like(self.v_bufs[key])
            _ = fn(p_tmp, g_tmp, b_tmp, v_tmp, one, mom, zero, va, one, self.act_dtype)
        h_tmp = self.head_sh.clone()
        gh_tmp = torch.zeros_like(self.g_head_sh)
        hm_tmp = torch.zeros_like(self.h_mu_sh)
        hn_tmp = torch.zeros_like(self.h_nu_sh)
        u_tmp, sc_tmp = _adamh_sh1_c(
            h_tmp, gh_tmp, hm_tmp, hn_tmp, one, self.b1, omb2, one, one, self.eps,
            self.head_row_eq_scale, self.head_r0_priv, self.head_priv_dim, self.head_valid_mask,
        )
        _ = _adamh_sh2_c(h_tmp, u_tmp, sc_tmp, zero, zero, self.act_dtype)
        if self.sand_use_head:
            g_row_tmp = torch.ones((self.head_sh.shape[0], 1), dtype=torch.float32, device=self.dev)
            u_tmp2, sc_tmp2 = _adamh_sh1_gated_c(
                h_tmp, gh_tmp, hm_tmp, hn_tmp, g_row_tmp, one, self.b1, omb2, one, one, self.eps
            )
            _ = _adamh_sh2_c(h_tmp, u_tmp2, sc_tmp2, zero, zero, self.act_dtype)
        if self.sand_use_emb:
            e_tmp = self.emb.detach().clone()
            ge_tmp = torch.zeros_like(self.emb, dtype=torch.float32)
            em_tmp = torch.zeros_like(self.e_mu)
            en_tmp = torch.zeros_like(self.e_nu)
            ge_row = torch.ones((self.emb.shape[0], 1), dtype=torch.float32, device=self.dev)
            _adam_emb_c(e_tmp, ge_tmp, em_tmp, en_tmp, zero, self.b1, omb2, one, one, 1e-8)
            _adam_emb_gated_c(e_tmp, ge_tmp, em_tmp, en_tmp, ge_row, zero, self.b1, omb2, one, one, 1e-8)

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
            for k, m_i in enumerate(p_idx):
                src = self.muon_params[m_i].t() if self.is_transposed[m_i] else self.muon_params[m_i]
                self.w_act_tot[key][k].copy_(src.to(self.act_dtype))
            self.buf_sh[key].zero_()
            self.v_bufs[key].zero_()
        self._refresh_uvqk_leaves()
        self.head_act_pad.zero_()
        self.head_act_pad[:self.head_vocab].copy_(self.head.detach().to(self.act_dtype))
        self.head_surface_rows = getattr(self.model, "head_surface_rows", None)
        if self.head_surface_rows is not None:
            LEX.fold_surface_rows_(self.head_act, self.head_surface_rows)
        self.head_sh.zero_()
        if self.head_valid_rows > 0:
            self.head_sh[:self.head_valid_rows].copy_(self.head.detach()[self.head_r0:self.head_r1].float())
        self.head_r0_norm = float(self.head.detach().double().square().sum().clamp(min=1e-24).sqrt().item())
        self.h_mu_sh.zero_()
        self.h_nu_sh.zero_()
        self.g_head_sh.zero_()
        if self.e_mu is not None:
            self.e_mu.zero_()
            self.e_nu.zero_()
        self.t = 0
        self.cum_b1 = 1.0
        self.cum_b2_head = 1.0
        self.cum_b2_muon = 1.0
        self._init_adam()
        self.clear_swa()
        self.clear_pema()
        self.clear_pema2()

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
        """Gathers sharded FP32 master trunk, VE, `lm_head`, and returns gathered per-row Fisher `row_nu` (`[V]`)."""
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
        if self._final_muon_norms is None:
            self._final_muon_norms = [
                float(p.detach().double().square().sum().clamp(min=1e-24).sqrt().item())
                for p in self.muon_params
            ]
            self._final_head_norm = float(self.head.detach().double().square().sum().clamp(min=1e-24).sqrt().item())
        return row_nu

    @torch.no_grad()
    def update_swa(self):
        """Zero-communication ZeRO-1 shard-local FP32 Cooldown SWA running average."""
        if self.swa_n == 0 or self.swa_P_sh is None:
            self.swa_P_sh = {k: v.detach().clone() for k, v in self.P_sh.items()}
            self.swa_head_sh = self.head_sh.detach().clone()
            self.swa_adam = [p.detach().float().clone() for p in self.adam_params]
            self.swa_n = 1
            return
        self.swa_n += 1
        alpha = 1.0 / float(self.swa_n)
        for k, acc in self.swa_P_sh.items():
            acc.lerp_(self.P_sh[k], alpha)
        self.swa_head_sh.lerp_(self.head_sh, alpha)
        for acc, p in zip(self.swa_adam, self.adam_params):
            acc.lerp_(p.detach().float(), alpha)

    @torch.no_grad()
    def update_pema(self, gamma: float = 1.94):
        """Zero-communication ZeRO-1 shard-local FP32 Power-EMA (`alpha_k = (gamma+1)/(k+gamma+1)`)."""
        if self.pema_n == 0 or self.pema_P_sh is None:
            self.pema_P_sh = {k: v.detach().clone() for k, v in self.P_sh.items()}
            self.pema_head_sh = self.head_sh.detach().clone()
            self.pema_adam = [p.detach().float().clone() for p in self.adam_params]
            self.pema_n = 1
            return
        self.pema_n += 1
        g1 = float(gamma) + 1.0
        alpha = g1 / (float(self.pema_n) + g1)
        for k, acc in self.pema_P_sh.items():
            acc.lerp_(self.P_sh[k], alpha)
        self.pema_head_sh.lerp_(self.head_sh, alpha)
        for acc, p in zip(self.pema_adam, self.adam_params):
            acc.lerp_(p.detach().float(), alpha)

    @torch.no_grad()
    def update_pema2(self, gamma: float = 3.50):
        """Second sharp-horizon ZeRO-1 shard-local FP32 Power-EMA (`gamma=3.50`) for Split-A OOS horizon selection."""
        if self.pema2_n == 0 or self.pema2_P_sh is None:
            self.pema2_P_sh = {k: v.detach().clone() for k, v in self.P_sh.items()}
            self.pema2_head_sh = self.head_sh.detach().clone()
            self.pema2_adam = [p.detach().float().clone() for p in self.adam_params]
            self.pema2_n = 1
            return
        self.pema2_n += 1
        g1 = float(gamma) + 1.0
        alpha = g1 / (float(self.pema2_n) + g1)
        for k, acc in self.pema2_P_sh.items():
            acc.lerp_(self.P_sh[k], alpha)
        self.pema2_head_sh.lerp_(self.head_sh, alpha)
        for acc, p in zip(self.pema2_adam, self.adam_params):
            acc.lerp_(p.detach().float(), alpha)

    @torch.no_grad()
    def _gather_avg_to_model(self, P_sh_dict, head_sh_t, adam_list, spherical: bool = False):
        if self._final_adam_backup is None:
            self._final_adam_backup = [p.detach().clone() for p in self.adam_params]
        use_dist = dist.is_initialized() and self.world > 1
        for key, idx in self.groups.items():
            cnt = len(idx)
            if use_dist:
                tot = len(self.padded_idx[key])
                d_out, d_in = key
                full_fp32 = torch.empty((tot, d_out, d_in), dtype=torch.float32, device=self.dev)
                dist.all_gather_into_tensor(full_fp32, P_sh_dict[key])
                src = full_fp32[:cnt]
            else:
                src = P_sh_dict[key][:cnt]
            for pos_in_grp, orig_i in enumerate(idx):
                mat = src[pos_in_grp].t() if self.is_transposed[orig_i] else src[pos_in_grp]
                if spherical and self._final_muon_norms is not None:
                    cur_n = float(mat.double().square().sum().clamp(min=1e-24).sqrt().item())
                    mat = mat * (self._final_muon_norms[orig_i] / cur_n)
                self.muon_params[orig_i].copy_(mat)
        V, D = self.head_vocab, self.head.shape[1]
        if use_dist:
            full_head = torch.empty((self.head_vocab_pad, D), dtype=torch.float32, device=self.dev)
            dist.all_gather_into_tensor(full_head, head_sh_t)
            h_mat = full_head[:V]
        else:
            h_mat = head_sh_t[:V]
        if spherical and self._final_head_norm is not None:
            cur_hn = float(h_mat.double().square().sum().clamp(min=1e-24).sqrt().item())
            h_mat = h_mat * (self._final_head_norm / cur_hn)
        self.head.copy_(h_mat)
        for p, acc in zip(self.adam_params, adam_list):
            p.copy_(acc.to(p.dtype))
        self.model._ws_dirty = True
        return True

    @torch.no_grad()
    def sync_swa_to_model(self, spherical: bool = False):
        """Gathers shard-local FP32 Cooldown SWA weights into `model` (backing up final Adam params)."""
        if self.swa_n <= 0 or self.swa_P_sh is None:
            return False
        return self._gather_avg_to_model(self.swa_P_sh, self.swa_head_sh, self.swa_adam, spherical=spherical)

    @torch.no_grad()
    def sync_swa_blend_to_model(self, alpha: float = 0.50, spherical: bool = True):
        """Gathers `(1 - alpha) * final + alpha * swa` projected onto the final Frobenius sphere (`sphere_blend50`)."""
        if self.swa_n <= 0 or self.swa_P_sh is None:
            return False
        if self._final_adam_backup is None:
            self._final_adam_backup = [p.detach().clone() for p in self.adam_params]
        w = float(alpha)
        blend_P_sh = {k: torch.lerp(self.P_sh[k], self.swa_P_sh[k], w) for k in self.P_sh}
        blend_head_sh = torch.lerp(self.head_sh, self.swa_head_sh, w)
        blend_adam = [torch.lerp(bak.float(), acc, w) for bak, acc in zip(self._final_adam_backup, self.swa_adam)]
        return self._gather_avg_to_model(blend_P_sh, blend_head_sh, blend_adam, spherical=spherical)

    @torch.no_grad()
    def sync_pema_to_model(self, spherical: bool = True):
        """Gathers shard-local FP32 Spherical Power-EMA weights into `model` (re-projected onto exact final Frobenius sphere)."""
        if self.pema_n <= 0 or self.pema_P_sh is None:
            return False
        return self._gather_avg_to_model(self.pema_P_sh, self.pema_head_sh, self.pema_adam, spherical=spherical)

    @torch.no_grad()
    def sync_pema2_to_model(self, spherical: bool = True):
        """Gathers second sharp-horizon Spherical Power-EMA (`gamma2`) weights into `model`."""
        if self.pema2_n <= 0 or self.pema2_P_sh is None:
            return False
        return self._gather_avg_to_model(self.pema2_P_sh, self.pema2_head_sh, self.pema2_adam, spherical=spherical)

    @torch.no_grad()
    def restore_final_to_model(self):
        """Restores exact final FP32 weights (including backed-up Adam params) into `model`."""
        if self._final_adam_backup is not None:
            for p, bak in zip(self.adam_params, self._final_adam_backup):
                p.copy_(bak)
        return self.sync_fp32_to_model()

    @torch.no_grad()
    def clear_swa(self):
        self.swa_n = 0
        self.swa_P_sh = None
        self.swa_head_sh = None
        self.swa_adam = None
        if self.pema_n == 0 and self.pema2_n == 0:
            self._final_adam_backup = None

    @torch.no_grad()
    def clear_pema(self):
        self.pema_n = 0
        self.pema_P_sh = None
        self.pema_head_sh = None
        self.pema_adam = None
        if self.swa_n == 0 and self.pema2_n == 0:
            self._final_adam_backup = None

    @torch.no_grad()
    def clear_pema2(self):
        self.pema2_n = 0
        self.pema2_P_sh = None
        self.pema2_head_sh = None
        self.pema2_adam = None
        if self.swa_n == 0 and self.pema_n == 0:
            self._final_adam_backup = None

    @torch.no_grad()
    def step(
        self,
        lr: float,
        adam_lr: float,
        gW_full_or_pad,
        head_works_list,
        mom_cd_frac: float = 0.0,
        batch_mult: float = 1.0,
        sand_strength: float = 0.0,
        sand_gamma: float = 1.0,
        sand_floor: float = 0.15,
        sW_full_or_pad=None,
        fball_head_scale: float = 1.0,
    ):
        self.t += 1
        stats = {}
        dev = self.dev
        use_dist = dist.is_initialized() and self.world > 1
        is_gloo = use_dist and dist.get_backend() == "gloo"
        sand_lam = max(0.0, min(1.0, float(sand_strength))) if (use_dist and self.sand_scope != "none") else 0.0
        sand_g = float(sand_gamma)
        sand_f = max(0.0, min(1.0, float(sand_floor)))

        # 0. Exact momentum schedule + token-horizon-invariant `beta2_eff = beta2 ** batch_mult`
        eff_pow = max(0.25, float(batch_mult)) if self.horizon_b2 else 1.0
        b2_head_eff = self.b2 ** eff_pow
        b2_muon_eff = self.muon_b2 ** eff_pow
        self.cum_b1 *= self.b1
        self.cum_b2_head *= b2_head_eff
        self.cum_b2_muon *= b2_muon_eff

        cool_m = self.m_target - (self.m_target - 0.85) * max(0.0, min(1.0, float(mom_cd_frac)))
        w_t = min(1.0, float(self.t) / max(1.0, float(self.mom_warm_steps)))
        mom_val = (1.0 - w_t) * 0.85 + w_t * cool_m

        fbh_s = float(fball_head_scale)
        head_tgt_r_val = (self.head_r0_norm * fbh_s) if (0.0 < fbh_s < 1.0) else 0.0
        self._sched_cpu[0] = float(lr)
        self._sched_cpu[1] = float(mom_val)
        self._sched_cpu[2] = float(1.0 - b2_muon_eff)
        self._sched_cpu[3] = float(max(1e-8, 1.0 - self.cum_b2_muon))
        self._sched_cpu[4] = float(1.0 - b2_head_eff)
        self._sched_cpu[5] = float(max(1e-8, 1.0 - self.cum_b1))
        self._sched_cpu[6] = float(max(1e-8, 1.0 - self.cum_b2_head))
        self._sched_cpu[7] = float(adam_lr)
        self._sched_cpu[8] = float(head_tgt_r_val)
        self._sched_gpu.copy_(self._sched_cpu, non_blocking=True)
        lr_t = self._sched_gpu[0]
        mom_t = self._sched_gpu[1]
        head_tgt_r_t = self._sched_gpu[8]
        v_alpha_muon = self._sched_gpu[2]
        bc2_muon = self._sched_gpu[3]
        one_m_b2_h = self._sched_gpu[4]
        bc1_h = self._sched_gpu[5]
        bc2_h = self._sched_gpu[6]

        # 1. Zero-copy flat Adam async all_reduce (+ overlapped BF16 `embed` Repo-SAND smooth-sign all_reduce!)
        adam_work = None
        sand_emb_work = None
        for fv, p in zip(self._adam_flat_views, self.adam_params):
            if p.grad is not fv:
                if p.grad is not None:
                    fv.copy_(p.grad)
                p.grad = fv
        if sand_lam > 0.0 and self.sand_use_emb and self._sand_emb_s is not None:
            # Zipf-invariant per-row RMS on `[V, D]` embedding gradient table
            emb_2d = self._adam_clip_slices[0].view_as(self.emb)
            row_rms_e = emb_2d.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
            self._sand_emb_s.copy_(torch.tanh(emb_2d / row_rms_e).reshape(-1).to(self.act_dtype))
            if use_dist:
                sand_emb_work = dist.all_reduce(self._sand_emb_s, op=dist.ReduceOp.AVG, async_op=True)
        if use_dist:
            adam_work = dist.all_reduce(self.adam_flat_buf, op=dist.ReduceOp.AVG, async_op=True)

        # 2. Pack BF16 leaf grads (`W_uvqk`, `W_o`, `W_ve_all`) into exact FP32 `reduce_scatter` buffers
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

        # 3. Launch 2 zero-padding exact-FP32 Muon `reduce_scatter_tensor` calls FIRST (async!)
        rs_works = []
        sand_rs_works = []
        for key in self.groups:
            if sand_lam > 0.0 and self.sand_use_trunk:
                gt = self.g_tot_buf[key]
                rms_k = gt.square().mean(dim=(-2, -1), keepdim=True).sqrt().clamp_min(1e-8)
                self._sand_muon_tot[key].copy_(torch.tanh(gt / rms_k).to(self.act_dtype))
            if use_dist and not is_gloo:
                rs_works.append(
                    dist.reduce_scatter_tensor(
                        self.g_sh_buf[key], self.g_tot_buf[key], op=dist.ReduceOp.AVG, async_op=True
                    )
                )
                if sand_lam > 0.0 and self.sand_use_trunk:
                    sand_rs_works.append(
                        dist.reduce_scatter_tensor(
                            self._sand_muon_sh[key], self._sand_muon_tot[key], op=dist.ReduceOp.AVG, async_op=True
                        )
                    )
            elif is_gloo:
                dist.all_reduce(self.g_tot_buf[key], op=dist.ReduceOp.AVG)
                per = self.g_sh_buf[key].shape[0]
                s0 = self.rank * per
                self.g_sh_buf[key].copy_(self.g_tot_buf[key][s0:s0 + per])
                if sand_lam > 0.0 and self.sand_use_trunk:
                    dist.all_reduce(self._sand_muon_tot[key], op=dist.ReduceOp.AVG)
                    self._sand_muon_sh[key].copy_(self._sand_muon_tot[key][s0:s0 + per])
            else:
                self.g_sh_buf[key].copy_(self.g_tot_buf[key])

        # 4. OVERLAP WINDOW #1: Run 8x-sharded L2-resident `lm_head` AdamH FIRST while Muon RS + Adam AR fly!
        if head_works_list:
            for wk in head_works_list:
                wk.wait()
            head_works_list.clear()
        if is_gloo and gW_full_or_pad is not None:
            self.g_head_sh.zero_()
            if self.head_valid_rows > 0:
                self.g_head_sh[:self.head_valid_rows].copy_(gW_full_or_pad[self.head_r0:self.head_r1])
            if sand_lam > 0.0 and self.sand_use_head and self.sand_head_s_sh is not None and sW_full_or_pad is not None:
                self.sand_head_s_sh.zero_()
                if self.head_valid_rows > 0:
                    self.sand_head_s_sh[:self.head_valid_rows].copy_(sW_full_or_pad[self.head_r0:self.head_r1])
        elif not use_dist and gW_full_or_pad is not None and gW_full_or_pad.data_ptr() != self.g_head_sh.data_ptr():
            self.g_head_sh[:self.head_vocab].copy_(gW_full_or_pad[:self.head_vocab])

        gate_h = None
        if sand_lam > 0.0 and self.sand_use_head and self.sand_head_s_sh is not None:
            # Post-AdamH Directional Target-Masked Per-Row Repo-SAND:
            # (1) Zero-sync `ws.tgt_hits` mask zeroes non-target ranks so 0/8 inactive rows get floor (44x less ||u||_F^2)
            # (2) Directional signed agreement ReLU(sign(g_bar) * s_bar) kills 7-vs-1 dense-softmax-repulsion leakage
            # (3) Applied POST-AdamH on `u_sh` BEFORE `||u||_F` (zero `sqrt(nu)` cancellation & zero 1/w_min spikes!)
            s_h = self.sand_head_s_sh.float()
            agr_el_h = torch.where(self.g_head_sh >= 0.0, s_h, -s_h).clamp_(0.0, 1.0)
            agr_row_h = (agr_el_h.mean(dim=-1, keepdim=True) / 0.76).clamp_(0.0, 1.0)
            gate_h = 1.0 - sand_lam * (1.0 - (sand_f + (1.0 - sand_f) * agr_row_h.pow(sand_g)))
            stats["sand_agr_head"] = agr_row_h[:self.head_valid_rows].mean() if self.head_valid_rows > 0 else agr_row_h.mean()

        sq_head = self.g_head_sh.float().square().sum()
        if use_dist:
            dist.all_reduce(sq_head, op=dist.ReduceOp.SUM)
        gnorm_head = sq_head.sqrt()
        stats["gnorm_head"] = gnorm_head
        clip_head = torch.clamp(self.mgn / gnorm_head.clamp(min=1e-12), max=1.0)

        if gate_h is not None:
            u_head_sh, head_scalars = _adamh_sh1_gated_c(
                self.head_sh, self.g_head_sh, self.h_mu_sh, self.h_nu_sh, gate_h,
                clip_head, self.b1, one_m_b2_h, bc1_h, bc2_h, self.eps,
            )
        else:
            u_head_sh, head_scalars = _adamh_sh1_c(
                self.head_sh, self.g_head_sh, self.h_mu_sh, self.h_nu_sh,
                clip_head, self.b1, one_m_b2_h, bc1_h, bc2_h, self.eps,
                self.head_row_eq_scale, self.head_r0_priv, self.head_priv_dim, self.head_valid_mask,
            )
        head_sc_work = dist.all_reduce(head_scalars, op=dist.ReduceOp.SUM, async_op=True) if use_dist else None

        # 5. Wait for Muon `reduce_scatter` + compute exact global `gnorm_muon`
        for wk in rs_works:
            wk.wait()
        for wk in sand_rs_works:
            wk.wait()
        sq_muon = torch.zeros((), dtype=torch.float32, device=dev)
        trunk_agr_sum = None
        trunk_agr_cnt = 0
        for key in self.groups:
            if sand_lam > 0.0 and self.sand_use_trunk:
                s_k = self._sand_muon_sh[key].float()
                agr_k = torch.where(self.g_sh_buf[key] >= 0.0, s_k, -s_k).clamp_(0.0, 1.0)
                gate_k = 1.0 - sand_lam * (1.0 - (sand_f + (1.0 - sand_f) * agr_k.pow(sand_g)))
                self.g_sh_buf[key].mul_(gate_k)
                trunk_agr_sum = agr_k.mean() if trunk_agr_sum is None else (trunk_agr_sum + agr_k.mean())
                trunk_agr_cnt += 1
            gm = self.g_sh_buf[key].float()
            if self.has_padding[key]:
                gm = gm * self.valid_mask_sh[key]
            sq_muon = sq_muon + gm.square().sum()
        if trunk_agr_sum is not None and trunk_agr_cnt > 0:
            stats["sand_agr_trunk"] = trunk_agr_sum / float(trunk_agr_cnt)
        if use_dist:
            dist.all_reduce(sq_muon, op=dist.ReduceOp.SUM)
        gnorm_muon = sq_muon.sqrt()
        stats["gnorm_muon"] = gnorm_muon
        clip_muon = torch.clamp(self.mgn / gnorm_muon.clamp(min=1e-12), max=1.0)

        # 6. Finish `lm_head` AdamH Part 2 + launch async BF16 `all_gather_into_tensor` into `head_act_pad`
        ag_works = []
        ag_srcs = []
        if head_sc_work is not None:
            head_sc_work.wait()
        head_bf16_sh = _adamh_sh2_c(self.head_sh, u_head_sh, head_scalars, lr_t, head_tgt_r_t, self.act_dtype).contiguous()
        if use_dist:
            ag_srcs.append(head_bf16_sh)
            ag_works.append(dist.all_gather_into_tensor(self.head_act_pad, head_bf16_sh, async_op=True))
        else:
            self.head_act_pad[:self.head_vocab].copy_(head_bf16_sh[:self.head_vocab])

        # 7. ONLY 2 compiled zero-padding PolarExpress True-Axis NorMuonH kernels + async BF16 `all_gather`
        for key in self.groups:
            d_out, d_in = key
            fn = _muon_shard_c_col if d_out < d_in else _muon_shard_c_row
            newP_bf16_sh = fn(
                self.P_sh[key], self.g_sh_buf[key], self.buf_sh[key], self.v_bufs[key],
                clip_muon, mom_t, lr_t, v_alpha_muon, bc2_muon, self.act_dtype,
            ).contiguous()
            if use_dist:
                ag_srcs.append(newP_bf16_sh)
                ag_works.append(dist.all_gather_into_tensor(self.w_act_tot[key], newP_bf16_sh, async_op=True))
            else:
                self.w_act_tot[key].copy_(newP_bf16_sh)

        # 8. OVERLAP WINDOW #2: Zero-copy 2-slice `(emb, oned)` clip + Post-Adam `embed` + fused 3-group Adam!
        if adam_work is not None:
            adam_work.wait()
        if sand_emb_work is not None:
            sand_emb_work.wait()
        clip_norms = torch._foreach_norm(self._adam_clip_slices)
        for sl, n in zip(self._adam_clip_slices, clip_norms):
            sl.mul_(torch.clamp(self.mgn / n.clamp(min=1e-12), max=1.0))
        stats["gnorm_emb"] = clip_norms[0]
        stats["gnorm_adam"] = clip_norms[1]

        if self.sand_use_emb:
            emb_g_2d = self._adam_clip_slices[0].view_as(self.emb)
            adam_lr_t = self._sched_gpu[7]
            if sand_lam > 0.0 and self._sand_emb_s is not None:
                s_e_2d = self._sand_emb_s.float().view_as(self.emb)
                agr_el_e = torch.where(emb_g_2d >= 0.0, s_e_2d, -s_e_2d).clamp_(0.0, 1.0)
                agr_row_e = (agr_el_e.mean(dim=-1, keepdim=True) / 0.76).clamp_(0.0, 1.0)
                gate_e = 1.0 - sand_lam * (1.0 - (sand_f + (1.0 - sand_f) * agr_row_e.pow(sand_g)))
                stats["sand_agr_emb"] = agr_row_e.mean()
                _adam_emb_gated_c(
                    self.emb, emb_g_2d, self.e_mu, self.e_nu, gate_e,
                    adam_lr_t, self.b1, one_m_b2_h, bc1_h, bc2_h, 1e-8,
                )
            else:
                _adam_emb_c(
                    self.emb, emb_g_2d, self.e_mu, self.e_nu,
                    adam_lr_t, self.b1, one_m_b2_h, bc1_h, bc2_h, 1e-8,
                )

        if self.wd_emb > 0.0 and adam_lr > 0.0:
            self.emb.mul_(max(0.0, 1.0 - float(adam_lr) * float(self.wd_emb)))

        for grp in self.adam.param_groups:
            grp["lr"] = adam_lr * float(grp.get("lr_scale", 1.0))
            grp["betas"] = (self.b1, b2_head_eff)
        self.adam.step()

        for wk in ag_works:
            wk.wait()
        if self.head_surface_rows is not None:
            LEX.fold_surface_rows_(self.head_act, self.head_surface_rows)
        self._refresh_uvqk_leaves()
        if not used_direct_leaf:
            for key, idx in self.groups.items():
                for pos, oi in enumerate(idx):
                    w = self.w_act_tot[key][pos]
                    self.muon_params[oi].copy_(w.t() if self.is_transposed[oi] else w)
            if self.head_surface_rows is None:
                self.head.copy_(self.head_act[:self.head_vocab])
        return stats
