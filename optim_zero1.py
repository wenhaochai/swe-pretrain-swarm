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
       - Tracks exact token-horizon-invariant `cum_b2_head` and gathers `h_nu_sh.mean(dim=-1)`.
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


def norm_preserving(P, U, lr, pn_target=None):
    pn = torch.linalg.matrix_norm(P, keepdim=True)
    un = torch.linalg.matrix_norm(U, keepdim=True).clamp(min=1e-10)
    newp = P - lr * U * pn / un
    tgt = pn if pn_target is None else pn_target
    return newp / torch.linalg.matrix_norm(newp, keepdim=True).clamp(min=1e-10) * tgt


def _muon_shard_step_row(
    P_sh, pn_init, g_raw_sh, buf_sh, v_buf_sh, clip_coef, mom, lr, v_alpha, bc2, fball_scale, act_dtype: torch.dtype
):
    """True-Axis NorMuonH shard step for d_out >= d_in (`v_dim = -1`) with Contracting Frobenius-Ball radius `pn_init * fball_scale`."""
    g_sh = g_raw_sh.float() * clip_coef
    buf_sh.mul_(mom).add_(g_sh)
    U_sh = g_sh + mom * buf_sh
    O = polar_express_fp32(U_sh)
    v_mean = O.square().mean(dim=-1, keepdim=True)
    v_buf_sh.lerp_(v_mean, v_alpha)
    v_hat = v_buf_sh / bc2
    O_eq = O * v_hat.clamp(min=1e-12).rsqrt()
    newP = norm_preserving(P_sh, O_eq, lr, pn_target=pn_init * fball_scale)
    P_sh.copy_(newP)
    return newP.to(act_dtype)


def _muon_shard_step_col(
    P_sh, pn_init, g_raw_sh, buf_sh, v_buf_sh, clip_coef, mom, lr, v_alpha, bc2, fball_scale, act_dtype: torch.dtype
):
    """True-Axis NorMuonH shard step for d_out < d_in (`v_dim = -2`) with Contracting Frobenius-Ball radius `pn_init * fball_scale`."""
    g_sh = g_raw_sh.float() * clip_coef
    buf_sh.mul_(mom).add_(g_sh)
    U_sh = g_sh + mom * buf_sh
    O = polar_express_fp32(U_sh)
    v_mean = O.square().mean(dim=-2, keepdim=True)
    v_buf_sh.lerp_(v_mean, v_alpha)
    v_hat = v_buf_sh / bc2
    O_eq = O * v_hat.clamp(min=1e-12).rsqrt()
    newP = norm_preserving(P_sh, O_eq, lr, pn_target=pn_init * fball_scale)
    P_sh.copy_(newP)
    return newP.to(act_dtype)


def _muon_shard_step_row_wd(
    P_sh, pn_init, g_raw_sh, buf_sh, v_buf_sh, clip_coef, mom, lr, wd: float, v_alpha, bc2, fball_scale, act_dtype: torch.dtype
):
    """Frobenius-Ball `pn_init * fball_scale`-capped Decoupled-WD PE-NorMuon (`v_dim = -1`).
    Allows genuine radial contraction `[0.25, fball_scale] * pn_init` while strictly blocking outward norm blowup.
    """
    g_sh = g_raw_sh.float() * clip_coef
    buf_sh.mul_(mom).add_(g_sh)
    U_sh = g_sh + mom * buf_sh
    O = polar_express_fp32(U_sh)
    v_mean = O.square().mean(dim=-1, keepdim=True)
    v_buf_sh.lerp_(v_mean, v_alpha)
    v_hat = v_buf_sh / bc2
    O_eq = O * v_hat.clamp(min=1e-12).rsqrt()
    un = torch.linalg.matrix_norm(O_eq, keepdim=True).clamp(min=1e-10)
    cap_n = pn_init * fball_scale
    newP = P_sh * (1.0 - lr * wd) - lr * O_eq * (cap_n / un)
    new_n = torch.linalg.matrix_norm(newP, keepdim=True).clamp(min=1e-10)
    scale = torch.clamp(cap_n / new_n, max=1.0) * torch.clamp((0.25 * pn_init) / new_n, min=1.0)
    newP = newP * scale
    P_sh.copy_(newP)
    return newP.to(act_dtype)


def _muon_shard_step_col_wd(
    P_sh, pn_init, g_raw_sh, buf_sh, v_buf_sh, clip_coef, mom, lr, wd: float, v_alpha, bc2, fball_scale, act_dtype: torch.dtype
):
    """Frobenius-Ball `pn_init * fball_scale`-capped Decoupled-WD PE-NorMuon (`v_dim = -2`)."""
    g_sh = g_raw_sh.float() * clip_coef
    buf_sh.mul_(mom).add_(g_sh)
    U_sh = g_sh + mom * buf_sh
    O = polar_express_fp32(U_sh)
    v_mean = O.square().mean(dim=-2, keepdim=True)
    v_buf_sh.lerp_(v_mean, v_alpha)
    v_hat = v_buf_sh / bc2
    O_eq = O * v_hat.clamp(min=1e-12).rsqrt()
    un = torch.linalg.matrix_norm(O_eq, keepdim=True).clamp(min=1e-10)
    cap_n = pn_init * fball_scale
    newP = P_sh * (1.0 - lr * wd) - lr * O_eq * (cap_n / un)
    new_n = torch.linalg.matrix_norm(newP, keepdim=True).clamp(min=1e-10)
    scale = torch.clamp(cap_n / new_n, max=1.0) * torch.clamp((0.25 * pn_init) / new_n, min=1.0)
    newP = newP * scale
    P_sh.copy_(newP)
    return newP.to(act_dtype)


def _adamh_sharded_part1(
    W_sh, g_sh, mu_sh, nu_sh, clip_coef, b1: float, one_m_b2_t, bc1, bc2, eps: float,
    row_eq_scale: float = 0.0, r0_priv: float = 1.0, s_eq: int = 0, valid_mask=None,
):
    """Fused sharded AdamH part 1: updates local (mu, nu) with horizon-invariant `b2_t`, applies optional
    RowEq-AdamH radial restoring term on token-private slice `:s_eq`, and computes 3 FP64 scalars."""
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
    scalars = torch.stack((uf.square().sum(), (wf * uf).sum(), wf.square().sum()))
    return u_sh, scalars


def _adamh_sharded_part2(W_sh, u_sh, scalars_tot, lr, act_dtype: torch.dtype):
    """Fused sharded AdamH part 2: exact global Frobenius sphere retraction + BF16 shard cast."""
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


def _adamh_sharded_part2_wd(W_sh, u_sh, scalars_tot, lr, head_pn_init: float, head_wd: float, act_dtype: torch.dtype):
    """Frobenius-Ball `head_pn_init`-capped Decoupled-WD Sharded AdamW on `lm_head` (zero extra comm).
    Allows genuine rare-token norm contraction `[0.25, 1.0] * head_pn_init` while strictly blocking outward CE blowup.
    """
    u_sq = scalars_tot[0]
    wu_dot = scalars_tot[1]
    w_sq = scalars_tot[2]
    un = u_sq.clamp(min=1e-20).sqrt()
    lr_d = lr.double()
    decay = 1.0 - lr_d * float(head_wd)
    alpha = lr_d * float(head_pn_init) / un
    new_sq = (decay * decay * w_sq - 2.0 * decay * alpha * wu_dot + alpha * alpha * u_sq).clamp(min=1e-24)
    new_n = new_sq.sqrt()
    cap_sc = torch.clamp(float(head_pn_init) / new_n, max=1.0)
    flr_sc = torch.clamp((0.25 * float(head_pn_init)) / new_n, min=1.0)
    scale_f = (cap_sc * flr_sc).float()
    newW = (W_sh * decay.float() - alpha.float() * u_sh) * scale_f
    W_sh.copy_(newW)
    return newW.to(act_dtype)


_muon_shard_c_row = _muon_shard_step_row
_muon_shard_c_col = _muon_shard_step_col
_muon_shard_c_row_wd = _muon_shard_step_row_wd
_muon_shard_c_col_wd = _muon_shard_step_col_wd
_adamh_sh1_c = _adamh_sharded_part1
_adamh_sh2_c = _adamh_sharded_part2
_adamh_sh2_wd_c = _adamh_sharded_part2_wd


def compile_optim_helpers(**kw):
    global _muon_shard_c_row, _muon_shard_c_col, _muon_shard_c_row_wd, _muon_shard_c_col_wd
    global _adamh_sh1_c, _adamh_sh2_c, _adamh_sh2_wd_c
    _muon_shard_c_row = torch.compile(_muon_shard_step_row, **kw)
    _muon_shard_c_col = torch.compile(_muon_shard_step_col, **kw)
    _muon_shard_c_row_wd = torch.compile(_muon_shard_step_row_wd, **kw)
    _muon_shard_c_col_wd = torch.compile(_muon_shard_step_col_wd, **kw)
    _adamh_sh1_c = torch.compile(_adamh_sharded_part1, **kw)
    _adamh_sh2_c = torch.compile(_adamh_sharded_part2, **kw)
    _adamh_sh2_wd_c = torch.compile(_adamh_sharded_part2_wd, **kw)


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
        emb_wd: float = 0.0,
        muon_wd: float = 0.0,
        head_wd: float = 0.0,
        head_row_eq: float = 0.0,
    ):
        self.model = model
        self.rank, self.world = rank, world
        self.m_target, self.b1, self.b2, self.eps, self.mgn = momentum, beta1, beta2, eps, max_grad_norm
        self.muon_b2 = float(muon_beta2)
        self.muon_wd = float(muon_wd)
        self.head_wd = float(head_wd)
        self.head_row_eq = float(head_row_eq)
        self.horizon_b2 = bool(horizon_b2)
        self.mom_warm_steps = int(mom_warm_steps)
        self.emb_wd = float(emb_wd)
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
        self.pn_init = {}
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
            self.pn_init[key] = torch.linalg.matrix_norm(self.P_sh[key], keepdim=True).clamp(min=1e-10).clone()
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
        hsr = getattr(model, "head_surface_rows", None)
        self.head_surface_rows = (
            hsr.to(device=dev, dtype=torch.long) if (hsr is not None and hsr.numel() > 0) else None
        )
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
        self.head_pn_init = max(1e-10, float(self.head.detach().double().norm().item()))
        self.head_act_pn_init = max(1e-10, float(self.head_act.detach().float().norm().item()))
        self.emb_pn_init = max(1e-10, float(model.embed.weight.detach().double().norm().item()))
        self.h_mu_sh = torch.zeros_like(self.head_sh)
        self.h_nu_sh = torch.zeros_like(self.head_sh)
        self.g_head_sh = torch.zeros_like(self.head_sh)
        self.t = 0
        self.cum_b1 = 1.0
        self.cum_b2_head = 1.0
        self.cum_b2_muon = 1.0

        # Preallocated single 32-byte non-blocking H2D schedule buffer:
        # [lr, mom, v_alpha_muon, bc2_muon, one_m_b2_head, bc1_h, bc2_h, adam_lr]
        pin_sched = (dev.type == "cuda")
        self._sched_cpu = torch.zeros(8, dtype=torch.float32, pin_memory=pin_sched)
        self._sched_gpu = torch.zeros(8, dtype=torch.float32, device=dev)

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
        if self.emb_wd > 0.0:
            self._adam_groups_spec = [
                {"params": [self.emb], "lr": 0.0, "lr_scale": 1.0, "weight_decay": self.emb_wd},
                {"params": base_1d, "lr": 0.0, "lr_scale": 1.0, "weight_decay": 0.0},
                {"params": fast_p, "lr": 0.0, "lr_scale": 3.0, "weight_decay": 0.0},
                {"params": slow_p, "lr": 0.0, "lr_scale": 0.25, "weight_decay": 0.0},
            ]
        else:
            base_p = [self.emb] + base_1d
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

        n_all = sum(p.numel() for p in model.parameters())
        assert sum(p.numel() for p in self.muon_params + [self.head] + self.adam_params) == n_all, (
            "Parameter accounting mismatch in ShardedSplitMuonH!"
        )
        self._init_adam()
        self.swa_n = 0
        self.swa_P_sh = None
        self.swa_head_sh = None
        self.swa_adam = None
        self.swa_late_n = 0
        self.swa_late_P_sh = None
        self.swa_late_head_sh = None
        self.swa_late_adam = None
        self.ema_n = 0
        self.ema_fast_P_sh = None
        self.ema_fast_head_sh = None
        self.ema_fast_adam = None
        self.ema_slow_P_sh = None
        self.ema_slow_head_sh = None
        self.ema_slow_adam = None
        self._final_adam_backup = None

    def _init_adam(self):
        opt_cls = torch.optim.AdamW if self.emb_wd > 0.0 else torch.optim.Adam
        self.adam = opt_cls(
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
            p_tmp = self.P_sh[key].clone()
            g_tmp = torch.zeros_like(self.g_sh_buf[key])
            b_tmp = torch.zeros_like(self.buf_sh[key])
            v_tmp = torch.zeros_like(self.v_bufs[key])
            if self.muon_wd > 0.0:
                fn = _muon_shard_c_col_wd if d_out < d_in else _muon_shard_c_row_wd
                _ = fn(p_tmp, self.pn_init[key], g_tmp, b_tmp, v_tmp, one, mom, zero, self.muon_wd, va, one, one, self.act_dtype)
            else:
                fn = _muon_shard_c_col if d_out < d_in else _muon_shard_c_row
                _ = fn(p_tmp, self.pn_init[key], g_tmp, b_tmp, v_tmp, one, mom, zero, va, one, one, self.act_dtype)
        h_tmp = self.head_sh.clone()
        gh_tmp = torch.zeros_like(self.g_head_sh)
        hm_tmp = torch.zeros_like(self.h_mu_sh)
        hn_tmp = torch.zeros_like(self.h_nu_sh)
        u_tmp, sc_tmp = _adamh_sh1_c(
            h_tmp, gh_tmp, hm_tmp, hn_tmp, one, self.b1, omb2, one, one, self.eps,
            self.head_row_eq_scale, self.head_r0_priv, self.head_priv_dim, self.head_valid_mask,
        )
        if self.head_wd > 0.0:
            _ = _adamh_sh2_wd_c(h_tmp, u_tmp, sc_tmp, zero, self.head_pn_init, self.head_wd, self.act_dtype)
        else:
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
            self.pn_init[key].copy_(torch.linalg.matrix_norm(self.P_sh[key], keepdim=True).clamp(min=1e-10))
            for k, m_i in enumerate(p_idx):
                src = self.muon_params[m_i].t() if self.is_transposed[m_i] else self.muon_params[m_i]
                self.w_act_tot[key][k].copy_(src.to(self.act_dtype))
            self.buf_sh[key].zero_()
            self.v_bufs[key].zero_()
        self._refresh_uvqk_leaves()
        self.head_act_pad.zero_()
        self.head_act_pad[:self.head_vocab].copy_(self.head.detach().to(self.act_dtype))
        hsr = getattr(self.model, "head_surface_rows", None)
        self.head_surface_rows = (
            hsr.to(device=self.dev, dtype=torch.long) if (hsr is not None and hsr.numel() > 0) else None
        )
        if self.head_surface_rows is not None:
            LEX.fold_surface_rows_(self.head_act, self.head_surface_rows)
        D = self.head.shape[1]
        self.head_priv_dim = (D // 2) if (self.head_surface_rows is not None) else D
        self.head_r0_priv = max(
            1e-8,
            float(self.head.detach()[:, :self.head_priv_dim].float().norm().item()) / math.sqrt(max(1, self.head_vocab)),
        )
        self.head_row_eq_scale = (
            self.head_row_eq * math.sqrt(float(max(1, self.head_priv_dim))) / self.head_r0_priv
            if self.head_row_eq > 0.0
            else 0.0
        )
        self.head_sh.zero_()
        if self.head_valid_rows > 0:
            self.head_sh[:self.head_valid_rows].copy_(self.head.detach()[self.head_r0:self.head_r1].float())
        self.head_pn_init = max(1e-10, float(self.head.detach().double().norm().item()))
        self.head_act_pn_init = max(1e-10, float(self.head_act.detach().float().norm().item()))
        self.emb_pn_init = max(1e-10, float(self.emb.detach().double().norm().item()))
        self.h_mu_sh.zero_()
        self.h_nu_sh.zero_()
        self.g_head_sh.zero_()
        self.t = 0
        self.cum_b1 = 1.0
        self.cum_b2_head = 1.0
        self.cum_b2_muon = 1.0
        self._init_adam()
        self.clear_avgs()

    @torch.no_grad()
    def clear_avgs(self):
        self.swa_n = 0
        self.swa_P_sh = self.swa_head_sh = self.swa_adam = None
        self.swa_late_n = 0
        self.swa_late_P_sh = self.swa_late_head_sh = self.swa_late_adam = None
        self.ema_n = 0
        self.ema_fast_P_sh = self.ema_fast_head_sh = self.ema_fast_adam = None
        self.ema_slow_P_sh = self.ema_slow_head_sh = self.ema_slow_adam = None
        self._final_adam_backup = None

    @torch.no_grad()
    def update_swa(self, include_late: bool = False):
        """Zero-communication ZeRO-1 shard-local FP32 Dense Cooldown SWA running average."""
        if self.swa_n == 0 or self.swa_P_sh is None:
            self.swa_P_sh = {k: v.detach().clone() for k, v in self.P_sh.items()}
            self.swa_head_sh = self.head_sh.detach().clone()
            self.swa_adam = [p.detach().float().clone() for p in self.adam_params]
            self.swa_n = 1
        else:
            self.swa_n += 1
            alpha = 1.0 / float(self.swa_n)
            for k, acc in self.swa_P_sh.items():
                acc.lerp_(self.P_sh[k], alpha)
            self.swa_head_sh.lerp_(self.head_sh, alpha)
            for acc, p in zip(self.swa_adam, self.adam_params):
                acc.lerp_(p.detach().float(), alpha)
        if include_late:
            if self.swa_late_n == 0 or self.swa_late_P_sh is None:
                self.swa_late_P_sh = {k: v.detach().clone() for k, v in self.P_sh.items()}
                self.swa_late_head_sh = self.head_sh.detach().clone()
                self.swa_late_adam = [p.detach().float().clone() for p in self.adam_params]
                self.swa_late_n = 1
            else:
                self.swa_late_n += 1
                alpha_l = 1.0 / float(self.swa_late_n)
                for k, acc in self.swa_late_P_sh.items():
                    acc.lerp_(self.P_sh[k], alpha_l)
                self.swa_late_head_sh.lerp_(self.head_sh, alpha_l)
                for acc, p in zip(self.swa_late_adam, self.adam_params):
                    acc.lerp_(p.detach().float(), alpha_l)

    @torch.no_grad()
    def update_ema(self, beta_fast: float = 0.94, beta_slow: float = 0.98):
        """Zero-communication ZeRO-1 shard-local FP32 Dual-Horizon Cooldown EMA."""
        if self.ema_n == 0 or self.ema_fast_P_sh is None:
            self.ema_fast_P_sh = {k: v.detach().clone() for k, v in self.P_sh.items()}
            self.ema_fast_head_sh = self.head_sh.detach().clone()
            self.ema_fast_adam = [p.detach().float().clone() for p in self.adam_params]
            self.ema_slow_P_sh = {k: v.detach().clone() for k, v in self.P_sh.items()}
            self.ema_slow_head_sh = self.head_sh.detach().clone()
            self.ema_slow_adam = [p.detach().float().clone() for p in self.adam_params]
            self.ema_n = 1
            return
        self.ema_n += 1
        af = 1.0 - float(beta_fast)
        as_ = 1.0 - float(beta_slow)
        for k in self.P_sh:
            cur = self.P_sh[k]
            self.ema_fast_P_sh[k].lerp_(cur, af)
            self.ema_slow_P_sh[k].lerp_(cur, as_)
        self.ema_fast_head_sh.lerp_(self.head_sh, af)
        self.ema_slow_head_sh.lerp_(self.head_sh, as_)
        for af_a, as_a, p in zip(self.ema_fast_adam, self.ema_slow_adam, self.adam_params):
            pf = p.detach().float()
            af_a.lerp_(pf, af)
            as_a.lerp_(pf, as_)

    @torch.no_grad()
    def _gather_sharded_into_model(self, P_src, head_src, adam_src, spherical_ref=None, head_spherical_ref=None):
        if self._final_adam_backup is None:
            self._final_adam_backup = [p.detach().clone() for p in self.adam_params]
        use_dist = dist.is_initialized() and self.world > 1
        for key, idx in self.groups.items():
            cnt = len(idx)
            sh_t = P_src[key]
            if spherical_ref is not None:
                n_ref = torch.linalg.matrix_norm(spherical_ref[key], keepdim=True).clamp(min=1e-10)
                n_cur = torch.linalg.matrix_norm(sh_t, keepdim=True).clamp(min=1e-10)
                sh_t = sh_t * (n_ref / n_cur)
            if use_dist:
                tot = len(self.padded_idx[key])
                d_out, d_in = key
                full_fp32 = torch.empty((tot, d_out, d_in), dtype=torch.float32, device=self.dev)
                dist.all_gather_into_tensor(full_fp32, sh_t.contiguous())
                src = full_fp32[:cnt]
            else:
                src = sh_t[:cnt]
            for pos_in_grp, orig_i in enumerate(idx):
                mat = src[pos_in_grp].t() if self.is_transposed[orig_i] else src[pos_in_grp]
                self.muon_params[orig_i].copy_(mat)
        V, D = self.head_vocab, self.head.shape[1]
        h_sh = head_src
        if head_spherical_ref is not None:
            sq = torch.stack((
                head_spherical_ref.double().square().sum(),
                h_sh.double().square().sum(),
            ))
            if use_dist:
                dist.all_reduce(sq, op=dist.ReduceOp.SUM)
            h_scale = (sq[0].clamp(min=1e-24).sqrt() / sq[1].clamp(min=1e-24).sqrt()).float()
            h_sh = h_sh * h_scale
        if use_dist:
            full_head = torch.empty((self.head_vocab_pad, D), dtype=torch.float32, device=self.dev)
            dist.all_gather_into_tensor(full_head, h_sh.contiguous())
            self.head.copy_(full_head[:V])
        else:
            self.head.copy_(h_sh[:V])
        for p, acc in zip(self.adam_params, adam_src):
            p.copy_(acc.to(p.dtype))
        self.model._ws_dirty = True
        return True

    @torch.no_grad()
    def sync_avg_to_model(self, kind: str) -> bool:
        """Gathers shard-local FP32 SWA/EMA candidate into `model` (backing up final Adam params)."""
        if kind == "swa" and self.swa_n >= 1 and self.swa_P_sh is not None:
            return self._gather_sharded_into_model(self.swa_P_sh, self.swa_head_sh, self.swa_adam)
        if kind == "swa_sph" and self.swa_n >= 1 and self.swa_P_sh is not None:
            return self._gather_sharded_into_model(
                self.swa_P_sh, self.swa_head_sh, self.swa_adam,
                spherical_ref=self.P_sh, head_spherical_ref=self.head_sh,
            )
        if kind in ("swa_sph07", "swa_sph05") and self.swa_n >= 1 and self.swa_P_sh is not None:
            if self._final_adam_backup is None:
                self._final_adam_backup = [p.detach().clone() for p in self.adam_params]
            alpha = 0.7 if kind == "swa_sph07" else 0.5
            oma = 1.0 - alpha
            b_P = {k: alpha * self.swa_P_sh[k] + oma * self.P_sh[k] for k in self.P_sh}
            b_h = alpha * self.swa_head_sh + oma * self.head_sh
            b_a = [alpha * a + oma * b.float() for a, b in zip(self.swa_adam, self._final_adam_backup)]
            return self._gather_sharded_into_model(
                b_P, b_h, b_a, spherical_ref=self.P_sh, head_spherical_ref=self.head_sh,
            )
        if kind == "swa_late" and self.swa_late_n >= 1 and self.swa_late_P_sh is not None:
            return self._gather_sharded_into_model(self.swa_late_P_sh, self.swa_late_head_sh, self.swa_late_adam)
        if kind == "ema_fast" and self.ema_n >= 1 and self.ema_fast_P_sh is not None:
            return self._gather_sharded_into_model(self.ema_fast_P_sh, self.ema_fast_head_sh, self.ema_fast_adam)
        if kind == "ema_slow" and self.ema_n >= 1 and self.ema_slow_P_sh is not None:
            return self._gather_sharded_into_model(self.ema_slow_P_sh, self.ema_slow_head_sh, self.ema_slow_adam)
        if kind == "blend_swa_ema" and self.swa_n >= 1 and self.ema_n >= 1 and self.swa_P_sh is not None and self.ema_slow_P_sh is not None:
            b_P = {k: 0.5 * (self.swa_P_sh[k] + self.ema_slow_P_sh[k]) for k in self.P_sh}
            b_h = 0.5 * (self.swa_head_sh + self.ema_slow_head_sh)
            b_a = [0.5 * (a + b) for a, b in zip(self.swa_adam, self.ema_slow_adam)]
            return self._gather_sharded_into_model(b_P, b_h, b_a)
        if kind == "blend_swa_final" and self.swa_n >= 1 and self.swa_P_sh is not None:
            if self._final_adam_backup is None:
                self._final_adam_backup = [p.detach().clone() for p in self.adam_params]
            b_P = {k: 0.5 * (self.swa_P_sh[k] + self.P_sh[k]) for k in self.P_sh}
            b_h = 0.5 * (self.swa_head_sh + self.head_sh)
            b_a = [0.5 * (a + b.float()) for a, b in zip(self.swa_adam, self._final_adam_backup)]
            return self._gather_sharded_into_model(b_P, b_h, b_a)
        return False

    @torch.no_grad()
    def restore_final_to_model(self):
        """Restores exact final FP32 weights (including backed-up Adam params) into `model`."""
        if self._final_adam_backup is not None:
            for p, bak in zip(self.adam_params, self._final_adam_backup):
                p.copy_(bak)
        return self.sync_fp32_to_model()

    @torch.no_grad()
    def norm_ratios(self):
        """Returns `(muon_norm_ratio, head_norm_ratio, emb_norm_ratio)` relative to init (rank-local estimate for Muon)."""
        m_ratios = []
        for key in self.groups:
            cur = torch.linalg.matrix_norm(self.P_sh[key], keepdim=True)
            m_ratios.append(float((cur / self.pn_init[key]).mean().item()))
        muon_r = sum(m_ratios) / max(1, len(m_ratios))
        head_r = float(self.head_act.detach().float().norm().item()) / self.head_act_pn_init
        emb_r = float(self.emb.detach().float().norm().item()) / self.emb_pn_init
        return muon_r, head_r, emb_r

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
        fball_radius_scale: float = 1.0,
    ):
        self.t += 1
        stats = {}
        dev = self.dev
        use_dist = dist.is_initialized() and self.world > 1
        is_gloo = use_dist and dist.get_backend() == "gloo"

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

        self._sched_cpu[0] = float(lr)
        self._sched_cpu[1] = float(mom_val)
        self._sched_cpu[2] = float(1.0 - b2_muon_eff)
        self._sched_cpu[3] = float(max(1e-8, 1.0 - self.cum_b2_muon))
        self._sched_cpu[4] = float(1.0 - b2_head_eff)
        self._sched_cpu[5] = float(max(1e-8, 1.0 - self.cum_b1))
        self._sched_cpu[6] = float(max(1e-8, 1.0 - self.cum_b2_head))
        self._sched_cpu[7] = float(max(0.25, min(1.0, float(fball_radius_scale))))
        self._sched_gpu.copy_(self._sched_cpu, non_blocking=True)
        lr_t = self._sched_gpu[0]
        mom_t = self._sched_gpu[1]
        v_alpha_muon = self._sched_gpu[2]
        bc2_muon = self._sched_gpu[3]
        one_m_b2_h = self._sched_gpu[4]
        bc1_h = self._sched_gpu[5]
        bc2_h = self._sched_gpu[6]
        fball_scale_t = self._sched_gpu[7]

        # 1. Zero-copy flat Adam async all_reduce! (Autograd wrote directly into `adam_flat_buf` views!)
        adam_work = None
        for fv, p in zip(self._adam_flat_views, self.adam_params):
            if p.grad is not fv:
                if p.grad is not None:
                    fv.copy_(p.grad)
                p.grad = fv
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

        # 4. OVERLAP WINDOW #1: Run 8x-sharded L2-resident `lm_head` AdamH FIRST while Muon RS + Adam AR fly!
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
            self.head_row_eq_scale, self.head_r0_priv, self.head_priv_dim, self.head_valid_mask,
        )
        head_sc_work = dist.all_reduce(head_scalars, op=dist.ReduceOp.SUM, async_op=True) if use_dist else None

        # 5. Wait for Muon `reduce_scatter` + compute exact global `gnorm_muon`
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

        # 6. Finish `lm_head` AdamH/AdamW Part 2 + launch async BF16 `all_gather_into_tensor` into `head_act_pad`
        ag_works = []
        ag_srcs = []
        if head_sc_work is not None:
            head_sc_work.wait()
        if self.head_wd > 0.0:
            head_bf16_sh = _adamh_sh2_wd_c(
                self.head_sh, u_head_sh, head_scalars, lr_t, self.head_pn_init, self.head_wd, self.act_dtype
            ).contiguous()
        else:
            head_bf16_sh = _adamh_sh2_c(self.head_sh, u_head_sh, head_scalars, lr_t, self.act_dtype).contiguous()
        if use_dist:
            ag_srcs.append(head_bf16_sh)
            ag_works.append(dist.all_gather_into_tensor(self.head_act_pad, head_bf16_sh, async_op=True))
        else:
            self.head_act_pad[:self.head_vocab].copy_(head_bf16_sh[:self.head_vocab])

        # 7. ONLY 2 compiled zero-padding PolarExpress True-Axis NorMuonH/NorMuonWD kernels + async BF16 `all_gather`
        for key in self.groups:
            d_out, d_in = key
            if self.muon_wd > 0.0:
                fn = _muon_shard_c_col_wd if d_out < d_in else _muon_shard_c_row_wd
                newP_bf16_sh = fn(
                    self.P_sh[key], self.pn_init[key], self.g_sh_buf[key], self.buf_sh[key], self.v_bufs[key],
                    clip_muon, mom_t, lr_t, self.muon_wd, v_alpha_muon, bc2_muon, fball_scale_t, self.act_dtype,
                ).contiguous()
            else:
                fn = _muon_shard_c_col if d_out < d_in else _muon_shard_c_row
                newP_bf16_sh = fn(
                    self.P_sh[key], self.pn_init[key], self.g_sh_buf[key], self.buf_sh[key], self.v_bufs[key],
                    clip_muon, mom_t, lr_t, v_alpha_muon, bc2_muon, fball_scale_t, self.act_dtype,
                ).contiguous()
            if use_dist:
                ag_srcs.append(newP_bf16_sh)
                ag_works.append(dist.all_gather_into_tensor(self.w_act_tot[key], newP_bf16_sh, async_op=True))
            else:
                self.w_act_tot[key].copy_(newP_bf16_sh)

        # 8. OVERLAP WINDOW #2: Zero-copy 2-slice `(emb, oned)` clip + fused 3-group Adam overlapped with `ag_works`!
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
            elif self.world == 1:
                self.head.copy_(self.head_sh[:self.head_vocab])
        return stats
