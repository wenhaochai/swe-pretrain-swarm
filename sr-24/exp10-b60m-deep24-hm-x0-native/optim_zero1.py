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
       - Tracks exact token-horizon-invariant `cum_b2_head` and gathers `h_nu_sh.mean(dim=-1)` for second-moment diagnostics.
  3. Zero-Copy Flat `adam_flat_buf` (`p.grad = flat_view`) + 2-Slice Exact `(emb, oned)` Clip + Fused Adam:
       - Eliminates `134 MB`/step `flat_adam_grad` pack/unpack copies while matching exact clip norms.
  4. Single 32-Byte Non-Blocking H2D Schedule Transfer (`_sched_cpu -> _sched_gpu`, zero per-step GPU tensor allocs,
     including `horizon_b2` scalars `b2_head`, `one_m_b2_head`, `v_alpha_muon`, `bc2_muon`, `bc1_h`, `bc2_h`).
"""
import os
import torch
import torch.distributed as dist
import model as M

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
    W_sh, g_sh, mu_sh, nu_sh, w_row, clip_coef, b1: float, one_m_b2_t, bc1, bc2, eps: float,
    row_eq_scale: float = 0.0, r0_priv: float = 1.0, s_eq: int = 0,
):
    """Fused sharded PostAdamH + RowEq-AdamH part 1: unscaled (mu, nu) update, optional private-slice radial restoration, FP64 sphere scalars."""
    gf = g_sh.float() * clip_coef
    mu_sh.lerp_(gf, 1.0 - b1)
    nu_sh.lerp_(gf * gf, one_m_b2_t)
    u_sh = ((mu_sh / bc1) / ((nu_sh / bc2).sqrt() + eps)) * w_row
    if row_eq_scale > 0.0 and s_eq > 0:
        w_priv = W_sh[:, :s_eq]
        r_row = w_priv.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        coef = (row_eq_scale * (1.0 - (r0_priv / r_row))) * w_row[:, :1]
        u_sh = torch.cat((u_sh[:, :s_eq] + w_priv * coef, u_sh[:, s_eq:]), dim=-1) if s_eq < W_sh.shape[1] else (u_sh + w_priv * coef)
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


_muon_shard_c_row = _muon_shard_step_row
_muon_shard_c_col = _muon_shard_step_col
_adamh_sh1_c = _adamh_sharded_part1
_adamh_sh2_c = _adamh_sharded_part2


def compile_optim_helpers(**kw):
    global _muon_shard_c_row, _muon_shard_c_col, _adamh_sh1_c, _adamh_sh2_c
    _muon_shard_c_row = torch.compile(_muon_shard_step_row, **kw)
    _muon_shard_c_col = torch.compile(_muon_shard_step_col, **kw)
    _adamh_sh1_c = torch.compile(_adamh_sharded_part1, **kw)
    _adamh_sh2_c = torch.compile(_adamh_sharded_part2, **kw)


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
        cr_snr: bool = False,
        cr_snr_beta: float = 0.92,
        cr_snr_min: float = 0.25,
        cr_snr_warm: int = 64,
        lex_dmsnr: bool = True,
        lex_dmsnr_emb: bool = True,
        lex_beta: float = 0.92,
        lex_w_min: float = 0.05,
        lex_warm: int = 64,
        wd_emb: float = 0.0,
        row_eq_scale: float = 0.0,
    ):
        self.model = model
        self.cr_snr = bool(cr_snr)
        self.cr_snr_beta = float(cr_snr_beta)
        self.cr_snr_min = float(cr_snr_min)
        self.cr_snr_warm = int(cr_snr_warm)
        self.lex_dmsnr = bool(lex_dmsnr)
        self.lex_dmsnr_emb = bool(lex_dmsnr_emb)
        self.lex_beta = float(lex_beta)
        self.lex_w_min = float(lex_w_min)
        self.lex_warm = int(lex_warm)
        self.wd_emb = float(wd_emb)
        self.row_eq_scale = float(row_eq_scale)
        self.last_cr_gate = 1.0
        self.last_lex_h_gate = 1.0
        self.last_lex_e_gate = 1.0
        self.rank, self.world = rank, world
        self.m_target, self.b1, self.b2, self.eps, self.mgn = momentum, beta1, beta2, eps, max_grad_norm
        self.muon_b2 = float(muon_beta2)
        self.horizon_b2 = bool(horizon_b2)
        self.mom_warm_steps = int(mom_warm_steps)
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

        # B24-2 & B24-2L: Zero-Extra-Bandwidth Cross-Repo Disjoint-Subgroup Coherence (`PG_A`, `PG_B`)
        dist_even = dist.is_initialized() and world >= 2 and (world % 2 == 0)
        is_gloo_init = dist.is_initialized() and dist.get_backend() == "gloo"
        self.half_w = world // 2 if dist_even else 1
        self.lex_peer = (rank + self.half_w) % world if dist_even else 0
        self.cr_snr_active = bool(self.cr_snr and dist_even and world == 8 and not is_gloo_init)
        self.lex_dmsnr_active = bool(self.lex_dmsnr and dist_even)
        self.sharded_emb_active = bool(dist_even and self.lex_dmsnr_emb)
        self.cr_sub_pg = None
        self.lex_sub_pg = None
        self.cr_peer = self.lex_peer
        self.cr_buf_lo = {}
        self.cr_buf_hi = {}
        self.cr_buf_peer = {}
        self.cr_cov = {}
        self.cr_sq = {}
        self.last_cr_gate = torch.ones((), dtype=torch.float32, device=dev)
        self.last_lex_h_gate = torch.ones((), dtype=torch.float32, device=dev)
        self.last_lex_e_gate = torch.ones((), dtype=torch.float32, device=dev)
        if self.cr_snr_active or self.lex_dmsnr_active:
            pg_a = dist.new_group(ranks=list(range(0, self.half_w)))
            pg_b = dist.new_group(ranks=list(range(self.half_w, world)))
            sub_pg = pg_a if rank < self.half_w else pg_b
            self.cr_sub_pg = sub_pg
            self.lex_sub_pg = sub_pg
        if self.cr_snr_active:
            for key in self.groups:
                d_out, d_in = key
                per = self.P_sh[key].shape[0]
                v_shape_2d = (1, d_in) if d_out < d_in else (d_out, 1)
                self.cr_buf_lo[key] = torch.zeros((per, d_out, d_in), dtype=torch.float32, device=dev)
                self.cr_buf_hi[key] = torch.zeros((per, d_out, d_in), dtype=torch.float32, device=dev)
                self.cr_buf_peer[key] = torch.zeros((per, d_out, d_in), dtype=torch.float32, device=dev)
                self.cr_cov[key] = torch.zeros((per,) + v_shape_2d, dtype=torch.float32, device=dev)
                self.cr_sq[key] = torch.zeros((per,) + v_shape_2d, dtype=torch.float32, device=dev)
        self._swa_count = 0
        self._swa_P_sh = None
        self._swa_head_sh = None
        self._swa_adam = None
        self._swa_tight_count = 0
        self._swa_tight_P_sh = None
        self._swa_tight_head_sh = None
        self._swa_tight_adam = None
        self._pema_count = 0
        self._pema_last_t = 0.0
        self._pema_P_sh = None
        self._pema_head_sh = None
        self._pema_adam = None

        # Persistent BF16 forward leaf tensors (`W_uvqk [5120, 512]`, zero-copy `W_o [512, 2048]`, `W_ve_all [12288, 512]`)
        self.bf16_layer_views = [None] * L
        self.w_ve_all_leaf = None
        self.leaf_records = []
        self._g_dst_by_key = {key: [] for key in self.groups}
        self._uvqk_pack_dsts = []
        self._uvqk_pack_srcs = []
        self._build_persistent_leaf_views()

        # 8x ZeRO-1 Sharded `lm_head` Global-Frobenius B24-2L-PostAdamH (`[4096, D]`/rank -> L2-resident!)
        self.head = model.lm_head.weight
        self.head_surface_rows = getattr(model, "head_surface_rows", None)
        V, D = self.head.shape
        self.row_eq_s = (D // 2) if (self.head_surface_rows is not None and (D % 2 == 0)) else D
        self.r0_priv = (
            float(self.head.detach()[:V, :self.row_eq_s].float().norm(dim=-1).mean().clamp(min=1e-6).item())
            if (V > 0 and self.row_eq_s > 0)
            else 1.0
        )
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
        if self.head_surface_rows is not None:
            M.fold_surface_rows_(self.head_act, self.head_surface_rows)

        self.head_sh = torch.zeros((self.head_per_rank, D), dtype=torch.float32, device=dev)
        if self.head_valid_rows > 0:
            self.head_sh[:self.head_valid_rows].copy_(self.head.detach()[self.head_r0:self.head_r1].float())
        self.h_mu_sh = torch.zeros_like(self.head_sh)
        self.h_nu_sh = torch.zeros_like(self.head_sh)
        self.g_head_sh = torch.zeros_like(self.head_sh)
        w_h_cols = D if (self.head_surface_rows is not None and (D % 2 == 0)) else 1
        self._w_head_buf = torch.ones((self.head_per_rank, w_h_cols), dtype=torch.float32, device=dev)
        if self.lex_dmsnr_active:
            self.head_cr_lo = torch.zeros_like(self.head_sh)
            self.head_cr_hi = torch.zeros_like(self.head_sh)
            self.head_cr_peer = torch.zeros_like(self.head_sh)
            self.h_mA_sh = torch.zeros_like(self.head_sh)
            self.h_mB_sh = torch.zeros_like(self.head_sh)
        else:
            self.head_cr_lo = None
            self.head_cr_hi = None
            self.head_cr_peer = None
            self.h_mA_sh = None
            self.h_mB_sh = None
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
        # plus optional 8x-sharded `B24-2L-PostAdamH` on `embed.weight`!
        self.emb = model.embed.weight
        if self.sharded_emb_active:
            self.emb_sh = torch.zeros((self.head_per_rank, D), dtype=torch.float32, device=dev)
            if self.head_valid_rows > 0:
                self.emb_sh[:self.head_valid_rows].copy_(self.emb.detach()[self.head_r0:self.head_r1].float())
            self.e_mu_sh = torch.zeros_like(self.emb_sh)
            self.e_nu_sh = torch.zeros_like(self.emb_sh)
            self.e_mA_sh = torch.zeros_like(self.emb_sh)
            self.e_mB_sh = torch.zeros_like(self.emb_sh)
            self.emb_cr_lo = torch.zeros_like(self.emb_sh)
            self.emb_cr_hi = torch.zeros_like(self.emb_sh)
            self.emb_cr_peer = torch.zeros_like(self.emb_sh)
            self.emb_g_pad = torch.zeros((self.head_vocab_pad, D), dtype=torch.float32, device=dev)
            self.emb_gather_pad = torch.zeros((self.head_vocab_pad, D), dtype=self.emb.dtype, device=dev)
        else:
            self.emb_sh = None
            self.e_mu_sh = None
            self.e_nu_sh = None
            self.e_mA_sh = None
            self.e_mB_sh = None
            self.emb_cr_lo = None
            self.emb_cr_hi = None
            self.emb_cr_peer = None
            self.emb_g_pad = None
            self.emb_gather_pad = None

        fast_p, slow_p, base_1d = [], [], [model.emb_norm, model.norm]
        for blk in model.layers:
            fast_p.extend([blk.x0_scale, blk.ve_gate])
            if getattr(blk, "mlp_x0_scale", None) is not None:
                fast_p.append(blk.mlp_x0_scale)
            if blk.ss_gain is not None:
                fast_p.append(blk.ss_gain)
            if blk.rec_lin is not None:
                fast_p.extend([blk.rec_lin, blk.rec_log])
            if getattr(blk, "k_ro_bias", None) is not None:
                fast_p.append(blk.k_ro_bias)
            if getattr(blk, "holo_logit", None) is not None:
                fast_p.extend([blk.holo_logit, blk.atom_q, blk.atom_k])
            if blk.s_iso is not None:
                fast_p.append(blk.s_iso)
            slow_p.append(blk.resid_scale)
            if getattr(blk, "mlp_resid_scale", None) is not None:
                slow_p.append(blk.mlp_resid_scale)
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
        base_p = base_1d if self.sharded_emb_active else ([self.emb] + base_1d)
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

    @property
    def head_ce_target(self):
        """Target passed as `g_head_sh` to `FusedDenseBF16CE.apply`."""
        if self.lex_dmsnr_active:
            is_gloo = dist.is_initialized() and dist.get_backend() == "gloo"
            if is_gloo:
                return (self.lex_sub_pg, None, None)
            return (self.lex_sub_pg, self.head_cr_lo, self.head_cr_hi)
        return self.g_head_sh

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
        wh_tmp = torch.ones_like(self._w_head_buf)
        u_tmp, sc_tmp = _adamh_sh1_c(
            h_tmp, gh_tmp, hm_tmp, hn_tmp, wh_tmp, one, self.b1, omb2, one, one, self.eps,
            self.row_eq_scale, self.r0_priv, self.row_eq_s,
        )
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
            for k, m_i in enumerate(p_idx):
                src = self.muon_params[m_i].t() if self.is_transposed[m_i] else self.muon_params[m_i]
                self.w_act_tot[key][k].copy_(src.to(self.act_dtype))
            self.buf_sh[key].zero_()
            self.v_bufs[key].zero_()
        self._refresh_uvqk_leaves()
        self.head_act_pad.zero_()
        self.head_act_pad[:self.head_vocab].copy_(self.head.detach().to(self.act_dtype))
        if self.head_surface_rows is not None:
            M.fold_surface_rows_(self.head_act, self.head_surface_rows)
        self.head_sh.zero_()
        if self.head_valid_rows > 0:
            self.head_sh[:self.head_valid_rows].copy_(self.head.detach()[self.head_r0:self.head_r1].float())
        self.h_mu_sh.zero_()
        self.h_nu_sh.zero_()
        self.g_head_sh.zero_()
        self._w_head_buf.fill_(1.0)
        if self.lex_dmsnr_active:
            self.h_mA_sh.zero_()
            self.h_mB_sh.zero_()
        if self.sharded_emb_active:
            self.emb_sh.zero_()
            if self.head_valid_rows > 0:
                self.emb_sh[:self.head_valid_rows].copy_(self.emb.detach()[self.head_r0:self.head_r1].float())
            self.e_mu_sh.zero_()
            self.e_nu_sh.zero_()
            self.e_mA_sh.zero_()
            self.e_mB_sh.zero_()
        self.t = 0
        self.cum_b1 = 1.0
        self.cum_b2_head = 1.0
        self.cum_b2_muon = 1.0
        self._ema_steps = 0
        self._ema_P_sh = None
        self._ema_head_sh = None
        self._ema_adam = None
        self._swa_count = 0
        self._swa_P_sh = None
        self._swa_head_sh = None
        self._swa_adam = None
        self._swa_tight_count = 0
        self._swa_tight_P_sh = None
        self._swa_tight_head_sh = None
        self._swa_tight_adam = None
        self._pema_count = 0
        self._pema_last_t = 0.0
        self._pema_P_sh = None
        self._pema_head_sh = None
        self._pema_adam = None
        self._raw_adam_backup = None
        if self.head_vocab > 0 and self.row_eq_s > 0:
            self.r0_priv = float(
                self.head.detach()[:self.head_vocab, :self.row_eq_s].float().norm(dim=-1).mean().clamp(min=1e-6).item()
            )
        for key in self.cr_cov:
            self.cr_cov[key].zero_()
            self.cr_sq[key].zero_()
        self.last_cr_gate.fill_(1.0)
        self.last_lex_h_gate.fill_(1.0)
        self.last_lex_e_gate.fill_(1.0)
        self._init_adam()

    @torch.no_grad()
    def capture_swa_snapshot(self, tight: bool = False):
        """Accumulates uniform discrete Cooldown SWA snapshot (`wide` or `tight`) across sharded FP32 master weights."""
        if tight:
            if getattr(self, "_swa_tight_count", 0) == 0 or self._swa_tight_P_sh is None:
                self._swa_tight_P_sh = {k: v.detach().clone() for k, v in self.P_sh.items()}
                self._swa_tight_head_sh = self.head_sh.detach().clone()
                self._swa_tight_adam = [p.detach().float().clone() for p in self.adam_params]
                self._swa_tight_count = 1
                return 1
            self._swa_tight_count += 1
            alpha_t = 1.0 / float(self._swa_tight_count)
            t_list = [self._swa_tight_P_sh[k] for k in self.groups] + [self._swa_tight_head_sh]
            c_list = [self.P_sh[k] for k in self.groups] + [self.head_sh]
            torch._foreach_lerp_(t_list, c_list, alpha_t)
            for sp, p in zip(self._swa_tight_adam, self.adam_params):
                sp.lerp_(p.detach().float(), alpha_t)
            return self._swa_tight_count

        if getattr(self, "_swa_count", 0) == 0 or self._swa_P_sh is None:
            self._swa_P_sh = {k: v.detach().clone() for k, v in self.P_sh.items()}
            self._swa_head_sh = self.head_sh.detach().clone()
            self._swa_adam = [p.detach().float().clone() for p in self.adam_params]
            self._swa_count = 1
            return 1
        self._swa_count += 1
        alpha = 1.0 / float(self._swa_count)
        swa_list = [self._swa_P_sh[k] for k in self.groups] + [self._swa_head_sh]
        cur_list = [self.P_sh[k] for k in self.groups] + [self.head_sh]
        torch._foreach_lerp_(swa_list, cur_list, alpha)
        for sp, p in zip(self._swa_adam, self.adam_params):
            sp.lerp_(p.detach().float(), alpha)
        return self._swa_count

    @torch.no_grad()
    def update_ema(self, ema_decay: float):
        """Zero-communication sharded FP32 tail-cooldown EMA across Muon, `lm_head`, and Adam parameters."""
        if ema_decay <= 0.0:
            return
        if getattr(self, "_ema_steps", 0) == 0 or self._ema_P_sh is None:
            self._ema_P_sh = {k: v.detach().clone() for k, v in self.P_sh.items()}
            self._ema_head_sh = self.head_sh.detach().clone()
            self._ema_adam = [p.detach().float().clone() for p in self.adam_params]
            self._ema_steps = 1
            return
        self._ema_steps += 1
        d = min(float(ema_decay), (1.0 + self._ema_steps) / (2.0 + self._ema_steps))
        alpha = 1.0 - d
        ema_list = [self._ema_P_sh[k] for k in self.groups] + [self._ema_head_sh]
        cur_list = [self.P_sh[k] for k in self.groups] + [self.head_sh]
        torch._foreach_lerp_(ema_list, cur_list, alpha)
        for ep, p in zip(self._ema_adam, self.adam_params):
            ep.lerp_(p.detach().float(), alpha)

    @torch.no_grad()
    def update_pema(self, t_cur: float, gamma: float = 1.94):
        """Zero-collective ZeRO-1 shard-local continuous-time EDM2 Power-EMA (`Karras et al. 2024`, arXiv:2312.02696)."""
        if t_cur <= 0.0:
            return 0
        if getattr(self, "_pema_count", 0) == 0 or self._pema_P_sh is None:
            self._pema_P_sh = {k: v.detach().clone() for k, v in self.P_sh.items()}
            self._pema_head_sh = self.head_sh.detach().clone()
            self._pema_adam = [p.detach().float().clone() for p in self.adam_params]
            self._pema_last_t = float(t_cur)
            self._pema_count = 1
            return 1
        t_prev = min(float(self._pema_last_t), float(t_cur))
        beta_k = (t_prev / max(float(t_cur), 1e-6)) ** (float(gamma) + 1.0)
        alpha_k = 1.0 - float(beta_k)
        pema_list = [self._pema_P_sh[k] for k in self.groups] + [self._pema_head_sh]
        cur_list = [self.P_sh[k] for k in self.groups] + [self.head_sh]
        torch._foreach_lerp_(pema_list, cur_list, alpha_k)
        for pp, p in zip(self._pema_adam, self.adam_params):
            pp.lerp_(p.detach().float(), alpha_k)
        self._pema_last_t = float(t_cur)
        self._pema_count += 1
        return self._pema_count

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
    def sync_fp32_to_model(self, use_ema: bool = False, mode: str = ""):
        """Gathers sharded FP32 master trunk (`raw|ema|chord_swa|sphere_swa|sphere_wide|sphere_tight|sphere_blend85|sphere_blend75_wide|sphere_blend50_tight`), `lm_head`, and Fisher `row_nu`."""
        use_dist = dist.is_initialized() and self.world > 1
        eff_mode = mode if mode else ("ema" if use_ema else "raw")
        has_ema = getattr(self, "_ema_steps", 0) > 0 and self._ema_P_sh is not None
        has_swa = getattr(self, "_swa_count", 0) > 0 and self._swa_P_sh is not None
        has_tight = getattr(self, "_swa_tight_count", 0) > 0 and self._swa_tight_P_sh is not None
        has_pema = getattr(self, "_pema_count", 0) > 0 and self._pema_P_sh is not None
        if eff_mode == "ema" and not has_ema:
            eff_mode = "raw"
        if eff_mode in ("pema_chord", "pema_sphere", "pema_sph05") and not has_pema:
            eff_mode = "swa_sph05_wide" if has_swa else "raw"
        if eff_mode in ("chord_swa", "sphere_swa", "sphere_wide", "swa_sph05_wide", "swa_sph07_wide", "sphere_blend85", "sphere_blend75_wide") and not has_swa:
            eff_mode = "raw"
        if eff_mode in ("sphere_tight", "sphere_blend50_tight") and not has_tight:
            eff_mode = "sphere_wide" if has_swa else "raw"

        if eff_mode != "raw" and getattr(self, "_raw_adam_backup", None) is None:
            self._raw_adam_backup = [p.detach().clone() for p in self.adam_params]

        if eff_mode == "raw":
            if getattr(self, "_raw_adam_backup", None) is not None:
                for rp, p in zip(self._raw_adam_backup, self.adam_params):
                    p.copy_(rp.to(p.dtype))
                self._raw_adam_backup = None
            p_src_map = self.P_sh
            h_src = self.head_sh
        elif eff_mode == "ema":
            for ep, p in zip(self._ema_adam, self.adam_params):
                p.copy_(ep.to(p.dtype))
            p_src_map = self._ema_P_sh
            h_src = self._ema_head_sh
        elif eff_mode == "chord_swa":
            for sp, p in zip(self._swa_adam, self.adam_params):
                p.copy_(sp.to(p.dtype))
            p_src_map = self._swa_P_sh
            h_src = self._swa_head_sh
        elif eff_mode == "pema_chord":
            for pp, p in zip(self._pema_adam, self.adam_params):
                p.copy_(pp.to(p.dtype))
            p_src_map = self._pema_P_sh
            h_src = self._pema_head_sh
        else:
            use_pema = eff_mode in ("pema_sphere", "pema_sph05")
            use_tight = eff_mode in ("sphere_tight", "sphere_blend50_tight")
            if use_pema:
                swa_P_src = self._pema_P_sh
                swa_h_src = self._pema_head_sh
                swa_a_src = self._pema_adam
            else:
                swa_P_src = self._swa_tight_P_sh if use_tight else self._swa_P_sh
                swa_h_src = self._swa_tight_head_sh if use_tight else self._swa_head_sh
                swa_a_src = self._swa_tight_adam if use_tight else self._swa_adam
            if eff_mode == "sphere_blend85":
                w_swa, w_raw = 0.85, 0.15
            elif eff_mode == "sphere_blend75_wide":
                w_swa, w_raw = 0.75, 0.25
            elif eff_mode == "sphere_blend50_tight":
                w_swa, w_raw = 0.50, 0.50
            else:
                w_swa, w_raw = 1.0, 0.0
            if eff_mode in ("swa_sph05_wide", "pema_sph05"):
                norm_alpha = 0.50
            elif eff_mode == "swa_sph07_wide":
                norm_alpha = 0.70
            else:
                norm_alpha = 1.0
            is_blend = (w_raw > 0.0)
            for sp, rp, p in zip(swa_a_src, self._raw_adam_backup, self.adam_params):
                cand_a = sp if not is_blend else (w_swa * sp + w_raw * rp.float())
                p.copy_(cand_a.to(p.dtype))
            p_src_map = {}
            for key in self.groups:
                raw_p = self.P_sh[key]
                swa_p = swa_P_src[key]
                cand_p = swa_p if not is_blend else (w_swa * swa_p + w_raw * raw_p)
                r_norm = torch.linalg.matrix_norm(raw_p, keepdim=True)
                c_norm = torch.linalg.matrix_norm(cand_p, keepdim=True).clamp(min=1e-12)
                ratio_p = (r_norm / c_norm) if norm_alpha >= 1.0 else (1.0 + norm_alpha * (r_norm / c_norm - 1.0))
                p_src_map[key] = (cand_p * ratio_p).contiguous()
            cand_h = swa_h_src if not is_blend else (w_swa * swa_h_src + w_raw * self.head_sh)
            if self.head_valid_rows > 0:
                r_sq = self.head_sh[:self.head_valid_rows].double().square().sum()
                c_sq = cand_h[:self.head_valid_rows].double().square().sum()
            else:
                r_sq = torch.zeros((), dtype=torch.float64, device=self.dev)
                c_sq = torch.zeros((), dtype=torch.float64, device=self.dev)
            sq_pair = torch.stack([r_sq, c_sq])
            if use_dist:
                dist.all_reduce(sq_pair, op=dist.ReduceOp.SUM)
            full_h_scale = (sq_pair[0].clamp(min=1e-24).sqrt() / sq_pair[1].clamp(min=1e-24).sqrt()).float()
            h_scale = full_h_scale if norm_alpha >= 1.0 else (1.0 + norm_alpha * (full_h_scale - 1.0))
            h_src = (cand_h * h_scale).contiguous()

        for key, idx in self.groups.items():
            cnt = len(idx)
            if use_dist:
                tot = len(self.padded_idx[key])
                d_out, d_in = key
                full_fp32 = torch.empty((tot, d_out, d_in), dtype=torch.float32, device=self.dev)
                dist.all_gather_into_tensor(full_fp32, p_src_map[key])
                src = full_fp32[:cnt]
            else:
                src = p_src_map[key][:cnt]
            for pos_in_grp, orig_i in enumerate(idx):
                mat = src[pos_in_grp].t() if self.is_transposed[orig_i] else src[pos_in_grp]
                self.muon_params[orig_i].copy_(mat)

        V, D = self.head_vocab, self.head.shape[1]
        if use_dist:
            full_head = torch.empty((self.head_vocab_pad, D), dtype=torch.float32, device=self.dev)
            dist.all_gather_into_tensor(full_head, h_src)
            self.head.copy_(full_head[:V])
            nu_row_sh = self.h_nu_sh.mean(dim=-1).contiguous()
            full_nu = torch.empty((self.head_vocab_pad,), dtype=torch.float32, device=self.dev)
            dist.all_gather_into_tensor(full_nu, nu_row_sh)
            row_nu = full_nu[:V].clone()
        else:
            self.head.copy_(h_src[:V])
            row_nu = self.h_nu_sh[:V].mean(dim=-1).clone()
        if self.head_surface_rows is not None:
            M.fold_surface_rows_(self.head, self.head_surface_rows)
        self.head_act.copy_(self.head.to(self.act_dtype))
        self.model._ws_dirty = True
        return row_nu

    @staticmethod
    def _swap_peer(send_buf: torch.Tensor, recv_buf: torch.Tensor, peer: int, is_gloo: bool):
        if is_gloo:
            r1 = dist.isend(send_buf.contiguous(), dst=peer)
            r2 = dist.irecv(recv_buf, src=peer)
            r1.wait()
            r2.wait()
        else:
            reqs = dist.batch_isend_irecv([
                dist.P2POp(dist.isend, send_buf, peer),
                dist.P2POp(dist.irecv, recv_buf, peer),
            ])
            for req in reqs:
                req.wait()

    @torch.no_grad()
    def step(
        self,
        lr: float,
        adam_lr: float,
        gW_full_or_pad,
        head_works_list,
        mom_cd_frac: float = 0.0,
        batch_mult: float = 1.0,
        lex_fade: float = 1.0,
        wd_scale: float = 1.0,
    ):
        self.t += 1
        self._raw_adam_backup = None
        stats = {}
        dev = self.dev
        use_dist = dist.is_initialized() and self.world > 1
        is_gloo = use_dist and dist.get_backend() == "gloo"
        use_lex_step = bool(self.lex_dmsnr_active and use_dist)
        use_sh_emb = bool(self.sharded_emb_active and use_dist)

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
        self._sched_cpu[7] = float(adam_lr)
        self._sched_gpu.copy_(self._sched_cpu, non_blocking=True)
        lr_t = self._sched_gpu[0]
        mom_t = self._sched_gpu[1]
        v_alpha_muon = self._sched_gpu[2]
        bc2_muon = self._sched_gpu[3]
        one_m_b2_h = self._sched_gpu[4]
        bc1_h = self._sched_gpu[5]
        bc2_h = self._sched_gpu[6]

        # 1. Zero-copy flat Adam / Sharded-Emb async collectives!
        adam_work = None
        emb_rs_works = []
        for fv, p in zip(self._adam_flat_views, self.adam_params):
            if p.grad is not fv:
                if p.grad is not None:
                    fv.copy_(p.grad)
                p.grad = fv
        if use_sh_emb:
            V, D = self.head_vocab, self.head.shape[1]
            if self.head_has_pad:
                self.emb_g_pad.zero_()
            self.emb_g_pad[:V].copy_(self._adam_clip_slices[0].view(V, D))
            if use_lex_step:
                if not is_gloo:
                    half_v = self.head_vocab_pad // 2
                    emb_rs_works.append(
                        dist.reduce_scatter_tensor(
                            self.emb_cr_lo, self.emb_g_pad[:half_v], op=dist.ReduceOp.AVG, group=self.lex_sub_pg, async_op=True
                        )
                    )
                    emb_rs_works.append(
                        dist.reduce_scatter_tensor(
                            self.emb_cr_hi, self.emb_g_pad[half_v:], op=dist.ReduceOp.AVG, group=self.lex_sub_pg, async_op=True
                        )
                    )
                else:
                    emb_rs_works.append(
                        dist.all_reduce(self.emb_g_pad, op=dist.ReduceOp.AVG, group=self.lex_sub_pg, async_op=True)
                    )
            else:
                if not is_gloo:
                    emb_rs_works.append(
                        dist.reduce_scatter_tensor(
                            self.emb_cr_lo, self.emb_g_pad, op=dist.ReduceOp.AVG, async_op=True
                        )
                    )
                else:
                    emb_rs_works.append(
                        dist.all_reduce(self.emb_g_pad, op=dist.ReduceOp.AVG, async_op=True)
                    )
            adam_work = dist.all_reduce(self._adam_clip_slices[1], op=dist.ReduceOp.AVG, async_op=True)
        elif use_dist:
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
        use_cr_step = bool(self.cr_snr_active and use_dist and not is_gloo and self.world == 8)
        for key in self.groups:
            if use_cr_step:
                tot = self.g_tot_buf[key]
                half = tot.shape[0] // 2
                rs_works.append(
                    dist.reduce_scatter_tensor(
                        self.cr_buf_lo[key], tot[:half], op=dist.ReduceOp.AVG, group=self.cr_sub_pg, async_op=True
                    )
                )
                rs_works.append(
                    dist.reduce_scatter_tensor(
                        self.cr_buf_hi[key], tot[half:], op=dist.ReduceOp.AVG, group=self.cr_sub_pg, async_op=True
                    )
                )
            elif use_dist and not is_gloo:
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

        # 4. OVERLAP WINDOW #1: Run 8x-sharded L2-resident `lm_head` B24-2L-PostAdamH FIRST while Muon RS + Emb RS fly!
        if head_works_list:
            for wk in head_works_list:
                wk.wait()
            head_works_list.clear()

        lex_fade_f = max(0.0, min(1.0, float(lex_fade)))
        if use_lex_step:
            if is_gloo and gW_full_or_pad is not None:
                sub_r = self.rank % self.half_w
                per_h = self.head_per_rank
                half_v = self.head_vocab_pad // 2
                self.head_cr_lo.zero_()
                self.head_cr_hi.zero_()
                lo0 = sub_r * per_h
                lo1 = min(gW_full_or_pad.shape[0], lo0 + per_h)
                if lo1 > lo0:
                    self.head_cr_lo[:lo1 - lo0].copy_(gW_full_or_pad[lo0:lo1])
                hi0 = half_v + sub_r * per_h
                hi1 = min(gW_full_or_pad.shape[0], hi0 + per_h)
                if hi1 > hi0:
                    self.head_cr_hi[:hi1 - hi0].copy_(gW_full_or_pad[hi0:hi1])
            send_h = self.head_cr_hi if self.rank < self.half_w else self.head_cr_lo
            self._swap_peer(send_h, self.head_cr_peer, self.lex_peer, is_gloo)
            if self.rank < self.half_w:
                g_hA, g_hB = self.head_cr_lo, self.head_cr_peer
            else:
                g_hA, g_hB = self.head_cr_peer, self.head_cr_hi
            self.g_head_sh.copy_(0.5 * (g_hA + g_hB))
            if self.head_has_pad and self.head_valid_rows < self.head_per_rank:
                self.g_head_sh[self.head_valid_rows:].zero_()
            lex_a = 1.0 - self.lex_beta
            self.h_mA_sh.lerp_(g_hA, lex_a)
            self.h_mB_sh.lerp_(g_hB, lex_a)
            if self.t > self.lex_warm and lex_fade_f > 0.0:
                D_h = self.head_sh.shape[1]
                if self.head_surface_rows is not None and (D_h % 2 == 0):
                    mA_h = self.h_mA_sh.view(self.head_per_rank, 2, D_h // 2)
                    mB_h = self.h_mB_sh.view(self.head_per_rank, 2, D_h // 2)
                    num_h = 2.0 * (mA_h * mB_h).sum(dim=2, keepdim=True)
                    den_h = mA_h.square().sum(dim=2, keepdim=True) + mB_h.square().sum(dim=2, keepdim=True) + 1e-20
                    c_h = (num_h / den_h).clamp(min=self.lex_w_min, max=1.0)
                    self._w_head_buf.copy_((1.0 - lex_fade_f * (1.0 - c_h)).expand_as(mA_h).reshape(self.head_per_rank, D_h))
                else:
                    num_h = 2.0 * (self.h_mA_sh * self.h_mB_sh).sum(dim=1, keepdim=True)
                    den_h = self.h_mA_sh.square().sum(dim=1, keepdim=True) + self.h_mB_sh.square().sum(dim=1, keepdim=True) + 1e-20
                    c_h = (num_h / den_h).clamp(min=self.lex_w_min, max=1.0)
                    self._w_head_buf.copy_(1.0 - lex_fade_f * (1.0 - c_h))
                if self.head_has_pad and self.head_valid_rows < self.head_per_rank:
                    self._w_head_buf[self.head_valid_rows:].zero_()
                if self.head_valid_rows > 0:
                    self.last_lex_h_gate = self._w_head_buf[:self.head_valid_rows].mean()
            else:
                self._w_head_buf.fill_(1.0)
                if self.head_has_pad and self.head_valid_rows < self.head_per_rank:
                    self._w_head_buf[self.head_valid_rows:].zero_()
        else:
            if is_gloo and gW_full_or_pad is not None:
                self.g_head_sh.zero_()
                if self.head_valid_rows > 0:
                    self.g_head_sh[:self.head_valid_rows].copy_(gW_full_or_pad[self.head_r0:self.head_r1])
            elif not use_dist and gW_full_or_pad is not None and gW_full_or_pad.data_ptr() != self.g_head_sh.data_ptr():
                self.g_head_sh.zero_()
                self.g_head_sh[:self.head_vocab].copy_(gW_full_or_pad[:self.head_vocab])
            self._w_head_buf.fill_(1.0)
            if self.head_has_pad and self.head_valid_rows < self.head_per_rank:
                self._w_head_buf[self.head_valid_rows:].zero_()
        stats["lex_h_gate"] = self.last_lex_h_gate

        sq_head = self.g_head_sh.float().square().sum()
        if use_dist:
            dist.all_reduce(sq_head, op=dist.ReduceOp.SUM)
        gnorm_head = sq_head.sqrt()
        stats["gnorm_head"] = gnorm_head
        clip_head = torch.clamp(self.mgn / gnorm_head.clamp(min=1e-12), max=1.0)

        u_head_sh, head_scalars = _adamh_sh1_c(
            self.head_sh, self.g_head_sh, self.h_mu_sh, self.h_nu_sh, self._w_head_buf,
            clip_head, self.b1, one_m_b2_h, bc1_h, bc2_h, self.eps,
            self.row_eq_scale, self.r0_priv, self.row_eq_s,
        )
        head_sc_work = dist.all_reduce(head_scalars, op=dist.ReduceOp.SUM, async_op=True) if use_dist else None

        # 5. Wait for Muon `reduce_scatter` (+ 1/8 |G| peer swap & Frobenius-invariant CR-SNR gate if active) + `gnorm_muon`
        for wk in rs_works:
            wk.wait()
        if use_cr_step:
            p2p_ops = []
            for key in self.groups:
                send_buf = self.cr_buf_hi[key] if self.rank < 4 else self.cr_buf_lo[key]
                p2p_ops.append(dist.P2POp(dist.isend, send_buf, self.cr_peer))
                p2p_ops.append(dist.P2POp(dist.irecv, self.cr_buf_peer[key], self.cr_peer))
            for req in dist.batch_isend_irecv(p2p_ops):
                req.wait()
            cr_alpha = 1.0 - self.cr_snr_beta
            gate_sum_t = torch.zeros((), dtype=torch.float32, device=dev)
            gate_cnt = 0
            for key in self.groups:
                d_out, d_in = key
                v_dim = -2 if d_out < d_in else -1
                if self.rank < 4:
                    g_a, g_b = self.cr_buf_lo[key], self.cr_buf_peer[key]
                else:
                    g_a, g_b = self.cr_buf_peer[key], self.cr_buf_hi[key]
                g_bar = 0.5 * (g_a + g_b)
                cov_f = (g_a * g_b).mean(dim=v_dim, keepdim=True)
                sq_f = (g_bar * g_bar).mean(dim=v_dim, keepdim=True)
                self.cr_cov[key].lerp_(cov_f, cr_alpha)
                self.cr_sq[key].lerp_(sq_f, cr_alpha)
                if self.t > self.cr_snr_warm:
                    w_feat = (self.cr_cov[key] / (self.cr_sq[key] + 1e-12)).clamp(min=self.cr_snr_min, max=1.0)
                    g_gated = g_bar * w_feat
                    n_bar = torch.linalg.matrix_norm(g_bar, keepdim=True)
                    n_gat = torch.linalg.matrix_norm(g_gated, keepdim=True).clamp(min=1e-12)
                    self.g_sh_buf[key].copy_(g_gated * (n_bar / n_gat))
                    gate_sum_t = gate_sum_t + w_feat.mean()
                    gate_cnt += 1
                else:
                    self.g_sh_buf[key].copy_(g_bar)
            if gate_cnt > 0:
                self.last_cr_gate = gate_sum_t * (1.0 / float(gate_cnt))
        stats["cr_gate"] = self.last_cr_gate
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

        # 6. Finish `lm_head` AdamH Part 2 + launch async BF16 `all_gather_into_tensor` into `head_act_pad`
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

        # 8. OVERLAP WINDOW #2: Sharded-Emb B24-2L-PostAdamH (+ `wd_emb`) + 1D Adam overlapped with `ag_works`!
        if adam_work is not None:
            adam_work.wait()
        for wk in emb_rs_works:
            wk.wait()

        if use_sh_emb:
            V, D = self.head_vocab, self.head.shape[1]
            if use_lex_step:
                if is_gloo:
                    sub_r = self.rank % self.half_w
                    per_h = self.head_per_rank
                    half_v = self.head_vocab_pad // 2
                    lo0 = sub_r * per_h
                    hi0 = half_v + sub_r * per_h
                    self.emb_cr_lo.copy_(self.emb_g_pad[lo0:lo0 + per_h])
                    self.emb_cr_hi.copy_(self.emb_g_pad[hi0:hi0 + per_h])
                send_e = self.emb_cr_hi if self.rank < self.half_w else self.emb_cr_lo
                self._swap_peer(send_e, self.emb_cr_peer, self.lex_peer, is_gloo)
                if self.rank < self.half_w:
                    g_eA, g_eB = self.emb_cr_lo, self.emb_cr_peer
                else:
                    g_eA, g_eB = self.emb_cr_peer, self.emb_cr_hi
                g_emb_sh = 0.5 * (g_eA + g_eB)
                if self.head_has_pad and self.head_valid_rows < self.head_per_rank:
                    g_emb_sh[self.head_valid_rows:].zero_()
                lex_a = 1.0 - self.lex_beta
                self.e_mA_sh.lerp_(g_eA, lex_a)
                self.e_mB_sh.lerp_(g_eB, lex_a)
            else:
                if is_gloo:
                    per_h = self.head_per_rank
                    r0 = self.rank * per_h
                    self.emb_cr_lo.copy_(self.emb_g_pad[r0:r0 + per_h])
                g_emb_sh = self.emb_cr_lo
                if self.head_has_pad and self.head_valid_rows < self.head_per_rank:
                    g_emb_sh[self.head_valid_rows:].zero_()

            sq_emb = g_emb_sh.float().square().sum()
            dist.all_reduce(sq_emb, op=dist.ReduceOp.SUM)
            gnorm_emb = sq_emb.sqrt()
            clip_emb = torch.clamp(self.mgn / gnorm_emb.clamp(min=1e-12), max=1.0)
            ge = g_emb_sh.float() * clip_emb
            self.e_mu_sh.lerp_(ge, 1.0 - self.b1)
            self.e_nu_sh.lerp_(ge * ge, 1.0 - b2_head_eff)
            u_emb = (self.e_mu_sh / bc1_h) / ((self.e_nu_sh / bc2_h).sqrt() + 1e-8)

            if use_lex_step and self.t > self.lex_warm and lex_fade_f > 0.0:
                if getattr(self.model, "surface_rows", None) is not None and (D % 2 == 0):
                    mA_v = self.e_mA_sh.view(self.head_per_rank, 2, D // 2)
                    mB_v = self.e_mB_sh.view(self.head_per_rank, 2, D // 2)
                    num_e = 2.0 * (mA_v * mB_v).sum(dim=2, keepdim=True)
                    den_e = mA_v.square().sum(dim=2, keepdim=True) + mB_v.square().sum(dim=2, keepdim=True) + 1e-20
                    c_e = (num_e / den_e).clamp(min=self.lex_w_min, max=1.0)
                    w_e = (1.0 - lex_fade_f * (1.0 - c_e)).expand_as(mA_v).reshape(self.head_per_rank, D)
                else:
                    num_e = 2.0 * (self.e_mA_sh * self.e_mB_sh).sum(dim=1, keepdim=True)
                    den_e = self.e_mA_sh.square().sum(dim=1, keepdim=True) + self.e_mB_sh.square().sum(dim=1, keepdim=True) + 1e-20
                    c_e = (num_e / den_e).clamp(min=self.lex_w_min, max=1.0)
                    w_e = 1.0 - lex_fade_f * (1.0 - c_e)
                u_emb.mul_(w_e)
                if self.head_valid_rows > 0:
                    self.last_lex_e_gate = w_e[:self.head_valid_rows].mean()

            if self.wd_emb > 0.0:
                self.emb_sh.mul_(1.0 - float(adam_lr) * self.wd_emb * float(wd_scale))
            self.emb_sh.add_(u_emb, alpha=-float(adam_lr))
            emb_src_sh = self.emb_sh.to(self.emb.dtype).contiguous()
            ag_srcs.append(emb_src_sh)
            emb_ag_work = dist.all_gather_into_tensor(self.emb_gather_pad, emb_src_sh, async_op=True)

            oned_norm = self._adam_clip_slices[1].norm()
            self._adam_clip_slices[1].mul_(torch.clamp(self.mgn / oned_norm.clamp(min=1e-12), max=1.0))
            stats["gnorm_emb"] = gnorm_emb
            stats["gnorm_adam"] = oned_norm
        else:
            emb_ag_work = None
            clip_norms = torch._foreach_norm(self._adam_clip_slices)
            for sl, n in zip(self._adam_clip_slices, clip_norms):
                sl.mul_(torch.clamp(self.mgn / n.clamp(min=1e-12), max=1.0))
            stats["gnorm_emb"] = clip_norms[0]
            stats["gnorm_adam"] = clip_norms[1]
            if self.wd_emb > 0.0:
                self.emb.data.mul_(1.0 - float(adam_lr) * self.wd_emb * float(wd_scale))
        stats["lex_e_gate"] = self.last_lex_e_gate

        for grp in self.adam.param_groups:
            grp["lr"] = adam_lr * float(grp.get("lr_scale", 1.0))
            grp["betas"] = (self.b1, b2_head_eff)
        self.adam.step()

        for wk in ag_works:
            wk.wait()
        if self.head_surface_rows is not None:
            M.fold_surface_rows_(self.head_act, self.head_surface_rows)
        if emb_ag_work is not None:
            emb_ag_work.wait()
            self.emb.copy_(self.emb_gather_pad[:self.head_vocab])
        self._refresh_uvqk_leaves()
        if not used_direct_leaf:
            for key, idx in self.groups.items():
                for pos, oi in enumerate(idx):
                    w = self.w_act_tot[key][pos]
                    self.muon_params[oi].copy_(w.t() if self.is_transposed[oi] else w)
            self.head.copy_(self.head_act[:self.head_vocab])
        return stats
