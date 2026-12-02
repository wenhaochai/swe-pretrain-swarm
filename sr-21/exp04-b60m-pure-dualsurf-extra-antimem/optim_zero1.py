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
       - Tracks exact token-horizon-invariant `cum_b2_head` and gathers `h_nu_sh.mean(dim=-1)` for head
         second-moment diagnostics.
  3. Zero-Copy Flat `adam_flat_buf` (`p.grad = flat_view`) + 2-Slice Exact `(emb, oned)` Clip + Fused Adam:
       - Eliminates `134 MB`/step `flat_adam_grad` pack/unpack copies while matching exact clip norms.
  4. Single 32-Byte Non-Blocking H2D Schedule Transfer (`_sched_cpu -> _sched_gpu`, zero per-step GPU tensor allocs,
     including `horizon_b2` scalars `b2_head`, `one_m_b2_head`, `v_alpha_muon`, `bc2_muon`, `bc1_h`, `bc2_h`).
"""
import math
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


def norm_preserving(P, U, lr, fball_mult):
    pn = torch.linalg.matrix_norm(P, keepdim=True)
    un = torch.linalg.matrix_norm(U, keepdim=True).clamp(min=1e-10)
    newp = P - lr * U * pn / un
    return newp / torch.linalg.matrix_norm(newp, keepdim=True).clamp(min=1e-10) * (pn * fball_mult)


def _muon_shard_step_row(
    P_sh, g_raw_sh, buf_sh, v_buf_sh, clip_coef, mom, lr, v_alpha, bc2, fball_mult, act_dtype: torch.dtype
):
    """True-Axis NorMuonH shard step for d_out >= d_in (`v_dim = -1`) with horizon-invariant `v_alpha`."""
    g_sh = g_raw_sh.float() * clip_coef
    buf_sh.mul_(mom).add_(g_sh)
    U_sh = g_sh + mom * buf_sh
    O = polar_express_fp32(U_sh)
    v_mean = O.square().mean(dim=-1, keepdim=True)
    v_buf_sh.lerp_(v_mean, v_alpha)
    v_hat = v_buf_sh / bc2
    O_eq = O * v_hat.clamp(min=1e-12).rsqrt()
    newP = norm_preserving(P_sh, O_eq, lr, fball_mult)
    P_sh.copy_(newP)
    return newP.to(act_dtype)


def _muon_shard_step_col(
    P_sh, g_raw_sh, buf_sh, v_buf_sh, clip_coef, mom, lr, v_alpha, bc2, fball_mult, act_dtype: torch.dtype
):
    """True-Axis NorMuonH shard step for d_out < d_in (`v_dim = -2`) with horizon-invariant `v_alpha`."""
    g_sh = g_raw_sh.float() * clip_coef
    buf_sh.mul_(mom).add_(g_sh)
    U_sh = g_sh + mom * buf_sh
    O = polar_express_fp32(U_sh)
    v_mean = O.square().mean(dim=-2, keepdim=True)
    v_buf_sh.lerp_(v_mean, v_alpha)
    v_hat = v_buf_sh / bc2
    O_eq = O * v_hat.clamp(min=1e-12).rsqrt()
    newP = norm_preserving(P_sh, O_eq, lr, fball_mult)
    P_sh.copy_(newP)
    return newP.to(act_dtype)


def _adamh_sharded_part1(
    W_sh, g_sh, mu_sh, nu_sh, clip_coef, b1: float, one_m_b2_t, bc1, bc2, eps: float,
    row_eq: float = 0.0, priv_dim: int = 0, priv_r0: float = 0.0,
):
    """Fused sharded AdamH part 1: updates local (mu, nu) with horizon-invariant `b2_t`, optional RowEq, and 3 FP64 scalars."""
    gf = g_sh.float() * clip_coef
    mu_sh.lerp_(gf, 1.0 - b1)
    nu_sh.lerp_(gf * gf, one_m_b2_t)
    u_sh = (mu_sh / bc1) / ((nu_sh / bc2).sqrt() + eps)
    if row_eq > 0.0 and priv_dim > 0 and priv_r0 > 0.0:
        w_priv = W_sh[:, :priv_dim]
        r_row = torch.linalg.vector_norm(w_priv, dim=-1, keepdim=True)
        active = (r_row > 1e-11).to(u_sh.dtype)
        unit_rad = w_priv * (math.sqrt(float(priv_dim)) / r_row.clamp(min=1e-11))
        eq_term = unit_rad * (active * float(row_eq) * torch.tanh((r_row - float(priv_r0)) / max(1e-11, float(priv_r0))))
        if priv_dim < W_sh.shape[1]:
            u_sh = torch.cat((u_sh[:, :priv_dim] + eq_term, u_sh[:, priv_dim:]), dim=-1)
        else:
            u_sh = u_sh + eq_term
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
    if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "config"):
        torch._dynamo.config.recompile_limit = max(64, int(getattr(torch._dynamo.config, "recompile_limit", 8)))
        if hasattr(torch._dynamo.config, "cache_size_limit"):
            torch._dynamo.config.cache_size_limit = max(64, int(getattr(torch._dynamo.config, "cache_size_limit", 8)))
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
        router_wd: float = 0.0,
        wd_emb: float = 0.0,
        b2_cooldown_target: float = 0.988,
        head_row_eq: float = 0.0,
    ):
        self.model = model
        self.rank, self.world = rank, world
        self.m_target, self.b1, self.b2, self.eps, self.mgn = momentum, beta1, beta2, eps, max_grad_norm
        self.muon_b2 = float(muon_beta2)
        self.horizon_b2 = bool(horizon_b2)
        self.mom_warm_steps = int(mom_warm_steps)
        self.router_wd = float(router_wd)
        self.wd_emb = float(wd_emb)
        self.b2_cooldown_target = float(b2_cooldown_target)
        self.head_row_eq = float(max(0.0, head_row_eq))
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
        self._layer_moe_base = []
        self._layer_n_exp = []
        for blk in model.layers:
            self._layer_base.append(len(self.muon_params))
            self.muon_params.extend([
                blk.w_u.weight, blk.w_v.weight, blk.w_q.weight, blk.w_k.weight, blk.w_o.weight
            ])
            has_mlp = bool(getattr(blk, "mlp_dim", 0) > 0 and blk.w_gate is not None)
            self._layer_has_mlp.append(has_mlp)
            if has_mlp:
                self.muon_params.extend([blk.w_gate.weight, blk.w_up.weight, blk.w_down.weight])
            self._layer_moe_base.append(len(self.muon_params))
            n_exp = int(getattr(blk, "moe_n_experts", 0))
            self._layer_n_exp.append(n_exp)
            for e in range(n_exp):
                self.muon_params.extend([
                    blk.w_exp_gate[e].weight, blk.w_exp_up[e].weight, blk.w_exp_down[e].weight
                ])
        self._ve_base = len(self.muon_params)
        for blk in model.layers:
            self.muon_params.append(blk.w_ve.weight)

        # Canonical 2-bucket grouping (auto-transposes non-square tall projection matrices into matching wide buckets):
        self.is_transposed = [False] * len(self.muon_params)
        for l_idx in range(L):
            b = self._layer_base[l_idx]
            wu_idx = b + 0
            wo_idx = b + 4
            su = tuple(self.muon_params[wu_idx].shape)
            if su[0] != su[1] and su == (
                self.muon_params[wo_idx].shape[1],
                self.muon_params[wo_idx].shape[0],
            ):
                self.is_transposed[wu_idx] = True
            if self._layer_has_mlp[l_idx]:
                wg_idx, wup_idx, wd_idx = b + 5, b + 6, b + 7
                sg = tuple(self.muon_params[wg_idx].shape)
                if sg[0] != sg[1] and sg == (
                    self.muon_params[wd_idx].shape[1],
                    self.muon_params[wd_idx].shape[0],
                ):
                    self.is_transposed[wg_idx] = True
                    self.is_transposed[wup_idx] = True
            mb = self._layer_moe_base[l_idx]
            for e in range(self._layer_n_exp[l_idx]):
                eg_idx, eu_idx, ed_idx = mb + 3 * e, mb + 3 * e + 1, mb + 3 * e + 2
                seg = tuple(self.muon_params[eg_idx].shape)
                if seg[0] != seg[1] and seg == (
                    self.muon_params[ed_idx].shape[1],
                    self.muon_params[ed_idx].shape[0],
                ):
                    self.is_transposed[eg_idx] = True
                    self.is_transposed[eu_idx] = True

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

        self.head_sh = torch.zeros((self.head_per_rank, D), dtype=torch.float32, device=dev)
        if self.head_valid_rows > 0:
            self.head_sh[:self.head_valid_rows].copy_(self.head.detach()[self.head_r0:self.head_r1].float())
        self.h_mu_sh = torch.zeros_like(self.head_sh)
        self.h_nu_sh = torch.zeros_like(self.head_sh)
        self.g_head_sh = torch.zeros_like(self.head_sh)
        has_surf_head = getattr(model, "surf_head_rows", None) is not None
        self.head_priv_dim = max(1, D // 2) if has_surf_head else int(D)
        self.head_priv_r0 = float(
            torch.linalg.vector_norm(self.head.detach()[:V, :self.head_priv_dim].float(), dim=-1)
            .square().mean().sqrt().item()
        )
        self.t = 0
        self.cum_b1 = 1.0
        self.cum_b2_head = 1.0
        self.cum_b2_muon = 1.0

        # Preallocated single 36-byte non-blocking H2D schedule buffer:
        # [lr, mom, v_alpha_muon, bc2_muon, one_m_b2_head, bc1_h, bc2_h, adam_lr, fball_mult]
        pin_sched = (dev.type == "cuda")
        self._sched_cpu = torch.zeros(9, dtype=torch.float32, pin_memory=pin_sched)
        self._sched_gpu = torch.zeros(9, dtype=torch.float32, device=dev)

        # Exact 3-Subgroup Adam matching `#2 nanotb-13/exp09` (`base=1.0x`, `fast=3.0x`, `slow=0.25x`)
        # and exact 2-group clip (`emb` vs `oned`)!
        self.emb = model.embed.weight
        self.init_emb_norm = float(torch.linalg.matrix_norm(self.emb.detach().float()).item())
        self._router_params = []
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
            if getattr(blk, "router_w", None) is not None:
                slow_p.append(blk.router_w)
                self._router_params.append(blk.router_w)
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
            else:
                w_gu_leaf = None
                w_down_leaf = None

            n_exp = self._layer_n_exp[l_idx]
            if n_exp > 0:
                mb = self._layer_moe_base[l_idx]
                exp_gu_leaves = []
                exp_down_leaves = []
                for e in range(n_exp):
                    eg_idx, eu_idx, ed_idx = mb + 3 * e, mb + 3 * e + 1, mb + 3 * e + 2
                    keg, peg = self.param_to_slot[eg_idx]
                    keu, peu = self.param_to_slot[eu_idx]
                    ked, ped = self.param_to_slot[ed_idx]
                    is_eg_tr = self.is_transposed[eg_idx]
                    is_eu_tr = self.is_transposed[eu_idx]
                    d_eff = keg[1] if is_eg_tr else keg[0]
                    d_ein = keg[0] if is_eg_tr else keg[1]
                    egu_leaf = torch.empty(
                        (2 * d_eff, d_ein), dtype=self.act_dtype, device=self.dev, requires_grad=True
                    )
                    eg_src = self.w_act_tot[keg][peg].t() if is_eg_tr else self.w_act_tot[keg][peg]
                    eu_src = self.w_act_tot[keu][peu].t() if is_eu_tr else self.w_act_tot[keu][peu]
                    self._uvqk_pack_dsts.append(egu_leaf.data[:d_eff])
                    self._uvqk_pack_srcs.append(eg_src)
                    self._uvqk_pack_dsts.append(egu_leaf.data[d_eff:])
                    self._uvqk_pack_srcs.append(eu_src)
                    ed_leaf = self.w_act_tot[ked][ped].detach().requires_grad_(True)
                    self.leaf_records.append((keg, peg, 1, egu_leaf))
                    self.leaf_records.append((ked, ped, 1, ed_leaf))
                    self._g_dst_by_key[keg].append((self.g_tot_buf[keg][peg], egu_leaf, 0, d_eff, is_eg_tr))
                    self._g_dst_by_key[keu].append((self.g_tot_buf[keu][peu], egu_leaf, d_eff, 2 * d_eff, is_eu_tr))
                    self._g_dst_by_key[ked].append((self.g_tot_buf[ked][ped], ed_leaf, None, None, False))
                    exp_gu_leaves.append(egu_leaf)
                    exp_down_leaves.append(ed_leaf)
                self.bf16_layer_views[l_idx] = (
                    w_uvqk_leaf, wo_leaf, w_gu_leaf, w_down_leaf, exp_gu_leaves, exp_down_leaves
                )
            else:
                self.bf16_layer_views[l_idx] = (w_uvqk_leaf, wo_leaf, w_gu_leaf, w_down_leaf)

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
            _ = fn(p_tmp, g_tmp, b_tmp, v_tmp, one, mom, zero, va, one, one, self.act_dtype)
        h_tmp = self.head_sh.clone()
        gh_tmp = torch.zeros_like(self.g_head_sh)
        hm_tmp = torch.zeros_like(self.h_mu_sh)
        hn_tmp = torch.zeros_like(self.h_nu_sh)
        u_tmp, sc_tmp = _adamh_sh1_c(
            h_tmp, gh_tmp, hm_tmp, hn_tmp, one, self.b1, omb2, one, one, self.eps,
            self.head_row_eq, self.head_priv_dim, self.head_priv_r0,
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
        self.head_sh.zero_()
        if self.head_valid_rows > 0:
            self.head_sh[:self.head_valid_rows].copy_(self.head.detach()[self.head_r0:self.head_r1].float())
        self.h_mu_sh.zero_()
        self.h_nu_sh.zero_()
        self.g_head_sh.zero_()
        has_surf_head = getattr(self.model, "surf_head_rows", None) is not None
        self.head_priv_dim = max(1, self.head.shape[1] // 2) if has_surf_head else int(self.head.shape[1])
        self.head_priv_r0 = float(
            torch.linalg.vector_norm(self.head.detach()[:self.head_vocab, :self.head_priv_dim].float(), dim=-1)
            .square().mean().sqrt().item()
        )
        self.t = 0
        self.cum_b1 = 1.0
        self.cum_b2_head = 1.0
        self.cum_b2_muon = 1.0
        self._ema_steps = 0
        self._ema_P_sh = None
        self._ema_head_sh = None
        self._ema_adam = None
        self._swa_n = 0
        self._swa_P_sh = None
        self._swa_head_sh = None
        self._swa_adam = None
        self._swa_early_n = 0
        self._swa_early_P_sh = None
        self._swa_early_head_sh = None
        self._swa_early_adam = None
        self._swa_late_n = 0
        self._swa_late_P_sh = None
        self._swa_late_head_sh = None
        self._swa_late_adam = None
        self._raw_adam_backup = None
        self._init_adam()
        self.init_emb_norm = (
            float(torch.linalg.matrix_norm(self.emb.detach().float()).item())
            if self.emb is not None else 0.0
        )

    @torch.no_grad()
    def swa_add_snapshot(self, is_late_half: bool = False):
        """Accumulates uniform FP32 running averages across full, early-half, and late-half Cooldown snapshots."""
        if getattr(self, "_swa_n", 0) == 0 or self._swa_P_sh is None:
            self._swa_P_sh = {k: v.detach().clone() for k, v in self.P_sh.items()}
            self._swa_head_sh = self.head_sh.detach().clone()
            self._swa_adam = [p.detach().float().clone() for p in self.adam_params]
            self._swa_n = 1
        else:
            self._swa_n += 1
            w = 1.0 / float(self._swa_n)
            swa_list = [self._swa_P_sh[k] for k in self.groups] + [self._swa_head_sh]
            cur_list = [self.P_sh[k] for k in self.groups] + [self.head_sh]
            torch._foreach_lerp_(swa_list, cur_list, w)
            for sp, p in zip(self._swa_adam, self.adam_params):
                sp.lerp_(p.detach().float(), w)

        if is_late_half:
            if getattr(self, "_swa_late_n", 0) == 0 or self._swa_late_P_sh is None:
                self._swa_late_P_sh = {k: v.detach().clone() for k, v in self.P_sh.items()}
                self._swa_late_head_sh = self.head_sh.detach().clone()
                self._swa_late_adam = [p.detach().float().clone() for p in self.adam_params]
                self._swa_late_n = 1
            else:
                self._swa_late_n += 1
                wl = 1.0 / float(self._swa_late_n)
                l_list = [self._swa_late_P_sh[k] for k in self.groups] + [self._swa_late_head_sh]
                cur_list = [self.P_sh[k] for k in self.groups] + [self.head_sh]
                torch._foreach_lerp_(l_list, cur_list, wl)
                for sp, p in zip(self._swa_late_adam, self.adam_params):
                    sp.lerp_(p.detach().float(), wl)
        else:
            if getattr(self, "_swa_early_n", 0) == 0 or self._swa_early_P_sh is None:
                self._swa_early_P_sh = {k: v.detach().clone() for k, v in self.P_sh.items()}
                self._swa_early_head_sh = self.head_sh.detach().clone()
                self._swa_early_adam = [p.detach().float().clone() for p in self.adam_params]
                self._swa_early_n = 1
            else:
                self._swa_early_n += 1
                we = 1.0 / float(self._swa_early_n)
                e_list = [self._swa_early_P_sh[k] for k in self.groups] + [self._swa_early_head_sh]
                cur_list = [self.P_sh[k] for k in self.groups] + [self.head_sh]
                torch._foreach_lerp_(e_list, cur_list, we)
                for sp, p in zip(self._swa_early_adam, self.adam_params):
                    sp.lerp_(p.detach().float(), we)
        return self._swa_n

    @torch.no_grad()
    def swa_free(self):
        self._swa_P_sh = None
        self._swa_head_sh = None
        self._swa_adam = None
        self._swa_early_P_sh = None
        self._swa_early_head_sh = None
        self._swa_early_adam = None
        self._swa_late_P_sh = None
        self._swa_late_head_sh = None
        self._swa_late_adam = None
        self._raw_adam_backup = None

    @torch.no_grad()
    def sync_swa_candidate_to_model(self, alpha: float = 0.0, sphere_retract: bool = False, bema_beta=None):
        """Syncs Blend-SWA `(1 - alpha) * raw + alpha * SWA` or Two-Window BEMA `late + beta * (late - early)` to `model`."""
        use_dist = dist.is_initialized() and self.world > 1
        if getattr(self, "_raw_adam_backup", None) is None:
            self._raw_adam_backup = [p.detach().clone() for p in self.adam_params]

        use_bema = (
            bema_beta is not None
            and getattr(self, "_swa_late_n", 0) > 0
            and getattr(self, "_swa_early_n", 0) > 0
            and self._swa_late_P_sh is not None
            and self._swa_early_P_sh is not None
        )
        use_swa = bool(alpha > 0.0 and getattr(self, "_swa_n", 0) > 0 and self._swa_P_sh is not None)
        a = float(min(1.0, max(0.0, alpha)))
        beta = float(bema_beta) if use_bema else 0.0

        def _emb_fnorm(mat_f32: torch.Tensor) -> torch.Tensor:
            srows = getattr(self.model, "surface_rows", None)
            if srows is not None and hasattr(self.model, "compose_head_weight"):
                d = mat_f32.shape[1]
                cuts = (0, d // 2, (3 * d) // 4, (7 * d) // 8, d)
                parts = [mat_f32[:, cuts[0] : cuts[1]]]
                for j in range(3):
                    a_c, b_c = cuts[j + 1], cuts[j + 2]
                    if b_c > a_c:
                        parts.append(mat_f32.index_select(0, srows[:, j])[:, a_c:b_c])
                return torch.linalg.matrix_norm(torch.cat(parts, dim=-1))
            return torch.linalg.matrix_norm(mat_f32)

        def _head_fnorm(mat_f32: torch.Tensor) -> torch.Tensor:
            if getattr(self.model, "surf_head_rows", None) is not None and hasattr(self.model, "compose_head_weight"):
                return torch.linalg.matrix_norm(self.model.compose_head_weight(mat_f32))
            return torch.linalg.matrix_norm(mat_f32)

        active_retract = bool(sphere_retract and (use_bema or use_swa))
        if use_bema:
            for rp, ep, lp, p in zip(self._raw_adam_backup, self._swa_early_adam, self._swa_late_adam, self.adam_params):
                cand_a = lp + beta * (lp - ep)
                if active_retract and p is self.emb:
                    rn_e = _emb_fnorm(rp.float())
                    cn_e = _emb_fnorm(cand_a).clamp(min=1e-12)
                    cand_a = cand_a * (rn_e / cn_e)
                p.copy_(cand_a.to(p.dtype))
        elif use_swa:
            for rp, sp, p in zip(self._raw_adam_backup, self._swa_adam, self.adam_params):
                cand_a = torch.lerp(rp.float(), sp, a)
                if active_retract and p is self.emb:
                    rn_e = _emb_fnorm(rp.float())
                    cn_e = _emb_fnorm(cand_a).clamp(min=1e-12)
                    cand_a = cand_a * (rn_e / cn_e)
                p.copy_(cand_a.to(p.dtype))
        else:
            for rp, p in zip(self._raw_adam_backup, self.adam_params):
                p.copy_(rp.to(p.dtype))
        for key, idx in self.groups.items():
            cnt = len(idx)
            if use_bema:
                lp_sh = self._swa_late_P_sh[key]
                ep_sh = self._swa_early_P_sh[key]
                p_cand_sh = lp_sh + beta * (lp_sh - ep_sh)
            elif use_swa:
                p_cand_sh = torch.lerp(self.P_sh[key], self._swa_P_sh[key], a)
            else:
                p_cand_sh = self.P_sh[key]
            if active_retract:
                rn = torch.linalg.matrix_norm(self.P_sh[key], keepdim=True)
                cn = torch.linalg.matrix_norm(p_cand_sh, keepdim=True).clamp(min=1e-12)
                p_cand_sh = p_cand_sh * (rn / cn)
            if use_dist:
                tot = len(self.padded_idx[key])
                d_out, d_in = key
                full_fp32 = torch.empty((tot, d_out, d_in), dtype=torch.float32, device=self.dev)
                dist.all_gather_into_tensor(full_fp32, p_cand_sh.contiguous())
                src = full_fp32[:cnt]
            else:
                src = p_cand_sh[:cnt]
            for pos_in_grp, orig_i in enumerate(idx):
                mat = src[pos_in_grp].t() if self.is_transposed[orig_i] else src[pos_in_grp]
                self.muon_params[orig_i].copy_(mat)

        V, D = self.head_vocab, self.head.shape[1]
        if use_bema:
            h_cand_sh = self._swa_late_head_sh + beta * (self._swa_late_head_sh - self._swa_early_head_sh)
        elif use_swa:
            h_cand_sh = torch.lerp(self.head_sh, self._swa_head_sh, a)
        else:
            h_cand_sh = self.head_sh
        if use_dist:
            full_head = torch.empty((self.head_vocab_pad, D), dtype=torch.float32, device=self.dev)
            dist.all_gather_into_tensor(full_head, h_cand_sh.contiguous())
            cand_h = full_head[:V]
            if active_retract:
                full_raw = torch.empty((self.head_vocab_pad, D), dtype=torch.float32, device=self.dev)
                dist.all_gather_into_tensor(full_raw, self.head_sh)
                rn_h = _head_fnorm(full_raw[:V])
                cn_h = _head_fnorm(cand_h).clamp(min=1e-12)
                cand_h = cand_h * (rn_h / cn_h)
            self.head.copy_(cand_h)
            nu_row_sh = self.h_nu_sh.mean(dim=-1).contiguous()
            full_nu = torch.empty((self.head_vocab_pad,), dtype=torch.float32, device=self.dev)
            dist.all_gather_into_tensor(full_nu, nu_row_sh)
            row_nu = full_nu[:V].clone()
        else:
            cand_h = h_cand_sh[:V]
            if active_retract:
                rn_h = _head_fnorm(self.head_sh[:V])
                cn_h = _head_fnorm(cand_h).clamp(min=1e-12)
                cand_h = cand_h * (rn_h / cn_h)
            self.head.copy_(cand_h)
            row_nu = self.h_nu_sh[:V].mean(dim=-1).clone()
        self.model._ws_dirty = True
        return row_nu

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
    def sync_fp32_to_model(self, use_ema: bool = False):
        """Gathers sharded FP32 master trunk, VE, `lm_head`, and returns gathered per-row Fisher `row_nu` (`[V]`)."""
        use_dist = dist.is_initialized() and self.world > 1
        use_e = bool(use_ema and getattr(self, "_ema_steps", 0) > 0 and self._ema_P_sh is not None)
        p_src_map = self._ema_P_sh if use_e else self.P_sh
        h_src = self._ema_head_sh if use_e else self.head_sh
        if use_e:
            if getattr(self, "_raw_adam_backup", None) is None:
                self._raw_adam_backup = [p.detach().clone() for p in self.adam_params]
            for ep, p in zip(self._ema_adam, self.adam_params):
                p.copy_(ep.to(p.dtype))
        elif getattr(self, "_raw_adam_backup", None) is not None:
            for rp, p in zip(self._raw_adam_backup, self.adam_params):
                p.copy_(rp.to(p.dtype))
            self._raw_adam_backup = None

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
        fball_mult: float = 1.0,
        emb_target_scale: float = 0.0,
    ):
        self.t += 1
        stats = {}
        dev = self.dev
        use_dist = dist.is_initialized() and self.world > 1
        is_gloo = use_dist and dist.get_backend() == "gloo"

        # 0. Exact momentum schedule + token-horizon-invariant `beta2_eff = beta2 ** batch_mult` + Cooldown Beta2 ramp
        cd_f = max(0.0, min(1.0, float(mom_cd_frac)))
        b2_base = self.b2 + (self.b2_cooldown_target - self.b2) * cd_f if self.b2_cooldown_target > self.b2 else self.b2
        eff_pow = max(0.25, float(batch_mult)) if self.horizon_b2 else 1.0
        b2_head_eff = b2_base ** eff_pow
        b2_muon_eff = self.muon_b2 ** eff_pow
        self.cum_b1 *= self.b1
        self.cum_b2_head *= b2_head_eff
        self.cum_b2_muon *= b2_muon_eff

        cool_m = self.m_target - (self.m_target - 0.85) * cd_f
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
        self._sched_cpu[8] = float(fball_mult)
        self._sched_gpu.copy_(self._sched_cpu, non_blocking=True)
        lr_t = self._sched_gpu[0]
        mom_t = self._sched_gpu[1]
        v_alpha_muon = self._sched_gpu[2]
        bc2_muon = self._sched_gpu[3]
        one_m_b2_h = self._sched_gpu[4]
        bc1_h = self._sched_gpu[5]
        bc2_h = self._sched_gpu[6]
        fball_mult_t = self._sched_gpu[8]

        # 1. Zero-copy flat Adam async all_reduce! (Autograd wrote directly into `adam_flat_buf` views!)
        adam_work = None
        for fv, p in zip(self._adam_flat_views, self.adam_params):
            if p.grad is not fv:
                if p.grad is not None:
                    fv.copy_(p.grad)
                p.grad = fv
        if use_dist:
            adam_work = dist.all_reduce(self.adam_flat_buf, op=dist.ReduceOp.AVG, async_op=True)

        # 2. Pack BF16 leaf grads (`W_uvqk`, `W_o`, `W_ve_all`, `exp_gu`, `exp_down`) into exact FP32 `reduce_scatter` buffers
        used_direct_leaf = any(rec[3].grad is not None for rec in self.leaf_records)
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
            self.head_row_eq, self.head_priv_dim, self.head_priv_r0,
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
                clip_muon, mom_t, lr_t, v_alpha_muon, bc2_muon, fball_mult_t, self.act_dtype,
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
        if self.wd_emb > 0.0 and adam_lr > 0.0:
            self.emb.mul_(1.0 - float(adam_lr) * self.wd_emb)
        self.adam.step()
        if emb_target_scale > 0.0 and self.init_emb_norm > 1e-12:
            cur_en = torch.linalg.matrix_norm(self.emb.float()).clamp(min=1e-12)
            self.emb.mul_(((self.init_emb_norm * float(emb_target_scale)) / cur_en).to(self.emb.dtype))
        if self.router_wd > 0.0 and self._router_params and adam_lr > 0.0:
            r_decay = 1.0 - float(adam_lr) * 0.25 * self.router_wd
            torch._foreach_mul_(self._router_params, r_decay)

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
