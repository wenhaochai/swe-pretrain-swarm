r"""8x ZeRO-1 Hopper SM90 Optimizer Engine for `mHC-CopyFormer` (`sr-09/exp01`):
  1. Exact 2-Bucket Canonical ZeRO-1 True-Axis PE-NorMuonH across 9 trunk matrices/layer (`w_u, w_v, w_q, w_k, w_o,
     gate_proj, up_proj, down_proj` + `w_ve`):
       - Bucket A `(D, I/EU) = (768, 2048)`: `12 x (w_u^T, w_o, gate^T, up^T, down) = 60` matrices (`8`/rank = `64` padded).
       - Bucket B `(1024, 768)`: `12 x (w_v, w_q, w_k, w_ve) = 48` matrices (`6`/rank, `0` padding!).
     Persistent BF16 forward leaf views `(w_uvqk_leaf, wo_leaf, w_gu_leaf, wd_leaf)` + `w_ve_all_leaf`.
  2. 8x ZeRO-1 Sharded `lm_head` Global-Frobenius `AdamH` overlapped with Muon `reduce_scatter` + flat Adam `all_reduce`.
  3. 3-Subgroup Adam (`base=1.0x` incl. `hc_*_fn/base`, `fast=3.0x` incl. `hc_*_scale`, `slow=0.25x`).
  4. Extrinsic Spherical Fréchet Polynomial LAWA (`Kaddour et al. 2022` / `Izmailov et al. 2018` / `Absil et al. 2008`):
     accumulates exact $j^\gamma$ tail weight average directly on ZeRO-1 FP32 shards via a single `_foreach_lerp_` in
     cooldown (`<0.02 ms`/step) and retracts Hyperball matrices back to their exact Frobenius sphere at final sync.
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


def _adamh_sharded_part1(W_sh, g_sh, mu_sh, nu_sh, clip_coef, b1: float, one_m_b2_t, bc1, bc2, eps: float):
    """Fused sharded AdamH part 1: updates local (mu, nu) with horizon-invariant `b2_t` and computes 3 FP64 scalars."""
    gf = g_sh.float() * clip_coef
    mu_sh.lerp_(gf, 1.0 - b1)
    nu_sh.lerp_(gf * gf, one_m_b2_t)
    u_sh = (mu_sh / bc1) / ((nu_sh / bc2).sqrt() + eps)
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
    """8x ZeRO-1 2-Bucket PE-NorMuonH + Sharded `lm_head` AdamH + 3-Subgroup Adam + Spherical Polynomial LAWA."""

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
        use_lawa: bool = True,
        lawa_gamma: float = 2.0,
        emb_wd: float = 0.03,
    ):
        self.model = model
        self.rank, self.world = rank, world
        self.m_target, self.b1, self.b2, self.eps, self.mgn = momentum, beta1, beta2, eps, max_grad_norm
        self.muon_b2 = float(muon_beta2)
        self.horizon_b2 = bool(horizon_b2)
        self.mom_warm_steps = int(mom_warm_steps)
        self.use_lawa = bool(use_lawa)
        self.lawa_gamma = float(lawa_gamma)
        self.emb_wd = float(emb_wd)
        dev = model.embed.weight.device
        self.dev = dev
        self.act_dtype = (
            torch.bfloat16
            if (dev.type == "cuda" or os.environ.get("NANOTB_CPU_BF16_TEST") == "1")
            else torch.float32
        )

        # Ordered 2D Muon parameters: per layer (w_u, w_v, w_q, w_k, w_o, gate_proj, up_proj, down_proj), then L x w_ve
        L = len(model.layers)
        self.muon_params = []
        for blk in model.layers:
            self.muon_params.extend([
                blk.w_u.weight, blk.w_v.weight, blk.w_q.weight, blk.w_k.weight, blk.w_o.weight,
                blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight,
            ])
        for blk in model.layers:
            self.muon_params.append(blk.w_ve.weight)

        self.is_transposed = [False] * len(self.muon_params)
        for l_idx in range(L):
            wu_idx = 8 * l_idx + 0
            wo_idx = 8 * l_idx + 4
            if tuple(self.muon_params[wu_idx].shape) == (
                self.muon_params[wo_idx].shape[1],
                self.muon_params[wo_idx].shape[0],
            ):
                self.is_transposed[wu_idx] = True
            wg_idx = 8 * l_idx + 5
            wu2_idx = 8 * l_idx + 6
            wd_idx = 8 * l_idx + 7
            if tuple(self.muon_params[wg_idx].shape) == (
                self.muon_params[wd_idx].shape[1],
                self.muon_params[wd_idx].shape[0],
            ):
                self.is_transposed[wg_idx] = True
                self.is_transposed[wu2_idx] = True

        self.groups = {}
        self.param_to_slot = {}
        for i, p in enumerate(self.muon_params):
            key = (p.shape[1], p.shape[0]) if self.is_transposed[i] else tuple(p.shape)
            pos = len(self.groups.setdefault(key, []))
            self.groups[key].append(i)
            self.param_to_slot[i] = (key, pos)

        for l_idx in range(L):
            kv, pv = self.param_to_slot[8 * l_idx + 1]
            kq, pq = self.param_to_slot[8 * l_idx + 2]
            kk, pk = self.param_to_slot[8 * l_idx + 3]
            assert kv == kq == kk and pq == pv + 1 and pk == pv + 2, "Expected contiguous (w_v, w_q, w_k)"

        self.n_ve = L
        if L > 0:
            kve0, pve0 = self.param_to_slot[8 * L]
            for j in range(L):
                kj, pj = self.param_to_slot[8 * L + j]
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

        # Persistent BF16 forward leaf tensors `(w_uvqk_leaf, wo_leaf, w_gu_leaf, wd_leaf)` + `w_ve_all_leaf`
        self.bf16_layer_views = [None] * L
        self.w_ve_all_leaf = None
        self.leaf_records = []
        self._g_dst_by_key = {key: [] for key in self.groups}
        self._uvqk_pack_dsts = []
        self._uvqk_pack_srcs = []
        self._build_persistent_leaf_views()

        # 8x ZeRO-1 Sharded `lm_head` Global-Frobenius AdamH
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

        pin_sched = (dev.type == "cuda")
        self._sched_cpu = torch.zeros(8, dtype=torch.float32, pin_memory=pin_sched)
        self._sched_gpu = torch.zeros(8, dtype=torch.float32, device=dev)

        # 3-Subgroup Adam (`base=1.0x`, `fast=3.0x`, `slow=0.25x`) + optional `FullRankSurfaceEmbedding` (`1.5x`)
        self.emb = model.embed.weight
        surf_tbl = getattr(model, "surf_table", None)
        surf_w_list = [surf_tbl.weight] if surf_tbl is not None else []
        fast_p, slow_p, base_1d = [], [], [model.emb_norm, model.norm]
        if getattr(model, "surf_scale", None) is not None:
            base_1d.append(model.surf_scale)
        for blk in model.layers:
            fast_p.extend([blk.x0_scale, blk.ve_gate, blk.hc_attn_scale, blk.hc_ffn_scale])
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
                blk.diag_beta, blk.q_norm, blk.k_norm,
                blk.input_layernorm, blk.post_gau_layernorm,
                blk.ffn_layernorm, blk.post_mlp_layernorm,
                blk.hc_attn_fn, blk.hc_ffn_fn, blk.hc_attn_base, blk.hc_ffn_base,
            ])
            if getattr(blk, "holo_scale_q", None) is not None:
                base_1d.extend([blk.holo_scale_q, blk.holo_scale_k])
            if blk.k_sink is not None:
                base_1d.append(blk.k_sink)
            if blk.w_ctw0 is not None:
                base_1d.extend([blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1])

        self.oned = fast_p + slow_p + base_1d
        self._adam_groups_spec = [
            {"params": [self.emb], "lr": 0.0, "lr_scale": 1.0, "weight_decay": self.emb_wd},
        ]
        if surf_w_list:
            self._adam_groups_spec.append(
                {"params": surf_w_list, "lr": 0.0, "lr_scale": 1.5, "weight_decay": self.emb_wd}
            )
        self._adam_groups_spec.extend([
            {"params": base_1d, "lr": 0.0, "lr_scale": 1.0, "weight_decay": 0.0},
            {"params": fast_p, "lr": 0.0, "lr_scale": 3.0, "weight_decay": 0.0},
            {"params": slow_p, "lr": 0.0, "lr_scale": 0.25, "weight_decay": 0.0},
        ])
        emb_all = [self.emb] + surf_w_list
        self.adam_params = emb_all + self.oned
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
        emb_n = sum(p.numel() for p in emb_all)
        self._adam_clip_slices = [self.adam_flat_buf[:emb_n], self.adam_flat_buf[emb_n:]]

        all_tracked = self.muon_params + [self.head] + self.adam_params
        n_all = sum(p.numel() for p in model.parameters())
        assert len({id(p) for p in all_tracked}) == len(list(model.parameters())), (
            "Duplicate or missing parameter in ShardedSplitMuonH!"
        )
        assert sum(p.numel() for p in all_tracked) == n_all, (
            "Parameter accounting mismatch in ShardedSplitMuonH!"
        )

        # Sharded FP32 Polynomial LAWA buffers (`<35 MB`/GPU on 8xH100)
        self.lawa_k = 0
        self.lawa_w_sum = 0.0
        if self.use_lawa:
            self.lawa_P_sh = {key: t.clone() for key, t in self.P_sh.items()}
            self.lawa_head_sh = self.head_sh.clone()
            self.lawa_adam = [p.detach().float().clone() for p in self.adam_params]
            self._lawa_ema_list = (
                [self.lawa_P_sh[key] for key in self.groups]
                + [self.lawa_head_sh]
                + self.lawa_adam
            )
            self._lawa_cur_list = (
                [self.P_sh[key] for key in self.groups]
                + [self.head_sh]
                + [p.data for p in self.adam_params]
            )
        else:
            self.lawa_P_sh = None
            self.lawa_head_sh = None
            self.lawa_adam = None
            self._lawa_ema_list = []
            self._lawa_cur_list = []

        self._init_adam()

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
            wu_idx = 8 * l_idx + 0
            ku, pu = self.param_to_slot[wu_idx]
            kv, pv = self.param_to_slot[8 * l_idx + 1]
            ko, po = self.param_to_slot[8 * l_idx + 4]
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

            wg_idx = 8 * l_idx + 5
            wu2_idx = 8 * l_idx + 6
            wd_idx = 8 * l_idx + 7
            kg, pg = self.param_to_slot[wg_idx]
            ku2, pu2 = self.param_to_slot[wu2_idx]
            kd, pd = self.param_to_slot[wd_idx]
            is_g_tr = self.is_transposed[wg_idx]
            is_u2_tr = self.is_transposed[wu2_idx]
            d_g_out = kg[1] if is_g_tr else kg[0]
            d_g_in = kg[0] if is_g_tr else kg[1]

            w_gu_leaf = torch.empty(
                (2 * d_g_out, d_g_in), dtype=self.act_dtype, device=self.dev, requires_grad=True
            )
            w_g_src = self.w_act_tot[kg][pg].t() if is_g_tr else self.w_act_tot[kg][pg]
            w_u2_src = self.w_act_tot[ku2][pu2].t() if is_u2_tr else self.w_act_tot[ku2][pu2]
            self._uvqk_pack_dsts.append(w_gu_leaf.data[:d_g_out])
            self._uvqk_pack_srcs.append(w_g_src)
            self._uvqk_pack_dsts.append(w_gu_leaf.data[d_g_out:])
            self._uvqk_pack_srcs.append(w_u2_src)

            wd_leaf = self.w_act_tot[kd][pd].detach().requires_grad_(True)

            self.leaf_records.append((ku, pu, 1, w_uvqk_leaf))
            self.leaf_records.append((ko, po, 1, wo_leaf))
            self.leaf_records.append((kg, pg, 1, w_gu_leaf))
            self.leaf_records.append((kd, pd, 1, wd_leaf))

            self._g_dst_by_key[ku].append((self.g_tot_buf[ku][pu], w_uvqk_leaf, 0, d_u_out, is_u_tr))
            self._g_dst_by_key[kv].append(
                (self.g_tot_buf[kv][pv:pv + 3].view(3 * d_kv_out, d_kv_in), w_uvqk_leaf, d_u_out, d_u_out + 3 * d_kv_out, False)
            )
            self._g_dst_by_key[ko].append((self.g_tot_buf[ko][po], wo_leaf, None, None, False))
            self._g_dst_by_key[kg].append((self.g_tot_buf[kg][pg], w_gu_leaf, 0, d_g_out, is_g_tr))
            self._g_dst_by_key[ku2].append((self.g_tot_buf[ku2][pu2], w_gu_leaf, d_g_out, 2 * d_g_out, is_u2_tr))
            self._g_dst_by_key[kd].append((self.g_tot_buf[kd][pd], wd_leaf, None, None, False))
            self.bf16_layer_views[l_idx] = (w_uvqk_leaf, wo_leaf, w_gu_leaf, wd_leaf)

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
        self.lawa_k = 0
        self.lawa_w_sum = 0.0
        self._init_adam()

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
    def reset_lawa(self):
        self.lawa_k = 0
        self.lawa_w_sum = 0.0

    @torch.no_grad()
    def _update_lawa(self):
        if not self.use_lawa:
            return
        self.lawa_k += 1
        w_cur = float(self.lawa_k) ** self.lawa_gamma
        self.lawa_w_sum += w_cur
        alpha = w_cur / self.lawa_w_sum
        torch._foreach_lerp_(self._lawa_ema_list, self._lawa_cur_list, alpha)

    @torch.no_grad()
    def export_lawa_state_dict(self, save_dtype: torch.dtype = torch.bfloat16) -> dict:
        """Exports an Extrinsic Spherical Fréchet LAWA snapshot state_dict WITHOUT mutating live training shards."""
        use_dist = dist.is_initialized() and self.world > 1
        apply_lawa = bool(self.use_lawa and self.lawa_k > 0)
        ptr_to_name = {p.data_ptr(): name for name, p in self.model.named_parameters()}
        sd = {}

        for key, idx in self.groups.items():
            cnt = len(idx)
            if apply_lawa:
                pn = torch.linalg.matrix_norm(self.P_sh[key], keepdim=True)
                en = torch.linalg.matrix_norm(self.lawa_P_sh[key], keepdim=True).clamp(min=1e-12)
                sh_src = (self.lawa_P_sh[key] * (pn / en)).contiguous()
            else:
                sh_src = self.P_sh[key]
            if use_dist:
                tot = len(self.padded_idx[key])
                d_out, d_in = key
                full_fp32 = torch.empty((tot, d_out, d_in), dtype=torch.float32, device=self.dev)
                dist.all_gather_into_tensor(full_fp32, sh_src)
                src = full_fp32[:cnt]
            else:
                src = sh_src[:cnt]
            for pos_in_grp, orig_i in enumerate(idx):
                p_obj = self.muon_params[orig_i]
                mat = src[pos_in_grp].t() if self.is_transposed[orig_i] else src[pos_in_grp]
                sd[ptr_to_name[p_obj.data_ptr()]] = mat.detach().to(dtype=save_dtype, device="cpu").clone()

        V, D = self.head_vocab, self.head.shape[1]
        if use_dist:
            full_head = torch.empty((self.head_vocab_pad, D), dtype=torch.float32, device=self.dev)
            dist.all_gather_into_tensor(full_head, self.head_sh)
            ref_head = full_head[:V]
            if apply_lawa:
                full_lawa_h = torch.empty((self.head_vocab_pad, D), dtype=torch.float32, device=self.dev)
                dist.all_gather_into_tensor(full_lawa_h, self.lawa_head_sh)
                lh = full_lawa_h[:V]
                pn_h = torch.linalg.matrix_norm(ref_head)
                en_h = torch.linalg.matrix_norm(lh).clamp(min=1e-12)
                head_out = lh * (pn_h / en_h)
            else:
                head_out = ref_head
        else:
            ref_head = self.head_sh[:V]
            if apply_lawa:
                lh = self.lawa_head_sh[:V]
                pn_h = torch.linalg.matrix_norm(ref_head)
                en_h = torch.linalg.matrix_norm(lh).clamp(min=1e-12)
                head_out = lh * (pn_h / en_h)
            else:
                head_out = ref_head
        sd[ptr_to_name[self.head.data_ptr()]] = head_out.detach().to(dtype=save_dtype, device="cpu").clone()

        for p, lp in zip(self.adam_params, self.lawa_adam if apply_lawa else [q.data for q in self.adam_params]):
            nm = ptr_to_name[p.data_ptr()]
            out_dt = save_dtype if p.ndim == 2 else torch.float32
            sd[nm] = lp.detach().to(dtype=out_dt, device="cpu").clone()
        for nm, buf in self.model.named_buffers():
            if not nm.startswith("surf_"):
                sd[nm] = buf.detach().cpu().clone()
        if "surf_table.weight" in sd and getattr(self.model, "surf_idx", None) is not None:
            if getattr(self.model, "_surf_folded", False):
                del sd["surf_table.weight"]
                sd.pop("surf_scale", None)
            else:
                idx_cpu = self.model.surf_idx.detach().to(device="cpu", dtype=torch.long)
                s_mean = torch.nn.functional.embedding_bag(idx_cpu, sd["surf_table.weight"].float(), mode="mean")
                s_sc = sd["surf_scale"].float().unsqueeze(0)
                folded = (sd["embed.weight"].float() + s_sc * s_mean).to(dtype=save_dtype)
                sd["embed.weight"] = folded.contiguous()
                del sd["surf_table.weight"]
                del sd["surf_scale"]
        sd.pop("surf_idx", None)
        return sd

    @torch.no_grad()
    def sync_fp32_to_model(
        self, use_lawa: bool = True, fold_surface: bool = False, lawa_blend: float = 1.0, raw_adam_ref=None
    ):
        """Gathers sharded FP32 master (or Extrinsic Spherical Fréchet LAWA chord-blended) weights into `model`."""
        use_dist = dist.is_initialized() and self.world > 1
        blend = float(lawa_blend) if (use_lawa and self.use_lawa and self.lawa_k > 0) else 0.0
        apply_lawa = blend > 0.0

        for key, idx in self.groups.items():
            cnt = len(idx)
            if apply_lawa:
                pn = torch.linalg.matrix_norm(self.P_sh[key], keepdim=True)
                src_sh = self.lawa_P_sh[key] if blend >= 0.999999 else torch.lerp(self.P_sh[key], self.lawa_P_sh[key], blend)
                en = torch.linalg.matrix_norm(src_sh, keepdim=True).clamp(min=1e-12)
                sh_src = (src_sh * (pn / en)).contiguous()
            else:
                sh_src = self.P_sh[key]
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
        if use_dist:
            full_head = torch.empty((self.head_vocab_pad, D), dtype=torch.float32, device=self.dev)
            dist.all_gather_into_tensor(full_head, self.head_sh)
            ref_head = full_head[:V]
            if apply_lawa:
                full_lawa_h = torch.empty((self.head_vocab_pad, D), dtype=torch.float32, device=self.dev)
                dist.all_gather_into_tensor(full_lawa_h, self.lawa_head_sh)
                lh = full_lawa_h[:V]
                src_h = lh if blend >= 0.999999 else torch.lerp(ref_head, lh, blend)
                pn_h = torch.linalg.matrix_norm(ref_head)
                en_h = torch.linalg.matrix_norm(src_h).clamp(min=1e-12)
                self.head.copy_(src_h * (pn_h / en_h))
            else:
                self.head.copy_(ref_head)
            nu_row_sh = self.h_nu_sh.mean(dim=-1).contiguous()
            full_nu = torch.empty((self.head_vocab_pad,), dtype=torch.float32, device=self.dev)
            dist.all_gather_into_tensor(full_nu, nu_row_sh)
            row_nu = full_nu[:V].clone()
        else:
            ref_head = self.head_sh[:V]
            if apply_lawa:
                lh = self.lawa_head_sh[:V]
                src_h = lh if blend >= 0.999999 else torch.lerp(ref_head, lh, blend)
                pn_h = torch.linalg.matrix_norm(ref_head)
                en_h = torch.linalg.matrix_norm(src_h).clamp(min=1e-12)
                self.head.copy_(src_h * (pn_h / en_h))
            else:
                self.head.copy_(ref_head)
            row_nu = self.h_nu_sh[:V].mean(dim=-1).clone()

        if apply_lawa:
            if blend >= 0.999999 or raw_adam_ref is None:
                for p, lp in zip(self.adam_params, self.lawa_adam):
                    p.copy_(lp.to(p.dtype))
            else:
                for p, ra, lp in zip(self.adam_params, raw_adam_ref, self.lawa_adam):
                    p.copy_(torch.lerp(ra, lp, blend).to(p.dtype))
        elif raw_adam_ref is not None:
            for p, ra in zip(self.adam_params, raw_adam_ref):
                p.copy_(ra.to(p.dtype))
        if fold_surface and hasattr(self.model, "fold_surface_into_embed_"):
            self.model.fold_surface_into_embed_()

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
        lawa_active: bool = False,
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

        # 1. Zero-copy flat Adam async all_reduce
        adam_work = None
        for fv, p in zip(self._adam_flat_views, self.adam_params):
            if p.grad is not fv:
                if p.grad is not None:
                    fv.copy_(p.grad)
                p.grad = fv
        if use_dist:
            adam_work = dist.all_reduce(self.adam_flat_buf, op=dist.ReduceOp.AVG, async_op=True)

        # 2. Pack BF16 leaf grads into exact FP32 `reduce_scatter` buffers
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

        # 3. Launch exact-FP32 Muon `reduce_scatter_tensor` calls FIRST (async!)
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

        # 4. Run 8x-sharded L2-resident `lm_head` AdamH FIRST while Muon RS + Adam AR fly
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

        # 6. Finish `lm_head` AdamH Part 2 + launch async BF16 `all_gather_into_tensor`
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

        # 7. Compiled PolarExpress True-Axis NorMuonH kernels + async BF16 `all_gather`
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

        # 8. Zero-copy 2-slice `(emb, oned)` clip + fused 3-group Adam overlapped with `ag_works`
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

        # 9. Polynomial LAWA shard update (1 fused `_foreach_lerp_`, overlapped before `ag_works.wait()`)
        if lawa_active:
            self._update_lawa()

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
