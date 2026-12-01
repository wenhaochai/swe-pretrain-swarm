"""Zero-Padding 8x ZeRO-1 True-Axis PE-NorMuonH + Sharded lm_head AdamH + Fused 3-Subgroup Adam for CopyFormer.

2-Bucket Zero-Padding MuonH layout (for L divisible by 8, e.g. L=16 on 8xH100):
  - Bucket 1 `[D, D]` (`v_dim=-1`): `L * (W_v, W_q, W_k, W_o)` + `L * W_ve` = `5*L` matrices (10/rank at L=16, 0 padding!)
  - Bucket 2 `[D, I]` (`v_dim=-2`): `L * (W_up^T, W_down)` = `2*L` matrices (4/rank at L=16, 0 padding!)
Zero-copy direct BF16 leaf views point directly into `w_act_tot`, so `all_gather_into_tensor` refreshes
every model weight in-place with ZERO extra copy kernels!
"""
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
    gf = g_sh.float() * clip_coef
    mu_sh.lerp_(gf, 1.0 - b1)
    nu_sh.lerp_(gf * gf, one_m_b2_t)
    u_sh = (mu_sh / bc1) / ((nu_sh / bc2).sqrt() + eps)
    wf = W_sh.double()
    uf = u_sh.double()
    scalars = torch.stack((uf.square().sum(), (wf * uf).sum(), wf.square().sum()))
    return u_sh, scalars


def _adamh_sharded_part2(W_sh, u_sh, scalars_tot, lr, act_dtype: torch.dtype):
    u_sq, wu_dot, w_sq = scalars_tot[0], scalars_tot[1], scalars_tot[2]
    pn = w_sq.clamp(min=1e-24).sqrt()
    un = u_sq.clamp(min=1e-20).sqrt()
    alpha = lr.double() * pn / un
    new_sq = (w_sq - 2.0 * alpha * wu_dot + alpha * alpha * u_sq).clamp(min=1e-24)
    scale = (pn / new_sq.sqrt()).float()
    newW = (W_sh - alpha.float() * u_sh) * scale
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


class ShardedSplitMuonH:
    """Zero-Padding 8x ZeRO-1 PE-NorMuonH + Sharded lm_head AdamH + Fused 3-Subgroup Adam for CopyFormer."""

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
    ):
        self.model = model
        self.rank, self.world = int(rank), int(world)
        self.m_target, self.b1, self.b2, self.eps, self.mgn = momentum, beta1, beta2, eps, max_grad_norm
        self.muon_b2 = float(muon_beta2)
        self.horizon_b2 = bool(horizon_b2)
        self.mom_warm_steps = int(mom_warm_steps)
        self.emb_wd = float(emb_wd)
        dev = model.embed.weight.device
        self.dev = dev
        self.act_dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
        self.use_direct_leaf = dev.type == "cuda"

        L = len(model.layers)
        self.L = L
        self.has_gate = (L > 0) and (getattr(model.layers[0], "w_gate", None) is not None)
        self.di_per_layer = 3 if self.has_gate else 2
        # Ordered 2D Muon parameters:
        #   Per layer (0..L-1): w_v, w_q, w_k, w_o, [w_gate^T if swiglu], w_up^T, w_down
        #   Then all L w_ve([D, D]) contiguously!
        self.muon_params = []
        self.is_transposed = []
        for blk in model.layers:
            if self.has_gate:
                self.muon_params.extend([
                    blk.w_v.weight, blk.w_q.weight, blk.w_k.weight, blk.w_o.weight,
                    blk.w_gate.weight, blk.w_up.weight, blk.w_down.weight,
                ])
                self.is_transposed.extend([False, False, False, False, True, True, False])
            else:
                self.muon_params.extend([
                    blk.w_v.weight, blk.w_q.weight, blk.w_k.weight, blk.w_o.weight,
                    blk.w_up.weight, blk.w_down.weight,
                ])
                self.is_transposed.extend([False, False, False, False, True, False])
        for blk in model.layers:
            self.muon_params.append(blk.w_ve.weight)
            self.is_transposed.append(False)

        muon_set = {id(p) for p in self.muon_params}

        self.groups = {}
        self.param_to_slot = {}
        for i, p in enumerate(self.muon_params):
            key = (p.shape[1], p.shape[0]) if self.is_transposed[i] else tuple(p.shape)
            pos = len(self.groups.setdefault(key, []))
            self.groups[key].append(i)
            self.param_to_slot[i] = (key, pos)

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
            n = len(idx)
            per_rank = (n + self.world - 1) // self.world
            n_pad = per_rank * self.world
            p_idx = list(idx) + [-1] * (n_pad - n)
            self.padded_idx[key] = p_idx
            self.has_padding[key] = n_pad > n

            my_s = self.rank * per_rank
            my_e = my_s + per_rank
            my_mats = []
            my_valid = []
            for slot in range(my_s, my_e):
                oi = p_idx[slot]
                if oi >= 0:
                    my_mats.append(_canon(oi).detach().float().clone())
                    my_valid.append(True)
                else:
                    my_mats.append(torch.eye(key[0], key[1], dtype=torch.float32, device=dev))
                    my_valid.append(False)
            P_sh = torch.stack(my_mats, dim=0).contiguous()
            self.P_sh[key] = P_sh
            self.buf_sh[key] = torch.zeros_like(P_sh)
            v_shape = (per_rank, key[0], 1) if key[0] >= key[1] else (per_rank, 1, key[1])
            self.v_bufs[key] = torch.zeros(v_shape, dtype=torch.float32, device=dev)
            self.valid_mask_sh[key] = torch.tensor(my_valid, dtype=torch.bool, device=dev)

            w_tot = torch.empty((n_pad, key[0], key[1]), dtype=self.act_dtype, device=dev)
            for slot, oi in enumerate(p_idx):
                if oi >= 0:
                    w_tot[slot].copy_(_canon(oi).detach().to(self.act_dtype))
                else:
                    w_tot[slot].zero_()
            self.w_act_tot[key] = w_tot
            self.g_tot_buf[key] = torch.zeros((n_pad, key[0], key[1]), dtype=torch.float32, device=dev)
            self.g_sh_buf[key] = torch.zeros((per_rank, key[0], key[1]), dtype=torch.float32, device=dev)

        # Zero-copy direct BF16 leaf views directly aliasing `w_act_tot` storage!
        self.direct_ve_all = None
        self.direct_vqk = []
        self.direct_o = []
        self.direct_gate_t = []
        self.direct_up_t = []
        self.direct_down = []
        if self.use_direct_leaf and L > 0:
            D = int(model.c["hidden"])
            I = int(model.c["inter"])
            dd = self.w_act_tot[(D, D)]
            di = self.w_act_tot[(D, I)]
            self.direct_ve_all = dd[4 * L : 5 * L].view(L * D, D).detach().requires_grad_(True)
            for l in range(L):
                self.direct_vqk.append(dd[4 * l : 4 * l + 3].view(3 * D, D).detach().requires_grad_(True))
                self.direct_o.append(dd[4 * l + 3].detach().requires_grad_(True))
                if self.has_gate:
                    self.direct_gate_t.append(di[3 * l].detach().requires_grad_(True))
                    self.direct_up_t.append(di[3 * l + 1].detach().requires_grad_(True))
                    self.direct_down.append(di[3 * l + 2].detach().requires_grad_(True))
                else:
                    self.direct_up_t.append(di[2 * l].detach().requires_grad_(True))
                    self.direct_down.append(di[2 * l + 1].detach().requires_grad_(True))
            model.attach_direct_bf16_views(
                self.direct_ve_all, self.direct_vqk, self.direct_o, self.direct_up_t, self.direct_down,
                gate_list=(self.direct_gate_t if self.has_gate else None),
            )

        # Sharded lm_head Global-Frobenius AdamH
        self.lm_head_p = model.lm_head.weight
        V, D = self.lm_head_p.shape
        self.head_v = V
        self.head_per_rank = (V + self.world - 1) // self.world
        self.head_v_pad = self.head_per_rank * self.world
        h0 = self.rank * self.head_per_rank
        h1 = min(V, h0 + self.head_per_rank)
        self.W_head_sh = torch.zeros((self.head_per_rank, D), dtype=torch.float32, device=dev)
        if h1 > h0:
            self.W_head_sh[: h1 - h0].copy_(self.lm_head_p.detach()[h0:h1].float())
        self.h_mu_sh = torch.zeros_like(self.W_head_sh)
        self.h_nu_sh = torch.zeros_like(self.W_head_sh)
        self.g_head_sh = torch.zeros_like(self.W_head_sh)
        self.W_head_act_pad = torch.zeros((self.head_v_pad, D), dtype=self.act_dtype, device=dev)
        self.W_head_act_pad[:V].copy_(self.lm_head_p.detach().to(self.act_dtype))
        self.W_head_act = self.W_head_act_pad[:V]
        self.head_act = self.W_head_act

        # Single 32-byte non-blocking H2D schedule buffer:
        # [lr_muon, mom, v_alpha_muon, bc2_muon, one_m_b2_head, bc1_h, bc2_h, lr_head]
        pin_sched = dev.type == "cuda"
        self._sched_cpu = torch.zeros(8, dtype=torch.float32, pin_memory=pin_sched)
        self._sched_gpu = torch.zeros(8, dtype=torch.float32, device=dev)

        # Exact 3-Subgroup Fused Adam (`base=1.0x`, `fast=3.0x`, `slow=0.25x`) matching 0e708f9825de
        self.emb = model.embed.weight
        fast_names = (
            "x0_scale", "ve_gate", "ss_gain", "rec_lin", "rec_log",
            "holo_logit", "atom_q", "atom_k", "s_iso", "w_agate",
        )
        slow_names = ("r_scale", "resid_scale", "skip_scale")
        skip_ids = muon_set | {id(self.lm_head_p), id(self.emb)}

        fast_p, slow_p, base_1d = [], [], []
        for name, p in model.named_parameters():
            if id(p) in skip_ids or not p.requires_grad:
                continue
            if any(k in name for k in fast_names):
                fast_p.append(p)
            elif any(k in name for k in slow_names):
                slow_p.append(p)
            else:
                base_1d.append(p)

        self.oned = fast_p + slow_p + base_1d
        self._adam_groups_spec = [
            {"params": [self.emb], "lr": 0.0, "lr_scale": 1.0, "weight_decay": self.emb_wd},
            {"params": base_1d, "lr": 0.0, "lr_scale": 1.0, "weight_decay": 0.0},
            {"params": fast_p, "lr": 0.0, "lr_scale": 3.0, "weight_decay": 0.0},
            {"params": slow_p, "lr": 0.0, "lr_scale": 0.25, "weight_decay": 0.0},
        ]
        # Contiguous flat buffer ordered as [emb, oned...] for zero-copy 2-slice clipping
        self.adam_params = [self.emb] + self.oned
        self.emb_n_elems = self.emb.numel()
        self.adam_flat_numel = sum(p.numel() for p in self.adam_params)
        self.adam_flat_buf = torch.zeros(self.adam_flat_numel, dtype=torch.float32, device=dev)
        self._adam_flat_views = []
        off = 0
        for p in self.adam_params:
            n_el = p.numel()
            fv = self.adam_flat_buf[off : off + n_el].view_as(p)
            self._adam_flat_views.append(fv)
            p.grad = fv
            off += n_el

        n_all = sum(p.numel() for p in model.parameters() if p.requires_grad)
        n_acc = sum(p.numel() for p in self.muon_params + [self.lm_head_p] + self.adam_params)
        assert n_acc == n_all, f"Parameter accounting mismatch: {n_acc} vs {n_all}"
        self._init_adam()

        self.step_count = 0
        self.cum_b2_head = 1.0
        self.cum_b2_muon = 1.0
        self.swa_n = 0
        self.swa_P_sh = None
        self.swa_W_head_sh = None
        self.swa_adam = None

    def _init_adam(self):
        opt_cls = torch.optim.AdamW if self.emb_wd > 0.0 else torch.optim.Adam
        self.adam = opt_cls(
            [dict(g) for g in self._adam_groups_spec],
            betas=(self.b1, self.b2),
            eps=1e-8,
            weight_decay=0.0,
            fused=torch.cuda.is_available(),
        )

    @torch.no_grad()
    def warmup_compiled_helpers(self):
        one = torch.ones((), dtype=torch.float32, device=self.dev)
        zero = torch.zeros((), dtype=torch.float32, device=self.dev)
        mom = torch.tensor(0.90, dtype=torch.float32, device=self.dev)
        va = torch.tensor(0.05, dtype=torch.float32, device=self.dev)
        omb2 = torch.tensor(1.0 - self.b2, dtype=torch.float32, device=self.dev)
        for key in self.groups:
            fn = _muon_shard_c_row if key[0] >= key[1] else _muon_shard_c_col
            _ = fn(
                self.P_sh[key].clone(),
                torch.zeros_like(self.g_sh_buf[key]),
                torch.zeros_like(self.buf_sh[key]),
                torch.zeros_like(self.v_bufs[key]),
                one, mom, zero, va, one, self.act_dtype,
            )
        u_tmp, sc_tmp = _adamh_sh1_c(
            self.W_head_sh.clone(),
            torch.zeros_like(self.g_head_sh),
            torch.zeros_like(self.h_mu_sh),
            torch.zeros_like(self.h_nu_sh),
            one, self.b1, omb2, one, one, self.eps,
        )
        _ = _adamh_sh2_c(self.W_head_sh.clone(), u_tmp, sc_tmp, zero, self.act_dtype)

    @torch.no_grad()
    def zero_grad(self):
        self.adam_flat_buf.zero_()
        for fv, p in zip(self._adam_flat_views, self.adam_params):
            if p.grad is not fv:
                p.grad = fv
        self.g_head_sh.zero_()
        if self.use_direct_leaf and self.L > 0:
            self.direct_ve_all.grad = None
            for l in range(self.L):
                self.direct_vqk[l].grad = None
                self.direct_o[l].grad = None
                if self.has_gate:
                    self.direct_gate_t[l].grad = None
                self.direct_up_t[l].grad = None
                self.direct_down[l].grad = None
        else:
            for p in self.muon_params:
                p.grad = None
        if self.lm_head_p.grad is not None:
            self.lm_head_p.grad = None

    zero_grads = zero_grad

    @torch.no_grad()
    def reset_from_model(self):
        def _canon(orig_i):
            p = self.muon_params[orig_i]
            return p.t() if self.is_transposed[orig_i] else p

        for key, p_idx in self.padded_idx.items():
            per_rank = len(p_idx) // self.world
            my_s = self.rank * per_rank
            for local_i, slot in enumerate(range(my_s, my_s + per_rank)):
                oi = p_idx[slot]
                if oi >= 0:
                    self.P_sh[key][local_i].copy_(_canon(oi).detach().float())
                else:
                    self.P_sh[key][local_i].copy_(torch.eye(key[0], key[1], dtype=torch.float32, device=self.dev))
            self.buf_sh[key].zero_()
            self.v_bufs[key].zero_()
            wt = self.w_act_tot[key]
            for slot, oi in enumerate(p_idx):
                if oi >= 0:
                    wt[slot].copy_(_canon(oi).detach().to(self.act_dtype))
                else:
                    wt[slot].zero_()

        h0 = self.rank * self.head_per_rank
        h1 = min(self.head_v, h0 + self.head_per_rank)
        self.W_head_sh.zero_()
        if h1 > h0:
            self.W_head_sh[: h1 - h0].copy_(self.lm_head_p.detach()[h0:h1].float())
        self.h_mu_sh.zero_()
        self.h_nu_sh.zero_()
        self.g_head_sh.zero_()
        self.W_head_act_pad.zero_()
        self.W_head_act_pad[: self.head_v].copy_(self.lm_head_p.detach().to(self.act_dtype))

        self.adam_flat_buf.zero_()
        self._init_adam()
        self.step_count = 0
        self.cum_b2_head = 1.0
        self.cum_b2_muon = 1.0
        self.swa_n = 0
        self.swa_P_sh = None
        self.swa_W_head_sh = None
        self.swa_adam = None

    @torch.no_grad()
    def swa_accum(self):
        if self.swa_n == 0:
            self.swa_P_sh = {k: v.clone() for k, v in self.P_sh.items()}
            self.swa_W_head_sh = self.W_head_sh.clone()
            self.swa_adam = [p.detach().float().clone() for p in self.adam_params]
            self.swa_n = 1
        else:
            self.swa_n += 1
            alpha = 1.0 / float(self.swa_n)
            for k, v in self.P_sh.items():
                self.swa_P_sh[k].lerp_(v, alpha)
            self.swa_W_head_sh.lerp_(self.W_head_sh, alpha)
            for acc, p in zip(self.swa_adam, self.adam_params):
                acc.lerp_(p.detach().float(), alpha)

    @torch.no_grad()
    def swa_apply(self):
        if self.swa_n <= 0 or self.swa_P_sh is None:
            return
        for k, v in self.swa_P_sh.items():
            self.P_sh[k].copy_(v)
        self.W_head_sh.copy_(self.swa_W_head_sh)
        for acc, p in zip(self.swa_adam, self.adam_params):
            p.data.copy_(acc.to(p.dtype))

    @torch.no_grad()
    def _pack_muon_grads(self):
        D = int(self.model.c["hidden"])
        I = int(self.model.c["inter"])
        if self.use_direct_leaf and self.L > 0:
            g_dd = self.g_tot_buf[(D, D)]
            g_di = self.g_tot_buf[(D, I)]
            g_dd.zero_()
            g_di.zero_()
            if self.direct_ve_all.grad is not None:
                g_dd[4 * self.L : 5 * self.L].copy_(self.direct_ve_all.grad.view(self.L, D, D).float())
            for l in range(self.L):
                if self.direct_vqk[l].grad is not None:
                    g_dd[4 * l : 4 * l + 3].copy_(self.direct_vqk[l].grad.view(3, D, D).float())
                if self.direct_o[l].grad is not None:
                    g_dd[4 * l + 3].copy_(self.direct_o[l].grad.float())
                if self.has_gate:
                    if self.direct_gate_t[l].grad is not None:
                        g_di[3 * l].copy_(self.direct_gate_t[l].grad.float())
                    if self.direct_up_t[l].grad is not None:
                        g_di[3 * l + 1].copy_(self.direct_up_t[l].grad.float())
                    if self.direct_down[l].grad is not None:
                        g_di[3 * l + 2].copy_(self.direct_down[l].grad.float())
                else:
                    if self.direct_up_t[l].grad is not None:
                        g_di[2 * l].copy_(self.direct_up_t[l].grad.float())
                    if self.direct_down[l].grad is not None:
                        g_di[2 * l + 1].copy_(self.direct_down[l].grad.float())
        else:
            for key, p_idx in self.padded_idx.items():
                gt = self.g_tot_buf[key]
                gt.zero_()
                for slot, oi in enumerate(p_idx):
                    if oi >= 0:
                        p = self.muon_params[oi]
                        if p.grad is not None:
                            g = p.grad.t() if self.is_transposed[oi] else p.grad
                            gt[slot].copy_(g.float())

    @torch.no_grad()
    def step(
        self,
        lr_muon: float,
        lr_adam: float,
        g_head_pad=None,
        head_works=None,
        mom_cd_frac: float = 0.0,
        batch_mult: float = 1.0,
    ):
        self.step_count += 1
        t = self.step_count
        use_ddp = self.world > 1 and dist.is_initialized()

        # Re-check zero-copy views in case any Adam param had grad reassigned
        for fv, p in zip(self._adam_flat_views, self.adam_params):
            if p.grad is not fv:
                if p.grad is not None:
                    fv.copy_(p.grad)
                p.grad = fv

        # 1. Start async Muon reduce_scatter + Adam all_reduce immediately
        self._pack_muon_grads()
        muon_works = {}
        for key in self.groups:
            if use_ddp:
                muon_works[key] = dist.reduce_scatter_tensor(
                    self.g_sh_buf[key], self.g_tot_buf[key], op=dist.ReduceOp.AVG, async_op=True,
                )
            else:
                self.g_sh_buf[key].copy_(self.g_tot_buf[key])

        adam_work = (
            dist.all_reduce(self.adam_flat_buf, op=dist.ReduceOp.AVG, async_op=True)
            if use_ddp
            else None
        )

        # 2. Prepare 32-byte non-blocking schedule scalars on GPU
        bm = max(0.25, float(batch_mult)) if self.horizon_b2 else 1.0
        b2_head = self.b2 ** bm
        b2_muon = self.muon_b2 ** bm
        self.cum_b2_head *= b2_head
        self.cum_b2_muon *= b2_muon
        bc1_t = 1.0 - (self.b1 ** t)
        bc2_head = max(1e-8, 1.0 - self.cum_b2_head)
        bc2_muon = max(1e-8, 1.0 - self.cum_b2_muon)

        mom_frac = min(1.0, t / max(1, self.mom_warm_steps))
        mom = 0.85 + (self.m_target - 0.85) * mom_frac
        if mom_cd_frac > 0.0:
            mom = mom - (mom - 0.85) * float(mom_cd_frac)

        self._sched_cpu[0] = float(lr_muon)
        self._sched_cpu[1] = float(mom)
        self._sched_cpu[2] = float(1.0 - b2_muon)
        self._sched_cpu[3] = float(bc2_muon)
        self._sched_cpu[4] = float(1.0 - b2_head)
        self._sched_cpu[5] = float(bc1_t)
        self._sched_cpu[6] = float(bc2_head)
        self._sched_cpu[7] = float(lr_adam)
        self._sched_gpu.copy_(self._sched_cpu, non_blocking=True)
        s = self._sched_gpu

        # 3. Wait pre-launched lm_head reduce_scatter & step Sharded AdamH FIRST
        if head_works:
            for w in head_works:
                w.wait()
            if use_ddp and dist.get_backend() == "gloo" and g_head_pad is not None:
                h0 = self.rank * self.head_per_rank
                h1 = h0 + self.head_per_rank
                self.g_head_sh.copy_(g_head_pad[h0:h1])
        elif self.lm_head_p.grad is not None:
            h0 = self.rank * self.head_per_rank
            h1 = min(self.head_v, h0 + self.head_per_rank)
            self.g_head_sh.zero_()
            if h1 > h0:
                self.g_head_sh[: h1 - h0].copy_(self.lm_head_p.grad[h0:h1].float())
            if use_ddp:
                dist.all_reduce(self.g_head_sh, op=dist.ReduceOp.AVG)

        h_sq_local = self.g_head_sh.square().sum().unsqueeze(0)
        if use_ddp:
            dist.all_reduce(h_sq_local, op=dist.ReduceOp.SUM)
        h_norm = h_sq_local.sqrt().squeeze(0)
        h_clip = self.mgn / h_norm.clamp(min=self.mgn)

        u_sh, scalars = _adamh_sh1_c(
            self.W_head_sh, self.g_head_sh, self.h_mu_sh, self.h_nu_sh,
            h_clip, self.b1, s[4], s[5], s[6], self.eps,
        )
        if use_ddp:
            dist.all_reduce(scalars, op=dist.ReduceOp.SUM)
        w_head_sh_act = _adamh_sh2_c(self.W_head_sh, u_sh, scalars, s[7], self.act_dtype)
        if use_ddp:
            head_ag_work = dist.all_gather_into_tensor(self.W_head_act_pad, w_head_sh_act.contiguous(), async_op=True)
        else:
            self.W_head_act_pad.copy_(w_head_sh_act)
            head_ag_work = None

        # 4. Wait Muon reduce_scatter -> global Muon grad clip -> PE-NorMuonH shard update -> all_gather
        for key in self.groups:
            if key in muon_works:
                muon_works[key].wait()

        m_sq = torch.zeros(1, dtype=torch.float32, device=self.dev)
        for key in self.groups:
            if self.has_padding[key]:
                vm = self.valid_mask_sh[key][:, None, None]
                m_sq = m_sq + torch.where(vm, self.g_sh_buf[key].square(), 0.0).sum()
            else:
                m_sq = m_sq + self.g_sh_buf[key].square().sum()
        if use_ddp:
            dist.all_reduce(m_sq, op=dist.ReduceOp.SUM)
        m_norm = m_sq.sqrt().squeeze(0)
        m_clip = self.mgn / m_norm.clamp(min=self.mgn)

        muon_ag_works = {}
        for key in self.groups:
            step_fn = _muon_shard_c_row if key[0] >= key[1] else _muon_shard_c_col
            w_sh_act = step_fn(
                self.P_sh[key], self.g_sh_buf[key], self.buf_sh[key], self.v_bufs[key],
                m_clip, s[1], s[0], s[2], s[3], self.act_dtype,
            )
            if use_ddp:
                muon_ag_works[key] = dist.all_gather_into_tensor(
                    self.w_act_tot[key], w_sh_act.contiguous(), async_op=True,
                )
            else:
                self.w_act_tot[key].copy_(w_sh_act)

        # 5. Fused 3-Subgroup Adam step (overlapped with Muon/Head all_gather!)
        if adam_work is not None:
            adam_work.wait()

        emb_g = self.adam_flat_buf[: self.emb_n_elems]
        oned_g = self.adam_flat_buf[self.emb_n_elems :]
        emb_g.mul_(self.mgn / emb_g.norm().clamp(min=self.mgn))
        if oned_g.numel() > 0:
            oned_g.mul_(self.mgn / oned_g.norm().clamp(min=self.mgn))

        b2_adam = self.b2 ** bm
        for grp in self.adam.param_groups:
            grp["lr"] = float(lr_adam) * float(grp["lr_scale"])
            grp["betas"] = (self.b1, b2_adam)
        self.adam.step()

        # 6. Wait all_gathers (direct BF16 leaf views already alias w_act_tot -> ZERO copies!)
        if head_ag_work is not None:
            head_ag_work.wait()
        for key in self.groups:
            if key in muon_ag_works:
                muon_ag_works[key].wait()

        if not self.use_direct_leaf:
            self.lm_head_p.copy_(self.W_head_act.to(self.lm_head_p.dtype))
            for key, p_idx in self.padded_idx.items():
                wt = self.w_act_tot[key]
                for slot, oi in enumerate(p_idx):
                    if oi >= 0:
                        p = self.muon_params[oi]
                        src = wt[slot].t() if self.is_transposed[oi] else wt[slot]
                        p.copy_(src.to(p.dtype))

        return {"gnorm_muon": m_norm, "gnorm_head": h_norm}

    @torch.no_grad()
    def sync_to_model_fp32(self):
        """Gathers exact FP32 master shards into `model` parameters and returns row-wise head `nu` [V]."""
        use_ddp = self.world > 1 and dist.is_initialized()

        row_nu_sh = self.h_nu_sh.mean(dim=-1).contiguous()
        if use_ddp:
            full_h = torch.empty((self.head_v_pad, self.W_head_sh.shape[1]), dtype=torch.float32, device=self.dev)
            dist.all_gather_into_tensor(full_h, self.W_head_sh.contiguous())
            self.lm_head_p.copy_(full_h[: self.head_v].to(self.lm_head_p.dtype))
            full_nu = torch.empty((self.head_v_pad,), dtype=torch.float32, device=self.dev)
            dist.all_gather_into_tensor(full_nu, row_nu_sh)
            row_nu = full_nu[: self.head_v]
        else:
            self.lm_head_p.copy_(self.W_head_sh[: self.head_v].to(self.lm_head_p.dtype))
            row_nu = row_nu_sh[: self.head_v]

        for key, p_idx in self.padded_idx.items():
            n_pad = len(p_idx)
            if use_ddp:
                full_p = torch.empty((n_pad, key[0], key[1]), dtype=torch.float32, device=self.dev)
                dist.all_gather_into_tensor(full_p, self.P_sh[key].contiguous())
            else:
                full_p = self.P_sh[key]
            for slot, oi in enumerate(p_idx):
                if oi >= 0:
                    p = self.muon_params[oi]
                    src = full_p[slot].t() if self.is_transposed[oi] else full_p[slot]
                    p.copy_(src.to(p.dtype))
        return row_nu

    sync_fp32_to_model = sync_to_model_fp32
