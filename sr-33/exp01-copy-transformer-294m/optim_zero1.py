"""Zero-Padding Shape-Grouped 8x ZeRO-1 PE-NorMuonH + Sharded `lm_head` Global-Frobenius AdamH
+ Zero-Copy Flat 3-Subgroup Adam for `CopyTransformer`.

For `CopyTransformer-294M` (`L=16, D=1024, H=16, KV=16, hd=64, I=2560`, `world=8`):
  - Bucket (1024, 1024): 96 matrices (12/rank, 0 padding, v_dim=-1)
  - Bucket (2560, 1024): 32 matrices (4/rank, 0 padding, v_dim=-1)
  - Bucket (1024, 2560): 16 matrices (2/rank, 0 padding, v_dim=-2)
  - Sharded `lm_head` AdamH: [4096, 1024]/rank (0 padding)
  - Flat `adam_flat_buf`: `embed` + all 1D norms/gates/scales/Holo-PPM* params
"""
import math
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
    """True-Axis NorMuonH shard step for d_out >= d_in (`v_dim = -1`)."""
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
    """True-Axis NorMuonH shard step for d_out < d_in (`v_dim = -2`)."""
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


class _MuonBucket:
    def __init__(self, shape, entries, rank: int, world: int, device: torch.device, act_dtype: torch.dtype):
        self.shape = tuple(shape)
        self.r, self.c = self.shape
        self.v_dim = -1 if self.r >= self.c else -2
        self.entries = entries  # list of (src_param, leaf_getter_setter_info)
        self.n_real = len(entries)
        self.per_rank = (self.n_real + world - 1) // world
        self.n_pad = self.per_rank * world
        self.rank = rank
        self.world = world
        self.device = device
        self.act_dtype = act_dtype

        lo = rank * self.per_rank
        hi = lo + self.per_rank
        self.P_sh = torch.zeros((self.per_rank, self.r, self.c), dtype=torch.float32, device=device)
        for j in range(self.per_rank):
            idx = lo + j
            if idx < self.n_real:
                self.P_sh[j].copy_(entries[idx][0].data.float())
        self.buf_sh = torch.zeros_like(self.P_sh)
        v_shape = (self.per_rank, self.r, 1) if self.v_dim == -1 else (self.per_rank, 1, self.c)
        self.v_buf_sh = torch.zeros(v_shape, dtype=torch.float32, device=device)

        self.g_full = torch.zeros((self.n_pad, self.r, self.c), dtype=torch.float32, device=device)
        self.g_sh = torch.zeros((self.per_rank, self.r, self.c), dtype=torch.float32, device=device)
        self.w_full_bf16 = torch.empty((self.n_pad, self.r, self.c), dtype=act_dtype, device=device)
        self.w_sh_bf16 = torch.empty((self.per_rank, self.r, self.c), dtype=act_dtype, device=device)


class ShardedSplitMuonH:
    """Zero-Padding Shape-Grouped ZeRO-1 PE-NorMuonH + Sharded `lm_head` AdamH + Flat 3-Subgroup Adam."""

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
        eps: float = 1e-8,
        fast_1d_mult: float = 3.0,
        slow_1d_mult: float = 0.25,
    ):
        self.model = model
        self.rank = int(rank)
        self.world = int(world)
        self.use_ddp = self.world > 1 and dist.is_available() and dist.is_initialized()
        self.device = model.embed.weight.device
        self.use_direct_leaf = self.device.type == "cuda"
        self.act_dtype = torch.bfloat16 if self.use_direct_leaf else torch.float32

        self.momentum = float(momentum)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.muon_beta2 = float(muon_beta2)
        self.horizon_b2 = bool(horizon_b2)
        self.eps = float(eps)
        self.fast_1d_mult = float(fast_1d_mult)
        self.slow_1d_mult = float(slow_1d_mult)
        self.t = 0
        self.cum_b2_head = 1.0
        self.cum_b2_muon = 1.0

        # 1. Build persistent direct BF16 leaf views for CUDA fast path
        L = len(model.layers)
        if self.use_direct_leaf:
            self.w_ve_all_bf16 = nn_leaf(
                torch.cat([blk.w_ve.weight.data.to(self.act_dtype) for blk in model.layers], dim=0).contiguous()
            )
            self.bf16_layer_views = []
            for blk in model.layers:
                w_uvqk = nn_leaf(
                    torch.cat(
                        [
                            blk.w_g.weight.data.to(self.act_dtype),
                            blk.w_v.weight.data.to(self.act_dtype),
                            blk.w_q.weight.data.to(self.act_dtype),
                            blk.w_k.weight.data.to(self.act_dtype),
                        ],
                        dim=0,
                    ).contiguous()
                )
                w_o = nn_leaf(blk.w_o.weight.data.to(self.act_dtype).contiguous())
                w_gu = nn_leaf(
                    torch.cat(
                        [blk.w_gate.weight.data.to(self.act_dtype), blk.w_up.weight.data.to(self.act_dtype)],
                        dim=0,
                    ).contiguous()
                )
                w_down = nn_leaf(blk.w_down.weight.data.to(self.act_dtype).contiguous())
                self.bf16_layer_views.append((w_uvqk, w_o, w_gu, w_down))
        else:
            self.w_ve_all_bf16 = None
            self.bf16_layer_views = None

        # 2. Collect all 2D Muon matrices grouped by shape
        by_shape = {}
        muon_param_ids = set()
        for l_idx, blk in enumerate(model.layers):
            EU, EKV, EQ, I = blk.EU, blk.EKV, blk.EQ, blk.I
            specs = [
                (blk.w_g.weight, ("uvqk", l_idx, 0, EU)),
                (blk.w_v.weight, ("uvqk", l_idx, EU, EU + EKV)),
                (blk.w_q.weight, ("uvqk", l_idx, EU + EKV, EU + EKV + EQ)),
                (blk.w_k.weight, ("uvqk", l_idx, EU + EKV + EQ, EU + EKV + EQ + EKV)),
                (blk.w_o.weight, ("o", l_idx, 0, blk.D)),
                (blk.w_ve.weight, ("ve", l_idx, l_idx * EKV, (l_idx + 1) * EKV)),
                (blk.w_gate.weight, ("gu", l_idx, 0, I)),
                (blk.w_up.weight, ("gu", l_idx, I, 2 * I)),
                (blk.w_down.weight, ("down", l_idx, 0, blk.D)),
            ]
            for p, info in specs:
                muon_param_ids.add(id(p))
                if self.use_direct_leaf:
                    p.requires_grad_(False)
                sh = tuple(p.shape)
                by_shape.setdefault(sh, []).append((p, info))

        self.buckets = [
            _MuonBucket(sh, entries, self.rank, self.world, self.device, self.act_dtype)
            for sh, entries in by_shape.items()
        ]

        # 3. Sharded lm_head Global-Frobenius AdamH
        self.lm_head_p = model.lm_head.weight
        self.V, self.D = self.lm_head_p.shape
        self.head_v_per_rank = (self.V + self.world - 1) // self.world
        self.head_v_pad = self.head_v_per_rank * self.world
        lo = self.rank * self.head_v_per_rank
        hi = min(self.V, lo + self.head_v_per_rank)
        self.head_sh_w = torch.zeros((self.head_v_per_rank, self.D), dtype=torch.float32, device=self.device)
        if hi > lo:
            self.head_sh_w[:hi - lo].copy_(self.lm_head_p.data[lo:hi].float())
        self.head_sh_mu = torch.zeros_like(self.head_sh_w)
        self.head_sh_nu = torch.zeros_like(self.head_sh_w)
        self.head_sh_g = torch.zeros_like(self.head_sh_w)
        self.head_bf16_full = torch.empty((self.head_v_pad, self.D), dtype=self.act_dtype, device=self.device)
        self.head_bf16_full[:self.V].copy_(self.lm_head_p.data.to(self.act_dtype))
        if self.V < self.head_v_pad:
            self.head_bf16_full[self.V:].zero_()
        self.head_bf16_view = self.head_bf16_full[:self.V]
        if self.use_direct_leaf:
            self.lm_head_p.requires_grad_(False)

        # 4. Flat zero-copy Adam buffer for embed + 1D / small params
        fast_keys = ("holo_logit", "atom_q", "atom_k", "ve_gate", "rec_lin", "rec_log")
        slow_keys = ("resid_scale", "x0_scale", "skip_scale")
        self.adam_groups = {"base": [], "fast": [], "slow": []}
        emb_p = model.embed.weight
        self.adam_params_all = [emb_p]
        self.adam_groups["base"].append(emb_p)
        skip_ids = muon_param_ids | {id(self.lm_head_p), id(emb_p)}
        for name, p in model.named_parameters():
            if id(p) in skip_ids or not p.requires_grad:
                continue
            self.adam_params_all.append(p)
            if any(k in name for k in fast_keys):
                self.adam_groups["fast"].append(p)
            elif any(k in name for k in slow_keys):
                self.adam_groups["slow"].append(p)
            else:
                self.adam_groups["base"].append(p)

        total_adam_el = sum(p.numel() for p in self.adam_params_all)
        self.adam_flat_buf = torch.zeros(total_adam_el, dtype=torch.float32, device=self.device)
        self.emb_numel = emb_p.numel()
        off = 0
        for p in self.adam_params_all:
            n = p.numel()
            p.grad = self.adam_flat_buf[off:off + n].view_as(p)
            off += n

        self.adam_state = {}
        for gname, plist in self.adam_groups.items():
            for p in plist:
                self.adam_state[id(p)] = (
                    torch.zeros_like(p.data, dtype=torch.float32),
                    torch.zeros_like(p.data, dtype=torch.float32),
                )

        # Reusable non-blocking H2D schedule buffer
        self._sched_cpu = torch.zeros(12, dtype=torch.float32, pin_memory=(self.device.type == "cuda"))
        self._sched_gpu = torch.zeros(12, dtype=torch.float32, device=self.device)

    def zero_grad(self):
        self.adam_flat_buf.zero_()
        if self.use_direct_leaf:
            if self.w_ve_all_bf16.grad is not None:
                self.w_ve_all_bf16.grad = None
            for w_uvqk, w_o, w_gu, w_down in self.bf16_layer_views:
                w_uvqk.grad = None
                w_o.grad = None
                w_gu.grad = None
                w_down.grad = None
        else:
            for b in self.buckets:
                for p, _ in b.entries:
                    p.grad = None
            self.lm_head_p.grad = None

    def _gather_bucket_grads(self, b: _MuonBucket):
        if b.n_real < b.n_pad:
            b.g_full[b.n_real:].zero_()
        for i, (p, info) in enumerate(b.entries):
            if self.use_direct_leaf:
                kind, l_idx, a, z = info
                if kind == "uvqk":
                    g = self.bf16_layer_views[l_idx][0].grad
                    b.g_full[i].copy_(g[a:z]) if g is not None else b.g_full[i].zero_()
                elif kind == "o":
                    g = self.bf16_layer_views[l_idx][1].grad
                    b.g_full[i].copy_(g) if g is not None else b.g_full[i].zero_()
                elif kind == "gu":
                    g = self.bf16_layer_views[l_idx][2].grad
                    b.g_full[i].copy_(g[a:z]) if g is not None else b.g_full[i].zero_()
                elif kind == "down":
                    g = self.bf16_layer_views[l_idx][3].grad
                    b.g_full[i].copy_(g) if g is not None else b.g_full[i].zero_()
                elif kind == "ve":
                    g = self.w_ve_all_bf16.grad
                    b.g_full[i].copy_(g[a:z]) if g is not None else b.g_full[i].zero_()
            else:
                g = p.grad
                if g is not None:
                    b.g_full[i].copy_(g.float())
                else:
                    b.g_full[i].zero_()

    def _scatter_bucket_weights(self, b: _MuonBucket):
        for i, (p, info) in enumerate(b.entries):
            w = b.w_full_bf16[i]
            if self.use_direct_leaf:
                kind, l_idx, a, z = info
                if kind == "uvqk":
                    self.bf16_layer_views[l_idx][0].data[a:z].copy_(w)
                elif kind == "o":
                    self.bf16_layer_views[l_idx][1].data.copy_(w)
                elif kind == "gu":
                    self.bf16_layer_views[l_idx][2].data[a:z].copy_(w)
                elif kind == "down":
                    self.bf16_layer_views[l_idx][3].data.copy_(w)
                elif kind == "ve":
                    self.w_ve_all_bf16.data[a:z].copy_(w)
            else:
                p.data.copy_(w.float())

    @torch.no_grad()
    def step(
        self,
        muon_lr: float,
        adam_lr: float,
        head_g_sh: torch.Tensor = None,
        head_work=None,
        mom_override: float = None,
        batch_mult: float = 1.0,
        grad_clip: float = 1.0,
    ):
        self.t += 1
        mom = self.momentum if mom_override is None else float(mom_override)
        bm = max(0.05, float(batch_mult)) if self.horizon_b2 else 1.0

        b2_head = self.beta2 ** bm
        one_m_b2_head = 1.0 - b2_head
        self.cum_b2_head *= b2_head
        bc1_h = 1.0 - (self.beta1 ** self.t)
        bc2_h = 1.0 - self.cum_b2_head

        b2_muon = self.muon_beta2 ** bm
        v_alpha_muon = 1.0 - b2_muon
        self.cum_b2_muon *= b2_muon
        bc2_muon = 1.0 - self.cum_b2_muon

        sc = self._sched_cpu
        sc[0] = float(muon_lr)
        sc[1] = float(adam_lr)
        sc[2] = float(mom)
        sc[3] = float(one_m_b2_head)
        sc[4] = float(bc1_h)
        sc[5] = float(bc2_h)
        sc[6] = float(v_alpha_muon)
        sc[7] = float(bc2_muon)
        sc[8] = float(grad_clip)
        self._sched_gpu.copy_(sc, non_blocking=(self.device.type == "cuda"))

        muon_lr_t = self._sched_gpu[0]
        adam_lr_t = self._sched_gpu[1]
        mom_t = self._sched_gpu[2]
        one_m_b2_h_t = self._sched_gpu[3]
        bc1_h_t = self._sched_gpu[4]
        bc2_h_t = self._sched_gpu[5]
        v_alpha_m_t = self._sched_gpu[6]
        bc2_m_t = self._sched_gpu[7]
        clip_t = self._sched_gpu[8]

        # 1. Launch async reduce_scatter for all Muon buckets + all_reduce for flat Adam buffer
        rs_works = []
        for b in self.buckets:
            self._gather_bucket_grads(b)
            if self.use_ddp:
                rs_works.append(dist.reduce_scatter_tensor(b.g_sh, b.g_full, op=dist.ReduceOp.AVG, async_op=True))
            else:
                b.g_sh.copy_(b.g_full)
                rs_works.append(None)

        if self.use_ddp:
            adam_work = dist.all_reduce(self.adam_flat_buf, op=dist.ReduceOp.AVG, async_op=True)
        else:
            adam_work = None

        # 2. Wait for head reduce_scatter (already started during backward!) and compute local grad norm^2
        if head_work is not None:
            head_work.wait()
        if head_g_sh is None:
            if self.lm_head_p.grad is not None:
                lo = self.rank * self.head_v_per_rank
                hi = min(self.V, lo + self.head_v_per_rank)
                self.head_sh_g.zero_()
                if hi > lo:
                    self.head_sh_g[:hi - lo].copy_(self.lm_head_p.grad[lo:hi].float())
                if self.use_ddp:
                    dist.all_reduce(self.head_sh_g, op=dist.ReduceOp.AVG)
            else:
                self.head_sh_g.zero_()
            head_g_use = self.head_sh_g
        else:
            head_g_use = head_g_sh

        # Wait on Muon reduce_scatters & Adam all_reduce to compute exact global grad norm
        for w in rs_works:
            if w is not None:
                w.wait()
        if adam_work is not None:
            adam_work.wait()

        # Global grad norm across all sharded params (Muon shards + head shard) + replicated Adam buffer
        sh_sq = head_g_use.float().square().sum()
        for b in self.buckets:
            sh_sq = sh_sq + b.g_sh.square().sum()
        if self.use_ddp:
            dist.all_reduce(sh_sq, op=dist.ReduceOp.SUM)
        adam_sq = self.adam_flat_buf.square().sum()
        tot_norm = (sh_sq + adam_sq).clamp(min=1e-24).sqrt()
        clip_coef = (clip_t / tot_norm.clamp(min=1e-12)).clamp(max=1.0)

        # 3. Sharded lm_head Global-Frobenius AdamH
        u_sh, sc_head = _adamh_sh1_c(
            self.head_sh_w, head_g_use, self.head_sh_mu, self.head_sh_nu,
            clip_coef, self.beta1, one_m_b2_h_t, bc1_h_t, bc2_h_t, self.eps,
        )
        if self.use_ddp:
            head_sc_work = dist.all_reduce(sc_head, op=dist.ReduceOp.SUM, async_op=True)
        else:
            head_sc_work = None

        # 4. Run Muon shard updates while head scalar all_reduce is in flight, then launch BF16 all_gathers
        ag_works = []
        for b in self.buckets:
            fn = _muon_shard_c_row if b.v_dim == -1 else _muon_shard_c_col
            w_sh_new = fn(
                b.P_sh, b.g_sh, b.buf_sh, b.v_buf_sh,
                clip_coef, mom_t, muon_lr_t, v_alpha_m_t, bc2_m_t, self.act_dtype,
            )
            b.w_sh_bf16.copy_(w_sh_new)
            if self.use_ddp:
                ag_works.append(dist.all_gather_into_tensor(b.w_full_bf16, b.w_sh_bf16, async_op=True))
            else:
                b.w_full_bf16.copy_(b.w_sh_bf16)
                ag_works.append(None)

        # 5. Finish head AdamH & launch head BF16 all_gather
        if head_sc_work is not None:
            head_sc_work.wait()
        head_sh_bf16 = _adamh_sh2_c(self.head_sh_w, u_sh, sc_head, adam_lr_t, self.act_dtype)
        if self.use_ddp:
            head_ag_work = dist.all_gather_into_tensor(self.head_bf16_full, head_sh_bf16, async_op=True)
        else:
            self.head_bf16_full.copy_(head_sh_bf16)
            head_ag_work = None

        # 6. Flat 3-subgroup Adam (embed + 1D params) overlapped with BF16 all_gathers
        b1 = self.beta1
        one_m_b1 = 1.0 - b1
        for gname, mult in (("base", 1.0), ("fast", self.fast_1d_mult), ("slow", self.slow_1d_mult)):
            lr_g = adam_lr_t * mult
            for p in self.adam_groups[gname]:
                g = p.grad * clip_coef
                m_buf, v_buf = self.adam_state[id(p)]
                m_buf.lerp_(g, one_m_b1)
                v_buf.lerp_(g * g, one_m_b2_h_t)
                u = (m_buf / bc1_h_t) / ((v_buf / bc2_h_t).sqrt() + self.eps)
                if self.device.type == "cuda":
                    p.data.sub_(u.to(p.dtype) * lr_g.to(p.dtype))
                else:
                    p.data.add_(u.to(p.dtype), alpha=-float(lr_g.item()))

        # 7. Wait for all_gathers and scatter updated BF16 weights into direct leaf buffers
        for b, w in zip(self.buckets, ag_works):
            if w is not None:
                w.wait()
            self._scatter_bucket_weights(b)
        if head_ag_work is not None:
            head_ag_work.wait()
        if not self.use_direct_leaf:
            self.lm_head_p.data.copy_(self.head_bf16_view.float())

        self.model.invalidate_packed_cache()
        return float(tot_norm.item()) if self.device.type != "cuda" else 0.0

    @torch.no_grad()
    def sync_to_model(self):
        """Gathers exact FP32 master shards into `model` parameters for checkpoint saving."""
        for b in self.buckets:
            full_fp32 = torch.empty((b.n_pad, b.r, b.c), dtype=torch.float32, device=self.device)
            if self.use_ddp:
                dist.all_gather_into_tensor(full_fp32, b.P_sh)
            else:
                full_fp32.copy_(b.P_sh)
            for i, (p, _) in enumerate(b.entries):
                p.data.copy_(full_fp32[i].to(p.dtype))

        head_fp32 = torch.empty((self.head_v_pad, self.D), dtype=torch.float32, device=self.device)
        if self.use_ddp:
            dist.all_gather_into_tensor(head_fp32, self.head_sh_w)
        else:
            head_fp32.copy_(self.head_sh_w)
        self.lm_head_p.data.copy_(head_fp32[:self.V].to(self.lm_head_p.dtype))
        self.model.invalidate_packed_cache()


def nn_leaf(t: torch.Tensor) -> torch.nn.Parameter:
    return torch.nn.Parameter(t, requires_grad=True)
