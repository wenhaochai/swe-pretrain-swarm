"""Clean ZeRO-1 Sharded PolarExpress NorMuonH + Sharded Global-Frobenius AdamH (`lm_head`) + Fused Adam.

Automatically groups 2D trunk weight matrices by exact shape (zero padding when count % world == 0),
uses FP32 reduce_scatter_tensor -> FP32 master weights + PolarExpress NorMuonH -> BF16 all_gather_into_tensor
directly into live BF16 parameter leaves. Works seamlessly for world=8 (NCCL) and world=1 (CPU/single GPU).
"""
import collections
import torch
import torch.distributed as dist

PE_COEFFS = (
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
)


def polar_express_fp32(G: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    tr = G.shape[-2] > G.shape[-1]
    X = (G.mT if tr else G).float()
    X = X / (torch.linalg.matrix_norm(X, keepdim=True) * 1.02 + eps)
    for a, b, c in PE_COEFFS:
        S = X @ X.mT
        X = a * X + (b * S + c * (S @ S)) @ X
    return X.mT if tr else X


def norm_preserving(P: torch.Tensor, U: torch.Tensor, lr: float) -> torch.Tensor:
    pn = torch.linalg.matrix_norm(P, keepdim=True)
    un = torch.linalg.matrix_norm(U, keepdim=True).clamp(min=1e-10)
    newp = P - lr * U * pn / un
    return newp / torch.linalg.matrix_norm(newp, keepdim=True).clamp(min=1e-10) * pn


def _muon_shard_step_row(P_sh, g_sh, buf_sh, v_buf_sh, clip_coef, mom, lr, v_alpha, bc2, act_dtype):
    g = g_sh.float() * clip_coef
    buf_sh.mul_(mom).add_(g)
    U = g + mom * buf_sh
    O = polar_express_fp32(U)
    v_mean = O.square().mean(dim=-1, keepdim=True)
    v_buf_sh.lerp_(v_mean, v_alpha)
    v_hat = v_buf_sh / bc2
    O_eq = O * v_hat.clamp(min=1e-12).rsqrt()
    newP = norm_preserving(P_sh, O_eq, lr)
    P_sh.copy_(newP)
    return newP.to(act_dtype)


def _muon_shard_step_col(P_sh, g_sh, buf_sh, v_buf_sh, clip_coef, mom, lr, v_alpha, bc2, act_dtype):
    g = g_sh.float() * clip_coef
    buf_sh.mul_(mom).add_(g)
    U = g + mom * buf_sh
    O = polar_express_fp32(U)
    v_mean = O.square().mean(dim=-2, keepdim=True)
    v_buf_sh.lerp_(v_mean, v_alpha)
    v_hat = v_buf_sh / bc2
    O_eq = O * v_hat.clamp(min=1e-12).rsqrt()
    newP = norm_preserving(P_sh, O_eq, lr)
    P_sh.copy_(newP)
    return newP.to(act_dtype)


_MUON_ROW = _muon_shard_step_row
_MUON_COL = _muon_shard_step_col


def compile_optim_helpers(**kw):
    global _MUON_ROW, _MUON_COL
    _MUON_ROW = torch.compile(_muon_shard_step_row, **kw)
    _MUON_COL = torch.compile(_muon_shard_step_col, **kw)


def _adamh_part1(W_sh, g_sh, mu_sh, nu_sh, clip_coef, b1: float, one_m_b2: float, bc1: float, bc2: float, eps: float):
    gf = g_sh.float() * clip_coef
    mu_sh.lerp_(gf, 1.0 - b1)
    nu_sh.lerp_(gf * gf, one_m_b2)
    u_sh = (mu_sh / bc1) / ((nu_sh / bc2).sqrt() + eps)
    wf = W_sh.double()
    uf = u_sh.double()
    scalars = torch.stack((uf.square().sum(), (wf * uf).sum(), wf.square().sum()))
    return u_sh, scalars


def _adamh_part2(W_sh, u_sh, scalars_tot, lr: float, act_dtype):
    u_sq, wu_dot, w_sq = scalars_tot[0], scalars_tot[1], scalars_tot[2]
    pn = w_sq.clamp(min=1e-24).sqrt()
    un = u_sq.clamp(min=1e-20).sqrt()
    alpha = float(lr) * pn / un
    new_sq = (w_sq - 2.0 * alpha * wu_dot + alpha * alpha * u_sq).clamp(min=1e-24)
    scale = (pn / new_sq.sqrt()).float()
    newW = (W_sh - alpha.float() * u_sh) * scale
    W_sh.copy_(newW)
    return newW.to(act_dtype)


class CopyFormerOptim:
    """Zero-padding ZeRO-1 NorMuonH + Sharded AdamH (lm_head) + Fused Adam (embed/ve/atom/1D)."""

    def __init__(
        self,
        model,
        rank: int = 0,
        world: int = 1,
        momentum: float = 0.95,
        beta1: float = 0.9,
        beta2: float = 0.98,
        muon_beta2: float = 0.95,
        eps: float = 1e-8,
        clip_norm: float = 1.0,
        lr_muon: float = 0.025,
        lr_head: float = 0.008,
        lr_embed: float = 0.008,
        lr_1d: float = 0.004,
        lr_fast: float = 0.012,
        wd_embed: float = 0.0,
    ):
        self.model = model
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.use_ddp = self.world > 1 and dist.is_initialized()
        self.device = model.embed.weight.device
        self.act_dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32

        self.momentum = float(momentum)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.muon_beta2 = float(muon_beta2)
        self.eps = float(eps)
        self.clip_norm = float(clip_norm)
        self.lr_muon = float(lr_muon)
        self.lr_head = float(lr_head)
        self.lr_embed = float(lr_embed)
        self.lr_1d = float(lr_1d)
        self.lr_fast = float(lr_fast)

        self.step_count = 0
        self.cum_b2_head = 1.0
        self.cum_b2_muon = 1.0

        # Partition parameters
        muon_by_shape = collections.OrderedDict()
        embed_params = []
        fast_params = []
        oned_params = []
        self.head_param = model.lm_head.weight

        fast_names = ("q_atom_s", "k_atom_s", "k_shift_logit", "x0_lam", "skip_w", "ve_gate")

        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p is self.head_param:
                continue
            if name.startswith(("embed.", "ve.", "atom_emb.")):
                embed_params.append(p)
            elif any(fn in name for fn in fast_names):
                fast_params.append(p)
            elif p.ndim == 2 and min(p.shape) >= 64:
                muon_by_shape.setdefault(tuple(p.shape), []).append(p)
            else:
                oned_params.append(p)

        # Build ZeRO-1 sharded Muon buckets
        self.muon_buckets = []
        for shape, plist in muon_by_shape.items():
            d_out, d_in = shape
            n_real = len(plist)
            per_rank = (n_real + self.world - 1) // self.world
            n_pad = per_rank * self.world
            v_dim = -1 if d_out >= d_in else -2

            # Keep live parameter data in act_dtype (bf16 on CUDA)
            w_all_bf16 = torch.empty((n_pad, d_out, d_in), dtype=self.act_dtype, device=self.device)
            p_fp32_full = torch.zeros((n_pad, d_out, d_in), dtype=torch.float32, device=self.device)
            for i, p in enumerate(plist):
                p_fp32_full[i].copy_(p.data.float())
                w_all_bf16[i].copy_(p.data.to(self.act_dtype))
                p.data = w_all_bf16[i]

            lo = self.rank * per_rank
            hi = lo + per_rank
            P_sh = p_fp32_full[lo:hi].clone()
            del p_fp32_full
            buf_sh = torch.zeros_like(P_sh)
            v_shape = (per_rank, d_out, 1) if v_dim == -1 else (per_rank, 1, d_in)
            v_buf_sh = torch.zeros(v_shape, dtype=torch.float32, device=self.device)

            g_full_fp32 = torch.zeros((n_pad, d_out, d_in), dtype=torch.float32, device=self.device)
            g_sh_fp32 = torch.zeros((per_rank, d_out, d_in), dtype=torch.float32, device=self.device)
            w_sh_bf16 = torch.empty((per_rank, d_out, d_in), dtype=self.act_dtype, device=self.device)

            self.muon_buckets.append(dict(
                shape=shape,
                params=plist,
                n_real=n_real,
                per_rank=per_rank,
                n_pad=n_pad,
                v_dim=v_dim,
                w_all_bf16=w_all_bf16,
                w_sh_bf16=w_sh_bf16,
                P_sh=P_sh,
                buf_sh=buf_sh,
                v_buf_sh=v_buf_sh,
                g_full_fp32=g_full_fp32,
                g_sh_fp32=g_sh_fp32,
            ))

        # Build ZeRO-1 sharded lm_head AdamH
        V, D = self.head_param.shape
        self.head_per_rank = (V + self.world - 1) // self.world
        self.head_vocab_pad = self.head_per_rank * self.world
        self.head_all_bf16 = torch.zeros((self.head_vocab_pad, D), dtype=self.act_dtype, device=self.device)
        self.head_all_bf16[:V].copy_(self.head_param.data.to(self.act_dtype))
        h_fp32_full = torch.zeros((self.head_vocab_pad, D), dtype=torch.float32, device=self.device)
        h_fp32_full[:V].copy_(self.head_param.data.float())
        self.head_param.data = self.head_all_bf16[:V]

        h_lo = self.rank * self.head_per_rank
        h_hi = h_lo + self.head_per_rank
        self.h_P_sh = h_fp32_full[h_lo:h_hi].clone()
        del h_fp32_full
        self.h_mu_sh = torch.zeros_like(self.h_P_sh)
        self.h_nu_sh = torch.zeros_like(self.h_P_sh)
        self.g_head_sh = torch.zeros((self.head_per_rank, D), dtype=torch.float32, device=self.device)
        self.h_sh_bf16 = torch.empty((self.head_per_rank, D), dtype=self.act_dtype, device=self.device)

        # Standard fused Adam for embed, fast scalars/gates, and 1D norms
        self.adam_params = embed_params + fast_params + oned_params
        groups = []
        if embed_params:
            groups.append({"params": embed_params, "lr": self.lr_embed, "base_lr": self.lr_embed, "weight_decay": wd_embed})
        if fast_params:
            groups.append({"params": fast_params, "lr": self.lr_fast, "base_lr": self.lr_fast, "weight_decay": 0.0})
        if oned_params:
            groups.append({"params": oned_params, "lr": self.lr_1d, "base_lr": self.lr_1d, "weight_decay": 0.0})
        fused_ok = self.device.type == "cuda"
        self.adam = torch.optim.AdamW(groups, betas=(self.beta1, self.beta2), eps=self.eps, fused=fused_ok)

        # Flat buffer for zero-copy DDP all-reduce of Adam grads
        total_adam = sum(p.numel() for p in self.adam_params)
        self.adam_flat_grad = torch.zeros(total_adam, dtype=torch.float32, device=self.device)
        self.adam_slices = []
        off = 0
        for p in self.adam_params:
            n = p.numel()
            self.adam_slices.append((p, off, off + n))
            off += n

    def zero_grad(self):
        for b in self.muon_buckets:
            for p in b["params"]:
                p.grad = None
        for p in self.adam_params:
            p.grad = None
        self.head_param.grad = None

    @torch.no_grad()
    def step(self, lr_scale: float, mom: float, batch_mult: float = 1.0, head_works=None):
        self.step_count += 1
        b2_head = self.beta2 ** batch_mult
        b2_muon = self.muon_beta2 ** batch_mult
        self.cum_b2_head *= b2_head
        self.cum_b2_muon *= b2_muon
        bc1_h = 1.0 - self.beta1 ** self.step_count
        bc2_h = 1.0 - self.cum_b2_head
        bc2_m = 1.0 - self.cum_b2_muon
        v_alpha_m = 1.0 - b2_muon
        one_m_b2_h = 1.0 - b2_head

        # 1. Start async reduce_scatter for all Muon buckets
        muon_works = []
        for b in self.muon_buckets:
            g_full = b["g_full_fp32"]
            for i, p in enumerate(b["params"]):
                if p.grad is not None:
                    g_full[i].copy_(p.grad.float())
                else:
                    g_full[i].zero_()
            if b["n_real"] < b["n_pad"]:
                g_full[b["n_real"]:].zero_()
            if self.use_ddp:
                w = dist.reduce_scatter_tensor(b["g_sh_fp32"], g_full, op=dist.ReduceOp.AVG, async_op=True)
                muon_works.append(w)
            else:
                b["g_sh_fp32"].copy_(g_full[:b["per_rank"]])

        # 2. Start async all_reduce for flat Adam grads
        for p, a, c in self.adam_slices:
            if p.grad is not None:
                self.adam_flat_grad[a:c].copy_(p.grad.float().reshape(-1))
            else:
                self.adam_flat_grad[a:c].zero_()
        adam_work = None
        if self.use_ddp and self.adam_flat_grad.numel() > 0:
            adam_work = dist.all_reduce(self.adam_flat_grad, op=dist.ReduceOp.AVG, async_op=True)

        # 3. Wait for lm_head reduce_scatter + muon reduce_scatters + adam all_reduce to compute exact global grad norm
        if head_works:
            for w in head_works:
                w.wait()
        for w in muon_works:
            w.wait()
        if adam_work is not None:
            adam_work.wait()

        # Global gradient norm across all shards (exact!)
        local_sq = self.g_head_sh.square().sum()
        for b in self.muon_buckets:
            local_sq = local_sq + b["g_sh_fp32"].square().sum()
        if self.use_ddp:
            dist.all_reduce(local_sq, op=dist.ReduceOp.SUM)
        adam_sq = self.adam_flat_grad.square().sum()
        total_norm = (local_sq + adam_sq).sqrt()
        clip_coef = (self.clip_norm / (total_norm + 1e-6)).clamp(max=1.0)

        # 4. Update lm_head (Sharded Global-Frobenius AdamH)
        u_sh, scalars = _adamh_part1(
            self.h_P_sh, self.g_head_sh, self.h_mu_sh, self.h_nu_sh,
            clip_coef, self.beta1, one_m_b2_h, bc1_h, bc2_h, self.eps,
        )
        if self.use_ddp:
            dist.all_reduce(scalars, op=dist.ReduceOp.SUM)
        h_bf16 = _adamh_part2(self.h_P_sh, u_sh, scalars, self.lr_head * lr_scale, self.act_dtype)
        self.h_sh_bf16.copy_(h_bf16)
        ag_works = []
        if self.use_ddp:
            ag_works.append(dist.all_gather_into_tensor(self.head_all_bf16, self.h_sh_bf16, async_op=True))
        else:
            self.head_all_bf16[:self.head_per_rank].copy_(self.h_sh_bf16)

        # 5. Update Muon buckets (PolarExpress NorMuonH) and start async BF16 all_gather
        lr_m = self.lr_muon * lr_scale
        for b in self.muon_buckets:
            fn = _MUON_ROW if b["v_dim"] == -1 else _MUON_COL
            w_sh = fn(
                b["P_sh"], b["g_sh_fp32"], b["buf_sh"], b["v_buf_sh"],
                clip_coef, mom, lr_m, v_alpha_m, bc2_m, self.act_dtype,
            )
            b["w_sh_bf16"].copy_(w_sh)
            if self.use_ddp:
                ag_works.append(dist.all_gather_into_tensor(b["w_all_bf16"], b["w_sh_bf16"], async_op=True))
            else:
                b["w_all_bf16"][:b["per_rank"]].copy_(b["w_sh_bf16"])

        # 6. Update AdamW params (overlapped with BF16 all_gathers!)
        self.adam_flat_grad.mul_(clip_coef)
        for p, a, c in self.adam_slices:
            p.grad = self.adam_flat_grad[a:c].view_as(p)
        for grp in self.adam.param_groups:
            grp["lr"] = grp["base_lr"] * lr_scale
        self.adam.step()

        for w in ag_works:
            w.wait()
        return total_norm

    @torch.no_grad()
    def gather_fp32_state_dict(self):
        """Gather full FP32 master weights on rank 0 for clean checkpoint saving."""
        sd = {}
        # Start with live model state dict (handles embed, ve, atom_emb, norms, scalars)
        for k, v in self.model.state_dict().items():
            sd[k] = v.detach().float().cpu()

        # Gather sharded lm_head master FP32
        V, D = self.head_param.shape
        if self.use_ddp:
            h_full = torch.empty((self.head_vocab_pad, D), dtype=torch.float32, device=self.device)
            dist.all_gather_into_tensor(h_full, self.h_P_sh)
        else:
            h_full = self.h_P_sh
        if self.rank == 0:
            sd["lm_head.weight"] = h_full[:V].cpu()

        # Gather sharded Muon master FP32
        param_to_name = {id(p): n for n, p in self.model.named_parameters()}
        for b in self.muon_buckets:
            if self.use_ddp:
                p_full = torch.empty((b["n_pad"], *b["shape"]), dtype=torch.float32, device=self.device)
                dist.all_gather_into_tensor(p_full, b["P_sh"])
            else:
                p_full = b["P_sh"]
            if self.rank == 0:
                for i, p in enumerate(b["params"]):
                    sd[param_to_name[id(p)]] = p_full[i].cpu()
        return sd

    @torch.no_grad()
    def gather_head_fisher(self):
        """Gather per-row lm_head second moment nu for future DynEval."""
        V = self.head_param.shape[0]
        row_nu_sh = self.h_nu_sh.mean(dim=-1)  # [head_per_rank]
        if self.use_ddp:
            row_nu = torch.empty((self.head_vocab_pad,), dtype=torch.float32, device=self.device)
            dist.all_gather_into_tensor(row_nu, row_nu_sh)
        else:
            row_nu = row_nu_sh
        return row_nu[:V].cpu(), float(self.cum_b2_head)
