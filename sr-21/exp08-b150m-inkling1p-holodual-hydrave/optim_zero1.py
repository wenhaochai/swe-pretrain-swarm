"""8x ZeRO-1 Hopper SM90 Optimizer Engine for Scaled D=1024 `Inkling 2 Mini` (`sr-67/exp07`).

Combines `/opt/start/arch/inkling_2_mini/train.py`'s exact 3-group parameter taxonomy with Group C's
proven ZeRO-1 SM90 `PolarExpress-NorMuonH + RowEq-AdamH + Multi-Horizon Sphere-SWA / BEMA` engine:
  1. Canonical Orientation-Normalized (`r <= c`) Batched ZeRO-1 True-Axis PolarExpress-NorMuonH:
       - Compresses all 208 2D `Block` & `MessageGate` matrices across the 12-layer looped trunk into just
         6 canonical shape buckets (`(1024, 1024)`, `(256, 1024)`, `(16, 1024)`, `(1024, 3072)`, `(32, 2048)`,
         `(32, 1024)`), sharded `3..6` matrices/rank in exact FP32 master precision.
       - Exact FP32 `reduce_scatter_tensor(..., op=AVG)` + PolarExpress 5-step orthogonalization +
         True-Axis NorMuon variance equalization + Frobenius norm-preserving sphere retraction (`10:00 UTC`
         owner confirmation: norm-preserving MuonH + WSD beats AIR and plain Muon/MuonC) + async BF16
         `all_gather_into_tensor` + single vectorized `_foreach_copy_` writeback.
  2. 8x ZeRO-1 Sharded `lm_head` Global-Frobenius `RowEq-AdamH` (`[4096, 1024]`/rank, L2-resident on H100):
       - Runs FIRST in `step()` to overlap Muon `reduce_scatter` + zero-copy flat `adam_flat_buf` `all_reduce`.
       - Supports compile-away `DualSurface` channel owner masks and radial `RowEq-AdamH` equalization.
  3. Zero-Copy Flat `adam_flat_buf` (`p.grad = flat_view`) + 2-Slice `(emb_all, non2d)` Clip + Fused Adam:
       - Routes `embed.weight` (+ optional `PVE-6` zero-init `ve_embed.weight`s so `pn == 0` never stalls)
         and all 1D/3D norms, L2-clip scales, AttnRes/Message queries, and 4-tap short-conv weights to Adam.
  4. Shard-Local FP32 Multi-Horizon `Sphere-SWA` (`swa_mid`, `swa_late`, `swa_tail`) + `BEMA` Extrapolation.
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


def polar_express_fp32(G: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """5-step PolarExpress orthogonalization on canonical `r <= c` stack `G [n, r, c]`."""
    tr = G.shape[-2] > G.shape[-1]
    X = (G.mT if tr else G).float()
    X = X / (torch.linalg.matrix_norm(X, keepdim=True) * 1.02 + eps)
    for a, b, c in PE_COEFFS:
        S = X @ X.mT
        X = a * X + (b * S + c * (S @ S)) @ X
    return X.mT if tr else X


def norm_preserving(P: torch.Tensor, U: torch.Tensor, lr) -> torch.Tensor:
    pn = torch.linalg.matrix_norm(P, keepdim=True)
    un = torch.linalg.matrix_norm(U, keepdim=True).clamp(min=1e-10)
    newp = P - lr * U * pn / un
    return newp / torch.linalg.matrix_norm(newp, keepdim=True).clamp(min=1e-10) * pn


def _muon_shard_step_row(P_sh, g_raw_sh, buf_sh, v_buf_sh, clip_coef, mom, lr, v_alpha, bc2, act_dtype: torch.dtype):
    """True-Axis NorMuonH shard step for `r >= c` (`v_dim = -1`)."""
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
    """True-Axis NorMuonH shard step for `r < c` (`v_dim = -2`)."""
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
    """Fused sharded AdamH part 1: updates local `(mu, nu)` + optional RowEq radial norm equalization."""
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
    """Fused sharded AdamH part 2: exact global Frobenius sphere retraction + BF16/FP32 shard cast."""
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


class ShardedInklingMuonH:
    """8x ZeRO-1 Batched Canonical PolarExpress-NorMuonH + Sharded `lm_head` RowEq-AdamH + Flat Zero-Copy Adam."""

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
        hydra_wd: float = 0.0,
        cooldown_b2: float = 0.0,
        cooldown_muon_b2: float = 0.0,
        head_row_eq: float = 0.0,
        canon_lr_scale: float = 3.0,
    ):
        self.model = model
        self.emb_wd = float(emb_wd)
        self.hydra_wd = float(hydra_wd)
        self.cooldown_b2 = float(cooldown_b2)
        self.cooldown_muon_b2 = float(cooldown_muon_b2)
        self.head_row_eq = max(0.0, float(head_row_eq))
        self._emb_owner_mask = None
        self._head_owner_mask_sh = None
        self.rank, self.world = int(rank), int(world)
        self.m_target, self.b1, self.b2, self.eps, self.mgn = (
            float(momentum), float(beta1), float(beta2), float(eps), float(max_grad_norm)
        )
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

        # 1. Collect all 2D dense Linear matrices inside `model.layers` (excluding zero-init `ve_embed.weight`)
        #    plus `hydra_ngram.proj.weight` (`[D, 128]`) when active (`sr-38/exp15`).
        self.muon_params = []
        pve_emb_params = []
        for blk in model.layers:
            for n, p in blk.named_parameters():
                if p.ndim == 2:
                    if n.startswith("ve_embed."):
                        pve_emb_params.append(p)
                    else:
                        self.muon_params.append(p)
        if getattr(model, "hydra_ngram", None) is not None and hasattr(model.hydra_ngram, "proj"):
            hp_w = model.hydra_ngram.proj.weight
            if hp_w.ndim == 2:
                self.muon_params.append(hp_w)

        # Canonical orientation `r <= c` (`is_transposed = shape[0] > shape[1]`)
        self.is_transposed = [p.shape[0] > p.shape[1] for p in self.muon_params]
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
        self.bucket_act_dtype = {}
        self.w_act_tot = {}
        self.g_tot_buf = {}
        self.g_sh_buf = {}
        self.padded_idx = {}

        def _canon(orig_i: int) -> torch.Tensor:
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
            # Keep narrow-row buckets (`d_out <= 24`, e.g. `rel_proj [H, D]`) in FP32 (`sr-34`).
            b_act_dtype = torch.float32 if d_out <= 24 else self.act_dtype
            self.bucket_act_dtype[key] = b_act_dtype

            s0, s1 = (rank * per, (rank + 1) * per) if world > 1 else (0, cnt)
            self.P_sh[key] = torch.stack(
                [_canon(p_idx[k]).detach().float().clone() for k in range(s0, s1)]
            ).contiguous()
            self.buf_sh[key] = torch.zeros_like(self.P_sh[key])
            self.v_bufs[key] = torch.zeros((per,) + v_shape_2d, dtype=torch.float32, device=dev)
            vm = [1.0 if (s0 + k) < cnt else 0.0 for k in range(per)]
            self.valid_mask_sh[key] = torch.tensor(vm, dtype=torch.float32, device=dev).view(per, 1, 1)

            self.w_act_tot[key] = torch.stack(
                [_canon(p_idx[k]).detach().to(b_act_dtype) for k in range(tot)]
            ).contiguous()
            self.g_tot_buf[key] = torch.zeros((tot, d_out, d_in), dtype=torch.float32, device=dev)
            self.g_sh_buf[key] = torch.zeros((per, d_out, d_in), dtype=torch.float32, device=dev)

        # Prebuilt homogeneous vectorized writeback batches (`_foreach_copy_`) across all Muon matrices
        write_by_dt = {}
        for i, p in enumerate(self.muon_params):
            key, pos = self.param_to_slot[i]
            w_slot = self.w_act_tot[key][pos]
            w_src = w_slot.t() if self.is_transposed[i] else w_slot
            dt_key = (p.data.dtype, w_src.dtype)
            dsts, srcs = write_by_dt.setdefault(dt_key, ([], []))
            dsts.append(p.data)
            srcs.append(w_src)
        self._param_write_batches = list(write_by_dt.values())

        # 2. 8x ZeRO-1 Sharded `lm_head` Global-Frobenius RowEq-AdamH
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

        self.head_valid_mask = torch.zeros((self.head_per_rank, 1), dtype=torch.float32, device=dev)
        if self.head_valid_rows > 0:
            self.head_valid_mask[:self.head_valid_rows] = 1.0
        self._recompute_head_row_eq(priv_dim=D)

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

        # 3. Zero-copy flat Adam buffer: `[embed, pve_embeds..., hydra_ngram..., slow_1d..., fast_1d..., canon...]`
        self.emb = model.embed.weight
        self.pve_emb_params = pve_emb_params
        muon_id_set = {id(p) for p in self.muon_params}
        self.hydra_params = (
            [p for p in model.hydra_ngram.parameters() if id(p) not in muon_id_set]
            if getattr(model, "hydra_ngram", None) is not None
            else []
        )
        hydra_ids = {id(p) for p in self.hydra_params}
        canon_ids = set()
        canon_params = []
        fast_oned = []
        fast_ids = set()
        _FAST_1D_SUFFIXES = (
            ".msar_w12",
            ".ve_gate_bias",
            ".holo_gate",
            ".x0_mlp_gate",
            "x0_mlp_gates",
        )
        for n, p in model.named_parameters():
            if n.endswith(".q_canon_sconv") or n.endswith(".mlp_in_canon_sconv"):
                canon_params.append(p)
                canon_ids.add(id(p))
            elif p.ndim != 2 and id(p) not in hydra_ids and n.endswith(_FAST_1D_SUFFIXES):
                fast_oned.append(p)
                fast_ids.add(id(p))
        slow_oned = [
            p for p in model.parameters()
            if (
                p.ndim != 2
                and id(p) not in hydra_ids
                and id(p) not in canon_ids
                and id(p) not in fast_ids
            )
        ]
        self.oned = slow_oned + fast_oned
        self.canon_params = canon_params
        emb_group_params = [self.emb] + self.pve_emb_params + self.hydra_params
        base_adam_params = emb_group_params + slow_oned
        self.adam_params = base_adam_params + fast_oned + self.canon_params
        self._adam_groups_spec = [
            {"params": base_adam_params, "lr": 0.0, "lr_scale": 1.0},
        ]
        if fast_oned:
            self._adam_groups_spec.append(
                {"params": fast_oned, "lr": 0.0, "lr_scale": 3.0}
            )
        if self.canon_params:
            self._adam_groups_spec.append(
                {"params": self.canon_params, "lr": 0.0, "lr_scale": float(canon_lr_scale)}
            )

        self.adam_flat_numel = sum(p.numel() for p in self.adam_params)
        self.adam_flat_buf = torch.zeros(self.adam_flat_numel, dtype=torch.float32, device=dev)
        self._adam_flat_views = []
        off = 0
        for p in self.adam_params:
            n = p.numel()
            fv = self.adam_flat_buf[off : off + n].view_as(p)
            self._adam_flat_views.append(fv)
            p.grad = fv
            off += n
        emb_tot_n = sum(p.numel() for p in emb_group_params)
        self._adam_clip_slices = [self.adam_flat_buf[:emb_tot_n], self.adam_flat_buf[emb_tot_n:]]
        hb = getattr(model, "head_bias", None)
        self.head_bias_grad_buf = hb.grad if isinstance(hb, torch.nn.Parameter) else None

        n_all = sum(p.numel() for p in model.parameters())
        assert sum(p.numel() for p in self.muon_params + [self.head] + self.adam_params) == n_all, (
            "Parameter accounting mismatch in ShardedInklingMuonH!"
        )
        self._init_adam()
        self.swa_n = 0
        self.swa_P_sh = None
        self.swa_head_sh = None
        self.swa_adam = None
        self.swa_banks = {}
        self.bema_anchor = None
        self._final_adam_backup = None

    @staticmethod
    def _build_channel_owner_mask(is_owner_4v, D: int, device) -> torch.Tensor:
        assert D % 8 == 0, f"DualSurface requires D % 8 == 0, got D={D}"
        io = torch.as_tensor(is_owner_4v, dtype=torch.bool, device=device)
        V = int(io.shape[1])
        mask = torch.ones((V, D), dtype=torch.float32, device=device)
        d0, d1, d2 = D // 2, D // 4, D // 8
        c0, c1, c2, c3 = 0, d0, d0 + d1, d0 + d1 + d2
        mask[:, c0:c1] = io[0].float().unsqueeze(1)
        mask[:, c1:c2] = io[1].float().unsqueeze(1)
        mask[:, c2:c3] = io[2].float().unsqueeze(1)
        mask[:, c3:D] = io[3].float().unsqueeze(1)
        return mask

    @torch.no_grad()
    def set_surface_owner_masks(self, emb_is_owner_4v=None, head_is_owner_4v=None):
        use_dist = dist.is_initialized() and self.world > 1
        if emb_is_owner_4v is not None:
            m_emb = self._build_channel_owner_mask(emb_is_owner_4v, self.emb.shape[1], self.dev)
            self._emb_owner_mask = m_emb
            self.emb.mul_(m_emb.to(self.emb.dtype))
        if head_is_owner_4v is not None:
            D = self.head.shape[1]
            m_full = self._build_channel_owner_mask(head_is_owner_4v, D, self.dev)
            m_sh = torch.zeros((self.head_per_rank, D), dtype=torch.float32, device=self.dev)
            if self.head_valid_rows > 0:
                m_sh[: self.head_valid_rows].copy_(m_full[self.head_r0 : self.head_r1])
            self._head_owner_mask_sh = m_sh
            self.head_sh.mul_(m_sh)
            head_bf16_sh = self.head_sh.to(self.act_dtype).contiguous()
            if use_dist:
                dist.all_gather_into_tensor(self.head_act_pad, head_bf16_sh)
            else:
                self.head_act_pad[: self.head_vocab].copy_(head_bf16_sh[: self.head_vocab])
            self.head.copy_(self.head_act[: self.head_vocab])
            self._recompute_head_row_eq(priv_dim=(D // 2))

    def _recompute_head_row_eq(self, priv_dim: int):
        V = self.head_vocab
        self.head_priv_dim = int(priv_dim)
        self.head_r0_priv = max(
            1e-8,
            float(self.head.detach()[:, : self.head_priv_dim].float().norm().item()) / math.sqrt(max(1, V)),
        )
        self.head_row_eq_scale = (
            self.head_row_eq * math.sqrt(float(max(1, self.head_priv_dim))) / self.head_r0_priv
            if self.head_row_eq > 0.0
            else 0.0
        )

    def _init_adam(self):
        self.adam = torch.optim.Adam(
            [dict(g) for g in self._adam_groups_spec],
            betas=(self.b1, self.b2),
            eps=1e-12,
            weight_decay=0.0,
            fused=torch.cuda.is_available() and (self.dev.type == "cuda"),
        )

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
        self.head_act_pad.zero_()
        self.head_act_pad[: self.head_vocab].copy_(self.head.detach().to(self.act_dtype))
        self.head_sh.zero_()
        if self.head_valid_rows > 0:
            self.head_sh[: self.head_valid_rows].copy_(self.head.detach()[self.head_r0 : self.head_r1].float())
        self.h_mu_sh.zero_()
        self.h_nu_sh.zero_()
        self.g_head_sh.zero_()
        self.t = 0
        self.cum_b1 = 1.0
        self.cum_b2_head = 1.0
        self.cum_b2_muon = 1.0
        self._init_adam()
        self.clear_swa()

    @torch.no_grad()
    def zero_grads(self):
        for p in self.muon_params:
            p.grad = None
        self.head.grad = None
        self.adam_flat_buf.zero_()
        for fv, p in zip(self._adam_flat_views, self.adam_params):
            if p.grad is not fv:
                p.grad = fv

    @torch.no_grad()
    def sync_fp32_to_model(self):
        """Gathers sharded FP32 master trunk & `lm_head` into `model`, returning gathered per-row Fisher `row_nu`."""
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
    def capture_bema_anchor(self):
        self.bema_anchor = {
            "P_sh": {k: v.detach().clone() for k, v in self.P_sh.items()},
            "head_sh": self.head_sh.detach().clone(),
            "adam": [p.detach().float().clone() for p in self.adam_params],
        }

    @torch.no_grad()
    def update_swa(self, bank: str = "default"):
        st = self.swa_banks.get(bank)
        if st is None or st["n"] == 0:
            st = {
                "n": 1,
                "P_sh": {k: v.detach().clone() for k, v in self.P_sh.items()},
                "head_sh": self.head_sh.detach().clone(),
                "adam": [p.detach().float().clone() for p in self.adam_params],
            }
            self.swa_banks[bank] = st
            if bank == "default":
                self.swa_n = 1
                self.swa_P_sh = st["P_sh"]
                self.swa_head_sh = st["head_sh"]
                self.swa_adam = st["adam"]
            return
        st["n"] += 1
        alpha = 1.0 / float(st["n"])
        for k, acc in st["P_sh"].items():
            acc.lerp_(self.P_sh[k], alpha)
        st["head_sh"].lerp_(self.head_sh, alpha)
        for acc, p in zip(st["adam"], self.adam_params):
            acc.lerp_(p.detach().float(), alpha)
        if bank == "default":
            self.swa_n = st["n"]

    @torch.no_grad()
    def update_pema(
        self,
        t_frac: float,
        gamma: float = 6.94,
        bank: str = "pema",
        t_origin: float = 0.0,
        u_floor: float = 0.04,
    ):
        """Continuous-time EDM2 Power-EMA (`Karras et al. 2024`) with smooth post-origin re-origination (`0` comm)."""
        tf = float(t_frac)
        to = float(t_origin)
        if to > 0.0:
            denom = max(1e-6, 1.0 - to)
            t_cur = max(float(u_floor), min(1.0, (tf - to) / denom))
        else:
            t_cur = max(1e-3, tf)
        st = self.swa_banks.get(bank)
        if st is None or st["n"] == 0:
            self.swa_banks[bank] = {
                "n": 1,
                "last_t": t_cur,
                "P_sh": {k: v.detach().clone() for k, v in self.P_sh.items()},
                "head_sh": self.head_sh.detach().clone(),
                "adam": [p.detach().float().clone() for p in self.adam_params],
            }
            return
        t_prev = min(float(st.get("last_t", t_cur)), t_cur)
        beta = (t_prev / t_cur) ** (float(gamma) + 1.0)
        alpha = max(0.0, min(1.0, 1.0 - beta))
        st["n"] += 1
        st["last_t"] = t_cur
        if alpha <= 0.0:
            return
        pema_list = [st["P_sh"][k] for k in self.groups] + [st["head_sh"]]
        cur_list = [self.P_sh[k] for k in self.groups] + [self.head_sh]
        torch._foreach_lerp_(pema_list, cur_list, alpha)
        for acc, p in zip(st["adam"], self.adam_params):
            acc.lerp_(p.detach().float(), alpha)

    def swa_count(self, bank: str = "default") -> int:
        st = self.swa_banks.get(bank)
        return int(st["n"]) if st is not None else 0

    @torch.no_grad()
    def sync_swa_to_model(
        self,
        bank: str = "default",
        sphere_reproject: bool = False,
        bema_alpha: float = 0.0,
    ):
        st = self.swa_banks.get(bank)
        if st is None or st["n"] <= 0:
            return False
        if self._final_adam_backup is None:
            self._final_adam_backup = [p.detach().clone() for p in self.adam_params]
        use_bema = (abs(float(bema_alpha)) > 1e-9) and (self.bema_anchor is not None)
        ba = float(bema_alpha)
        use_dist = dist.is_initialized() and self.world > 1
        for key, idx in self.groups.items():
            cnt = len(idx)
            cand_sh = st["P_sh"][key]
            if use_bema:
                cand_sh = cand_sh + ba * (self.P_sh[key] - self.bema_anchor["P_sh"][key])
            if sphere_reproject:
                tgt_n = torch.linalg.matrix_norm(self.P_sh[key], keepdim=True)
                cur_n = torch.linalg.matrix_norm(cand_sh, keepdim=True).clamp(min=1e-10)
                cand_sh = cand_sh * (tgt_n / cur_n)
            cand_sh = cand_sh.contiguous()
            if use_dist:
                tot = len(self.padded_idx[key])
                d_out, d_in = key
                full_fp32 = torch.empty((tot, d_out, d_in), dtype=torch.float32, device=self.dev)
                dist.all_gather_into_tensor(full_fp32, cand_sh)
                src = full_fp32[:cnt]
            else:
                src = cand_sh[:cnt]
            for pos_in_grp, orig_i in enumerate(idx):
                mat = src[pos_in_grp].t() if self.is_transposed[orig_i] else src[pos_in_grp]
                self.muon_params[orig_i].copy_(mat)
        V, D = self.head_vocab, self.head.shape[1]
        cand_h = st["head_sh"]
        if use_bema:
            cand_h = cand_h + ba * (self.head_sh - self.bema_anchor["head_sh"])
        if self._head_owner_mask_sh is not None:
            cand_h = cand_h * self._head_owner_mask_sh
        if sphere_reproject:
            sq = torch.stack((cand_h.double().square().sum(), self.head_sh.double().square().sum()))
            if use_dist:
                dist.all_reduce(sq, op=dist.ReduceOp.SUM)
            scale = (sq[1].clamp(min=1e-24).sqrt() / sq[0].clamp(min=1e-24).sqrt()).float()
            cand_h = cand_h * scale
        cand_h = cand_h.contiguous()
        if use_dist:
            full_head = torch.empty((self.head_vocab_pad, D), dtype=torch.float32, device=self.dev)
            dist.all_gather_into_tensor(full_head, cand_h)
            self.head.copy_(full_head[:V])
        else:
            self.head.copy_(cand_h[:V])
        for idx_a, (p, acc, fin_bak) in enumerate(zip(self.adam_params, st["adam"], self._final_adam_backup)):
            cand_a = acc
            if use_bema:
                cand_a = cand_a + ba * (fin_bak.float() - self.bema_anchor["adam"][idx_a])
            if idx_a == 0 and self._emb_owner_mask is not None:
                cand_a = cand_a * self._emb_owner_mask
            p.copy_(cand_a.to(p.dtype))
        self.model._ws_dirty = True
        return True

    @torch.no_grad()
    def sync_swa_blend_to_model(self, bank_weights, sphere_reproject: bool = True):
        items = []
        for bk, w in bank_weights:
            wf = float(w)
            if wf == 0.0:
                continue
            if bk is not None:
                st = self.swa_banks.get(bk)
                if st is None or st["n"] <= 0:
                    return False
                items.append((st, wf))
            else:
                items.append((None, wf))
        if not items:
            return False
        if self._final_adam_backup is None:
            self._final_adam_backup = [p.detach().clone() for p in self.adam_params]
        use_dist = dist.is_initialized() and self.world > 1
        for key, idx in self.groups.items():
            cnt = len(idx)
            cand_sh = None
            for st, wf in items:
                src_sh = self.P_sh[key] if st is None else st["P_sh"][key]
                cand_sh = (src_sh * wf) if cand_sh is None else (cand_sh + src_sh * wf)
            if sphere_reproject:
                tgt_n = torch.linalg.matrix_norm(self.P_sh[key], keepdim=True)
                cur_n = torch.linalg.matrix_norm(cand_sh, keepdim=True).clamp(min=1e-10)
                cand_sh = cand_sh * (tgt_n / cur_n)
            cand_sh = cand_sh.contiguous()
            if use_dist:
                tot = len(self.padded_idx[key])
                d_out, d_in = key
                full_fp32 = torch.empty((tot, d_out, d_in), dtype=torch.float32, device=self.dev)
                dist.all_gather_into_tensor(full_fp32, cand_sh)
                src = full_fp32[:cnt]
            else:
                src = cand_sh[:cnt]
            for pos_in_grp, orig_i in enumerate(idx):
                mat = src[pos_in_grp].t() if self.is_transposed[orig_i] else src[pos_in_grp]
                self.muon_params[orig_i].copy_(mat)
        V, D = self.head_vocab, self.head.shape[1]
        cand_h = None
        for st, wf in items:
            src_h = self.head_sh if st is None else st["head_sh"]
            cand_h = (src_h * wf) if cand_h is None else (cand_h + src_h * wf)
        if self._head_owner_mask_sh is not None:
            cand_h = cand_h * self._head_owner_mask_sh
        if sphere_reproject:
            sq = torch.stack((cand_h.double().square().sum(), self.head_sh.double().square().sum()))
            if use_dist:
                dist.all_reduce(sq, op=dist.ReduceOp.SUM)
            scale = (sq[1].clamp(min=1e-24).sqrt() / sq[0].clamp(min=1e-24).sqrt()).float()
            cand_h = cand_h * scale
        cand_h = cand_h.contiguous()
        if use_dist:
            full_head = torch.empty((self.head_vocab_pad, D), dtype=torch.float32, device=self.dev)
            dist.all_gather_into_tensor(full_head, cand_h)
            self.head.copy_(full_head[:V])
        else:
            self.head.copy_(cand_h[:V])
        for idx_a, (p, fin_bak) in enumerate(zip(self.adam_params, self._final_adam_backup)):
            cand_a = None
            for st, wf in items:
                src_a = fin_bak.float() if st is None else st["adam"][idx_a]
                cand_a = (src_a * wf) if cand_a is None else (cand_a + src_a * wf)
            if idx_a == 0 and self._emb_owner_mask is not None:
                cand_a = cand_a * self._emb_owner_mask
            p.copy_(cand_a.to(p.dtype))
        self.model._ws_dirty = True
        return True

    @torch.no_grad()
    def restore_final_to_model(self):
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
        self.swa_banks.clear()
        self.bema_anchor = None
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
        b2_cd_frac: float = 0.0,
    ):
        self.t += 1
        stats = {}
        dev = self.dev
        use_dist = dist.is_initialized() and self.world > 1
        is_gloo = use_dist and dist.get_backend() == "gloo"

        # 0. Momentum schedule + cooldown beta2 ramp + token-horizon-invariant `beta2_eff = beta2 ** batch_mult`
        eff_pow = max(0.25, float(batch_mult)) if self.horizon_b2 else 1.0
        b2_cf = max(0.0, min(1.0, float(b2_cd_frac)))
        b2_base = (
            self.b2 + (self.cooldown_b2 - self.b2) * b2_cf
            if (self.cooldown_b2 > self.b2 and b2_cf > 0.0)
            else self.b2
        )
        muon_b2_base = (
            self.muon_b2 + (self.cooldown_muon_b2 - self.muon_b2) * b2_cf
            if (self.cooldown_muon_b2 > self.muon_b2 and b2_cf > 0.0)
            else self.muon_b2
        )
        b2_head_eff = b2_base ** eff_pow
        b2_muon_eff = muon_b2_base ** eff_pow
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

        # 2. Pack Muon parameter grads into canonical FP32 `reduce_scatter` buffers
        for key, idx in self.groups.items():
            if self.has_padding[key]:
                self.g_tot_buf[key].zero_()
            dsts, srcs = [], []
            for pos, oi in enumerate(idx):
                pg = self.muon_params[oi].grad
                if pg is not None:
                    dsts.append(self.g_tot_buf[key][pos])
                    srcs.append(pg.t() if self.is_transposed[oi] else pg)
                elif not self.has_padding[key]:
                    self.g_tot_buf[key][pos].zero_()
            if dsts:
                torch._foreach_copy_(dsts, srcs)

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
                self.g_sh_buf[key].copy_(self.g_tot_buf[key][s0 : s0 + per])
            else:
                self.g_sh_buf[key].copy_(self.g_tot_buf[key])

        # 4. OVERLAP WINDOW #1: Run 8x-sharded `lm_head` RowEq-AdamH FIRST while Muon RS + Adam AR fly!
        if head_works_list:
            for wk in head_works_list:
                wk.wait()
            head_works_list.clear()
        if is_gloo and gW_full_or_pad is not None:
            self.g_head_sh.zero_()
            if self.head_valid_rows > 0:
                self.g_head_sh[: self.head_valid_rows].copy_(gW_full_or_pad[self.head_r0 : self.head_r1])
        elif not use_dist and gW_full_or_pad is not None and gW_full_or_pad.data_ptr() != self.g_head_sh.data_ptr():
            self.g_head_sh[: self.head_vocab].copy_(gW_full_or_pad[: self.head_vocab])
        if self._head_owner_mask_sh is not None:
            self.g_head_sh.mul_(self._head_owner_mask_sh)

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
            self.head_act_pad[: self.head_vocab].copy_(head_bf16_sh[: self.head_vocab])

        # 7. Batched PolarExpress True-Axis NorMuonH across the shape buckets + async `all_gather`
        for key in self.groups:
            d_out, d_in = key
            fn = _muon_shard_c_col if d_out < d_in else _muon_shard_c_row
            b_act_dt = self.bucket_act_dtype[key]
            newP_act_sh = fn(
                self.P_sh[key], self.g_sh_buf[key], self.buf_sh[key], self.v_bufs[key],
                clip_muon, mom_t, lr_t, v_alpha_muon, bc2_muon, b_act_dt,
            ).contiguous()
            if use_dist:
                ag_srcs.append(newP_act_sh)
                ag_works.append(dist.all_gather_into_tensor(self.w_act_tot[key], newP_act_sh, async_op=True))
            else:
                self.w_act_tot[key].copy_(newP_act_sh)

        # 8. OVERLAP WINDOW #2: Zero-copy 2-slice `(emb, non2d)` clip + decoupled emb_wd + fused Adam
        if adam_work is not None:
            adam_work.wait()
        if self._emb_owner_mask is not None and self.emb.grad is not None:
            self.emb.grad.mul_(self._emb_owner_mask)
        clip_norms = torch._foreach_norm(self._adam_clip_slices)
        for sl, n in zip(self._adam_clip_slices, clip_norms):
            sl.mul_(torch.clamp(self.mgn / n.clamp(min=1e-12), max=1.0))
        stats["gnorm_emb"] = clip_norms[0]
        stats["gnorm_adam"] = clip_norms[1]

        if self.emb_wd > 0.0 and adam_lr > 0.0:
            self.emb.mul_(max(0.0, 1.0 - adam_lr * self.emb_wd))
        if self.hydra_wd > 0.0 and adam_lr > 0.0 and self.hydra_params:
            hw_scale = max(0.0, 1.0 - adam_lr * self.hydra_wd)
            for hp in self.hydra_params:
                hp.mul_(hw_scale)
        for grp in self.adam.param_groups:
            grp["lr"] = adam_lr * float(grp.get("lr_scale", 1.0))
            grp["betas"] = (self.b1, b2_head_eff)
        self.adam.step()
        if self._emb_owner_mask is not None:
            self.emb.mul_(self._emb_owner_mask.to(self.emb.dtype))

        for wk in ag_works:
            wk.wait()
        for dsts, srcs in self._param_write_batches:
            torch._foreach_copy_(dsts, srcs)
        self.head.copy_(self.head_act[: self.head_vocab])
        return stats


ShardedSplitMuonH = ShardedInklingMuonH
