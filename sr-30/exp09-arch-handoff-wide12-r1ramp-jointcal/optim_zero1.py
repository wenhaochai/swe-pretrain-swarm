"""8x ZeRO-1 Sharded True-Axis PolarExpress-NorMuonH + RowEq/FBall Global-AdamH + DualSurface + Sharded SWA/PEMA.

Tailored for Official `24L x 1-pass` `Inkling 2 Mini` (`D=1024, I=3072, block=6`, `0.00%` `world=8` padding):
  1. Canonical `(min(r, c), max(r, c))` shape buckets across all 272 2D `Block` matrices (`4` buckets at `24L x 1p`:
     `(1024,1024):72, (256,1024):72, (16,1024):56, (1024,3072):72`, every bucket an exact multiple of `world=8`),
     keeping `b["w_sh"]` in exact FP32 while storing active `p.data` in `act_dtype` (`BF16` on CUDA — eliminating
     `272..544` per-step FP32->BF16 weight-cast kernels and `1.07 GiB` HBM with `0.0` forward/backward diff).
  2. Exact FP32 `reduce_scatter_tensor(..., op=AVG)` -> local FP32 PolarExpress-NorMuonH (`norm_preserving`) ->
     async `act_dtype` `all_gather_into_tensor` -> zero-cast `torch._foreach_copy_` into `p.data`.
  3. 8x ZeRO-1 Sharded Global-Frobenius `AdamH` on `lm_head` (`lr = muon_lr`, `betas=(0.9, 0.98)`, `eps=1e-20`) with:
     - Co-contracting `RowEq-AdamH(0.15)` (`r0_eff = r0_priv * fball_head_scale`) on token-private `:D//2` slice,
     - `u_raw_sq` tangent step-size normalization so `RowEq` never dilutes `alpha = lr * ||W||_F / ||u_raw||_F`,
     - `FBall-Head(0.85)` analytical WSD LR-integral Frobenius ball contraction,
     - Single 4-scalar FP64 `all_reduce` exact sphere retraction + `DualSurface` (`LEX.fold_surface_rows_`).
  4. Zero-copy flat `adam_flat_buf` (`embed.weight` + 1D/3D params) with 2-slice global norm clip + `AdamC(emb_wd)`.
  5. Sharded ZeRO-1 `SWA` (`plain_swa`, `sph_swa`), `Power-EMA` (`sph_pema`), and `half_pema` (`0.5*final + 0.5*pema`).
"""
from collections import defaultdict
import os
import sys

import torch
import torch.distributed as dist

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import lexical as LEX


_PE_COEFFS = (
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
)


def polar_express_fp32(G: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """5-step FP32 PolarExpress orthogonalization on batched `[M_local, r, c]` with `r <= c`."""
    X = G.float()
    X = X / (torch.linalg.matrix_norm(X, keepdim=True) * 1.02 + eps)
    for a, b, c in _PE_COEFFS:
        S = X @ X.mT
        X = a * X + (b * S + c * (S @ S)) @ X
    return X


def norm_preserving(P: torch.Tensor, U: torch.Tensor, lr: torch.Tensor) -> torch.Tensor:
    """Exact Levanter Frobenius-sphere retraction `P - lr * (||P||_F / ||U||_F) * U` projected back to `||P||_F`."""
    pn = torch.linalg.matrix_norm(P, keepdim=True)
    un = torch.linalg.matrix_norm(U, keepdim=True).clamp(min=1e-10)
    newp = P - lr * U * (pn / un)
    return newp / torch.linalg.matrix_norm(newp, keepdim=True).clamp(min=1e-10) * pn


def _muon_shard_step_row(
    w_sh: torch.Tensor,
    g_raw_sh: torch.Tensor,
    m1_sh: torch.Tensor,
    m2_sh: torch.Tensor,
    valid_mask: torch.Tensor,
    clip_coef: torch.Tensor,
    mom: torch.Tensor,
    lr_t: torch.Tensor,
    v_alpha: torch.Tensor,
    bc2: torch.Tensor,
    act_dtype: torch.dtype,
) -> torch.Tensor:
    """True-Axis NorMuonH shard step for square canonical buckets (`r == c`, `v_dim = -1`)."""
    g_sh = g_raw_sh.float() * clip_coef
    m1_sh.mul_(mom).add_(g_sh)
    u_sh = g_sh + mom * m1_sh
    O = polar_express_fp32(u_sh)
    v_mean = O.square().mean(dim=-1, keepdim=True)
    m2_sh.lerp_(v_mean, v_alpha)
    v_hat = m2_sh / bc2
    O_eq = O * v_hat.clamp(min=1e-12).rsqrt()
    w_proj = norm_preserving(w_sh, O_eq, lr_t)
    w_sh.copy_(torch.where(valid_mask, w_proj, w_sh))
    return w_sh.to(act_dtype)


def _muon_shard_step_col(
    w_sh: torch.Tensor,
    g_raw_sh: torch.Tensor,
    m1_sh: torch.Tensor,
    m2_sh: torch.Tensor,
    valid_mask: torch.Tensor,
    clip_coef: torch.Tensor,
    mom: torch.Tensor,
    lr_t: torch.Tensor,
    v_alpha: torch.Tensor,
    bc2: torch.Tensor,
    act_dtype: torch.dtype,
) -> torch.Tensor:
    """True-Axis NorMuonH shard step for rectangular `r < c` canonical buckets (`v_dim = -2`)."""
    g_sh = g_raw_sh.float() * clip_coef
    m1_sh.mul_(mom).add_(g_sh)
    u_sh = g_sh + mom * m1_sh
    O = polar_express_fp32(u_sh)
    v_mean = O.square().mean(dim=-2, keepdim=True)
    m2_sh.lerp_(v_mean, v_alpha)
    v_hat = m2_sh / bc2
    O_eq = O * v_hat.clamp(min=1e-12).rsqrt()
    w_proj = norm_preserving(w_sh, O_eq, lr_t)
    w_sh.copy_(torch.where(valid_mask, w_proj, w_sh))
    return w_sh.to(act_dtype)


def _adamh_sharded_part1_impl(
    w_sh: torch.Tensor,
    g_sh: torch.Tensor,
    m_sh: torch.Tensor,
    v_sh: torch.Tensor,
    clip_coef: torch.Tensor,
    b1: float,
    one_m_b2: torch.Tensor,
    bc1: torch.Tensor,
    bc2: torch.Tensor,
    eps: float,
    row_eq_scale: float,
    r0_priv: torch.Tensor,
    head_scale_t: torch.Tensor,
    s_eq: int,
    valid_mask: torch.Tensor,
):
    """Sharded AdamH part 1: updates `(m_sh, v_sh)`, applies co-scaled `RowEq-AdamH`, returns 4 FP64 inner products."""
    gf = g_sh.float() * clip_coef
    m_sh.lerp_(gf, 1.0 - b1)
    v_sh.lerp_(gf * gf, one_m_b2)
    u_sh = (m_sh / bc1) / ((v_sh / bc2).sqrt() + eps)
    u_raw_sq = u_sh.double().square().sum()
    if row_eq_scale > 0.0 and s_eq > 0:
        w_priv = w_sh[:, :s_eq]
        r_row = w_priv.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        r0_eff = r0_priv * head_scale_t
        coef = row_eq_scale * (1.0 - (r0_eff / r_row))
        coef = torch.where(valid_mask, coef, torch.zeros_like(coef))
        u_sh[:, :s_eq].add_(w_priv * coef)
    wf = w_sh.double()
    uf = u_sh.double()
    scalars = torch.stack((uf.square().sum(), (wf * uf).sum(), wf.square().sum(), u_raw_sq))
    return u_sh, scalars


def _adamh_sharded_part2_impl(
    w_sh: torch.Tensor,
    u_sh: torch.Tensor,
    scalars_tot: torch.Tensor,
    lr_t: torch.Tensor,
    tgt_r_t: torch.Tensor,
    act_dtype: torch.dtype,
) -> torch.Tensor:
    """Sharded AdamH part 2: exact global FP64 Frobenius retraction onto `tgt_r_t` (if > 0) or current `||W||_F`."""
    u_sq = scalars_tot[0]
    wu_dot = scalars_tot[1]
    w_sq = scalars_tot[2]
    u_raw_sq = scalars_tot[3]
    pn = w_sq.clamp(min=1e-24).sqrt()
    un = u_raw_sq.clamp(min=1e-20).sqrt()
    alpha = lr_t.double() * pn / un
    new_sq = (w_sq - 2.0 * alpha * wu_dot + alpha * alpha * u_sq).clamp(min=1e-24)
    tgt_r = torch.where(tgt_r_t > 0.0, tgt_r_t.double(), pn)
    scale = (tgt_r / new_sq.sqrt()).float()
    alpha_f = alpha.float()
    w_new = (w_sh - alpha_f * u_sh) * scale
    w_sh.copy_(w_new)
    return w_new.to(act_dtype)


_MUON_ROW = _muon_shard_step_row
_MUON_COL = _muon_shard_step_col
_ADAMH_P1 = _adamh_sharded_part1_impl
_ADAMH_P2 = _adamh_sharded_part2_impl


def compile_optim_kernels():
    global _MUON_ROW, _MUON_COL, _ADAMH_P1, _ADAMH_P2
    if not torch.cuda.is_available():
        return
    _MUON_ROW = torch.compile(_muon_shard_step_row, dynamic=False)
    _MUON_COL = torch.compile(_muon_shard_step_col, dynamic=False)
    _ADAMH_P1 = torch.compile(_adamh_sharded_part1_impl, dynamic=False)
    _ADAMH_P2 = torch.compile(_adamh_sharded_part2_impl, dynamic=False)


class ShardedInklingMuonH:
    """8x ZeRO-1 Sharded True-Axis PolarExpress-NorMuonH + RowEq/FBall Global-AdamH + DualSurface + SWA/PEMA."""

    def __init__(
        self,
        model,
        world_size: int = 1,
        rank: int = 0,
        device=None,
        muon_lr: float = 0.0142,
        adam_lr: float = 0.0056,
        muon_beta1: float = 0.95,
        muon_beta2: float = 0.95,
        adam_betas=(0.9, 0.98),
        head_eps: float = 1e-20,
        adam_eps: float = 1e-8,
        max_grad_norm: float = 1.0,
        mom_warm_steps: int = 200,
        horizon_b2: bool = True,
        emb_wd: float = 0.04,
        head_surface_rows: torch.Tensor | None = None,
        head_row_eq: float = 0.15,
        head_valid_vocab: torch.Tensor | None = None,
        x0_gate_lr_mult: float = 3.0,
        holo_gate_lr_mult: float = 2.0,
    ):
        self.model = model
        self.ws = max(1, int(world_size))
        self.rank = int(rank)
        self.dev = device if device is not None else next(model.parameters()).device
        self.act_dtype = torch.bfloat16
        self.dist_on = (self.ws > 1) and dist.is_available() and dist.is_initialized()
        self.is_nccl = self.dist_on and (dist.get_backend() == "nccl")

        self.m_target = float(muon_beta1)
        self.muon_b2 = float(muon_beta2)
        self.adam_b1, self.adam_b2 = float(adam_betas[0]), float(adam_betas[1])
        self.head_eps = float(head_eps)
        self.adam_eps = float(adam_eps)
        self.mgn = float(max_grad_norm)
        self.mom_warm_steps = int(mom_warm_steps)
        self.horizon_b2 = bool(horizon_b2)
        self.emb_wd = float(emb_wd)
        self.adam_lr_peak = max(1e-8, float(adam_lr))
        self.x0_gate_lr_mult = float(x0_gate_lr_mult)
        self.holo_gate_lr_mult = float(holo_gate_lr_mult)
        x0_g = getattr(model, "x0_mlp_gates", None)
        self._x0_gate_param_ids = {id(x0_g)} if x0_g is not None else set()
        self._holo_gate_param_ids = {
            id(p) for n, p in model.named_parameters() if p.ndim != 2 and n.endswith("holo_gate")
        }

        self.step_num = 0
        self.cum_b1 = 1.0
        self.cum_b2_head = 1.0
        self.cum_b2_muon = 1.0

        pin_sched = (self.dev.type == "cuda")
        self._sched_cpu = torch.zeros(9, dtype=torch.float32, pin_memory=pin_sched)
        self._sched_gpu = torch.zeros(9, dtype=torch.float32, device=self.dev)

        # 1. Canonical `(min(r, c), max(r, c))` MuonH buckets over all 2D matrices in `model.layers` (+ optional `model.ve_projs`)
        self.muon_params = [p for blk in model.layers for _, p in blk.named_parameters() if p.ndim == 2]
        if getattr(model, "ve_projs", None) is not None:
            self.muon_params.extend(p for _, p in model.ve_projs.named_parameters() if p.ndim == 2)
        by_canon = defaultdict(list)
        for p in self.muon_params:
            r0, c0 = p.shape
            by_canon[(min(r0, c0), max(r0, c0))].append(p)

        self.buckets = []
        for (r, c), plist in sorted(by_canon.items()):
            cnt = len(plist)
            pad_cnt = ((cnt + self.ws - 1) // self.ws) * self.ws
            loc = pad_cnt // self.ws
            lo, hi = self.rank * loc, (self.rank + 1) * loc
            is_trans = [(p.shape[0] > p.shape[1]) for p in plist]
            direct_plist = [p for p, tr in zip(plist, is_trans) if not tr]
            trans_plist = [p for p, tr in zip(plist, is_trans) if tr]
            direct_idx = [i for i, tr in enumerate(is_trans) if not tr]
            trans_idx = [i for i, tr in enumerate(is_trans) if tr]

            full_init = torch.zeros((pad_cnt, r, c), dtype=torch.float32, device=self.dev)
            valid = torch.zeros((pad_cnt, 1, 1), dtype=torch.bool, device=self.dev)
            for idx, (p, tr) in enumerate(zip(plist, is_trans)):
                full_init[idx].copy_(p.detach().float().t() if tr else p.detach().float())
                valid[idx, 0, 0] = True
            for idx in range(cnt, pad_cnt):
                full_init[idx].copy_(full_init[0])

            w_sh = full_init[lo:hi].clone()
            valid_sh = valid[lo:hi].clone()
            v_shape = (loc, 1, c) if r < c else (loc, r, 1)
            b_act_dt = torch.float32 if r <= 16 else self.act_dtype
            ag_act = full_init.to(b_act_dt).contiguous()
            del full_init, valid
            self.buckets.append(dict(
                plist=plist,
                is_trans=is_trans,
                direct_plist=direct_plist,
                trans_plist=trans_plist,
                direct_idx=direct_idx,
                trans_idx=trans_idx,
                cnt=cnt,
                pad_cnt=pad_cnt,
                loc=loc,
                r=r,
                c=c,
                is_col=(r < c),
                act_dt=b_act_dt,
                w_sh=w_sh,
                valid_sh=valid_sh,
                valid_f_sh=valid_sh.to(torch.float32),
                m1_sh=torch.zeros_like(w_sh),
                m2_sh=torch.zeros(v_shape, dtype=torch.float32, device=self.dev),
                g_full=torch.zeros((pad_cnt, r, c), dtype=torch.float32, device=self.dev),
                g_sh=torch.zeros_like(w_sh),
                ag_act=ag_act,
            ))

        # Store active 2D trunk leaves directly in `b["act_dt"]` (keeping tiny `r<=16` `rel_proj` in FP32 per `sr-63`)
        for b in self.buckets:
            if b["act_dt"] != torch.float32:
                ag = b["ag_act"]
                for p, i in zip(b["direct_plist"], b["direct_idx"]):
                    p.data = ag[i].clone()
                for p, i in zip(b["trans_plist"], b["trans_idx"]):
                    p.data = ag[i].t().contiguous()

        # 2. ZeRO-1 Sharded Global-Frobenius AdamH on `lm_head` (`[V, D]`) + RowEq + FBall + DualSurface
        self.head = model.lm_head.weight
        V, D = self.head.shape
        self.head_vocab = V
        self.v_loc = (V + self.ws - 1) // self.ws
        self.head_vocab_pad = self.v_loc * self.ws
        h_lo = self.rank * self.v_loc
        h_hi = min(V, h_lo + self.v_loc)
        self.h_lo, self.h_hi = h_lo, h_hi
        self.h_valid_rows = max(0, h_hi - h_lo)

        self.head_sh = torch.zeros((self.v_loc, D), dtype=torch.float32, device=self.dev)
        if self.h_valid_rows > 0:
            self.head_sh[:self.h_valid_rows].copy_(self.head.detach().float()[h_lo:h_hi])
        self.head_m_sh = torch.zeros_like(self.head_sh)
        self.head_v_sh = torch.zeros_like(self.head_sh)
        self.head_g_sh = torch.zeros_like(self.head_sh)
        self.g_head_sh = self.head_g_sh

        self.head_surface_rows = (
            head_surface_rows.to(device=self.dev, dtype=torch.long) if head_surface_rows is not None else None
        )
        self.head_act_pad = torch.zeros((self.head_vocab_pad, D), dtype=self.act_dtype, device=self.dev)
        init_h_comp = (
            LEX.compose_vocab(self.head.detach(), self.head_surface_rows)
            if self.head_surface_rows is not None
            else self.head.detach()
        )
        self.head_act_pad[:V].copy_(init_h_comp.to(self.act_dtype))
        self.head_act = self.head_act_pad[:V]
        self.head_r0_norm = float(self.head.detach().float().norm().item())

        self.head_row_eq_scale = max(0.0, float(head_row_eq))
        self.head_priv_dim = (D // 2) if (self.head_surface_rows is not None) else D
        hv_pad = torch.zeros((self.v_loc, 1), dtype=torch.bool, device=self.dev)
        if self.h_valid_rows > 0:
            if head_valid_vocab is not None:
                hv_pad[:self.h_valid_rows, 0] = head_valid_vocab.to(device=self.dev, dtype=torch.bool)[h_lo:h_hi]
            else:
                hv_pad[:self.h_valid_rows, 0] = (
                    self.head_sh[:self.h_valid_rows, :self.head_priv_dim].abs().amax(dim=1) > 0.0
                )
        self.head_valid_mask = hv_pad
        self._compute_head_r0_priv()

        # 3. Zero-copy flat `adam_flat_buf` for `embed.weight` + non-2D params (`norms`, `sconv`, `scales`, `queries`)
        self.emb = model.embed.weight
        self.non_2d = [p for p in model.parameters() if p.ndim != 2]
        self.replicated_params = [self.emb, *self.non_2d]
        self.adam_flat_numel = sum(p.numel() for p in self.replicated_params)
        self.adam_flat_buf = torch.zeros(self.adam_flat_numel, dtype=torch.float32, device=self.dev)
        self._adam_flat_views = []
        off = 0
        for p in self.replicated_params:
            n = p.numel()
            fv = self.adam_flat_buf[off:off + n].view_as(p)
            self._adam_flat_views.append(fv)
            p.grad = fv
            off += n
        emb_n = self.emb.numel()
        self._adam_clip_slices = [self.adam_flat_buf[:emb_n], self.adam_flat_buf[emb_n:]]
        self._init_adam()

        n_all = sum(p.numel() for p in model.parameters())
        assert sum(p.numel() for p in self.muon_params + [self.head] + self.replicated_params) == n_all, (
            "Parameter accounting mismatch in ShardedInklingMuonH!"
        )

        # 4. Sharded SWA + Power-EMA state (lazily allocated)
        self.swa_count = 0
        self._swa_muon = None
        self._swa_head = None
        self._swa_adam = None
        self.pema_count = 0
        self._pema_muon = None
        self._pema_head = None
        self._pema_adam = None
        self._final_adam_backup = None
        self._final_muon_norms = None
        self._final_head_norm = None

    def _init_adam(self):
        special_ids = self._x0_gate_param_ids | self._holo_gate_param_ids
        base_p = [p for p in self.replicated_params if id(p) not in special_ids]
        x0_p = [p for p in self.replicated_params if id(p) in self._x0_gate_param_ids]
        holo_p = [p for p in self.replicated_params if id(p) in self._holo_gate_param_ids]
        groups = []
        if base_p:
            groups.append({"params": base_p, "lr": 0.0, "lr_scale": 1.0})
        if x0_p:
            groups.append({"params": x0_p, "lr": 0.0, "lr_scale": self.x0_gate_lr_mult})
        if holo_p:
            groups.append({"params": holo_p, "lr": 0.0, "lr_scale": self.holo_gate_lr_mult})
        if not groups:
            groups = [{"params": self.replicated_params, "lr": 0.0, "lr_scale": 1.0}]
        self.adam = torch.optim.Adam(
            groups,
            lr=0.0,
            betas=(self.adam_b1, self.adam_b2),
            eps=self.adam_eps,
            weight_decay=0.0,
            fused=(self.dev.type == "cuda"),
        )

    @torch.no_grad()
    def _compute_head_r0_priv(self):
        priv_norms = self.head_sh[:, :self.head_priv_dim].norm(dim=1, keepdim=True)
        vm_f = self.head_valid_mask.to(torch.float32)
        stats_r0 = torch.stack(((priv_norms * vm_f).sum(), vm_f.sum()))
        if self.dist_on:
            dist.all_reduce(stats_r0, op=dist.ReduceOp.SUM)
        self.head_r0_priv = (stats_r0[0] / stats_r0[1].clamp(min=1.0)).clamp(min=1e-8)

    @torch.no_grad()
    def zero_grad(self):
        for p in self.muon_params:
            p.grad = None
        self.head.grad = None
        self.adam_flat_buf.zero_()
        for fv, p in zip(self._adam_flat_views, self.replicated_params):
            if p.grad is not fv:
                p.grad = fv

    @torch.no_grad()
    def warmup_compiled_helpers(self):
        """Non-mutating smoke/compile warmup of `_MUON_ROW`, `_MUON_COL`, `_ADAMH_P1`, `_ADAMH_P2` (`RECENT_FAILURES` N1)."""
        one = torch.ones((), dtype=torch.float32, device=self.dev)
        zero = torch.zeros((), dtype=torch.float32, device=self.dev)
        mom_w = torch.tensor(0.95, dtype=torch.float32, device=self.dev)
        va_w = torch.tensor(0.05, dtype=torch.float32, device=self.dev)
        for b in self.buckets:
            fn = _MUON_COL if b["is_col"] else _MUON_ROW
            out_b = fn(
                b["w_sh"].clone(),
                b["g_sh"].clone(),
                b["m1_sh"].clone(),
                b["m2_sh"].clone(),
                b["valid_sh"],
                one,
                mom_w,
                zero,
                va_w,
                one,
                b["act_dt"],
            )
            assert out_b.dtype == b["act_dt"] and out_b.shape == b["w_sh"].shape
        u_h, sc_h = _ADAMH_P1(
            self.head_sh.clone(),
            self.head_g_sh.clone(),
            self.head_m_sh.clone(),
            self.head_v_sh.clone(),
            one,
            self.adam_b1,
            va_w,
            one,
            one,
            self.head_eps,
            self.head_row_eq_scale,
            self.head_r0_priv,
            one,
            self.head_priv_dim,
            self.head_valid_mask,
        )
        out_h = _ADAMH_P2(self.head_sh.clone(), u_h, sc_h, zero, zero, self.act_dtype)
        assert out_h.dtype == self.act_dtype and out_h.shape == self.head_sh.shape

    @torch.no_grad()
    def reset_from_model(self):
        """Reset optimizer step, moments, and FP32 shards cleanly from current `model` after unclocked preflight."""
        self.step_num = 0
        self.cum_b1 = 1.0
        self.cum_b2_head = 1.0
        self.cum_b2_muon = 1.0
        for b in self.buckets:
            loc = b["loc"]
            lo, hi = self.rank * loc, (self.rank + 1) * loc
            full_init = torch.zeros((b["pad_cnt"], b["r"], b["c"]), dtype=torch.float32, device=self.dev)
            for idx, (p, tr) in enumerate(zip(b["plist"], b["is_trans"])):
                full_init[idx].copy_(p.detach().float().t() if tr else p.detach().float())
            for idx in range(b["cnt"], b["pad_cnt"]):
                full_init[idx].copy_(full_init[0])
            b["w_sh"].copy_(full_init[lo:hi])
            b["m1_sh"].zero_()
            b["m2_sh"].zero_()
            b["g_sh"].zero_()
            b["ag_act"].copy_(full_init.to(b["act_dt"]))
            ag = b["ag_act"]
            for p, i in zip(b["direct_plist"], b["direct_idx"]):
                p.data = ag[i].clone()
            for p, i in zip(b["trans_plist"], b["trans_idx"]):
                p.data = ag[i].t().contiguous()
            del full_init

        self.head_sh.zero_()
        if self.h_valid_rows > 0:
            self.head_sh[:self.h_valid_rows].copy_(self.head.detach().float()[self.h_lo:self.h_hi])
        self.head_m_sh.zero_()
        self.head_v_sh.zero_()
        self.head_g_sh.zero_()
        self.head_act_pad.zero_()
        init_h_comp = (
            LEX.compose_vocab(self.head.detach(), self.head_surface_rows)
            if self.head_surface_rows is not None
            else self.head.detach()
        )
        self.head_act_pad[:self.head_vocab].copy_(init_h_comp.to(self.act_dtype))
        self.head_r0_norm = float(self.head.detach().float().norm().item())
        self._compute_head_r0_priv()

        self._init_adam()
        self.zero_grad()
        self.swa_count = 0
        self._swa_muon = None
        self._swa_head = None
        self._swa_adam = None
        self.pema_count = 0
        self._pema_muon = None
        self._pema_head = None
        self._pema_adam = None
        self._final_adam_backup = None
        self._final_muon_norms = None
        self._final_head_norm = None

    @torch.no_grad()
    def step(
        self,
        muon_lr: float,
        adam_lr: float,
        head_grad_override: torch.Tensor | None = None,
        fball_head_scale: float = 1.0,
        head_grad_ready: bool = False,
        head_works: list | None = None,
        mom_cd_frac: float = 0.0,
        batch_mult: float = 1.0,
        log_gnorms: bool = False,
    ) -> dict:
        self.step_num += 1
        eff_pow = max(0.25, float(batch_mult)) if self.horizon_b2 else 1.0
        b2_head_eff = self.adam_b2 ** eff_pow
        b2_muon_eff = self.muon_b2 ** eff_pow
        self.cum_b1 *= self.adam_b1
        self.cum_b2_head *= b2_head_eff
        self.cum_b2_muon *= b2_muon_eff

        cool_m = self.m_target - (self.m_target - 0.85) * max(0.0, min(1.0, float(mom_cd_frac)))
        w_t = min(1.0, float(self.step_num) / max(1.0, float(self.mom_warm_steps)))
        mom_val = (1.0 - w_t) * 0.85 + w_t * cool_m
        hs_val = float(fball_head_scale) if float(fball_head_scale) > 0.0 else 1.0
        tgt_r_val = (self.head_r0_norm * hs_val) if (0.0 < hs_val < 1.0) else 0.0

        self._sched_cpu[0] = float(muon_lr)
        self._sched_cpu[1] = float(mom_val)
        self._sched_cpu[2] = float(1.0 - b2_muon_eff)
        self._sched_cpu[3] = float(max(1e-8, 1.0 - self.cum_b2_muon))
        self._sched_cpu[4] = float(1.0 - b2_head_eff)
        self._sched_cpu[5] = float(max(1e-8, 1.0 - self.cum_b1))
        self._sched_cpu[6] = float(max(1e-8, 1.0 - self.cum_b2_head))
        self._sched_cpu[7] = float(tgt_r_val)
        self._sched_cpu[8] = float(hs_val)
        self._sched_gpu.copy_(self._sched_cpu, non_blocking=True)

        lr_t = self._sched_gpu[0]
        mom_t = self._sched_gpu[1]
        v_alpha_muon = self._sched_gpu[2]
        bc2_muon = self._sched_gpu[3]
        one_m_b2_h = self._sched_gpu[4]
        bc1_h = self._sched_gpu[5]
        bc2_h = self._sched_gpu[6]
        tgt_r_t = self._sched_gpu[7]
        head_scale_t = self._sched_gpu[8]

        # Phase A1: Zero-copy flat Adam async all_reduce (`embed.weight` + non-2D params)
        for fv, p in zip(self._adam_flat_views, self.replicated_params):
            if p.grad is not fv:
                if p.grad is not None:
                    fv.copy_(p.grad)
                p.grad = fv
        adam_work = dist.all_reduce(self.adam_flat_buf, op=dist.ReduceOp.AVG, async_op=True) if self.dist_on else None

        # Phase A2: Pack 2D trunk grads into canonical FP32 buckets & launch async `reduce_scatter_tensor`
        rs_works = []
        for b in self.buckets:
            gf = b["g_full"]
            if b["pad_cnt"] != b["cnt"]:
                gf.zero_()
            d_pl, d_ix = b["direct_plist"], b["direct_idx"]
            t_pl, t_ix = b["trans_plist"], b["trans_idx"]
            if d_pl:
                d_grads = [
                    p.grad.float() if p.grad is not None else torch.zeros((b["r"], b["c"]), dtype=torch.float32, device=self.dev)
                    for p in d_pl
                ]
                torch._foreach_copy_([gf[i] for i in d_ix], d_grads)
            if t_pl:
                t_grads = [
                    p.grad.t().float() if p.grad is not None else torch.zeros((b["r"], b["c"]), dtype=torch.float32, device=self.dev)
                    for p in t_pl
                ]
                torch._foreach_copy_([gf[i] for i in t_ix], t_grads)
            if self.is_nccl:
                rs_works.append(dist.reduce_scatter_tensor(b["g_sh"], gf, op=dist.ReduceOp.AVG, async_op=True))
            elif self.dist_on:
                dist.all_reduce(gf, op=dist.ReduceOp.AVG)
                b["g_sh"].copy_(gf[self.rank * b["loc"]:(self.rank + 1) * b["loc"]])
            else:
                b["g_sh"].copy_(gf[:b["loc"]])

        # Phase B: Overlap Window #1 — Run 8x-sharded `lm_head` Global-Frobenius AdamH while Muon RS & Adam AR fly
        if head_grad_ready:
            head_rs_work = None
            if head_works:
                for hw in head_works:
                    hw.wait()
                head_works.clear()
            if self.dist_on and (not self.is_nccl) and head_grad_override is not None:
                self.head_g_sh.zero_()
                if self.h_valid_rows > 0:
                    self.head_g_sh[:self.h_valid_rows].copy_(head_grad_override[self.h_lo:self.h_hi])
            elif (not self.dist_on) and head_grad_override is not None and head_grad_override.data_ptr() != self.head_g_sh.data_ptr():
                self.head_g_sh[:self.head_vocab].copy_(head_grad_override[:self.head_vocab])
        else:
            hg_src = head_grad_override if head_grad_override is not None else self.head.grad
            hg_pad = torch.zeros((self.head_vocab_pad, self.head.shape[1]), dtype=torch.float32, device=self.dev)
            if hg_src is not None:
                hg_pad[:self.head_vocab].copy_(hg_src.float())
            if self.is_nccl:
                head_rs_work = dist.reduce_scatter_tensor(self.head_g_sh, hg_pad, op=dist.ReduceOp.AVG, async_op=True)
            elif self.dist_on:
                dist.all_reduce(hg_pad, op=dist.ReduceOp.AVG)
                self.head_g_sh.copy_(hg_pad[self.rank * self.v_loc:(self.rank + 1) * self.v_loc])
                head_rs_work = None
            else:
                self.head_g_sh.copy_(hg_pad)
                head_rs_work = None

        if head_rs_work is not None:
            head_rs_work.wait()
        if self.h_valid_rows < self.v_loc:
            self.head_g_sh[self.h_valid_rows:].zero_()

        sq_head = self.head_g_sh.float().square().sum()
        if self.dist_on:
            dist.all_reduce(sq_head, op=dist.ReduceOp.SUM)
        gnorm_head = sq_head.sqrt()
        clip_head = torch.clamp(self.mgn / gnorm_head.clamp(min=1e-12), max=1.0)

        u_head_sh, head_scalars = _ADAMH_P1(
            self.head_sh,
            self.head_g_sh,
            self.head_m_sh,
            self.head_v_sh,
            clip_head,
            self.adam_b1,
            one_m_b2_h,
            bc1_h,
            bc2_h,
            self.head_eps,
            self.head_row_eq_scale,
            self.head_r0_priv,
            head_scale_t,
            self.head_priv_dim,
            self.head_valid_mask,
        )
        head_sc_work = dist.all_reduce(head_scalars, op=dist.ReduceOp.SUM, async_op=True) if self.dist_on else None

        # Phase C: Wait for Muon `reduce_scatter` + compute exact global `gnorm_muon` + clip
        for wk in rs_works:
            wk.wait()
        sq_muon = torch.zeros((), dtype=torch.float32, device=self.dev)
        for b in self.buckets:
            gm = b["g_sh"].float()
            if b["pad_cnt"] != b["cnt"]:
                gm = gm * b["valid_f_sh"]
            sq_muon = sq_muon + gm.square().sum()
        if self.dist_on:
            dist.all_reduce(sq_muon, op=dist.ReduceOp.SUM)
        gnorm_muon = sq_muon.sqrt()
        clip_muon = torch.clamp(self.mgn / gnorm_muon.clamp(min=1e-12), max=1.0)

        # Phase D: Finish `lm_head` AdamH Part 2 (`lr = lr_t = muon_lr`) + launch async `all_gather`
        ag_works = []
        ag_srcs = []
        if head_sc_work is not None:
            head_sc_work.wait()
        head_act_sh = _ADAMH_P2(
            self.head_sh, u_head_sh, head_scalars, lr_t, tgt_r_t, self.act_dtype
        ).contiguous()
        if self.is_nccl:
            ag_srcs.append(head_act_sh)
            ag_works.append(dist.all_gather_into_tensor(self.head_act_pad, head_act_sh, async_op=True))
        elif self.dist_on:
            dist.all_gather(list(self.head_act_pad.chunk(self.ws, dim=0)), head_act_sh)
        else:
            self.head_act_pad.copy_(head_act_sh)

        # Phase E: True-Axis PolarExpress-NorMuonH across canonical shape buckets + async `all_gather`
        for b in self.buckets:
            fn = _MUON_COL if b["is_col"] else _MUON_ROW
            w_act_sh = fn(
                b["w_sh"],
                b["g_sh"],
                b["m1_sh"],
                b["m2_sh"],
                b["valid_sh"],
                clip_muon,
                mom_t,
                lr_t,
                v_alpha_muon,
                bc2_muon,
                b["act_dt"],
            ).contiguous()
            if self.is_nccl:
                ag_srcs.append(w_act_sh)
                ag_works.append(dist.all_gather_into_tensor(b["ag_act"], w_act_sh, async_op=True))
            elif self.dist_on:
                dist.all_gather(list(b["ag_act"].chunk(self.ws, dim=0)), w_act_sh)
            else:
                b["ag_act"].copy_(w_act_sh)

        # Phase F: Overlap Window #2 — 2-slice `(emb, non_2d)` global clip + `AdamC(emb_wd)` + fused Adam
        if adam_work is not None:
            adam_work.wait()
        clip_norms = torch._foreach_norm(self._adam_clip_slices)
        for sl, n in zip(self._adam_clip_slices, clip_norms):
            sl.mul_(torch.clamp(self.mgn / n.clamp(min=1e-12), max=1.0))

        if self.emb_wd > 0.0 and float(adam_lr) > 0.0:
            wd_c = self.emb_wd * min(1.0, float(adam_lr) / self.adam_lr_peak)
            self.emb.mul_(max(0.0, 1.0 - float(adam_lr) * wd_c))
        for grp in self.adam.param_groups:
            grp["lr"] = float(adam_lr) * float(grp.get("lr_scale", 1.0))
            grp["betas"] = (self.adam_b1, b2_head_eff)
        self.adam.step()

        # Phase G: Zero-cast unpack gathered `act_dtype` trunk weights into `p.data` & compose `DualSurface`
        for w in ag_works:
            w.wait()
        for b in self.buckets:
            ag = b["ag_act"]
            d_pl, d_ix = b["direct_plist"], b["direct_idx"]
            t_pl, t_ix = b["trans_plist"], b["trans_idx"]
            if d_pl:
                torch._foreach_copy_([p.data for p in d_pl], [ag[i] for i in d_ix])
            if t_pl:
                torch._foreach_copy_([p.data for p in t_pl], [ag[i].t() for i in t_ix])
        self.head.data.copy_(self.head_act)
        if self.head_surface_rows is not None:
            LEX.fold_surface_rows_(self.head_act, self.head_surface_rows)

        if log_gnorms:
            return {
                "gnorm_muon": float(gnorm_muon.item()),
                "gnorm_head": float(gnorm_head.item()),
                "gnorm_emb": float(clip_norms[0].item()),
                "gnorm_adam": float(clip_norms[1].item()),
            }
        return {}

    @torch.no_grad()
    def sync_fp32_to_model(self):
        """Gather exact un-quantized FP32 master shards into `model` (restoring `p.data` to FP32) + cache norms."""
        for b in self.buckets:
            if self.is_nccl:
                full = torch.empty((b["pad_cnt"], b["r"], b["c"]), dtype=torch.float32, device=self.dev)
                dist.all_gather_into_tensor(full, b["w_sh"])
            elif self.dist_on:
                full = torch.empty((b["pad_cnt"], b["r"], b["c"]), dtype=torch.float32, device=self.dev)
                dist.all_gather(list(full.chunk(self.ws, dim=0)), b["w_sh"])
            else:
                full = b["w_sh"]
            for idx, (p, tr) in enumerate(zip(b["plist"], b["is_trans"])):
                mat = full[idx].t().contiguous() if tr else full[idx].clone()
                p.data = mat

        if self.is_nccl:
            h_full = torch.empty((self.head_vocab_pad, self.head.shape[1]), dtype=torch.float32, device=self.dev)
            dist.all_gather_into_tensor(h_full, self.head_sh)
            self.head.data.copy_(h_full[:self.head_vocab])
        elif self.dist_on:
            h_full = torch.empty((self.head_vocab_pad, self.head.shape[1]), dtype=torch.float32, device=self.dev)
            dist.all_gather(list(h_full.chunk(self.ws, dim=0)), self.head_sh)
            self.head.data.copy_(h_full[:self.head_vocab])
        else:
            self.head.data.copy_(self.head_sh[:self.head_vocab])

        h_comp = (
            LEX.compose_vocab(self.head.data, self.head_surface_rows)
            if self.head_surface_rows is not None
            else self.head.data
        )
        self.head_act.copy_(h_comp.to(self.act_dtype))

        self._final_muon_norms = [float(p.data.float().norm().item()) for p in self.muon_params]
        self._final_head_norm = float(self.head.data.float().norm().item())
        self._final_adam_backup = [p.data.float().clone() for p in self.replicated_params]

    @torch.no_grad()
    def update_swa(self):
        if self._swa_muon is None:
            self._swa_muon = [torch.zeros_like(b["w_sh"]) for b in self.buckets]
            self._swa_head = torch.zeros_like(self.head_sh)
            self._swa_adam = [torch.zeros_like(p, dtype=torch.float32) for p in self.replicated_params]
        self.swa_count += 1
        alpha = 1.0 / float(self.swa_count)
        for sw, b in zip(self._swa_muon, self.buckets):
            sw.lerp_(b["w_sh"], alpha)
        self._swa_head.lerp_(self.head_sh, alpha)
        for sw, p in zip(self._swa_adam, self.replicated_params):
            sw.lerp_(p.data.float(), alpha)

    @torch.no_grad()
    def update_pema(self, gamma: float = 6.94):
        """Post-hoc Power-EMA (`(gamma + 1) / (t + 1)` at `t = pema_count`) over sharded FP32 master weights."""
        if self._pema_muon is None:
            self._pema_muon = [b["w_sh"].clone() for b in self.buckets]
            self._pema_head = self.head_sh.clone()
            self._pema_adam = [p.data.float().clone() for p in self.replicated_params]
            self.pema_count = 1
            return
        self.pema_count += 1
        alpha = min(1.0, (float(gamma) + 1.0) / float(self.pema_count + 1))
        for pw, b in zip(self._pema_muon, self.buckets):
            pw.lerp_(b["w_sh"], alpha)
        self._pema_head.lerp_(self.head_sh, alpha)
        for pw, p in zip(self._pema_adam, self.replicated_params):
            pw.lerp_(p.data.float(), alpha)

    @torch.no_grad()
    def _gather_avg_to_model(self, avg_muon, avg_head, avg_adam, spherical: bool = False) -> bool:
        if avg_muon is None:
            return False
        if self._final_muon_norms is None:
            self.sync_fp32_to_model()
        norm_by_idx = list(self._final_muon_norms)
        idx_map = {id(p): i for i, p in enumerate(self.muon_params)}
        for sw, b in zip(avg_muon, self.buckets):
            if self.is_nccl:
                full = torch.empty((b["pad_cnt"], b["r"], b["c"]), dtype=torch.float32, device=self.dev)
                dist.all_gather_into_tensor(full, sw)
            elif self.dist_on:
                full = torch.empty((b["pad_cnt"], b["r"], b["c"]), dtype=torch.float32, device=self.dev)
                dist.all_gather(list(full.chunk(self.ws, dim=0)), sw)
            else:
                full = sw
            for idx, (p, tr) in enumerate(zip(b["plist"], b["is_trans"])):
                mat = full[idx].t().contiguous() if tr else full[idx].clone()
                if spherical:
                    tgt = norm_by_idx[idx_map[id(p)]]
                    cur = float(mat.norm().item())
                    if cur > 1e-12 and tgt > 0.0:
                        mat.mul_(tgt / cur)
                p.data = mat

        if self.is_nccl:
            h_full = torch.empty((self.head_vocab_pad, self.head.shape[1]), dtype=torch.float32, device=self.dev)
            dist.all_gather_into_tensor(h_full, avg_head)
            h_mat = h_full[:self.head_vocab].clone()
        elif self.dist_on:
            h_full = torch.empty((self.head_vocab_pad, self.head.shape[1]), dtype=torch.float32, device=self.dev)
            dist.all_gather(list(h_full.chunk(self.ws, dim=0)), avg_head)
            h_mat = h_full[:self.head_vocab].clone()
        else:
            h_mat = avg_head[:self.head_vocab].clone()
        if spherical and self._final_head_norm and self._final_head_norm > 0.0:
            cur_h = float(h_mat.norm().item())
            if cur_h > 1e-12:
                h_mat.mul_(self._final_head_norm / cur_h)
        self.head.data.copy_(h_mat)
        h_comp = (
            LEX.compose_vocab(self.head.data, self.head_surface_rows)
            if self.head_surface_rows is not None
            else self.head.data
        )
        self.head_act.copy_(h_comp.to(self.act_dtype))

        for sw, p in zip(avg_adam, self.replicated_params):
            p.data.copy_(sw)
        return True

    @torch.no_grad()
    def sync_swa_to_model(self, spherical: bool = False) -> bool:
        if self.swa_count <= 0:
            return False
        return self._gather_avg_to_model(self._swa_muon, self._swa_head, self._swa_adam, spherical=spherical)

    @torch.no_grad()
    def sync_pema_to_model(self, spherical: bool = True) -> bool:
        if self.pema_count <= 0:
            return False
        return self._gather_avg_to_model(self._pema_muon, self._pema_head, self._pema_adam, spherical=spherical)

    @torch.no_grad()
    def sync_half_pema_to_model(self, spherical: bool = True) -> bool:
        """Geodesic/spherical midpoint `0.5 * raw_final + 0.5 * pema` projected onto final Frobenius sphere norms."""
        if self.pema_count <= 0 or self._pema_muon is None:
            return False
        if self._final_adam_backup is None:
            self.sync_fp32_to_model()
        half_muon = [0.5 * (b["w_sh"] + pw) for b, pw in zip(self.buckets, self._pema_muon)]
        half_head = 0.5 * (self.head_sh + self._pema_head)
        half_adam = [0.5 * (bak + pa) for bak, pa in zip(self._final_adam_backup, self._pema_adam)]
        return self._gather_avg_to_model(half_muon, half_head, half_adam, spherical=spherical)

    @torch.no_grad()
    def restore_final_to_model(self):
        if self._final_adam_backup is not None:
            for p, bak in zip(self.replicated_params, self._final_adam_backup):
                p.data.copy_(bak)
        self.sync_fp32_to_model()
