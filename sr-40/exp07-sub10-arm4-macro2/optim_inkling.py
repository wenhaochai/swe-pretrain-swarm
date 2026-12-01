"""Owner-Sharded ZeRO-1 True-Axis PE-NorMuonH + Sharded lm_head AdamH + Decoupled-WD Embedding AdamW for Inkling-2.

Design:
  1. MuonH group: ALL 2D projection matrices inside `model.layers` (plus optional 2D `mtp_projs`), grouped by
     orientation-normalized shape `(min(r, c), max(r, c))` so PolarExpress runs batched per shape.
     Each matrix is owned by rank `owner = global_idx % world`.
     Every step:
       - All-reduce (AVG) flat Muon grad buffer across ranks (exact FP32, single NCCL op!) -> global norm clip to `max_grad_norm`.
       - Each rank updates ONLY its owned `1/world` matrices via True-Axis PE-NorMuonH (5-step PolarExpress +
         row/col RMS equalization + exact Frobenius norm-preserving retraction).
       - Broadcasts/all-gathers updated owned matrices back into all ranks' `model` weights (single flat NCCL all_gather
         or owner broadcast per shape bucket).
  2. AdamH group: `model.lm_head.weight` (`[V, D]`) sharded row-wise `[V // world, D]` per rank (`4096 x 1024` at V=32K,
     100% H100 L2-resident!), consuming the pre-backward async FP32 `reduce_scatter_tensor` from `FusedDenseBF16CE`,
     doing exact global FP64 Frobenius sphere retraction, and all-gathering the updated BF16/FP32 weight back to `lm_head`.
  3. AdamW group:
       - Subgroup `emb`: `model.embed.weight` (and `model.surface_emb.weight` if active) with decoupled weight decay `wd_emb`.
       - Subgroup `other`: all 1D/3D parameters (RMSNorm weights, Q/rel scales, AttnRes/message queries, short-conv taps)
         with `weight_decay = 0.0`.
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


def polar_express_fp32(G: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Batched 5-step PolarExpress orthogonalization on G [..., r, c] with r <= c."""
    X = G.float()
    X = X / (torch.linalg.matrix_norm(X, keepdim=True) * 1.02 + eps)
    for a, b, c in PE_COEFFS:
        S = X @ X.mT
        X = a * X + (b * S + c * (S @ S)) @ X
    return X


def norm_preserving(P: torch.Tensor, U: torch.Tensor, lr) -> torch.Tensor:
    pn = torch.linalg.matrix_norm(P, keepdim=True)
    un = torch.linalg.matrix_norm(U, keepdim=True).clamp(min=1e-10)
    newp = P - lr * U * pn / un
    return newp / torch.linalg.matrix_norm(newp, keepdim=True).clamp(min=1e-10) * pn


def _muon_bucket_step(P: torch.Tensor, g: torch.Tensor, buf: torch.Tensor, v_buf: torch.Tensor,
                      mom: float, lr: float, v_alpha: float, bc2: float, v_dim: int,
                      r0: torch.Tensor = None, sw_decay: float = 0.0, fball_scale: float = 1.0):
    """True-Axis PE-NorMuonH (sphere), LR-Integral FBall (sr-33/sr-57), or Muon-SW on canonical [M, r, c]."""
    buf.mul_(mom).add_(g)
    U = g + mom * buf
    O = polar_express_fp32(U)
    v_mean = O.square().mean(dim=v_dim, keepdim=True)
    v_buf.lerp_(v_mean, v_alpha)
    v_hat = v_buf / bc2
    O_eq = O * v_hat.clamp(min=1e-12).rsqrt()
    if fball_scale < 1.0 and r0 is not None:
        # LR-Integral Contracting Frobenius Ball (credit sr-33 #4162930 & sr-57 #1ef4f49): throughput/budget invariant
        un = torch.linalg.matrix_norm(O_eq, keepdim=True).clamp(min=1e-10)
        pn = torch.linalg.matrix_norm(P, keepdim=True).clamp(min=1e-10)
        newp = P - lr * O_eq * (pn / un)
        nn = torch.linalg.matrix_norm(newp, keepdim=True).clamp(min=1e-10)
        return newp * ((r0 * fball_scale) / nn)
    if sw_decay > 0.0 and r0 is not None:
        # Contracting Frobenius Ball Muon-SW (credit sr-33 #4162930 / Apte/Xin): blocks outward norm drift, floors at 0.25*r0
        un = torch.linalg.matrix_norm(O_eq, keepdim=True).clamp(min=1e-10)
        pn = torch.linalg.matrix_norm(P, keepdim=True).clamp(min=1e-10)
        newp = P * max(0.0, 1.0 - sw_decay) - lr * O_eq * (pn / un)
        nn = torch.linalg.matrix_norm(newp, keepdim=True).clamp(min=1e-10)
        target_n = torch.clamp(nn, min=0.25 * r0, max=pn)
        return newp * (target_n / nn)
    return norm_preserving(P, O_eq, lr)


def _adamh_sharded_part1(W_sh, g_sh, mu_sh, nu_sh, clip_coef, b1: float, one_m_b2: float, bc1: float, bc2: float, eps: float):
    gf = g_sh.float() * clip_coef
    mu_sh.lerp_(gf, 1.0 - b1)
    nu_sh.lerp_(gf * gf, one_m_b2)
    u_sh = (mu_sh / bc1) / ((nu_sh / bc2).sqrt() + eps)
    wf = W_sh.double()
    uf = u_sh.double()
    u_sq = uf.square().sum()
    scalars = torch.stack((u_sq, (wf * uf).sum(), wf.square().sum(), u_sq))
    return u_sh, scalars


def _adamh_sharded_part1_gated(
    W_sh, g_sh, mu_sh, nu_sh, gate_sh, clip_coef, b1: float, one_m_b2: float, bc1: float, bc2: float, eps: float
):
    """Uninflated Post-AdamH Repo-SAND part 1: updates (mu, nu) on UNSCALED g_sh, gates u_sh, uses ||u_raw|| for alpha."""
    gf = g_sh.float() * clip_coef
    mu_sh.lerp_(gf, 1.0 - b1)
    nu_sh.lerp_(gf * gf, one_m_b2)
    u_raw = (mu_sh / bc1) / ((nu_sh / bc2).sqrt() + eps)
    u_sh = u_raw * gate_sh
    wf = W_sh.double()
    uf = u_sh.double()
    ur = u_raw.double()
    scalars = torch.stack((uf.square().sum(), (wf * uf).sum(), wf.square().sum(), ur.square().sum()))
    return u_sh, scalars


def _adamh_sharded_part2(W_sh, u_sh, scalars_tot, lr: float):
    u_sq = scalars_tot[0]
    wu_dot = scalars_tot[1]
    w_sq = scalars_tot[2]
    u_raw_sq = scalars_tot[3]
    pn = w_sq.clamp(min=1e-24).sqrt()
    un = u_raw_sq.clamp(min=1e-20).sqrt()
    alpha = float(lr) * pn / un
    new_sq = (w_sq - 2.0 * alpha * wu_dot + alpha * alpha * u_sq).clamp(min=1e-24)
    scale = (pn / new_sq.sqrt()).float()
    alpha_f = alpha.float()
    newW = (W_sh - alpha_f * u_sh) * scale
    W_sh.copy_(newW)
    return newW


def _adamw_emb_step(W, g, mu, nu, lr: float, wd: float, b1: float, b2: float, bc1: float, bc2: float, eps: float, gate_row=None):
    """Exact AdamW (or Post-AdamW Repo-SAND when gate_row is not None) on `model.embed.weight`."""
    gf = g.float()
    mu.lerp_(gf, 1.0 - b1)
    nu.lerp_(gf * gf, 1.0 - b2)
    u = (mu / bc1) / ((nu / bc2).sqrt() + eps)
    if gate_row is not None:
        u = u * gate_row
    if wd > 0.0:
        W.mul_(max(0.0, 1.0 - float(lr) * float(wd)))
    W.add_(u.to(W.dtype), alpha=-float(lr))


class ShardedInklingMuonH:
    """Owner-sharded ZeRO-1 PE-NorMuonH + Sharded lm_head AdamH + Decoupled-WD Embedding AdamW."""

    def __init__(
        self,
        model,
        rank: int = 0,
        world: int = 1,
        momentum: float = 0.95,
        beta1: float = 0.9,
        beta2: float = 0.98,
        muon_beta2: float = 0.95,
        eps: float = 1e-10,
        max_grad_norm: float = 1.0,
        wd_emb: float = 0.05,
        sand_scope: str = "none",
        muon_sw_wd: float = 0.0,
    ):
        self.model = model
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.use_ddp = self.world > 1 and dist.is_available() and dist.is_initialized()
        self.mom = float(momentum)
        self.b1 = float(beta1)
        self.b2 = float(beta2)
        self.muon_b2 = float(muon_beta2)
        self.eps = float(eps)
        self.mgn = float(max_grad_norm)
        self.wd_emb = float(wd_emb)
        self.sand_scope = str(sand_scope).strip().lower()
        assert self.sand_scope in ("none", "lex", "head", "emb"), f"Unsupported sand_scope={sand_scope!r}"
        self.sand_use_head = self.sand_scope in ("lex", "head")
        self.sand_use_emb = self.sand_scope in ("lex", "emb")
        self.muon_sw_wd = max(0.0, float(muon_sw_wd))
        self.device = model.embed.weight.device
        self.act_dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.t = 0

        # Partition ALL model parameters exhaustively into {muon, head, adam_emb, adam_other}
        self.head = model.lm_head.weight
        emb_ids = {id(model.embed.weight)}
        self.adam_emb = [model.embed.weight]
        if hasattr(model, "surface_emb") and model.surface_emb is not None:
            for p in model.surface_emb.parameters():
                emb_ids.add(id(p))
                self.adam_emb.append(p)

        head_id = id(self.head)
        self.muon = []
        self.adam_other = []
        for p in model.parameters():
            pid = id(p)
            if pid == head_id or pid in emb_ids:
                continue
            if p.ndim == 2 and min(p.shape) >= 4:
                self.muon.append(p)
            else:
                self.adam_other.append(p)

        all_n = sum(p.numel() for p in model.parameters())
        part_n = (
            sum(p.numel() for p in self.muon)
            + self.head.numel()
            + sum(p.numel() for p in self.adam_emb)
            + sum(p.numel() for p in self.adam_other)
        )
        assert part_n == all_n, f"Parameter partition mismatch: {part_n} != {all_n}"

        # Group Muon 2D matrices by (orientation-normalized shape, transposed_flag) for zero-pad batched PolarExpress
        # Note: v_dim = -1 when orig d_out >= d_in (row equalization on non-transposed),
        #       v_dim = -2 when orig d_out < d_in (col equalization). After transposing tall matrices so r <= c,
        #       an originally tall matrix (orig r > c) was transposed -> orig row axis is now dim=-1!
        #       An originally wide matrix (orig r <= c) was NOT transposed -> orig col axis is dim=-2!
        #       So in canonical (r <= c) coordinates:
        #         - if tr (orig d_out > d_in): row axis of orig is dim=-1 -> v_dim = -1 (reduce over dim=-2? No: mean over short axis or long axis -> NorMuon averages over smaller dim or feature dim; specifically for [r, c] with r <= c, mean(dim=-1) gives [r, 1] matching row-wise RMS on wide/tall uniformly!)
        #       Using mean(dim=-1, keepdim=True) on canonical [r <= c] equalizes every row of the shorter dimension (rank-preserving, matching exp03/optim_zero1.py).
        self.muon_owners = [i % self.world for i in range(len(self.muon))]
        self.my_muon_idx = [i for i, ow in enumerate(self.muon_owners) if ow == self.rank]

        # Build canonical shape buckets ONLY for matrices owned by this rank
        self.my_buckets = {}
        for i in self.my_muon_idx:
            p = self.muon[i]
            tr = p.shape[0] > p.shape[1]
            r, c = (p.shape[1], p.shape[0]) if tr else (p.shape[0], p.shape[1])
            key = (r, c, tr)
            self.my_buckets.setdefault(key, []).append(i)

        # Allocate FP32 momentum & NorMuon second-moment ONLY for owned matrices (8x ZeRO-1 VRAM savings!)
        self.my_buf = {}
        self.my_vbuf = {}
        self.my_r0 = {}
        for key, idxs in self.my_buckets.items():
            r, c, tr = key
            m = len(idxs)
            self.my_buf[key] = torch.zeros((m, r, c), dtype=torch.float32, device=self.device)
            self.my_vbuf[key] = torch.zeros((m, r, 1), dtype=torch.float32, device=self.device)
            p_init = torch.stack(
                [self.muon[i].data.float().mT if tr else self.muon[i].data.float() for i in idxs], dim=0
            )
            self.my_r0[key] = torch.linalg.matrix_norm(p_init, keepdim=True).clamp(min=1e-6)

        # Flat Muon communication buffers:
        #   - All-reduce gradients across ranks in FP32 (or flat chunk)
        #   - After local update, all-gather updated weights in BF16 (half the bandwidth!)
        self.muon_total_elems = sum(p.numel() for p in self.muon)
        self.muon_offsets = []
        off = 0
        for p in self.muon:
            n = p.numel()
            self.muon_offsets.append((off, off + n))
            off += n
        self._muon_flat_g = torch.zeros(self.muon_total_elems, dtype=torch.float32, device=self.device)

        # Per-rank flat weight sync buffers for Muon owner broadcast / all_gather
        self._rank_muon_idx = [[i for i, ow in enumerate(self.muon_owners) if ow == r] for r in range(self.world)]
        self._rank_muon_elems = [sum(self.muon[i].numel() for i in idxs) for idxs in self._rank_muon_idx]
        self._max_rank_muon_elems = max(self._rank_muon_elems) if self._rank_muon_elems else 0
        if self.use_ddp and self._max_rank_muon_elems > 0:
            self._muon_w_send = torch.empty(self._max_rank_muon_elems, dtype=self.act_dtype, device=self.device)
            self._muon_w_recv = torch.empty(self.world * self._max_rank_muon_elems, dtype=self.act_dtype, device=self.device)
        else:
            self._muon_w_send = None
            self._muon_w_recv = None

        # Sharded lm_head AdamH state (`[head_per_rank, D]`)
        V, D = self.head.shape
        self.head_per_rank = (V + self.world - 1) // self.world
        self.vocab_pad = self.head_per_rank * self.world
        self.head_lo = self.rank * self.head_per_rank
        self.head_hi = min(V, self.head_lo + self.head_per_rank)
        self.head_n_local = max(0, self.head_hi - self.head_lo)

        self.W_head_sh = torch.zeros((self.head_per_rank, D), dtype=torch.float32, device=self.device)
        if self.head_n_local > 0:
            self.W_head_sh[:self.head_n_local].copy_(self.head.data[self.head_lo:self.head_hi].float())
        self.h_mu_sh = torch.zeros_like(self.W_head_sh)
        self.h_nu_sh = torch.zeros_like(self.W_head_sh)
        self.g_head_sh = torch.zeros_like(self.W_head_sh)
        self.sand_head_s_sh = (
            torch.zeros((self.head_per_rank, D), dtype=self.act_dtype, device=self.device)
            if self.sand_use_head else None
        )
        self.head_bf16 = self.head.data.to(self.act_dtype).contiguous()
        if self.use_ddp:
            self._head_w_pad_bf16 = torch.zeros((self.vocab_pad, D), dtype=self.act_dtype, device=self.device)
        else:
            self._head_w_pad_bf16 = None

        # AdamW for embeddings (`wd_emb`) and 1D/3D params (`wd = 0.0`)
        # When `sand_use_emb` is active, `model.embed.weight` uses fused Post-AdamW Repo-SAND while staying in `_adam_flat_g`.
        self.embed = model.embed.weight
        self.adam_all = self.adam_emb + self.adam_other
        self.adam_total_elems = sum(p.numel() for p in self.adam_all)
        self._adam_flat_g = torch.zeros(self.adam_total_elems, dtype=torch.float32, device=self.device)
        if self.sand_use_emb:
            self.e_mu = torch.zeros_like(self.embed, dtype=torch.float32)
            self.e_nu = torch.zeros_like(self.embed, dtype=torch.float32)
            self._sand_emb_s = torch.zeros(self.embed.numel(), dtype=self.act_dtype, device=self.device)
            adam_emb_rest = [p for p in self.adam_emb if id(p) != id(self.embed)]
        else:
            self.e_mu = None
            self.e_nu = None
            self._sand_emb_s = None
            adam_emb_rest = self.adam_emb
        adam_groups = []
        if adam_emb_rest:
            adam_groups.append({"params": adam_emb_rest, "lr": 0.0, "weight_decay": self.wd_emb, "is_emb": True})
        if self.adam_other:
            adam_groups.append({"params": self.adam_other, "lr": 0.0, "weight_decay": 0.0, "is_emb": False})
        self.adam = torch.optim.AdamW(
            adam_groups,
            betas=(self.b1, self.b2),
            eps=self.eps,
            fused=(self.device.type == "cuda"),
        ) if adam_groups else None

    def sync_head_from_model(self):
        """Re-sync sharded FP32 master head, BF16 forward copy, and Muon-SW initial norms from `model`."""
        if self.head_n_local > 0:
            self.W_head_sh[:self.head_n_local].copy_(self.head.data[self.head_lo:self.head_hi].float())
        if self.head_n_local < self.head_per_rank:
            self.W_head_sh[self.head_n_local:].zero_()
        self.head_bf16.copy_(self.head.data.to(self.act_dtype))
        for key, idxs in self.my_buckets.items():
            _, _, tr = key
            p_init = torch.stack(
                [self.muon[i].data.float().mT if tr else self.muon[i].data.float() for i in idxs], dim=0
            )
            self.my_r0[key].copy_(torch.linalg.matrix_norm(p_init, keepdim=True).clamp(min=1e-6))

    @torch.no_grad()
    def zero_grad(self):
        for p in self.muon:
            p.grad = None
        for p in self.adam_all:
            p.grad = None
        self.head.grad = None
        self.g_head_sh.zero_()

    @torch.no_grad()
    def gather_fp32_master_to_rank0(self):
        """Synchronizes exact FP32 master weights of sharded lm_head and owner-sharded Muon matrices to rank 0.

        Call right before taking an SWA snapshot or saving final weights so SWA averages exact FP32 weights
        rather than BF16-quantized broadcast copies. Zero overhead during training steps.
        """
        if not self.use_ddp:
            if self.head_n_local > 0:
                self.head.data[self.head_lo:self.head_hi].copy_(self.W_head_sh[:self.head_n_local])
            return
        # Gather exact FP32 lm_head shards
        head_full = torch.empty((self.vocab_pad, self.head.shape[1]), dtype=torch.float32, device=self.device)
        dist.all_gather_into_tensor(head_full, self.W_head_sh)
        V = self.head.shape[0]
        if self.rank == 0:
            self.head.data.copy_(head_full[:V])
        del head_full

        # Gather exact FP32 Muon matrices from each owner
        if self._max_rank_muon_elems > 0:
            send_f32 = torch.zeros(self._max_rank_muon_elems, dtype=torch.float32, device=self.device)
            pos = 0
            for i in self._rank_muon_idx[self.rank]:
                p = self.muon[i]
                n = p.numel()
                send_f32[pos:pos + n].copy_(p.data.view(-1).float())
                pos += n
            recv_f32 = torch.empty(self.world * self._max_rank_muon_elems, dtype=torch.float32, device=self.device)
            dist.all_gather_into_tensor(recv_f32, send_f32)
            if self.rank == 0:
                stride = self._max_rank_muon_elems
                for r_src in range(1, self.world):
                    pos = r_src * stride
                    for i in self._rank_muon_idx[r_src]:
                        p = self.muon[i]
                        n = p.numel()
                        p.data.copy_(recv_f32[pos:pos + n].view_as(p).to(p.dtype))
                        pos += n
            del send_f32, recv_f32

    @torch.no_grad()
    def step(
        self,
        lr_muon: float,
        lr_adam: float,
        head_works=None,
        lr_head: float = None,
        ce_ws=None,
        sand_strength: float = 0.0,
        sand_gamma: float = 1.0,
        sand_floor: float = 0.15,
        lr_mult: float = 1.0,
        fball_scale: float = 1.0,
        wd_emb_scale: float = 1.0,
    ):
        """Executes 1 owner-sharded ZeRO-1 step across PE-NorMuonH/Muon-SW + sharded lm_head AdamH + AdamW (+ Lexical Repo-SAND)."""
        self.t += 1
        if lr_head is None:
            lr_head = lr_muon
        stats = {}
        sand_lam = max(0.0, min(1.0, float(sand_strength))) if (self.use_ddp and self.sand_scope != "none") else 0.0
        sand_g = float(sand_gamma)
        sand_f = max(0.0, min(1.0, float(sand_floor)))

        # 1) Launch async all-reduce for Muon grads & Adam grads (+ optional BF16 embed Repo-SAND smooth-sign)
        off = 0
        for p in self.muon:
            n = p.numel()
            if p.grad is not None:
                self._muon_flat_g[off:off + n].copy_(p.grad.view(-1).float())
            else:
                self._muon_flat_g[off:off + n].zero_()
            off += n
        muon_g_work = dist.all_reduce(self._muon_flat_g, op=dist.ReduceOp.AVG, async_op=True) if self.use_ddp else None

        off_a = 0
        for p in self.adam_all:
            n = p.numel()
            if p.grad is not None:
                self._adam_flat_g[off_a:off_a + n].copy_(p.grad.view(-1).float())
            else:
                self._adam_flat_g[off_a:off_a + n].zero_()
            off_a += n
        sand_emb_work = None
        if sand_lam > 0.0 and self.sand_use_emb and self._sand_emb_s is not None:
            emb_g2d = self._adam_flat_g[:self.embed.numel()].view_as(self.embed)
            row_rms_e = emb_g2d.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
            self._sand_emb_s.copy_(torch.tanh(emb_g2d / row_rms_e).reshape(-1).to(self.act_dtype))
            sand_emb_work = dist.all_reduce(self._sand_emb_s, op=dist.ReduceOp.AVG, async_op=True)
        adam_g_work = dist.all_reduce(self._adam_flat_g, op=dist.ReduceOp.AVG, async_op=True) if self.use_ddp else None

        # 2) Sharded lm_head AdamH (wait for pre-backward async reduce_scatter from FusedDenseBF16CE)
        if head_works:
            for w in head_works:
                if w is not None:
                    w.wait()
        if self.use_ddp and dist.get_backend() == "gloo" and ce_ws is not None and ce_ws.gW_fp32_pad is not None:
            self.g_head_sh.copy_(ce_ws.gW_fp32_pad[self.head_lo:self.head_lo + self.head_per_rank])
            if sand_lam > 0.0 and self.sand_use_head and self.sand_head_s_sh is not None and ce_ws.sW_bf16_pad is not None:
                self.sand_head_s_sh.copy_(ce_ws.sW_bf16_pad[self.head_lo:self.head_lo + self.head_per_rank])
        if self.head_n_local < self.head_per_rank:
            self.g_head_sh[self.head_n_local:].zero_()

        gate_h = None
        if sand_lam > 0.0 and self.sand_use_head and self.sand_head_s_sh is not None and self.head_n_local > 0:
            s_h = self.sand_head_s_sh[:self.head_n_local].float()
            g_h = self.g_head_sh[:self.head_n_local]
            agr_el_h = torch.where(g_h >= 0.0, s_h, -s_h).clamp_(0.0, 1.0)
            agr_row_h = (agr_el_h.mean(dim=-1, keepdim=True) / 0.76).clamp_(0.0, 1.0)
            gate_h = 1.0 - sand_lam * (1.0 - (sand_f + (1.0 - sand_f) * agr_row_h.pow(sand_g)))
            stats["sand_agr_head"] = agr_row_h.mean()

        g_head_sq = self.g_head_sh[:self.head_n_local].float().square().sum().double()
        if self.use_ddp:
            dist.all_reduce(g_head_sq, op=dist.ReduceOp.SUM)
        gnorm_head = g_head_sq.clamp(min=0.0).sqrt().float()
        clip_h = torch.clamp(self.mgn / gnorm_head.clamp(min=1e-12), max=1.0)
        stats["gnorm_head"] = gnorm_head

        bc1 = 1.0 - (self.b1 ** self.t)
        bc2 = 1.0 - (self.b2 ** self.t)
        if gate_h is not None:
            u_sh, scalars = _adamh_sharded_part1_gated(
                self.W_head_sh[:self.head_n_local],
                self.g_head_sh[:self.head_n_local],
                self.h_mu_sh[:self.head_n_local],
                self.h_nu_sh[:self.head_n_local],
                gate_h,
                clip_h,
                self.b1,
                1.0 - self.b2,
                bc1,
                bc2,
                self.eps,
            )
        else:
            u_sh, scalars = _adamh_sharded_part1(
                self.W_head_sh[:self.head_n_local],
                self.g_head_sh[:self.head_n_local],
                self.h_mu_sh[:self.head_n_local],
                self.h_nu_sh[:self.head_n_local],
                clip_h,
                self.b1,
                1.0 - self.b2,
                bc1,
                bc2,
                self.eps,
            )
        if self.use_ddp:
            dist.all_reduce(scalars, op=dist.ReduceOp.SUM)
        newW_sh = _adamh_sharded_part2(self.W_head_sh[:self.head_n_local], u_sh, scalars, lr_head)

        if self.use_ddp:
            send_h = torch.zeros_like(self.W_head_sh, dtype=self.act_dtype)
            if self.head_n_local > 0:
                send_h[:self.head_n_local].copy_(newW_sh.to(self.act_dtype))
            head_ag_work = dist.all_gather_into_tensor(self._head_w_pad_bf16, send_h, async_op=True)
        else:
            self.head.data.copy_(newW_sh)
            self.head_bf16.copy_(newW_sh.to(self.act_dtype))
            head_ag_work = None

        # 3) Owner-sharded PE-NorMuonH / Muon-SW step
        if muon_g_work is not None:
            muon_g_work.wait()
        gnorm_muon = torch.linalg.vector_norm(self._muon_flat_g)
        clip_m = torch.clamp(self.mgn / gnorm_muon.clamp(min=1e-12), max=1.0)
        stats["gnorm_muon"] = gnorm_muon
        self._muon_flat_g.mul_(clip_m)

        v_alpha = 1.0 - self.muon_b2
        bc2_m = 1.0 - (self.muon_b2 ** self.t)
        sw_decay = float(lr_muon) * float(lr_mult) * self.muon_sw_wd if self.muon_sw_wd > 0.0 else 0.0
        for key, idxs in self.my_buckets.items():
            r, c, tr = key
            P_list = []
            G_list = []
            for i in idxs:
                p = self.muon[i]
                lo, hi = self.muon_offsets[i]
                gi = self._muon_flat_g[lo:hi].view_as(p)
                if tr:
                    P_list.append(p.data.float().mT)
                    G_list.append(gi.mT)
                else:
                    P_list.append(p.data.float())
                    G_list.append(gi)
            P_stk = torch.stack(P_list, dim=0)
            G_stk = torch.stack(G_list, dim=0)
            newP = _muon_bucket_step(
                P_stk, G_stk, self.my_buf[key], self.my_vbuf[key],
                self.mom, lr_muon, v_alpha, bc2_m, v_dim=-1,
                r0=self.my_r0[key], sw_decay=sw_decay, fball_scale=float(fball_scale),
            )
            for p_idx, q in zip(idxs, newP.unbind(0)):
                p = self.muon[p_idx]
                p.data.copy_(q.mT if tr else q)

        # Sync updated owned Muon matrices across ranks in BF16 (2x less NVSwitch traffic!)
        if self.use_ddp and self._max_rank_muon_elems > 0:
            pos = 0
            for i in self._rank_muon_idx[self.rank]:
                p = self.muon[i]
                n = p.numel()
                self._muon_w_send[pos:pos + n].copy_(p.data.view(-1).to(self.act_dtype))
                pos += n
            muon_ag_work = dist.all_gather_into_tensor(self._muon_w_recv, self._muon_w_send, async_op=True)
        else:
            muon_ag_work = None

        # 4) AdamW on embed (wd_emb + optional Post-AdamW Repo-SAND) + surface_emb/1D/3D params
        if adam_g_work is not None:
            adam_g_work.wait()
        if sand_emb_work is not None:
            sand_emb_work.wait()
        gnorm_adam = torch.linalg.vector_norm(self._adam_flat_g)
        clip_a = torch.clamp(self.mgn / gnorm_adam.clamp(min=1e-12), max=1.0)
        stats["gnorm_adam"] = gnorm_adam
        self._adam_flat_g.mul_(clip_a)

        off_a = 0
        for p in self.adam_all:
            n = p.numel()
            if self.sand_use_emb and id(p) == id(self.embed):
                emb_g = self._adam_flat_g[off_a:off_a + n].view_as(self.embed)
                gate_e = None
                if sand_lam > 0.0 and self._sand_emb_s is not None:
                    s_e = self._sand_emb_s.float().view_as(self.embed)
                    agr_el_e = torch.where(emb_g >= 0.0, s_e, -s_e).clamp_(0.0, 1.0)
                    agr_row_e = (agr_el_e.mean(dim=-1, keepdim=True) / 0.76).clamp_(0.0, 1.0)
                    gate_e = 1.0 - sand_lam * (1.0 - (sand_f + (1.0 - sand_f) * agr_row_e.pow(sand_g)))
                    stats["sand_agr_emb"] = agr_row_e.mean()
                _adamw_emb_step(
                    self.embed.data, emb_g, self.e_mu, self.e_nu,
                    lr_adam, self.wd_emb * max(0.0, float(wd_emb_scale)), self.b1, self.b2, bc1, bc2, self.eps, gate_row=gate_e,
                )
            else:
                if p.grad is None:
                    p.grad = self._adam_flat_g[off_a:off_a + n].view_as(p).to(p.dtype).clone()
                else:
                    p.grad.copy_(self._adam_flat_g[off_a:off_a + n].view_as(p).to(p.dtype))
            off_a += n
        if self.adam is not None:
            wd_e_cur = self.wd_emb * max(0.0, float(wd_emb_scale))
            for grp in self.adam.param_groups:
                grp["lr"] = lr_adam
                if grp.get("is_emb", False):
                    grp["weight_decay"] = wd_e_cur
            self.adam.step()

        # 5) Finish async weight all-gathers (head + Muon)
        if head_ag_work is not None:
            head_ag_work.wait()
            V = self.head.shape[0]
            self.head_bf16.copy_(self._head_w_pad_bf16[:V])
            self.head.data.copy_(self._head_w_pad_bf16[:V].float())

        if muon_ag_work is not None:
            muon_ag_work.wait()
            stride = self._max_rank_muon_elems
            for r_src in range(self.world):
                if r_src == self.rank:
                    continue
                pos = r_src * stride
                for i in self._rank_muon_idx[r_src]:
                    p = self.muon[i]
                    n = p.numel()
                    p.data.copy_(self._muon_w_recv[pos:pos + n].view_as(p).to(p.dtype))
                    pos += n

        return stats
