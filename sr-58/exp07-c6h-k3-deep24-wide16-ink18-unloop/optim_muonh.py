"""Owner-sharded ZeRO-1 `ShardedMuonH` + `AdamH` + decoupled `wd_emb` `AdamW`,
plus dual-window `{w10, w05} x {linear, sphere}` `SphereSWATracker`.
"""
import math
import torch
import torch.distributed as dist

NS_COEFFS = (3.4445, -4.7750, 2.0315)


def newton_schulz(G: torch.Tensor, steps: int = 5, eps: float = 1e-5) -> torch.Tensor:
    """Batched zeropower_via_newtonschulz5, G [n, r, c] f32 with r <= c.
    Group D (sr-53/inkling-adamh-buffer@cfbbd83b): in-place private iterate reuse (bitwise exact).
    """
    X = G / (torch.linalg.matrix_norm(G, keepdim=True) + eps)
    a, b, c = NS_COEFFS
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        BX = B @ X
        X.mul_(a).add_(BX)
    return X


def norm_preserving(P: torch.Tensor, U: torch.Tensor, lr: float, target_pn: torch.Tensor | None = None) -> torch.Tensor:
    """Frobenius-sphere (or contracting Frobenius-ball when `target_pn` is supplied) update per matrix in stack P [n, r, c]."""
    pn = torch.linalg.matrix_norm(P, keepdim=True)
    un = torch.linalg.matrix_norm(U, keepdim=True).clamp(min=1e-10)
    newp = P - lr * U * pn / un
    rad = pn if target_pn is None else target_pn
    return newp / torch.linalg.matrix_norm(newp, keepdim=True).clamp(min=1e-10) * rad


def cosine_wsd_lr_integral(progress: float, cooldown_start: float = 0.72, min_lr_ratio: float = 0.05) -> float:
    """Exact closed-form integral of plateau -> cosine-to-min LR schedule (throughput- & step-count-invariant)."""
    p = max(0.0, min(1.0, float(progress)))
    cs = max(1e-6, min(1.0 - 1e-6, float(cooldown_start)))
    if p <= cs:
        return p
    d = 1.0 - cs
    u = (p - cs) / d
    m = float(min_lr_ratio)
    return cs + d * (0.5 * (1.0 + m) * u + 0.5 * (1.0 - m) * math.sin(math.pi * u) / math.pi)


def linear_wsd_lr_integral(progress: float, cooldown_start: float = 0.52, min_lr_ratio: float = 0.015) -> float:
    """Exact closed-form integral of plateau -> linear-to-min WSD schedule (Owner 10:00 UTC directive)."""
    p = max(0.0, min(1.0, float(progress)))
    cs = max(1e-6, min(1.0 - 1e-6, float(cooldown_start)))
    if p <= cs:
        return p
    d = 1.0 - cs
    u = (p - cs) / d
    m = float(min_lr_ratio)
    return cs + d * (u - 0.5 * (1.0 - m) * u * u)


def fball_scale_schedule(
    progress: float,
    final_scale: float = 1.0,
    cooldown_start: float = 0.72,
    min_lr_ratio: float = 0.05,
    linear: bool = False,
) -> float:
    """LR-integral contracting Frobenius-ball radius scale `final_scale ** (F(p) / F(1))` (sr-57 #1ef4f49)."""
    if final_scale >= 1.0:
        return 1.0
    fn = linear_wsd_lr_integral if linear else cosine_wsd_lr_integral
    tot = max(1e-9, fn(1.0, cooldown_start, min_lr_ratio))
    frac = fn(progress, cooldown_start, min_lr_ratio) / tot
    return float(final_scale ** frac)


def clip_(grads: list[torch.Tensor], max_norm: float) -> torch.Tensor:
    if not grads:
        return torch.zeros(())
    norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads)))
    torch._foreach_mul_(grads, torch.clamp(max_norm / norm.clamp(min=1e-12), max=1.0))
    return norm


def _adamh(
    W,
    g,
    mu,
    nu,
    lr,
    b1,
    b2,
    bc1,
    bc2,
    eps,
    target_pn,
    row_eq_scale: float = 0.0,
    r0_priv: float = 1.0,
    s_eq: int = 0,
):
    mu.lerp_(g, 1.0 - b1)
    nu.mul_(b2).addcmul_(g, g, value=1.0 - b2)
    u = (mu / bc1) / ((nu / bc2).sqrt() + eps)
    if row_eq_scale > 0.0 and s_eq > 0:
        # RowEq-AdamH (sr-26/exp04): radial row-norm equalization on token-private slice before Frobenius projection
        w_priv = W[:, :s_eq]
        r_row = w_priv.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        u = u.clone()
        u[:, :s_eq].add_(w_priv * (row_eq_scale * (1.0 - (r0_priv / r_row))))
    W.copy_(norm_preserving(W[None], u[None], lr, target_pn=target_pn)[0])


_adamh_c = _adamh


def compile_optim(**kw):
    global _adamh_c
    _adamh_c = torch.compile(_adamh, **kw)


class ShardedMuonH:
    """Mathematically equivalent owner-sharded ZeRO-1 `MuonH` + `AdamH` (lm_head) + `AdamW` (embed with `wd_emb` + 1D/3D).

    For every shape bucket with `len(idx) >= world`, each rank owns `idx[rank::world]`, computes batched
    Newton-Schulz + norm-preserving updates ONLY on its owned matrices (`world`x less NS compute and buffer VRAM),
    and synchronizes updated weights via one shape-bucketed `dist.all_gather`.
    """

    def __init__(
        self,
        model,
        extra_adam_params=None,
        momentum: float = 0.95,
        beta1: float = 0.9,
        beta2: float = 0.98,
        eps: float = 1e-20,
        max_grad_norm: float = 1.0,
        wd_emb: float = 0.05,
        head_row_eq: float = 0.0,
        rank: int = 0,
        world: int = 1,
        use_ddp: bool = False,
    ):
        self.m = float(momentum)
        self.b1 = float(beta1)
        self.b2 = float(beta2)
        self.eps = float(eps)
        self.mgn = float(max_grad_norm)
        self.head_row_eq = max(0.0, float(head_row_eq))
        self.rank = int(rank)
        self.world = int(world)
        self.use_ddp = bool(use_ddp and world > 1)

        mats = [p for blk in model.layers for _, p in blk.named_parameters() if p.ndim == 2]
        self.muon = mats
        self.groups = {}
        for i, p in enumerate(mats):
            key = tuple(sorted(p.shape))
            self.groups.setdefault(key, []).append(i)

        # Determine which matrices this rank owns (ZeRO-1 sharded when bucket >= world, else replicated)
        self.owned_mask = [False] * len(mats)
        self.sharded_buckets = {}
        for key, idx in self.groups.items():
            if self.use_ddp and len(idx) >= self.world:
                self.sharded_buckets[key] = True
                for pos in range(self.rank, len(idx), self.world):
                    self.owned_mask[idx[pos]] = True
            else:
                self.sharded_buckets[key] = False
                for i in idx:
                    self.owned_mask[i] = True

        self.buf = [torch.zeros_like(p) if self.owned_mask[i] else None for i, p in enumerate(mats)]
        self.init_norms = [torch.linalg.matrix_norm(p.data.float()).clamp(min=1e-10) for p in mats]
        self.owned_indices = [i for i, ok in enumerate(self.owned_mask) if ok]
        self.owned_bufs = [self.buf[i] for i in self.owned_indices]

        self.head = model.lm_head.weight
        self.head_init_norm = torch.linalg.matrix_norm(self.head.data.float()).clamp(min=1e-10).view(1, 1, 1)
        V_h, D_h = int(self.head.shape[0]), int(self.head.shape[1])
        has_head_surf = getattr(model, "head_surface_rows", None) is not None
        self.head_priv_dim = (D_h // 2) if has_head_surf else D_h
        self.head_r0_priv = max(
            1e-8,
            float(self.head.data[:, :self.head_priv_dim].float().norm().item()) / math.sqrt(max(1, V_h)),
        )
        self.head_row_eq_scale = (
            self.head_row_eq * math.sqrt(float(max(1, self.head_priv_dim))) / self.head_r0_priv
            if self.head_row_eq > 0.0
            else 0.0
        )
        self.embed = model.embed.weight
        self.embed_init_norm = torch.linalg.matrix_norm(self.embed.data.float()).clamp(min=1e-10)
        self.h_mu = torch.zeros_like(self.head)
        self.h_nu = torch.zeros_like(self.head)
        self.t = 0

        non_2d = [p for p in model.parameters() if p.ndim != 2]
        extra = list(extra_adam_params) if extra_adam_params else []
        self.adam_params = [model.embed.weight] + non_2d + extra
        n_model = sum(p.numel() for p in model.parameters())
        assert sum(p.numel() for p in self.muon + [self.head, model.embed.weight] + non_2d) == n_model

        param_groups = [
            {"params": [model.embed.weight], "lr": 0.0, "weight_decay": float(wd_emb)},
            {"params": non_2d + extra, "lr": 0.0, "weight_decay": 0.0},
        ]
        self.adam = torch.optim.AdamW(
            param_groups,
            lr=0.0,
            betas=(self.b1, self.b2),
            eps=self.eps,
            fused=model.embed.weight.is_cuda,
        )

    @torch.no_grad()
    def step(
        self,
        lr: float,
        adam_lr: float,
        wd_emb: float | None = None,
        fball_scale: float = 1.0,
        fball_head_scale: float = 1.0,
        fball_emb_scale: float = 0.0,
        wait=lambda group: None,
    ):
        self.t += 1
        stats = {}

        # 1. MuonH (global grad clip -> owner-sharded Nesterov + Newton-Schulz + norm_preserving -> all_gather)
        wait("muon")
        g_all = [p.grad for p in self.muon]
        stats["gnorm_muon"] = clip_(g_all, self.mgn)

        g_owned = [g_all[i] for i in self.owned_indices]
        if self.owned_bufs:
            torch._foreach_mul_(self.owned_bufs, self.m)
            torch._foreach_add_(self.owned_bufs, g_owned)
            # Group D (sr-56/inkling-nesterov-temp@b66ef40): reuse newly allocated scaled-buf list in-place (exact)
            upd_owned = torch._foreach_mul(self.owned_bufs, self.m)
            torch._foreach_add_(upd_owned, g_owned)
            upd_map = {idx: u for idx, u in zip(self.owned_indices, upd_owned)}
        else:
            upd_map = {}

        for key, idx in self.groups.items():
            r, c = key
            if self.sharded_buckets[key]:
                K = len(idx)
                k_max = (K + self.world - 1) // self.world
                my_pos = list(range(self.rank, K, self.world))
                my_idx = [idx[pos] for pos in my_pos]
                ps = [self.muon[i] for i in my_idx]
                tr = [p.shape[0] > p.shape[1] for p in ps]
                U = torch.stack([upd_map[i].mT if t else upd_map[i] for i, t in zip(my_idx, tr)])
                P = torch.stack([p.mT if t else p for p, t in zip(ps, tr)])
                tpn = (
                    torch.stack([self.init_norms[i] for i in my_idx]).view(-1, 1, 1).to(P.dtype) * float(fball_scale)
                    if fball_scale < 1.0
                    else None
                )
                newP_local = norm_preserving(P, newton_schulz(U), lr, target_pn=tpn)

                if len(my_idx) < k_max:
                    pad = torch.zeros((k_max - len(my_idx), r, c), dtype=newP_local.dtype, device=newP_local.device)
                    send = torch.cat([newP_local, pad], dim=0).contiguous()
                else:
                    send = newP_local.contiguous()

                gathered = [torch.empty_like(send) for _ in range(self.world)]
                dist.all_gather(gathered, send)
                for rnk in range(self.world):
                    r_pos = list(range(rnk, K, self.world))
                    r_slice = gathered[rnk][:len(r_pos)].unbind(0)
                    for pos, q in zip(r_pos, r_slice):
                        p = self.muon[idx[pos]]
                        p.copy_(q.mT if p.shape[0] > p.shape[1] else q)
            else:
                ps = [self.muon[i] for i in idx]
                tr = [p.shape[0] > p.shape[1] for p in ps]
                U = torch.stack([upd_map[i].mT if t else upd_map[i] for i, t in zip(idx, tr)])
                P = torch.stack([p.mT if t else p for p, t in zip(ps, tr)])
                tpn = (
                    torch.stack([self.init_norms[i] for i in idx]).view(-1, 1, 1).to(P.dtype) * float(fball_scale)
                    if fball_scale < 1.0
                    else None
                )
                newP = norm_preserving(P, newton_schulz(U), lr, target_pn=tpn)
                for p, t, q in zip(ps, tr, newP.unbind(0)):
                    p.copy_(q.mT if t else q)

        # 2. AdamH on lm_head (with optional LR-integral contracting Frobenius-ball radius via tensor target_pn -> 0 recompiles)
        wait("head")
        gh = self.head.grad
        stats["gnorm_head"] = clip_([gh], self.mgn)
        head_tpn = (self.head_init_norm * float(fball_head_scale)).to(device=gh.device, dtype=self.head.dtype)
        _adamh_c(
            self.head,
            gh,
            self.h_mu,
            self.h_nu,
            torch.tensor(lr, device=gh.device),
            self.b1,
            self.b2,
            torch.tensor(1.0 - self.b1 ** self.t, device=gh.device),
            torch.tensor(1.0 - self.b2 ** self.t, device=gh.device),
            self.eps,
            head_tpn,
            self.head_row_eq_scale,
            self.head_r0_priv,
            self.head_priv_dim,
        )

        # 3. AdamW on embed (with wd_emb) + 1D/3D norms/scales/queries/sconvs + optional MTP params
        wait("adam")
        stats["gnorm_adam"] = clip_([p.grad for p in self.adam_params if p.grad is not None], self.mgn)
        self.adam.param_groups[0]["lr"] = float(adam_lr)
        if wd_emb is not None:
            self.adam.param_groups[0]["weight_decay"] = float(wd_emb)
        self.adam.param_groups[1]["lr"] = float(adam_lr)
        self.adam.step()
        # Horizon-invariant Contracting Frobenius Ball on embed.weight (Wave-2 / Wave-2b S1_wd0 winner)
        if fball_emb_scale > 0.0:
            en = torch.linalg.matrix_norm(self.embed.data.float()).clamp(min=1e-10)
            self.embed.data.mul_(((self.embed_init_norm * float(fball_emb_scale)) / en).to(self.embed.dtype))
        return stats


class SphereSWATracker:
    """CPU-buffered snapshot ring for dual-window `{w10, w05} x {linear, Frobenius-sphere}` SWA."""

    def __init__(self, max_snaps: int = 10):
        self.max_snaps = max(1, int(max_snaps))
        self.snaps: list[dict[str, torch.Tensor]] = []
        self.target_norms: dict[str, float] = {}

    @torch.no_grad()
    def add_snapshot(self, model):
        """Captures an inference-ready snapshot (with `surface_rows` and `head_surface_rows` algebraically folded)."""
        snap = {}
        rows = getattr(model, "surface_rows", None)
        h_rows = getattr(model, "head_surface_rows", None)
        for k, v in model.state_dict().items():
            t = v.detach().clone()
            if k == "embed.weight" and rows is not None:
                import lexical
                lexical.fold_surface_into_embed(t, rows)
            elif k == "lm_head.weight" and h_rows is not None:
                import lexical
                lexical.fold_surface_into_embed(t, h_rows)
            snap[k] = t.to(device="cpu", dtype=torch.bfloat16 if v.ndim == 2 else torch.float32)
            # Track latest Frobenius norm of all MuonH/AdamH 2-D matrices on the folded tensor
            if v.ndim == 2 and k != "embed.weight":
                self.target_norms[k] = float(torch.linalg.matrix_norm(t.float()).item())
        self.snaps.append(snap)
        if len(self.snaps) > self.max_snaps:
            self.snaps.pop(0)

    @torch.no_grad()
    def build_average(self, window: int, sphere: bool = True, sphere_alpha: float | None = None) -> dict[str, torch.Tensor]:
        assert self.snaps, "No SWA snapshots collected"
        k_use = min(len(self.snaps), max(1, int(window)))
        chosen = self.snaps[-k_use:]
        alpha_r = float(sphere_alpha) if sphere_alpha is not None else (1.0 if sphere else 0.0)
        out = {}
        inv_k = 1.0 / float(k_use)
        for name in chosen[0].keys():
            acc = torch.zeros_like(chosen[0][name], dtype=torch.float32)
            for s in chosen:
                acc.add_(s[name].float())
            acc.mul_(inv_k)
            if alpha_r > 0.0 and name in self.target_norms:
                cur_n = float(torch.linalg.matrix_norm(acc).item())
                if cur_n > 1e-10:
                    acc.mul_(1.0 + alpha_r * (self.target_norms[name] / cur_n - 1.0))
            out[name] = acc
        return out

    @torch.no_grad()
    def build_blend(
        self,
        sd_a: dict[str, torch.Tensor],
        sd_b: dict[str, torch.Tensor],
        alpha: float = 0.5,
        sphere: bool = True,
        sphere_alpha: float | None = None,
    ) -> dict[str, torch.Tensor]:
        """Linear or partial/full Frobenius-sphere blend `(1 - alpha) * sd_a + alpha * sd_b`."""
        out = {}
        w_a, w_b = 1.0 - float(alpha), float(alpha)
        alpha_r = float(sphere_alpha) if sphere_alpha is not None else (1.0 if sphere else 0.0)
        for name in sd_a.keys():
            acc = sd_a[name].float().mul(w_a).add_(sd_b[name].float(), alpha=w_b)
            if alpha_r > 0.0 and name in self.target_norms:
                cur_n = float(torch.linalg.matrix_norm(acc).item())
                if cur_n > 1e-10:
                    acc.mul_(1.0 + alpha_r * (self.target_norms[name] / cur_n - 1.0))
            out[name] = acc
        return out


class PowerEMATracker:
    """Rank-0 CPU-only continuous-time EDM2 Power-EMA (`beta_k = (t_{k-1}/t_k)^(gamma+1)`)
    with Frobenius-sphere retraction to the latest contracted FBall radii (0 GPU VRAM; sr-40 #8b49e46 / sr-57 #1ef4f49).
    """

    def __init__(self, gamma: float = 1.94):
        self.gamma = float(gamma)
        self.ema: dict[str, torch.Tensor] | None = None
        self.last_t: float = 0.0
        self.n_updates: int = 0
        self.target_norms: dict[str, float] = {}

    @torch.no_grad()
    def update(self, model, step_t: float):
        """Updates FP32 CPU Power-EMA with `surface_rows` and `head_surface_rows` algebraically folded on the copy."""
        step_t = max(1.0, float(step_t))
        rows = getattr(model, "surface_rows", None)
        h_rows = getattr(model, "head_surface_rows", None)
        cur: dict[str, torch.Tensor] = {}
        for k, v in model.state_dict().items():
            t = v.detach().float().clone()
            if k == "embed.weight" and rows is not None:
                import lexical
                lexical.fold_surface_into_embed(t, rows)
            elif k == "lm_head.weight" and h_rows is not None:
                import lexical
                lexical.fold_surface_into_embed(t, h_rows)
            cur[k] = t.cpu()
            if v.ndim == 2 and k != "embed.weight":
                self.target_norms[k] = float(torch.linalg.matrix_norm(t).item())
        if self.ema is None or self.last_t <= 0.0:
            self.ema = cur
        else:
            beta = float((self.last_t / max(step_t, self.last_t + 1e-6)) ** (self.gamma + 1.0))
            for k in self.ema:
                self.ema[k].mul_(beta).add_(cur[k], alpha=1.0 - beta)
        self.last_t = step_t
        self.n_updates += 1

    @torch.no_grad()
    def build(self, sphere: bool = True, sphere_alpha: float | None = None) -> dict[str, torch.Tensor]:
        assert self.ema is not None, "No Power-EMA updates collected"
        alpha_r = float(sphere_alpha) if sphere_alpha is not None else (1.0 if sphere else 0.0)
        out = {}
        for name, v in self.ema.items():
            acc = v.clone()
            if alpha_r > 0.0 and name in self.target_norms:
                cur_n = float(torch.linalg.matrix_norm(acc).item())
                if cur_n > 1e-10:
                    acc.mul_(1.0 + alpha_r * (self.target_norms[name] / cur_n - 1.0))
            out[name] = acc
        return out

