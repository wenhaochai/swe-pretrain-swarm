"""8-GPU ZeRO-1 Optimizer Engine for Causal-Segment `EMO-Inkling-2` (`sr-14`, Group A, v2).

Combines canonical `Inkling 2 Mini` `MuonH` / `AdamH` / `Adam` semantics (`/opt/start/arch/inkling_2_mini/train.py`)
with Hopper SM90 ZeRO-1 sharding, Krajewski specialist `MuonH` scaling, and Borkar two-timescale router optimization:
  1. ZeRO-1 True-Axis `PE-NorMuonH` across all 2D `nn.Linear` matrices in `model.layers` (orientation-canonicalized
     to `d_out <= d_in`) AND all 3D `CausalSegmentEMOMLP` specialist stacks `emo.{w_gate^T, w_up^T, w_down}`
     (`216` `[512, 768]` slices = exact `27` slices/rank across 8 GPUs with zero padding):
     - Krajewski specialist LR scaling `lr_spec = lr_t * ((K / E) ** spec_lr_exp)` (`0.6598` at `K=2, E=8, exp=0.30`),
     - Per-slice `has_g = (g_norm > 0)` guard so temporarily unrouted slices (`g == 0`) freeze `(P_sh, buf_sh, v_buf_sh)`
       instead of decaying momentum or drifting under residual momentum.
  2. 8-way Row-Sharded `lm_head` Global-Frobenius `AdamH` (`[4096, D]`/rank, overlapped with Muon `reduce_scatter`
     and flat `Adam` `all_reduce`, supporting exact multi-microbatch `grad_accum` accumulation).
  3. Zero-copy flat `adam_flat_buf` + fused FP32 `Adam` (`eps=1e-20`) with a dedicated Borkar slow-timescale router
     parameter group (`lr_router = adam_lr * (1.25 / sqrt(D))`, clipped independently from trunk 1D/3D scales & `sconv`s).
  4. Smooth proportional-tanh auxiliary-loss-free `expert_bias` load balancing (`ctrl = tanh(4 * rel_err) + 0.5 * rel_err`,
     `gamma = 0.003`, `clip = 0.60` spanning `1.20 > 1.00` full sigmoid range), frozen during WSD cooldown.
  5. Cooldown Frobenius-Sphere SWA (`Sphere-SWA`, retracting averaged Muon & `lm_head` weights onto their exact
     Frobenius spheres and unit-normalizing averaged `router_w` rows).
"""
import math
import os
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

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


def norm_preserving(P: torch.Tensor, U: torch.Tensor, lr: torch.Tensor) -> torch.Tensor:
    pn = torch.linalg.matrix_norm(P, keepdim=True)
    un = torch.linalg.matrix_norm(U, keepdim=True).clamp(min=1e-10)
    newp = P - lr * U * pn / un
    return newp / torch.linalg.matrix_norm(newp, keepdim=True).clamp(min=1e-10) * pn


def _muon_shard_step_col(
    P_sh: torch.Tensor,
    g_raw_sh: torch.Tensor,
    buf_sh: torch.Tensor,
    v_buf_sh: torch.Tensor,
    clip_coef: torch.Tensor,
    mom: torch.Tensor,
    lr: torch.Tensor,
    v_alpha: torch.Tensor,
    bc2: torch.Tensor,
    act_dtype: torch.dtype,
) -> torch.Tensor:
    """True-Axis NorMuonH shard step with per-slice `has_g` freeze guard for sparse/padded slices."""
    g_sh = g_raw_sh.float() * clip_coef
    has_g = torch.linalg.matrix_norm(g_sh, keepdim=True) > 0.0
    buf_cand = buf_sh * mom + g_sh
    buf_new = torch.where(has_g, buf_cand, buf_sh)
    buf_sh.copy_(buf_new)
    U_sh = g_sh + mom * buf_new
    O = polar_express_fp32(U_sh)
    v_dim = -2 if P_sh.shape[-2] < P_sh.shape[-1] else -1
    v_mean = O.square().mean(dim=v_dim, keepdim=True)
    v_cand = torch.lerp(v_buf_sh, v_mean, v_alpha)
    v_new = torch.where(has_g, v_cand, v_buf_sh)
    v_buf_sh.copy_(v_new)
    v_hat = (v_new / bc2).clamp(min=1e-12)
    O_eq = O * v_hat.rsqrt()
    candP = norm_preserving(P_sh, O_eq, lr)
    newP = torch.where(has_g, candP, P_sh)
    P_sh.copy_(newP)
    return newP.to(act_dtype)


def _adamh_sharded_part1(
    W_sh: torch.Tensor,
    g_sh: torch.Tensor,
    mu_sh: torch.Tensor,
    nu_sh: torch.Tensor,
    clip_coef: torch.Tensor,
    b1: float,
    one_m_b2_t: torch.Tensor,
    bc1: torch.Tensor,
    bc2: torch.Tensor,
    eps: float,
):
    gf = g_sh.float() * clip_coef
    mu_sh.lerp_(gf, 1.0 - b1)
    nu_sh.lerp_(gf * gf, one_m_b2_t)
    u_sh = (mu_sh / bc1) / ((nu_sh / bc2).sqrt() + eps)
    wf = W_sh.double()
    uf = u_sh.double()
    scalars = torch.stack((uf.square().sum(), (wf * uf).sum(), wf.square().sum()))
    return u_sh, scalars


def _adamh_sharded_part2(
    W_sh: torch.Tensor,
    u_sh: torch.Tensor,
    scalars_tot: torch.Tensor,
    lr: torch.Tensor,
    act_dtype: torch.dtype,
) -> torch.Tensor:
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


_muon_shard_c = _muon_shard_step_col
_adamh_sh1_c = _adamh_sharded_part1
_adamh_sh2_c = _adamh_sharded_part2


def compile_optim_helpers(device=None, **kw):
    global _muon_shard_c, _adamh_sh1_c, _adamh_sh2_c
    # Prevent FailOnRecompileLimitHit across distinct static Muon bucket shapes (KNOWN_FAILURES.md #7)
    for _attr, _lim in (
        ("cache_size_limit", 64),
        ("recompile_limit", 64),
        ("accumulated_cache_size_limit", 512),
        ("accumulated_recompile_limit", 512),
    ):
        if hasattr(torch._dynamo.config, _attr):
            setattr(torch._dynamo.config, _attr, max(_lim, int(getattr(torch._dynamo.config, _attr))))
    if device is not None and torch.device(device).type != "cuda" and "backend" not in kw:
        kw = dict(kw, backend="aot_eager")
    _muon_shard_c = torch.compile(_muon_shard_step_col, **kw)
    _adamh_sh1_c = torch.compile(_adamh_sharded_part1, **kw)
    _adamh_sh2_c = torch.compile(_adamh_sharded_part2, **kw)


class ZeRO1EMOMuonH:
    """8-GPU ZeRO-1 `PE-NorMuonH` + Sharded `lm_head` `AdamH` + Two-Timescale Flat `Adam` + `Sphere-SWA`."""

    def __init__(
        self,
        model: nn.Module,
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
        spec_lr_exp: float = 0.30,
        router_lr_coef: float = 1.25,
    ):
        self.model = model
        self.rank, self.world = int(rank), int(world)
        self.m_target = float(momentum)
        self.b1 = float(beta1)
        self.b2 = float(beta2)
        self.muon_b2 = float(muon_beta2)
        self.horizon_b2 = bool(horizon_b2)
        self.eps = float(eps)
        self.mgn = float(max_grad_norm)
        self.mom_warm_steps = int(mom_warm_steps)

        dev = model.embed.weight.device
        self.dev = dev
        self.act_dtype = (
            torch.bfloat16
            if (dev.type == "cuda" or os.environ.get("NANOTB_CPU_BF16_TEST") == "1")
            else torch.float32
        )

        # 1. Partition parameters into disjoint sets:
        #    - `head`: `model.lm_head.weight` (2D -> sharded AdamH)
        #    - `muon_entries`: `(param, count_slices, is_3d, is_transposed, group_tag)` for:
        #        * every `nn.Linear.weight` inside `model.layers` (2D),
        #        * every `blk.emo.{w_gate, w_up, w_down}` (3D `[E, r, c]`, unstacked along dim 0).
        #    - `adam_params`: `[model.embed.weight]` + `trunk_adam_params` + `router_params` (`router_w`, `bos_router_logits`).
        self.head = model.lm_head.weight
        muon_param_ids = set()
        router_param_ids = set()
        self.muon_entries = []
        self.emo_modules = []
        self.router_params = []
        self.router_w_params = []

        for blk in model.layers:
            for mod in blk.modules():
                if isinstance(mod, nn.Linear):
                    p = mod.weight
                    assert p.ndim == 2, f"Expected 2D Linear weight, got {p.shape}"
                    if id(p) not in muon_param_ids:
                        muon_param_ids.add(id(p))
                        r, c = int(p.shape[0]), int(p.shape[1])
                        is_tr = r > c
                        d_out, d_in = (c, r) if is_tr else (r, c)
                        self.muon_entries.append({
                            "param": p,
                            "n_slices": 1,
                            "is_3d": False,
                            "is_tr": is_tr,
                            "key": ("lin", d_out, d_in),
                        })
            if getattr(blk, "use_emo", False):
                emo = blk.emo
                self.emo_modules.append(emo)
                for p in (emo.w_gate, emo.w_up, emo.w_down):
                    assert p.ndim == 3, f"Expected 3D EMO expert stack, got {p.shape}"
                    muon_param_ids.add(id(p))
                    E, r, c = int(p.shape[0]), int(p.shape[1]), int(p.shape[2])
                    is_tr = r > c
                    d_out, d_in = (c, r) if is_tr else (r, c)
                    self.muon_entries.append({
                        "param": p,
                        "n_slices": E,
                        "is_3d": True,
                        "is_tr": is_tr,
                        "key": ("spec", d_out, d_in),
                    })
                for rp in (emo.router_w, emo.bos_router_logits):
                    if id(rp) not in router_param_ids:
                        router_param_ids.add(id(rp))
                        self.router_params.append(rp)
                self.router_w_params.append(emo.router_w)

        hidden_d = int(model.embed.weight.shape[1])
        if self.emo_modules:
            emo0 = self.emo_modules[0]
            self.spec_lr_mult = float((float(emo0.K) / float(max(1, emo0.E))) ** float(spec_lr_exp))
        else:
            self.spec_lr_mult = 1.0
        self.router_lr_scale = float(router_lr_coef) / math.sqrt(float(max(1, hidden_d)))

        # Verify every Muon matrix slice is strictly non-zero at init so `norm_preserving` never divides 0/0
        for ent in self.muon_entries:
            p = ent["param"]
            if ent["is_3d"]:
                min_n = float(torch.linalg.matrix_norm(p.detach().float()).min().item())
            else:
                min_n = float(torch.linalg.matrix_norm(p.detach().float()).item())
            assert min_n > 0.0, f"Zero-initialized parameter routed to MuonH: shape={tuple(p.shape)}"

        # Group slices by `(tag, d_out, d_in)` and build ZeRO-1 sharded FP32 master + BF16 active buffers
        self.groups = {}
        for e_idx, ent in enumerate(self.muon_entries):
            key = ent["key"]
            grp = self.groups.setdefault(key, [])
            ent["slot_start"] = len(grp)
            for s in range(ent["n_slices"]):
                grp.append((e_idx, s))

        self.P_sh = {}
        self.buf_sh = {}
        self.v_bufs = {}
        self.valid_mask_sh = {}
        self.has_padding = {}
        self.cnt_by_key = {}
        self.tot_by_key = {}
        self.per_by_key = {}
        self.w_act_tot = {}
        self.g_tot_buf = {}
        self.g_sh_buf = {}

        def _extract_canon_slice_f32(e_idx: int, sub_s: int) -> torch.Tensor:
            ent = self.muon_entries[e_idx]
            p = ent["param"].detach().float()
            mat = p[sub_s] if ent["is_3d"] else p
            return mat.t().contiguous() if ent["is_tr"] else mat.contiguous()

        for key, items in self.groups.items():
            _, d_out, d_in = key
            v_shape_2d = (1, d_in) if d_out < d_in else (d_out, 1)
            cnt = len(items)
            per = (cnt + self.world - 1) // self.world if self.world > 1 else cnt
            tot = per * self.world if self.world > 1 else cnt
            self.cnt_by_key[key] = cnt
            self.per_by_key[key] = per
            self.tot_by_key[key] = tot
            self.has_padding[key] = (tot != cnt)

            padded_items = items + [items[0]] * (tot - cnt)
            s0, s1 = (self.rank * per, (self.rank + 1) * per) if self.world > 1 else (0, cnt)
            self.P_sh[key] = torch.stack(
                [_extract_canon_slice_f32(*padded_items[k]) for k in range(s0, s1)]
            ).contiguous().to(dev)
            self.buf_sh[key] = torch.zeros_like(self.P_sh[key])
            self.v_bufs[key] = torch.zeros((per,) + v_shape_2d, dtype=torch.float32, device=dev)
            vm = [1.0 if (s0 + k) < cnt else 0.0 for k in range(per)]
            self.valid_mask_sh[key] = torch.tensor(vm, dtype=torch.float32, device=dev).view(per, 1, 1)

            w_tot = torch.stack(
                [_extract_canon_slice_f32(*padded_items[k]).to(self.act_dtype) for k in range(tot)]
            ).contiguous().to(dev)
            self.w_act_tot[key] = w_tot
            self.g_tot_buf[key] = torch.zeros((tot, d_out, d_in), dtype=torch.float32, device=dev)
            self.g_sh_buf[key] = torch.zeros((per, d_out, d_in), dtype=torch.float32, device=dev)

        # Cast Muon forward parameters to `act_dtype` (BF16 on CUDA) now that exact FP32 master weights live in `P_sh`!
        self._muon_params_list = [ent["param"] for ent in self.muon_entries]
        for p in self._muon_params_list:
            if p.dtype != self.act_dtype:
                p.data = p.data.to(self.act_dtype)
        self._build_muon_writeback_lists()
        self._writeback_act_to_model()

        # 2. 8x ZeRO-1 Sharded `lm_head` Global-Frobenius AdamH (`[4096, D]`/rank on 8 GPUs)
        V, D = int(self.head.shape[0]), int(self.head.shape[1])
        self.head_vocab = V
        self.head_per_rank = (V + self.world - 1) // self.world if self.world > 1 else V
        self.head_vocab_pad = self.head_per_rank * self.world if self.world > 1 else V
        self.head_r0 = self.rank * self.head_per_rank if self.world > 1 else 0
        self.head_r1 = min(V, self.head_r0 + self.head_per_rank)
        self.head_valid_rows = max(0, self.head_r1 - self.head_r0)

        self.head_act_pad = torch.zeros((self.head_vocab_pad, D), dtype=self.act_dtype, device=dev)
        self.head_act_pad[:V].copy_(self.head.detach().to(self.act_dtype))
        self.head_act = self.head_act_pad[:V]

        self.head_sh = torch.zeros((self.head_per_rank, D), dtype=torch.float32, device=dev)
        if self.head_valid_rows > 0:
            self.head_sh[:self.head_valid_rows].copy_(self.head.detach()[self.head_r0:self.head_r1].float())
        self.h_mu_sh = torch.zeros_like(self.head_sh)
        self.h_nu_sh = torch.zeros_like(self.head_sh)
        self.g_head_sh = torch.zeros_like(self.head_sh)
        self.g_head_acc = torch.zeros_like(self.head_sh)
        self._has_head_acc = False

        self.t = 0
        self.cum_b1 = 1.0
        self.cum_b2_head = 1.0
        self.cum_b2_muon = 1.0

        pin_sched = (dev.type == "cuda")
        self._sched_cpu = torch.zeros(10, dtype=torch.float32, pin_memory=pin_sched)
        self._sched_gpu = torch.zeros(10, dtype=torch.float32, device=dev)

        # 3. Zero-copy flat FP32 `Adam` (`eps=1e-20`) over `[embed]` + `trunk_adam` + `router_params`
        self.emb = model.embed.weight
        excl_ids = muon_param_ids | router_param_ids | {id(self.head), id(self.emb)}
        self.trunk_adam_params = [p for p in model.parameters() if id(p) not in excl_ids]
        self.adam_params = [self.emb] + self.trunk_adam_params + self.router_params
        for p in self.adam_params:
            assert p.dtype == torch.float32, f"Expected FP32 Adam parameter, got {p.dtype}"

        n_all = sum(p.numel() for p in model.parameters())
        n_part = (
            sum(p.numel() for p in self._muon_params_list)
            + self.head.numel()
            + sum(p.numel() for p in self.adam_params)
        )
        assert n_part == n_all, f"Parameter accounting mismatch in ZeRO1EMOMuonH: {n_part} != {n_all}"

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
        emb_n = self.emb.numel()
        trunk_n = sum(p.numel() for p in self.trunk_adam_params)
        router_n = sum(p.numel() for p in self.router_params)
        self._adam_clip_slices = [
            self.adam_flat_buf[:emb_n],
            self.adam_flat_buf[emb_n : emb_n + trunk_n],
        ]
        if router_n > 0:
            self._adam_clip_slices.append(self.adam_flat_buf[emb_n + trunk_n :])
        self._init_adam()

        # 4. Auxiliary-loss-free EMO expert count accumulator across microbatches & ranks
        self._total_emo_passes = sum(emo.num_passes for emo in self.emo_modules)
        self._emo_E = self.emo_modules[0].E if self.emo_modules else 0
        if self._total_emo_passes > 0:
            self._emo_counts_acc = torch.zeros((self._total_emo_passes, self._emo_E), dtype=torch.float32, device=dev)
        else:
            self._emo_counts_acc = None

        # 5. Cooldown Frobenius-Sphere SWA state
        self._swa_steps = 0
        self._swa_P_sh = None
        self._swa_head_sh = None
        self._swa_adam = None
        self._raw_adam_backup = None

    def _init_adam(self):
        base_group = [self.emb] + self.trunk_adam_params
        param_groups = [{"params": base_group, "lr": 0.0, "lr_scale": 1.0}]
        if self.router_params:
            param_groups.append({"params": self.router_params, "lr": 0.0, "lr_scale": self.router_lr_scale})
        self.adam = torch.optim.Adam(
            param_groups,
            lr=0.0,
            betas=(self.b1, self.b2),
            eps=self.eps,
            weight_decay=0.0,
            fused=(self.dev.type == "cuda"),
        )

    def _build_muon_writeback_lists(self):
        """Prebuilds view pairs so unpacking `w_act_tot` -> `model.layers` is ONE `torch._foreach_copy_`."""
        self._wb_dsts = []
        self._wb_srcs = []
        for ent in self.muon_entries:
            p = ent["param"]
            key = ent["key"]
            s0 = ent["slot_start"]
            n_s = ent["n_slices"]
            if ent["is_3d"]:
                blk_view = self.w_act_tot[key][s0 : s0 + n_s]
                src = blk_view.transpose(-2, -1) if ent["is_tr"] else blk_view
            else:
                mat_view = self.w_act_tot[key][s0]
                src = mat_view.t() if ent["is_tr"] else mat_view
            self._wb_dsts.append(p.data)
            self._wb_srcs.append(src)

    @torch.no_grad()
    def _writeback_act_to_model(self):
        if self._wb_dsts:
            torch._foreach_copy_(self._wb_dsts, self._wb_srcs)

    @torch.no_grad()
    def warmup_compiled_helpers(self):
        one = torch.ones((), dtype=torch.float32, device=self.dev)
        zero = torch.zeros((), dtype=torch.float32, device=self.dev)
        mom = torch.tensor(0.90, dtype=torch.float32, device=self.dev)
        va = torch.tensor(0.05, dtype=torch.float32, device=self.dev)
        omb2 = torch.tensor(1.0 - self.b2, dtype=torch.float32, device=self.dev)
        for key in self.groups:
            p_tmp = self.P_sh[key].clone()
            g_tmp = torch.zeros_like(self.g_sh_buf[key])
            b_tmp = torch.zeros_like(self.buf_sh[key])
            v_tmp = torch.zeros_like(self.v_bufs[key])
            _ = _muon_shard_c(p_tmp, g_tmp, b_tmp, v_tmp, one, mom, zero, va, one, self.act_dtype)
        h_tmp = self.head_sh.clone()
        gh_tmp = torch.zeros_like(self.g_head_sh)
        hm_tmp = torch.zeros_like(self.h_mu_sh)
        hn_tmp = torch.zeros_like(self.h_nu_sh)
        u_tmp, sc_tmp = _adamh_sh1_c(h_tmp, gh_tmp, hm_tmp, hn_tmp, one, self.b1, omb2, one, one, self.eps)
        _ = _adamh_sh2_c(h_tmp, u_tmp, sc_tmp, zero, self.act_dtype)

    @torch.no_grad()
    def reset_from_model(self):
        for key, items in self.groups.items():
            cnt = self.cnt_by_key[key]
            per = self.per_by_key[key]
            tot = self.tot_by_key[key]
            padded_items = items + [items[0]] * (tot - cnt)
            s0 = self.rank * per if self.world > 1 else 0
            for k in range(per):
                e_idx, sub_s = padded_items[s0 + k]
                ent = self.muon_entries[e_idx]
                p = ent["param"].detach().float()
                mat = p[sub_s] if ent["is_3d"] else p
                self.P_sh[key][k].copy_(mat.t() if ent["is_tr"] else mat)
            for k in range(tot):
                e_idx, sub_s = padded_items[k]
                ent = self.muon_entries[e_idx]
                p = ent["param"].detach()
                mat = p[sub_s] if ent["is_3d"] else p
                self.w_act_tot[key][k].copy_((mat.t() if ent["is_tr"] else mat).to(self.act_dtype))
            self.buf_sh[key].zero_()
            self.v_bufs[key].zero_()
        self._build_muon_writeback_lists()
        self._writeback_act_to_model()

        self.head_act_pad.zero_()
        self.head_act_pad[:self.head_vocab].copy_(self.head.detach().to(self.act_dtype))
        self.head_sh.zero_()
        if self.head_valid_rows > 0:
            self.head_sh[:self.head_valid_rows].copy_(self.head.detach()[self.head_r0:self.head_r1].float())
        self.h_mu_sh.zero_()
        self.h_nu_sh.zero_()
        self.g_head_sh.zero_()
        self.g_head_acc.zero_()
        self._has_head_acc = False
        if self._emo_counts_acc is not None:
            self._emo_counts_acc.zero_()
        for emo in self.emo_modules:
            emo.expert_bias.zero_()
            emo._last_counts.zero_()

        self.t = 0
        self.cum_b1 = 1.0
        self.cum_b2_head = 1.0
        self.cum_b2_muon = 1.0
        self._swa_steps = 0
        self._swa_P_sh = None
        self._swa_head_sh = None
        self._swa_adam = None
        self._raw_adam_backup = None
        self._init_adam()

    @torch.no_grad()
    def zero_grads(self):
        for p in self._muon_params_list:
            p.grad = None
        self.adam_flat_buf.zero_()
        for fv, p in zip(self._adam_flat_views, self.adam_params):
            if p.grad is not fv:
                p.grad = fv
        self.g_head_acc.zero_()
        self._has_head_acc = False
        if self._emo_counts_acc is not None:
            self._emo_counts_acc.zero_()

    @torch.no_grad()
    def accum_emo_counts(self):
        """Accumulates per-pass routed expert counts from the just-completed microbatch."""
        if self._emo_counts_acc is None:
            return
        row = 0
        for emo in self.emo_modules:
            np_e = emo.num_passes
            self._emo_counts_acc[row : row + np_e].add_(emo._last_counts.to(torch.float32))
            row += np_e

    @torch.no_grad()
    def update_emo_biases(self, gamma: float, clip: float = 0.60):
        """Smooth proportional-tanh auxiliary-loss-free load-balancing update across all ranks and microbatches."""
        if self._emo_counts_acc is None or gamma <= 0.0:
            return
        if dist.is_initialized() and self.world > 1:
            dist.all_reduce(self._emo_counts_acc, op=dist.ReduceOp.SUM)
        mean_c = self._emo_counts_acc.mean(dim=-1, keepdim=True)
        active = (mean_c > 0.0).to(torch.float32)
        rel_err = (mean_c - self._emo_counts_acc) / mean_c.clamp(min=1.0)
        ctrl = torch.tanh(4.0 * rel_err) + 0.5 * rel_err
        delta = ctrl * (float(gamma) * active)
        row = 0
        for emo in self.emo_modules:
            np_e = emo.num_passes
            b = emo.expert_bias
            b.add_(delta[row : row + np_e])
            b.sub_(b.mean(dim=-1, keepdim=True))
            b.clamp_(-float(clip), float(clip))
            row += np_e

    @torch.no_grad()
    def load_stats(self) -> tuple[float, float]:
        """Returns `(max_over_avg_load, dead_expert_frac)` from the most recent global `_emo_counts_acc`."""
        if self._emo_counts_acc is None or self._emo_counts_acc.numel() == 0:
            return 1.0, 0.0
        mean_c = self._emo_counts_acc.mean(dim=-1, keepdim=True)
        active_rows = (mean_c.squeeze(-1) > 0.0)
        if not bool(active_rows.any()):
            return 1.0, 0.0
        c_act = self._emo_counts_acc[active_rows]
        m_act = mean_c[active_rows].clamp(min=1.0)
        max_over_avg = float((c_act / m_act).max().item())
        dead_frac = float((c_act <= 0.0).to(torch.float32).mean().item())
        return max_over_avg, dead_frac

    @torch.no_grad()
    def _extract_head_shard_grad(self, gW_full_or_pad, head_works_list):
        use_dist = dist.is_initialized() and self.world > 1
        is_gloo = use_dist and dist.get_backend() == "gloo"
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

    @torch.no_grad()
    def accum_head_microbatch(self, gW_full_or_pad, head_works_list, scale: float):
        """Accumulates `scale * g_head_sh` on intermediate microbatches (`m_idx < grad_accum - 1`)."""
        self._extract_head_shard_grad(gW_full_or_pad, head_works_list)
        self.g_head_acc.add_(self.g_head_sh, alpha=float(scale))
        self._has_head_acc = True

    @torch.no_grad()
    def update_swa(self, swa_decay: float = 0.0):
        """Zero-communication sharded FP32 Cooldown SWA (`swa_decay == 0.0` = exact arithmetic running mean)."""
        if self._swa_steps == 0 or self._swa_P_sh is None:
            self._swa_P_sh = {k: v.detach().clone() for k, v in self.P_sh.items()}
            self._swa_head_sh = self.head_sh.detach().clone()
            self._swa_adam = [p.detach().float().clone() for p in self.adam_params]
            self._swa_steps = 1
            return
        self._swa_steps += 1
        if swa_decay <= 0.0:
            alpha = 1.0 / float(self._swa_steps)
        else:
            d = min(float(swa_decay), (1.0 + self._swa_steps) / (2.0 + self._swa_steps))
            alpha = 1.0 - d
        swa_list = [self._swa_P_sh[k] for k in self.groups] + [self._swa_head_sh]
        cur_list = [self.P_sh[k] for k in self.groups] + [self.head_sh]
        torch._foreach_lerp_(swa_list, cur_list, alpha)
        for sp, p in zip(self._swa_adam, self.adam_params):
            sp.lerp_(p.detach().float(), alpha)

    @torch.no_grad()
    def sync_fp32_to_model(self, use_swa: bool = False):
        """Gathers sharded FP32 master weights (or Frobenius-Sphere-retracted SWA weights) into `self.model`."""
        use_dist = dist.is_initialized() and self.world > 1
        use_s = bool(use_swa and self._swa_steps > 0 and self._swa_P_sh is not None)
        rw_id_set = {id(rp) for rp in self.router_w_params}

        if use_s:
            if self._raw_adam_backup is None:
                self._raw_adam_backup = [p.detach().clone() for p in self.adam_params]
            for sp, p in zip(self._swa_adam, self.adam_params):
                if id(p) in rw_id_set:
                    p.copy_(F.normalize(sp.float(), dim=-1, eps=1e-6).to(p.dtype))
                else:
                    p.copy_(sp.to(p.dtype))
        elif self._raw_adam_backup is not None:
            for rp, p in zip(self._raw_adam_backup, self.adam_params):
                p.copy_(rp.to(p.dtype))

        # Gather Muon shards (with exact Frobenius-Sphere retraction per matrix when `use_s` is True!)
        for key in self.groups:
            cnt = self.cnt_by_key[key]
            tot = self.tot_by_key[key]
            _, d_out, d_in = key
            raw_sh = self.P_sh[key]
            if use_s:
                swa_sh = self._swa_P_sh[key]
                pn = torch.linalg.matrix_norm(raw_sh, keepdim=True)
                sn = torch.linalg.matrix_norm(swa_sh, keepdim=True).clamp(min=1e-12)
                src_sh = (swa_sh * (pn / sn)).contiguous()
            else:
                src_sh = raw_sh
            if use_dist:
                full_fp32 = torch.empty((tot, d_out, d_in), dtype=torch.float32, device=self.dev)
                dist.all_gather_into_tensor(full_fp32, src_sh)
                src_tot = full_fp32
            else:
                src_tot = src_sh
            self.w_act_tot[key][:cnt].copy_(src_tot[:cnt].to(self.act_dtype))
        self._writeback_act_to_model()

        # Gather `lm_head` shards (with exact global Frobenius-Sphere retraction when `use_s` is True!)
        V, D = self.head_vocab, self.head.shape[1]
        if use_dist:
            full_raw = torch.empty((self.head_vocab_pad, D), dtype=torch.float32, device=self.dev)
            dist.all_gather_into_tensor(full_raw, self.head_sh)
            if use_s:
                full_swa = torch.empty((self.head_vocab_pad, D), dtype=torch.float32, device=self.dev)
                dist.all_gather_into_tensor(full_swa, self._swa_head_sh)
                rn = torch.linalg.matrix_norm(full_raw[:V].double())
                sn = torch.linalg.matrix_norm(full_swa[:V].double()).clamp(min=1e-12)
                head_out = (full_swa[:V] * float((rn / sn).item()))
            else:
                head_out = full_raw[:V]
        else:
            if use_s:
                rn = torch.linalg.matrix_norm(self.head_sh[:V].double())
                sn = torch.linalg.matrix_norm(self._swa_head_sh[:V].double()).clamp(min=1e-12)
                head_out = (self._swa_head_sh[:V] * float((rn / sn).item()))
            else:
                head_out = self.head_sh[:V]
        self.head.copy_(head_out.to(self.head.dtype))
        self.head_act_pad[:V].copy_(head_out.to(self.act_dtype))

    @torch.no_grad()
    def step(
        self,
        lr: float,
        adam_lr: float,
        gW_full_or_pad,
        head_works_list,
        mom_cd_frac: float = 0.0,
        batch_mult: float = 1.0,
        final_microbatch_scale: float = 1.0,
    ):
        self.t += 1
        stats = {}
        dev = self.dev
        use_dist = dist.is_initialized() and self.world > 1
        is_gloo = use_dist and dist.get_backend() == "gloo"

        # 0. Momentum schedule + token-horizon-invariant `beta2_eff = beta2 ** batch_mult`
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
        self._sched_cpu[8] = float(lr) * self.spec_lr_mult
        self._sched_gpu.copy_(self._sched_cpu, non_blocking=True)
        lr_t = self._sched_gpu[0]
        mom_t = self._sched_gpu[1]
        v_alpha_muon = self._sched_gpu[2]
        bc2_muon = self._sched_gpu[3]
        one_m_b2_h = self._sched_gpu[4]
        bc1_h = self._sched_gpu[5]
        bc2_h = self._sched_gpu[6]
        lr_spec_t = self._sched_gpu[8]

        # 1. Launch async `all_reduce` on zero-copy flat FP32 `adam_flat_buf`
        for fv, p in zip(self._adam_flat_views, self.adam_params):
            if p.grad is not fv:
                if p.grad is not None:
                    fv.copy_(p.grad)
                p.grad = fv
        adam_work = dist.all_reduce(self.adam_flat_buf, op=dist.ReduceOp.AVG, async_op=True) if use_dist else None

        # 2. Pack Muon parameter grads (`2D` Linear + `3D` EMO specialists) into FP32 `g_tot_buf` & launch `reduce_scatter`
        for key in self.groups:
            if self.has_padding[key]:
                self.g_tot_buf[key].zero_()
        dsts, srcs = [], []
        for ent in self.muon_entries:
            pg = ent["param"].grad
            key = ent["key"]
            s0 = ent["slot_start"]
            n_s = ent["n_slices"]
            if pg is not None:
                if ent["is_3d"]:
                    dst_v = self.g_tot_buf[key][s0 : s0 + n_s]
                    src_v = pg.transpose(-2, -1) if ent["is_tr"] else pg
                else:
                    dst_v = self.g_tot_buf[key][s0]
                    src_v = pg.t() if ent["is_tr"] else pg
                dsts.append(dst_v)
                srcs.append(src_v)
            else:
                self.g_tot_buf[key][s0 : s0 + n_s].zero_()
        if dsts:
            torch._foreach_copy_(dsts, srcs)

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
                per = self.per_by_key[key]
                r0 = self.rank * per
                self.g_sh_buf[key].copy_(self.g_tot_buf[key][r0 : r0 + per])
            else:
                self.g_sh_buf[key].copy_(self.g_tot_buf[key])

        # 3. OVERLAP WINDOW #1: Run 8x-sharded `lm_head` AdamH Part 1 while Muon RS + Adam AR fly!
        self._extract_head_shard_grad(gW_full_or_pad, head_works_list)
        if self._has_head_acc:
            self.g_head_sh.mul_(float(final_microbatch_scale)).add_(self.g_head_acc)
            self.g_head_acc.zero_()
            self._has_head_acc = False
        elif final_microbatch_scale != 1.0:
            self.g_head_sh.mul_(float(final_microbatch_scale))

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

        # 4. Wait for Muon `reduce_scatter`, mask padded slots, + compute exact global `gnorm_muon`
        for wk in rs_works:
            wk.wait()

        sq_muon = torch.zeros((), dtype=torch.float32, device=dev)
        for key in self.groups:
            if self.has_padding[key]:
                self.g_sh_buf[key].mul_(self.valid_mask_sh[key])
            sq_muon = sq_muon + self.g_sh_buf[key].float().square().sum()
        if use_dist:
            dist.all_reduce(sq_muon, op=dist.ReduceOp.SUM)
        gnorm_muon = sq_muon.sqrt()
        stats["gnorm_muon"] = gnorm_muon
        clip_muon = torch.clamp(self.mgn / gnorm_muon.clamp(min=1e-12), max=1.0)

        # 5. Finish `lm_head` AdamH Part 2 + launch async BF16 `all_gather_into_tensor` into `head_act_pad`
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

        # 6. Run batched PolarExpress True-Axis NorMuonH per bucket + launch async BF16 `all_gather_into_tensor`
        for key in self.groups:
            lr_bucket = lr_spec_t if key[0] == "spec" else lr_t
            newP_bf16_sh = _muon_shard_c(
                self.P_sh[key], self.g_sh_buf[key], self.buf_sh[key], self.v_bufs[key],
                clip_muon, mom_t, lr_bucket, v_alpha_muon, bc2_muon, self.act_dtype,
            ).contiguous()
            if use_dist:
                ag_srcs.append(newP_bf16_sh)
                ag_works.append(dist.all_gather_into_tensor(self.w_act_tot[key], newP_bf16_sh, async_op=True))
            else:
                self.w_act_tot[key].copy_(newP_bf16_sh)

        # 7. OVERLAP WINDOW #2: 3-slice `(embed, trunk_adam, router)` clip + fused FP32 Adam while `all_gather`s fly!
        if adam_work is not None:
            adam_work.wait()
        clip_norms = torch._foreach_norm(self._adam_clip_slices)
        for sl, n in zip(self._adam_clip_slices, clip_norms):
            sl.mul_(torch.clamp(self.mgn / n.clamp(min=1e-12), max=1.0))
        stats["gnorm_emb"] = clip_norms[0]
        stats["gnorm_adam"] = clip_norms[1]
        stats["gnorm_router"] = clip_norms[2] if len(clip_norms) > 2 else clip_norms[1].new_zeros(())

        for grp in self.adam.param_groups:
            grp["lr"] = float(adam_lr) * float(grp.get("lr_scale", 1.0))
            grp["betas"] = (self.b1, b2_head_eff)
        self.adam.step()

        # Re-normalize unit-sphere `router_w` rows so their Euclidean norms never drift in FP32 Adam
        if self.router_w_params and float(adam_lr) > 0.0:
            for rw in self.router_w_params:
                rw.copy_(F.normalize(rw.float(), dim=-1, eps=1e-6))

        for wk in ag_works:
            wk.wait()
        self._writeback_act_to_model()
        return stats
