"""Generic 8x ZeRO-1 Canonical PE-NorMuonH + Sharded Hyperball AdamH + Flat AdamW + Dual-Horizon Spherical SWA
(`sr-12/exp03-a15m-inkling2-moe`).

Works seamlessly with BOTH dense `Inkling2Mini` (`moe_experts=0`) and `Inkling2MoE` (`moe_experts=8`):
  1. `lm_head.weight` (`[V, D]`): 8x ZeRO-1 Sharded Global-Frobenius `AdamH` compatible with 396-CTA `CK.FusedDenseBF16CE`
     (`self.head_act` BF16 full weight + pre-backward async `reduce_scatter_tensor` into `self.g_head_sh`).
  2. All 2-D `model.layers.*` matrices + `E` slices of 3-D `*_exp` MoE expert banks (`w_gate_exp`, `w_up_exp`, `w_down_exp`):
     canonicalized to `(max(r, c), min(r, c))` (`d_out >= d_in`, 100% True-Axis `NorMuon` algebraically equivalent) and
     sharded across ranks with FP32 `reduce_scatter_tensor(..., op=AVG)` -> `PolarExpress-5` -> `NorMuonH` -> BF16 `all_gather`.
     At `E=8` on `8xH100`, all `288` routed expert matrices (`[768, 512]`) form a single zero-padding `36`/rank bucket!
  3. `embed.weight` (`wd=embed_wd`) + 1-D norms/scales/queries + 3-D convs/queries + `router_w` (`wd=0.0`):
     zero-copy flat FP32 grad buffer (`adam_flat_buf`), single `all_reduce`, separate `(embed, other)` norm clip, fused `AdamW`.
  4. Sharded FP32 Dual-Horizon Frobenius-Sphere SWA (`wide` `[0.76..1.00]` & `tail` `[0.88..1.00]`):
     zero-communication sharded FP32 accumulation during cooldown, reprojected onto exact `P_0` / `W_head_0` Frobenius spheres
     at evaluation (`Ren et al. 2026`, `Izmailov et al. 2018`).
"""
import math
import os
import torch
import torch.distributed as dist
import lexical as LEX

torch._dynamo.config.recompile_limit = max(64, getattr(torch._dynamo.config, "recompile_limit", 8))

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


def norm_preserving(
    P: torch.Tensor, P0_norm: torch.Tensor, U: torch.Tensor, lr: torch.Tensor, r_mult: torch.Tensor
) -> torch.Tensor:
    pn = torch.linalg.matrix_norm(P, keepdim=True)
    un = torch.linalg.matrix_norm(U, keepdim=True).clamp(min=1e-10)
    newp = P - lr * U * pn / un
    return newp / torch.linalg.matrix_norm(newp, keepdim=True).clamp(min=1e-10) * (P0_norm * r_mult)


def _muon_shard_step_row(
    P_sh: torch.Tensor,
    P0_norm_sh: torch.Tensor,
    g_raw_sh: torch.Tensor,
    buf_sh: torch.Tensor,
    v_buf_sh: torch.Tensor,
    clip_coef: torch.Tensor,
    mom: torch.Tensor,
    lr: torch.Tensor,
    v_alpha: torch.Tensor,
    bc2: torch.Tensor,
    r_mult: torch.Tensor,
    act_dtype: torch.dtype,
) -> torch.Tensor:
    """Canonical `d_out >= d_in` True-Axis PE-NorMuonH shard step with exact `P0_norm * r_mult` target sphere."""
    g_sh = g_raw_sh.float() * clip_coef
    buf_sh.mul_(mom).add_(g_sh)
    U_sh = g_sh + mom * buf_sh
    O = polar_express_fp32(U_sh)
    v_mean = O.square().mean(dim=-1, keepdim=True)
    v_buf_sh.lerp_(v_mean, v_alpha)
    v_hat = v_buf_sh / bc2
    O_eq = O * v_hat.clamp(min=1e-12).rsqrt()
    newP = norm_preserving(P_sh, P0_norm_sh, O_eq, lr, r_mult)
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
    row_eq_scale: float = 0.0,
    r0_priv: float = 1.0,
    s_eq: int = 0,
    valid_mask=None,
):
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


_muon_shard_c_row = _muon_shard_step_row
_adamh_sh1_c = _adamh_sharded_part1
_adamh_sh2_c = _adamh_sharded_part2


def compile_optim_helpers(**kw):
    global _muon_shard_c_row, _adamh_sh1_c, _adamh_sh2_c
    _muon_shard_c_row = torch.compile(_muon_shard_step_row, **kw)
    _adamh_sh1_c = torch.compile(_adamh_sharded_part1, **kw)
    _adamh_sh2_c = torch.compile(_adamh_sharded_part2, **kw)


enable_compiled_helpers = compile_optim_helpers


class GenericZeRO1MuonH:
    """8x ZeRO-1 Canonical PE-NorMuonH + Sharded `lm_head` AdamH + Flat-Buffer AdamW + Dual-Horizon Spherical SWA."""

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
        eps: float = 1e-16,
        max_grad_norm: float = 1.0,
        mom_warm_steps: int = 200,
        embed_wd: float = 0.01,
        head_row_eq: float = 0.0,
        adamc_wd: bool = False,
        fast_adam_lr_scale: float = 2.5,
        head_bias_lr_scale: float = 1.0,
        head_bias_wd: float = 0.02,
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
        self.embed_wd = float(embed_wd)
        self.head_row_eq = float(head_row_eq)
        self.adamc_wd = bool(adamc_wd)
        self.fast_adam_lr_scale = float(fast_adam_lr_scale)
        self.head_bias_lr_scale = float(head_bias_lr_scale)
        self.head_bias_wd = float(head_bias_wd)

        dev = model.embed.weight.device
        self.dev = dev
        self.act_dtype = torch.bfloat16 if (dev.type == "cuda" or os.environ.get("NANOTB_CPU_BF16_TEST") == "1") else torch.float32

        # Partition every parameter of `model` into {head, muon_entries, decay_emb, adam_other, adam_fast, head_bias}
        self.head = model.lm_head.weight
        self.emb_param = model.embed.weight
        self.ve_params = list(model.ve_embeds.parameters()) if getattr(model, "ve_embeds", None) is not None else []
        head_id = id(self.head)
        emb_id = id(self.emb_param)
        ve_ids = {id(p) for p in self.ve_params}
        _fast_suffixes = (
            "msar_w12",
            "ve_gate",
            "ve_bias",
            "holo_gate",
            "x0_mlp_gate",
            "canon_d_gate",
            "canon_d_up",
            "canon_b_w",
            "ordered_mix_gate",
        )

        # Each Muon entry is `(param, slice_idx_or_None, is_transposed)` where slice shape is canonical `(d_out >= d_in)`
        self.muon_params_unique = []
        self._seen_muon_ids = set()
        self.muon_entries = []
        self.adam_other_params = []
        self.adam_fast_params = []
        self.head_bias_params = []

        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            pid = id(p)
            if pid == head_id or pid == emb_id or pid in ve_ids:
                continue
            is_exp_bank = (p.ndim == 3) and name.endswith("_exp")
            is_2d_layer = (
                (p.ndim == 2)
                and name.startswith("layers.")
                and ("ve_gate" not in name)
            )
            if is_2d_layer:
                r, c = p.shape
                tr = r < c
                if pid not in self._seen_muon_ids:
                    self._seen_muon_ids.add(pid)
                    self.muon_params_unique.append(p)
                self.muon_entries.append((p, None, tr))
            elif is_exp_bank:
                e_cnt, r, c = p.shape
                tr = r < c
                if pid not in self._seen_muon_ids:
                    self._seen_muon_ids.add(pid)
                    self.muon_params_unique.append(p)
                for e_i in range(e_cnt):
                    self.muon_entries.append((p, e_i, tr))
            elif name == "lm_head.bias":
                self.head_bias_params.append(p)
            elif name.endswith(_fast_suffixes):
                self.adam_fast_params.append(p)
            else:
                self.adam_other_params.append(p)

        self.decay_emb_params = [self.emb_param] + self.ve_params
        self.adam_params = (
            self.decay_emb_params
            + self.adam_other_params
            + self.adam_fast_params
            + self.head_bias_params
        )

        n_muon_el = sum(p.numel() for p in self.muon_params_unique)
        n_adam_el = sum(p.numel() for p in self.adam_params)
        n_tot_el = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert n_muon_el + self.head.numel() + n_adam_el == n_tot_el, (
            f"Optimizer partition mismatch: muon={n_muon_el} head={self.head.numel()} adam={n_adam_el} != total={n_tot_el}"
        )

        # Group Muon entries by canonical `(d_out >= d_in)` shape
        self.groups = {}
        for idx_e, (p, sl, tr) in enumerate(self.muon_entries):
            r, c = (p.shape[1], p.shape[2]) if sl is not None else p.shape
            key = (c, r) if tr else (r, c)
            assert key[0] >= key[1]
            self.groups.setdefault(key, []).append(idx_e)

        def _read_entry(idx_e: int) -> torch.Tensor:
            p, sl, tr = self.muon_entries[idx_e]
            mat = p.detach()[sl] if sl is not None else p.detach()
            return mat.t() if tr else mat

        self.P_sh = {}
        self.P0_norm_sh = {}
        self.buf_sh = {}
        self.v_bufs = {}
        self.valid_mask_sh = {}
        self.has_padding = {}
        self.w_act_tot = {}
        self.group_act_dtype = {}
        self.g_tot_buf = {}
        self.g_sh_buf = {}
        self.padded_idx = {}
        self.group_meta = {}
        fp32_muon_ids = {
            id(blk.rel_proj.weight)
            for blk in getattr(model, "layers", ())
            if getattr(blk, "rel_proj", None) is not None
        }

        for key, e_indices in self.groups.items():
            d_out, d_in = key
            cnt = len(e_indices)
            per = (cnt + self.world - 1) // self.world if self.world > 1 else cnt
            tot = per * self.world if self.world > 1 else cnt
            p_idx = e_indices + [e_indices[0]] * (tot - cnt)
            self.padded_idx[key] = p_idx
            self.has_padding[key] = (tot != cnt)
            s0, s1 = (self.rank * per, (self.rank + 1) * per) if self.world > 1 else (0, cnt)
            self.group_meta[key] = (cnt, per, tot, s0, s1)

            p_sh = torch.stack([_read_entry(p_idx[k]).float().clone() for k in range(s0, s1)]).contiguous()
            p0_n = torch.linalg.matrix_norm(p_sh, keepdim=True)
            assert float(p0_n.min().item()) > 1e-6, f"Zero-norm matrix routed to NorMuonH in bucket {key}!"
            self.P_sh[key] = p_sh
            self.P0_norm_sh[key] = p0_n
            self.buf_sh[key] = torch.zeros_like(p_sh)
            self.v_bufs[key] = torch.zeros((per, d_out, 1), dtype=torch.float32, device=dev)
            vm = [1.0 if (s0 + k) < cnt else 0.0 for k in range(per)]
            self.valid_mask_sh[key] = torch.tensor(vm, dtype=torch.float32, device=dev).view(per, 1, 1)

            g_dt = (
                torch.float32
                if any(id(self.muon_entries[idx_e][0]) in fp32_muon_ids for idx_e in e_indices)
                else self.act_dtype
            )
            self.group_act_dtype[key] = g_dt
            self.w_act_tot[key] = torch.stack(
                [_read_entry(p_idx[k]).to(g_dt) for k in range(tot)]
            ).contiguous()
            self.g_tot_buf[key] = torch.zeros((tot, d_out, d_in), dtype=torch.float32, device=dev)
            self.g_sh_buf[key] = torch.zeros((per, d_out, d_in), dtype=torch.float32, device=dev)

        # Precompute fast scatter/copy plan from `w_act_tot[key]` back into `model` parameters
        # For 3-D expert banks where all E slices sit contiguously in `e_indices`, we copy all E slices in one op!
        self._writeback_ops = []
        for key, e_indices in self.groups.items():
            pos = 0
            cnt = len(e_indices)
            while pos < cnt:
                p, sl, tr = self.muon_entries[e_indices[pos]]
                if sl == 0 and p.ndim == 3:
                    E_p = p.shape[0]
                    if pos + E_p <= cnt and all(
                        (self.muon_entries[e_indices[pos + k]][0] is p and self.muon_entries[e_indices[pos + k]][1] == k)
                        for k in range(E_p)
                    ):
                        self._writeback_ops.append(("bank", key, pos, E_p, p, tr))
                        pos += E_p
                        continue
                self._writeback_ops.append(("single", key, pos, 1, (p, sl), tr))
                pos += 1

        # 8x ZeRO-1 Sharded `lm_head` (`[V_pad, D]`) compatible with `CK.FusedDenseBF16CE`
        V, D = self.head.shape
        if self.world > 1:
            self.V_per = (V + self.world - 1) // self.world
            self.V_pad = self.V_per * self.world
            self.vh0 = self.rank * self.V_per
            self.vh1 = min(V, (self.rank + 1) * self.V_per)
            self.vh_valid = max(0, self.vh1 - self.vh0)
        else:
            self.V_per = V
            self.V_pad = V
            self.vh0, self.vh1, self.vh_valid = 0, V, V
        self.V_orig = V

        self.W_head_sh = torch.zeros((self.V_per, D), dtype=torch.float32, device=dev)
        if self.vh_valid > 0:
            self.W_head_sh[:self.vh_valid].copy_(self.head.detach()[self.vh0:self.vh1].float())
        self.head_init_norm_sq = float(self.head.detach().float().double().square().sum().item())
        self.h_mu_sh = torch.zeros_like(self.W_head_sh)
        self.h_nu_sh = torch.zeros_like(self.W_head_sh)
        self.g_head_sh = torch.zeros((self.V_per, D), dtype=torch.float32, device=dev)
        self.head_act_pad = torch.zeros((self.V_pad, D), dtype=self.act_dtype, device=dev)
        self.head_act_pad[:V].copy_(self.head.detach().to(self.act_dtype))
        self.head_act = self.head_act_pad[:V]
        self.head_surface_rows = getattr(model, "head_surface_rows", None)
        if self.head_surface_rows is not None and self.head_surface_rows.numel() > 0:
            LEX.fold_surface_rows_(self.head_act, self.head_surface_rows)
            self.head_priv_dim = D // 2
        else:
            self.head_surface_rows = None
            self.head_priv_dim = D
        self.head_r0_priv = max(
            1e-8,
            float(self.head.detach()[:, :self.head_priv_dim].float().norm().item()) / math.sqrt(max(1, V)),
        )
        self.head_row_eq_scale = (
            self.head_row_eq * math.sqrt(float(max(1, self.head_priv_dim))) / self.head_r0_priv
            if self.head_row_eq > 0.0
            else 0.0
        )
        self.head_valid_mask = torch.zeros((self.V_per, 1), dtype=torch.float32, device=dev)
        if self.vh_valid > 0:
            self.head_valid_mask[:self.vh_valid] = 1.0

        # Zero-copy flat FP32/BF16 AdamW gradient buffer (`embed + ve` with `embed_wd`, `other` with `wd=0.0`)
        # Keep `adam_params` in FP32 so `p.grad = flat_view` is zero-copy!
        for p in self.adam_params:
            assert p.dtype == torch.float32, f"Expected FP32 AdamW param, got {p.dtype} shape={tuple(p.shape)}"
        self.emb_numel = self.emb_param.numel()
        self.ve_numel = sum(p.numel() for p in self.ve_params)
        self.decay_numel = self.emb_numel + self.ve_numel
        self.trunk_non2d_numel = sum(p.numel() for p in self.adam_other_params) + sum(
            p.numel() for p in self.adam_fast_params
        )
        self.head_bias_numel = sum(p.numel() for p in self.head_bias_params)
        self.adam_total_numel = sum(p.numel() for p in self.adam_params)
        self.adam_flat_buf = torch.zeros(self.adam_total_numel, dtype=torch.float32, device=dev)
        self.adam_flat_views = []
        off = 0
        for p in self.adam_params:
            nm = p.numel()
            fv = self.adam_flat_buf[off:off + nm].view_as(p)
            self.adam_flat_views.append(fv)
            p.grad = fv
            off += nm

        adam_groups = [
            {"params": self.decay_emb_params, "lr": 0.0, "lr_scale": 1.0, "weight_decay": self.embed_wd}
        ]
        if self.adam_other_params:
            adam_groups.append(
                {"params": self.adam_other_params, "lr": 0.0, "lr_scale": 1.0, "weight_decay": 0.0}
            )
        if self.adam_fast_params:
            adam_groups.append(
                {
                    "params": self.adam_fast_params,
                    "lr": 0.0,
                    "lr_scale": self.fast_adam_lr_scale,
                    "weight_decay": 0.0,
                }
            )
        if self.head_bias_params:
            adam_groups.append(
                {
                    "params": self.head_bias_params,
                    "lr": 0.0,
                    "lr_scale": self.head_bias_lr_scale,
                    "weight_decay": self.head_bias_wd,
                }
            )
        self.adam = torch.optim.AdamW(
            adam_groups,
            betas=(self.b1, self.b2),
            eps=1e-12,
            fused=(dev.type == "cuda"),
        )

        self.t = 0
        self.cum_b2_head = 1.0
        self.cum_b2_muon = 1.0
        self._sched_cpu = torch.empty(9, dtype=torch.float32, pin_memory=(dev.type == "cuda"))
        self._sched_gpu = torch.zeros(9, dtype=torch.float32, device=dev)

        # Sharded FP32 Spherical SWA (`wide`, `tail`, linearly-tilted `tilt`) + Continuous-Time EDM2 Power-EMA (`pema`)
        self.swa_slots = ("wide", "tail", "tilt", "pema")
        self.swa_count = {s: 0 for s in self.swa_slots}
        self.swa_P_sh = {s: None for s in self.swa_slots}
        self.swa_W_head_sh = {s: None for s in self.swa_slots}
        self.swa_adam = {s: None for s in self.swa_slots}
        self._pema_last_t = 0.0
        self._raw_adam_backup = None

        self._write_w_act_to_model()

    def _write_w_act_to_model(self):
        for kind, key, pos, length, target, tr in self._writeback_ops:
            w_tot = self.w_act_tot[key]
            if kind == "bank":
                slc = w_tot[pos:pos + length]
                target.data.copy_(slc.transpose(-2, -1) if tr else slc)
            else:
                p, sl = target
                mat = w_tot[pos]
                src = mat.t() if tr else mat
                if sl is None:
                    p.data.copy_(src)
                else:
                    p.data[sl].copy_(src)

    @torch.no_grad()
    def warmup_compiled_helpers(self, force: bool = False):
        if not force and (self.dev.type != "cuda" or _muon_shard_c_row is _muon_shard_step_row):
            return
        z = torch.ones((), dtype=torch.float32, device=self.dev)
        zz = torch.zeros((), dtype=torch.float32, device=self.dev)
        for key in self.groups:
            p_tmp = self.P_sh[key].clone()
            b_tmp = torch.zeros_like(p_tmp)
            v_tmp = torch.ones_like(self.v_bufs[key])
            _muon_shard_c_row(
                p_tmp, self.P0_norm_sh[key], self.g_sh_buf[key], b_tmp, v_tmp,
                z, zz, zz, z, z, z, self.group_act_dtype[key],
            )
        w_tmp = self.W_head_sh.clone()
        m_tmp = torch.zeros_like(w_tmp)
        n_tmp = torch.zeros_like(w_tmp)
        u_tmp, sc_tmp = _adamh_sh1_c(
            w_tmp, self.g_head_sh, m_tmp, n_tmp, z, self.b1, z, z, z, self.eps,
            self.head_row_eq_scale, self.head_r0_priv, self.head_priv_dim, self.head_valid_mask,
        )
        _adamh_sh2_c(w_tmp, u_tmp, sc_tmp, zz, self.act_dtype)

    @torch.no_grad()
    def zero_grads(self):
        self.adam_flat_buf.zero_()
        for fv, p in zip(self.adam_flat_views, self.adam_params):
            if p.grad is not fv:
                p.grad = fv
        for p in self.muon_params_unique:
            p.grad = None
        self.head.grad = None
        self.g_head_sh.zero_()

    @torch.no_grad()
    def reset_from_model(self):
        def _read_entry(idx_e: int) -> torch.Tensor:
            p, sl, tr = self.muon_entries[idx_e]
            mat = p.detach()[sl] if sl is not None else p.detach()
            return mat.t() if tr else mat

        for key in self.groups:
            cnt, per, tot, s0, s1 = self.group_meta[key]
            p_idx = self.padded_idx[key]
            p_sh = torch.stack([_read_entry(p_idx[k]).float().clone() for k in range(s0, s1)]).contiguous()
            self.P_sh[key].copy_(p_sh)
            self.P0_norm_sh[key].copy_(torch.linalg.matrix_norm(p_sh, keepdim=True))
            self.buf_sh[key].zero_()
            self.v_bufs[key].zero_()
            w_tot = torch.stack([_read_entry(p_idx[k]).to(self.group_act_dtype[key]) for k in range(tot)]).contiguous()
            self.w_act_tot[key].copy_(w_tot)

        self.W_head_sh.zero_()
        if self.vh_valid > 0:
            self.W_head_sh[:self.vh_valid].copy_(self.head.detach()[self.vh0:self.vh1].float())
        self.head_init_norm_sq = float(self.head.detach().float().double().square().sum().item())
        self.h_mu_sh.zero_()
        self.h_nu_sh.zero_()
        self.head_act_pad.zero_()
        self.head_act_pad[:self.V_orig].copy_(self.head.detach().to(self.act_dtype))
        hsr = getattr(self.model, "head_surface_rows", None)
        if hsr is not None and hsr.numel() > 0:
            self.head_surface_rows = hsr
            LEX.fold_surface_rows_(self.head_act, self.head_surface_rows)
            self.head_priv_dim = self.head.shape[1] // 2
        else:
            self.head_surface_rows = None
            self.head_priv_dim = self.head.shape[1]
        self.head_r0_priv = max(
            1e-8,
            float(self.head.detach()[:, :self.head_priv_dim].float().norm().item()) / math.sqrt(max(1, self.V_orig)),
        )
        self.head_row_eq_scale = (
            self.head_row_eq * math.sqrt(float(max(1, self.head_priv_dim))) / self.head_r0_priv
            if self.head_row_eq > 0.0
            else 0.0
        )

        self.adam.state.clear()
        self.t = 0
        self.cum_b2_head = 1.0
        self.cum_b2_muon = 1.0
        for s in self.swa_slots:
            self.swa_count[s] = 0
            self.swa_P_sh[s] = None
            self.swa_W_head_sh[s] = None
            self.swa_adam[s] = None
        self._pema_last_t = 0.0
        self._raw_adam_backup = None
        self._write_w_act_to_model()

    @torch.no_grad()
    def update_swa(self, slot: str):
        """Zero-communication sharded FP32 arithmetic SWA update (`~0.15 ms` on GPU)."""
        assert slot in self.swa_slots
        n = self.swa_count[slot] + 1
        self.swa_count[slot] = n
        if n == 1 or self.swa_P_sh[slot] is None:
            self.swa_P_sh[slot] = {k: v.detach().clone() for k, v in self.P_sh.items()}
            self.swa_W_head_sh[slot] = self.W_head_sh.detach().clone()
            self.swa_adam[slot] = [p.detach().float().clone() for p in self.adam_params]
        else:
            alpha = 1.0 / float(n)
            for k, v in self.P_sh.items():
                self.swa_P_sh[slot][k].lerp_(v, alpha)
            self.swa_W_head_sh[slot].lerp_(self.W_head_sh, alpha)
            for swa_p, p in zip(self.swa_adam[slot], self.adam_params):
                swa_p.lerp_(p.detach(), alpha)

    @torch.no_grad()
    def update_tilt_swa(self, slot: str = "tilt"):
        """Linearly-tilted sharded FP32 SWA (`w_k = k`, `alpha_n = 2 / (n + 1)`), emphasizing late cooldown steps."""
        assert slot in self.swa_slots
        n = self.swa_count[slot] + 1
        self.swa_count[slot] = n
        if n == 1 or self.swa_P_sh[slot] is None:
            self.swa_P_sh[slot] = {k: v.detach().clone() for k, v in self.P_sh.items()}
            self.swa_W_head_sh[slot] = self.W_head_sh.detach().clone()
            self.swa_adam[slot] = [p.detach().float().clone() for p in self.adam_params]
        else:
            alpha = 2.0 / float(n + 1)
            for k, v in self.P_sh.items():
                self.swa_P_sh[slot][k].lerp_(v, alpha)
            self.swa_W_head_sh[slot].lerp_(self.W_head_sh, alpha)
            for swa_p, p in zip(self.swa_adam[slot], self.adam_params):
                swa_p.lerp_(p.detach(), alpha)

    @torch.no_grad()
    def update_pema(self, t_frac: float, gamma: float = 6.94, pema_start: float = 0.0):
        """Continuous-time EDM2 Power-EMA (`Karras et al. 2024`, `gamma=6.94`) on ZeRO-1 FP32 shards (`0` comm)."""
        slot = "pema"
        ps = float(pema_start)
        if ps > 0.0:
            t_cur = max(0.02, (float(t_frac) - ps) / max(1e-6, 1.0 - ps))
        else:
            t_cur = max(1e-5, float(t_frac))
        n = self.swa_count[slot] + 1
        self.swa_count[slot] = n
        if n == 1 or self.swa_P_sh[slot] is None:
            self.swa_P_sh[slot] = {k: v.detach().clone() for k, v in self.P_sh.items()}
            self.swa_W_head_sh[slot] = self.W_head_sh.detach().clone()
            self.swa_adam[slot] = [p.detach().float().clone() for p in self.adam_params]
            self._pema_last_t = t_cur
            return
        t_prev = min(float(self._pema_last_t), t_cur)
        beta = (t_prev / t_cur) ** (float(gamma) + 1.0)
        alpha = max(0.0, min(1.0, 1.0 - beta))
        self._pema_last_t = t_cur
        if alpha <= 0.0:
            return
        for k, v in self.P_sh.items():
            self.swa_P_sh[slot][k].lerp_(v, alpha)
        self.swa_W_head_sh[slot].lerp_(self.W_head_sh, alpha)
        for swa_p, p in zip(self.swa_adam[slot], self.adam_params):
            swa_p.lerp_(p.detach(), alpha)

    @torch.no_grad()
    def sync_fp32_to_model(self, mode: str = "raw", reproject_sphere: bool = True, alpha: float = 1.0):
        """Materialize `"raw"`, `"wide"`, `"tail"`, or `"pema"` FP32 master weights (with optional partial blend
        `alpha in (0, 1]`) into `model`, reprojecting onto the live `NorMuonH` & `AdamH` Frobenius spheres so
        logit temperature, contracted sphere radii, and sublayer norms remain 100% calibrated!
        """
        use_ddp = self.world > 1 and dist.is_initialized()
        is_gloo = use_ddp and dist.get_backend() == "gloo"
        if self._raw_adam_backup is None:
            self._raw_adam_backup = [p.detach().float().clone() for p in self.adam_params]

        alpha_f = float(alpha)
        if mode == "raw" or alpha_f <= 0.0 or self.swa_count.get(mode, 0) <= 0:
            src_P = self.P_sh
            src_head = self.W_head_sh
            src_adam = self._raw_adam_backup
            do_proj = False
            use_blend = False
        else:
            src_P = self.swa_P_sh[mode]
            src_head = self.swa_W_head_sh[mode]
            src_adam = self.swa_adam[mode]
            do_proj = bool(reproject_sphere)
            use_blend = (alpha_f < 0.999999)

        # 1. Gather MuonH shards (reprojecting onto live `self.P_sh[key]` Frobenius sphere radius when `do_proj=True`)
        for key in self.groups:
            cnt, per, tot, s0, s1 = self.group_meta[key]
            p_sh = torch.lerp(self.P_sh[key], src_P[key], alpha_f) if use_blend else src_P[key]
            if do_proj:
                tgt_n = torch.linalg.matrix_norm(self.P_sh[key], keepdim=True)
                cur_n = torch.linalg.matrix_norm(p_sh, keepdim=True).clamp(min=1e-12)
                p_sh = p_sh * (tgt_n / cur_n)
            sh_bf16 = p_sh.to(self.group_act_dtype[key]).contiguous()
            if use_ddp and not is_gloo:
                dist.all_gather_into_tensor(self.w_act_tot[key], sh_bf16)
            elif is_gloo:
                dist.all_gather(list(self.w_act_tot[key].chunk(self.world, dim=0)), sh_bf16)
            else:
                self.w_act_tot[key].copy_(sh_bf16)
        self._write_w_act_to_model()

        # 2. Gather `lm_head` shards (with exact global Frobenius sphere reprojection when `do_proj=True`)
        h_sh = torch.lerp(self.W_head_sh, src_head, alpha_f) if use_blend else src_head
        if do_proj and self.head_init_norm_sq > 0.0:
            loc_sq = h_sh[:self.vh_valid].double().square().sum() if self.vh_valid > 0 else torch.zeros((), dtype=torch.float64, device=self.dev)
            if use_ddp:
                dist.all_reduce(loc_sq, op=dist.ReduceOp.SUM)
            cur_sq = float(loc_sq.item())
            if cur_sq > 1e-24:
                scale_h = (self.head_init_norm_sq / cur_sq) ** 0.5
                h_sh = h_sh * float(scale_h)
        h_bf16 = h_sh.to(self.act_dtype).contiguous()
        if use_ddp and not is_gloo:
            dist.all_gather_into_tensor(self.head_act_pad, h_bf16)
        elif is_gloo:
            dist.all_gather(list(self.head_act_pad.chunk(self.world, dim=0)), h_bf16)
        else:
            self.head_act_pad[:self.V_orig].copy_(h_bf16[:self.V_orig])
        self.head.data.copy_(self.head_act_pad[:self.V_orig].to(self.head.dtype))
        if self.head_surface_rows is not None:
            LEX.fold_surface_rows_(self.head_act, self.head_surface_rows)

        # 3. Copy AdamW params
        for p, raw_p, swa_p in zip(self.adam_params, self._raw_adam_backup, src_adam):
            blended_p = torch.lerp(raw_p, swa_p, alpha_f) if use_blend else swa_p
            p.data.copy_(blended_p.to(p.dtype))

    @torch.no_grad()
    def step(
        self,
        lr: float,
        adam_lr: float,
        g_head_pad_buf: torch.Tensor,
        head_works: list,
        mom_cd_frac: float = 0.0,
        batch_mult: float = 1.0,
        wd_mult: float = 1.0,
        r_mult: float = 1.0,
    ):
        use_ddp = self.world > 1 and dist.is_initialized()
        is_gloo = use_ddp and dist.get_backend() == "gloo"
        if lr > 0.0:
            self.t += 1
            self._raw_adam_backup = None
        t_eff = max(1, self.t)

        if self.mom_warm_steps > 0 and t_eff < self.mom_warm_steps:
            w_frac = t_eff / float(self.mom_warm_steps)
            mom_cur = 0.85 + (self.m_target - 0.85) * w_frac
        else:
            mom_cur = self.m_target
        if mom_cd_frac > 0.0:
            mom_cur = mom_cur - (mom_cur - 0.85) * mom_cd_frac

        bm = max(1.0, float(batch_mult)) if self.horizon_b2 else 1.0
        b2_head_step = self.b2 ** bm
        b2_muon_step = self.muon_b2 ** bm
        if lr > 0.0:
            self.cum_b2_head *= b2_head_step
            self.cum_b2_muon *= b2_muon_step
            bc2_h = max(1e-12, 1.0 - self.cum_b2_head)
            bc2_m = max(1e-12, 1.0 - self.cum_b2_muon)
        else:
            bc2_h = 1.0 - (self.b2 ** t_eff)
            bc2_m = 1.0 - (self.muon_b2 ** t_eff)
        v_alpha_m = 1.0 if t_eff <= 1 else (1.0 - b2_muon_step)

        sc = self._sched_cpu
        sc[0] = mom_cur
        sc[1] = lr
        sc[2] = 1.0 - (self.b1 ** t_eff)
        sc[3] = bc2_h
        sc[4] = 1.0 - b2_head_step
        sc[5] = v_alpha_m
        sc[6] = bc2_m
        sc[7] = adam_lr
        sc[8] = float(r_mult)
        self._sched_gpu.copy_(sc, non_blocking=True)
        mom_t = self._sched_gpu[0]
        lr_t = self._sched_gpu[1]
        bc1_t = self._sched_gpu[2]
        bc2_t = self._sched_gpu[3]
        one_m_b2_t = self._sched_gpu[4]
        v_alpha_t = self._sched_gpu[5]
        bc2_muon_t = self._sched_gpu[6]
        r_mult_t = self._sched_gpu[8]

        # 1. Pack canonical Muon gradients into `g_tot_buf[key]` and launch async FP32 `reduce_scatter_tensor`
        rs_works = []
        for key, e_indices in self.groups.items():
            cnt, per, tot, s0, s1 = self.group_meta[key]
            g_tot = self.g_tot_buf[key]
            if self.has_padding[key]:
                g_tot[cnt:].zero_()
            pos = 0
            while pos < cnt:
                p, sl, tr = self.muon_entries[e_indices[pos]]
                g_p = p.grad
                if sl == 0 and p.ndim == 3 and g_p is not None:
                    E_p = p.shape[0]
                    if pos + E_p <= cnt and all(
                        (self.muon_entries[e_indices[pos + k]][0] is p and self.muon_entries[e_indices[pos + k]][1] == k)
                        for k in range(E_p)
                    ):
                        src = g_p.transpose(-2, -1) if tr else g_p
                        g_tot[pos:pos + E_p].copy_(src)
                        pos += E_p
                        continue
                if g_p is None:
                    g_tot[pos].zero_()
                else:
                    mat_g = g_p[sl] if sl is not None else g_p
                    g_tot[pos].copy_(mat_g.t() if tr else mat_g)
                pos += 1
            if use_ddp and not is_gloo:
                rs_works.append(
                    dist.reduce_scatter_tensor(self.g_sh_buf[key], g_tot, op=dist.ReduceOp.AVG, async_op=True)
                )
            elif is_gloo:
                dist.all_reduce(g_tot, op=dist.ReduceOp.AVG)
                self.g_sh_buf[key].copy_(g_tot[s0:s1])
            else:
                self.g_sh_buf[key].copy_(g_tot)

        # 2. Launch zero-copy flat AdamW `all_reduce` concurrently!
        for fv, p in zip(self.adam_flat_views, self.adam_params):
            if p.grad is not fv:
                if p.grad is not None:
                    fv.copy_(p.grad)
                p.grad = fv
        adam_work = dist.all_reduce(self.adam_flat_buf, op=dist.ReduceOp.AVG, async_op=True) if use_ddp else None

        # 3. Run Sharded `lm_head` AdamH FIRST while Muon `reduce_scatter` + Adam `all_reduce` are in flight!
        for w in head_works:
            w.wait()
        if is_gloo:
            self.g_head_sh.zero_()
            if self.vh_valid > 0:
                self.g_head_sh[:self.vh_valid].copy_(g_head_pad_buf[self.vh0:self.vh1])
        elif not use_ddp:
            self.g_head_sh.copy_(g_head_pad_buf[:self.V_orig])
        elif self.vh_valid < self.V_per:
            self.g_head_sh[self.vh_valid:].zero_()

        gh_sq_loc = self.g_head_sh[:self.vh_valid].square().sum() if self.vh_valid > 0 else torch.zeros((), dtype=torch.float32, device=self.dev)
        if use_ddp:
            dist.all_reduce(gh_sq_loc, op=dist.ReduceOp.SUM)
        gnorm_head = gh_sq_loc.sqrt()
        clip_head = torch.clamp(self.mgn / gnorm_head.clamp(min=1e-12), max=1.0)
        u_sh, head_sc = _adamh_sh1_c(
            self.W_head_sh, self.g_head_sh, self.h_mu_sh, self.h_nu_sh,
            clip_head, self.b1, one_m_b2_t, bc1_t, bc2_t, self.eps,
            self.head_row_eq_scale, self.head_r0_priv, self.head_priv_dim, self.head_valid_mask,
        )
        if self.vh_valid < self.V_per:
            u_valid = u_sh[:self.vh_valid].double()
            w_valid = self.W_head_sh[:self.vh_valid].double()
            head_sc = torch.stack((u_valid.square().sum(), (w_valid * u_valid).sum(), w_valid.square().sum()))
        head_sc_work = dist.all_reduce(head_sc, op=dist.ReduceOp.SUM, async_op=True) if use_ddp else None

        # 4. Wait on Muon `reduce_scatter` & compute global Muon norm
        for w in rs_works:
            w.wait()
        sq_terms = []
        for key in self.groups:
            g_sh = self.g_sh_buf[key]
            if self.has_padding[key]:
                g_sh.mul_(self.valid_mask_sh[key])
            sq_terms.append(g_sh.square().sum())
        gn_sq = torch.stack(sq_terms).sum()
        if use_ddp:
            dist.all_reduce(gn_sq, op=dist.ReduceOp.SUM)
        gnorm_muon = gn_sq.sqrt()
        clip_muon = torch.clamp(self.mgn / gnorm_muon.clamp(min=1e-12), max=1.0)

        # Finish `lm_head` part 2 + async BF16 `all_gather_into_tensor`
        if head_sc_work is not None:
            head_sc_work.wait()
        newW_head_bf16 = _adamh_sh2_c(self.W_head_sh, u_sh, head_sc, lr_t, self.act_dtype)
        if use_ddp and not is_gloo:
            head_ag_work = dist.all_gather_into_tensor(self.head_act_pad, newW_head_bf16, async_op=True)
        elif is_gloo:
            dist.all_gather(list(self.head_act_pad.chunk(self.world, dim=0)), newW_head_bf16)
            head_ag_work = None
        else:
            self.head_act_pad[:self.V_orig].copy_(newW_head_bf16[:self.V_orig])
            head_ag_work = None

        # 5. Sharded Canonical PE-NorMuonH step + async BF16 `all_gather_into_tensor`
        ag_works = []
        for key in self.groups:
            sh_bf16 = _muon_shard_c_row(
                self.P_sh[key], self.P0_norm_sh[key], self.g_sh_buf[key], self.buf_sh[key], self.v_bufs[key],
                clip_muon, mom_t, lr_t, v_alpha_t, bc2_muon_t, r_mult_t, self.group_act_dtype[key],
            )
            if use_ddp and not is_gloo:
                ag_works.append(dist.all_gather_into_tensor(self.w_act_tot[key], sh_bf16, async_op=True))
            elif is_gloo:
                dist.all_gather(list(self.w_act_tot[key].chunk(self.world, dim=0)), sh_bf16)
            else:
                self.w_act_tot[key].copy_(sh_bf16)

        # 6. Flat AdamW clip & fused step while BF16 `all_gather`s finish!
        if adam_work is not None:
            adam_work.wait()
        g_emb = self.adam_flat_buf[:self.emb_numel]
        emb_norm = g_emb.norm()
        g_emb.mul_(torch.clamp(self.mgn / emb_norm.clamp(min=1e-12), max=1.0))
        if self.ve_numel > 0:
            g_ve = self.adam_flat_buf[self.emb_numel:self.decay_numel]
            ve_norm = g_ve.norm()
            g_ve.mul_(torch.clamp(self.mgn / ve_norm.clamp(min=1e-12), max=1.0))
        if self.trunk_non2d_numel > 0:
            g_oth = self.adam_flat_buf[self.decay_numel:self.decay_numel + self.trunk_non2d_numel]
            oth_norm = g_oth.norm()
            g_oth.mul_(torch.clamp(self.mgn / oth_norm.clamp(min=1e-12), max=1.0))
        if self.head_bias_numel > 0:
            g_hb = self.adam_flat_buf[self.decay_numel + self.trunk_non2d_numel:]
            hb_norm = g_hb.norm()
            g_hb.mul_(torch.clamp(self.mgn / hb_norm.clamp(min=1e-12), max=1.0))

        if adam_lr > 0.0:
            wd_eff = self.embed_wd * float(wd_mult) if self.adamc_wd else self.embed_wd
            self.adam.param_groups[0]["weight_decay"] = wd_eff
            for grp in self.adam.param_groups:
                grp["lr"] = adam_lr * float(grp.get("lr_scale", 1.0))
            self.adam.step()

        for w in ag_works:
            w.wait()
        if head_ag_work is not None:
            head_ag_work.wait()

        self.head.data.copy_(self.head_act_pad[:self.V_orig])
        if self.head_surface_rows is not None:
            LEX.fold_surface_rows_(self.head_act, self.head_surface_rows)
        self._write_w_act_to_model()
        return {"gnorm_muon": gnorm_muon, "gnorm_head": gnorm_head}


ShardedSplitMuonH = GenericZeRO1MuonH
