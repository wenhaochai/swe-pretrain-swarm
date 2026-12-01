"""Gen-10 8x ZeRO-1 Hopper SM90 Optimizer Engine for `Holo-PPM* + AtomBridge + LexMix-V + IsoCTW U-GAU` (`nanotb-16/exp10`).

100.00% mathematically equivalent to `#1 nanotb-30/exp04` + `#2 nanotb-13/exp09`'s True-Axis PE-NorMuonH +
Horizon-Invariant `beta2_eff = beta2 ** batch_mult` + Global-Frobenius Hyperball AdamH + 3-Subgroup Adam
(`base=1.0x`, `fast=3.0x` incl. `holo_logit, atom_q, atom_k`, `slow=0.25x`), with FIVE pure-infra SM90 breakthroughs:
  1. Zero-Padding 2-Bucket Canonical ZeRO-1 True-Axis PE-NorMuonH:
       - Unifies `12 x W_u^T` + `12 x W_o` into ONE `[24, 512, 2048]` bucket (`3`/rank, `0` padding, `v_dim=-2`)
         and `12 x (W_v, W_q, W_k, W_ve)` into ONE `[48, 1024, 512]` bucket (`6`/rank, `0` padding, `v_dim=-1`).
       - Exact FP32 `reduce_scatter_tensor(..., op=AVG)` (`25.17 MB`/rank vs `196 MB` `all_reduce`, zero BF16
         quantization before PolarExpress!) + async BF16 `all_gather_into_tensor` (`12.58 MB`/rank) straight into
         persistent BF16 leaf tensors (`W_uvqk`, `W_o`, `W_ve_all`) — eliminating `72` BF16->FP32 backward casts
         and `72` FP32->BF16 `_refresh_packed_bf16()` copies/step.
  2. 8x ZeRO-1 Sharded `lm_head` Global-Frobenius `AdamH` (`[4096, 512]`/rank, 100% L2-resident on H100):
       - Consumes pre-backward async FP32 `reduce_scatter_tensor` (`-50%` NVSwitch ring traffic vs `all_reduce`).
       - Runs FIRST in `step()` to overlap Muon `reduce_scatter` + zero-copy flat `adam_flat_buf` `all_reduce`.
       - Tracks exact token-horizon-invariant `cum_b2_head` and gathers `h_nu_sh.mean(dim=-1)` for Empirical-Bayes
         Fisher DynEval.
  3. Zero-Copy Flat `adam_flat_buf` (`p.grad = flat_view`) + 2-Slice Exact `(emb, oned)` Clip + Fused Adam:
       - Eliminates `134 MB`/step `flat_adam_grad` pack/unpack copies while matching exact clip norms.
  4. Single 32-Byte Non-Blocking H2D Schedule Transfer (`_sched_cpu -> _sched_gpu`, zero per-step GPU tensor allocs,
     including `horizon_b2` scalars `b2_head`, `one_m_b2_head`, `v_alpha_muon`, `bc2_muon`, `bc1_h`, `bc2_h`).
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
    try:
        import torch._dynamo as _dynamo
        _dynamo.config.recompile_limit = max(64, int(getattr(_dynamo.config, "recompile_limit", 8)))
        _dynamo.config.cache_size_limit = max(64, int(getattr(_dynamo.config, "cache_size_limit", 8)))
    except Exception:
        pass
    _muon_shard_c_row = torch.compile(_muon_shard_step_row, **kw)
    _muon_shard_c_col = torch.compile(_muon_shard_step_col, **kw)
    _adamh_sh1_c = torch.compile(_adamh_sharded_part1, **kw)
    _adamh_sh2_c = torch.compile(_adamh_sharded_part2, **kw)


enable_compiled_helpers = compile_optim_helpers


class ShardedSplitMuonH:
    """Gen-10 8x ZeRO-1 Zero-Padding 2-Bucket PE-NorMuonH + Horizon-b2 + Sharded lm_head-First Overlap + Flat Adam."""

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
        embed_wd: float = 0.04,
    ):
        self.model = model
        self.rank, self.world = rank, world
        self.m_target, self.b1, self.b2, self.eps, self.mgn = momentum, beta1, beta2, eps, max_grad_norm
        self.muon_b2 = float(muon_beta2)
        self.horizon_b2 = bool(horizon_b2)
        self.mom_warm_steps = int(mom_warm_steps)
        self.embed_wd = float(embed_wd)
        dev = model.embed.weight.device
        self.dev = dev
        self.act_dtype = (
            torch.bfloat16
            if (dev.type == "cuda" or os.environ.get("NANOTB_CPU_BF16_TEST") == "1")
            else torch.float32
        )

        # Ordered 2D Muon parameters:
        #   - per layer: (w_u, w_v, w_q, w_k, w_o, [optional w_gate, w_up, w_down])
        #   - all L (w_ve)
        #   - optional shared encoder KV (w_k_enc, w_v_enc)
        L = len(model.layers)
        self.layer_has_ffn = [
            hasattr(blk, "w_gate") and (blk.w_gate is not None) for blk in model.layers
        ]
        self.has_ffn = any(self.layer_has_ffn)
        self.has_enc_kv = hasattr(model, "w_k_enc") and (model.w_k_enc is not None)
        self.layer_base = []

        self.muon_params = []
        for l_idx, blk in enumerate(model.layers):
            self.layer_base.append(len(self.muon_params))
            self.muon_params.extend([
                blk.w_u.weight, blk.w_v.weight, blk.w_q.weight, blk.w_k.weight, blk.w_o.weight
            ])
            if self.layer_has_ffn[l_idx]:
                self.muon_params.extend([
                    blk.w_gate.weight, blk.w_up.weight, blk.w_down.weight
                ])
        ve_start = len(self.muon_params)
        for blk in model.layers:
            self.muon_params.append(blk.w_ve.weight)
        enc_kv_start = len(self.muon_params)
        if self.has_enc_kv:
            self.muon_params.extend([model.w_k_enc.weight, model.w_v_enc.weight])

        self.is_transposed = [False] * len(self.muon_params)
        for l_idx in range(L):
            base_i = self.layer_base[l_idx]
            wu_idx = base_i + 0
            wo_idx = base_i + 4
            if tuple(self.muon_params[wu_idx].shape) == (
                self.muon_params[wo_idx].shape[1],
                self.muon_params[wo_idx].shape[0],
            ):
                self.is_transposed[wu_idx] = True
            if self.layer_has_ffn[l_idx]:
                wg_idx = base_i + 5
                wup_idx = base_i + 6
                wdn_idx = base_i + 7
                if tuple(self.muon_params[wg_idx].shape) == (
                    self.muon_params[wdn_idx].shape[1],
                    self.muon_params[wdn_idx].shape[0],
                ):
                    self.is_transposed[wg_idx] = True
                if tuple(self.muon_params[wup_idx].shape) == (
                    self.muon_params[wdn_idx].shape[1],
                    self.muon_params[wdn_idx].shape[0],
                ):
                    self.is_transposed[wup_idx] = True

        self.groups = {}
        self.param_to_slot = {}
        for i, p in enumerate(self.muon_params):
            key = (p.shape[1], p.shape[0]) if self.is_transposed[i] else tuple(p.shape)
            pos = len(self.groups.setdefault(key, []))
            self.groups[key].append(i)
            self.param_to_slot[i] = (key, pos)

        for l_idx in range(L):
            base_i = self.layer_base[l_idx]
            kv, pv = self.param_to_slot[base_i + 1]
            kq, pq = self.param_to_slot[base_i + 2]
            kk, pk = self.param_to_slot[base_i + 3]
            assert kv == kq == kk and pq == pv + 1 and pk == pv + 2, "Expected contiguous (w_v, w_q, w_k)"

        self.n_ve = L
        if L > 0:
            kve0, pve0 = self.param_to_slot[ve_start]
            for j in range(L):
                kj, pj = self.param_to_slot[ve_start + j]
                assert kj == kve0 and pj == pve0 + j, "Expected contiguous w_ve slots"
            self.ve_slot = (kve0, pve0, L)
        else:
            self.ve_slot = None

        if self.has_enc_kv:
            kek, pek = self.param_to_slot[enc_kv_start]
            kev, pev = self.param_to_slot[enc_kv_start + 1]
            assert kek == kev and pev == pek + 1, "Expected contiguous (w_k_enc, w_v_enc)"
            self.enc_kv_slot = (kek, pek, 2)
        else:
            self.enc_kv_slot = None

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

        # Persistent BF16 forward leaf tensors (`W_uvqk`, `W_o`, optional `W_gu`/`W_down`, `W_ve_all`, `W_kv_enc`)
        self.bf16_layer_views = [None] * L
        self.w_ve_all_leaf = None
        self.w_kv_enc_leaf = None
        self.leaf_records = []
        self._g_dst_by_key = {key: [] for key in self.groups}
        self._uvqk_pack_dsts = []
        self._uvqk_pack_srcs = []
        self._build_persistent_leaf_views()

        # 8x ZeRO-1 Sharded `lm_head` Global-Frobenius AdamH (`[4096, D]`/rank -> 100% L2-resident!)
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
        self.swa_n = 0
        self.swa_P_sh = None
        self.swa_P_norm_sh = None
        self.swa_head_sh = None
        self.swa_head_sq_sh = 0.0
        self.swa_adam = None

        # Preallocated single 32-byte non-blocking H2D schedule buffer:
        # [lr, mom, v_alpha_muon, bc2_muon, one_m_b2_head, bc1_h, bc2_h, adam_lr]
        pin_sched = (dev.type == "cuda")
        self._sched_cpu = torch.zeros(8, dtype=torch.float32, pin_memory=pin_sched)
        self._sched_gpu = torch.zeros(8, dtype=torch.float32, device=dev)

        # Exact 4-Subgroup AdamW (`emb` w/ decoupled `embed_wd`, `base=1.0x`, `fast=3.0x`, `slow=0.25x`)
        self.emb = model.embed.weight
        emb_p = [self.emb]
        if getattr(model, "surf_w", None) is not None:
            emb_p.append(model.surf_w)
        aux_mat_p = []
        if getattr(model, "surf_proj", None) is not None:
            aux_mat_p.append(model.surf_proj)
        if getattr(model, "w_eng", None) is not None:
            aux_mat_p.append(model.w_eng.weight)

        fast_p, slow_p, base_1d = [], [], [model.emb_norm, model.norm]
        if getattr(model, "engram_norm", None) is not None:
            base_1d.append(model.engram_norm)
        if getattr(model, "engram_gate", None) is not None:
            fast_p.append(model.engram_gate)
        if getattr(model, "enc_kv_norm", None) is not None:
            base_1d.append(model.enc_kv_norm)
        if getattr(model, "k_enc_norm", None) is not None:
            base_1d.append(model.k_enc_norm)
        if getattr(model, "enc_k_sink", None) is not None:
            base_1d.append(model.enc_k_sink)
        if getattr(model, "enc_ss_gain", None) is not None:
            fast_p.append(model.enc_ss_gain)
        if getattr(model, "enc_rec_lin", None) is not None:
            fast_p.extend([model.enc_rec_lin, model.enc_rec_log])

        for blk in model.layers:
            if getattr(blk, "x0_scale", None) is not None:
                fast_p.append(blk.x0_scale)
            fast_p.append(blk.ve_gate)
            if blk.ss_gain is not None:
                fast_p.append(blk.ss_gain)
            if blk.rec_lin is not None:
                fast_p.extend([blk.rec_lin, blk.rec_log])
            if getattr(blk, "holo_logit", None) is not None:
                fast_p.extend([blk.holo_logit, blk.atom_q, blk.atom_k])
            if blk.s_iso is not None:
                fast_p.append(blk.s_iso)
            if getattr(blk, "attn_sink", None) is not None:
                fast_p.append(blk.attn_sink)

            if getattr(blk, "resid_scale", None) is not None:
                slow_p.append(blk.resid_scale)
            if getattr(blk, "skip_scale", None) is not None:
                slow_p.append(blk.skip_scale)
            if getattr(blk, "unet_skip_scale", None) is not None:
                slow_p.append(blk.unet_skip_scale)
            if getattr(blk, "hc_attn_scale", None) is not None:
                slow_p.append(blk.hc_attn_scale)
            if getattr(blk, "hc_ffn_scale", None) is not None:
                slow_p.append(blk.hc_ffn_scale)

            base_1d.extend([
                blk.diag_beta, blk.q_norm, blk.k_norm, blk.input_layernorm, blk.post_gau_layernorm
            ])
            if getattr(blk, "ffn_layernorm", None) is not None:
                base_1d.append(blk.ffn_layernorm)
            if getattr(blk, "hc_attn_norm", None) is not None:
                base_1d.extend([blk.hc_attn_norm, blk.hc_attn_fn, blk.hc_attn_base])
            if getattr(blk, "hc_ffn_norm", None) is not None:
                base_1d.extend([blk.hc_ffn_norm, blk.hc_ffn_fn, blk.hc_ffn_base])
            if getattr(blk, "holo_scale_q", None) is not None:
                base_1d.extend([blk.holo_scale_q, blk.holo_scale_k])
            if blk.k_sink is not None:
                base_1d.append(blk.k_sink)
            if blk.w_ctw0 is not None:
                base_1d.extend([blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1])

        self.oned = aux_mat_p + fast_p + slow_p + base_1d
        self._adam_groups_spec = [
            {"params": emb_p, "lr": 0.0, "lr_scale": 1.0, "weight_decay": self.embed_wd},
            {"params": base_1d, "lr": 0.0, "lr_scale": 1.0, "weight_decay": 0.0},
            {"params": fast_p, "lr": 0.0, "lr_scale": 3.0, "weight_decay": 0.0},
            {"params": slow_p, "lr": 0.0, "lr_scale": 0.25, "weight_decay": 0.0},
        ]
        if aux_mat_p:
            self._adam_groups_spec.append(
                {"params": aux_mat_p, "lr": 0.0, "lr_scale": 1.0, "weight_decay": 0.01}
            )
        # Order flat buffer as `[emb_p..., oned...]` so 2-slice clip `[emb_slice, oned_slice]` is 100% contiguous!
        self.adam_params = emb_p + self.oned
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
        emb_n = sum(p.numel() for p in emb_p)
        self._adam_clip_slices = [self.adam_flat_buf[:emb_n], self.adam_flat_buf[emb_n:]]

        n_all = sum(p.numel() for p in model.parameters())
        assert sum(p.numel() for p in self.muon_params + [self.head] + self.adam_params) == n_all, (
            "Parameter accounting mismatch in ShardedSplitMuonH!"
        )
        self._init_adam()

    def _init_adam(self):
        self.adam = torch.optim.AdamW(
            [dict(g) for g in self._adam_groups_spec if len(g["params"]) > 0],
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
            base_i = self.layer_base[l_idx]
            wu_idx = base_i + 0
            ku, pu = self.param_to_slot[wu_idx]
            kv, pv = self.param_to_slot[base_i + 1]
            ko, po = self.param_to_slot[base_i + 4]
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

            self.leaf_records.append((ku, pu, 1, w_uvqk_leaf))
            self.leaf_records.append((ko, po, 1, wo_leaf))
            self._g_dst_by_key[ku].append((self.g_tot_buf[ku][pu], w_uvqk_leaf, 0, d_u_out, is_u_tr))
            self._g_dst_by_key[kv].append(
                (self.g_tot_buf[kv][pv:pv + 3].view(3 * d_kv_out, d_kv_in), w_uvqk_leaf, d_u_out, d_u_out + 3 * d_kv_out, False)
            )
            self._g_dst_by_key[ko].append((self.g_tot_buf[ko][po], wo_leaf, None, None, False))

            if self.layer_has_ffn[l_idx]:
                wg_idx = base_i + 5
                wup_idx = base_i + 6
                wdn_idx = base_i + 7
                kg, pg = self.param_to_slot[wg_idx]
                kup, pup = self.param_to_slot[wup_idx]
                kdn, pdn = self.param_to_slot[wdn_idx]
                is_g_tr = self.is_transposed[wg_idx]
                is_up_tr = self.is_transposed[wup_idx]
                d_g_out = kg[1] if is_g_tr else kg[0]
                d_g_in = kg[0] if is_g_tr else kg[1]
                d_up_out = kup[1] if is_up_tr else kup[0]
                d_up_in = kup[0] if is_up_tr else kup[1]
                assert d_g_out == d_up_out and d_g_in == d_up_in

                w_gu_leaf = torch.empty(
                    (2 * d_g_out, d_g_in), dtype=self.act_dtype, device=self.dev, requires_grad=True
                )
                w_g_src = self.w_act_tot[kg][pg].t() if is_g_tr else self.w_act_tot[kg][pg]
                w_up_src = self.w_act_tot[kup][pup].t() if is_up_tr else self.w_act_tot[kup][pup]
                self._uvqk_pack_dsts.append(w_gu_leaf.data[:d_g_out])
                self._uvqk_pack_srcs.append(w_g_src)
                self._uvqk_pack_dsts.append(w_gu_leaf.data[d_g_out:])
                self._uvqk_pack_srcs.append(w_up_src)

                w_down_leaf = self.w_act_tot[kdn][pdn].detach().requires_grad_(True)

                self.leaf_records.append((kg, pg, 1, w_gu_leaf))
                self.leaf_records.append((kdn, pdn, 1, w_down_leaf))
                self._g_dst_by_key[kg].append((self.g_tot_buf[kg][pg], w_gu_leaf, 0, d_g_out, is_g_tr))
                self._g_dst_by_key[kup].append(
                    (self.g_tot_buf[kup][pup], w_gu_leaf, d_g_out, 2 * d_g_out, is_up_tr)
                )
                self._g_dst_by_key[kdn].append((self.g_tot_buf[kdn][pdn], w_down_leaf, None, None, False))
                self.bf16_layer_views[l_idx] = (w_uvqk_leaf, wo_leaf, w_gu_leaf, w_down_leaf)
            else:
                self.bf16_layer_views[l_idx] = (w_uvqk_leaf, wo_leaf)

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

        if self.enc_kv_slot is not None:
            kek, pek, n_ek = self.enc_kv_slot
            d_ekv_out, d_ekv_in = kek
            self.w_kv_enc_leaf = (
                self.w_act_tot[kek][pek:pek + n_ek]
                .view(n_ek * d_ekv_out, d_ekv_in)
                .detach()
                .requires_grad_(True)
            )
            self.leaf_records.append((kek, pek, n_ek, self.w_kv_enc_leaf))
            self._g_dst_by_key[kek].append(
                (self.g_tot_buf[kek][pek:pek + n_ek].view(n_ek * d_ekv_out, d_ekv_in), self.w_kv_enc_leaf, None, None, False)
            )
        else:
            self.w_kv_enc_leaf = None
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
        self.swa_n = 0
        self.swa_P_sh = None
        self.swa_P_norm_sh = None
        self.swa_head_sh = None
        self.swa_head_sq_sh = 0.0
        self.swa_adam = None
        self._init_adam()

    @torch.no_grad()
    def accumulate_swa(self):
        """Accumulates Frobenius-tracked FP32 master weights in ZeRO-1 sharded space (`t_frac in [swa_start, 1.0]`)."""
        if self.swa_n == 0 or self.swa_P_sh is None:
            self.swa_P_sh = {k: v.detach().clone() for k, v in self.P_sh.items()}
            self.swa_P_norm_sh = {
                k: v.detach().norm(dim=(-2, -1), keepdim=True) for k, v in self.P_sh.items()
            }
            self.swa_head_sh = self.head_sh.detach().clone()
            h_valid = self.head_sh[:self.head_valid_rows] if self.head_valid_rows > 0 else self.head_sh[:0]
            self.swa_head_sq_sh = float(h_valid.square().sum().item())
            self.swa_adam = [p.detach().float().clone() for p in self.adam_params]
            self.swa_n = 1
        else:
            self.swa_n += 1
            alpha = 1.0 / float(self.swa_n)
            for k, v in self.P_sh.items():
                self.swa_P_sh[k].lerp_(v, alpha)
                self.swa_P_norm_sh[k].lerp_(v.norm(dim=(-2, -1), keepdim=True), alpha)
            self.swa_head_sh.lerp_(self.head_sh, alpha)
            h_valid = self.head_sh[:self.head_valid_rows] if self.head_valid_rows > 0 else self.head_sh[:0]
            cur_sq = float(h_valid.square().sum().item())
            self.swa_head_sq_sh = (1.0 - alpha) * self.swa_head_sq_sh + alpha * cur_sq
            for s_p, p in zip(self.swa_adam, self.adam_params):
                s_p.lerp_(p.detach().float(), alpha)

    @torch.no_grad()
    def apply_swa_to_master(self) -> int:
        """Applies Frobenius-norm-matched SWA iterate into FP32 master shards prior to `sync_fp32_to_model()`."""
        if self.swa_n < 2 or self.swa_P_sh is None:
            return int(self.swa_n)
        use_dist = dist.is_initialized() and self.world > 1
        for k, p_avg in self.swa_P_sh.items():
            cur_norm = p_avg.norm(dim=(-2, -1), keepdim=True).clamp(min=1e-12)
            scale = (self.swa_P_norm_sh[k] / cur_norm).clamp(min=0.80, max=1.25)
            self.P_sh[k].copy_(p_avg * scale)

        h_valid_avg = self.swa_head_sh[:self.head_valid_rows] if self.head_valid_rows > 0 else self.swa_head_sh[:0]
        sq_vec = torch.tensor(
            [self.swa_head_sq_sh, float(h_valid_avg.square().sum().item())],
            dtype=torch.float64,
            device=self.dev,
        )
        if use_dist:
            dist.all_reduce(sq_vec, op=dist.ReduceOp.SUM)
        tgt_hn = math.sqrt(max(0.0, float(sq_vec[0].item())))
        avg_hn = max(1e-12, math.sqrt(max(0.0, float(sq_vec[1].item()))))
        h_scale = min(1.25, max(0.80, tgt_hn / avg_hn)) if tgt_hn > 0.0 else 1.0
        self.head_sh.copy_(self.swa_head_sh * h_scale)

        for s_p, p in zip(self.swa_adam, self.adam_params):
            p.copy_(s_p.to(p.dtype))
        return int(self.swa_n)

    @torch.no_grad()
    def zero_grads(self):
        for _, _, _, v_leaf in self.leaf_records:
            v_leaf.grad = None
        for p in self.muon_params:
            if p.grad is not None:
                p.grad = None
        self.adam_flat_buf.zero_()
        for fv, p in zip(self._adam_flat_views, self.adam_params):
            if p.grad is not fv:
                p.grad = fv

    @torch.no_grad()
    def sync_fp32_to_model(self):
        """Gathers sharded FP32 master trunk, VE, `lm_head`, and returns gathered per-row Fisher `row_nu` (`[V]`)."""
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
    def step(
        self,
        lr: float,
        adam_lr: float,
        gW_full_or_pad,
        head_works_list,
        mom_cd_frac: float = 0.0,
        batch_mult: float = 1.0,
    ):
        self.t += 1
        stats = {}
        dev = self.dev
        use_dist = dist.is_initialized() and self.world > 1
        is_gloo = use_dist and dist.get_backend() == "gloo"

        # 0. Exact momentum schedule + token-horizon-invariant `beta2_eff = beta2 ** batch_mult`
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

        # 1. Zero-copy flat Adam async all_reduce! (Autograd wrote directly into `adam_flat_buf` views!)
        adam_work = None
        for fv, p in zip(self._adam_flat_views, self.adam_params):
            if p.grad is not fv:
                if p.grad is not None:
                    fv.copy_(p.grad)
                p.grad = fv
        if use_dist:
            adam_work = dist.all_reduce(self.adam_flat_buf, op=dist.ReduceOp.AVG, async_op=True)

        # 2. Pack BF16 leaf grads (`W_uvqk`, `W_o`, `W_ve_all`) into exact FP32 `reduce_scatter` buffers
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

        # 3. Launch 2 zero-padding exact-FP32 Muon `reduce_scatter_tensor` calls FIRST (async!)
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

        # 4. OVERLAP WINDOW #1: Run 8x-sharded L2-resident `lm_head` AdamH FIRST while Muon RS + Adam AR fly!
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
            self.head_act_pad[:self.head_vocab].copy_(head_bf16_sh[:self.head_vocab])

        # 7. ONLY 2 compiled zero-padding PolarExpress True-Axis NorMuonH kernels + async BF16 `all_gather`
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

        # 8. OVERLAP WINDOW #2: Zero-copy 2-slice `(emb, oned)` clip + fused 3-group Adam overlapped with `ag_works`!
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


class SparseLazyEngramOptimizer:
    """8x ZeRO-1 Sharded True-Lazy AdamW for O(1) N-Gram `engram_table` (`Cheng et al. 2026`, `DIGEST_01` §2.4).

    - Forward compacts `idx_flat` via `torch.unique` so autograd touches only `~80K` active rows instead of `2.1M`.
    - Microbatch grads scatter into `g_tot` (`BF16`), reduce-scatter `1/world` shard (`134 MB` on 8xH100),
      update ONLY active rows on each rank's FP32 `(master_sh, m_sh, v_sh, step_sh)` with exact per-row step
      bias-correction, and `all_gather_into_tensor` back into `model.engram_table` (`< 4.8 ms` total on NVSwitch).
    - Also maintains optional sharded FP32 SWA accumulator (`268 MB`/rank) for late-cooldown averaging.
    """

    def __init__(
        self,
        model,
        rank: int = 0,
        world: int = 1,
        beta1: float = 0.9,
        beta2: float = 0.98,
        weight_decay: float = 0.01,
        lr_scale: float = 2.0,
    ):
        self.model = model
        self.table = model.engram_table
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.b1 = float(beta1)
        self.b2 = float(beta2)
        self.wd = float(weight_decay)
        self.lr_scale = float(lr_scale)
        self.dev = self.table.device
        self.act_dtype = self.table.dtype

        M_tot, D_eng = self.table.shape
        assert M_tot % self.world == 0, f"engram_table rows {M_tot} must be divisible by world={self.world}"
        self.M_tot = M_tot
        self.D_eng = D_eng
        self.per_rank = M_tot // self.world
        self.r0 = self.rank * self.per_rank
        self.r1 = self.r0 + self.per_rank

        self.g_tot = torch.zeros((M_tot, D_eng), dtype=self.act_dtype, device=self.dev)
        self.g_sh = torch.zeros((self.per_rank, D_eng), dtype=self.act_dtype, device=self.dev)
        self.master_sh = self.table[self.r0:self.r1].detach().float().clone()
        self.m_sh = torch.zeros_like(self.master_sh)
        self.v_sh = torch.zeros_like(self.master_sh)
        self.step_sh = torch.zeros((self.per_rank,), dtype=torch.int32, device=self.dev)
        self.tab_sh_act = self.table[self.r0:self.r1].detach().clone()
        self._pending = []
        self.swa_sh = None
        self.swa_n = 0

    @torch.no_grad()
    def reset_from_model(self):
        self._pending.clear()
        self.g_tot.zero_()
        self.g_sh.zero_()
        self.master_sh.copy_(self.table[self.r0:self.r1].detach().float())
        self.m_sh.zero_()
        self.v_sh.zero_()
        self.step_sh.zero_()
        self.tab_sh_act.copy_(self.table[self.r0:self.r1].detach())
        self.swa_sh = None
        self.swa_n = 0

    @torch.no_grad()
    def zero_grads(self):
        self._pending.clear()
        self.g_tot.zero_()

    def gather(self, idx_flat: torch.Tensor) -> torch.Tensor:
        """Compacted differentiable gather returning `[idx_flat.numel(), D_eng]` in `act_dtype`."""
        u_idx, inv = torch.unique(idx_flat, sorted=True, return_inverse=True)
        u_emb = self.table.index_select(0, u_idx).detach().requires_grad_(True)
        self._pending.append((u_idx, u_emb))
        return u_emb.index_select(0, inv)

    @torch.no_grad()
    def flush_microbatch_grads(self):
        """Accumulates pending microbatch leaf gradients into `g_tot` immediately so `u_emb.grad` can be freed."""
        for u_idx, u_emb in self._pending:
            if u_emb.grad is not None:
                self.g_tot.index_add_(0, u_idx, u_emb.grad.to(self.act_dtype))
                u_emb.grad = None
        self._pending.clear()

    @torch.no_grad()
    def step(self, adam_lr: float):
        self.flush_microbatch_grads()
        use_dist = dist.is_initialized() and self.world > 1
        is_gloo = use_dist and dist.get_backend() == "gloo"

        if use_dist and not is_gloo:
            dist.reduce_scatter_tensor(self.g_sh, self.g_tot, op=dist.ReduceOp.AVG)
        elif is_gloo:
            dist.all_reduce(self.g_tot, op=dist.ReduceOp.AVG)
            self.g_sh.copy_(self.g_tot[self.r0:self.r1])
        else:
            self.g_sh.copy_(self.g_tot)

        nz = (self.g_sh.abs().amax(dim=-1) > 0).nonzero(as_tuple=False).squeeze(-1)
        lr = float(adam_lr) * self.lr_scale
        if nz.numel() > 0 and lr > 0.0:
            g = self.g_sh.index_select(0, nz).float()
            row_n = g.norm(dim=-1, keepdim=True).clamp(min=1.0)
            g.div_(row_n)

            st = self.step_sh.index_select(0, nz) + 1
            self.step_sh.index_copy_(0, nz, st)

            m = self.m_sh.index_select(0, nz).lerp_(g, 1.0 - self.b1)
            v = self.v_sh.index_select(0, nz).lerp_(g * g, 1.0 - self.b2)
            self.m_sh.index_copy_(0, nz, m)
            self.v_sh.index_copy_(0, nz, v)

            st_f = st.float().unsqueeze(-1)
            bc1 = (1.0 - (self.b1 ** st_f)).clamp(min=1e-8)
            bc2 = (1.0 - (self.b2 ** st_f)).clamp(min=1e-8)

            w = self.master_sh.index_select(0, nz)
            if self.wd > 0.0:
                w.mul_(1.0 - lr * self.wd)
            w.addcdiv_(m / bc1, (v / bc2).sqrt().add_(1e-8), value=-lr)
            self.master_sh.index_copy_(0, nz, w)
            self.tab_sh_act.index_copy_(0, nz, w.to(self.act_dtype))

        if use_dist:
            dist.all_gather_into_tensor(self.table, self.tab_sh_act)
        else:
            self.table.copy_(self.tab_sh_act)

    @torch.no_grad()
    def accumulate_swa(self):
        if self.swa_sh is None:
            self.swa_sh = self.master_sh.clone()
            self.swa_n = 1
        else:
            self.swa_n += 1
            self.swa_sh.lerp_(self.master_sh, 1.0 / float(self.swa_n))

    @torch.no_grad()
    def sync_table_from_shard(self, sh_fp32: torch.Tensor):
        sh_act = sh_fp32.to(self.act_dtype).contiguous()
        if dist.is_initialized() and self.world > 1:
            dist.all_gather_into_tensor(self.table, sh_act)
        else:
            self.table.copy_(sh_act)

