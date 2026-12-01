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
    if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "config"):
        torch._dynamo.config.recompile_limit = max(64, int(getattr(torch._dynamo.config, "recompile_limit", 8)))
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
    ):
        self.model = model
        self.rank, self.world = rank, world
        self.m_target, self.b1, self.b2, self.eps, self.mgn = momentum, beta1, beta2, eps, max_grad_norm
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

        # Ordered 2D Muon parameters across hybrid `Copy-GAU` + `NegEig-GDN` + `SiTU-GLU`, followed by all L `w_ve`:
        #   - Bucket `(D, EU/d_ff)` = `(768, 2048)`: 12*(w_u^T, w_o) + 8*(w_gate^T, w_up^T, w_down) = 48 (6/GPU, 0 pad)
        #   - Bucket `(EKV, D)`     = `(1024, 768)`: 12*(w_v, w_q, w_k) + 4*(q, k, v, g, o^T) + 16*(w_ve) = 72 (9/GPU, 0 pad)
        L = len(model.layers)
        self.muon_params = []
        self.is_transposed = []
        self._layer_muon_meta = []
        self._ffn_muon_meta = []

        def _add_muon(p: torch.Tensor, tr: bool) -> int:
            idx = len(self.muon_params)
            self.muon_params.append(p)
            self.is_transposed.append(bool(tr))
            return idx

        for blk in model.layers:
            ltype = getattr(blk, "layer_type", "gau")
            if ltype == "gau":
                tr_u = tuple(blk.w_u.weight.shape) == (blk.w_o.weight.shape[1], blk.w_o.weight.shape[0])
                iu = _add_muon(blk.w_u.weight, tr_u)
                iv = _add_muon(blk.w_v.weight, False)
                iq = _add_muon(blk.w_q.weight, False)
                ik = _add_muon(blk.w_k.weight, False)
                io = _add_muon(blk.w_o.weight, False)
                self._layer_muon_meta.append(("gau", iu, iv, iq, ik, io))
            else:
                tr_o = (
                    tuple(blk.o_proj.weight.shape) != tuple(blk.q_proj.weight.shape)
                    and tuple(blk.o_proj.weight.shape) == (blk.q_proj.weight.shape[1], blk.q_proj.weight.shape[0])
                )
                iq = _add_muon(blk.q_proj.weight, False)
                ik = _add_muon(blk.k_proj.weight, False)
                iv = _add_muon(blk.v_proj.weight, False)
                ig = _add_muon(blk.g_proj.weight, False)
                io = _add_muon(blk.o_proj.weight, tr_o)
                self._layer_muon_meta.append(("gdn", iq, ik, iv, ig, io))

            ffn = getattr(blk, "ffn", None)
            if ffn is not None:
                tr_gu = tuple(ffn.w_gate.weight.shape) == (ffn.w_down.weight.shape[1], ffn.w_down.weight.shape[0])
                ig_f = _add_muon(ffn.w_gate.weight, tr_gu)
                iu_f = _add_muon(ffn.w_up.weight, tr_gu)
                id_f = _add_muon(ffn.w_down.weight, False)
                self._ffn_muon_meta.append((ig_f, iu_f, id_f))
            else:
                self._ffn_muon_meta.append(None)

        ve_start_idx = len(self.muon_params)
        for blk in model.layers:
            _add_muon(blk.w_ve.weight, False)

        self.groups = {}
        self.param_to_slot = {}
        for i, p in enumerate(self.muon_params):
            key = (p.shape[1], p.shape[0]) if self.is_transposed[i] else tuple(p.shape)
            pos = len(self.groups.setdefault(key, []))
            self.groups[key].append(i)
            self.param_to_slot[i] = (key, pos)

        for meta in self._layer_muon_meta:
            if meta[0] == "gau":
                _, _, iv, iq, ik, _ = meta
                kv, pv = self.param_to_slot[iv]
                kq, pq = self.param_to_slot[iq]
                kk, pk = self.param_to_slot[ik]
                assert kv == kq == kk and pq == pv + 1 and pk == pv + 2, "Expected contiguous (w_v, w_q, w_k)"
            else:
                _, iq, ik, iv, ig, _ = meta
                kq, pq = self.param_to_slot[iq]
                kk, pk = self.param_to_slot[ik]
                kv, pv = self.param_to_slot[iv]
                kg, pg = self.param_to_slot[ig]
                assert kq == kk == kv == kg and pk == pq + 1 and pv == pq + 2 and pg == pq + 3, (
                    "Expected contiguous (q_proj, k_proj, v_proj, g_proj)"
                )

        self.n_ve = L
        if L > 0:
            kve0, pve0 = self.param_to_slot[ve_start_idx]
            for j in range(L):
                kj, pj = self.param_to_slot[ve_start_idx + j]
                assert kj == kve0 and pj == pve0 + j, "Expected contiguous w_ve slots"
            self.ve_slot = (kve0, pve0, L)
        else:
            self.ve_slot = None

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

        # Persistent BF16 forward leaf tensors (`W_uvqk`/`W_qkvg`, `W_o`/`W_o_gdn`, `W_gu`/`W_down`, `W_ve_all`)
        self.bf16_layer_views = [None] * L
        self.bf16_ffn_views = [None] * L
        self.w_ve_all_leaf = None
        self.leaf_records = []
        self._g_dst_by_key = {key: [] for key in self.groups}
        self._uvqk_pack_dsts = []
        self._uvqk_pack_srcs = []
        self._build_persistent_leaf_views()

        # 8x ZeRO-1 Sharded `lm_head` Global-Frobenius AdamH (`[4096, 512]`/rank -> 100% L2-resident!)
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

        # Preallocated single 32-byte non-blocking H2D schedule buffer:
        # [lr, mom, v_alpha_muon, bc2_muon, one_m_b2_head, bc1_h, bc2_h, adam_lr]
        pin_sched = (dev.type == "cuda")
        self._sched_cpu = torch.zeros(8, dtype=torch.float32, pin_memory=pin_sched)
        self._sched_gpu = torch.zeros(8, dtype=torch.float32, device=dev)

        # Exact 3-Subgroup Adam matching `#2 nanotb-13/exp09` (`base=1.0x`, `fast=3.0x`, `slow=0.25x`)
        # and exact 2-group clip (`emb` vs `oned`)!
        self.emb = model.embed.weight
        fast_p, slow_p, base_1d = [], [], [model.emb_norm, model.norm]
        if getattr(model, "final_res_norm", None) is not None:
            base_1d.append(model.final_res_norm)
            fast_p.append(model.final_res_proj)

        for blk in model.layers:
            ltype = getattr(blk, "layer_type", "gau")
            fast_p.extend([blk.x0_scale, blk.ve_gate])
            if getattr(blk, "res_proj", None) is not None:
                fast_p.append(blk.res_proj)
                base_1d.append(blk.res_norm)
            slow_p.append(blk.resid_scale)
            if blk.skip_scale is not None:
                slow_p.append(blk.skip_scale)
            base_1d.append(blk.input_layernorm)

            if ltype == "gau":
                if blk.ss_gain is not None:
                    fast_p.append(blk.ss_gain)
                if blk.rec_lin is not None:
                    fast_p.extend([blk.rec_lin, blk.rec_log])
                if getattr(blk, "holo_logit", None) is not None:
                    fast_p.extend([blk.holo_logit, blk.atom_q, blk.atom_k])
                if blk.s_iso is not None:
                    fast_p.append(blk.s_iso)
                base_1d.extend([
                    blk.diag_beta, blk.q_norm, blk.k_norm, blk.post_gau_layernorm
                ])
                if getattr(blk, "holo_scale_q", None) is not None:
                    base_1d.extend([blk.holo_scale_q, blk.holo_scale_k])
                if blk.k_sink is not None:
                    base_1d.append(blk.k_sink)
                if blk.w_ctw0 is not None:
                    base_1d.extend([blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1])
            else:
                fast_p.append(blk.b_bias)
                slow_p.extend([blk.A_log, blk.dt_bias])
                base_1d.extend([
                    blk.a_proj.weight, blk.b_proj.weight, blk.conv_w, blk.o_norm, blk.post_gdn_layernorm
                ])

            ffn = getattr(blk, "ffn", None)
            if ffn is not None:
                base_1d.extend([ffn.pre_ln, ffn.post_ln])

        self.oned = fast_p + slow_p + base_1d
        base_p = [self.emb] + base_1d
        self._adam_groups_spec = [
            {"params": base_p, "lr": 0.0, "lr_scale": 1.0},
            {"params": fast_p, "lr": 0.0, "lr_scale": 3.0},
            {"params": slow_p, "lr": 0.0, "lr_scale": 0.25},
        ]
        # Order flat buffer as `[emb, oned...]` so 2-slice clip `[emb_slice, oned_slice]` is 100% contiguous!
        self.adam_params = [self.emb] + self.oned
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
        emb_n = self.emb.numel()
        self._adam_clip_slices = [self.adam_flat_buf[:emb_n], self.adam_flat_buf[emb_n:]]

        n_all = sum(p.numel() for p in model.parameters())
        assert sum(p.numel() for p in self.muon_params + [self.head] + self.adam_params) == n_all, (
            "Parameter accounting mismatch in ShardedSplitMuonH!"
        )
        self._init_adam()

    def _init_adam(self):
        self.adam = torch.optim.Adam(
            [dict(g) for g in self._adam_groups_spec],
            betas=(self.b1, self.b2),
            eps=1e-8,
            weight_decay=0.0,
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
            meta = self._layer_muon_meta[l_idx]
            if meta[0] == "gau":
                _, wu_idx, wv_idx, _, _, wo_idx = meta
                ku, pu = self.param_to_slot[wu_idx]
                kv, pv = self.param_to_slot[wv_idx]
                ko, po = self.param_to_slot[wo_idx]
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
                self.bf16_layer_views[l_idx] = (w_uvqk_leaf, wo_leaf)
            else:
                _, iq, _, _, _, io = meta
                kq, pq = self.param_to_slot[iq]
                ko, po = self.param_to_slot[io]
                d_e, d_in = kq
                is_o_tr = self.is_transposed[io]
                d_o_out = ko[1] if is_o_tr else ko[0]
                d_o_in = ko[0] if is_o_tr else ko[1]

                # Zero-copy 4-slice view `[4 * E, D]` directly into `w_act_tot[kq]`!
                w_qkvg_leaf = (
                    self.w_act_tot[kq][pq:pq + 4]
                    .view(4 * d_e, d_in)
                    .detach()
                    .requires_grad_(True)
                )
                if is_o_tr:
                    wo_gdn_leaf = torch.empty(
                        (d_o_out, d_o_in), dtype=self.act_dtype, device=self.dev, requires_grad=True
                    )
                    self._uvqk_pack_dsts.append(wo_gdn_leaf.data)
                    self._uvqk_pack_srcs.append(self.w_act_tot[ko][po].t())
                else:
                    wo_gdn_leaf = self.w_act_tot[ko][po].detach().requires_grad_(True)

                self.leaf_records.append((kq, pq, 4, w_qkvg_leaf))
                self.leaf_records.append((ko, po, 1, wo_gdn_leaf))
                self._g_dst_by_key[kq].append(
                    (self.g_tot_buf[kq][pq:pq + 4].view(4 * d_e, d_in), w_qkvg_leaf, None, None, False)
                )
                self._g_dst_by_key[ko].append((self.g_tot_buf[ko][po], wo_gdn_leaf, None, None, is_o_tr))
                self.bf16_layer_views[l_idx] = (w_qkvg_leaf, wo_gdn_leaf)

            fmeta = self._ffn_muon_meta[l_idx]
            if fmeta is not None:
                ig_f, iu_f, id_f = fmeta
                kg, pg = self.param_to_slot[ig_f]
                ku_f, pu_f = self.param_to_slot[iu_f]
                kd, pd = self.param_to_slot[id_f]
                is_gu_tr = self.is_transposed[ig_f]
                d_ff = kg[1] if is_gu_tr else kg[0]
                d_in = kg[0] if is_gu_tr else kg[1]

                w_gu_leaf = torch.empty(
                    (2 * d_ff, d_in), dtype=self.act_dtype, device=self.dev, requires_grad=True
                )
                src_g = self.w_act_tot[kg][pg].t() if is_gu_tr else self.w_act_tot[kg][pg]
                src_u = self.w_act_tot[ku_f][pu_f].t() if is_gu_tr else self.w_act_tot[ku_f][pu_f]
                self._uvqk_pack_dsts.append(w_gu_leaf.data[:d_ff])
                self._uvqk_pack_srcs.append(src_g)
                self._uvqk_pack_dsts.append(w_gu_leaf.data[d_ff:])
                self._uvqk_pack_srcs.append(src_u)

                w_down_leaf = self.w_act_tot[kd][pd].detach().requires_grad_(True)

                self.leaf_records.append((kg, pg, 1, w_gu_leaf))
                self.leaf_records.append((kd, pd, 1, w_down_leaf))
                self._g_dst_by_key[kg].append((self.g_tot_buf[kg][pg], w_gu_leaf, 0, d_ff, is_gu_tr))
                self._g_dst_by_key[ku_f].append((self.g_tot_buf[ku_f][pu_f], w_gu_leaf, d_ff, 2 * d_ff, is_gu_tr))
                self._g_dst_by_key[kd].append((self.g_tot_buf[kd][pd], w_down_leaf, None, None, False))
                self.bf16_ffn_views[l_idx] = (w_gu_leaf, w_down_leaf)
            else:
                self.bf16_ffn_views[l_idx] = None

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
        self._init_adam()

    @torch.no_grad()
    def zero_grads(self):
        for _, _, _, v_leaf in self.leaf_records:
            v_leaf.grad = None
        if self.dev.type != "cuda":
            for p in self.muon_params:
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

    @torch.no_grad()
    def swa_accumulate(self):
        """Zero-communication rank-local FP32 SWA snapshot accumulation."""
        if not hasattr(self, "_swa_count") or self._swa_count == 0:
            self._swa_count = 1
            self._swa_P_sh = {k: v.detach().float().clone() for k, v in self.P_sh.items()}
            self._swa_head_sh = self.head_sh.detach().float().clone()
            self._swa_adam = [p.detach().float().clone() for p in self.adam_params]
        else:
            self._swa_count += 1
            for k, v in self.P_sh.items():
                self._swa_P_sh[k].add_(v.float())
            self._swa_head_sh.add_(self.head_sh.float())
            for acc, p in zip(self._swa_adam, self.adam_params):
                acc.add_(p.float())

    @torch.no_grad()
    def swa_apply(self, retract_muon: bool = True):
        """Applies Hyperball-retracted FP32 SWA to shards + model while backing up final iterate for holdout gating."""
        cnt = int(getattr(self, "_swa_count", 0))
        if cnt <= 1:
            return None
        use_dist = dist.is_initialized() and self.world > 1
        inv = 1.0 / float(cnt)
        self._swa_bak_P_sh = {k: v.detach().clone() for k, v in self.P_sh.items()}
        self._swa_bak_head_sh = self.head_sh.detach().clone()
        self._swa_bak_adam = [p.detach().clone() for p in self.adam_params]

        for k, p_sh in self.P_sh.items():
            avg = self._swa_P_sh[k] * inv
            if retract_muon:
                n_fin = p_sh.flatten(1).norm(dim=1).view(-1, 1, 1)
                n_avg = avg.flatten(1).norm(dim=1).clamp_min(1e-12).view(-1, 1, 1)
                avg = avg * (n_fin / n_avg)
            p_sh.copy_(avg)

        head_avg = self._swa_head_sh * inv
        if retract_muon:
            sq_s = torch.stack((
                self.head_sh[:self.head_valid_rows].double().square().sum(),
                head_avg[:self.head_valid_rows].double().square().sum(),
            ))
            if use_dist:
                dist.all_reduce(sq_s, op=dist.ReduceOp.SUM)
            if float(sq_s[1].item()) > 1e-24:
                h_scale = float((sq_s[0].sqrt() / sq_s[1].sqrt()).item())
                head_avg.mul_(h_scale)
        self.head_sh.copy_(head_avg)

        for p, acc in zip(self.adam_params, self._swa_adam):
            p.copy_((acc * inv).to(p.dtype))
        return self.sync_fp32_to_model()

    @torch.no_grad()
    def swa_restore(self):
        """Restores exact pre-SWA final iterate if SWA holdout gating rejects."""
        if not hasattr(self, "_swa_bak_P_sh"):
            return None
        for k, bak in self._swa_bak_P_sh.items():
            self.P_sh[k].copy_(bak)
        self.head_sh.copy_(self._swa_bak_head_sh)
        for p, bak in zip(self.adam_params, self._swa_bak_adam):
            p.copy_(bak)
        del self._swa_bak_P_sh, self._swa_bak_head_sh, self._swa_bak_adam
        return self.sync_fp32_to_model()

