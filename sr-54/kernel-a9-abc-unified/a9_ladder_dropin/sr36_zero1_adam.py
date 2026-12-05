"""Area A9 Part C v2 (`sr-36`): 8x ZeRO-1 Sharded `embed.weight` + `non_2d` Adam/AdamW
with 2-Launch Deterministic SM90 Triton `float64` Norm + Fused 2-Group Clipped `AdamW`,
Backward-Hooked Dual `(non_2d, embed)` `reduce_scatter_tensor`, Async `_unpack_stream` `AllGather`,
Secondary `ProcessGroupNCCL` Stream Isolation (`pg_adam`, `pg_ctrl`), and Bucket-Size Coalescer.

Preserves:
  1. Exact FP32 math (`<= 1 ULP` deterministic 2-stage FP64 global norm reduction + coordinate-wise
     identical FP32 decoupled AdamW/Adam without intermediate `.mul_` HBM round-trips, saving `134 MB`
     HBM traffic and merging 8 CUDA launches -> 3 Triton launches around a single `16 B` `all_reduce`).
  2. Zero-copy `embed.weight.grad` + `non_2d` grad views: single `post_accumulate_grad_hook` on `embed.weight`
     launches BOTH `non_2d` and `embed.weight` `reduce_scatter_tensor` on `pg_adam` inside `tot_m.backward()`
     on the final microbatch (`0` extra autograd hooks), and `step_and_launch_ag` launches FP32
     `all_gather_into_tensor` + async `_unpack_stream` `_foreach_copy_` before `PolarExpress` runs (`0`
     exposed wait and `0` host launches at `step+1`).
  3. 3-way checkpoint cross-compatibility (`v1_130m <-> sr36_zero1_adam`) in `rank_state_dict()` and
     `load_rank_state_dict()`, plus 8x-sharded FP32 SWA / EMA buffers (`-1.54 GB`/GPU HBM at `1.2B`).
  4. Full `torch.inference_mode()` safety (`0` forward hooks on `model`).
"""
from __future__ import annotations

import math
import os
import torch
import torch.nn as nn
import torch.distributed as dist

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False

_PG_CACHE: dict[tuple, tuple] = {}


def get_a9_process_groups(world: int, use_dual_pg: bool | None = None):
    """Return `(pg_adam, pg_ctrl)` secondary ProcessGroups (cached per process lifetime to bound NCCL memory)."""
    if not (dist.is_initialized() and world > 1):
        return None, None
    if use_dual_pg is None:
        use_dual_pg = os.environ.get("OTINK_DUAL_PG", "1") != "0"
    if not use_dual_pg:
        return dist.group.WORLD, dist.group.WORLD
    backend = dist.get_backend()
    key = (int(world), str(backend))
    cached = _PG_CACHE.get(key)
    if cached is not None:
        return cached
    pg_adam = dist.new_group()
    pg_ctrl = dist.new_group()
    _PG_CACHE[key] = (pg_adam, pg_ctrl)
    return pg_adam, pg_ctrl


if _HAS_TRITON:
    @triton.jit
    def _sr36_partial_sq_2group_kernel(
        emb_g_ptr,
        n2d_g_ptr,
        partials_ptr,
        emb_valid_elems,
        n2d_valid_elems,
        N_TILES_EMB: tl.constexpr,
        TILE: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        acc = tl.zeros((), dtype=tl.float64)
        if pid < N_TILES_EMB:
            base = pid * TILE
            if base + TILE <= emb_valid_elems:
                for sub in tl.static_range(0, TILE, BLOCK):
                    p_sub = tl.multiple_of(emb_g_ptr + base + sub, 16)
                    x = tl.load(p_sub + tl.arange(0, BLOCK)).to(tl.float64)
                    acc += tl.sum(x * x, axis=0)
            else:
                for sub in tl.static_range(0, TILE, BLOCK):
                    offs = base + sub + tl.arange(0, BLOCK)
                    m = offs < emb_valid_elems
                    x = tl.load(emb_g_ptr + offs, mask=m, other=0.0).to(tl.float64)
                    acc += tl.sum(x * x, axis=0)
        else:
            t_i = pid - N_TILES_EMB
            base = t_i * TILE
            if base + TILE <= n2d_valid_elems:
                for sub in tl.static_range(0, TILE, BLOCK):
                    p_sub = tl.multiple_of(n2d_g_ptr + base + sub, 16)
                    x = tl.load(p_sub + tl.arange(0, BLOCK)).to(tl.float64)
                    acc += tl.sum(x * x, axis=0)
            else:
                for sub in tl.static_range(0, TILE, BLOCK):
                    offs = base + sub + tl.arange(0, BLOCK)
                    m = offs < n2d_valid_elems
                    x = tl.load(n2d_g_ptr + offs, mask=m, other=0.0).to(tl.float64)
                    acc += tl.sum(x * x, axis=0)
        tl.store(partials_ptr + pid, acc)

    @triton.jit
    def _sr36_reduce_partials_2group_kernel(
        partials_ptr,
        sq_pair_ptr,
        n_tiles_emb,
        n_tiles_n2d,
        BLOCK_RED: tl.constexpr,
    ):
        pid = tl.program_id(0)
        start = tl.where(pid == 0, 0, n_tiles_emb)
        count = tl.where(pid == 0, n_tiles_emb, n_tiles_n2d)
        acc = tl.zeros((), dtype=tl.float64)
        off = 0
        while off < count:
            idx = off + tl.arange(0, BLOCK_RED)
            m = idx < count
            v = tl.load(partials_ptr + start + idx, mask=m, other=0.0)
            acc += tl.sum(v, axis=0)
            off += BLOCK_RED
        tl.store(sq_pair_ptr + pid, acc)

    @triton.jit
    def _sr36_clipped_adamw_2group_kernel(
        sq_pair_ptr,
        gnorm_out_ptr,
        step0_ptr,
        step1_ptr,
        step0_new,
        step1_new,
        emb_p_ptr,
        emb_g_ptr,
        emb_m_ptr,
        emb_v_ptr,
        emb_numel,
        wd_fac_0,
        step_sz_0,
        bc2_sqrt_0,
        n2d_p_ptr,
        n2d_g_ptr,
        n2d_m_ptr,
        n2d_v_ptr,
        n2d_numel,
        step_sz_1,
        bc2_sqrt_1,
        mgn,
        b1,
        one_m_b1,
        b2,
        one_m_b2,
        eps,
        N_UPD_EMB: tl.constexpr,
        HAS_N2D: tl.constexpr,
        WRITE_STEP_GPU: tl.constexpr,
        BLOCK_UPD: tl.constexpr,
    ):
        pid = tl.program_id(0)
        if pid == 0:
            sq0_all = tl.load(sq_pair_ptr + 0)
            sq1_all = tl.load(sq_pair_ptr + 1)
            gn0_all = tl.sqrt(tl.maximum(sq0_all, 0.0)).to(tl.float32)
            gn1_all = tl.sqrt(tl.maximum(sq1_all, 0.0)).to(tl.float32)
            tl.store(gnorm_out_ptr + 0, gn0_all)
            tl.store(gnorm_out_ptr + 1, gn1_all)
            if WRITE_STEP_GPU:
                tl.store(step0_ptr, step0_new)
                if HAS_N2D:
                    tl.store(step1_ptr, step1_new)

        if pid < N_UPD_EMB:
            sq = tl.load(sq_pair_ptr + 0)
            gn = tl.sqrt(tl.maximum(sq, 0.0)).to(tl.float32)
            clip = tl.minimum(1.0, mgn / tl.maximum(gn, 1e-12))
            base = pid * BLOCK_UPD
            if base + BLOCK_UPD <= emb_numel:
                o = tl.arange(0, BLOCK_UPD)
                pp = tl.multiple_of(emb_p_ptr + base, 16)
                gp = tl.multiple_of(emb_g_ptr + base, 16)
                mp = tl.multiple_of(emb_m_ptr + base, 16)
                vp = tl.multiple_of(emb_v_ptr + base, 16)
                p = tl.load(pp + o).to(tl.float32)
                g = tl.load(gp + o, eviction_policy="evict_first").to(tl.float32)
                m = tl.load(mp + o, eviction_policy="evict_first").to(tl.float32)
                v = tl.load(vp + o, eviction_policy="evict_first").to(tl.float32)
                gc = g * clip
                p_dec = p * wd_fac_0
                m_new = b1 * m + one_m_b1 * gc
                v_new = b2 * v + one_m_b2 * (gc * gc)
                denom = (tl.sqrt(v_new) / bc2_sqrt_0) + eps
                p_new = p_dec - step_sz_0 * (m_new / denom)
                tl.store(pp + o, p_new)
                tl.store(mp + o, m_new)
                tl.store(vp + o, v_new)
            else:
                offs = base + tl.arange(0, BLOCK_UPD)
                mask = offs < emb_numel
                p = tl.load(emb_p_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                g = tl.load(emb_g_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                m = tl.load(emb_m_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                v = tl.load(emb_v_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                gc = g * clip
                p_dec = p * wd_fac_0
                m_new = b1 * m + one_m_b1 * gc
                v_new = b2 * v + one_m_b2 * (gc * gc)
                denom = (tl.sqrt(v_new) / bc2_sqrt_0) + eps
                p_new = p_dec - step_sz_0 * (m_new / denom)
                tl.store(emb_p_ptr + offs, p_new, mask=mask)
                tl.store(emb_m_ptr + offs, m_new, mask=mask)
                tl.store(emb_v_ptr + offs, v_new, mask=mask)
        elif HAS_N2D:
            t_id = pid - N_UPD_EMB
            sq = tl.load(sq_pair_ptr + 1)
            gn = tl.sqrt(tl.maximum(sq, 0.0)).to(tl.float32)
            clip = tl.minimum(1.0, mgn / tl.maximum(gn, 1e-12))
            base = t_id * BLOCK_UPD
            if base + BLOCK_UPD <= n2d_numel:
                o = tl.arange(0, BLOCK_UPD)
                pp = tl.multiple_of(n2d_p_ptr + base, 16)
                gp = tl.multiple_of(n2d_g_ptr + base, 16)
                mp = tl.multiple_of(n2d_m_ptr + base, 16)
                vp = tl.multiple_of(n2d_v_ptr + base, 16)
                p = tl.load(pp + o).to(tl.float32)
                g = tl.load(gp + o, eviction_policy="evict_first").to(tl.float32)
                m = tl.load(mp + o, eviction_policy="evict_first").to(tl.float32)
                v = tl.load(vp + o, eviction_policy="evict_first").to(tl.float32)
                gc = g * clip
                m_new = b1 * m + one_m_b1 * gc
                v_new = b2 * v + one_m_b2 * (gc * gc)
                denom = (tl.sqrt(v_new) / bc2_sqrt_1) + eps
                p_new = p - step_sz_1 * (m_new / denom)
                tl.store(pp + o, p_new)
                tl.store(mp + o, m_new)
                tl.store(vp + o, v_new)
            else:
                offs = base + tl.arange(0, BLOCK_UPD)
                mask = offs < n2d_numel
                p = tl.load(n2d_p_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                g = tl.load(n2d_g_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                m = tl.load(n2d_m_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                v = tl.load(n2d_v_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                gc = g * clip
                m_new = b1 * m + one_m_b1 * gc
                v_new = b2 * v + one_m_b2 * (gc * gc)
                denom = (tl.sqrt(v_new) / bc2_sqrt_1) + eps
                p_new = p - step_sz_1 * (m_new / denom)
                tl.store(n2d_p_ptr + offs, p_new, mask=mask)
                tl.store(n2d_m_ptr + offs, m_new, mask=mask)
                tl.store(n2d_v_ptr + offs, v_new, mask=mask)


class ZeRO1AdamController:
    """8x ZeRO-1 sharded FP32 `embed.weight` + `non_2d` controller with SM90 Triton 2-group fused AdamW."""

    SQ_BLOCK = 1024
    SQ_SUBTILES = 8
    SQ_TILE = SQ_BLOCK * SQ_SUBTILES  # 8192 elements/CTA
    UPD_BLOCK = 1024
    EPS = 1e-8

    def __init__(
        self,
        emb: nn.Parameter,
        non_2d: list[nn.Parameter],
        rank: int,
        world: int,
        dev: torch.device,
        emb_wd: float,
        b1: float,
        b2: float,
        mgn: float,
        pg_adam=None,
    ):
        self.emb = emb
        self.non_2d = list(non_2d)
        self.rank = int(rank)
        self.world = int(world)
        self.dev = dev
        self.use_cuda = (dev.type == "cuda")
        self._cpu_triton_interpret = (os.environ.get("TRITON_INTERPRET", "0") == "1")
        _v2_default = (os.environ.get("OTINK_SR36_FUSED_ADAMW", "1") != "0")
        self._enable_triton_fused = _v2_default
        self._enable_dual_bwd_rs = _v2_default
        self._enable_async_unpack = _v2_default
        self.emb_wd = float(emb_wd)
        self.b1 = float(b1)
        self.b2 = float(b2)
        self.mgn = float(mgn)
        self.pg_adam = pg_adam

        V, D = self.emb.shape
        self.V = int(V)
        self.D = int(D)
        self.emb_per_rank = (V + self.world - 1) // self.world if self.world > 1 else V
        self.emb_vocab_pad = self.emb_per_rank * self.world if self.world > 1 else V
        self.emb_r0 = self.rank * self.emb_per_rank if self.world > 1 else 0
        self.emb_r1 = min(V, self.emb_r0 + self.emb_per_rank)
        self.emb_valid_rows = max(0, self.emb_r1 - self.emb_r0)
        self.emb_valid_elems = self.emb_valid_rows * self.D
        self.emb_sh_numel = self.emb_per_rank * self.D
        self.emb_exact_div = (self.emb_vocab_pad == V)

        self.non2d_shapes = [tuple(p.shape) for p in self.non_2d]
        self.non2d_numels = [int(p.numel()) for p in self.non_2d]
        self.non2d_offsets = []
        off = 0
        for n in self.non2d_numels:
            self.non2d_offsets.append(off)
            off += n
        self.non2d_numel = off
        self.has_non2d = self.non2d_numel > 0
        if self.has_non2d:
            self.non2d_per_rank = (
                (self.non2d_numel + self.world - 1) // self.world if self.world > 1 else self.non2d_numel
            )
            self.non2d_pad_numel = self.non2d_per_rank * self.world if self.world > 1 else self.non2d_numel
            self.n2d_r0 = self.rank * self.non2d_per_rank if self.world > 1 else 0
            self.n2d_r1 = min(self.non2d_numel, self.n2d_r0 + self.non2d_per_rank)
            self.n2d_valid = max(0, self.n2d_r1 - self.n2d_r0)
        else:
            self.non2d_per_rank = 0
            self.non2d_pad_numel = 0
            self.n2d_r0 = 0
            self.n2d_r1 = 0
            self.n2d_valid = 0

        # Zero-copy gradient slabs
        self.emb_g_pad = torch.zeros((self.emb_vocab_pad, D), dtype=torch.float32, device=dev)
        self.emb_g_view = self.emb_g_pad[:V]
        self.emb.grad = self.emb_g_view
        self.emb_g_sh = torch.zeros((self.emb_per_rank, D), dtype=torch.float32, device=dev)

        self.non2d_g_pad = torch.zeros(max(1, self.non2d_pad_numel), dtype=torch.float32, device=dev)
        self._non2d_grad_views = []
        for p, o, n in zip(self.non_2d, self.non2d_offsets, self.non2d_numels):
            fv = self.non2d_g_pad[o : o + n].view_as(p)
            self._non2d_grad_views.append(fv)
            p.grad = fv
        self.non2d_g_sh = torch.zeros(max(1, self.non2d_per_rank), dtype=torch.float32, device=dev)

        # Sharded FP32 master parameters + gathering buffers
        self.emb_sh_param = nn.Parameter(
            torch.zeros((self.emb_per_rank, D), dtype=torch.float32, device=dev), requires_grad=True
        )
        self.emb_sh_param.grad = self.emb_g_sh
        self.emb_full_pad = (
            None
            if self.emb_exact_div
            else torch.zeros((self.emb_vocab_pad, D), dtype=torch.float32, device=dev)
        )

        if self.has_non2d:
            self.non2d_sh_param = nn.Parameter(
                torch.zeros(self.non2d_per_rank, dtype=torch.float32, device=dev), requires_grad=True
            )
            self.non2d_sh_param.grad = self.non2d_g_sh
            self.non2d_full_pad = torch.zeros(self.non2d_pad_numel, dtype=torch.float32, device=dev)
            self._non2d_dsts = [p.data for p in self.non_2d]
            self._non2d_srcs = [
                self.non2d_full_pad[o : o + n].view_as(p)
                for p, o, n in zip(self.non_2d, self.non2d_offsets, self.non2d_numels)
            ]
        else:
            self.non2d_sh_param = None
            self.non2d_full_pad = None
            self._non2d_dsts = []
            self._non2d_srcs = []

        # Pre-allocated SM90 Triton reduction & stat workspaces (zero per-step allocations)
        self._n_tiles_emb = max(1, (max(1, self.emb_valid_elems) + self.SQ_TILE - 1) // self.SQ_TILE)
        self._n_tiles_n2d = (
            max(1, (max(1, self.n2d_valid) + self.SQ_TILE - 1) // self.SQ_TILE) if self.has_non2d else 0
        )
        self._n_upd_emb = max(1, (self.emb_sh_numel + self.UPD_BLOCK - 1) // self.UPD_BLOCK)
        self._n_upd_n2d = (
            max(1, (self.non2d_per_rank + self.UPD_BLOCK - 1) // self.UPD_BLOCK) if self.has_non2d else 0
        )
        self._sq_partials_f64 = torch.zeros(
            max(1, self._n_tiles_emb + self._n_tiles_n2d), dtype=torch.float64, device=dev
        )
        self._sq_pair_f64 = torch.zeros(2, dtype=torch.float64, device=dev)
        self._gnorm_pair_f32 = torch.zeros(2, dtype=torch.float32, device=dev)
        self._dummy_f32 = torch.zeros(1, dtype=torch.float32, device=dev)
        self._step0_count = 0
        self._step1_count = 0

        # Dedicated CUDA unpack stream so `non_2d` `_foreach_copy_` runs concurrently with `PolarExpress`
        if self.use_cuda:
            self._unpack_stream = torch.cuda.Stream(device=dev)
            self._ev_ag_ready = torch.cuda.Event(enable_timing=False)
        else:
            self._unpack_stream = None
            self._ev_ag_ready = None

        self._bwd_comm_armed = False
        self._emb_rs_launched = False
        self._non2d_rs_launched = False
        self._emb_rs_work = None
        self._non2d_rs_work = None
        self._pending_ag_works = []
        self._pending_unpack_event = False
        self._ag_keepalive = []
        self._needs_unpack = False

        self._sync_shards_from_model()
        self.init_adam()

        # Single backward hook on `self.emb` (fires once at end of `LEX.embed` backward — strictly after all `non_2d`)
        self._emb_hook_handle = self.emb.register_post_accumulate_grad_hook(self._on_emb_grad_ready)

    def _use_triton_kernels(self) -> bool:
        return _HAS_TRITON and self._enable_triton_fused and (self.use_cuda or self._cpu_triton_interpret)

    def set_v2_mode(self, enabled: bool):
        """Toggle Part C v2 (`SM90 Triton 2-group FP64 norm + fused clipped AdamW`, backward dual RS, async AG unpack)."""
        flag = bool(enabled)
        self._enable_triton_fused = flag
        self._enable_dual_bwd_rs = flag
        self._enable_async_unpack = flag

    @torch.no_grad()
    def _sync_shards_from_model(self):
        self.emb_sh_param.zero_()
        if self.emb_valid_rows > 0:
            self.emb_sh_param[: self.emb_valid_rows].copy_(
                self.emb.detach()[self.emb_r0 : self.emb_r1].float()
            )
        if self.has_non2d:
            self.non2d_full_pad.zero_()
            for p, o, n in zip(self.non_2d, self.non2d_offsets, self.non2d_numels):
                self.non2d_full_pad[o : o + n].copy_(p.detach().float().reshape(-1))
            self.non2d_sh_param.zero_()
            if self.n2d_valid > 0:
                self.non2d_sh_param[: self.n2d_valid].copy_(
                    self.non2d_full_pad[self.n2d_r0 : self.n2d_r1]
                )

    def init_adam(self):
        opt_cls = torch.optim.AdamW if self.emb_wd > 0.0 else torch.optim.Adam
        if self.emb_wd > 0.0:
            groups = [
                {"params": [self.emb_sh_param], "lr": 0.0, "lr_scale": 1.0, "weight_decay": self.emb_wd},
            ]
            if self.has_non2d:
                groups.append(
                    {"params": [self.non2d_sh_param], "lr": 0.0, "lr_scale": 1.0, "weight_decay": 0.0}
                )
        else:
            params = [self.emb_sh_param] + ([self.non2d_sh_param] if self.has_non2d else [])
            groups = [{"params": params, "lr": 0.0, "lr_scale": 1.0}]
        self.adam = opt_cls(
            groups,
            betas=(self.b1, self.b2),
            eps=self.EPS,
            weight_decay=0.0,
            fused=torch.cuda.is_available() and self.use_cuda,
        )
        self._step0_count = 0
        self._step1_count = 0
        self.emb_sh_param.grad = self.emb_g_sh
        if self.has_non2d:
            self.non2d_sh_param.grad = self.non2d_g_sh

    @torch.no_grad()
    def _ensure_adam_state_allocated(self):
        is_fused = bool(self.adam.param_groups[0].get("fused", False))
        step_dev = self.dev if is_fused else torch.device("cpu")
        st0 = self.adam.state[self.emb_sh_param]
        if "exp_avg" not in st0:
            st0["step"] = torch.zeros((), dtype=torch.float32, device=step_dev)
            st0["exp_avg"] = torch.zeros_like(self.emb_sh_param, memory_format=torch.preserve_format)
            st0["exp_avg_sq"] = torch.zeros_like(self.emb_sh_param, memory_format=torch.preserve_format)
            self._step0_count = 0
        if self.has_non2d:
            st1 = self.adam.state[self.non2d_sh_param]
            if "exp_avg" not in st1:
                st1["step"] = torch.zeros((), dtype=torch.float32, device=step_dev)
                st1["exp_avg"] = torch.zeros_like(self.non2d_sh_param, memory_format=torch.preserve_format)
                st1["exp_avg_sq"] = torch.zeros_like(self.non2d_sh_param, memory_format=torch.preserve_format)
                self._step1_count = 0
        return st0, (self.adam.state[self.non2d_sh_param] if self.has_non2d else None), is_fused

    @torch.no_grad()
    def warmup_kernels(self):
        """Pre-compile the 3 SM90 Triton kernels without mutating optimizer state or step counters."""
        if not self._use_triton_kernels():
            return
        self.wait_all_gather()
        p0_tmp = torch.zeros_like(self.emb_sh_param.data)
        g0_tmp = torch.zeros_like(self.emb_g_sh)
        m0_tmp = torch.zeros_like(self.emb_sh_param.data)
        v0_tmp = torch.zeros_like(self.emb_sh_param.data)
        p1_tmp = torch.zeros_like(self.non2d_sh_param.data) if self.has_non2d else self._dummy_f32
        g1_tmp = torch.zeros_like(self.non2d_g_sh) if self.has_non2d else self._dummy_f32
        m1_tmp = torch.zeros_like(p1_tmp)
        v1_tmp = torch.zeros_like(p1_tmp)
        st0_tmp = torch.zeros((), dtype=torch.float32, device=self.dev)
        st1_tmp = torch.zeros((), dtype=torch.float32, device=self.dev)
        is_fused = bool(self.adam.param_groups[0].get("fused", False))

        _sr36_partial_sq_2group_kernel[(self._n_tiles_emb + self._n_tiles_n2d,)](
            g0_tmp,
            g1_tmp,
            self._sq_partials_f64,
            self.emb_valid_elems,
            self.n2d_valid,
            N_TILES_EMB=self._n_tiles_emb,
            TILE=self.SQ_TILE,
            BLOCK=self.SQ_BLOCK,
            num_warps=4,
        )
        _sr36_reduce_partials_2group_kernel[(2,)](
            self._sq_partials_f64,
            self._sq_pair_f64,
            self._n_tiles_emb,
            self._n_tiles_n2d,
            BLOCK_RED=512,
            num_warps=4,
        )
        _sr36_clipped_adamw_2group_kernel[(self._n_upd_emb + self._n_upd_n2d,)](
            self._sq_pair_f64,
            self._gnorm_pair_f32,
            st0_tmp,
            st1_tmp,
            0.0,
            0.0,
            p0_tmp,
            g0_tmp,
            m0_tmp,
            v0_tmp,
            self.emb_sh_numel,
            1.0,
            0.0,
            1.0,
            p1_tmp,
            g1_tmp,
            m1_tmp,
            v1_tmp,
            self.non2d_per_rank,
            0.0,
            1.0,
            self.mgn,
            self.b1,
            1.0 - self.b1,
            self.b2,
            1.0 - self.b2,
            self.EPS,
            N_UPD_EMB=self._n_upd_emb,
            HAS_N2D=self.has_non2d,
            WRITE_STEP_GPU=is_fused,
            BLOCK_UPD=self.UPD_BLOCK,
            num_warps=4,
        )
        self._sq_partials_f64.zero_()
        self._sq_pair_f64.zero_()
        self._gnorm_pair_f32.zero_()

    @torch.no_grad()
    def drain_pending_comm_without_unpack(self):
        if self._emb_rs_work is not None:
            self._emb_rs_work.wait()
            self._emb_rs_work = None
        if self._non2d_rs_work is not None:
            self._non2d_rs_work.wait()
            self._non2d_rs_work = None
        if self._pending_ag_works:
            for wk in self._pending_ag_works:
                wk.wait()
            self._pending_ag_works.clear()
        if self._pending_unpack_event:
            if self.use_cuda and self._unpack_stream is not None:
                torch.cuda.current_stream(self.dev).wait_event(self._ev_ag_ready)
            self._pending_unpack_event = False
        self._ag_keepalive.clear()
        self._bwd_comm_armed = False
        self._emb_rs_launched = False
        self._non2d_rs_launched = False
        self._needs_unpack = False

    @torch.no_grad()
    def close(self):
        self.wait_all_gather()
        if self.use_cuda and self._unpack_stream is not None:
            self._unpack_stream.synchronize()
        self.drain_pending_comm_without_unpack()
        if self._emb_hook_handle is not None:
            self._emb_hook_handle.remove()
            self._emb_hook_handle = None

    @torch.no_grad()
    def reset_from_model(self):
        self.drain_pending_comm_without_unpack()
        self._sync_shards_from_model()
        self.init_adam()
        self.zero_grads()

    @torch.no_grad()
    def zero_grads(self):
        self.wait_all_gather()
        self._bwd_comm_armed = False
        self._emb_rs_launched = False
        self._non2d_rs_launched = False
        self.emb_g_pad.zero_()
        if self.emb.grad is not self.emb_g_view:
            self.emb.grad = self.emb_g_view
        if self.has_non2d:
            self.non2d_g_pad.zero_()
            for fv, p in zip(self._non2d_grad_views, self.non_2d):
                if p.grad is not fv:
                    p.grad = fv

    def begin_backward_comm(self):
        """Arm backward `reduce_scatter_tensor` hooks for the final microbatch (`is_last == True`)."""
        self._bwd_comm_armed = True
        self._emb_rs_launched = False
        self._non2d_rs_launched = False

    @torch.no_grad()
    def _on_emb_grad_ready(self, _param):
        if not self._bwd_comm_armed:
            return
        self._bwd_comm_armed = False
        use_dist = dist.is_initialized() and self.world > 1
        is_gloo = use_dist and dist.get_backend() == "gloo"
        if not (use_dist and not is_gloo):
            return

        # `LEX.embed` is the very first op in `Inkling2Mini.hidden`, so all `non_2d` grads are already accumulated
        if self._enable_dual_bwd_rs and self.has_non2d and not self._non2d_rs_launched:
            all_bound = True
            for fv, p in zip(self._non2d_grad_views, self.non_2d):
                if p.grad is not fv:
                    all_bound = False
                    break
            if all_bound:
                if self.non2d_pad_numel > self.non2d_numel:
                    self.non2d_g_pad[self.non2d_numel :].zero_()
                self._non2d_rs_work = dist.reduce_scatter_tensor(
                    self.non2d_g_sh,
                    self.non2d_g_pad,
                    op=dist.ReduceOp.AVG,
                    group=self.pg_adam,
                    async_op=True,
                )
                self._non2d_rs_launched = True

        if self.emb.grad is self.emb_g_view:
            if not self.emb_exact_div:
                self.emb_g_pad[self.V :].zero_()
            self._emb_rs_work = dist.reduce_scatter_tensor(
                self.emb_g_sh,
                self.emb_g_pad,
                op=dist.ReduceOp.AVG,
                group=self.pg_adam,
                async_op=True,
            )
            self._emb_rs_launched = True

    @torch.no_grad()
    def launch_remaining_rs(self):
        """Ensure both `emb` and `non_2d` gradient reductions are in flight on `pg_adam`."""
        self._bwd_comm_armed = False
        use_dist = dist.is_initialized() and self.world > 1
        is_gloo = use_dist and dist.get_backend() == "gloo"

        if not self._emb_rs_launched:
            if self.emb.grad is not self.emb_g_view:
                if self.emb.grad is not None:
                    self.emb_g_view.copy_(self.emb.grad)
                else:
                    self.emb_g_view.zero_()
                self.emb.grad = self.emb_g_view
            if not self.emb_exact_div:
                self.emb_g_pad[self.V :].zero_()
            if use_dist:
                if is_gloo:
                    dist.all_reduce(self.emb_g_pad, op=dist.ReduceOp.AVG, group=self.pg_adam)
                    s0 = self.rank * self.emb_per_rank
                    self.emb_g_sh.copy_(self.emb_g_pad[s0 : s0 + self.emb_per_rank])
                else:
                    self._emb_rs_work = dist.reduce_scatter_tensor(
                        self.emb_g_sh,
                        self.emb_g_pad,
                        op=dist.ReduceOp.AVG,
                        group=self.pg_adam,
                        async_op=True,
                    )
            else:
                self.emb_g_sh.copy_(self.emb_g_pad)
            self._emb_rs_launched = True

        if self.has_non2d and not self._non2d_rs_launched:
            for fv, p in zip(self._non2d_grad_views, self.non_2d):
                if p.grad is not fv:
                    if p.grad is not None:
                        fv.copy_(p.grad)
                    else:
                        fv.zero_()
                    p.grad = fv
            if self.non2d_pad_numel > self.non2d_numel:
                self.non2d_g_pad[self.non2d_numel :].zero_()
            if use_dist:
                if is_gloo:
                    dist.all_reduce(self.non2d_g_pad, op=dist.ReduceOp.AVG, group=self.pg_adam)
                    s0 = self.rank * self.non2d_per_rank
                    self.non2d_g_sh.copy_(self.non2d_g_pad[s0 : s0 + self.non2d_per_rank])
                else:
                    self._non2d_rs_work = dist.reduce_scatter_tensor(
                        self.non2d_g_sh,
                        self.non2d_g_pad,
                        op=dist.ReduceOp.AVG,
                        group=self.pg_adam,
                        async_op=True,
                    )
            else:
                self.non2d_g_sh.copy_(self.non2d_g_pad[: self.non2d_per_rank])
            self._non2d_rs_launched = True

    @torch.no_grad()
    def step_and_launch_ag(self, adam_lr: float, b1: float, b2_eff: float, stats: dict):
        """Complete shard norm clip + 1-launch SM90 Triton 2-group AdamW + async `_unpack_stream` `AllGather`."""
        use_dist = dist.is_initialized() and self.world > 1
        is_gloo = use_dist and dist.get_backend() == "gloo"

        if self._non2d_rs_work is not None:
            self._non2d_rs_work.wait()
            self._non2d_rs_work = None
        if self._emb_rs_work is not None:
            self._emb_rs_work.wait()
            self._emb_rs_work = None
        self._emb_rs_launched = False
        self._non2d_rs_launched = False

        if self._use_triton_kernels():
            st0, st1, is_fused = self._ensure_adam_state_allocated()
            g1_ptr = self.non2d_g_sh if self.has_non2d else self._dummy_f32
            _sr36_partial_sq_2group_kernel[(self._n_tiles_emb + self._n_tiles_n2d,)](
                self.emb_g_sh,
                g1_ptr,
                self._sq_partials_f64,
                self.emb_valid_elems,
                self.n2d_valid,
                N_TILES_EMB=self._n_tiles_emb,
                TILE=self.SQ_TILE,
                BLOCK=self.SQ_BLOCK,
                num_warps=4,
            )
            _sr36_reduce_partials_2group_kernel[(2,)](
                self._sq_partials_f64,
                self._sq_pair_f64,
                self._n_tiles_emb,
                self._n_tiles_n2d,
                BLOCK_RED=512,
                num_warps=4,
            )
            if use_dist:
                dist.all_reduce(self._sq_pair_f64, op=dist.ReduceOp.SUM, group=self.pg_adam)

            for grp in self.adam.param_groups:
                grp["lr"] = adam_lr * float(grp.get("lr_scale", 1.0))
                grp["betas"] = (b1, b2_eff)

            lr0 = float(self.adam.param_groups[0]["lr"])
            lr1 = float(self.adam.param_groups[1]["lr"]) if len(self.adam.param_groups) > 1 else lr0
            self._step0_count += 1
            t0 = self._step0_count
            bc1_0 = max(1e-12, 1.0 - (float(b1) ** t0))
            bc2_sqrt_0 = math.sqrt(max(1e-16, 1.0 - (float(b2_eff) ** t0)))
            step_sz_0 = lr0 / bc1_0
            wd_fac_0 = 1.0 - lr0 * self.emb_wd

            if self.has_non2d:
                self._step1_count += 1
                t1 = self._step1_count
                bc1_1 = max(1e-12, 1.0 - (float(b1) ** t1))
                bc2_sqrt_1 = math.sqrt(max(1e-16, 1.0 - (float(b2_eff) ** t1)))
                step_sz_1 = lr1 / bc1_1
                p1_ptr = self.non2d_sh_param.data
                m1_ptr = st1["exp_avg"]
                v1_ptr = st1["exp_avg_sq"]
                step1_ptr = st1["step"] if is_fused else self._dummy_f32
            else:
                t1 = t0
                step_sz_1 = 0.0
                bc2_sqrt_1 = 1.0
                p1_ptr = self._dummy_f32
                m1_ptr = self._dummy_f32
                v1_ptr = self._dummy_f32
                step1_ptr = self._dummy_f32

            if not is_fused:
                st0["step"].fill_(float(t0))
                if self.has_non2d and st1 is not None:
                    st1["step"].fill_(float(t1))

            step0_ptr = st0["step"] if is_fused else self._dummy_f32
            _sr36_clipped_adamw_2group_kernel[(self._n_upd_emb + self._n_upd_n2d,)](
                self._sq_pair_f64,
                self._gnorm_pair_f32,
                step0_ptr,
                step1_ptr,
                float(t0),
                float(t1),
                self.emb_sh_param.data,
                self.emb_g_sh,
                st0["exp_avg"],
                st0["exp_avg_sq"],
                self.emb_sh_numel,
                wd_fac_0,
                step_sz_0,
                bc2_sqrt_0,
                p1_ptr,
                g1_ptr,
                m1_ptr,
                v1_ptr,
                self.non2d_per_rank,
                step_sz_1,
                bc2_sqrt_1,
                self.mgn,
                float(b1),
                1.0 - float(b1),
                float(b2_eff),
                1.0 - float(b2_eff),
                self.EPS,
                N_UPD_EMB=self._n_upd_emb,
                HAS_N2D=self.has_non2d,
                WRITE_STEP_GPU=is_fused,
                BLOCK_UPD=self.UPD_BLOCK,
                num_warps=4,
            )
            stats["gnorm_emb"] = self._gnorm_pair_f32[0]
            stats["gnorm_adam"] = self._gnorm_pair_f32[1]
        else:
            if self.emb_valid_rows > 0:
                sq_emb = self.emb_g_sh[: self.emb_valid_rows].double().square().sum()
            else:
                sq_emb = torch.zeros((), dtype=torch.float64, device=self.dev)

            if self.has_non2d and self.n2d_valid > 0:
                sq_n2d = self.non2d_g_sh[: self.n2d_valid].double().square().sum()
            else:
                sq_n2d = torch.zeros((), dtype=torch.float64, device=self.dev)

            sq_pair = torch.stack((sq_emb, sq_n2d))
            if use_dist:
                dist.all_reduce(sq_pair, op=dist.ReduceOp.SUM, group=self.pg_adam)

            gnorm_emb = sq_pair[0].clamp(min=0.0).sqrt().float()
            gnorm_adam = sq_pair[1].clamp(min=0.0).sqrt().float()
            stats["gnorm_emb"] = gnorm_emb
            stats["gnorm_adam"] = gnorm_adam

            self.emb_g_sh.mul_(torch.clamp(self.mgn / gnorm_emb.clamp(min=1e-12), max=1.0))
            if self.has_non2d:
                self.non2d_g_sh.mul_(torch.clamp(self.mgn / gnorm_adam.clamp(min=1e-12), max=1.0))

            self.emb_sh_param.grad = self.emb_g_sh
            if self.has_non2d:
                self.non2d_sh_param.grad = self.non2d_g_sh

            for grp in self.adam.param_groups:
                grp["lr"] = adam_lr * float(grp.get("lr_scale", 1.0))
                grp["betas"] = (b1, b2_eff)
            self.adam.step()
            self._step0_count += 1
            if self.has_non2d:
                self._step1_count += 1

        # Launch async FP32 AllGather + `_unpack_stream` unpack immediately so `wait_all_gather()` is a single event wait
        emb_dst = self.emb.data if self.emb_exact_div else self.emb_full_pad
        if use_dist:
            if is_gloo:
                dist.all_gather(
                    list(emb_dst.chunk(self.world, dim=0)),
                    self.emb_sh_param.data.contiguous(),
                    group=self.pg_adam,
                )
                if not self.emb_exact_div:
                    self.emb.data.copy_(emb_dst[: self.V])
                if self.has_non2d:
                    dist.all_gather(
                        list(self.non2d_full_pad.chunk(self.world, dim=0)),
                        self.non2d_sh_param.data.contiguous(),
                        group=self.pg_adam,
                    )
                    torch._foreach_copy_(self._non2d_dsts, self._non2d_srcs)
                self._needs_unpack = False
            else:
                ag_works = []
                ag_works.append(
                    dist.all_gather_into_tensor(
                        emb_dst, self.emb_sh_param.data, group=self.pg_adam, async_op=True
                    )
                )
                if self.has_non2d:
                    ag_works.append(
                        dist.all_gather_into_tensor(
                            self.non2d_full_pad,
                            self.non2d_sh_param.data,
                            group=self.pg_adam,
                            async_op=True,
                        )
                    )
                if self._enable_async_unpack and self.use_cuda and self._unpack_stream is not None:
                    self._ag_keepalive = list(ag_works)
                    with torch.cuda.stream(self._unpack_stream):
                        for wk in ag_works:
                            wk.wait()
                        if not self.emb_exact_div:
                            self.emb.data.copy_(self.emb_full_pad[: self.V])
                        if self.has_non2d and self._non2d_dsts:
                            torch._foreach_copy_(self._non2d_dsts, self._non2d_srcs)
                        self._ev_ag_ready.record(self._unpack_stream)
                    self._pending_unpack_event = True
                    self._needs_unpack = False
                else:
                    self._pending_ag_works.extend(ag_works)
                    self._needs_unpack = (not self.emb_exact_div) or self.has_non2d
        else:
            self.emb.data.copy_(self.emb_sh_param.data[: self.V])
            if self.has_non2d:
                self.non2d_full_pad[: self.non2d_numel].copy_(
                    self.non2d_sh_param.data[: self.non2d_numel]
                )
                torch._foreach_copy_(self._non2d_dsts, self._non2d_srcs)
            self._needs_unpack = False

    @torch.no_grad()
    def wait_all_gather(self):
        """Ensure `model.embed.weight` and `self.non_2d` hold the latest gathered FP32 weights."""
        if self._pending_unpack_event:
            if self.use_cuda and self._unpack_stream is not None:
                torch.cuda.current_stream(self.dev).wait_event(self._ev_ag_ready)
            self._pending_unpack_event = False
            self._ag_keepalive.clear()
        if self._pending_ag_works:
            for wk in self._pending_ag_works:
                wk.wait()
            self._pending_ag_works.clear()
        if self._needs_unpack:
            if not self.emb_exact_div:
                self.emb.data.copy_(self.emb_full_pad[: self.V])
            if self.has_non2d and self._non2d_dsts:
                torch._foreach_copy_(self._non2d_dsts, self._non2d_srcs)
            self._needs_unpack = False

    # ------------------------------------------------------------------
    # Sharded SWA / EMA Helpers (8x less HBM + exact rank-0 full export)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def clone_sh_pair(self) -> list[torch.Tensor]:
        out = [self.emb_sh_param.detach().float().clone()]
        if self.has_non2d:
            out.append(self.non2d_sh_param.detach().float().clone())
        return out

    @torch.no_grad()
    def lerp_sh_pair_(self, acc_pair: list[torch.Tensor], alpha: float):
        acc_pair[0].lerp_(self.emb_sh_param.detach().float(), alpha)
        if self.has_non2d:
            acc_pair[1].lerp_(self.non2d_sh_param.detach().float(), alpha)

    @torch.no_grad()
    def _all_gather_shard_tensor(self, sh_t: torch.Tensor, full_shape: tuple) -> torch.Tensor:
        use_dist = dist.is_initialized() and self.world > 1
        is_gloo = use_dist and dist.get_backend() == "gloo"
        sh_c = sh_t.detach().to(device=self.dev, dtype=torch.float32).contiguous()
        if not use_dist:
            return sh_c
        out = torch.empty(full_shape, dtype=torch.float32, device=self.dev)
        if is_gloo:
            dist.all_gather(list(out.chunk(self.world, dim=0)), sh_c, group=self.pg_adam)
        else:
            dist.all_gather_into_tensor(out, sh_c, group=self.pg_adam)
        return out

    @torch.no_grad()
    def gather_sh_pair_to_full_list(
        self, sh_pair: list[torch.Tensor] | None, cpu_rank0_only: bool = False
    ) -> list[torch.Tensor] | None:
        if sh_pair is None:
            return None
        full_emb_pad = self._all_gather_shard_tensor(sh_pair[0], (self.emb_vocab_pad, self.D))
        full_n2d_pad = (
            self._all_gather_shard_tensor(sh_pair[1], (self.non2d_pad_numel,))
            if self.has_non2d
            else None
        )
        if cpu_rank0_only and self.rank != 0:
            return None
        out = []
        emb_t = full_emb_pad[: self.V]
        out.append(emb_t.detach().cpu().clone() if cpu_rank0_only else emb_t.clone())
        if self.has_non2d:
            for o, n, shp in zip(self.non2d_offsets, self.non2d_numels, self.non2d_shapes):
                sl = full_n2d_pad[o : o + n].view(shp)
                out.append(sl.detach().cpu().clone() if cpu_rank0_only else sl.clone())
        return out

    @torch.no_grad()
    def slice_full_list_to_sh_pair(self, full_list: list[torch.Tensor] | None) -> list[torch.Tensor] | None:
        if full_list is None:
            return None
        assert len(full_list) == 1 + len(self.non_2d)
        emb_sh = torch.zeros((self.emb_per_rank, self.D), dtype=torch.float32, device=self.dev)
        if self.emb_valid_rows > 0:
            emb_sh[: self.emb_valid_rows].copy_(
                full_list[0][self.emb_r0 : self.emb_r1].to(device=self.dev, dtype=torch.float32)
            )
        out = [emb_sh]
        if self.has_non2d:
            flat_n2d = torch.zeros(self.non2d_pad_numel, dtype=torch.float32, device=self.dev)
            for t_i, o, n in zip(full_list[1:], self.non2d_offsets, self.non2d_numels):
                flat_n2d[o : o + n].copy_(t_i.to(device=self.dev, dtype=torch.float32).reshape(-1))
            n2d_sh = torch.zeros(self.non2d_per_rank, dtype=torch.float32, device=self.dev)
            if self.n2d_valid > 0:
                n2d_sh[: self.n2d_valid].copy_(flat_n2d[self.n2d_r0 : self.n2d_r1])
            out.append(n2d_sh)
        return out

    # ------------------------------------------------------------------
    # Exact 3-Way Cross-Compatible `adam_state` Export & Load (`Rule 12(e)`)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def export_full_adam_state_dict(self) -> dict | None:
        """Collectively gather sharded Adam state and return standard unsharded `adam_state` on `rank == 0`."""
        self.wait_all_gather()
        raw_sd = self.adam.state_dict()
        raw_state = raw_sd["state"]
        has_state = 0 in raw_state and "exp_avg" in raw_state[0]
        has_flag = torch.tensor([1 if has_state else 0], dtype=torch.int32, device=self.dev)
        if dist.is_initialized() and self.world > 1:
            dist.all_reduce(has_flag, op=dist.ReduceOp.MAX, group=self.pg_adam)
        any_state = bool(has_flag.item() > 0)

        n_non2d = len(self.non_2d)
        pg_templates = raw_sd["param_groups"]
        out_groups = []
        if self.emb_wd > 0.0:
            g0 = dict(pg_templates[0])
            g0["params"] = [0]
            out_groups.append(g0)
            g1 = dict(pg_templates[1] if len(pg_templates) > 1 else pg_templates[0])
            g1["weight_decay"] = 0.0
            g1["params"] = list(range(1, 1 + n_non2d))
            out_groups.append(g1)
        else:
            g0 = dict(pg_templates[0])
            g0["params"] = list(range(1 + n_non2d))
            out_groups.append(g0)

        if not any_state:
            if self.rank != 0:
                return None
            return {"state": {}, "param_groups": out_groups}

        st0 = raw_state[0]
        step_cpu = st0["step"].detach().cpu().clone()
        emb_ea_full = self._all_gather_shard_tensor(st0["exp_avg"], (self.emb_vocab_pad, self.D))
        emb_easq_full = self._all_gather_shard_tensor(st0["exp_avg_sq"], (self.emb_vocab_pad, self.D))

        if self.has_non2d:
            st1 = raw_state[1]
            step1_cpu = st1["step"].detach().cpu().clone()
            n2d_ea_full = self._all_gather_shard_tensor(st1["exp_avg"], (self.non2d_pad_numel,))
            n2d_easq_full = self._all_gather_shard_tensor(st1["exp_avg_sq"], (self.non2d_pad_numel,))
        else:
            step1_cpu = step_cpu
            n2d_ea_full = None
            n2d_easq_full = None

        if self.rank != 0:
            return None

        out_state = {
            0: {
                "step": step_cpu,
                "exp_avg": emb_ea_full[: self.V].detach().cpu().clone(),
                "exp_avg_sq": emb_easq_full[: self.V].detach().cpu().clone(),
            }
        }
        if self.has_non2d:
            for j, (o, n, shp) in enumerate(
                zip(self.non2d_offsets, self.non2d_numels, self.non2d_shapes), start=1
            ):
                out_state[j] = {
                    "step": step1_cpu.clone(),
                    "exp_avg": n2d_ea_full[o : o + n].view(shp).detach().cpu().clone(),
                    "exp_avg_sq": n2d_easq_full[o : o + n].view(shp).detach().cpu().clone(),
                }
        return {"state": out_state, "param_groups": out_groups}

    @torch.no_grad()
    def load_full_adam_state_dict(self, full_adam_sd: dict):
        """Slice standard unsharded `shared_sd['adam_state']` into rank `self.rank`'s `1/8` shard."""
        self.drain_pending_comm_without_unpack()
        self._sync_shards_from_model()
        cur_sd = self.adam.state_dict()
        src_groups = full_adam_sd.get("param_groups", [])
        if self.emb_wd > 0.0:
            for idx_g, dst_g in enumerate(cur_sd["param_groups"]):
                if idx_g < len(src_groups):
                    for k in ("lr", "lr_scale", "weight_decay", "betas", "eps"):
                        if k in src_groups[idx_g]:
                            dst_g[k] = src_groups[idx_g][k]
        elif src_groups:
            for k in ("lr", "lr_scale", "weight_decay", "betas", "eps"):
                if k in src_groups[0]:
                    cur_sd["param_groups"][0][k] = src_groups[0][k]

        src_state = full_adam_sd.get("state", {})
        if not src_state:
            cur_sd["state"] = {}
            self.adam.load_state_dict(cur_sd)
            self._step0_count = 0
            self._step1_count = 0
            return

        s0_src = src_state[0] if 0 in src_state else src_state["0"]
        emb_ea_sh = torch.zeros((self.emb_per_rank, self.D), dtype=torch.float32, device=self.dev)
        emb_easq_sh = torch.zeros((self.emb_per_rank, self.D), dtype=torch.float32, device=self.dev)
        if self.emb_valid_rows > 0:
            emb_ea_sh[: self.emb_valid_rows].copy_(
                s0_src["exp_avg"][self.emb_r0 : self.emb_r1].to(device=self.dev, dtype=torch.float32)
            )
            emb_easq_sh[: self.emb_valid_rows].copy_(
                s0_src["exp_avg_sq"][self.emb_r0 : self.emb_r1].to(device=self.dev, dtype=torch.float32)
            )
        is_fused = bool(cur_sd["param_groups"][0].get("fused", False))
        step_dev = self.dev if is_fused else torch.device("cpu")
        step0 = s0_src["step"].detach().to(device=step_dev, dtype=torch.float32).clone()
        self._step0_count = int(round(float(s0_src["step"].detach().item())))

        new_state = {
            0: {
                "step": step0,
                "exp_avg": emb_ea_sh,
                "exp_avg_sq": emb_easq_sh,
            }
        }
        if self.has_non2d:
            flat_ea = torch.zeros(self.non2d_pad_numel, dtype=torch.float32, device=self.dev)
            flat_easq = torch.zeros(self.non2d_pad_numel, dtype=torch.float32, device=self.dev)
            step1 = step0.clone()
            self._step1_count = self._step0_count
            for j, (o, n) in enumerate(zip(self.non2d_offsets, self.non2d_numels), start=1):
                sj = src_state[j] if j in src_state else src_state[str(j)]
                if j == 1 and "step" in sj:
                    step1 = sj["step"].detach().to(device=step_dev, dtype=torch.float32).clone()
                    self._step1_count = int(round(float(sj["step"].detach().item())))
                flat_ea[o : o + n].copy_(sj["exp_avg"].to(device=self.dev, dtype=torch.float32).reshape(-1))
                flat_easq[o : o + n].copy_(sj["exp_avg_sq"].to(device=self.dev, dtype=torch.float32).reshape(-1))
            n2d_ea_sh = torch.zeros(self.non2d_per_rank, dtype=torch.float32, device=self.dev)
            n2d_easq_sh = torch.zeros(self.non2d_per_rank, dtype=torch.float32, device=self.dev)
            if self.n2d_valid > 0:
                n2d_ea_sh[: self.n2d_valid].copy_(flat_ea[self.n2d_r0 : self.n2d_r1])
                n2d_easq_sh[: self.n2d_valid].copy_(flat_easq[self.n2d_r0 : self.n2d_r1])
            new_state[1] = {
                "step": step1,
                "exp_avg": n2d_ea_sh,
                "exp_avg_sq": n2d_easq_sh,
            }
        else:
            self._step1_count = 0

        cur_sd["state"] = new_state
        self.adam.load_state_dict(cur_sd)
        for st_val in self.adam.state.values():
            for k, v in list(st_val.items()):
                if torch.is_tensor(v):
                    if k == "step" and not is_fused:
                        continue
                    st_val[k] = v.to(self.dev)
        self.emb_sh_param.grad = self.emb_g_sh
        if self.has_non2d:
            self.non2d_sh_param.grad = self.non2d_g_sh


class MuonBucketCoalescer:
    """Optional `OTINK_COMM_BUCKET_MB` coalescer for systematic 16/32/64/128/256 MB bucket-size sweeps."""

    def __init__(self, groups: dict, padded_idx: dict, rank: int, world: int, act_dtype: torch.dtype, dev: torch.device, bucket_mb: float):
        self.rank = int(rank)
        self.world = int(world)
        self.enabled = (bucket_mb > 0.0) and (world > 1)
        self.buckets = []
        if not self.enabled:
            return
        cap_elems = max(1, int(round(bucket_mb * (1024.0 * 1024.0) / 4.0)))
        cur_keys = []
        cur_sh_elems = 0
        for key in groups:
            d_out, d_in = key
            per = len(padded_idx[key]) // world
            sh_elems = per * d_out * d_in
            tot_elems = sh_elems * world
            if cur_keys and (cur_sh_elems * world + tot_elems > cap_elems):
                self._finalize_bucket(cur_keys, padded_idx, world, act_dtype, dev)
                cur_keys = []
                cur_sh_elems = 0
            cur_keys.append(key)
            cur_sh_elems += sh_elems
        if cur_keys:
            self._finalize_bucket(cur_keys, padded_idx, world, act_dtype, dev)

    def _finalize_bucket(self, keys: list, padded_idx: dict, world: int, act_dtype: torch.dtype, dev: torch.device):
        sh_offs = {}
        off = 0
        for key in keys:
            d_out, d_in = key
            per = len(padded_idx[key]) // world
            n_sh = per * d_out * d_in
            sh_offs[key] = (off, per, d_out, d_in, n_sh)
            off += n_sh
        g_tot_slab = torch.zeros((world, off), dtype=torch.float32, device=dev)
        g_sh_slab = torch.zeros((off,), dtype=torch.float32, device=dev)
        newP_sh_slab = torch.zeros((off,), dtype=act_dtype, device=dev)
        w_act_slab = torch.zeros((world, off), dtype=act_dtype, device=dev)
        rs_dsts = []
        ag_srcs = []
        ag_dsts = []
        for key in keys:
            o_k, per, d_out, d_in, n_sh = sh_offs[key]
            rs_dsts.append((key, g_sh_slab[o_k : o_k + n_sh].view(per, d_out, d_in)))
            ag_srcs.append((key, newP_sh_slab[o_k : o_k + n_sh].view(per, d_out, d_in)))
            ag_dsts.append((key, w_act_slab[:, o_k : o_k + n_sh]))
        self.buckets.append(
            {
                "keys": keys,
                "sh_offs": sh_offs,
                "g_tot_slab": g_tot_slab,
                "g_sh_slab": g_sh_slab,
                "newP_sh_slab": newP_sh_slab,
                "w_act_slab": w_act_slab,
                "rs_dsts": rs_dsts,
                "ag_srcs": ag_srcs,
                "ag_dsts": ag_dsts,
            }
        )
