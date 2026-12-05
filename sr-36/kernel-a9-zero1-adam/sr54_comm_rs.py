"""Area A9 (Part A, sr-54): Backward-overlapped reverse-layer bucketed ZeRO-1 `reduce_scatter_tensor`
with 2D-tiled SM90 Triton multi-matrix slab packing, tail-single-L0 bucketing, and 1-launch global norm reduction.

Preserves 100% exact IEEE-754 FP32 gradient reduction (`ReduceOp.AVG`), exact canonical `(key, pos)` ZeRO-1 rank
ownership in `ShardedInklingMuonH.P_sh` / `g_sh_buf`, unchanged `rank_state_dict()` / `load_rank_state_dict()`,
and strict `torch.inference_mode()` safety.
"""
from __future__ import annotations

import os
import weakref
import torch
import torch.distributed as dist

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _bucket_pack_grads_2d_kernel(
        slab_ptr,
        grad_ptrs_ptr,
        tile_prefix_ptr,
        mat_d_out_ptr,
        mat_d_in_ptr,
        mat_grid_c_ptr,
        mat_mode_ptr,
        mat_dst_off_ptr,
        n_mats: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)

        # Unrolled binary search over `tile_prefix[0 .. n_mats]` (`n_mats <= 256 -> 8 steps`)
        lo = 0
        hi = n_mats
        for _ in tl.static_range(8):
            mid = (lo + hi) >> 1
            v = tl.load(tile_prefix_ptr + mid)
            if pid >= v:
                lo = mid
            else:
                hi = mid
        m = lo

        base_tile = tl.load(tile_prefix_ptr + m)
        local_tile = pid - base_tile
        grid_c = tl.load(mat_grid_c_ptr + m)
        tr = local_tile // grid_c
        tc = local_tile % grid_c

        d_out = tl.load(mat_d_out_ptr + m).to(tl.int64)
        d_in = tl.load(mat_d_in_ptr + m).to(tl.int64)
        dst_off = tl.load(mat_dst_off_ptr + m)
        g_addr = tl.load(grad_ptrs_ptr + m)

        offs_r = (tr * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
        offs_c = (tc * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
        mask_out = (offs_r[:, None] < d_out) & (offs_c[None, :] < d_in)

        if g_addr == 0:
            zeros = tl.zeros((BLOCK, BLOCK), dtype=tl.float32)
            tl.store(slab_ptr + dst_off + offs_r[:, None] * d_in + offs_c[None, :], zeros, mask=mask_out)
            return

        # `mode`: bit 0 = transpose (`(d_in, d_out)` row-major in memory), bit 1 = bfloat16 source
        mode = tl.load(mat_mode_ptr + m)
        is_tr = (mode & 1) != 0
        is_bf16 = (mode & 2) != 0

        if is_bf16:
            g_ptr_bf16 = g_addr.to(tl.pointer_type(tl.bfloat16))
            if not is_tr:
                tile = tl.load(g_ptr_bf16 + offs_r[:, None] * d_in + offs_c[None, :], mask=mask_out, other=0.0).to(
                    tl.float32
                )
            else:
                mask_in = (offs_c[:, None] < d_in) & (offs_r[None, :] < d_out)
                tile_t = tl.load(g_ptr_bf16 + offs_c[:, None] * d_out + offs_r[None, :], mask=mask_in, other=0.0)
                tile = tl.trans(tile_t).to(tl.float32)
        else:
            g_ptr_f32 = g_addr.to(tl.pointer_type(tl.float32))
            if not is_tr:
                tile = tl.load(g_ptr_f32 + offs_r[:, None] * d_in + offs_c[None, :], mask=mask_out, other=0.0)
            else:
                # Source has `(d_in, d_out)` row-major layout: load coalesced along `offs_r`, then `tl.trans`
                mask_in = (offs_c[:, None] < d_in) & (offs_r[None, :] < d_out)
                tile_t = tl.load(g_ptr_f32 + offs_c[:, None] * d_out + offs_r[None, :], mask=mask_in, other=0.0)
                tile = tl.trans(tile_t)

        tl.store(slab_ptr + dst_off + offs_r[:, None] * d_in + offs_c[None, :], tile, mask=mask_out)


class _BucketSpec:
    __slots__ = (
        "idx",
        "layer_lo",
        "layer_hi",
        "n_mats",
        "b_cols",
        "slab_tot",
        "slab_sh",
        "params",
        "is_trans",
        "dst_slices",
        "scatter_dsts",
        "scatter_srcs",
        "total_tiles",
        "tile_prefix",
        "mat_d_out",
        "mat_d_in",
        "mat_grid_c",
        "mat_dst_off",
        "host_grad_ptrs",
        "dev_grad_ptrs",
        "host_modes",
        "dev_modes",
        "cached_sig",
    )

    def __init__(self, idx: int, layer_lo: int, layer_hi: int):
        self.idx = idx
        self.layer_lo = layer_lo
        self.layer_hi = layer_hi
        self.cached_sig = None


class ReverseLayerBucketedRS:
    """Overlaps trunk FP32 `reduce_scatter_tensor` with final-microbatch `tot_m.backward()` in reverse layer order."""

    BLOCK = 32

    def __init__(self, opt, layers_per_bucket: int | None = None, rs_pg=None):
        self._opt_ref = weakref.ref(opt)
        self.dev = opt.dev
        self.rank = int(opt.rank)
        self.world = int(opt.world)
        self.rs_pg = rs_pg
        self.use_cuda_triton = (self.dev.type == "cuda") and _HAS_TRITON

        model = opt.model
        layers = list(model.layers)
        n_layers = len(layers)
        mc = getattr(model, "c", None) or {}
        n_passes = int(mc.get("loop_num_passes", 1))
        loop_start = int(mc.get("loop_start", 0))
        loop_end = int(mc.get("loop_end", n_layers))

        # Map each `orig_i` in `opt.muon_params` to `(layer_idx, expected_hits_per_backward)`
        param_layer: dict[int, tuple[int, int]] = {}
        for li, blk in enumerate(layers):
            msg_param_ids = set()
            if getattr(blk, "is_loop_layer", False) and n_passes > 1:
                for gname in ("q_msg_gate", "k_msg_gate", "v_msg_gate", "mlp_msg_gate"):
                    gm = getattr(blk, gname, None)
                    if gm is not None:
                        for gp in gm.parameters():
                            msg_param_ids.add(id(gp))
            in_loop = (n_passes > 1) and (loop_start <= li < loop_end)
            for _, p in blk.named_parameters():
                if p.ndim == 2:
                    hits = (n_passes - 1) if (id(p) in msg_param_ids) else (n_passes if in_loop else 1)
                    param_layer[id(p)] = (li, max(1, hits))

        env_lpb = os.environ.get("OTINK_RS_LAYERS_PER_BUCKET", "").strip()
        if env_lpb:
            lpb = max(1, int(env_lpb))
        elif layers_per_bucket is not None and int(layers_per_bucket) > 0:
            lpb = int(layers_per_bucket)
        else:
            total_fp32_bytes = sum(p.numel() * 4 for p in opt.muon_params)
            if total_fp32_bytes >= 2_000_000_000:
                lpb = 3  # 1.2B: 3-layer bulk buckets (~603 MB) + L1..L2 (~402 MB) + single-layer L0 tail (~201 MB)
            elif total_fp32_bytes >= 200_000_000:
                lpb = 4  # 300M/520M: 4-layer bulk buckets (~137-227 MB) + single-layer L0 tail (~34-57 MB)
            else:
                lpb = max(1, min(6, (n_layers + 1) // 2))  # 130M: 6-layer bulk (~45 MB) + L1..L5 + single-layer L0 tail
        self.layers_per_bucket = lpb

        tail_l0 = os.environ.get("OTINK_RS_TAIL_L0", "1").strip().lower() not in ("0", "false", "no", "off")
        # Partition layers in reverse backward execution order; keep `L0` in its own tail bucket so its RS
        # overlaps with `SmearGate + embed_norm + LEX.embed` backward instead of waiting for `L1..L_{lpb-1}` first.
        layer_ranges: list[tuple[int, int]] = []
        floor_layer = 1 if (tail_l0 and n_layers > 1) else 0
        hi = n_layers - 1
        while hi >= floor_layer:
            lo = max(floor_layer, hi - lpb + 1)
            layer_ranges.append((lo, hi))
            hi = lo - 1
        if floor_layer == 1 and n_layers >= 1:
            layer_ranges.append((0, 0))
        if not layer_ranges:
            layer_ranges.append((0, 0))

        layer_to_b: dict[int, int] = {}
        for b_idx, (lo, hi) in enumerate(layer_ranges):
            for li in range(lo, hi + 1):
                layer_to_b[li] = b_idx

        n_raw_buckets = len(layer_ranges)
        raw_orig_lists: list[list[int]] = [[] for _ in range(n_raw_buckets)]
        self._param_expected_hits: list[int] = [1] * len(opt.muon_params)
        for oi, p in enumerate(opt.muon_params):
            li, hits = param_layer.get(id(p), (0, 1))
            self._param_expected_hits[oi] = hits
            b_idx = layer_to_b.get(li, n_raw_buckets - 1)
            raw_orig_lists[b_idx].append(oi)

        # First pass: compute exact `b_cols` per non-empty bucket so all `slab_sh` live in one contiguous `all_slab_sh`
        bucket_Build_info = []
        total_b_cols = 0
        for (lo, hi), oi_list in zip(layer_ranges, raw_orig_lists):
            if not oi_list:
                continue
            per_rank_items: list[list[tuple[int, tuple[int, int], int, int, int, int]]] = [
                [] for _ in range(self.world)
            ]
            for oi in oi_list:
                key, pos = opt.param_to_slot[oi]
                d_out, d_in = key
                mat_n = d_out * d_in
                per = opt.g_sh_buf[key].shape[0]
                r_own = (pos // per) if self.world > 1 else 0
                local_k = (pos % per) if self.world > 1 else pos
                per_rank_items[r_own].append((oi, key, local_k, d_out, d_in, mat_n))

            max_used = max(sum(it[5] for it in items) for items in per_rank_items)
            b_cols = max(256, ((max_used + 255) // 256) * 256)
            bucket_Build_info.append((lo, hi, oi_list, per_rank_items, b_cols, total_b_cols))
            total_b_cols += b_cols

        self.all_slab_sh = torch.zeros((max(1, total_b_cols),), dtype=torch.float32, device=self.dev)
        self.buckets: list[_BucketSpec] = []
        self._param_to_bucket: list[int] = [0] * len(opt.muon_params)
        self._bucket_expected_param_completions: list[int] = []
        self._all_scatter_dsts: list[torch.Tensor] = []
        self._all_scatter_srcs: list[torch.Tensor] = []

        blk = self.BLOCK
        for lo, hi, oi_list, per_rank_items, b_cols, sh_off in bucket_Build_info:
            b_idx = len(self.buckets)
            spec = _BucketSpec(b_idx, lo, hi)
            for oi in oi_list:
                self._param_to_bucket[oi] = b_idx
            self._bucket_expected_param_completions.append(len(oi_list))

            spec.b_cols = b_cols
            spec.slab_tot = torch.zeros((self.world, b_cols), dtype=torch.float32, device=self.dev)
            spec.slab_sh = self.all_slab_sh[sh_off : sh_off + b_cols]

            params: list[torch.nn.Parameter] = []
            is_trans: list[bool] = []
            dst_slices: list[torch.Tensor] = []
            scatter_dsts: list[torch.Tensor] = []
            scatter_srcs: list[torch.Tensor] = []

            tile_prefix = [0]
            mat_d_out = []
            mat_d_in = []
            mat_grid_c = []
            mat_modes = []
            mat_dst_off = []

            for r in range(self.world):
                col_off = 0
                for oi, key, local_k, d_out, d_in, mat_n in per_rank_items[r]:
                    p = opt.muon_params[oi]
                    tr_flag = bool(opt.is_transposed[oi])
                    params.append(p)
                    is_trans.append(tr_flag)
                    dst_slices.append(spec.slab_tot[r, col_off : col_off + mat_n].view(d_out, d_in))
                    if r == self.rank:
                        dst_t = opt.g_sh_buf[key][local_k]
                        src_t = spec.slab_sh[col_off : col_off + mat_n].view(d_out, d_in)
                        scatter_dsts.append(dst_t)
                        scatter_srcs.append(src_t)
                        self._all_scatter_dsts.append(dst_t)
                        self._all_scatter_srcs.append(src_t)

                    gr = (d_out + blk - 1) // blk
                    gc = (d_in + blk - 1) // blk
                    tile_prefix.append(tile_prefix[-1] + gr * gc)
                    mat_d_out.append(d_out)
                    mat_d_in.append(d_in)
                    mat_grid_c.append(gc)
                    mat_modes.append(1 if tr_flag else 0)
                    mat_dst_off.append(r * b_cols + col_off)
                    col_off += mat_n

            spec.n_mats = len(params)
            assert spec.n_mats <= 256, f"Bucket {b_idx} has {spec.n_mats} > 256 matrices; lower layers_per_bucket"
            spec.params = params
            spec.is_trans = is_trans
            spec.dst_slices = dst_slices
            spec.scatter_dsts = scatter_dsts
            spec.scatter_srcs = scatter_srcs
            spec.total_tiles = tile_prefix[-1]

            if self.use_cuda_triton:
                spec.tile_prefix = torch.tensor(tile_prefix, dtype=torch.int32, device=self.dev)
                spec.mat_d_out = torch.tensor(mat_d_out, dtype=torch.int32, device=self.dev)
                spec.mat_d_in = torch.tensor(mat_d_in, dtype=torch.int32, device=self.dev)
                spec.mat_grid_c = torch.tensor(mat_grid_c, dtype=torch.int32, device=self.dev)
                spec.mat_dst_off = torch.tensor(mat_dst_off, dtype=torch.int64, device=self.dev)
                spec.host_grad_ptrs = torch.zeros(spec.n_mats, dtype=torch.int64, pin_memory=True)
                spec.dev_grad_ptrs = torch.zeros(spec.n_mats, dtype=torch.int64, device=self.dev)
                spec.host_modes = torch.tensor(mat_modes, dtype=torch.int8, pin_memory=True)
                spec.dev_modes = torch.tensor(mat_modes, dtype=torch.int8, device=self.dev)
            else:
                spec.tile_prefix = None
                spec.mat_d_out = None
                spec.mat_d_in = None
                spec.mat_grid_c = None
                spec.mat_dst_off = None
                spec.host_grad_ptrs = None
                spec.dev_grad_ptrs = None
                spec.host_modes = None
                spec.dev_modes = None

            self.buckets.append(spec)

        self.num_buckets = len(self.buckets)
        self._pack_stream = torch.cuda.Stream(device=self.dev) if self.dev.type == "cuda" else None
        self._active = False
        self._param_rem_hits: list[int] = [0] * len(opt.muon_params)
        self._bucket_rem_params: list[int] = [0] * self.num_buckets
        self._bucket_ready: list[bool] = [False] * self.num_buckets
        self._bucket_launched: list[bool] = [False] * self.num_buckets
        self._bucket_works: list = [None] * self.num_buckets
        self._next_bucket = 0
        self._contig_keepalive: list[torch.Tensor] = []

        self._hook_handles = []
        for oi, p in enumerate(opt.muon_params):
            self._hook_handles.append(p.register_post_accumulate_grad_hook(self._make_hook(oi)))

    def _make_hook(self, oi: int):
        b_idx = self._param_to_bucket[oi]
        mgr_ref = weakref.ref(self)

        def _hook(_param: torch.Tensor):
            mgr = mgr_ref()
            if mgr is None or not mgr._active:
                return
            rem_h = mgr._param_rem_hits[oi] - 1
            mgr._param_rem_hits[oi] = rem_h
            if rem_h > 0:
                return
            rem_p = mgr._bucket_rem_params[b_idx] - 1
            mgr._bucket_rem_params[b_idx] = rem_p
            if rem_p == 0:
                mgr._bucket_ready[b_idx] = True
                mgr._drain_ready_buckets()

        return _hook

    def close(self):
        self.reset_state()
        for h in self._hook_handles:
            h.remove()
        self._hook_handles.clear()

    def reset_state(self):
        self._active = False
        self._next_bucket = 0
        for b in range(self.num_buckets):
            self._bucket_rem_params[b] = 0
            self._bucket_ready[b] = False
            self._bucket_launched[b] = False
            self._bucket_works[b] = None
            self.buckets[b].cached_sig = None
        self._contig_keepalive.clear()

    def begin_backward(self):
        """Arm reverse-layer bucket hooks immediately before the final microbatch's `backward()`."""
        for b in range(self.num_buckets):
            self._bucket_ready[b] = False
            self._bucket_launched[b] = False
            self._bucket_works[b] = None
        self._next_bucket = 0
        self._contig_keepalive.clear()
        if not (dist.is_initialized() and self.world > 1):
            self._active = False
            return
        self._param_rem_hits[:] = self._param_expected_hits
        self._bucket_rem_params[:] = self._bucket_expected_param_completions
        self._active = True

    def warmup_kernels(self):
        """Pre-compile and self-verify the 2D-tiled Triton pack kernel before `clock.init()`."""
        if not self.use_cuda_triton:
            return
        if self.rank == 0:
            verify_bucket_pack_cuda(self.dev)
        seen_n: set[int] = set()
        for spec in self.buckets:
            if spec.n_mats in seen_n:
                continue
            seen_n.add(spec.n_mats)
            spec.dev_grad_ptrs.fill_(int(spec.slab_sh.data_ptr()))
            _bucket_pack_grads_2d_kernel[(spec.total_tiles,)](
                spec.slab_tot,
                spec.dev_grad_ptrs,
                spec.tile_prefix,
                spec.mat_d_out,
                spec.mat_d_in,
                spec.mat_grid_c,
                spec.dev_modes,
                spec.mat_dst_off,
                n_mats=spec.n_mats,
                BLOCK=self.BLOCK,
                num_warps=4,
            )
            spec.dev_grad_ptrs.zero_()
            spec.slab_tot.zero_()
            spec.cached_sig = None
        self.all_slab_sh.zero_()

    def _drain_ready_buckets(self):
        use_dist = dist.is_initialized() and self.world > 1
        is_gloo = use_dist and dist.get_backend() == "gloo"
        while self._next_bucket < self.num_buckets and self._bucket_ready[self._next_bucket]:
            b = self._next_bucket
            self._next_bucket += 1
            self._pack_and_launch_bucket(b, use_dist=use_dist, is_gloo=is_gloo)

    def _pack_and_launch_bucket(self, b: int, use_dist: bool, is_gloo: bool):
        if self._bucket_launched[b]:
            return
        spec = self.buckets[b]
        self._bucket_launched[b] = True

        if self.use_cuda_triton and self._pack_stream is not None:
            cur_stream = torch.cuda.current_stream(self.dev)
            ptrs = []
            modes = []
            for p, orig_tr in zip(spec.params, spec.is_trans):
                g = p.grad
                if g is None:
                    ptrs.append(0)
                    modes.append(1 if orig_tr else 0)
                else:
                    dt = g.dtype
                    is_bf16 = (dt == torch.bfloat16)
                    if dt in (torch.float32, torch.bfloat16) and g.is_contiguous():
                        eff_tr = 1 if orig_tr else 0
                    elif dt in (torch.float32, torch.bfloat16) and g.t().is_contiguous():
                        eff_tr = 0 if orig_tr else 1
                    else:
                        g_c = g.detach().float().contiguous()
                        self._contig_keepalive.append(g_c)
                        g = g_c
                        is_bf16 = False
                        eff_tr = 1 if orig_tr else 0
                    ptrs.append(int(g.data_ptr()))
                    modes.append((2 if is_bf16 else 0) | eff_tr)

            sig = (tuple(ptrs), tuple(modes))
            need_upload = (sig != spec.cached_sig)
            if need_upload:
                spec.host_grad_ptrs.copy_(torch.tensor(ptrs, dtype=torch.int64))
                spec.host_modes.copy_(torch.tensor(modes, dtype=torch.int8))
                spec.cached_sig = sig

            with torch.cuda.stream(self._pack_stream):
                self._pack_stream.wait_stream(cur_stream)
                if need_upload:
                    spec.dev_grad_ptrs.copy_(spec.host_grad_ptrs, non_blocking=True)
                    spec.dev_modes.copy_(spec.host_modes, non_blocking=True)
                _bucket_pack_grads_2d_kernel[(spec.total_tiles,)](
                    spec.slab_tot,
                    spec.dev_grad_ptrs,
                    spec.tile_prefix,
                    spec.mat_d_out,
                    spec.mat_d_in,
                    spec.mat_grid_c,
                    spec.dev_modes,
                    spec.mat_dst_off,
                    n_mats=spec.n_mats,
                    BLOCK=self.BLOCK,
                    num_warps=4,
                )
                if use_dist and not is_gloo:
                    self._bucket_works[b] = dist.reduce_scatter_tensor(
                        spec.slab_sh, spec.slab_tot, op=dist.ReduceOp.AVG, group=self.rs_pg, async_op=True
                    )
                elif is_gloo:
                    self._bucket_works[b] = dist.all_reduce(
                        spec.slab_tot, op=dist.ReduceOp.AVG, group=self.rs_pg, async_op=True
                    )
                else:
                    spec.slab_sh.copy_(spec.slab_tot[0])
        else:
            dsts = []
            srcs = []
            for dst_v, p, tr_flag in zip(spec.dst_slices, spec.params, spec.is_trans):
                g = p.grad
                if g is None:
                    dst_v.zero_()
                else:
                    gf = g.float() if g.dtype != torch.float32 else g
                    dsts.append(dst_v)
                    srcs.append(gf.t() if tr_flag else gf)
            if dsts:
                torch._foreach_copy_(dsts, srcs)
            if use_dist and not is_gloo:
                self._bucket_works[b] = dist.reduce_scatter_tensor(
                    spec.slab_sh, spec.slab_tot, op=dist.ReduceOp.AVG, group=self.rs_pg, async_op=True
                )
            elif is_gloo:
                self._bucket_works[b] = dist.all_reduce(
                    spec.slab_tot, op=dist.ReduceOp.AVG, group=self.rs_pg, async_op=True
                )
            else:
                spec.slab_sh.copy_(spec.slab_tot[0])

    def finish_and_scatter_to_g_sh(self, use_dist: bool, is_gloo: bool) -> torch.Tensor:
        """Ensure any remaining buckets are launched, wait for completion, scatter to `opt.g_sh_buf` in 1 launch,
        and return exact IEEE-754 FP32 `sq_muon` in 1 reduction over `all_slab_sh`.
        """
        self._active = False
        while self._next_bucket < self.num_buckets:
            b = self._next_bucket
            self._next_bucket += 1
            self._pack_and_launch_bucket(b, use_dist=use_dist, is_gloo=is_gloo)

        if self._pack_stream is not None:
            torch.cuda.current_stream(self.dev).wait_stream(self._pack_stream)

        for b, spec in enumerate(self.buckets):
            wk = self._bucket_works[b]
            if wk is not None:
                wk.wait()
                self._bucket_works[b] = None
            if is_gloo and self.world > 1:
                spec.slab_sh.copy_(spec.slab_tot[self.rank])

        if self._all_scatter_dsts:
            torch._foreach_copy_(self._all_scatter_dsts, self._all_scatter_srcs)
        sq_muon = self.all_slab_sh.square().sum()

        self._contig_keepalive.clear()
        self._next_bucket = 0
        for b in range(self.num_buckets):
            self._bucket_ready[b] = False
            self._bucket_launched[b] = False
            self._bucket_works[b] = None
        return sq_muon


def verify_bucket_pack_cuda(device: torch.device):
    """Exact bit-for-bit FP32 self-check of `_bucket_pack_grads_2d_kernel` across FP32, BF16, col-major, transposed,
    non-32-divisible, and null-grad matrices.
    """
    is_cpu_interpret = (device.type == "cpu" and os.environ.get("TRITON_INTERPRET", "0") == "1")
    if (device.type != "cuda" and not is_cpu_interpret) or not _HAS_TRITON:
        return
    blk = ReverseLayerBucketedRS.BLOCK
    # `(d_out, d_in), mode (bit0=is_tr, bit1=is_bf16), has_g`
    specs = (
        [
            ((32, 64), 0, True),
            ((19, 37), 1, True),
            ((16, 32), 0, False),
            ((32, 64), 2, True),
            ((33, 35), 3, True),
        ]
        if is_cpu_interpret
        else [
            ((64, 128), 0, True),     # FP32 row-major `(64, 128)`
            ((37, 99), 1, True),      # FP32 transposed `(99, 37)` -> canonical `(37, 99)`
            ((16, 512), 0, False),    # `g is None` -> must zero-fill
            ((128, 576), 2, True),    # BF16 row-major `(128, 576)` -> exact FP32 cast
            ((65, 131), 3, True),     # BF16 transposed `(131, 65)` -> exact FP32 transpose+cast
        ]
    )
    b_cols = 8192 if is_cpu_interpret else 262144
    slab = torch.full((2, b_cols), -7.0, dtype=torch.float32, device=device)
    ref = slab.clone()
    gen = torch.Generator(device=device).manual_seed(20261204)

    grads = []
    ptrs = []
    modes = []
    tile_prefix = [0]
    mat_d_out, mat_d_in, mat_grid_c, mat_dst_off = [], [], [], []
    col = 0
    for idx_m, ((d_out, d_in), mode_val, has_g) in enumerate(specs):
        r_row = idx_m % 2
        off = r_row * b_cols + col
        mat_n = d_out * d_in
        is_tr = (mode_val & 1) != 0
        is_bf16 = (mode_val & 2) != 0
        dt = torch.bfloat16 if is_bf16 else torch.float32
        if has_g:
            g_shape = (d_in, d_out) if is_tr else (d_out, d_in)
            g = torch.randn(g_shape, generator=gen, dtype=torch.float32, device=device).to(dt)
            grads.append(g)
            ptrs.append(int(g.data_ptr()))
            gf = g.float()
            ref.view(-1)[off : off + mat_n].copy_((gf.t() if is_tr else gf).reshape(-1))
        else:
            ptrs.append(0)
            ref.view(-1)[off : off + mat_n].zero_()
        modes.append(mode_val)
        gr = (d_out + blk - 1) // blk
        gc = (d_in + blk - 1) // blk
        tile_prefix.append(tile_prefix[-1] + gr * gc)
        mat_d_out.append(d_out)
        mat_d_in.append(d_in)
        mat_grid_c.append(gc)
        mat_dst_off.append(off)
        col += mat_n

    _bucket_pack_grads_2d_kernel[(tile_prefix[-1],)](
        slab,
        torch.tensor(ptrs, dtype=torch.int64, device=device),
        torch.tensor(tile_prefix, dtype=torch.int32, device=device),
        torch.tensor(mat_d_out, dtype=torch.int32, device=device),
        torch.tensor(mat_d_in, dtype=torch.int32, device=device),
        torch.tensor(mat_grid_c, dtype=torch.int32, device=device),
        torch.tensor(modes, dtype=torch.int8, device=device),
        torch.tensor(mat_dst_off, dtype=torch.int64, device=device),
        n_mats=len(specs),
        BLOCK=blk,
        num_warps=4,
    )
    max_err = float((slab - ref).abs().max().item())
    assert max_err == 0.0, f"verify_bucket_pack_cuda failed: max_err={max_err}"
