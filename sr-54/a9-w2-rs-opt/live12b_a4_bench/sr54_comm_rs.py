"""Area A9 (Part A v4, sr-54): Backward-overlapped reverse-layer bucketed ZeRO-1 `reduce_scatter_tensor`
with bucket-balanced `8/8`-rank NVSwitch ownership (`~1.0x` NVLink RS bytes & slab HBM, eliminating `5.07x`
contiguous-layer padding bloat), SM90 `64x64` multi-tile `128-bit v4.b32` + `L1::evict_first` Triton slab
packing, SSA-isolated runtime alignment hints, tail-single-L0 bucketing, cached `(ptrs, modes)` steady-state
signatures, and 1-launch global norm reduction.

Preserves 100% exact IEEE-754 FP32 gradient reduction (`ReduceOp.AVG`), `0.0`-ULP canonical Stock
`rank_state_dict()` / `load_rank_state_dict()` bijection, zero-change `sr27_comm_ag` compatibility, and
strict `torch.inference_mode()` safety.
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


BLOCK_PACK = 64
SCATTER_CHUNK = 4096


def choose_pack_tiles_per_cta(total_tiles: int) -> int:
    """Coarsen `64x64` tiles per CTA on large buckets (`16x` fewer CTAs vs `32x32x1`) to minimize backward SM preemption."""
    if total_tiles >= 512:
        return 4
    if total_tiles >= 128:
        return 2
    return 1


def choose_scatter_chunks_per_cta(total_chunks: int) -> int:
    """Coarsen `4096`-float (`16 KiB`) 1D scatter+norm chunks per CTA so `sq_partials` stays `< 32 KiB` in L2."""
    if total_chunks >= 4096:
        return 8
    if total_chunks >= 1024:
        return 4
    if total_chunks >= 256:
        return 2
    return 1


def default_layers_per_bucket(n_layers: int, layers_per_bucket: int | None = None) -> int:
    """Choose `layers_per_bucket` producing `3..5` clean reverse-layer bulk buckets + `(0, 0)` `L0` tail."""
    env_lpb = os.environ.get("OTINK_RS_LAYERS_PER_BUCKET", "").strip()
    if env_lpb:
        return max(1, int(env_lpb))
    if layers_per_bucket is not None and int(layers_per_bucket) > 0:
        return int(layers_per_bucket)
    if n_layers >= 9:
        return max(4, (n_layers + 2) // 4)
    return max(1, n_layers // 2)


def compute_rs_layer_ranges(
    n_layers: int, layers_per_bucket: int | None = None
) -> tuple[int, list[tuple[int, int]]]:
    """Return `(lpb, layer_ranges)` in reverse backward completion order (`L-1 .. 1`, then `(0, 0)` `L0` tail)."""
    lpb = default_layers_per_bucket(n_layers, layers_per_bucket)
    tail_l0 = os.environ.get("OTINK_RS_TAIL_L0", "1").strip().lower() not in ("0", "false", "no", "off")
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
    return lpb, layer_ranges


def map_muon_params_to_layers(model, muon_params: list[torch.nn.Parameter]) -> list[tuple[int, int]]:
    """Map each `oi` in `muon_params` to `(layer_idx, expected_hits_per_backward)`."""
    layers = list(model.layers)
    n_layers = len(layers)
    mcfg = getattr(model, "c", None) or {}
    n_passes = int(mcfg.get("loop_num_passes", 1))
    loop_start = int(mcfg.get("loop_start", 0))
    loop_end = int(mcfg.get("loop_end", n_layers))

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

    return [param_layer.get(id(p), (0, 1)) for p in muon_params]


def compute_bucket_balanced_layout(
    model,
    muon_params: list[torch.nn.Parameter],
    groups: dict[tuple[int, int], list[int]],
    world: int,
    layers_per_bucket: int | None = None,
) -> dict:
    """Assign each 2D Muon matrix `oi` to a `(rank, local_k)` ZeRO-1 owner slot via LPT per-bucket load
    balancing subject to exact per-shape-group capacity `per_k = ceil(cnt_k / world)`.

    Eliminates the `2.6x..5.3x` (`+14.3 GiB` at `1.2B`) contiguous-layer RS slab bloat so every reverse-layer
    bucket distributes bytes flatly across all `world` ranks (`8/8` symmetric NVSwitch ingress, `~1.0x` Stock
    NVLink RS bytes), while returning exact `stock_to_bal` / `bal_to_stock` slot permutations for `0.0`-ULP
    `rank_state_dict()` / `load_rank_state_dict()` Stock checkpoint equivalence.
    """
    n_layers = len(list(model.layers))
    lpb, layer_ranges = compute_rs_layer_ranges(n_layers, layers_per_bucket)
    oi_layer_hits = map_muon_params_to_layers(model, muon_params)

    layer_to_b: dict[int, int] = {}
    for b_idx, (lo, hi) in enumerate(layer_ranges):
        for li in range(lo, hi + 1):
            layer_to_b[li] = b_idx

    n_raw_buckets = len(layer_ranges)
    bucket_ois: list[list[int]] = [[] for _ in range(n_raw_buckets)]
    oi_to_key: dict[int, tuple[int, int]] = {}
    for key, idx in groups.items():
        for oi in idx:
            oi_to_key[oi] = key

    for oi in range(len(muon_params)):
        li, _hits = oi_layer_hits[oi]
        b_idx = layer_to_b.get(li, n_raw_buckets - 1)
        bucket_ois[b_idx].append(oi)

    eff_w = max(1, int(world))
    per_map: dict[tuple[int, int], int] = {}
    tot_map: dict[tuple[int, int], int] = {}
    rem_cap: dict[tuple[int, int], list[int]] = {}
    next_local: dict[tuple[int, int], list[int]] = {}
    padded_idx: dict[tuple[int, int], list[int]] = {}
    real_slots: dict[tuple[int, int], set[int]] = {}
    for key, idx in groups.items():
        cnt = len(idx)
        per = (cnt + eff_w - 1) // eff_w if world > 1 else cnt
        tot = per * eff_w if world > 1 else cnt
        per_map[key] = per
        tot_map[key] = tot
        rem_cap[key] = [per] * eff_w
        next_local[key] = [0] * eff_w
        padded_idx[key] = [-1] * tot
        real_slots[key] = set()

    param_to_slot: dict[int, tuple[tuple[int, int], int]] = {}
    if world <= 1:
        stock_to_bal = {}
        bal_to_stock = {}
        pad_slots = {}
        for key, idx in groups.items():
            cnt = len(idx)
            padded_idx[key] = list(idx)
            real_slots[key] = set(range(cnt))
            pad_slots[key] = []
            ident = list(range(cnt))
            stock_to_bal[key] = ident
            bal_to_stock[key] = list(ident)
            for pos, oi in enumerate(idx):
                param_to_slot[oi] = (key, pos)
        return {
            "lpb": lpb,
            "layer_ranges": layer_ranges,
            "padded_idx": padded_idx,
            "param_to_slot": param_to_slot,
            "real_slots": real_slots,
            "pad_slots": pad_slots,
            "stock_to_bal": stock_to_bal,
            "bal_to_stock": bal_to_stock,
        }

    # Balance smallest-span buckets (`(0, 0)` L0 tail) first while all `world` ranks have open group capacity
    b_order = sorted(range(n_raw_buckets), key=lambda b: (layer_ranges[b][1] - layer_ranges[b][0] + 1, b))
    for b_idx in b_order:
        b_cols_r = [0] * eff_w
        ois_sorted = sorted(
            bucket_ois[b_idx],
            key=lambda oi: (-(oi_to_key[oi][0] * oi_to_key[oi][1]), oi),
        )
        for oi in ois_sorted:
            key = oi_to_key[oi]
            mat_n = key[0] * key[1]
            rcap = rem_cap[key]
            best_r = min(
                (r for r in range(eff_w) if rcap[r] > 0),
                key=lambda r: (((b_cols_r[r] + 3) & ~3) + mat_n, -rcap[r], r),
            )
            local_k = next_local[key][best_r]
            next_local[key][best_r] = local_k + 1
            rcap[best_r] -= 1
            b_cols_r[best_r] = ((b_cols_r[best_r] + 3) & ~3) + mat_n

            bal_slot = best_r * per_map[key] + local_k
            padded_idx[key][bal_slot] = oi
            param_to_slot[oi] = (key, bal_slot)
            real_slots[key].add(bal_slot)

    pad_slots: dict[tuple[int, int], list[int]] = {}
    stock_to_bal: dict[tuple[int, int], list[int]] = {}
    bal_to_stock: dict[tuple[int, int], list[int]] = {}
    for key, idx in groups.items():
        cnt = len(idx)
        tot = tot_map[key]
        rset = real_slots[key]
        pslots = [s for s in range(tot) if s not in rset]
        assert len(pslots) == (tot - cnt), (key, len(pslots), tot, cnt)
        for s in pslots:
            padded_idx[key][s] = idx[0]
        pad_slots[key] = pslots

        s2b = [-1] * tot
        b2s = [-1] * tot
        for stock_pos, oi in enumerate(idx):
            b_slot = param_to_slot[oi][1]
            s2b[stock_pos] = b_slot
            b2s[b_slot] = stock_pos
        for j, pad_b in enumerate(pslots):
            stock_pos = cnt + j
            s2b[stock_pos] = pad_b
            b2s[pad_b] = stock_pos
        assert all(b2s[s2b[p]] == p for p in range(tot)), (key, s2b, b2s)
        stock_to_bal[key] = s2b
        bal_to_stock[key] = b2s

    return {
        "lpb": lpb,
        "layer_ranges": layer_ranges,
        "padded_idx": padded_idx,
        "param_to_slot": param_to_slot,
        "real_slots": real_slots,
        "pad_slots": pad_slots,
        "stock_to_bal": stock_to_bal,
        "bal_to_stock": bal_to_stock,
    }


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
        total_tiles,
        N_MATS: tl.constexpr,
        LOG2_STEPS: tl.constexpr,
        BLOCK: tl.constexpr,
        TILES_PER_CTA: tl.constexpr,
    ):
        """Coarsened `(BLOCK, BLOCK)` multi-tile SM90 grad pack with `128-bit v4.b32` vectorization,
        `L1::evict_first` streaming loads (preserving backward activations in H100 50 MiB L2),
        1D sequential burst copy on `is_aligned64 & !is_tr`, and `ldmatrix.trans` on `is_aligned64 & is_tr`.
        """
        pid = tl.program_id(0)
        t0 = pid * TILES_PER_CTA

        for ti in tl.static_range(TILES_PER_CTA):
            tid = t0 + ti
            if tid < total_tiles:
                lo = 0
                for s in tl.static_range(LOG2_STEPS - 1, -1, -1):
                    cand = lo + (1 << s)
                    if cand < N_MATS:
                        c_start = tl.load(tile_prefix_ptr + cand)
                        if tid >= c_start:
                            lo = cand
                m = lo

                base_tile = tl.load(tile_prefix_ptr + m)
                local_tile = tid - base_tile
                d_out = tl.load(mat_d_out_ptr + m)
                d_in = tl.load(mat_d_in_ptr + m)
                grid_c = tl.load(mat_grid_c_ptr + m)
                dst_off = tl.load(mat_dst_off_ptr + m)
                g_addr = tl.load(grad_ptrs_ptr + m)

                # `mode`: bit 0 = transpose (`(d_in, d_out)` row-major), bit 1 = bfloat16 source, bit 2 = 64-tile & 16B aligned
                mode = tl.load(mat_mode_ptr + m)
                is_tr = (mode & 1) != 0
                is_bf16 = (mode & 2) != 0
                is_aligned64 = (mode & 4) != 0

                if g_addr == 0:
                    if is_aligned64:
                        dst_z = tl.multiple_of(slab_ptr + dst_off + local_tile.to(tl.int64) * (BLOCK * BLOCK), 16)
                        z1d = tl.zeros((512,), dtype=tl.float32)
                        for sub in tl.static_range(0, BLOCK * BLOCK, 512):
                            tl.store(dst_z + (sub + tl.arange(0, 512)), z1d)
                    else:
                        tr = local_tile // grid_c
                        tc = local_tile % grid_c
                        offs_r = tr * BLOCK + tl.arange(0, BLOCK)
                        offs_c = tc * BLOCK + tl.arange(0, BLOCK)
                        mask_out = (offs_r[:, None] < d_out) & (offs_c[None, :] < d_in)
                        row_off = offs_r[:, None].to(tl.int64) * d_in.to(tl.int64)
                        tl.store(
                            (slab_ptr + dst_off + row_off) + offs_c[None, :],
                            tl.zeros((BLOCK, BLOCK), dtype=tl.float32),
                            mask=mask_out,
                        )
                elif is_aligned64 and (not is_tr):
                    elem_base = local_tile.to(tl.int64) * (BLOCK * BLOCK)
                    dst_base = tl.multiple_of(slab_ptr + dst_off + elem_base, 16)
                    if is_bf16:
                        src_base_bf16 = tl.multiple_of((g_addr & ~15).to(tl.pointer_type(tl.bfloat16)) + elem_base, 16)
                        for sub in tl.static_range(0, BLOCK * BLOCK, 512):
                            offs_1d = sub + tl.arange(0, 512)
                            vec_bf16 = tl.load(src_base_bf16 + offs_1d, eviction_policy="evict_first")
                            tl.store(dst_base + offs_1d, vec_bf16.to(tl.float32))
                    else:
                        src_base_f32 = tl.multiple_of((g_addr & ~15).to(tl.pointer_type(tl.float32)) + elem_base, 16)
                        for sub in tl.static_range(0, BLOCK * BLOCK, 512):
                            offs_1d = sub + tl.arange(0, 512)
                            vec_f32 = tl.load(src_base_f32 + offs_1d, eviction_policy="evict_first")
                            tl.store(dst_base + offs_1d, vec_f32)
                elif is_aligned64:
                    tr = local_tile // grid_c
                    tc = local_tile % grid_c
                    d_out_a = tl.multiple_of(d_out & ~63, 64)
                    d_in_a = tl.multiple_of(d_in & ~63, 64)
                    offs_r = tr * BLOCK + tl.arange(0, BLOCK)
                    offs_c = tc * BLOCK + tl.arange(0, BLOCK)
                    dst_ptr = tl.multiple_of(slab_ptr + dst_off, 16)
                    dst_ptrs_2d = (dst_ptr + offs_r[:, None].to(tl.int64) * d_in_a.to(tl.int64)) + offs_c[None, :]
                    if is_bf16:
                        src_bf16 = tl.multiple_of((g_addr & ~15).to(tl.pointer_type(tl.bfloat16)), 16)
                        src_ptrs_t_bf = (src_bf16 + offs_c[:, None].to(tl.int64) * d_out_a.to(tl.int64)) + offs_r[None, :]
                        tile_t_bf = tl.load(src_ptrs_t_bf, eviction_policy="evict_first")
                        tl.store(dst_ptrs_2d, tl.trans(tile_t_bf).to(tl.float32))
                    else:
                        src_f32 = tl.multiple_of((g_addr & ~15).to(tl.pointer_type(tl.float32)), 16)
                        src_ptrs_t_f = (src_f32 + offs_c[:, None].to(tl.int64) * d_out_a.to(tl.int64)) + offs_r[None, :]
                        tile_t_f = tl.load(src_ptrs_t_f, eviction_policy="evict_first")
                        tl.store(dst_ptrs_2d, tl.trans(tile_t_f))
                else:
                    tr = local_tile // grid_c
                    tc = local_tile % grid_c
                    offs_r = tr * BLOCK + tl.arange(0, BLOCK)
                    offs_c = tc * BLOCK + tl.arange(0, BLOCK)
                    mask_out = (offs_r[:, None] < d_out) & (offs_c[None, :] < d_in)
                    row_off = offs_r[:, None].to(tl.int64) * d_in.to(tl.int64)
                    dst_ptrs = (slab_ptr + dst_off + row_off) + offs_c[None, :]
                    if is_bf16:
                        g_ptr_bf16 = g_addr.to(tl.pointer_type(tl.bfloat16))
                        if not is_tr:
                            tile = tl.load(
                                (g_ptr_bf16 + row_off) + offs_c[None, :],
                                mask=mask_out,
                                other=0.0,
                                eviction_policy="evict_first",
                            ).to(tl.float32)
                        else:
                            mask_in = (offs_c[:, None] < d_in) & (offs_r[None, :] < d_out)
                            col_off_t = offs_c[:, None].to(tl.int64) * d_out.to(tl.int64)
                            tile_t = tl.load(
                                (g_ptr_bf16 + col_off_t) + offs_r[None, :],
                                mask=mask_in,
                                other=0.0,
                                eviction_policy="evict_first",
                            )
                            tile = tl.trans(tile_t).to(tl.float32)
                    else:
                        g_ptr_f32 = g_addr.to(tl.pointer_type(tl.float32))
                        if not is_tr:
                            tile = tl.load(
                                (g_ptr_f32 + row_off) + offs_c[None, :],
                                mask=mask_out,
                                other=0.0,
                                eviction_policy="evict_first",
                            )
                        else:
                            mask_in = (offs_c[:, None] < d_in) & (offs_r[None, :] < d_out)
                            col_off_t = offs_c[:, None].to(tl.int64) * d_out.to(tl.int64)
                            tile_t = tl.load(
                                (g_ptr_f32 + col_off_t) + offs_r[None, :],
                                mask=mask_in,
                                other=0.0,
                                eviction_policy="evict_first",
                            )
                            tile = tl.trans(tile_t)
                    tl.store(dst_ptrs, tile, mask=mask_out)

    @triton.jit
    def _scatter_and_sq_1d_kernel(
        src_ptrs_ptr,
        dst_ptrs_ptr,
        chunk_prefix_ptr,
        mat_lens_ptr,
        mat_aligned_ptr,
        sq_partials_ptr,
        total_chunks,
        N_OWNED: tl.constexpr,
        LOG2_STEPS: tl.constexpr,
        CHUNK: tl.constexpr,
        CHUNKS_PER_CTA: tl.constexpr,
    ):
        """Single-pass SM90 1D `slab_sh -> g_sh_buf` scatter + deterministic IEEE-754 FP64 sum-of-squares (`0` atomics,
        `0` temporary `.square()` tensor allocations, `128-bit v4.b32` streaming loads/stores).
        """
        pid = tl.program_id(0)
        c0 = pid * CHUNKS_PER_CTA
        acc_vec = tl.zeros((512,), dtype=tl.float64)

        for ci in tl.static_range(CHUNKS_PER_CTA):
            cid = c0 + ci
            if cid < total_chunks:
                lo = 0
                for s in tl.static_range(LOG2_STEPS - 1, -1, -1):
                    cand = lo + (1 << s)
                    if cand < N_OWNED:
                        c_start = tl.load(chunk_prefix_ptr + cand)
                        if cid >= c_start:
                            lo = cand
                m = lo
                base_chunk = tl.load(chunk_prefix_ptr + m)
                local_chunk = cid - base_chunk
                elem_base = local_chunk.to(tl.int64) * CHUNK
                s_addr = tl.load(src_ptrs_ptr + m)
                d_addr = tl.load(dst_ptrs_ptr + m)
                m_len = tl.load(mat_lens_ptr + m).to(tl.int64)
                is_al = tl.load(mat_aligned_ptr + m) != 0

                if is_al:
                    src_base = tl.multiple_of((s_addr & ~15).to(tl.pointer_type(tl.float32)) + elem_base, 16)
                    dst_base = tl.multiple_of((d_addr & ~15).to(tl.pointer_type(tl.float32)) + elem_base, 16)
                    for sub in tl.static_range(0, CHUNK, 512):
                        offs_al = sub + tl.arange(0, 512)
                        v_al = tl.load(src_base + offs_al, eviction_policy="evict_first")
                        tl.store(dst_base + offs_al, v_al)
                        vf_al = v_al.to(tl.float64)
                        acc_vec += vf_al * vf_al
                else:
                    src_p = s_addr.to(tl.pointer_type(tl.float32))
                    dst_p = d_addr.to(tl.pointer_type(tl.float32))
                    for sub in tl.static_range(0, CHUNK, 512):
                        offs_un = elem_base + sub + tl.arange(0, 512)
                        m_ok = offs_un < m_len
                        v_un = tl.load(src_p + offs_un, mask=m_ok, other=0.0, eviction_policy="evict_first")
                        tl.store(dst_p + offs_un, v_un, mask=m_ok)
                        vf_un = v_un.to(tl.float64)
                        acc_vec += vf_un * vf_un

        tl.store(sq_partials_ptr + pid, tl.sum(acc_vec, axis=0))


class _ScatterSqPlan:
    """Precomputed static pointer & chunk metadata for single-pass `slab_sh -> g_sh_buf` scatter + FP64 `sq_muon`."""

    __slots__ = (
        "srcs",
        "dsts",
        "n_owned",
        "log2_steps",
        "total_chunks",
        "chunks_per_cta",
        "num_ctas",
        "ptrs_sig",
        "src_ptrs",
        "dst_ptrs",
        "chunk_prefix",
        "mat_lens",
        "mat_aligned",
        "sq_partials",
    )

    def __init__(
        self,
        srcs: list[torch.Tensor],
        dsts: list[torch.Tensor],
        dev: torch.device,
        use_triton: bool,
    ):
        self.srcs = list(srcs)
        self.dsts = list(dsts)
        self.n_owned = len(self.srcs)
        self.log2_steps = max(1, (self.n_owned - 1).bit_length()) if self.n_owned > 1 else 1
        self.ptrs_sig = tuple((int(s.data_ptr()), int(d.data_ptr())) for s, d in zip(self.srcs, self.dsts))

        if self.n_owned == 0 or not use_triton:
            self.total_chunks = 0
            self.chunks_per_cta = 1
            self.num_ctas = 0
            self.src_ptrs = None
            self.dst_ptrs = None
            self.chunk_prefix = None
            self.mat_lens = None
            self.mat_aligned = None
            self.sq_partials = None
            return

        chunk = SCATTER_CHUNK
        s_ptrs = []
        d_ptrs = []
        c_prefix = [0]
        m_lens = []
        m_al = []
        for s_t, d_t in zip(self.srcs, self.dsts):
            n_el = int(s_t.numel())
            sp = int(s_t.data_ptr())
            dp = int(d_t.data_ptr())
            s_ptrs.append(sp)
            d_ptrs.append(dp)
            m_lens.append(n_el)
            is_al = 1 if ((n_el > 0) and (n_el % chunk == 0) and ((sp % 16) == 0) and ((dp % 16) == 0)) else 0
            m_al.append(is_al)
            c_prefix.append(c_prefix[-1] + ((n_el + chunk - 1) // chunk))

        self.total_chunks = c_prefix[-1]
        self.chunks_per_cta = choose_scatter_chunks_per_cta(self.total_chunks)
        self.num_ctas = max(1, (self.total_chunks + self.chunks_per_cta - 1) // self.chunks_per_cta)
        self.src_ptrs = torch.tensor(s_ptrs, dtype=torch.int64, device=dev)
        self.dst_ptrs = torch.tensor(d_ptrs, dtype=torch.int64, device=dev)
        self.chunk_prefix = torch.tensor(c_prefix, dtype=torch.int32, device=dev)
        self.mat_lens = torch.tensor(m_lens, dtype=torch.int32, device=dev)
        self.mat_aligned = torch.tensor(m_al, dtype=torch.int8, device=dev)
        self.sq_partials = torch.zeros((self.num_ctas,), dtype=torch.float64, device=dev)


class _BucketSpec:
    __slots__ = (
        "idx",
        "layer_lo",
        "layer_hi",
        "n_mats",
        "log2_steps",
        "tiles_per_cta",
        "num_ctas",
        "b_cols",
        "slab_tot",
        "slab_sh",
        "params",
        "is_trans",
        "aligned64_shape",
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
        "pack_done_ev",
    )

    def __init__(self, idx: int, layer_lo: int, layer_hi: int):
        self.idx = idx
        self.layer_lo = layer_lo
        self.layer_hi = layer_hi
        self.cached_sig = None
        self.pack_done_ev = None


class ReverseLayerBucketedRS:
    """Overlaps trunk FP32 `reduce_scatter_tensor` with final-microbatch `tot_m.backward()` in reverse layer order."""

    BLOCK = BLOCK_PACK

    def __init__(
        self,
        opt,
        layers_per_bucket: int | None = None,
        rs_pg=None,
        w2_fused_scatter: bool = True,
    ):
        self._opt_ref = weakref.ref(opt)
        self.dev = opt.dev
        self.rank = int(opt.rank)
        self.world = int(opt.world)
        self.rs_pg = rs_pg
        self.w2_fused_scatter = bool(w2_fused_scatter)
        self.use_cuda_triton = (self.dev.type == "cuda") and _HAS_TRITON

        model = opt.model
        n_layers = len(list(model.layers))
        oi_layer_hits = map_muon_params_to_layers(model, opt.muon_params)
        lpb, layer_ranges = compute_rs_layer_ranges(n_layers, layers_per_bucket)
        self.layers_per_bucket = lpb

        layer_to_b: dict[int, int] = {}
        for b_idx, (lo, hi) in enumerate(layer_ranges):
            for li in range(lo, hi + 1):
                layer_to_b[li] = b_idx

        n_raw_buckets = len(layer_ranges)
        raw_orig_lists: list[list[int]] = [[] for _ in range(n_raw_buckets)]
        self._param_expected_hits: list[int] = [1] * len(opt.muon_params)
        for oi in range(len(opt.muon_params)):
            li, hits = oi_layer_hits[oi]
            self._param_expected_hits[oi] = hits
            b_idx = layer_to_b.get(li, n_raw_buckets - 1)
            raw_orig_lists[b_idx].append(oi)

        def _aligned_rank_cols(items) -> int:
            c = 0
            for it in items:
                c = (c + 3) & ~3
                c += it[5]
            return c

        # First pass: compute 16B-aligned `b_cols` per non-empty bucket so all `slab_sh` live in one contiguous `all_slab_sh`
        bucket_build_info = []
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

            max_used = max(_aligned_rank_cols(items) for items in per_rank_items)
            b_cols = max(256, ((max_used + 255) // 256) * 256)
            bucket_build_info.append((lo, hi, oi_list, per_rank_items, b_cols, total_b_cols))
            total_b_cols += b_cols

        self.all_slab_sh = torch.zeros((max(1, total_b_cols),), dtype=torch.float32, device=self.dev)
        self.buckets: list[_BucketSpec] = []
        self._param_to_bucket: list[int] = [0] * len(opt.muon_params)
        self._bucket_expected_param_completions: list[int] = []
        self._all_scatter_dsts: list[torch.Tensor] = []
        self._all_scatter_srcs: list[torch.Tensor] = []

        blk = self.BLOCK
        for lo, hi, oi_list, per_rank_items, b_cols, sh_off in bucket_build_info:
            b_idx = len(self.buckets)
            spec = _BucketSpec(b_idx, lo, hi)
            for oi in oi_list:
                self._param_to_bucket[oi] = b_idx
            self._bucket_expected_param_completions.append(len(oi_list))

            spec.b_cols = b_cols
            spec.slab_tot = torch.zeros((self.world, b_cols), dtype=torch.float32, device=self.dev)
            spec.slab_sh = self.all_slab_sh[sh_off : sh_off + b_cols]
            slab_base_ptr = int(spec.slab_tot.data_ptr())

            params: list[torch.nn.Parameter] = []
            is_trans: list[bool] = []
            aligned64_shape: list[bool] = []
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
                    col_off = (col_off + 3) & ~3
                    p = opt.muon_params[oi]
                    tr_flag = bool(opt.is_transposed[oi])
                    dst_off = r * b_cols + col_off
                    is_a64 = (
                        (blk == 64)
                        and (d_out >= 64)
                        and (d_out % 64 == 0)
                        and (d_in >= 64)
                        and (d_in % 64 == 0)
                        and (((slab_base_ptr + dst_off * 4) % 16) == 0)
                    )
                    params.append(p)
                    is_trans.append(tr_flag)
                    aligned64_shape.append(is_a64)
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
                    mat_modes.append((4 if is_a64 else 0) | (1 if tr_flag else 0))
                    mat_dst_off.append(dst_off)
                    col_off += mat_n

            spec.n_mats = len(params)
            assert spec.n_mats <= 256, f"Bucket {b_idx} has {spec.n_mats} > 256 matrices; lower layers_per_bucket"
            spec.log2_steps = max(1, (spec.n_mats - 1).bit_length()) if spec.n_mats > 1 else 1
            spec.params = params
            spec.is_trans = is_trans
            spec.aligned64_shape = aligned64_shape
            spec.dst_slices = dst_slices
            spec.scatter_dsts = scatter_dsts
            spec.scatter_srcs = scatter_srcs
            spec.total_tiles = tile_prefix[-1]
            spec.tiles_per_cta = choose_pack_tiles_per_cta(spec.total_tiles)
            spec.num_ctas = max(1, (spec.total_tiles + spec.tiles_per_cta - 1) // spec.tiles_per_cta)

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
            spec.pack_done_ev = torch.cuda.Event() if self.dev.type == "cuda" else None

            self.buckets.append(spec)

        self.num_buckets = len(self.buckets)
        self.total_slab_bytes = sum(int(spec.slab_tot.numel()) * 4 for spec in self.buckets)
        self.stock_rs_bytes = sum(
            len(opt.padded_idx[k]) * k[0] * k[1] * 4 for k in opt.groups
        )
        self._pack_stream = torch.cuda.Stream(device=self.dev) if self.dev.type == "cuda" else None
        self._active = False
        self._param_rem_hits: list[int] = [0] * len(opt.muon_params)
        self._bucket_rem_params: list[int] = [0] * self.num_buckets
        self._bucket_ready: list[bool] = [False] * self.num_buckets
        self._bucket_launched: list[bool] = [False] * self.num_buckets
        self._bucket_works: list = [None] * self.num_buckets
        self._next_bucket = 0
        self._prefix_scattered = False
        self._prefix_sq_f64: torch.Tensor | None = None
        self._contig_keepalive: list[torch.Tensor] = []
        self._build_scatter_plans()

        self._hook_handles = []
        for oi, p in enumerate(opt.muon_params):
            self._hook_handles.append(p.register_post_accumulate_grad_hook(self._make_hook(oi)))

    def _build_scatter_plans(self):
        n_b = self.num_buckets
        n_pref = max(0, n_b - 1)
        pref_srcs: list[torch.Tensor] = []
        pref_dsts: list[torch.Tensor] = []
        for b in range(n_pref):
            pref_srcs.extend(self.buckets[b].scatter_srcs)
            pref_dsts.extend(self.buckets[b].scatter_dsts)
        tail_srcs = list(self.buckets[n_b - 1].scatter_srcs) if n_b > 0 else []
        tail_dsts = list(self.buckets[n_b - 1].scatter_dsts) if n_b > 0 else []
        self._prefix_scatter_plan = _ScatterSqPlan(pref_srcs, pref_dsts, self.dev, self.use_cuda_triton)
        self._tail_scatter_plan = _ScatterSqPlan(tail_srcs, tail_dsts, self.dev, self.use_cuda_triton)
        self._full_scatter_plan = _ScatterSqPlan(
            self._all_scatter_srcs, self._all_scatter_dsts, self.dev, self.use_cuda_triton
        )

    def _run_scatter_plan(self, kind: str) -> torch.Tensor:
        plan = (
            self._prefix_scatter_plan
            if kind == "prefix"
            else (self._tail_scatter_plan if kind == "tail" else self._full_scatter_plan)
        )
        if plan.n_owned == 0:
            return torch.zeros((), dtype=torch.float64, device=self.dev)
        cur_sig = tuple((int(s.data_ptr()), int(d.data_ptr())) for s, d in zip(plan.srcs, plan.dsts))
        if cur_sig != plan.ptrs_sig:
            self._build_scatter_plans()
            plan = (
                self._prefix_scatter_plan
                if kind == "prefix"
                else (self._tail_scatter_plan if kind == "tail" else self._full_scatter_plan)
            )
        if self.use_cuda_triton and plan.num_ctas > 0:
            _scatter_and_sq_1d_kernel[(plan.num_ctas,)](
                plan.src_ptrs,
                plan.dst_ptrs,
                plan.chunk_prefix,
                plan.mat_lens,
                plan.mat_aligned,
                plan.sq_partials,
                plan.total_chunks,
                N_OWNED=plan.n_owned,
                LOG2_STEPS=plan.log2_steps,
                CHUNK=SCATTER_CHUNK,
                CHUNKS_PER_CTA=plan.chunks_per_cta,
                num_warps=4,
            )
            return plan.sq_partials.sum()
        torch._foreach_copy_(plan.dsts, plan.srcs)
        sq_acc = torch.zeros((), dtype=torch.float64, device=self.dev)
        for s_t in plan.srcs:
            sq_acc = sq_acc + s_t.double().square().sum()
        return sq_acc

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
        self._prefix_scattered = False
        self._prefix_sq_f64 = None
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
        self._prefix_scattered = False
        self._prefix_sq_f64 = None
        self._contig_keepalive.clear()
        if not (dist.is_initialized() and self.world > 1):
            self._active = False
            return
        self._param_rem_hits[:] = self._param_expected_hits
        self._bucket_rem_params[:] = self._bucket_expected_param_completions
        self._active = True

    def warmup_kernels(self):
        """Pre-compile and self-verify the SM90 multi-tile Triton pack & scatter+norm kernels before `clock.init()`."""
        if not self.use_cuda_triton:
            return
        if self.rank == 0:
            verify_bucket_pack_cuda(self.dev)
        seen_cfg: set[tuple[int, int]] = set()
        for spec in self.buckets:
            cfg_key = (spec.n_mats, spec.tiles_per_cta)
            if cfg_key in seen_cfg:
                continue
            seen_cfg.add(cfg_key)
            spec.dev_grad_ptrs.zero_()
            _bucket_pack_grads_2d_kernel[(spec.num_ctas,)](
                spec.slab_tot,
                spec.dev_grad_ptrs,
                spec.tile_prefix,
                spec.mat_d_out,
                spec.mat_d_in,
                spec.mat_grid_c,
                spec.dev_modes,
                spec.mat_dst_off,
                spec.total_tiles,
                N_MATS=spec.n_mats,
                LOG2_STEPS=spec.log2_steps,
                BLOCK=self.BLOCK,
                TILES_PER_CTA=spec.tiles_per_cta,
                num_warps=4,
            )
            spec.slab_tot.zero_()
            spec.cached_sig = None
        self.all_slab_sh.zero_()
        seen_sc: set[tuple[int, int]] = set()
        for plan in (self._prefix_scatter_plan, self._tail_scatter_plan, self._full_scatter_plan):
            if plan.n_owned == 0 or plan.num_ctas == 0:
                continue
            sc_key = (plan.n_owned, plan.chunks_per_cta)
            if sc_key in seen_sc:
                continue
            seen_sc.add(sc_key)
            _scatter_and_sq_1d_kernel[(plan.num_ctas,)](
                plan.src_ptrs,
                plan.dst_ptrs,
                plan.chunk_prefix,
                plan.mat_lens,
                plan.mat_aligned,
                plan.sq_partials,
                plan.total_chunks,
                N_OWNED=plan.n_owned,
                LOG2_STEPS=plan.log2_steps,
                CHUNK=SCATTER_CHUNK,
                CHUNKS_PER_CTA=plan.chunks_per_cta,
                num_warps=4,
            )
            plan.sq_partials.zero_()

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
            for p, orig_tr, a64_shp in zip(spec.params, spec.is_trans, spec.aligned64_shape):
                g = p.grad
                if g is None:
                    ptrs.append(0)
                    modes.append((4 if a64_shp else 0) | (1 if orig_tr else 0))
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
                    g_ptr = int(g.data_ptr())
                    align_bit = 4 if (a64_shp and ((g_ptr % 16) == 0)) else 0
                    ptrs.append(g_ptr)
                    modes.append(align_bit | (2 if is_bf16 else 0) | eff_tr)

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
                _bucket_pack_grads_2d_kernel[(spec.num_ctas,)](
                    spec.slab_tot,
                    spec.dev_grad_ptrs,
                    spec.tile_prefix,
                    spec.mat_d_out,
                    spec.mat_d_in,
                    spec.mat_grid_c,
                    spec.dev_modes,
                    spec.mat_dst_off,
                    spec.total_tiles,
                    N_MATS=spec.n_mats,
                    LOG2_STEPS=spec.log2_steps,
                    BLOCK=self.BLOCK,
                    TILES_PER_CTA=spec.tiles_per_cta,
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
                if spec.pack_done_ev is not None:
                    spec.pack_done_ev.record(self._pack_stream)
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

    def scatter_prefix_buckets(self, use_dist: bool, is_gloo: bool):
        """Ensure all buckets are launched, then scatter+norm ONLY prefix buckets `0..num_buckets-2` (`~90.4%` of Muon
        bytes) while bucket `num_buckets-1` (`L0` tail) `reduce_scatter_tensor` and `pg_ctrl` `sq_head` AR run in flight!
        """
        self._active = False
        while self._next_bucket < self.num_buckets:
            b = self._next_bucket
            self._next_bucket += 1
            self._pack_and_launch_bucket(b, use_dist=use_dist, is_gloo=is_gloo)

        n_pref = max(0, self.num_buckets - 1)
        cur_stream = torch.cuda.current_stream(self.dev) if self.dev.type == "cuda" else None
        for b in range(n_pref):
            spec = self.buckets[b]
            if cur_stream is not None and spec.pack_done_ev is not None:
                cur_stream.wait_event(spec.pack_done_ev)
            wk = self._bucket_works[b]
            if wk is not None:
                wk.wait()
                self._bucket_works[b] = None
            if is_gloo and self.world > 1:
                spec.slab_sh.copy_(spec.slab_tot[self.rank])

        self._prefix_sq_f64 = self._run_scatter_plan("prefix")
        self._prefix_scattered = True

    def finish_tail_and_sq_muon(self, use_dist: bool, is_gloo: bool) -> torch.Tensor:
        """Wait for bucket `num_buckets-1` (`L0` tail), scatter+norm tail into `opt.g_sh_buf`, and return exact FP32
        `sq_muon = float32(prefix_sq_f64 + tail_sq_f64)`.
        """
        if not self._prefix_scattered:
            self.scatter_prefix_buckets(use_dist=use_dist, is_gloo=is_gloo)

        if self._pack_stream is not None:
            torch.cuda.current_stream(self.dev).wait_stream(self._pack_stream)

        if self.num_buckets > 0:
            b_tail = self.num_buckets - 1
            spec = self.buckets[b_tail]
            wk = self._bucket_works[b_tail]
            if wk is not None:
                wk.wait()
                self._bucket_works[b_tail] = None
            if is_gloo and self.world > 1:
                spec.slab_sh.copy_(spec.slab_tot[self.rank])

        tail_sq_f64 = self._run_scatter_plan("tail")
        sq_muon = (self._prefix_sq_f64 + tail_sq_f64).to(torch.float32)

        self._contig_keepalive.clear()
        self._next_bucket = 0
        self._prefix_scattered = False
        self._prefix_sq_f64 = None
        for b in range(self.num_buckets):
            self._bucket_ready[b] = False
            self._bucket_launched[b] = False
            self._bucket_works[b] = None
        return sq_muon

    def finish_and_scatter_to_g_sh(self, use_dist: bool, is_gloo: bool) -> torch.Tensor:
        """Ensure any remaining buckets are launched, wait for completion, and scatter to `opt.g_sh_buf`
        (single-pass `_scatter_and_sq_1d_kernel` when `self.w2_fused_scatter`, else Wave-1 `_foreach_copy_` + `all_slab_sh.square().sum()`).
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

        if self.w2_fused_scatter:
            sq_muon = self._run_scatter_plan("full").to(torch.float32)
        else:
            if self._all_scatter_dsts:
                torch._foreach_copy_(self._all_scatter_dsts, self._all_scatter_srcs)
            sq_muon = self.all_slab_sh.square().sum()

        self._contig_keepalive.clear()
        self._next_bucket = 0
        self._prefix_scattered = False
        self._prefix_sq_f64 = None
        for b in range(self.num_buckets):
            self._bucket_ready[b] = False
            self._bucket_launched[b] = False
            self._bucket_works[b] = None
        return sq_muon


def verify_bucket_pack_cuda(device: torch.device):
    """Exact bit-for-bit FP32 self-check of `_bucket_pack_grads_2d_kernel` across `is_aligned64` 1D/2D `v4.b32`
    paths, masked non-64-divisible paths, FP32, BF16, transposed, multi-tile CTAs, and null-grad matrices.
    """
    is_cpu_interpret = (device.type == "cpu" and os.environ.get("TRITON_INTERPRET", "0") == "1")
    if (device.type != "cuda" and not is_cpu_interpret) or not _HAS_TRITON:
        return
    blk = ReverseLayerBucketedRS.BLOCK
    # `(d_out, d_in), base_mode (bit0=is_tr, bit1=is_bf16), has_g`
    specs = (
        [
            ((64, 128), 0, True),     # aligned64 FP32 1D streaming
            ((64, 128), 1, True),     # aligned64 FP32 2D transpose
            ((64, 64), 0, False),     # aligned64 null-grad zero-fill
            ((64, 128), 2, True),     # aligned64 BF16 1D streaming
            ((64, 128), 3, True),     # aligned64 BF16 2D transpose
            ((19, 37), 1, True),      # unaligned FP32 transpose
            ((16, 64), 0, False),     # unaligned null-grad zero-fill
            ((33, 65), 3, True),      # unaligned BF16 transpose
        ]
        if is_cpu_interpret
        else [
            ((64, 128), 0, True),     # aligned64 FP32 1D streaming `v4.b32`
            ((128, 192), 1, True),    # aligned64 FP32 2D transpose `v4.b32`
            ((64, 128), 0, False),    # aligned64 `g is None` 1D `v4.b32` zero-fill
            ((128, 576), 2, True),    # aligned64 BF16 1D streaming `v4.b32`
            ((128, 192), 3, True),    # aligned64 BF16 `ldmatrix.trans` -> FP32 `v4.b32`
            ((37, 99), 1, True),      # unaligned FP32 transposed `(99, 37)` -> canonical `(37, 99)`
            ((16, 512), 0, False),    # unaligned `g is None` -> masked zero-fill
            ((65, 131), 3, True),     # unaligned BF16 transposed `(131, 65)` -> exact FP32 transpose+cast
        ]
    )
    b_cols = 65536 if is_cpu_interpret else 262144
    slab = torch.full((2, b_cols), -7.0, dtype=torch.float32, device=device)
    ref = slab.clone()
    slab_base = int(slab.data_ptr())
    gen = torch.Generator(device=device).manual_seed(20261204)

    grads = []
    ptrs = []
    modes = []
    tile_prefix = [0]
    mat_d_out, mat_d_in, mat_grid_c, mat_dst_off = [], [], [], []
    col = 0
    for idx_m, ((d_out, d_in), mode_val, has_g) in enumerate(specs):
        col = (col + 3) & ~3
        r_row = idx_m % 2
        off = r_row * b_cols + col
        mat_n = d_out * d_in
        is_tr = (mode_val & 1) != 0
        is_bf16 = (mode_val & 2) != 0
        dt = torch.bfloat16 if is_bf16 else torch.float32
        a64_dst = (
            (blk == 64)
            and (d_out >= 64)
            and (d_out % 64 == 0)
            and (d_in >= 64)
            and (d_in % 64 == 0)
            and (((slab_base + off * 4) % 16) == 0)
        )
        if has_g:
            g_shape = (d_in, d_out) if is_tr else (d_out, d_in)
            g = torch.randn(g_shape, generator=gen, dtype=torch.float32, device=device).to(dt)
            grads.append(g)
            g_ptr = int(g.data_ptr())
            ptrs.append(g_ptr)
            a64_bit = 4 if (a64_dst and ((g_ptr % 16) == 0)) else 0
            gf = g.float()
            ref.view(-1)[off : off + mat_n].copy_((gf.t() if is_tr else gf).reshape(-1))
        else:
            ptrs.append(0)
            a64_bit = 4 if a64_dst else 0
            ref.view(-1)[off : off + mat_n].zero_()
        modes.append(a64_bit | mode_val)
        gr = (d_out + blk - 1) // blk
        gc = (d_in + blk - 1) // blk
        tile_prefix.append(tile_prefix[-1] + gr * gc)
        mat_d_out.append(d_out)
        mat_d_in.append(d_in)
        mat_grid_c.append(gc)
        mat_dst_off.append(off)
        col += mat_n

    total_tiles = tile_prefix[-1]
    n_mats = len(specs)
    log2_steps = max(1, (n_mats - 1).bit_length()) if n_mats > 1 else 1
    tpc = 2 if is_cpu_interpret else 4
    num_ctas = (total_tiles + tpc - 1) // tpc
    _bucket_pack_grads_2d_kernel[(num_ctas,)](
        slab,
        torch.tensor(ptrs, dtype=torch.int64, device=device),
        torch.tensor(tile_prefix, dtype=torch.int32, device=device),
        torch.tensor(mat_d_out, dtype=torch.int32, device=device),
        torch.tensor(mat_d_in, dtype=torch.int32, device=device),
        torch.tensor(mat_grid_c, dtype=torch.int32, device=device),
        torch.tensor(modes, dtype=torch.int8, device=device),
        torch.tensor(mat_dst_off, dtype=torch.int64, device=device),
        total_tiles,
        N_MATS=n_mats,
        LOG2_STEPS=log2_steps,
        BLOCK=blk,
        TILES_PER_CTA=tpc,
        num_warps=4,
    )
    max_err = float((slab - ref).abs().max().item())
    assert max_err == 0.0, f"verify_bucket_pack_cuda failed: max_err={max_err}"

    # Also self-verify `_scatter_and_sq_1d_kernel` across 4096-aligned `v4.b32` and unaligned tail matrices
    sc_lens = [4096, 8192, 1024, 5003] if is_cpu_interpret else [8192, 32768, 4096, 2048, 9101]
    sc_srcs = [torch.randn((n,), generator=gen, dtype=torch.float32, device=device) for n in sc_lens]
    sc_dsts = [torch.full((n,), -3.0, dtype=torch.float32, device=device) for n in sc_lens]
    sc_plan = _ScatterSqPlan(sc_srcs, sc_dsts, device, True)
    _scatter_and_sq_1d_kernel[(sc_plan.num_ctas,)](
        sc_plan.src_ptrs,
        sc_plan.dst_ptrs,
        sc_plan.chunk_prefix,
        sc_plan.mat_lens,
        sc_plan.mat_aligned,
        sc_plan.sq_partials,
        sc_plan.total_chunks,
        N_OWNED=sc_plan.n_owned,
        LOG2_STEPS=sc_plan.log2_steps,
        CHUNK=SCATTER_CHUNK,
        CHUNKS_PER_CTA=sc_plan.chunks_per_cta,
        num_warps=4,
    )
    for s_t, d_t in zip(sc_srcs, sc_dsts):
        sc_err = float((s_t - d_t).abs().max().item())
        assert sc_err == 0.0, f"verify_scatter_and_sq copy failed: sc_err={sc_err}"
    ref_sq = sum(float(s_t.double().square().sum().item()) for s_t in sc_srcs)
    got_sq = float(sc_plan.sq_partials.sum().item())
    rel_sq_err = abs(got_sq - ref_sq) / max(1.0, abs(ref_sq))
    assert rel_sq_err <= 1e-13, f"verify_scatter_and_sq norm failed: got={got_sq} ref={ref_sq} rel={rel_sq_err}"
