"""Area A9 Part B (`sr-27`): Largest-First & Forward-Prefetched Layer-Bucketed `AllGather`
+ SM90 2D-Tiled Multi-Matrix Coalesced Parameter Unpack & Zero-Alloc `DualSurface` Head Fold.

Eliminates exposed `all_gather_into_tensor`, `LEX.fold_surface_rows_`, and the `136..362` serial
mixed-dtype/transposed `torch._foreach_copy_` launches at the tail of `ShardedInklingMuonH.step()`
with **0.0 ULP exact math**, **zero `torch.inference_mode()` overhead**, and **100% unchanged
`P_sh` ownership and `rank_state_dict()` / `load_rank_state_dict()` checkpoint compatibility**.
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
except Exception:  # pragma: no cover
    triton = None
    tl = None
    _HAS_TRITON = False

import lexical as LEX

BLOCK_UNPACK_M = 32
BLOCK_UNPACK_N = 64


if _HAS_TRITON:
    @triton.jit
    def _bucket_unpack_params_kernel(
        SRC_PTRS,
        DST_PTRS,
        CUM_TILES,
        MAT_META,
        N_MATS: tl.constexpr,
        LOG2_STEPS: tl.constexpr,
        SRC_BF16: tl.constexpr,
        ALL_DST_FP32: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """2D-tiled `(BLOCK_M, BLOCK_N)` multi-matrix unpack (`w_act_tot -> p.data`) with in-CTA `tl.trans`."""
        pid = tl.program_id(0)

        # Unrolled binary search over `CUM_TILES[0..N_MATS-1]` in L1 cache (`<= 8` steps).
        lo = 0
        for s in tl.static_range(LOG2_STEPS - 1, -1, -1):
            cand = lo + (1 << s)
            if cand < N_MATS:
                c_val = tl.load(CUM_TILES + cand)
                lo = tl.where(c_val <= pid, cand, lo)

        m = lo
        t_base = tl.load(CUM_TILES + m)
        t_loc = pid - t_base

        meta_off = m * 5
        d_out = tl.load(MAT_META + meta_off + 0)
        d_in = tl.load(MAT_META + meta_off + 1)
        n_tiles_c = tl.load(MAT_META + meta_off + 2)
        is_trans = tl.load(MAT_META + meta_off + 3)

        tr = t_loc // n_tiles_c
        tc = t_loc % n_tiles_c
        offs_r = tr * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_c = tc * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = (offs_r[:, None] < d_out) & (offs_c[None, :] < d_in)

        src_u64 = tl.load(SRC_PTRS + m)
        dst_u64 = tl.load(DST_PTRS + m)
        src_ptr = src_u64.to(tl.pointer_type(tl.bfloat16 if SRC_BF16 else tl.float32))
        src_idx = offs_r[:, None].to(tl.int64) * d_in.to(tl.int64) + offs_c[None, :].to(tl.int64)
        tile = tl.load(src_ptr + src_idx, mask=mask, other=0.0)

        if ALL_DST_FP32:
            dst_ptr_f32 = dst_u64.to(tl.pointer_type(tl.float32))
            val_f32 = tile.to(tl.float32)
            if is_trans == 0:
                tl.store(dst_ptr_f32 + src_idx, val_f32, mask=mask)
            else:
                val_T = tl.trans(val_f32)
                mask_T = (offs_c[:, None] < d_in) & (offs_r[None, :] < d_out)
                dst_idx_T = offs_c[:, None].to(tl.int64) * d_out.to(tl.int64) + offs_r[None, :].to(tl.int64)
                tl.store(dst_ptr_f32 + dst_idx_T, val_T, mask=mask_T)
        else:
            dst_is_bf16 = tl.load(MAT_META + meta_off + 4)
            if dst_is_bf16 != 0:
                dst_ptr_bf16 = dst_u64.to(tl.pointer_type(tl.bfloat16))
                val_bf16 = tile.to(tl.bfloat16)
                if is_trans == 0:
                    tl.store(dst_ptr_bf16 + src_idx, val_bf16, mask=mask)
                else:
                    val_T = tl.trans(val_bf16)
                    mask_T = (offs_c[:, None] < d_in) & (offs_r[None, :] < d_out)
                    dst_idx_T = offs_c[:, None].to(tl.int64) * d_out.to(tl.int64) + offs_r[None, :].to(tl.int64)
                    tl.store(dst_ptr_bf16 + dst_idx_T, val_T, mask=mask_T)
            else:
                dst_ptr_f32 = dst_u64.to(tl.pointer_type(tl.float32))
                val_f32 = tile.to(tl.float32)
                if is_trans == 0:
                    tl.store(dst_ptr_f32 + src_idx, val_f32, mask=mask)
                else:
                    val_T = tl.trans(val_f32)
                    mask_T = (offs_c[:, None] < d_in) & (offs_r[None, :] < d_out)
                    dst_idx_T = offs_c[:, None].to(tl.int64) * d_out.to(tl.int64) + offs_r[None, :].to(tl.int64)
                    tl.store(dst_ptr_f32 + dst_idx_T, val_T, mask=mask_T)

    @triton.jit
    def _fold_head_surface_kernel(
        W_PTR,
        ROWS_PTR,
        D_STRIDE: tl.constexpr,
        S1: tl.constexpr,
        S2: tl.constexpr,
        S3: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Zero-alloc disjoint-owner `DualSurface` right-half fold (`W[:, D//2:]`) in-place."""
        row = tl.program_id(0)
        row_64 = row.to(tl.int64)
        r_base = row_64 * 3
        r0 = tl.load(ROWS_PTR + r_base + 0)
        r1 = tl.load(ROWS_PTR + r_base + 1)
        r2 = tl.load(ROWS_PTR + r_base + 2)

        w0: tl.constexpr = S2 - S1
        w1: tl.constexpr = S3 - S2
        w2: tl.constexpr = D_STRIDE - S3

        if r0 != row:
            r0_64 = r0.to(tl.int64)
            for c0 in tl.static_range(0, w0, BLOCK_D):
                offs = c0 + tl.arange(0, BLOCK_D)
                m = offs < w0
                col_64 = (S1 + offs).to(tl.int64)
                val = tl.load(W_PTR + r0_64 * D_STRIDE + col_64, mask=m)
                tl.store(W_PTR + row_64 * D_STRIDE + col_64, val, mask=m)

        if r1 != row:
            r1_64 = r1.to(tl.int64)
            for c0 in tl.static_range(0, w1, BLOCK_D):
                offs = c0 + tl.arange(0, BLOCK_D)
                m = offs < w1
                col_64 = (S2 + offs).to(tl.int64)
                val = tl.load(W_PTR + r1_64 * D_STRIDE + col_64, mask=m)
                tl.store(W_PTR + row_64 * D_STRIDE + col_64, val, mask=m)

        if r2 != row:
            r2_64 = r2.to(tl.int64)
            for c0 in tl.static_range(0, w2, BLOCK_D):
                offs = c0 + tl.arange(0, BLOCK_D)
                m = offs < w2
                col_64 = (S3 + offs).to(tl.int64)
                val = tl.load(W_PTR + r2_64 * D_STRIDE + col_64, mask=m)
                tl.store(W_PTR + row_64 * D_STRIDE + col_64, val, mask=m)


class _UnpackBucketPlan:
    """Precomputed GPU metadata for 1-launch Triton unpacking of a contiguous forward-layer range."""

    def __init__(self, opt, oi_list: list[int]):
        self.oi_list = list(oi_list)
        self.n_mats = len(self.oi_list)
        self.dev = opt.dev
        self.src_bf16 = (opt.act_dtype == torch.bfloat16)
        self.total_tiles = 0
        self.all_dst_fp32 = True
        self.log2_steps = max(1, (self.n_mats - 1).bit_length()) if self.n_mats > 0 else 1
        self.src_ptrs = None
        self.dst_ptrs = None
        self.cum_tiles = None
        self.mat_meta = None
        self._fallback_dsts = []
        self._fallback_srcs = []
        if self.n_mats > 0:
            self.refresh(opt)

    def refresh(self, opt):
        if self.n_mats == 0:
            return
        src_p = []
        dst_p = []
        cum = [0]
        meta = []
        fb_dsts = []
        fb_srcs = []
        all_fp32 = True

        for oi in self.oi_list:
            key, pos = opt.param_to_slot[oi]
            d_out, d_in = key
            src_t = opt.w_act_tot[key][pos]
            dst_t = opt.muon_params[oi].data
            assert src_t.is_contiguous() and dst_t.is_contiguous()
            is_tr = 1 if opt.is_transposed[oi] else 0
            is_bf16 = 1 if (dst_t.dtype == torch.bfloat16) else 0
            if is_bf16 != 0:
                all_fp32 = False
            else:
                assert dst_t.dtype == torch.float32, f"Unsupported param dtype: {dst_t.dtype}"

            nt_r = (d_out + BLOCK_UNPACK_M - 1) // BLOCK_UNPACK_M
            nt_c = (d_in + BLOCK_UNPACK_N - 1) // BLOCK_UNPACK_N
            cum.append(cum[-1] + nt_r * nt_c)
            src_p.append(int(src_t.data_ptr()))
            dst_p.append(int(dst_t.data_ptr()))
            meta.append((d_out, d_in, nt_c, is_tr, is_bf16))

            fb_dsts.append(dst_t)
            fb_srcs.append(src_t.t() if is_tr else src_t)

        self.total_tiles = cum[-1]
        self.all_dst_fp32 = all_fp32
        self._fallback_dsts = fb_dsts
        self._fallback_srcs = fb_srcs
        self.src_ptrs = torch.tensor(src_p, dtype=torch.int64, device=self.dev)
        self.dst_ptrs = torch.tensor(dst_p, dtype=torch.int64, device=self.dev)
        self.cum_tiles = torch.tensor(cum, dtype=torch.int32, device=self.dev)
        self.mat_meta = torch.tensor(meta, dtype=torch.int32, device=self.dev).contiguous()

    def launch(self, use_triton: bool):
        if self.n_mats == 0:
            return
        if use_triton and _HAS_TRITON:
            _bucket_unpack_params_kernel[(self.total_tiles,)](
                self.src_ptrs,
                self.dst_ptrs,
                self.cum_tiles,
                self.mat_meta,
                N_MATS=self.n_mats,
                LOG2_STEPS=self.log2_steps,
                SRC_BF16=self.src_bf16,
                ALL_DST_FP32=self.all_dst_fp32,
                BLOCK_M=BLOCK_UNPACK_M,
                BLOCK_N=BLOCK_UNPACK_N,
                num_warps=4,
            )
        else:
            torch._foreach_copy_(self._fallback_dsts, self._fallback_srcs)


def _ensure_inkling_ckpt_hooked():
    """Idempotently hook `inkling_ckpt.split_block` so `1.2B` (`ckpt=split`) fires block-entry callbacks."""
    try:
        import inkling_ckpt as _ickpt
    except Exception:
        return
    if getattr(_ickpt, "_sr27_split_hooked", False):
        return
    orig_split = _ickpt.split_block

    def _hooked_split_block(M, blk, hidden_states, normed_blocks, messages, meta):
        cb = getattr(blk, "_sr27_ag_cb", None)
        if cb is not None:
            cb()
        return orig_split(M, blk, hidden_states, normed_blocks, messages, meta)

    _ickpt.split_block = _hooked_split_block
    _ickpt._sr27_split_hooked = True


class SR27AsyncAllGatherEngine:
    """Manages largest-first `PolarExpress -> AllGather` overlap + forward-prefetched Triton unpack & head fold."""

    def __init__(self, opt, ag_pg=None, enable_async_overlap: bool | None = None):
        self._opt_ref = weakref.ref(opt)
        self.dev = opt.dev
        self.ag_pg = ag_pg
        self.use_cuda = (self.dev.type == "cuda")
        if enable_async_overlap is None:
            self.enable_async_overlap = (os.environ.get("SR27_DISABLE_AG_OVERLAP", "0") != "1")
        else:
            self.enable_async_overlap = bool(enable_async_overlap)
        self._cpu_triton_interpret = (os.environ.get("TRITON_INTERPRET", "0") == "1")

        # Largest-group-first execution order for Step 7: `(D, I)` (`71-73%` of Muon bytes) launches FIRST
        # while `self.groups`, `self.P_sh`, and `rank_state_dict()` stay 100% in canonical order!
        self.ag_group_order = sorted(
            opt.groups.keys(),
            key=lambda k: len(opt.padded_idx[k]) * k[0] * k[1],
            reverse=True,
        )

        # Partition `opt.muon_params` into 2 completion-ordered unpack buckets matching `ag_group_order`:
        #   Bucket 0 (`self.bucket0`): largest Muon group (`(D, I)` `gate/up/down_proj`, `71-73%` of all Muon bytes),
        #     unpacked on `_unpack_stream` IMMEDIATELY as soon as `ag_group_order[0]` finishes `AllGather`, while
        #     `main_stream` is still computing `PolarExpress` on `ag_group_order[1:]`!
        #   Bucket 1 (`self.bucket1`): all remaining smaller Muon groups (`ag_group_order[1:]`, `27-29%` of bytes),
        #     unpacked on `_unpack_stream` concurrently with `_adam_clip_slices` + `opt.adam.step()` + `mtp_opt.step()`.
        model = opt.model
        L = len(model.layers)
        self.num_layers = L
        self.b0_layers = L
        if self.ag_group_order:
            b0_ois = list(opt.groups[self.ag_group_order[0]])
            b1_ois = [oi for k in self.ag_group_order[1:] for oi in opt.groups[k]]
        else:
            b0_ois = []
            b1_ois = []
        assert len(b0_ois) + len(b1_ois) == len(opt.muon_params), (
            f"Group bucket coverage mismatch: {len(b0_ois)} + {len(b1_ois)} != {len(opt.muon_params)}"
        )

        self.bucket0 = _UnpackBucketPlan(opt, b0_ois)
        self.bucket1 = _UnpackBucketPlan(opt, b1_ois)

        # Zero-alloc `DualSurface` head fold metadata
        self._head_rows_i32 = None
        self._head_rows_idempotent = False
        self._refresh_head_surface(opt)

        # Dedicated CUDA unpack stream + lightweight event barriers + NCCL source keepalive
        if self.use_cuda:
            self._unpack_stream = torch.cuda.Stream(device=self.dev)
            self._ev_b0_ready = torch.cuda.Event(enable_timing=False)
            self._ev_b1_ready = torch.cuda.Event(enable_timing=False)
            self._ev_head_ready = torch.cuda.Event(enable_timing=False)
        else:
            self._unpack_stream = None
            self._ev_b0_ready = None
            self._ev_b1_ready = None
            self._ev_head_ready = None

        self._pending_b0 = False
        self._pending_b1 = False
        self._pending_head = False
        self._ag_srcs_keepalive = []
        self._ag_works_keepalive = []

        if self.use_cuda and self.enable_async_overlap:
            self._install_model_hooks(model)

    @property
    def opt(self):
        o = self._opt_ref()
        assert o is not None, "ShardedInklingMuonH was garbage-collected while SR27AsyncAllGatherEngine is active"
        return o

    def _refresh_head_surface(self, opt):
        hsr = opt.head_surface_rows
        if hsr is not None and hsr.numel() > 0:
            V = opt.head_vocab
            D = opt.head.shape[1]
            r = hsr[:V]
            r_in_bounds = bool((r >= 0).all().item() and (r < V).all().item())
            if r_in_bounds and (D % 8 == 0) and D >= 8:
                idem = bool(
                    torch.equal(r[:, 0].index_select(0, r[:, 0]), r[:, 0])
                    and torch.equal(r[:, 1].index_select(0, r[:, 1]), r[:, 1])
                    and torch.equal(r[:, 2].index_select(0, r[:, 2]), r[:, 2])
                )
            else:
                idem = False
            self._head_rows_idempotent = idem
            self._head_rows_i32 = r.to(device=self.dev, dtype=torch.int32).contiguous() if idem else None
        else:
            self._head_rows_idempotent = False
            self._head_rows_i32 = None

    def refresh_metadata(self):
        self.bucket0.refresh(self.opt)
        self.bucket1.refresh(self.opt)
        self._refresh_head_surface(self.opt)

    def _use_triton_kernels(self) -> bool:
        return _HAS_TRITON and (self.use_cuda or self._cpu_triton_interpret)

    def fold_head_surface_inplace(self):
        opt = self.opt
        hsr = opt.head_surface_rows
        if hsr is None or hsr.numel() == 0:
            return
        if self._head_rows_idempotent and self._head_rows_i32 is not None and self._use_triton_kernels():
            V, D = opt.head_act.shape
            s1, s2, s3 = D // 2, (3 * D) // 4, (7 * D) // 8
            block_d = min(128, max(16, triton.next_power_of_2(s2 - s1)))
            _fold_head_surface_kernel[(V,)](
                opt.head_act,
                self._head_rows_i32,
                D_STRIDE=D,
                S1=s1,
                S2=s2,
                S3=s3,
                BLOCK_D=block_d,
                num_warps=4,
            )
        else:
            LEX.fold_surface_rows_(opt.head_act, hsr)

    def unpack_all_sync(self):
        use_triton = self._use_triton_kernels()
        self.bucket0.launch(use_triton)
        self.bucket1.launch(use_triton)

    def warmup(self):
        """Pre-compiles Triton unpack & `DualSurface` fold kernels during untimed setup."""
        if not self._use_triton_kernels():
            return
        self.finish_all()
        self.bucket0.launch(True)
        self.bucket1.launch(True)
        self.fold_head_surface_inplace()

    def _maybe_release_keepalive(self):
        if not (self._pending_b0 or self._pending_b1 or self._pending_head):
            self._ag_srcs_keepalive.clear()
            self._ag_works_keepalive.clear()

    def wait_b0(self):
        if self._pending_b0:
            if self.use_cuda:
                torch.cuda.current_stream(self.dev).wait_event(self._ev_b0_ready)
            self._pending_b0 = False
            self._maybe_release_keepalive()

    def wait_b1(self):
        if self._pending_b1:
            if self.use_cuda:
                torch.cuda.current_stream(self.dev).wait_event(self._ev_b1_ready)
            self._pending_b1 = False
            self._maybe_release_keepalive()

    def wait_head(self):
        if self._pending_head:
            if self.use_cuda:
                torch.cuda.current_stream(self.dev).wait_event(self._ev_head_ready)
            self._pending_head = False
            self._maybe_release_keepalive()

    def has_pending(self) -> bool:
        return self._pending_b0 or self._pending_b1 or self._pending_head

    def finish_all(self):
        if self._pending_b0 or self._pending_b1 or self._pending_head:
            self.wait_head()
            self.wait_b0()
            self.wait_b1()

    def close(self):
        self.finish_all()
        o = self._opt_ref()
        if o is not None:
            model = o.model
            if getattr(model, "_sr27_eng_ref", None) is not None and model._sr27_eng_ref() is self:
                model._sr27_eng_ref = None
            if self.num_layers > 0:
                blk0 = model.layers[0]
                if hasattr(blk0, "_sr27_ag_cb"):
                    blk0._sr27_ag_cb = None

    def _install_model_hooks(self, model):
        _ensure_inkling_ckpt_hooked()
        model._sr27_eng_ref = weakref.ref(self)

        def _get_eng():
            r = getattr(model, "_sr27_eng_ref", None)
            return None if r is None else r()

        def _cb_muon(*_a):
            eng = _get_eng()
            if eng is not None and (eng._pending_b0 or eng._pending_b1):
                eng.wait_b0()
                eng.wait_b1()

        if self.num_layers > 0:
            blk0 = model.layers[0]
            blk0._sr27_ag_cb = _cb_muon
            if not getattr(model, "_sr27_hooks_installed", False):
                blk0.register_forward_pre_hook(_cb_muon)

        if getattr(model, "_sr27_hooks_installed", False):
            return

        orig_hidden = model.hidden

        def _wrapped_hidden(*args, **kwargs):
            out = orig_hidden(*args, **kwargs)
            eng = _get_eng()
            if eng is not None and eng._pending_head:
                eng.wait_head()
            return out

        orig_eval = model.eval

        def _wrapped_eval(*args, **kwargs):
            eng = _get_eng()
            if eng is not None and eng.has_pending():
                eng.finish_all()
            return orig_eval(*args, **kwargs)

        orig_state_dict = model.state_dict

        def _wrapped_state_dict(*args, **kwargs):
            eng = _get_eng()
            if eng is not None and eng.has_pending():
                eng.finish_all()
            return orig_state_dict(*args, **kwargs)

        model.hidden = _wrapped_hidden
        model.eval = _wrapped_eval
        model.state_dict = _wrapped_state_dict
        model._sr27_hooks_installed = True

    def _run_muon_group_step(
        self,
        opt,
        key,
        muon_fn_col,
        muon_fn_row,
        clip_muon: torch.Tensor,
        mom_t: torch.Tensor,
        lr_t: torch.Tensor,
        v_alpha_muon: torch.Tensor,
        bc2_muon: torch.Tensor,
        fball_scale_t: torch.Tensor,
    ) -> torch.Tensor:
        d_out, d_in = key
        fn = muon_fn_col if d_out < d_in else muon_fn_row
        if opt.muon_wd > 0.0:
            return fn(
                opt.P_sh[key], opt.pn_init[key], opt.g_sh_buf[key], opt.buf_sh[key], opt.v_bufs[key],
                clip_muon, mom_t, lr_t, opt.muon_wd, v_alpha_muon, bc2_muon, fball_scale_t, opt.act_dtype,
            ).contiguous()
        return fn(
            opt.P_sh[key], opt.pn_init[key], opt.g_sh_buf[key], opt.buf_sh[key], opt.v_bufs[key],
            clip_muon, mom_t, lr_t, v_alpha_muon, bc2_muon, fball_scale_t, opt.act_dtype,
        ).contiguous()

    def run_post_rs_phase(
        self,
        *,
        use_dist: bool,
        is_gloo: bool,
        muon_fn_col,
        muon_fn_row,
        adamh_sh2_fn,
        adamh_sh2_wd_fn,
        u_head_sh: torch.Tensor,
        head_scalars: torch.Tensor,
        head_sc_work,
        adam_work,
        clip_muon: torch.Tensor,
        mom_t: torch.Tensor,
        lr_t: torch.Tensor,
        v_alpha_muon: torch.Tensor,
        bc2_muon: torch.Tensor,
        fball_scale_t: torch.Tensor,
        adam_lr: float,
        b2_head_eff: float,
        stats: dict,
        aux_ar_work=None,
    ):
        if self.has_pending():
            self.finish_all()

        opt = self.opt
        pg = self.ag_pg
        async_ag = bool(self.use_cuda and self.enable_async_overlap and (not is_gloo))

        if async_ag:
            main_stream = torch.cuda.current_stream(self.dev)
            ag_srcs = []
            ag_works = []

            # Phase 1: Run `lm_head` AdamH Part 2 + launch `head_act_pad` AllGather + arm `DualSurface` head fold FIRST
            # so 100% of `lm_head` AllGather & `fold_head_surface_inplace()` hide under `(D, I)` PolarExpress!
            if head_sc_work is not None:
                head_sc_work.wait()
            if opt.head_wd > 0.0:
                head_bf16_sh = adamh_sh2_wd_fn(
                    opt.head_sh, u_head_sh, head_scalars, lr_t, opt.head_pn_init, opt.head_wd, opt.act_dtype
                ).contiguous()
            else:
                head_bf16_sh = adamh_sh2_fn(opt.head_sh, u_head_sh, head_scalars, lr_t, opt.act_dtype).contiguous()

            head_ag_work = None
            if use_dist:
                ag_srcs.append(head_bf16_sh)
                head_ag_work = dist.all_gather_into_tensor(opt.head_act_pad, head_bf16_sh, group=pg, async_op=True)
                ag_works.append(head_ag_work)
            else:
                opt.head_act_pad[:opt.head_vocab].copy_(head_bf16_sh[:opt.head_vocab])

            with torch.cuda.stream(self._unpack_stream):
                if head_ag_work is not None:
                    head_ag_work.wait()
                else:
                    self._unpack_stream.wait_stream(main_stream)
                self.fold_head_surface_inplace()
                if opt.head_surface_rows is None:
                    opt.head.copy_(opt.head_act[:opt.head_vocab])
                elif opt.world == 1:
                    opt.head.copy_(opt.head_sh[:opt.head_vocab])
                self._ev_head_ready.record(self._unpack_stream)
                self._pending_head = True

            # Phase 2: Largest Muon group `(D, I)` (`71-73%` of bytes) PolarExpress -> AllGather -> immediate Triton unpack
            # on `_unpack_stream` BEFORE smaller groups run PolarExpress on `main_stream`!
            if self.ag_group_order:
                key0 = self.ag_group_order[0]
                newP0_sh = self._run_muon_group_step(
                    opt, key0, muon_fn_col, muon_fn_row,
                    clip_muon, mom_t, lr_t, v_alpha_muon, bc2_muon, fball_scale_t,
                )
                b0_ag_work = None
                if use_dist:
                    ag_srcs.append(newP0_sh)
                    b0_ag_work = dist.all_gather_into_tensor(opt.w_act_tot[key0], newP0_sh, group=pg, async_op=True)
                    ag_works.append(b0_ag_work)
                else:
                    opt.w_act_tot[key0].copy_(newP0_sh)

                with torch.cuda.stream(self._unpack_stream):
                    if b0_ag_work is not None:
                        b0_ag_work.wait()
                    else:
                        self._unpack_stream.wait_stream(main_stream)
                    self.bucket0.launch(True)
                    self._ev_b0_ready.record(self._unpack_stream)
                    self._pending_b0 = True

                # Phase 3: Remaining smaller Muon groups (`27-29%` of bytes) PolarExpress -> AllGather -> Triton unpack
                # armed BEFORE `_adam_clip_slices` + `opt.adam.step()`!
                rest_ag_works = []
                for key in self.ag_group_order[1:]:
                    newP_sh = self._run_muon_group_step(
                        opt, key, muon_fn_col, muon_fn_row,
                        clip_muon, mom_t, lr_t, v_alpha_muon, bc2_muon, fball_scale_t,
                    )
                    if use_dist:
                        ag_srcs.append(newP_sh)
                        wk = dist.all_gather_into_tensor(opt.w_act_tot[key], newP_sh, group=pg, async_op=True)
                        rest_ag_works.append(wk)
                        ag_works.append(wk)
                    else:
                        opt.w_act_tot[key].copy_(newP_sh)

                if self.bucket1.n_mats > 0:
                    with torch.cuda.stream(self._unpack_stream):
                        if rest_ag_works:
                            for wk in rest_ag_works:
                                wk.wait()
                        elif not use_dist:
                            self._unpack_stream.wait_stream(main_stream)
                        self.bucket1.launch(True)
                        self._ev_b1_ready.record(self._unpack_stream)
                        self._pending_b1 = True
                else:
                    self._pending_b1 = False

            # Retain source shards until all `_unpack_stream` events finish (100% safe under AVOID_RECORD_STREAMS=1)
            self._ag_srcs_keepalive = ag_srcs
            self._ag_works_keepalive = ag_works

            # Phase 4: Wait ZeRO-1 Adam AG (or run fallback unsharded Adam) + aux AR concurrently on `main_stream`
            if opt.zero1_adam is not None:
                if aux_ar_work is not None:
                    aux_ar_work.wait()
                opt.zero1_adam.wait_all_gather()
            else:
                if adam_work is not None:
                    adam_work.wait()
                if aux_ar_work is not None:
                    aux_ar_work.wait()
                clip_norms = torch._foreach_norm(opt._adam_clip_slices)
                for sl, n in zip(opt._adam_clip_slices, clip_norms):
                    sl.mul_(torch.clamp(opt.mgn / n.clamp(min=1e-12), max=1.0))
                stats["gnorm_emb"] = clip_norms[0]
                stats["gnorm_adam"] = clip_norms[1]

                for grp in opt.adam.param_groups:
                    grp["lr"] = adam_lr * float(grp.get("lr_scale", 1.0))
                    grp["betas"] = (opt.b1, b2_head_eff)
                opt.adam.step()
            return

        # Synchronous / reference (`OFF`) / Gloo path
        muon_ag_works = []
        ag_srcs = []
        group_iter = self.ag_group_order if self.enable_async_overlap else list(opt.groups.keys())
        for key in group_iter:
            newP_bf16_sh = self._run_muon_group_step(
                opt, key, muon_fn_col, muon_fn_row,
                clip_muon, mom_t, lr_t, v_alpha_muon, bc2_muon, fball_scale_t,
            )
            if use_dist:
                if is_gloo:
                    dist.all_gather(list(opt.w_act_tot[key].chunk(opt.world, dim=0)), newP_bf16_sh, group=pg)
                else:
                    ag_srcs.append(newP_bf16_sh)
                    muon_ag_works.append(
                        dist.all_gather_into_tensor(opt.w_act_tot[key], newP_bf16_sh, group=pg, async_op=True)
                    )
            else:
                opt.w_act_tot[key].copy_(newP_bf16_sh)

        if head_sc_work is not None:
            head_sc_work.wait()
        if opt.head_wd > 0.0:
            head_bf16_sh = adamh_sh2_wd_fn(
                opt.head_sh, u_head_sh, head_scalars, lr_t, opt.head_pn_init, opt.head_wd, opt.act_dtype
            ).contiguous()
        else:
            head_bf16_sh = adamh_sh2_fn(opt.head_sh, u_head_sh, head_scalars, lr_t, opt.act_dtype).contiguous()

        head_ag_work = None
        if use_dist:
            if is_gloo:
                dist.all_gather(list(opt.head_act_pad.chunk(opt.world, dim=0)), head_bf16_sh, group=pg)
            else:
                ag_srcs.append(head_bf16_sh)
                head_ag_work = dist.all_gather_into_tensor(opt.head_act_pad, head_bf16_sh, group=pg, async_op=True)
        else:
            opt.head_act_pad[:opt.head_vocab].copy_(head_bf16_sh[:opt.head_vocab])

        if opt.zero1_adam is not None:
            if aux_ar_work is not None:
                aux_ar_work.wait()
            opt.zero1_adam.wait_all_gather()
        else:
            if adam_work is not None:
                adam_work.wait()
            if aux_ar_work is not None:
                aux_ar_work.wait()
            clip_norms = torch._foreach_norm(opt._adam_clip_slices)
            for sl, n in zip(opt._adam_clip_slices, clip_norms):
                sl.mul_(torch.clamp(opt.mgn / n.clamp(min=1e-12), max=1.0))
            stats["gnorm_emb"] = clip_norms[0]
            stats["gnorm_adam"] = clip_norms[1]

            for grp in opt.adam.param_groups:
                grp["lr"] = adam_lr * float(grp.get("lr_scale", 1.0))
                grp["betas"] = (opt.b1, b2_head_eff)
            opt.adam.step()

        for wk in muon_ag_works:
            wk.wait()
        if head_ag_work is not None:
            head_ag_work.wait()
        if self.enable_async_overlap:
            self.fold_head_surface_inplace()
            self.unpack_all_sync()
        else:
            if opt.head_surface_rows is not None:
                LEX.fold_surface_rows_(opt.head_act, opt.head_surface_rows)
            if opt._param_copy_dsts:
                torch._foreach_copy_(opt._param_copy_dsts, opt._param_copy_srcs)
        if opt.head_surface_rows is None:
            opt.head.copy_(opt.head_act[:opt.head_vocab])
        elif opt.world == 1:
            opt.head.copy_(opt.head_sh[:opt.head_vocab])


@torch.no_grad()
def verify_sr27_cuda(device: torch.device):
    """Fast SM90 hardware bit-exactness check for `_bucket_unpack_params_kernel` and `_fold_head_surface_kernel`."""
    if not (_HAS_TRITON and device.type == "cuda"):
        return
    g = torch.Generator(device=device).manual_seed(27001)
    for dt in (torch.float32, torch.bfloat16):
        s0 = torch.randn((96, 160), device=device, dtype=torch.float32, generator=g).to(dt)
        s1 = torch.randn((64, 160), device=device, dtype=torch.float32, generator=g).to(dt)
        d0 = torch.empty((96, 160), device=device, dtype=dt)
        d1 = torch.empty((160, 64), device=device, dtype=dt)
        plan = _UnpackBucketPlan([(d0, s0, False), (d1, s1, True)], device)
        plan.launch(True)
        assert torch.equal(d0, s0) and torch.equal(d1, s1.t()), f"sr27 unpack mismatch ({dt})"

        V, D = 513, 192
        pieces = [b""] * 4 + [f" tk_{i % 41}_{i // 41}".encode("ascii") for i in range(V - 4)]
        s_rows = LEX.surface_rows(pieces, canonical=None, specials=(0, 1, 2, 3)).to(device)
        w_ref = torch.randn((V, D), device=device, dtype=torch.float32, generator=g).to(dt)
        LEX.zero_non_owner_(w_ref, s_rows)
        w_tri = w_ref.clone()
        LEX.fold_surface_rows_(w_ref, s_rows)
        grid_f = lambda meta: (triton.cdiv(V, meta["BLOCK_V"]), triton.cdiv(D, meta["BLOCK_D"]))
        _fold_head_surface_kernel[grid_f](
            w_tri, s_rows, V, D, w_tri.stride(0), s_rows.stride(0),
            IS_BF16=(dt == torch.bfloat16), BLOCK_V=64, BLOCK_D=128, num_warps=4,
        )
        assert torch.equal(w_tri, w_ref), f"sr27 fold_head_surface mismatch ({dt})"

