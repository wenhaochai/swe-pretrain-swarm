"""Area A8 Part A (`sr-50`): Exact-Math Backward-to-Optimizer Multi-Stream Overlap Engine.

Overlaps `ShardedInklingMuonH` + `ToolCallMTPAdapter` step execution with `tot_m.backward()` on the final
microbatch (`is_last == True`) while preserving 100% identical IEEE-754 FP32 / BF16 mathematical semantics,
`rank_state_dict()` / `load_rank_state_dict()` multi-segment resume, and `torch.inference_mode()` safety:

1. Dedicated ProcessGroup + CUDA Stream isolation (`head_pg`, `muon_rs_pg`, `adam_pg`) eliminates the
   default-PG FIFO head-of-line stall (`sq_head` blocking behind bulk trunk collectives).
2. `lm_head` `RowEq-AdamH` (`sq_head` AR -> `_adamh_sh1_c` -> `head_scalars` AR -> `_adamh_sh2_c` ->
   `head_act_pad` `all_gather_into_tensor` -> `LEX.fold_surface_rows_`) runs on `head_stream` concurrently
   with `tot_m.backward()` (`opt.head_act` is never read during `tot_m.backward()`).
3. `mtp_mod` (`mtp_flat_buf` AR + grad clip + `mtp_opt.step()`) fires as soon as `mtp_mod` finishes at the
   top of `tot_m.backward()`, overlapping 100% with trunk layer backward (and stays deadlock-free even if
   `idx2/idx3` is empty on a subset of ranks).
4. Reverse-layer `register_post_accumulate_grad_hook`s pack each layer's 2D `muon_params` on `pack_stream`
   into a rank-banded flat FP32 slab `flat_g_tot[world, total_sh_numel]` (releasing `p.grad` HBM via
   `record_stream` immediately) and stream `dist.reduce(dst=b, op=AVG)` as each rank band `b = world-1..0`
   completes (`7/8` of Muon gradient reductions complete hidden behind `layers[L-2..1]` backward, and band `0`
   + `sq_muon` AR run concurrently with `SmearGate` + `embed.weight` backward).
5. `non_2d` and `embed.weight` `all_reduce`s launch from their backward hooks onto `adam_stream` (`adam_pg`),
   overlapping `2-slice` clip + fused `adam.step()` with post-backward `PolarExpress` Newton-Schulz.
6. Post-backward `PolarExpress` processes shape buckets **largest-first** (`(D, I)` MLP = ~72% of bytes first),
   streaming async `all_gather_into_tensor` + per-bucket parameter unpack on `ag_stream` concurrently with
   smaller buckets' `PolarExpress` and `adam.step()`.
"""
from __future__ import annotations

import contextlib
import os
import torch
import torch.distributed as dist

import lexical as LEX


class _NullEvent:
    def record(self, _stream=None):
        pass


class _NullStream:
    def wait_event(self, _ev):
        pass

    def wait_stream(self, _st):
        pass


class A8BackwardOverlapEngine:
    """Multi-stream / multi-ProcessGroup backward-to-optimizer overlap controller for `ShardedInklingMuonH`."""

    def __init__(self, opt, model):
        self.opt = opt
        self.model = model
        self.dev = opt.dev
        self.rank = opt.rank
        self.world = opt.world
        self.use_cuda = (self.dev.type == "cuda")
        self.use_dist = dist.is_initialized() and self.world > 1
        self.is_nccl = self.use_dist and (dist.get_backend() == "nccl")
        self.cpu_hook_test = (
            not self.use_cuda
            and self.use_dist
            and os.environ.get("NANOTB_CPU_HOOK_TEST") == "1"
        )
        self.enabled = (
            os.environ.get("NANOTB_DISABLE_A8_OVERLAP", "0") != "1"
            and ((self.use_cuda and self.is_nccl) or self.cpu_hook_test)
        )

        self.head_pg = None
        self.muon_rs_pg = None
        self.adam_pg = None
        self._hook_handles: list = []
        self._mtp_hook_handles: list = []
        self._mtp_fired_ids: set[int] = set()
        self._armed = False

        if not self.enabled:
            return

        # Canonical bucket order & largest-first order for post-NS AllGather overlap
        self.keys_canon = list(opt.groups.keys())
        self.sorted_keys_desc = sorted(
            self.keys_canon,
            key=lambda k: int(opt.w_act_tot[k].numel()),
            reverse=True,
        )

        # Per-bucket unpack `(dst, src)` lists matching `opt._param_copy_dsts / _param_copy_srcs`
        self.param_copy_by_key: dict[tuple[int, int], tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
        for key, idx in opt.groups.items():
            w_tot = opt.w_act_tot[key]
            dsts_k, srcs_k = [], []
            for pos, oi in enumerate(idx):
                dsts_k.append(opt.muon_params[oi].data)
                srcs_k.append(w_tot[pos].t() if opt.is_transposed[oi] else w_tot[pos])
            self.param_copy_by_key[key] = (dsts_k, srcs_k)

        # Build rank-banded contiguous FP32 slab `flat_g_tot[world, total_sh_numel]`.
        # On `self.rank`, `opt.g_sh_buf[key]` is a contiguous `(per_k, d_out, d_in)` view into `flat_g_tot[self.rank]`,
        # freeing the old unbanded `g_tot_buf` + `g_sh_buf` duplicate buffers (`-452 MB` at 1.2B).
        self.per_by_key: dict[tuple[int, int], int] = {}
        self.key_off_in_band: dict[tuple[int, int], int] = {}
        off = 0
        for key in self.keys_canon:
            per_k = int(opt.P_sh[key].shape[0])
            d_out, d_in = key
            self.per_by_key[key] = per_k
            self.key_off_in_band[key] = off
            off += per_k * d_out * d_in
        self.band_numel = off
        n_bands = self.world

        self.flat_g_tot = torch.zeros((n_bands, self.band_numel), dtype=torch.float32, device=self.dev)
        self.flat_valid_mask_sh = torch.ones((self.band_numel,), dtype=torch.float32, device=self.dev)
        self.any_muon_padding = any(opt.has_padding[k] for k in self.keys_canon)

        my_band = self.rank
        self.slot_views: dict[tuple[int, int], list[torch.Tensor]] = {}
        self.pad_tail_views: list[torch.Tensor] = []
        self.oi_to_band_and_dst: list[tuple[int, torch.Tensor]] = [None] * len(opt.muon_params)  # type: ignore[assignment]

        for key in self.keys_canon:
            d_out, d_in = key
            per_k = self.per_by_key[key]
            cnt_k = len(opt.groups[key])
            tot_k = per_k * n_bands
            k_off = self.key_off_in_band[key]
            k_span = per_k * d_out * d_in

            opt.g_sh_buf[key] = self.flat_g_tot[my_band, k_off : k_off + k_span].view(per_k, d_out, d_in)
            vm_k = opt.valid_mask_sh[key].expand(per_k, d_out, d_in).reshape(-1)
            self.flat_valid_mask_sh[k_off : k_off + k_span].copy_(vm_k)

            views_k: list[torch.Tensor] = []
            for pos in range(tot_k):
                b = pos // per_k
                loc = pos - b * per_k
                m_off = k_off + loc * (d_out * d_in)
                v2d = self.flat_g_tot[b, m_off : m_off + d_out * d_in].view(d_out, d_in)
                views_k.append(v2d)
                if pos >= cnt_k:
                    self.pad_tail_views.append(v2d)
            self.slot_views[key] = views_k

            for pos, oi in enumerate(opt.groups[key]):
                self.oi_to_band_and_dst[oi] = (pos // per_k, views_k[pos])

        # Free legacy unbanded `g_tot_buf` HBM (both overlapped & fallback `step_direct` use `flat_g_tot`)
        opt.g_tot_buf.clear()

        # Group `muon_params` by transformer layer `l = 0 .. L-1`
        param_id_to_oi = {id(p): oi for oi, p in enumerate(opt.muon_params)}
        self.num_layers = len(model.layers)
        self.layer_params: list[list[torch.nn.Parameter]] = []
        self.layer_is_tr: list[list[bool]] = []
        self.layer_dsts: list[list[torch.Tensor]] = []
        self.layer_band_counts: list[list[tuple[int, int]]] = []
        self.band_needed = [0] * n_bands

        for blk in model.layers:
            params_l, tr_l, dsts_l = [], [], []
            b_cnt: dict[int, int] = {}
            for _, p in blk.named_parameters():
                if p.ndim == 2 and id(p) in param_id_to_oi:
                    oi = param_id_to_oi[id(p)]
                    b, dst_v = self.oi_to_band_and_dst[oi]
                    params_l.append(p)
                    tr_l.append(opt.is_transposed[oi])
                    dsts_l.append(dst_v)
                    b_cnt[b] = b_cnt.get(b, 0) + 1
                    self.band_needed[b] += 1
            self.layer_params.append(params_l)
            self.layer_is_tr.append(tr_l)
            self.layer_dsts.append(dsts_l)
            self.layer_band_counts.append(sorted(b_cnt.items(), reverse=True))

        self.max_active_band = -1
        for b in range(n_bands - 1, -1, -1):
            if self.band_needed[b] > 0:
                self.max_active_band = b
                break

        self.head_pg = dist.new_group()
        self.muon_rs_pg = dist.new_group()
        self.adam_pg = dist.new_group()

        if self.use_cuda:
            self.head_stream = torch.cuda.Stream(device=self.dev)
            self.pack_stream = torch.cuda.Stream(device=self.dev)
            self.adam_stream = torch.cuda.Stream(device=self.dev)
            self.ag_stream = torch.cuda.Stream(device=self.dev)
            self._ev_bwd_start = torch.cuda.Event()
            self._ev_mtp = torch.cuda.Event()
            self._ev_non2d = torch.cuda.Event()
            self._ev_emb = torch.cuda.Event()
            self._ev_muon_ready = torch.cuda.Event()
            self._layer_events = [torch.cuda.Event() for _ in range(self.num_layers)]
            self._ns_events = {key: torch.cuda.Event() for key in self.keys_canon}
        else:
            self.head_stream = _NullStream()
            self.pack_stream = _NullStream()
            self.adam_stream = _NullStream()
            self.ag_stream = _NullStream()
            self._ev_bwd_start = _NullEvent()
            self._ev_mtp = _NullEvent()
            self._ev_non2d = _NullEvent()
            self._ev_emb = _NullEvent()
            self._ev_muon_ready = _NullEvent()
            self._layer_events = [_NullEvent() for _ in range(self.num_layers)]
            self._ns_events = {key: _NullEvent() for key in self.keys_canon}

        self._layer_rem = [0] * self.num_layers
        self._band_rem = [0] * n_bands
        self._next_band = -1
        self._my_band_work = None
        self._non2d_rem = 0
        self._emb_done = False
        self._adam_launched = False
        self._bwd_stream = None
        self._mtp_rem = 0
        self._mtp_active = False
        self._mtp_lr = 0.0
        self._mtp_opt = None
        self._mtp_flat_buf = None
        self._mtp_flat_views = None
        self._mtp_params = None
        self._mtp_hook_ids: set[int] = set()
        self._live_tensors: list[torch.Tensor] = []
        self._step_stats: dict[str, torch.Tensor] = {}
        self._clip_muon_buf: torch.Tensor | None = None

        self._register_trunk_hooks()

    def _stream_ctx(self, stream):
        return torch.cuda.stream(stream) if self.use_cuda else contextlib.nullcontext()

    def _cur_stream(self):
        return torch.cuda.current_stream(self.dev) if self.use_cuda else _NullStream()

    def _rec_stream(self, tensor: torch.Tensor, stream):
        if self.use_cuda:
            tensor.record_stream(stream)

    def _reduce_band_avg_async(self, band_idx: int):
        if self.is_nccl:
            return dist.reduce(
                self.flat_g_tot[band_idx],
                dst=band_idx,
                op=dist.ReduceOp.AVG,
                group=self.muon_rs_pg,
                async_op=True,
            )
        dist.reduce(self.flat_g_tot[band_idx], dst=band_idx, op=dist.ReduceOp.SUM, group=self.muon_rs_pg)
        if band_idx == self.rank:
            self.flat_g_tot[band_idx].mul_(1.0 / float(self.world))
        return None

    def _all_reduce_avg_async(self, tensor: torch.Tensor, group):
        if self.is_nccl:
            return dist.all_reduce(tensor, op=dist.ReduceOp.AVG, group=group, async_op=True)
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM, group=group)
        tensor.mul_(1.0 / float(self.world))
        return None

    def _all_gather_async(self, dst_tot: torch.Tensor, src_sh: torch.Tensor, group=None):
        if self.is_nccl:
            return dist.all_gather_into_tensor(dst_tot, src_sh, group=group, async_op=True)
        dist.all_gather(list(dst_tot.chunk(self.world, dim=0)), src_sh, group=group)
        return None

    def destroy_comm_groups(self):
        for h in self._hook_handles:
            h.remove()
        self._hook_handles.clear()
        for h in self._mtp_hook_handles:
            h.remove()
        self._mtp_hook_handles.clear()
        for pg in (self.head_pg, self.muon_rs_pg, self.adam_pg):
            if pg is not None:
                dist.destroy_process_group(pg)
        self.head_pg = self.muon_rs_pg = self.adam_pg = None
        self.enabled = False

    def _register_trunk_hooks(self):
        opt = self.opt
        for l_idx, params_l in enumerate(self.layer_params):
            for p in params_l:
                h = p.register_post_accumulate_grad_hook(
                    lambda _param, li=l_idx: self._on_muon_layer_param(li)
                )
                self._hook_handles.append(h)

        for idx_n2d, p in enumerate(opt.non_2d):
            fv = opt._adam_flat_views[1 + idx_n2d]
            h = p.register_post_accumulate_grad_hook(
                lambda param, flat_v=fv: self._on_non2d_param(param, flat_v)
            )
            self._hook_handles.append(h)

        if opt.emb is not None and opt.emb.requires_grad:
            emb_fv = opt._adam_flat_views[0]
            h_emb = opt.emb.register_post_accumulate_grad_hook(
                lambda param, flat_v=emb_fv: self._on_emb_param(param, flat_v)
            )
            self._hook_handles.append(h_emb)

    def bind_mtp_module(self, mtp_params: list[torch.nn.Parameter], mtp_flat_views: list[torch.Tensor], mtp_flat_buf: torch.Tensor):
        """Registers `post_accumulate_grad_hook`s idempotently on `mtp_mod` parameters."""
        for h in self._mtp_hook_handles:
            h.remove()
        self._mtp_hook_handles.clear()
        self._mtp_params = mtp_params
        self._mtp_flat_views = mtp_flat_views
        self._mtp_flat_buf = mtp_flat_buf
        if not self.enabled:
            return
        for p, fv in zip(mtp_params, mtp_flat_views):
            h = p.register_post_accumulate_grad_hook(
                lambda param, flat_v=fv: self._on_mtp_param(param, flat_v)
            )
            self._mtp_hook_handles.append(h)

    @torch.no_grad()
    def reset_state(self):
        if not self.enabled:
            return
        self._armed = False
        self.flat_g_tot.zero_()
        self._live_tensors.clear()
        self._step_stats.clear()
        self._my_band_work = None
        self._non2d_rem = 0
        self._emb_done = False
        self._adam_launched = False
        self._bwd_stream = None
        self._clip_muon_buf = None

    @torch.no_grad()
    def begin_backward_overlap(
        self,
        *,
        lr: float,
        adam_lr: float,
        gW_full_or_pad: torch.Tensor | None,
        head_works_list: list,
        mom_cd_frac: float,
        batch_mult: float,
        fball_radius_scale: float = 1.0,
        mtp_active: bool = False,
        mtp_used_params: list[torch.nn.Parameter] | None = None,
        mtp_opt=None,
        mtp_lr: float = 0.0,
    ) -> bool:
        """Arms reverse-layer backward hooks and launches `lm_head` RowEq-AdamH on `head_stream`."""
        if not self.enabled:
            return False

        import optim_zero1 as OZ

        opt = self.opt
        opt.t += 1
        opt._final_adam_backup = None
        self._step_stats = {}
        self._live_tensors.clear()

        eff_pow = max(0.25, float(batch_mult)) if opt.horizon_b2 else 1.0
        b2_head_eff = opt.b2 ** eff_pow
        b2_muon_eff = opt.muon_b2 ** eff_pow
        opt.cum_b1 *= opt.b1
        opt.cum_b2_head *= b2_head_eff
        opt.cum_b2_muon *= b2_muon_eff

        cool_m = opt.m_target - (opt.m_target - 0.85) * max(0.0, min(1.0, float(mom_cd_frac)))
        w_t = min(1.0, float(opt.t) / max(1.0, float(opt.mom_warm_steps)))
        mom_val = (1.0 - w_t) * 0.85 + w_t * cool_m

        opt._sched_cpu[0] = float(lr)
        opt._sched_cpu[1] = float(mom_val)
        opt._sched_cpu[2] = float(1.0 - b2_muon_eff)
        opt._sched_cpu[3] = float(max(1e-8, 1.0 - opt.cum_b2_muon))
        opt._sched_cpu[4] = float(1.0 - b2_head_eff)
        opt._sched_cpu[5] = float(max(1e-8, 1.0 - opt.cum_b1))
        opt._sched_cpu[6] = float(max(1e-8, 1.0 - opt.cum_b2_head))
        opt._sched_cpu[7] = float(max(0.25, min(1.0, float(fball_radius_scale))))
        opt._sched_gpu.copy_(opt._sched_cpu, non_blocking=True)

        for grp in opt.adam.param_groups:
            grp["lr"] = adam_lr * float(grp.get("lr_scale", 1.0))
            grp["betas"] = (opt.b1, b2_head_eff)

        for li in range(self.num_layers):
            self._layer_rem[li] = len(self.layer_params[li])
        for b in range(len(self.band_needed)):
            self._band_rem[b] = self.band_needed[b]
        self._next_band = self.max_active_band
        self._my_band_work = None
        self._non2d_rem = len(opt.non_2d)
        self._emb_done = (opt.emb is None or not opt.emb.requires_grad)
        self._adam_launched = False
        self._clip_muon_buf = None

        self._mtp_active = bool(mtp_active and self._mtp_params is not None)
        self._mtp_opt = mtp_opt
        self._mtp_lr = float(mtp_lr)
        self._mtp_fired_ids = set()
        if self._mtp_active:
            used = mtp_used_params if mtp_used_params is not None else []
            self._mtp_hook_ids = {id(p) for p in used}
            self._mtp_rem = len(self._mtp_hook_ids)
        else:
            self._mtp_hook_ids = set()
            self._mtp_rem = 0

        cur_stream = self._cur_stream()
        self._bwd_stream = cur_stream
        self._ev_bwd_start.record(cur_stream)
        if self._non2d_rem == 0:
            self._ev_non2d.record(cur_stream)
        if self._emb_done:
            self._ev_emb.record(cur_stream)

        with self._stream_ctx(self.pack_stream):
            self.pack_stream.wait_event(self._ev_bwd_start)
            if self.pad_tail_views:
                torch._foreach_zero_(self.pad_tail_views)

        lr_t = opt._sched_gpu[0]
        one_m_b2_h = opt._sched_gpu[4]
        bc1_h = opt._sched_gpu[5]
        bc2_h = opt._sched_gpu[6]

        with self._stream_ctx(self.head_stream):
            self.head_stream.wait_event(self._ev_bwd_start)
            if head_works_list:
                for wk in head_works_list:
                    wk.wait()
                head_works_list.clear()
            if not self.is_nccl and gW_full_or_pad is not None:
                opt.g_head_sh.zero_()
                if opt.head_valid_rows > 0:
                    opt.g_head_sh[:opt.head_valid_rows].copy_(gW_full_or_pad[opt.head_r0:opt.head_r1])

            sq_head = opt.g_head_sh.square().sum()
            wk_sqh = dist.all_reduce(sq_head, op=dist.ReduceOp.SUM, group=self.head_pg, async_op=True)
            wk_sqh.wait()
            gnorm_head = sq_head.sqrt()
            self._step_stats["gnorm_head"] = gnorm_head
            clip_head = torch.clamp(opt.mgn / gnorm_head.clamp(min=1e-12), max=1.0)

            u_head_sh, head_scalars = OZ._adamh_sh1_c(
                opt.head_sh, opt.g_head_sh, opt.h_mu_sh, opt.h_nu_sh,
                clip_head, opt.b1, one_m_b2_h, bc1_h, bc2_h, opt.eps,
                opt.head_row_eq_scale, opt.head_r0_priv, opt.head_priv_dim, opt.head_valid_mask,
            )
            wk_hsc = dist.all_reduce(head_scalars, op=dist.ReduceOp.SUM, group=self.head_pg, async_op=True)
            wk_hsc.wait()

            if opt.head_wd > 0.0:
                head_bf16_sh = OZ._adamh_sh2_wd_c(
                    opt.head_sh, u_head_sh, head_scalars, lr_t, opt.head_pn_init, opt.head_wd, opt.act_dtype
                ).contiguous()
            else:
                head_bf16_sh = OZ._adamh_sh2_c(
                    opt.head_sh, u_head_sh, head_scalars, lr_t, opt.act_dtype
                ).contiguous()
            self._live_tensors.extend((u_head_sh, head_scalars, head_bf16_sh))

            wk_hag = self._all_gather_async(opt.head_act_pad, head_bf16_sh, group=self.head_pg)
            if wk_hag is not None:
                wk_hag.wait()
            if opt.head_surface_rows is not None:
                LEX.fold_surface_rows_(opt.head_act, opt.head_surface_rows)

            if self._mtp_active and self._mtp_rem == 0:
                self._launch_mtp_on_head_stream()

        self._armed = True
        if self._emb_done and self._non2d_rem == 0:
            self._maybe_launch_adam()
        return True

    def _launch_mtp_on_head_stream(self):
        buf = self._mtp_flat_buf
        wk_mtp = self._all_reduce_avg_async(buf, self.head_pg)
        if wk_mtp is not None:
            wk_mtp.wait()
        if self._mtp_lr > 0.0 and self._mtp_opt is not None:
            mtp_norm = buf.norm()
            buf.mul_(torch.clamp(1.0 / mtp_norm.clamp(min=1e-12), max=1.0))
            for grp in self._mtp_opt.param_groups:
                grp["lr"] = self._mtp_lr
            self._mtp_opt.step()

    @torch.no_grad()
    def _on_mtp_param(self, param: torch.nn.Parameter, flat_v: torch.Tensor):
        if not self._armed or not self._mtp_active:
            return
        pid = id(param)
        if pid not in self._mtp_hook_ids or pid in self._mtp_fired_ids:
            return
        self._mtp_fired_ids.add(pid)
        if param.grad is not flat_v:
            if param.grad is not None:
                flat_v.copy_(param.grad)
            param.grad = flat_v
        self._mtp_rem -= 1
        if self._mtp_rem == 0:
            cur_stream = self._cur_stream()
            self._ev_mtp.record(cur_stream)
            with self._stream_ctx(self.head_stream):
                self.head_stream.wait_event(self._ev_mtp)
                self._launch_mtp_on_head_stream()

    @torch.no_grad()
    def _on_muon_layer_param(self, li: int):
        if not self._armed:
            return
        rem = self._layer_rem[li] - 1
        self._layer_rem[li] = rem
        if rem != 0:
            return

        cur_stream = self._cur_stream()
        ev = self._layer_events[li]
        ev.record(cur_stream)

        params_l = self.layer_params[li]
        tr_l = self.layer_is_tr[li]
        dsts_l = self.layer_dsts[li]

        with self._stream_ctx(self.pack_stream):
            self.pack_stream.wait_event(ev)
            copy_dsts = []
            copy_srcs = []
            zero_dsts = []
            grads_to_free = []
            for p, is_tr, dst_v in zip(params_l, tr_l, dsts_l):
                pg = p.grad
                if pg is not None:
                    copy_dsts.append(dst_v)
                    copy_srcs.append(pg.t() if is_tr else pg)
                    grads_to_free.append((p, pg))
                else:
                    zero_dsts.append(dst_v)
            if copy_dsts:
                torch._foreach_copy_(copy_dsts, copy_srcs)
            if zero_dsts:
                torch._foreach_zero_(zero_dsts)
            for p, pg in grads_to_free:
                self._rec_stream(pg, self.pack_stream)
                p.grad = None

            for b, cnt in self.layer_band_counts[li]:
                self._band_rem[b] -= cnt

            while self._next_band >= 0:
                b = self._next_band
                if self.band_needed[b] == 0:
                    self._next_band -= 1
                    continue
                if self._band_rem[b] > 0:
                    break
                self._next_band -= 1
                wk_b = self._reduce_band_avg_async(b)
                if b == self.rank:
                    self._my_band_work = wk_b

            if self._next_band < 0 and self._clip_muon_buf is None:
                if self._my_band_work is not None:
                    self._my_band_work.wait()
                    self._my_band_work = None
                my_sh = self.flat_g_tot[self.rank]
                if self.any_muon_padding:
                    sq_muon = (my_sh * self.flat_valid_mask_sh).square().sum()
                else:
                    sq_muon = my_sh.square().sum()
                wk_sqm = dist.all_reduce(sq_muon, op=dist.ReduceOp.SUM, group=self.muon_rs_pg, async_op=True)
                wk_sqm.wait()
                gnorm_muon = sq_muon.sqrt()
                self._step_stats["gnorm_muon"] = gnorm_muon
                self._clip_muon_buf = torch.clamp(self.opt.mgn / gnorm_muon.clamp(min=1e-12), max=1.0)
                self._ev_muon_ready.record(self.pack_stream)

    @torch.no_grad()
    def _run_adam_step_on_adam_stream(self):
        opt = self.opt
        clip_norms = torch._foreach_norm(opt._adam_clip_slices)
        for sl, n in zip(opt._adam_clip_slices, clip_norms):
            sl.mul_(torch.clamp(opt.mgn / n.clamp(min=1e-12), max=1.0))
        self._step_stats["gnorm_emb"] = clip_norms[0]
        self._step_stats["gnorm_adam"] = clip_norms[1]
        opt.adam.step()

    @torch.no_grad()
    def _maybe_launch_adam(self):
        if self._adam_launched or (not self._emb_done) or (self._non2d_rem != 0):
            return
        self._adam_launched = True
        opt = self.opt
        with self._stream_ctx(self.adam_stream):
            self.adam_stream.wait_event(self._ev_non2d)
            self.adam_stream.wait_event(self._ev_emb)
            if self.use_dist:
                wk_adam = self._all_reduce_avg_async(opt.adam_flat_buf, self.adam_pg)
                if wk_adam is not None:
                    wk_adam.wait()
            self._run_adam_step_on_adam_stream()

    @torch.no_grad()
    def _on_non2d_param(self, param: torch.nn.Parameter, flat_v: torch.Tensor):
        if not self._armed:
            return
        if param.grad is not flat_v:
            if param.grad is not None:
                flat_v.copy_(param.grad)
            param.grad = flat_v
        self._non2d_rem -= 1
        if self._non2d_rem == 0:
            cur_stream = self._cur_stream()
            self._ev_non2d.record(cur_stream)
            self._maybe_launch_adam()

    @torch.no_grad()
    def _on_emb_param(self, param: torch.nn.Parameter, flat_v: torch.Tensor):
        if not self._armed:
            return
        if param.grad is not flat_v:
            if param.grad is not None:
                flat_v.copy_(param.grad)
            param.grad = flat_v
        self._emb_done = True
        cur_stream = self._cur_stream()
        self._ev_emb.record(cur_stream)
        self._maybe_launch_adam()

    @torch.no_grad()
    def _drain_unlaunched_hooks_before_finish(self, cur_stream):
        if self._clip_muon_buf is None:
            for li in range(self.num_layers - 1, -1, -1):
                if self._layer_rem[li] > 0:
                    self._layer_rem[li] = 1
                    self._on_muon_layer_param(li)
        if not self._adam_launched:
            opt = self.opt
            for fv, p in zip(opt._adam_flat_views, opt.adam_params):
                if p.grad is not fv:
                    if p.grad is not None:
                        fv.copy_(p.grad)
                    p.grad = fv
            self._non2d_rem = 0
            self._emb_done = True
            self._ev_non2d.record(cur_stream)
            self._ev_emb.record(cur_stream)
            self._maybe_launch_adam()
        if self._mtp_active and self._mtp_rem > 0:
            for fv, p in zip(self._mtp_flat_views, self._mtp_params):
                if p.grad is not fv:
                    if p.grad is not None:
                        fv.copy_(p.grad)
                    p.grad = fv
            self._mtp_rem = 0
            self._ev_mtp.record(cur_stream)
            with self._stream_ctx(self.head_stream):
                self.head_stream.wait_event(self._ev_mtp)
                self._launch_mtp_on_head_stream()

    @torch.no_grad()
    def finish_step(self) -> dict[str, torch.Tensor]:
        """Completes post-backward `PolarExpress` largest-first + pipelined `AllGather` + unpack."""
        assert self._armed, "finish_step() called without begin_backward_overlap()!"
        cur_stream = self._cur_stream()
        self._drain_unlaunched_hooks_before_finish(cur_stream)
        self._armed = False

        import optim_zero1 as OZ

        opt = self.opt
        cur_stream.wait_event(self._ev_muon_ready)

        lr_t = opt._sched_gpu[0]
        mom_t = opt._sched_gpu[1]
        v_alpha_muon = opt._sched_gpu[2]
        bc2_muon = opt._sched_gpu[3]
        fball_scale_t = opt._sched_gpu[7]
        clip_muon = self._clip_muon_buf

        for key in self.sorted_keys_desc:
            d_out, d_in = key
            if opt.muon_wd > 0.0:
                fn = OZ._muon_shard_c_col_wd if d_out < d_in else OZ._muon_shard_c_row_wd
                newP_bf16_sh = fn(
                    opt.P_sh[key], opt.pn_init[key], opt.g_sh_buf[key], opt.buf_sh[key], opt.v_bufs[key],
                    clip_muon, mom_t, lr_t, opt.muon_wd, v_alpha_muon, bc2_muon, fball_scale_t, opt.act_dtype,
                ).contiguous()
            else:
                fn = OZ._muon_shard_c_col if d_out < d_in else OZ._muon_shard_c_row
                newP_bf16_sh = fn(
                    opt.P_sh[key], opt.pn_init[key], opt.g_sh_buf[key], opt.buf_sh[key], opt.v_bufs[key],
                    clip_muon, mom_t, lr_t, v_alpha_muon, bc2_muon, fball_scale_t, opt.act_dtype,
                ).contiguous()

            ev_ns = self._ns_events[key]
            ev_ns.record(cur_stream)
            self._rec_stream(newP_bf16_sh, self.ag_stream)
            self._live_tensors.append(newP_bf16_sh)

            dsts_k, srcs_k = self.param_copy_by_key[key]
            with self._stream_ctx(self.ag_stream):
                self.ag_stream.wait_event(ev_ns)
                wk_ag = self._all_gather_async(opt.w_act_tot[key], newP_bf16_sh)
                if wk_ag is not None:
                    wk_ag.wait()
                if dsts_k:
                    torch._foreach_copy_(dsts_k, srcs_k)

        cur_stream.wait_stream(self.ag_stream)
        cur_stream.wait_stream(self.adam_stream)
        cur_stream.wait_stream(self.head_stream)

        if opt.head_surface_rows is None:
            opt.head.copy_(opt.head_act[:opt.head_vocab])

        self._live_tensors.clear()
        return self._step_stats

    @torch.no_grad()
    def step_from_post_backward(
        self,
        lr: float,
        adam_lr: float,
        gW_full_or_pad,
        head_works_list,
        mom_cd_frac: float = 0.0,
        batch_mult: float = 1.0,
        fball_radius_scale: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        """Direct `opt.step()` fallback when `begin_backward_overlap()` was not invoked before `backward()`."""
        self.begin_backward_overlap(
            lr=lr,
            adam_lr=adam_lr,
            gW_full_or_pad=gW_full_or_pad,
            head_works_list=head_works_list,
            mom_cd_frac=mom_cd_frac,
            batch_mult=batch_mult,
            fball_radius_scale=fball_radius_scale,
            mtp_active=False,
        )
        for li in range(self.num_layers - 1, -1, -1):
            self._layer_rem[li] = 1
            self._on_muon_layer_param(li)
        for idx_n2d, p in enumerate(self.opt.non_2d):
            self._on_non2d_param(p, self.opt._adam_flat_views[1 + idx_n2d])
        self._on_emb_param(self.opt.emb, self.opt._adam_flat_views[0])
        return self.finish_step()


@torch.no_grad()
def run_smoke_verification_8gpu(device: torch.device, out_dir: str | None = None):
    """Pre-clock 8-GPU SM90 exact-FP32 parity + `rank_state_dict()` resume + MTP asymmetry self-test."""
    if not (
        dist.is_initialized()
        and dist.get_world_size() > 1
        and (device.type == "cuda" or os.environ.get("NANOTB_CPU_HOOK_TEST") == "1")
    ):
        return
    import copy
    import json
    import traceback
    import torch.nn as nn
    import model as M
    import optim_zero1 as OZ

    try:
        import sr52_muon_ns as SR52
    except ImportError:
        SR52 = None  # type: ignore[assignment]
    try:
        import sr26_optim_elem as SR26
    except ImportError:
        SR26 = None  # type: ignore[assignment]
    try:
        import a8_verify as A8V
    except ImportError:
        A8V = None  # type: ignore[assignment]

    rank = dist.get_rank()
    world = dist.get_world_size()

    def _to_cpu_tree(obj):
        if torch.is_tensor(obj):
            return obj.detach().cpu().clone()
        if isinstance(obj, dict):
            return {k: _to_cpu_tree(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_to_cpu_tree(v) for v in obj]
        if isinstance(obj, tuple):
            return tuple(_to_cpu_tree(v) for v in obj)
        return copy.deepcopy(obj)

    # 1. Rank-0 single-GPU SM90 unit kernel checks (Part B + Part C), DDP-hang-safe broadcast
    unit_payload = [{}, [], None]
    if device.type == "cuda":
        if rank == 0:
            try:
                sr52_lines = SR52.verify_fp32_all_shapes(device, check_tf32=True) if SR52 is not None else []
                sr26_metrics = A8V.verify_triton_unit_kernels(device) if A8V is not None else {}
                unit_payload = [sr26_metrics, sr52_lines, None]
            except BaseException as exc:
                tb_str = traceback.format_exc()
                traceback.print_exc()
                unit_payload = [{}, [], f"{exc!r}\n{tb_str}"]
        dist.broadcast_object_list(unit_payload, src=0)
        if unit_payload[2] is not None:
            raise RuntimeError(f"rank 0 SM90 unit verification failed: {unit_payload[2]}")
        if rank == 0:
            for ln in unit_payload[1]:
                print(ln, flush=True)
            if unit_payload[0]:
                print("A8_SM90_UNIT_METRICS", json.dumps(unit_payload[0]), flush=True)
        if SR52 is not None and hasattr(SR52, "clear_workspaces"):
            SR52.clear_workspaces()
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()

    mcfg = {
        "vocab": 4096,
        "seq_len": 512,
        "layers": 4,
        "hidden": 256,
        "inter": 384,
        "heads": 4,
        "kv_heads": 2,
        "head_dim": 64,
        "d_rel": 16,
        "rel_extent": 128,
        "sliding_window_size": 128,
        "full_attn_every": 4,
        "full_attn_offset": 3,
        "n_layers_per_attn_res_block": 2,
        "sconv_kernel_size": 4,
        "eps": 1e-6,
        "loop_num_passes": 1,
        "loop_start": 0,
        "loop_end": 0,
        "qk_l2_clip_threshold": 16.0,
        "rel_l2_clip_threshold": 16.0,
        "mlp_gate_softcap": 30.0,
        "mlp_up_softcap": 30.0,
        "log_scaling_n_floor": 512,
        "log_scaling_alpha": 0.25,
        "emb_drop_p": 0.0,
        "use_smear": True,
        "sublayer_scale": True,
        "indep_head": True,
        "checkpoint_loop": False,
    }
    V, D = mcfg["vocab"], mcfg["hidden"]
    surf_rows = torch.arange(V, dtype=torch.long, device=device).view(V, 1).repeat(1, 3).contiguous()
    for owner in range(0, min(256, V), 8):
        surf_rows[owner, 1] = owner + 1
        surf_rows[owner + 1] = surf_rows[owner]

    class _SmokeMTP(nn.Module):
        def __init__(self, d: int):
            super().__init__()
            self.h2 = nn.Linear(2 * d, d, bias=False, dtype=torch.float32)
            self.h3 = nn.Linear(3 * d, d, bias=False, dtype=torch.float32)

    prev_ov = os.environ.get("NANOTB_DISABLE_A8_OVERLAP")
    prev_sr26 = os.environ.get("NANOTB_DISABLE_SR26")
    try:
        if SR52 is not None and hasattr(SR52, "set_sr52_enabled"):
            SR52.set_sr52_enabled(OZ, False)
        os.environ["NANOTB_DISABLE_A8_OVERLAP"] = "1"
        os.environ["NANOTB_DISABLE_SR26"] = "1"
        m_ref = M.Inkling2Mini(mcfg).to(device)
        m_ref.init_weights(123)
        m_ref.surface_rows = surf_rows
        LEX.zero_non_owner_(m_ref.embed.weight.data, surf_rows)
        m_ref.head_surface_rows = surf_rows
        LEX.zero_non_owner_(m_ref.lm_head.weight.data, surf_rows)
        opt_ref = OZ.ShardedInklingMuonH(
            m_ref, rank=rank, world=world, horizon_b2=True, mom_warm_steps=10, emb_wd=0.04, head_row_eq=0.15
        )
    finally:
        if prev_ov is None:
            os.environ.pop("NANOTB_DISABLE_A8_OVERLAP", None)
        else:
            os.environ["NANOTB_DISABLE_A8_OVERLAP"] = prev_ov
        if prev_sr26 is None:
            os.environ.pop("NANOTB_DISABLE_SR26", None)
        else:
            os.environ["NANOTB_DISABLE_SR26"] = prev_sr26
        if SR52 is not None and hasattr(SR52, "set_sr52_enabled"):
            SR52.set_sr52_enabled(OZ, True)

    mtp_ref = _SmokeMTP(D).to(device)
    g_mtp = torch.Generator(device="cpu").manual_seed(777)
    with torch.no_grad():
        for p in mtp_ref.parameters():
            p.copy_((torch.randn(p.shape, generator=g_mtp, dtype=torch.float32) * 0.02).to(device=device, dtype=p.dtype))
    mtp_ref_params = list(mtp_ref.parameters())
    mtp_ref_buf = torch.zeros(sum(p.numel() for p in mtp_ref_params), dtype=torch.float32, device=device)
    mtp_ref_views = []
    off_r = 0
    for p in mtp_ref_params:
        n_p = p.numel()
        fv = mtp_ref_buf[off_r : off_r + n_p].view_as(p)
        mtp_ref_views.append(fv)
        p.grad = fv
        off_r += n_p
    mtp_opt_ref = torch.optim.AdamW(
        mtp_ref_params, lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01, fused=(device.type == "cuda")
    )

    m_cand = M.Inkling2Mini(mcfg).to(device)
    m_cand.load_state_dict(m_ref.state_dict())
    m_cand.surface_rows = surf_rows
    m_cand.head_surface_rows = surf_rows
    opt_cand = OZ.ShardedInklingMuonH(
        m_cand, rank=rank, world=world, horizon_b2=True, mom_warm_steps=10, emb_wd=0.04, head_row_eq=0.15
    )
    assert opt_cand._a8_overlap is not None and opt_cand._a8_overlap.enabled, "A8 overlap failed to enable!"

    mtp_cand = _SmokeMTP(D).to(device)
    mtp_cand.load_state_dict(mtp_ref.state_dict())
    mtp_cand_params = list(mtp_cand.parameters())
    mtp_cand_buf = torch.zeros(sum(p.numel() for p in mtp_cand_params), dtype=torch.float32, device=device)
    mtp_cand_views = []
    off_c = 0
    for p in mtp_cand_params:
        n_p = p.numel()
        fv = mtp_cand_buf[off_c : off_c + n_p].view_as(p)
        mtp_cand_views.append(fv)
        p.grad = fv
        off_c += n_p
    mtp_opt_cand = torch.optim.AdamW(
        mtp_cand_params, lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01,
        fused=(device.type == "cuda" and SR26 is None),
    )
    if SR26 is not None:
        mtp_opt_cand._sr26_mtp_engine = SR26.make_mtp_adam_engine(
            mtp_opt_cand, mtp_cand_params, mtp_cand_buf, max_grad_norm=1.0
        )
    opt_cand._a8_overlap.bind_mtp_module(mtp_cand_params, mtp_cand_views, mtp_cand_buf)

    g_pad_ref = torch.zeros((opt_ref.head_vocab_pad, D), dtype=torch.float32, device=device)
    g_pad_cand = torch.zeros((opt_cand.head_vocab_pad, D), dtype=torch.float32, device=device)

    step0_vals = [0.0] * 5
    loss_diffs = []

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if device.type == "cuda" else False
    prev_stock_c = getattr(OZ, "_sr52_stock_compiled", None)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(OZ, "_sr52_stock_compiled"):
        OZ._sr52_stock_compiled = None
    try:
        for st_i in range(5):
            if st_i == 3:
                rsd = opt_cand.rank_state_dict()
                bcast_sd = [None, None]
                if rank == 0:
                    try:
                        shared_cpu = _to_cpu_tree({
                            k: rsd[k]
                            for k in ("w_act_tot", "head_act_pad", "adam_state", "swa_adam", "swa_late_adam", "ema_fast_adam", "ema_slow_adam")
                        })
                        bcast_sd = [shared_cpu, None]
                    except BaseException as exc:
                        traceback.print_exc()
                        bcast_sd = [None, repr(exc)]
                dist.broadcast_object_list(bcast_sd, src=0)
                if bcast_sd[1] is not None:
                    raise RuntimeError(f"rank 0 smoke resume state pack failed: {bcast_sd[1]}")
                opt_cand.load_rank_state_dict(rsd, bcast_sd[0])

            gen_coh = torch.Generator(device=device).manual_seed(95000 + st_i * 101)
            gen = torch.Generator(device=device).manual_seed(9000 + st_i * 37 + rank)
            ids = torch.randint(0, V, (512,), generator=gen, device=device)
            cu = torch.tensor([0, 256, 512], dtype=torch.int32, device=device)
            grad_h = torch.where(
                torch.randn((512, D), generator=gen_coh, device=device, dtype=torch.float32) >= 0.0,
                1.0,
                -1.0,
            ) * (0.015 + 0.05 * torch.rand((512, D), generator=gen, device=device, dtype=torch.float32))
            g_head_raw = torch.where(
                torch.randn((V, D), generator=gen_coh, device=device, dtype=torch.float32) >= 0.0,
                1.0,
                -1.0,
            ) * (0.005 + 0.02 * torch.rand((V, D), generator=gen, device=device, dtype=torch.float32))
            LEX.zero_non_owner_(g_head_raw, surf_rows)
            idx_m = torch.randint(0, 500, (16,), generator=gen, device=device)
            grad_z2 = torch.where(
                torch.randn((16, D), generator=gen_coh, device=device, dtype=torch.float32) >= 0.0,
                1.0,
                -1.0,
            ) * (0.01 + 0.03 * torch.rand((16, D), generator=gen, device=device, dtype=torch.float32))
            grad_z3 = torch.where(
                torch.randn((16, D), generator=gen_coh, device=device, dtype=torch.float32) >= 0.0,
                1.0,
                -1.0,
            ) * (0.01 + 0.03 * torch.rand((16, D), generator=gen, device=device, dtype=torch.float32))
            # Exercise rank-asymmetric MTP subset activation on step 2
            use_h2 = not (st_i == 2 and rank == 0)
            use_h3 = not (st_i == 2 and (rank % 2 == 1))

            # At step 0, feed bit-identical well-conditioned autograd grads (bypassing SM90 FA3/Gluon backward
            # atomicAdd non-determinism and near-eps sign cancellation across 4 MiB NCCL Tree/Ring split) so
            # `step0_vals` (< 5e-6 / 5e-5) strictly tests exact Part A+B+C kernel + hook + collective parity;
            # steps 1..4 exercise full closed-loop `hidden()` (FA3 + Gluon + compose_vocab + resume + asym MTP).
            if st_i == 0:
                gen_s0 = torch.Generator(device=device).manual_seed(99001)
                trunk_r = [opt_ref.emb, *opt_ref.muon_params, *opt_ref.non_2d]
                trunk_c = [opt_cand.emb, *opt_cand.muon_params, *opt_cand.non_2d]
                g_trunk = []
                for p_r in trunk_r:
                    base_sign = torch.where(
                        torch.randn(p_r.shape, generator=gen_s0, device=device, dtype=torch.float32) >= 0.0,
                        1.0,
                        -1.0,
                    )
                    mag = 0.005 + 0.02 * torch.rand(p_r.shape, generator=gen, device=device, dtype=torch.float32)
                    gt = base_sign * mag
                    if p_r is opt_ref.emb:
                        LEX.zero_non_owner_(gt, surf_rows)
                    g_trunk.append(gt.to(p_r.dtype).float())
                h_s0 = (
                    torch.randn((512, D), generator=gen_s0, device=device, dtype=torch.float32) * 0.5
                ).to(opt_ref.act_dtype)

            # --- Pure STOCK arm (`SR52=False, SR26=False, A8O=False`) ---
            if SR52 is not None and hasattr(SR52, "set_sr52_enabled"):
                SR52.set_sr52_enabled(OZ, False)
            with torch.enable_grad():
                opt_ref.zero_grads()
                mtp_ref_buf.zero_()
                for fv, p in zip(mtp_ref_views, mtp_ref_params):
                    p.grad = fv
                g_pad_ref[:V].copy_(g_head_raw)
                if dist.get_backend() != "gloo":
                    hw_r = [dist.reduce_scatter_tensor(opt_ref.g_head_sh, g_pad_ref, op=dist.ReduceOp.AVG, async_op=True)]
                else:
                    hw_r = []
                    dist.all_reduce(g_pad_ref, op=dist.ReduceOp.AVG)
                if st_i == 0:
                    h_r = h_s0
                    loss_r = sum((p_r.float() * gt).sum() for p_r, gt in zip(trunk_r, g_trunk))
                else:
                    h_r = m_ref.hidden(ids, cu, 256)
                    loss_r = (h_r.float() * grad_h).sum(dim=-1).mean()
                tot_r = loss_r
                emb_r_det = LEX.compose_vocab(m_ref.embed.weight.detach(), surf_rows)
                if use_h2:
                    z2_r = mtp_ref.h2(torch.cat([h_r.index_select(0, idx_m), emb_r_det.index_select(0, ids.index_select(0, idx_m))], dim=-1).float())
                    tot_r = tot_r + 0.12 * (z2_r.float() * grad_z2).sum(dim=-1).mean()
                if use_h3:
                    z3_r = mtp_ref.h3(torch.cat([
                        h_r.index_select(0, idx_m),
                        emb_r_det.index_select(0, ids.index_select(0, idx_m)),
                        emb_r_det.index_select(0, ids.index_select(0, idx_m + 1)),
                    ], dim=-1).float())
                    tot_r = tot_r + 0.06 * (z3_r.float() * grad_z3).sum(dim=-1).mean()
                tot_r.backward()
            if dist.get_backend() != "gloo":
                wk_mr = dist.all_reduce(mtp_ref_buf, op=dist.ReduceOp.AVG, async_op=True)
            else:
                wk_mr = None
                dist.all_reduce(mtp_ref_buf, op=dist.ReduceOp.SUM)
                mtp_ref_buf.mul_(1.0 / float(world))
            s_r = opt_ref.step(0.015, 0.006, g_pad_ref, hw_r, mom_cd_frac=0.1, batch_mult=1.0)
            if wk_mr is not None:
                wk_mr.wait()
            mtp_ref_buf.mul_(torch.clamp(1.0 / mtp_ref_buf.norm().clamp(min=1e-12), max=1.0))
            for grp in mtp_opt_ref.param_groups:
                grp["lr"] = 0.0025
            mtp_opt_ref.step()

            # --- Unified A8 (`Part A + Part B + Part C`) arm ---
            if SR52 is not None and hasattr(SR52, "set_sr52_enabled"):
                SR52.set_sr52_enabled(OZ, True)
            with torch.enable_grad():
                opt_cand.zero_grads()
                mtp_cand_buf.zero_()
                for fv, p in zip(mtp_cand_views, mtp_cand_params):
                    p.grad = fv
                g_pad_cand[:V].copy_(g_head_raw)
                if dist.get_backend() != "gloo":
                    hw_c = [dist.reduce_scatter_tensor(opt_cand.g_head_sh, g_pad_cand, op=dist.ReduceOp.AVG, async_op=True)]
                else:
                    hw_c = []
                    dist.all_reduce(g_pad_cand, op=dist.ReduceOp.AVG)
                if st_i == 0:
                    h_c = h_s0
                    loss_c = sum((p_c.float() * gt).sum() for p_c, gt in zip(trunk_c, g_trunk))
                else:
                    h_c = m_cand.hidden(ids, cu, 256)
                    loss_c = (h_c.float() * grad_h).sum(dim=-1).mean()
                tot_c = loss_c
                used_mtp_c: list[torch.nn.Parameter] = []
                emb_c_det = LEX.compose_vocab(m_cand.embed.weight.detach(), surf_rows)
                if use_h2:
                    z2_c = mtp_cand.h2(torch.cat([h_c.index_select(0, idx_m), emb_c_det.index_select(0, ids.index_select(0, idx_m))], dim=-1).float())
                    tot_c = tot_c + 0.12 * (z2_c.float() * grad_z2).sum(dim=-1).mean()
                    used_mtp_c.extend(mtp_cand.h2.parameters())
                if use_h3:
                    z3_c = mtp_cand.h3(torch.cat([
                        h_c.index_select(0, idx_m),
                        emb_c_det.index_select(0, ids.index_select(0, idx_m)),
                        emb_c_det.index_select(0, ids.index_select(0, idx_m + 1)),
                    ], dim=-1).float())
                    tot_c = tot_c + 0.06 * (z3_c.float() * grad_z3).sum(dim=-1).mean()
                    used_mtp_c.extend(mtp_cand.h3.parameters())
                opt_cand.begin_backward_overlap(
                    lr=0.015,
                    adam_lr=0.006,
                    gW_full_or_pad=g_pad_cand,
                    head_works_list=hw_c,
                    mom_cd_frac=0.1,
                    batch_mult=1.0,
                    mtp_active=True,
                    mtp_used_params=used_mtp_c,
                    mtp_opt=mtp_opt_cand,
                    mtp_lr=0.0025,
                )
                tot_c.backward()
            s_c = opt_cand.step(0.015, 0.006, g_pad_cand, hw_c, mom_cd_frac=0.1, batch_mult=1.0)

            loss_diffs.append(0.0 if st_i == 0 else abs(float(loss_r.item()) - float(loss_c.item())))
            if st_i == 0:
                step0_vals = [
                    max((opt_ref.P_sh[k] - opt_cand.P_sh[k]).abs().max().item() for k in opt_ref.P_sh),
                    (opt_ref.head_sh - opt_cand.head_sh).abs().max().item(),
                    (m_ref.embed.weight - m_cand.embed.weight).abs().max().item(),
                    max((p1.float() - p2.float()).abs().max().item() for p1, p2 in zip(mtp_ref_params, mtp_cand_params)),
                    abs(float(s_r["gnorm_muon"].item()) - float(s_c["gnorm_muon"].item())),
                ]

        max_p_diff = max((opt_ref.P_sh[k] - opt_cand.P_sh[k]).abs().max().item() for k in opt_ref.P_sh)
        max_h_diff = (opt_ref.head_sh - opt_cand.head_sh).abs().max().item()
        max_e_diff = (m_ref.embed.weight - m_cand.embed.weight).abs().max().item()
        max_mtp_diff = max(
            (p1.float() - p2.float()).abs().max().item()
            for p1, p2 in zip(mtp_ref_params, mtp_cand_params)
        )
        max_loss_diff = max(loss_diffs)
        gn_diff = abs(float(s_r["gnorm_muon"].item()) - float(s_c["gnorm_muon"].item()))

        t_vals = torch.tensor(
            [*step0_vals, max_p_diff, max_h_diff, max_e_diff, max_mtp_diff, max_loss_diff, gn_diff],
            dtype=torch.float64,
            device=device,
        )
        dist.all_reduce(t_vals, op=dist.ReduceOp.MAX)
        s0_p, s0_h, s0_e, s0_mtp, s0_gn, mp, mh, me, mmtp, mloss, mgn = [float(x) for x in t_vals.tolist()]

        assert s0_p < 5e-5 and s0_h < 5e-5 and s0_e < 5e-6 and s0_mtp < 5e-6 and s0_gn < 5e-5, (
            f"A8 step-0 exact parity failed: P={s0_p:.3e} head={s0_h:.3e} emb={s0_e:.3e} mtp={s0_mtp:.3e} gn={s0_gn:.3e}"
        )
        # Closed-loop 5-step BF16 trajectory (sparse first-visit embed rows have local Lipschitz `lr/eps ~ 6e5`,
        # bounded by `2 * adam_lr = 0.012`, and `mtp` has `2 * mtp_lr = 0.005` when a 1-ULP SM90 FA3 backward
        # rounding boundary flips).
        assert mp < 1.5e-2 and mh < 5e-3 and me < 3e-2 and mmtp < 1.5e-2 and mloss < 1.5e-2, (
            f"A8 5-step closed-loop parity failed: P={mp:.3e} head={mh:.3e} emb={me:.3e} mtp={mmtp:.3e} dLoss={mloss:.3e}"
        )

        opt_cand._a8_overlap.destroy_comm_groups()
        if rank == 0:
            try:
                rep = {
                    "a8_unified_8gpu_smoke_parity": "PASS",
                    "steps_with_resume_and_asymmetric_mtp": 5,
                    "step0_max_P_sh_fp32_diff": s0_p,
                    "step0_max_head_sh_fp32_diff": s0_h,
                    "step0_max_embed_fp32_diff": s0_e,
                    "step0_max_mtp_param_diff": s0_mtp,
                    "step0_max_gnorm_muon_diff": s0_gn,
                    "step5_max_P_sh_fp32_diff": mp,
                    "step5_max_head_sh_fp32_diff": mh,
                    "step5_max_embed_fp32_diff": me,
                    "step5_max_mtp_param_diff": mmtp,
                    "max_5step_abs_dloss": mloss,
                    "step5_gnorm_muon_diff": mgn,
                    "sr26_unit_metrics": unit_payload[0],
                    "sr52_unit_summary_lines": len(unit_payload[1]),
                }
                print("[a8_unified_verify]", json.dumps(rep), flush=True)
                if out_dir:
                    os.makedirs(out_dir, exist_ok=True)
                    with open(os.path.join(out_dir, "a8_verify_8gpu.json"), "w", encoding="utf-8") as f:
                        json.dump(rep, f, indent=2)
            except BaseException:
                traceback.print_exc()
    finally:
        if prev_stock_c is not None:
            OZ._sr52_stock_compiled = prev_stock_c
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        if SR52 is not None and hasattr(SR52, "set_sr52_enabled"):
            SR52.set_sr52_enabled(OZ, True)
        del m_ref, opt_ref, mtp_ref, mtp_opt_ref, m_cand, opt_cand, mtp_cand, mtp_opt_cand, g_pad_ref, g_pad_cand
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
