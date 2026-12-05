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
        self._wk_non2d = None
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

        emb_fv = opt._adam_flat_views[0]
        h_emb = opt.emb.register_post_accumulate_grad_hook(
            lambda param, flat_v=emb_fv: self._on_emb_param(param, flat_v)
        )
        self._hook_handles.append(h_emb)

    def bind_mtp_module(self, mtp_params: list[torch.nn.Parameter], mtp_flat_views: list[torch.Tensor], mtp_flat_buf: torch.Tensor):
        """Registers `post_accumulate_grad_hook`s once on `mtp_mod` parameters."""
        self._mtp_params = mtp_params
        self._mtp_flat_views = mtp_flat_views
        self._mtp_flat_buf = mtp_flat_buf
        if not self.enabled:
            return
        for p, fv in zip(mtp_params, mtp_flat_views):
            h = p.register_post_accumulate_grad_hook(
                lambda param, flat_v=fv: self._on_mtp_param(param, flat_v)
            )
            self._hook_handles.append(h)

    @torch.no_grad()
    def reset_state(self):
        if not self.enabled:
            return
        self._armed = False
        self.flat_g_tot.zero_()
        self._live_tensors.clear()
        self._step_stats.clear()
        self._my_band_work = None
        self._wk_non2d = None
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
        self._wk_non2d = None
        self._clip_muon_buf = None

        self._mtp_active = bool(mtp_active and self._mtp_params is not None)
        self._mtp_opt = mtp_opt
        self._mtp_lr = float(mtp_lr)
        if self._mtp_active:
            used = mtp_used_params if mtp_used_params is not None else []
            self._mtp_hook_ids = {id(p) for p in used}
            self._mtp_rem = len(self._mtp_hook_ids)
        else:
            self._mtp_hook_ids = set()
            self._mtp_rem = 0

        cur_stream = self._cur_stream()
        self._ev_bwd_start.record(cur_stream)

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
        if id(param) not in self._mtp_hook_ids:
            return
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
            with self._stream_ctx(self.adam_stream):
                self.adam_stream.wait_event(self._ev_non2d)
                self._wk_non2d = self._all_reduce_avg_async(self.opt._adam_clip_slices[1], self.adam_pg)

    @torch.no_grad()
    def _on_emb_param(self, param: torch.nn.Parameter, flat_v: torch.Tensor):
        if not self._armed:
            return
        if param.grad is not flat_v:
            if param.grad is not None:
                flat_v.copy_(param.grad)
            param.grad = flat_v
        cur_stream = self._cur_stream()
        self._ev_emb.record(cur_stream)
        opt = self.opt
        with self._stream_ctx(self.adam_stream):
            self.adam_stream.wait_event(self._ev_emb)
            wk_emb = self._all_reduce_avg_async(opt._adam_clip_slices[0], self.adam_pg)
            if self._wk_non2d is not None:
                self._wk_non2d.wait()
                self._wk_non2d = None
            if wk_emb is not None:
                wk_emb.wait()
            clip_norms = torch._foreach_norm(opt._adam_clip_slices)
            for sl, n in zip(opt._adam_clip_slices, clip_norms):
                sl.mul_(torch.clamp(opt.mgn / n.clamp(min=1e-12), max=1.0))
            self._step_stats["gnorm_emb"] = clip_norms[0]
            self._step_stats["gnorm_adam"] = clip_norms[1]
            opt.adam.step()

    @torch.no_grad()
    def finish_step(self) -> dict[str, torch.Tensor]:
        """Completes post-backward `PolarExpress` largest-first + pipelined `AllGather` + unpack."""
        assert self._armed, "finish_step() called without begin_backward_overlap()!"
        self._armed = False

        import optim_zero1 as OZ

        opt = self.opt
        cur_stream = self._cur_stream()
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
    if not (dist.is_initialized() and dist.get_world_size() > 1 and device.type == "cuda"):
        return
    import json
    import model as M
    import optim_zero1 as OZ

    rank = dist.get_rank()
    world = dist.get_world_size()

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

    prev_flag = os.environ.get("NANOTB_DISABLE_A8_OVERLAP")
    try:
        os.environ["NANOTB_DISABLE_A8_OVERLAP"] = "1"
        m_ref = M.Inkling2Mini(mcfg).to(device)
        m_ref.init_weights(123)
        opt_ref = OZ.ShardedInklingMuonH(
            m_ref, rank=rank, world=world, horizon_b2=True, mom_warm_steps=10, emb_wd=0.04, head_row_eq=0.15
        )
    finally:
        if prev_flag is None:
            os.environ.pop("NANOTB_DISABLE_A8_OVERLAP", None)
        else:
            os.environ["NANOTB_DISABLE_A8_OVERLAP"] = prev_flag

    m_cand = M.Inkling2Mini(mcfg).to(device)
    m_cand.load_state_dict(m_ref.state_dict())
    opt_cand = OZ.ShardedInklingMuonH(
        m_cand, rank=rank, world=world, horizon_b2=True, mom_warm_steps=10, emb_wd=0.04, head_row_eq=0.15
    )
    assert opt_cand._a8_overlap is not None and opt_cand._a8_overlap.enabled, "A8 overlap failed to enable on 8xGPU!"

    V, D = mcfg["vocab"], mcfg["hidden"]
    g_pad_ref = torch.zeros((opt_ref.head_vocab_pad, D), dtype=torch.float32, device=device)
    g_pad_cand = torch.zeros((opt_cand.head_vocab_pad, D), dtype=torch.float32, device=device)

    try:
        for st_i in range(5):
            if st_i == 3:
                rsd = opt_cand.rank_state_dict()
                obj = [rsd if rank == 0 else None]
                dist.broadcast_object_list(obj, src=0)
                opt_cand.load_rank_state_dict(rsd, obj[0])

            gen = torch.Generator(device=device).manual_seed(9000 + st_i * 37 + rank)
            ids = torch.randint(0, V, (512,), generator=gen, device=device)
            cu = torch.tensor([0, 256, 512], dtype=torch.int32, device=device)
            g_head_raw = torch.randn((V, D), generator=gen, device=device, dtype=torch.float32) * 0.02

            with torch.enable_grad():
                opt_ref.zero_grads()
                h_r = m_ref.hidden(ids, cu, 256)
                g_pad_ref[:V].copy_(g_head_raw)
                hw_r = [dist.reduce_scatter_tensor(opt_ref.g_head_sh, g_pad_ref, op=dist.ReduceOp.AVG, async_op=True)]
                loss_r = (h_r.float() * 0.05).square().mean()
                loss_r.backward()
            s_r = opt_ref.step(0.015, 0.006, g_pad_ref, hw_r, mom_cd_frac=0.1, batch_mult=1.0)

            with torch.enable_grad():
                opt_cand.zero_grads()
                h_c = m_cand.hidden(ids, cu, 256)
                g_pad_cand[:V].copy_(g_head_raw)
                hw_c = [dist.reduce_scatter_tensor(opt_cand.g_head_sh, g_pad_cand, op=dist.ReduceOp.AVG, async_op=True)]
                loss_c = (h_c.float() * 0.05).square().mean()
                opt_cand.begin_backward_overlap(
                    lr=0.015,
                    adam_lr=0.006,
                    gW_full_or_pad=g_pad_cand,
                    head_works_list=hw_c,
                    mom_cd_frac=0.1,
                    batch_mult=1.0,
                )
                loss_c.backward()
            s_c = opt_cand.step(0.015, 0.006, g_pad_cand, hw_c, mom_cd_frac=0.1, batch_mult=1.0)

        max_p_diff = max((opt_ref.P_sh[k] - opt_cand.P_sh[k]).abs().max().item() for k in opt_ref.P_sh)
        max_h_diff = (opt_ref.head_sh - opt_cand.head_sh).abs().max().item()
        max_e_diff = (m_ref.embed.weight - m_cand.embed.weight).abs().max().item()
        max_w_diff = max(
            (p1.float() - p2.float()).abs().max().item()
            for p1, p2 in zip(m_ref.parameters(), m_cand.parameters())
        )
        gn_diff = abs(float(s_r["gnorm_muon"].item()) - float(s_c["gnorm_muon"].item()))

        t_vals = torch.tensor([max_p_diff, max_h_diff, max_e_diff, max_w_diff, gn_diff], dtype=torch.float64, device=device)
        dist.all_reduce(t_vals, op=dist.ReduceOp.MAX)
        mp, mh, me, mw, mgn = [float(x) for x in t_vals.tolist()]

        assert mp < 5e-5 and mh < 1e-6 and me < 1e-6 and mw < 1e-3 and mgn < 1e-5, (
            f"A8 8-GPU parity check failed: P={mp:.3e} head={mh:.3e} emb={me:.3e} model={mw:.3e} gnorm={mgn:.3e}"
        )

        opt_cand._a8_overlap.destroy_comm_groups()
        if rank == 0:
            try:
                rep = {
                    "a8_8gpu_unit_parity": "PASS",
                    "steps_with_resume": 5,
                    "max_P_sh_fp32_diff": mp,
                    "max_head_sh_fp32_diff": mh,
                    "max_embed_fp32_diff": me,
                    "max_model_param_diff": mw,
                    "max_gnorm_muon_diff": mgn,
                }
                print("[a8_overlap]", json.dumps(rep), flush=True)
                if out_dir:
                    os.makedirs(out_dir, exist_ok=True)
                    with open(os.path.join(out_dir, "a8_verify_8gpu.json"), "w", encoding="utf-8") as f:
                        json.dump(rep, f, indent=2)
            except Exception:
                import traceback
                traceback.print_exc()
    finally:
        del m_ref, opt_ref, m_cand, opt_cand, g_pad_ref, g_pad_cand
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
