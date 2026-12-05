"""Area A9 Part C (`sr-36`): 8x ZeRO-1 Sharded `embed.weight` + `non_2d` Adam/AdamW,
Secondary `ProcessGroupNCCL` Stream Isolation (`pg_adam`, `pg_ctrl`), and Bucket-Size Coalescer.

Preserves:
  1. Exact FP32 math (`<= 1 ULP` global FP64 norm reduction + coordinate-wise identical FP32 AdamW/Adam
     and FP32 `embed.weight` / `non_2d` `all_gather_into_tensor`).
  2. Zero-copy `embed.weight.grad` (`[emb_vocab_pad, D]` FP32) + backward `post_accumulate_grad_hook`
     launching `reduce_scatter_tensor` on `pg_adam` inside `tot_m.backward()` on the final microbatch,
     and launching `embed.weight` + `non_2d` `all_gather_into_tensor` before `PolarExpress` runs so
     100% of Adam `AllGather` overlaps with `PolarExpress` + `mtp_opt.step()` + next-step `micro_prep`.
  3. 3-way checkpoint cross-compatibility (`v1_130m <-> sr36_zero1_adam`) in `rank_state_dict()` and
     `load_rank_state_dict()`, plus 8x-sharded FP32 SWA / EMA buffers (`-1.54 GB`/GPU HBM at `1.2B`).
  4. Full `torch.inference_mode()` safety (`0` forward hooks on `model`).
"""
import os
import weakref
import torch
import torch.nn as nn
import torch.distributed as dist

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


class ZeRO1AdamController:
    """8x ZeRO-1 sharded FP32 `embed.weight` + `non_2d` controller with exact `rank_state_dict` parity."""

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

        self._bwd_comm_armed = False
        self._emb_rs_launched = False
        self._emb_rs_work = None
        self._non2d_rs_work = None
        self._pending_ag_works = []
        self._needs_unpack = False

        self._sync_shards_from_model()
        self.init_adam()

        # Single backward hook on `self.emb` (fires once at end of `LEX.embed` backward; weakref avoids GC cycles)
        ctrl_ref = weakref.ref(self)

        def _emb_hook(param):
            ctrl = ctrl_ref()
            if ctrl is not None:
                ctrl._on_emb_grad_ready(param)

        self._emb_hook_handle = self.emb.register_post_accumulate_grad_hook(_emb_hook)

    @torch.no_grad()
    def close(self):
        self.drain_pending_comm_without_unpack()
        if self._emb_hook_handle is not None:
            self._emb_hook_handle.remove()
            self._emb_hook_handle = None
        if self.emb.grad is self.emb_g_view:
            self.emb.grad = None
        for p, fv in zip(self.non_2d, self._non2d_grad_views):
            if p.grad is fv:
                p.grad = None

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
            eps=1e-8,
            weight_decay=0.0,
            fused=torch.cuda.is_available() and self.dev.type == "cuda",
        )
        self.emb_sh_param.grad = self.emb_g_sh
        if self.has_non2d:
            self.non2d_sh_param.grad = self.non2d_g_sh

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
        self._bwd_comm_armed = False
        self._emb_rs_launched = False
        self._needs_unpack = False

    @torch.no_grad()
    def reset_from_model(self):
        self.drain_pending_comm_without_unpack()
        self._sync_shards_from_model()
        self.init_adam()

    @torch.no_grad()
    def zero_grads(self):
        self.wait_all_gather()
        self._bwd_comm_armed = False
        self._emb_rs_launched = False
        self._emb_rs_work = None
        self._non2d_rs_work = None
        self.emb_g_pad.zero_()
        if self.emb.grad is not self.emb_g_view:
            self.emb.grad = self.emb_g_view
        if self.has_non2d:
            self.non2d_g_pad.zero_()
            for fv, p in zip(self._non2d_grad_views, self.non_2d):
                if p.grad is not fv:
                    p.grad = fv

    def begin_backward_comm(self):
        """Arm backward `reduce_scatter_tensor` hook for the final microbatch (`m_i == n_micro - 1`)."""
        self._bwd_comm_armed = True
        self._emb_rs_launched = False

    @torch.no_grad()
    def _on_emb_grad_ready(self, _param):
        if not self._bwd_comm_armed:
            return
        self._bwd_comm_armed = False
        use_dist = dist.is_initialized() and self.world > 1
        is_gloo = use_dist and dist.get_backend() == "gloo"
        if use_dist and not is_gloo and self.emb.grad is self.emb_g_view:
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

        if self.has_non2d:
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

    @torch.no_grad()
    def step_and_launch_ag(self, adam_lr: float, b1: float, b2_eff: float, stats: dict):
        """Complete shard norm clip + 2-tensor `1/8`-shard AdamW/Adam + async `all_gather_into_tensor`."""
        use_dist = dist.is_initialized() and self.world > 1
        is_gloo = use_dist and dist.get_backend() == "gloo"

        if self._emb_rs_work is not None:
            self._emb_rs_work.wait()
            self._emb_rs_work = None
        if self._non2d_rs_work is not None:
            self._non2d_rs_work.wait()
            self._non2d_rs_work = None
        self._emb_rs_launched = False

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

        # Launch async FP32 AllGather immediately so it overlaps with PolarExpress + Muon AG + micro_prep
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
                self._pending_ag_works.append(
                    dist.all_gather_into_tensor(
                        emb_dst, self.emb_sh_param.data, group=self.pg_adam, async_op=True
                    )
                )
                if self.has_non2d:
                    self._pending_ag_works.append(
                        dist.all_gather_into_tensor(
                            self.non2d_full_pad,
                            self.non2d_sh_param.data,
                            group=self.pg_adam,
                            async_op=True,
                        )
                    )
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
            for j, (o, n) in enumerate(zip(self.non2d_offsets, self.non2d_numels), start=1):
                sj = src_state[j] if j in src_state else src_state[str(j)]
                if j == 1 and "step" in sj:
                    step1 = sj["step"].detach().to(device=step_dev, dtype=torch.float32).clone()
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
        self.buckets.append((keys, sh_offs, g_tot_slab, g_sh_slab, newP_sh_slab, w_act_slab))

    @torch.no_grad()
    def launch_rs(self, g_tot_buf: dict, g_sh_buf: dict, is_gloo: bool) -> list:
        works = []
        for keys, sh_offs, g_tot_slab, g_sh_slab, _, _ in self.buckets:
            for key in keys:
                off_k, _, _, _, n_sh = sh_offs[key]
                g_tot_slab[:, off_k : off_k + n_sh].copy_(g_tot_buf[key].view(self.world, n_sh))
            if is_gloo:
                dist.all_reduce(g_tot_slab, op=dist.ReduceOp.AVG)
                g_sh_slab.copy_(g_tot_slab[self.rank])
            else:
                works.append(
                    dist.reduce_scatter_tensor(g_sh_slab, g_tot_slab, op=dist.ReduceOp.AVG, async_op=True)
                )
        return works

    @torch.no_grad()
    def unpack_rs(self, g_sh_buf: dict):
        for keys, sh_offs, _, g_sh_slab, _, _ in self.buckets:
            for key in keys:
                off_k, per, d_out, d_in, n_sh = sh_offs[key]
                g_sh_buf[key].copy_(g_sh_slab[off_k : off_k + n_sh].view(per, d_out, d_in))

    @torch.no_grad()
    def pack_and_maybe_launch_ag(self, bucket_idx: int, key, newP_bf16_sh: torch.Tensor, is_last_in_bucket: bool, is_gloo: bool, ag_works: list):
        _, sh_offs, _, _, newP_sh_slab, w_act_slab = self.buckets[bucket_idx]
        off_k, _, _, _, n_sh = sh_offs[key]
        newP_sh_slab[off_k : off_k + n_sh].copy_(newP_bf16_sh.view(-1))
        if is_last_in_bucket:
            if is_gloo:
                dist.all_gather(list(w_act_slab.unbind(0)), newP_sh_slab)
            else:
                ag_works.append(dist.all_gather_into_tensor(w_act_slab, newP_sh_slab, async_op=True))

    @torch.no_grad()
    def unpack_ag(self, w_act_tot: dict):
        for keys, sh_offs, _, _, _, w_act_slab in self.buckets:
            for key in keys:
                off_k, _, _, _, n_sh = sh_offs[key]
                w_act_tot[key].view(self.world, n_sh).copy_(w_act_slab[:, off_k : off_k + n_sh])

