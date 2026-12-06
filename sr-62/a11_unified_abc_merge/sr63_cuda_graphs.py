"""Area A11 Part B (`sr-63`): Super-Segment CUDA Graphs & In-Graph FP32 Grad Accumulation for Inkling 2 Mini.

Captures 99.5% of `Inkling2Mini.hidden` kernel launches (stem `LEX.embed + rms_norm + SmearGate`, all sliding
attention `Block`s, all full-attention `pre` and `post` subgraphs including `dynamic_sconv` fwd+bwd, final
`BlockAttnRes + RMSNorm`, and multi-microbatch FP32 parameter gradient accumulation) into `K + 1` forward +
reverse-backward `torch.cuda.CUDAGraph` pairs sharing one `graph_pool_handle()`, separated only by the `K`
(`2` at `12L`, `3` at `18L`, `4` at `24L`) variable-length full-attention `InklingAttnFused` calls.

Automatically bypassed under `torch.inference_mode()`, `torch.no_grad()`, `model.eval()`, CPU execution, or
any `ids.numel() != captured_N`, preserving 100% exact Dev/smoke scorer behavior and checkpoint compatibility.
"""
from __future__ import annotations

import contextlib
import gc
import inspect
import sys
from typing import Callable, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _torch_ckpt

import inkling_attn_fused as _IAF
import inkling_ckpt as _ICKPT

_ORIG_ICKPT = _ICKPT

try:
    import triton as _triton
except Exception:
    _triton = None

try:
    import sr62_a11_pipeline as _A11_PIPE
except Exception:
    _A11_PIPE = None

try:
    import sr43_sac_ckpt as _SR43_SAC
except Exception:
    _SR43_SAC = None


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


LADDER_SHAPES: dict[str, dict] = {
    "130m": dict(
        layers=12, hidden=512, inter=576, heads=8, kv_heads=2, head_dim=64,
        qk_l2_clip=16.0, batch=16, micro=2, act_ckpt=0,
    ),
    "300m": dict(
        layers=12, hidden=768, inter=2688, heads=12, kv_heads=4, head_dim=64,
        qk_l2_clip=16.0, batch=16, micro=2, act_ckpt=0,
    ),
    "520m": dict(
        layers=24, hidden=1024, inter=3328, heads=16, kv_heads=4, head_dim=64,
        qk_l2_clip=16.0, batch=32, micro=1, act_ckpt=0,
    ),
    "1_2b": dict(
        layers=18, hidden=2048, inter=5696, heads=16, kv_heads=4, head_dim=128,
        qk_l2_clip=16.0, batch=32, micro=1, act_ckpt=1,
    ),
}

_TILE_PAIRS: tuple[tuple[int, int], ...] = (
    (64, 64),
    (32, 32),
    (32, 64),
    (16, 64),
    (16, 128),
    (64, 128),
)


def _is_a3_far_inplace(iaf_mod=None) -> bool:
    mod = iaf_mod if iaf_mod is not None else _IAF
    return bool(
        getattr(getattr(mod, "InklingAttnFused", None), "FAR_INPLACE", False)
        and getattr(mod, "KERNEL_SET", "gd_joint_opt") != "v2_base"
    )


def prepare_compile_cache(min_limit: int = 64) -> None:
    """Ensure Dynamo's per-fn cache limit fits all `24L`/`18L` compiled sublayer instances (`0` import-time mutation)."""
    try:
        import torch._dynamo as _dyn

        _dyn.config.cache_size_limit = max(int(min_limit), int(_dyn.config.cache_size_limit))
    except Exception:
        pass


def apply_shape_preset(args) -> None:
    """Apply canonical Rule 12 ladder geometry when `--shape` is specified."""
    shape = getattr(args, "shape", "") or ""
    if not shape:
        return
    key = shape.lower().replace(".", "_")
    if key not in LADDER_SHAPES:
        raise ValueError(f"Unknown --shape {shape!r}; expected one of {sorted(LADDER_SHAPES)}")
    spec = LADDER_SHAPES[key]
    args.layers = int(spec["layers"])
    args.hidden = int(spec["hidden"])
    args.inter = int(spec["inter"])
    args.heads = int(spec["heads"])
    args.kv_heads = int(spec["kv_heads"])
    args.head_dim = int(spec["head_dim"])
    args.qk_l2_clip = float(spec["qk_l2_clip"])
    args.batch = int(spec["batch"])
    args.micro = int(spec["micro"])
    args.act_ckpt = int(spec["act_ckpt"])


def _compute_bounds_into(
    doc_start: torch.Tensor,
    doc_end: torch.Tensor,
    idx_long: torch.Tensor,
    N: int,
    is_sliding: bool,
    window: int,
    BM: int,
    BN: int,
    kv_lo_out: torch.Tensor,
    q_hi_out: torch.Tensor,
) -> None:
    """Exact bit-identical `_IAF._block_bounds` writing into preallocated `int32` buffers."""
    nb_m, nb_n = _cdiv(N, BM), _cdiv(N, BN)
    lo_tok = doc_start.long()
    if is_sliding:
        lo_tok = torch.maximum(lo_tok, idx_long - (window - 1))
    if nb_m * BM > N:
        lo_tok = F.pad(lo_tok, (0, nb_m * BM - N), value=N)
    kv_lo_out.copy_((lo_tok.view(nb_m, BM).amin(1) // BN * BN).to(torch.int32))

    hi_tok = doc_end.long()
    if is_sliding:
        hi_tok = torch.minimum(hi_tok, idx_long + window)
    if nb_n * BN > N:
        hi_tok = F.pad(hi_tok, (0, nb_n * BN - N), value=0)
    q_hi_out.copy_(hi_tok.view(nb_n, BN).amax(1).clamp(max=N).to(torch.int32))


class StaticTrunkMeta:
    """Static-address document metadata & tile bounds updated via a 1-launch `CUDAGraph` from right-padded `cu_pad`."""

    def __init__(
        self,
        M_mod,
        N: int,
        n_floor: int,
        alpha: float,
        window: int,
        rel_ext: int,
        device: torch.device,
    ):
        self.M = M_mod
        self.iaf = getattr(M_mod, "inkling_attn_fused", _IAF)
        self.N = int(N)
        self.n_floor = int(n_floor)
        self.alpha = float(alpha)
        self.window = int(window)
        self.rel_ext = int(rel_ext)
        self.device = device

        self.cu_pad = torch.full((N + 1,), N, dtype=torch.int32, device=device)
        self.cu_pad[0] = 0
        self._prev_k = N + 1
        self.idx_long = torch.arange(N, dtype=torch.int64, device=device)

        self.doc_start = torch.zeros(N, dtype=torch.int32, device=device)
        self.doc_end = torch.full((N,), N, dtype=torch.int32, device=device)
        self.log_scale = torch.ones(N, dtype=torch.float32, device=device)
        self.same1 = torch.ones((max(0, N - 1), 1), dtype=torch.float32, device=device)
        self.same2 = torch.ones((max(0, N - 2), 1), dtype=torch.float32, device=device)
        self.same3 = torch.ones((max(0, N - 3), 1), dtype=torch.float32, device=device)

        self._nb64 = _cdiv(N, 64)
        self._nb32 = _cdiv(N, 32)
        self._nb16 = _cdiv(N, 16)
        self._nb128 = _cdiv(N, 128)
        self._sl_bounds_len = 3 * self._nb64 + 3 * self._nb32 + 2 * self._nb16 + self._nb128
        self._sl_bounds_flat = torch.zeros(self._sl_bounds_len, dtype=torch.int32, device=device)
        p = 0
        self._kv64 = self._sl_bounds_flat[p : p + self._nb64]
        p += self._nb64
        self._qh64 = self._sl_bounds_flat[p : p + self._nb64]
        p += self._nb64
        self._kv32 = self._sl_bounds_flat[p : p + self._nb32]
        p += self._nb32
        self._qh32 = self._sl_bounds_flat[p : p + self._nb32]
        p += self._nb32
        self._kv32_64 = self._sl_bounds_flat[p : p + self._nb32]
        p += self._nb32
        self._kv16_64 = self._sl_bounds_flat[p : p + self._nb16]
        p += self._nb16
        self._kv16_128 = self._sl_bounds_flat[p : p + self._nb16]
        p += self._nb16
        self._kv64_128 = self._sl_bounds_flat[p : p + self._nb64]
        p += self._nb64
        self._qh128 = self._sl_bounds_flat[p : p + self._nb128]
        self._qh64.fill_(N)
        self._qh32.fill_(N)
        self._qh128.fill_(N)

        self.bounds_buffers: dict[tuple[int, bool, int, int, int], tuple[torch.Tensor, torch.Tensor]] = {}
        win_set = sorted({self.window, self.rel_ext})
        for is_sl in (True, False):
            w_candidates = win_set if is_sl else [self.window]
            for w in w_candidates:
                for bm, bn in _TILE_PAIRS:
                    key = (N, bool(is_sl), int(w), int(bm), int(bn))
                    if is_sl and int(w) == self.window:
                        if (bm, bn) == (64, 64):
                            self.bounds_buffers[key] = (self._kv64, self._qh64)
                        elif (bm, bn) == (32, 32):
                            self.bounds_buffers[key] = (self._kv32, self._qh32)
                        elif (bm, bn) == (32, 64):
                            self.bounds_buffers[key] = (self._kv32_64, self._qh64)
                        elif (bm, bn) == (16, 64):
                            self.bounds_buffers[key] = (self._kv16_64, self._qh64)
                        elif (bm, bn) == (16, 128):
                            self.bounds_buffers[key] = (self._kv16_128, self._qh128)
                        elif (bm, bn) == (64, 128):
                            self.bounds_buffers[key] = (self._kv64_128, self._qh128)
                    else:
                        kv_lo = torch.zeros(_cdiv(N, bm), dtype=torch.int32, device=device)
                        q_hi = torch.full((_cdiv(N, bn),), N, dtype=torch.int32, device=device)
                        self.bounds_buffers[key] = (kv_lo, q_hi)

        self._meta_graph: Optional[torch.cuda.CUDAGraph] = None
        self.static_meta_tuple = (
            self.doc_start,
            self.doc_end,
            self.log_scale,
            self.same1,
            self.same2,
            self.same3,
            self.cu_pad,
            None,
            None,
        )

    def _run_meta_ops(self) -> None:
        ref_fn = getattr(self.M, "_build_doc_meta_ref", self.M.build_doc_meta)
        ds, de, ls, s1, s2, s3 = ref_fn(
            self.cu_pad, self.N, self.n_floor, self.alpha
        )
        self.doc_start.copy_(ds)
        self.doc_end.copy_(de)
        self.log_scale.copy_(ls)
        self.same1.copy_(s1)
        self.same2.copy_(s2)
        self.same3.copy_(s3)
        for (_, is_sl, w, bm, bn), (kv_lo, q_hi) in self.bounds_buffers.items():
            if is_sl and int(w) == self.window and (bm, bn) in ((32, 64), (16, 128)):
                continue
            _compute_bounds_into(
                self.doc_start, self.doc_end, self.idx_long,
                self.N, is_sl, w, bm, bn, kv_lo, q_hi,
            )
        torch.bitwise_and(self._kv32, -64, out=self._kv32_64)
        torch.bitwise_and(self._kv16_64, -128, out=self._kv16_128)

    def capture(self, stream: torch.cuda.Stream, pool) -> None:
        if self.device.type != "cuda":
            return
        with torch.cuda.stream(stream):
            for _ in range(2):
                self._run_meta_ops()
        torch.cuda.synchronize(self.device)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=pool, stream=stream, capture_error_mode="thread_local"):
            self._run_meta_ops()
        self._meta_graph = g

    def seed_bounds_cache_for_capture(self) -> None:
        """Populate `_IAF._BOUNDS_CACHE` with static sliding/full bounds buffers before trunk graph capture."""
        ver_s, ver_e = (
            (-2, -2)
            if (self.doc_start.is_inference() or self.doc_end.is_inference())
            else (self.doc_start._version, self.doc_end._version)
        )
        self.iaf._BOUNDS_CACHE.clear()
        self.iaf._BOUNDS_OWNER = (self.doc_start, self.doc_end, ver_s, ver_e)
        self.iaf._BOUNDS_CACHE.update(self.bounds_buffers)

    def refresh(
        self,
        cu_seqlens: torch.Tensor,
        max_seqlen: int = 0,
        prebuilt_meta: Optional[tuple] = None,
    ) -> tuple:
        """Refresh static metadata buffers and return `meta_full` for eager full-attention calls."""
        if isinstance(cu_seqlens, tuple):
            if not max_seqlen and len(cu_seqlens) > 1 and isinstance(cu_seqlens[1], int):
                max_seqlen = int(cu_seqlens[1])
            cu_seqlens = cu_seqlens[0]
        far_inplace = _is_a3_far_inplace(self.iaf)
        far_or_fl = int(max_seqlen) if (far_inplace and max_seqlen) else None
        if prebuilt_meta is not None:
            p_ds, p_de, p_ls, p_s1, p_s2, p_s3 = prebuilt_meta[:6]
            if (
                p_ds.data_ptr() == self.doc_start.data_ptr()
                and p_de.data_ptr() == self.doc_end.data_ptr()
                and self.iaf._BOUNDS_OWNER[0] is p_ds
                and self.iaf._BOUNDS_OWNER[1] is p_de
            ):
                if (
                    far_or_fl is not None
                    and prebuilt_meta[8] is None
                    and getattr(cu_seqlens, "_a11_preseed", None) is None
                ):
                    return (*prebuilt_meta[:8], far_or_fl)
                return prebuilt_meta

        # Zero-sync Area A11 Part A (`sr62_a11_pipeline.py`) fast-path: writes `doc_meta` directly into
        # fixed `self.doc_start..self.same3` in 1 SM90 Triton launch (`0.0 ULP`), copies CPU-precomputed
        # 9-slice bounds into fixed `self._sl_bounds_flat` (`70 KiB`), and builds `("far", rel_ext)` on GPU.
        pre = getattr(cu_seqlens, "_a11_preseed", None)
        if (
            pre is not None
            and _A11_PIPE is not None
            and getattr(_A11_PIPE, "ENABLED", False)
            and int(pre.get("N", -1)) == self.N
            and int(pre.get("window", -1)) == self.window
            and self.rel_ext == self.window
        ):
            if not cu_seqlens.is_cuda:
                k_cpu = int(cu_seqlens.numel())
                if k_cpu < self._prev_k:
                    self.cu_pad[k_cpu : self._prev_k].fill_(self.N)
                self.cu_pad[:k_cpu].copy_(cu_seqlens)
                self._prev_k = max(k_cpu, 1)
            ref_fn = getattr(self.M, "_build_doc_meta_ref", self.M.build_doc_meta)
            ds, de, ls, s1, s2, s3 = _A11_PIPE.build_doc_meta_fast(
                cu_seqlens,
                self.N,
                self.n_floor,
                self.alpha,
                ref_fn,
                out_bufs=(
                    self.doc_start,
                    self.doc_end,
                    self.log_scale,
                    self.same1,
                    self.same2,
                    self.same3,
                ),
            )
            if ds.data_ptr() != self.doc_start.data_ptr():
                self.doc_start.copy_(ds)
                self.doc_end.copy_(de)
                self.log_scale.copy_(ls)
                self.same1.copy_(s1)
                self.same2.copy_(s2)
                self.same3.copy_(s3)
            flat_b = pre.get("flat_bounds")
            if flat_b is not None and flat_b.numel() == self._sl_bounds_len:
                self._sl_bounds_flat.copy_(flat_b)
            else:
                bdict = pre["bounds"]
                t_kv64, t_qh64 = bdict[(self.N, True, self.window, 64, 64)]
                t_kv32, t_qh32 = bdict[(self.N, True, self.window, 32, 32)]
                t_kv32_64, _ = bdict.get((self.N, True, self.window, 32, 64), (None, None))
                t_kv16_64, _ = bdict.get((self.N, True, self.window, 16, 64), (None, None))
                t_kv16_128, _ = bdict.get((self.N, True, self.window, 16, 128), (None, None))
                t_kv64_128, t_qh128 = bdict.get((self.N, True, self.window, 64, 128), (None, None))
                self._kv64.copy_(t_kv64)
                self._qh64.copy_(t_qh64)
                self._kv32.copy_(t_kv32)
                self._qh32.copy_(t_qh32)
                if t_kv32_64 is not None:
                    self._kv32_64.copy_(t_kv32_64)
                else:
                    torch.bitwise_and(self._kv32, -64, out=self._kv32_64)
                if t_kv16_64 is not None:
                    self._kv16_64.copy_(t_kv16_64)
                else:
                    _compute_bounds_into(
                        self.doc_start, self.doc_end, self.idx_long,
                        self.N, True, self.window, 16, 64, self._kv16_64, self._qh64,
                    )
                if t_kv16_128 is not None:
                    self._kv16_128.copy_(t_kv16_128)
                else:
                    torch.bitwise_and(self._kv16_64, -128, out=self._kv16_128)
                if t_kv64_128 is not None and t_qh128 is not None:
                    self._kv64_128.copy_(t_kv64_128)
                    self._qh128.copy_(t_qh128)
                else:
                    _compute_bounds_into(
                        self.doc_start, self.doc_end, self.idx_long,
                        self.N, True, self.window, 64, 128, self._kv64_128, self._qh128,
                    )

            ds_view = self.doc_start.view(self.N)
            de_view = self.doc_end.view(self.N)
            ver_s, ver_e = (
                (-2, -2)
                if (ds_view.is_inference() or de_view.is_inference())
                else (ds_view._version, de_view._version)
            )
            self.iaf._BOUNDS_CACHE.clear()
            self.iaf._BOUNDS_OWNER = (ds_view, de_view, ver_s, ver_e)
            self.iaf._BOUNDS_CACHE.update(self.bounds_buffers)
            if not far_inplace:
                rel_ext = int(pre["rel_ext"])
                far_val = _A11_PIPE.build_far_index_from_meta(
                    pre["cu_u"],
                    pre["cu_f"],
                    pre["tot"],
                    pre["far_mx"],
                    rel_ext=rel_ext,
                )
                self.iaf._BOUNDS_CACHE[("far", rel_ext)] = far_val
            # Under A3 `FAR_INPLACE`, `_far_desc` reads `cu_seqlens._a11_preseed` (`far_mx`, `tot`) ONLY
            # when `max_seqlen` (`meta[8]`) is `None`, avoiding `far_misses` and skipping when `tot == 0`.
            return (
                ds_view,
                de_view,
                self.log_scale,
                self.same1,
                self.same2,
                self.same3,
                cu_seqlens,
                None,
                None,
            )

        k = int(cu_seqlens.numel())
        if k > self.N + 1:
            raise RuntimeError(f"cu_seqlens length {k} exceeds N + 1 ({self.N + 1})")
        if k < self._prev_k:
            self.cu_pad[k : self._prev_k].fill_(self.N)
        self.cu_pad[:k].copy_(cu_seqlens)
        self._prev_k = max(k, 1)

        if self._meta_graph is not None:
            self._meta_graph.replay()
        else:
            self._run_meta_ops()

        # Fresh zero-copy Tensor wrappers ensure `_IAF._BOUNDS_OWNER` never reuses stale `_far_index` across
        # microbatches (since `CUDAGraph.replay()` mutates `doc_start` storage without incrementing `_version`),
        # while pre-inserting all static `(kv_lo, q_hi)` tile bounds avoids 16 eager bounds launches!
        ds_view = self.doc_start.view(self.N)
        de_view = self.doc_end.view(self.N)
        ver_s, ver_e = (
            (-2, -2)
            if (ds_view.is_inference() or de_view.is_inference())
            else (ds_view._version, de_view._version)
        )
        self.iaf._BOUNDS_CACHE.clear()
        self.iaf._BOUNDS_OWNER = (ds_view, de_view, ver_s, ver_e)
        self.iaf._BOUNDS_CACHE.update(self.bounds_buffers)
        return (
            ds_view,
            de_view,
            self.log_scale,
            self.same1,
            self.same2,
            self.same3,
            cu_seqlens,
            None,
            far_or_fl,
        )


def _drain_a9_all_ag(opt) -> None:
    """Drain all async Area A9 (`sr27_comm_ag` + `sr36_zero1_adam`) streams before CUDA Graph capture."""
    if opt is None:
        return
    if hasattr(opt, "finish_async_ag"):
        opt.finish_async_ag()
    ag_eng = getattr(opt, "_ag_engine", None)
    if ag_eng is not None and hasattr(ag_eng, "finish_all"):
        ag_eng.finish_all()
    z1 = getattr(opt, "zero1_adam", None)
    if z1 is not None and hasattr(z1, "wait_all_gather"):
        z1.wait_all_gather()


def _maybe_wait_a9_trunk_ag(opt) -> None:
    """Ensure any async Area A9 (`sr27_comm_ag` / `sr36_zero1_adam`) trunk parameter AllGather/unpack
    on side CUDA streams is visible on the current stream before `CUDAGraph` trunk replay, while keeping
    `Head-Last` (`_pending_head`, `head_act_pad`) in flight to overlap 100% with trunk replay."""
    if opt is None:
        return
    if getattr(opt, "use_zero1_adam", False):
        z1 = getattr(opt, "zero1_adam", None)
        if z1 is not None and hasattr(z1, "wait_all_gather"):
            z1.wait_all_gather()
    ag_eng = getattr(opt, "_ag_engine", None)
    if ag_eng is None:
        return
    if hasattr(ag_eng, "wait_muon_ready"):
        ag_eng.wait_muon_ready()
        return
    if getattr(ag_eng, "_pre_mlp_armed", False):
        ag_eng._disarm_pre_mlp_hook()
    if (
        getattr(ag_eng, "_pending_b0", False)
        or getattr(ag_eng, "_pending_b0_l0", False)
        or getattr(ag_eng, "_pending_b0_rest", False)
        or getattr(ag_eng, "_pending_b1", False)
        or getattr(ag_eng, "_pending_b2", False)
    ):
        ag_eng.wait_b2()
        ag_eng.wait_b1()
        ag_eng.wait_b0()
        ag_eng.wait_b0_l0()
        ag_eng.wait_b0_rest()
    if getattr(ag_eng, "_deferred_a6_refresh", None) is not None:
        ag_eng._flush_deferred_a6_refresh()
    ag_eng._active_attn_first = False


def _maybe_finish_a9_head_ag(opt) -> None:
    """Wait any overlapped Area A9 `Head-Last` (`lm_head` AG + `DualSurface` fold) right before `run_hidden` returns."""
    if opt is None:
        return
    ag_eng = getattr(opt, "_ag_engine", None)
    if ag_eng is not None and hasattr(ag_eng, "finish_all"):
        if not hasattr(ag_eng, "has_pending") or ag_eng.has_pending():
            ag_eng.finish_all()


def _maybe_refresh_a6_mlp_cache(M_mod, model: nn.Module, is_cuda: bool) -> None:
    """Refresh Area A6 (`sr41_mlp_packed`) in-place BF16 weight slab when present (`A6_MODE >= 2`)."""
    _a6_mlp = getattr(M_mod, "_A6_MLP", None)
    if (
        _a6_mlp is not None
        and is_cuda
        and model.training
        and int(getattr(M_mod, "A6_MODE", 0)) >= 2
        and getattr(M_mod, "ACTIVE_KERNEL_SET", "") != "v2_base"
        and not torch.is_inference_mode_enabled()
    ):
        _a6_mlp.refresh_model_mlp_cache(model)


def _stem_forward(M_mod, model, ids: torch.Tensor, same1: torch.Tensor) -> torch.Tensor:
    """Exact `Inkling2Mini.hidden` embedding + RMSNorm + SmearGate stem (`emb_drop == 0.0`)."""
    eps = model.c["eps"]
    act_dt = torch.bfloat16 if ids.is_cuda else torch.float32
    if model.surface_rows is not None and model.surface_rows.numel() > 0:
        x_emb = M_mod.LEX.embed(ids, model.embed.weight, model.surface_rows)
    else:
        x_emb = model.embed(ids)
    sr37 = getattr(M_mod, "_SR37", None)
    if sr37 is not None and sr37.use_triton(x_emb, 0):
        return sr37.embed_norm_and_smear(
            x_emb, model.embed_norm, model.smear_proj, model.smear_bias, same1, eps, act_dt
        )
    hidden_states = M_mod.rms_norm(x_emb, model.embed_norm, eps).to(act_dt)
    if model.smear_proj is not None:
        g_sm = 0.20 * torch.sigmoid(
            F.linear(hidden_states, model.smear_proj.unsqueeze(0).to(act_dt)).float() + model.smear_bias.float()
        )
        if hidden_states.shape[0] > 1:
            prev_h = F.pad(hidden_states[:-1].float() * same1, (0, 0, 1, 0))
        else:
            prev_h = torch.zeros_like(hidden_states, dtype=torch.float32)
        hidden_states = ((1.0 - g_sm) * hidden_states.float() + g_sm * prev_h).to(act_dt)
    return hidden_states


def _final_norm_forward(M_mod, model, hidden_states: torch.Tensor, normed_blocks: list[torch.Tensor]) -> torch.Tensor:
    """Exact `Inkling2Mini.hidden` final `BlockAttnRes + RMSNorm` readout."""
    eps = model.c["eps"]
    act_dt = hidden_states.dtype
    if M_mod._fused_ar(hidden_states):
        return M_mod._IAR2.block_attn_res_rms_norm(
            normed_blocks, hidden_states, model.final_input_query, model.norm, eps, act_dt
        )
    final_h = M_mod._BLOCK_AR(normed_blocks, hidden_states, model.final_input_query, eps)
    return M_mod.rms_norm_f32(final_h, model.norm, eps).to(act_dt)


def _use_a5_split(M_mod, blk, hidden_states: torch.Tensor) -> bool:
    return bool(
        hasattr(blk, "_a5_split_pre")
        and hasattr(blk, "_a5_split_post")
        and getattr(M_mod, "G2_EPILOGUE", False)
        and getattr(M_mod, "ACTIVE_KERNEL_SET", "") != "v2_base"
        and M_mod._fused_ar(hidden_states)
        and (getattr(M_mod, "grad_ckpt", _torch_ckpt) is not _torch_ckpt)
    )


_SAC_FULL_MODES = frozenset((
    "sac_full",
    "sac_v2_exact",
    "sac_v2",
    "sac_v2_pre",
    "sac_fa",
    "sac_mm_ns",
    "sac_mm",
    "sac_mm_ckpt",
    "sac_post",
    "mlp_only",
    "sac_ctx",
))
_SAC_MODE_ATTRS = ("MODE", "CKPT_MODE", "ckpt_mode", "_CKPT_MODE", "_ckpt_mode")
_SPLIT_MODES = frozenset(("split", "legacy_split", "fused_split"))


def _live_ickpt():
    if _ICKPT is not _ORIG_ICKPT:
        return _ICKPT
    return sys.modules.get("inkling_ckpt", _ICKPT)


def _inc_ickpt_stat(ic_mod, *keys: str) -> None:
    stats = getattr(ic_mod, "STATS", None)
    if isinstance(stats, dict):
        for k in keys:
            if k in stats:
                stats[k] += 1
                return


def _get_sac_mod():
    return sys.modules.get("sr43_sac_ckpt") or _SR43_SAC


def _is_stock_split_grad_ckpt(M_mod, ic_mod=None) -> bool:
    """Return True iff `M_mod.grad_ckpt` routes `Block` visits through `split_block` (rather than a custom host `sac_full` port)."""
    ic = _live_ickpt() if ic_mod is None else ic_mod
    if hasattr(ic, "_resolve_plan") or hasattr(ic, "dispatch_block"):
        return True
    gckpt = getattr(M_mod, "grad_ckpt", None)
    if gckpt is None or gckpt is _torch_ckpt:
        return False
    for holder in (ic, M_mod):
        if holder is None:
            continue
        for attr in _SAC_MODE_ATTRS:
            val = getattr(holder, attr, None)
            if isinstance(val, str):
                return val in _SPLIT_MODES
    gcode = getattr(gckpt, "__code__", None)
    if gcode is not None:
        freevars = getattr(gcode, "co_freevars", ())
        closure = getattr(gckpt, "__closure__", None) or ()
        for fname, cell in zip(freevars, closure):
            if fname in (*_SAC_MODE_ATTRS, "mode"):
                try:
                    cval = cell.cell_contents
                except ValueError:
                    continue
                if isinstance(cval, str):
                    return cval in _SPLIT_MODES
        co_names = getattr(gcode, "co_names", ())
        g_globals = getattr(gckpt, "__globals__", None)
        if isinstance(g_globals, dict):
            for gname in co_names:
                if gname in (*_SAC_MODE_ATTRS, "mode") and gname in g_globals:
                    gval = g_globals[gname]
                    if isinstance(gval, str):
                        return gval in _SPLIT_MODES
        return "split_block" in co_names
    return False


def _resolve_custom_sac_post_fn(M_mod, ic_mod=None, full_post_fn: Optional[Callable] = None) -> Optional[Callable]:
    if full_post_fn is not None:
        return full_post_fn
    ic = _live_ickpt() if ic_mod is None else ic_mod
    for holder in (ic, M_mod):
        if holder is None:
            continue
        for attr in ("_sac_post", "_sac_full_post"):
            fn = getattr(holder, attr, None)
            if callable(fn):
                return fn
    return None


def _resolve_custom_sac_pre_fn(M_mod, ic_mod=None, full_pre_fn: Optional[Callable] = None) -> Optional[Callable]:
    if full_pre_fn is not None:
        return full_pre_fn
    ic = _live_ickpt() if ic_mod is None else ic_mod
    for holder in (ic, M_mod):
        if holder is None:
            continue
        for attr in ("_sac_pre", "_sac_full_pre"):
            fn = getattr(holder, attr, None)
            if callable(fn):
                return fn
    return None


def _stripped_sac_mod(M_mod):
    """Return stripped fixed-mode `sac_full` module (`sr43_sac_ckpt` or `inkling_ckpt`) when
    `inkling_ckpt` omits `_resolve_plan` / `dispatch_block` (`#aad67c1 #33` item 5), else `None`."""
    ic_mod = _live_ickpt()
    if hasattr(ic_mod, "_resolve_plan") or hasattr(ic_mod, "dispatch_block"):
        return None
    gckpt = getattr(M_mod, "grad_ckpt", None)
    if gckpt is None or gckpt is _torch_ckpt:
        return None
    sac_mod = _get_sac_mod()
    for holder in (ic_mod, M_mod, sac_mod):
        if holder is None:
            continue
        for attr in _SAC_MODE_ATTRS:
            val = getattr(holder, attr, None)
            if isinstance(val, str) and val not in _SAC_FULL_MODES:
                return None
    gcode = getattr(gckpt, "__code__", None)
    if gcode is not None:
        freevars = getattr(gcode, "co_freevars", ())
        closure = getattr(gckpt, "__closure__", None) or ()
        for fname, cell in zip(freevars, closure):
            if fname in (*_SAC_MODE_ATTRS, "mode"):
                try:
                    cval = cell.cell_contents
                except ValueError:
                    continue
                if isinstance(cval, str) and cval not in _SAC_FULL_MODES:
                    return None
        g_globals = getattr(gckpt, "__globals__", None)
        co_names = getattr(gcode, "co_names", ())
        if isinstance(g_globals, dict):
            for gname in co_names:
                if gname in (*_SAC_MODE_ATTRS, "mode") and gname in g_globals:
                    gval = g_globals[gname]
                    if isinstance(gval, str) and gval not in _SAC_FULL_MODES:
                        return None
        if "split_block" in co_names and "sac_full_block" not in co_names and "sac_mm_ns_block" not in co_names:
            return None
    for mod in (sac_mod, ic_mod):
        if mod is not None and hasattr(mod, "sac_full_block"):
            return mod
    return None


def _set_cg_active_flags(M_mod, active: bool) -> None:
    M_mod.USE_CUDA_GRAPHS = active
    M_mod._SR63_GRAPHED_ACTIVE = active
    _clear_a10_plan_caches()


def _ckpt_supports_split_capture(
    M_mod,
    model: nn.Module,
    full_pre_fn: Optional[Callable] = None,
    full_post_fn: Optional[Callable] = None,
) -> bool:
    """Return True iff `checkpoint_loop=True` exposes full-attention pre/post split hooks for Super-Segment capture.
    Supports standard `inkling_ckpt`, `sr43_sac_ckpt`, stripped fixed-mode `sac_full` (`#aad67c1 #33` item 5),
    host custom `sac_full` (`#aad67c1 #37` item 2 via `full_post_fn` / `_sac_post`), and `A5`."""
    ic_mod = _live_ickpt()
    if _resolve_custom_sac_post_fn(M_mod, ic_mod, full_post_fn) is not None:
        return True
    if hasattr(ic_mod, "dispatch_block") or hasattr(ic_mod, "_resolve_plan"):
        if hasattr(ic_mod, "_pre") and hasattr(ic_mod, "_post"):
            return True
    stripped_sac = _stripped_sac_mod(M_mod)
    if stripped_sac is not None and (hasattr(ic_mod, "_pre") or hasattr(stripped_sac, "sac_full_attn_pre")):
        if hasattr(stripped_sac, "sac_full_attn_post") or (
            hasattr(stripped_sac, "_sac_attn_post_and_residual")
            and hasattr(stripped_sac, "_sac_mlp_norm")
            and hasattr(stripped_sac, "_sac_mlp_sac_mm_exec")
        ):
            return True
    sac_mod = _get_sac_mod()
    if sac_mod is not None and hasattr(sac_mod, "sac_full_attn_pre") and hasattr(sac_mod, "sac_full_attn_post"):
        return True
    layers = getattr(model, "layers", ())
    if (
        layers
        and all(hasattr(b, "_a5_split_pre") and hasattr(b, "_a5_split_post") for b in layers)
        and getattr(M_mod, "G2_EPILOGUE", False)
    ):
        return True
    if hasattr(ic_mod, "_pre") and hasattr(ic_mod, "_post") and _is_stock_split_grad_ckpt(M_mod, ic_mod):
        return True
    return False


def _sliding_block_step(
    M_mod,
    blk,
    hidden_states: torch.Tensor,
    normed_blocks: list[torch.Tensor],
    meta: tuple,
    use_ckpt: bool,
    sliding_fn: Optional[Callable] = None,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Run one sliding `Block` identically to `Inkling2Mini.hidden` (`use_ckpt=False`, `A5`, `A10`, or host `sac_full`)."""
    ic_mod = _live_ickpt()
    eff_ckpt = use_ckpt
    if use_ckpt and hasattr(ic_mod, "_resolve_plan") and sliding_fn is None:
        plan = ic_mod._resolve_plan(M_mod, blk, hidden_states, None)
        idx = int(getattr(blk, "layer_idx", -1))
        if 0 <= idx < len(plan) and plan[idx] == "direct":
            eff_ckpt = False
            _inc_ickpt_stat(ic_mod, "direct_visits")
    if eff_ckpt:
        if sliding_fn is not None:
            _inc_ickpt_stat(ic_mod, "custom_visits", "split_visits")
            new_h, nbr = sliding_fn(M_mod, blk, hidden_states, normed_blocks, None, meta)
        elif hasattr(ic_mod, "dispatch_block"):
            new_h, nbr = ic_mod.dispatch_block(M_mod, blk, hidden_states, normed_blocks, None, meta)
        elif (_stripped_sac := _stripped_sac_mod(M_mod)) is not None:
            _inc_ickpt_stat(ic_mod, "custom_visits", "split_visits")
            new_h, nbr = _stripped_sac.sac_full_block(M_mod, blk, hidden_states, normed_blocks, None, meta)
        elif _use_a5_split(M_mod, blk, hidden_states):
            _inc_ickpt_stat(ic_mod, "split_visits")
            iar2 = getattr(M_mod, "_IAR2", None)
            use_g8 = bool(
                getattr(M_mod, "G8_ACCUM", False)
                and iar2 is not None
                and getattr(M_mod, "_SLIDE_PRE", None) is not getattr(M_mod, "_sliding_attn_pre", None)
            )
            tap_h = iar2.G8Tap() if use_g8 else None
            tap_q = iar2.G8Tap() if use_g8 else None
            q, k, v, rel_states, sinks, q_in = _torch_ckpt(
                blk._a5_split_pre, hidden_states, normed_blocks, meta, tap_h, tap_q,
                use_reentrant=False, preserve_rng_state=False,
            )
            attn_out = M_mod._attn_call(blk, q, k, v, rel_states, sinks, meta)
            q_g = iar2.g8_tap(q_in, tap_q) if use_g8 else q_in
            br_g = iar2.g8_tap(hidden_states, tap_h) if use_g8 else hidden_states
            new_h, nbr = _torch_ckpt(
                blk._a5_split_post, attn_out, q_g, br_g, normed_blocks, meta, use_g8,
                use_reentrant=False, preserve_rng_state=False,
            )
        elif not _is_stock_split_grad_ckpt(M_mod, ic_mod) and getattr(M_mod, "grad_ckpt", _torch_ckpt) is not _torch_ckpt:
            _inc_ickpt_stat(ic_mod, "custom_visits", "split_visits")
            new_h, nbr = M_mod.grad_ckpt(blk, hidden_states, normed_blocks, None, meta, use_reentrant=False)
        else:
            _inc_ickpt_stat(ic_mod, "split_visits")
            q, k, v, rel_states, sinks, q_in = _torch_ckpt(
                ic_mod._pre, M_mod, blk, hidden_states, normed_blocks, None, meta,
                use_reentrant=False, preserve_rng_state=False,
            )
            attn_out = ic_mod._attn(M_mod, blk, q, k, v, rel_states, sinks, meta)
            new_h, nbr = _torch_ckpt(
                ic_mod._post, M_mod, blk, attn_out, q_in, hidden_states, normed_blocks, None, meta,
                use_reentrant=False, preserve_rng_state=False,
            )
    else:
        new_h, nbr = blk(hidden_states, normed_blocks, None, meta)
    if nbr is not None:
        normed_blocks = [*normed_blocks, nbr]
    return new_h, normed_blocks


def _resolve_ckpt_layer_mode(ic_mod, M_mod, blk, hidden_states: torch.Tensor) -> str:
    if hasattr(ic_mod, "_resolve_plan"):
        plan = ic_mod._resolve_plan(M_mod, blk, hidden_states, None)
        idx = int(getattr(blk, "layer_idx", -1))
        if 0 <= idx < len(plan):
            return str(plan[idx])
    return "fused_split"


def _full_block_pre(
    M_mod,
    blk,
    hidden_states: torch.Tensor,
    normed_blocks: list[torch.Tensor],
    meta: tuple,
    use_ckpt: bool,
    full_pre_fn: Optional[Callable] = None,
    full_post_fn: Optional[Callable] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact pre-attention half of a full-attention `Block` (`model.py:1094-1120`, `A5`, `A10` SAC, or host `sac_full`)."""
    ic_mod = _live_ickpt()
    eff_ckpt = use_ckpt
    lmode = "fused_split"
    custom_pre = _resolve_custom_sac_pre_fn(M_mod, ic_mod, full_pre_fn)
    custom_post = _resolve_custom_sac_post_fn(M_mod, ic_mod, full_post_fn)
    if use_ckpt and custom_pre is None and custom_post is None:
        lmode = _resolve_ckpt_layer_mode(ic_mod, M_mod, blk, hidden_states)
        if lmode == "direct":
            eff_ckpt = False
            _inc_ickpt_stat(ic_mod, "direct_visits")
    if eff_ckpt:
        if custom_pre is not None:
            _inc_ickpt_stat(ic_mod, "custom_visits", "split_visits")
            return custom_pre(M_mod, blk, hidden_states, normed_blocks, None, meta)
        if custom_post is not None:
            # Host `sac_full` (`#aad67c1 #37` item 2) runs zero-replay pre-attention directly (no `_torch_ckpt` wrapper).
            _inc_ickpt_stat(ic_mod, "custom_visits", "split_visits")
            eff_ckpt = False
    if eff_ckpt:
        if (lmode in _SAC_FULL_MODES or lmode not in ("fused_split", "legacy_split")) and not _use_a5_split(
            M_mod, blk, hidden_states
        ):
            for _sac_mod in (sys.modules.get("sr43_sac_ckpt"), _SR43_SAC, ic_mod):
                if _sac_mod is not None and hasattr(_sac_mod, "sac_full_attn_pre"):
                    _inc_ickpt_stat(ic_mod, "custom_visits")
                    return _sac_mod.sac_full_attn_pre(M_mod, blk, hidden_states, normed_blocks, None, meta, mode=lmode)
        if (_stripped_sac := _stripped_sac_mod(M_mod)) is not None:
            _inc_ickpt_stat(ic_mod, "custom_visits", "split_visits")
            sac_stats = getattr(_stripped_sac, "SAC_STATS", None)
            if isinstance(sac_stats, dict) and "sac_full_visits" in sac_stats:
                sac_stats["sac_full_visits"] += 1
            if hasattr(_stripped_sac, "sac_full_attn_pre"):
                return _stripped_sac.sac_full_attn_pre(
                    M_mod, blk, hidden_states, normed_blocks, None, meta, mode="sac_full"
                )
            return ic_mod._pre(M_mod, blk, hidden_states, normed_blocks, None, meta)
        _inc_ickpt_stat(ic_mod, "split_visits")
        if _use_a5_split(M_mod, blk, hidden_states):
            return _torch_ckpt(
                blk._a5_split_pre, hidden_states, normed_blocks, meta, None, None,
                use_reentrant=False, preserve_rng_state=False,
            )
        pre_fn = ic_mod._pre_legacy if (lmode == "legacy_split" and hasattr(ic_mod, "_pre_legacy")) else ic_mod._pre
        return _torch_ckpt(
            pre_fn, M_mod, blk, hidden_states, normed_blocks, None, meta,
            use_reentrant=False, preserve_rng_state=False,
        )
    _, _, log_scale, same1, same2, same3, _, _, _ = meta
    dtype = hidden_states.dtype
    if M_mod._fused_ar(hidden_states):
        q_in, k_in, v_in = M_mod._IAR2.block_attn_res_rms_norm_3way(
            normed_blocks, hidden_states, blk.attn_res_query,
            blk.q_input_layernorm, blk.k_input_layernorm, blk.v_input_layernorm, blk.eps, dtype,
        )
    else:
        if blk.attn_res_query is None:
            qh = kh = vh = hidden_states
        else:
            qh, kh, vh = M_mod._BLOCK_AR(normed_blocks, hidden_states, blk.attn_res_query, blk.eps)
        q_in = M_mod.rms_norm_f32(qh, blk.q_input_layernorm, blk.eps).to(dtype)
        k_in = M_mod.rms_norm_f32(kh, blk.k_input_layernorm, blk.eps).to(dtype)
        v_in = M_mod.rms_norm_f32(vh, blk.v_input_layernorm, blk.eps).to(dtype)
    q, k, v, rel_states, sinks = M_mod._FULL_PRE(
        q_in, k_in, v_in,
        blk.q_proj.weight, blk.q_scale,
        blk.k_proj.weight, blk.k_sconv_static, blk.k_sconv_proj.weight,
        blk.v_proj.weight, blk.v_sconv_static, blk.v_sconv_proj.weight,
        blk.sink_proj.weight, blk.rel_linear.weight, blk.rel_scale,
        log_scale, same1, same2, same3,
        blk.H, blk.KV, blk.hd, blk.d_rel, blk.qk_clip, blk.rel_clip, blk.eps,
    )
    return q, k, v, rel_states, sinks, q_in


def _full_block_post(
    M_mod,
    blk,
    attn_out: torch.Tensor,
    q_in: torch.Tensor,
    hidden_states: torch.Tensor,
    normed_blocks: list[torch.Tensor],
    meta: tuple,
    use_ckpt: bool,
    full_post_fn: Optional[Callable] = None,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Exact post-attention half of a full-attention `Block` (`model.py:1124-1159`, `A5`, `A10` SAC, or host `sac_full`)."""
    ic_mod = _live_ickpt()
    eff_ckpt = use_ckpt
    lmode = "fused_split"
    custom_post = _resolve_custom_sac_post_fn(M_mod, ic_mod, full_post_fn)
    if use_ckpt and custom_post is None:
        lmode = _resolve_ckpt_layer_mode(ic_mod, M_mod, blk, hidden_states)
        if lmode == "direct":
            eff_ckpt = False
    if eff_ckpt:
        if custom_post is not None:
            new_h, nbr = custom_post(
                M_mod, blk, attn_out, q_in, hidden_states, normed_blocks, None, meta
            )
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            return new_h, normed_blocks
        _sac_mod = None
        if (lmode in _SAC_FULL_MODES or lmode not in ("fused_split", "legacy_split")) and not _use_a5_split(
            M_mod, blk, hidden_states
        ):
            for _cand in (sys.modules.get("sr43_sac_ckpt"), _SR43_SAC, ic_mod):
                if _cand is not None and hasattr(_cand, "sac_full_attn_post"):
                    _sac_mod = _cand
                    break
        _stripped_sac = _stripped_sac_mod(M_mod) if _sac_mod is None else None
        if _sac_mod is not None:
            new_h, nbr = _sac_mod.sac_full_attn_post(
                M_mod, blk, attn_out, q_in, hidden_states, normed_blocks, None, meta, mode=lmode
            )
        elif _stripped_sac is not None and hasattr(_stripped_sac, "sac_full_attn_post"):
            new_h, nbr = _stripped_sac.sac_full_attn_post(
                M_mod, blk, attn_out, q_in, hidden_states, normed_blocks, None, meta, mode="sac_full"
            )
        elif (
            _stripped_sac is not None
            and hasattr(_stripped_sac, "_sac_attn_post_and_residual")
            and hasattr(_stripped_sac, "_sac_mlp_norm")
            and hasattr(_stripped_sac, "_sac_mlp_sac_mm_exec")
        ):
            _, _, _, same1, same2, same3, _, _, _ = meta
            dtype = hidden_states.dtype
            fused = M_mod._fused_ar(hidden_states)
            apar = _stripped_sac._sac_attn_post_and_residual
            mnorm = _stripped_sac._sac_mlp_norm
            smm = _stripped_sac._sac_mlp_sac_mm_exec
            apar_kw = {"save_sc": True} if "save_sc" in getattr(getattr(apar, "__code__", None), "co_varnames", ()) else {}
            smm_kw = {"save_sc": True} if "save_sc" in getattr(getattr(smm, "__code__", None), "co_varnames", ()) else {}
            residual, mlp_blocks, nbr = apar(
                M_mod, blk, attn_out, q_in, hidden_states, normed_blocks, same1, same2, same3, dtype, fused, **apar_kw
            )
            m_h = mnorm(M_mod, blk, mlp_blocks, residual, None, dtype, fused)
            new_h = smm(M_mod, blk, m_h, residual, same1, same2, same3, dtype, **smm_kw)
        elif _use_a5_split(M_mod, blk, hidden_states):
            new_h, nbr = _torch_ckpt(
                blk._a5_split_post, attn_out, q_in, hidden_states, normed_blocks, meta, False,
                use_reentrant=False, preserve_rng_state=False,
            )
        elif _is_stock_split_grad_ckpt(M_mod, ic_mod):
            post_fn = ic_mod._post_legacy if (lmode == "legacy_split" and hasattr(ic_mod, "_post_legacy")) else ic_mod._post
            new_h, nbr = _torch_ckpt(
                post_fn, M_mod, blk, attn_out, q_in, hidden_states, normed_blocks, None, meta,
                use_reentrant=False, preserve_rng_state=False,
            )
        else:
            raise ValueError(
                "sr63_cuda_graphs: custom non-split M.grad_ckpt requires `full_post_fn` (or `inkling_ckpt._sac_post` / "
                "`sac_full_attn_post`) for full-attention Super-Segment capture"
            )
    else:
        _, _, _, same1, same2, same3, _, _, _ = meta
        dtype = hidden_states.dtype
        block_residual = hidden_states
        fused = M_mod._fused_ar(hidden_states)
        if (
            fused
            and getattr(M_mod, "G2_EPILOGUE", False)
            and hasattr(M_mod, "_ATTN_POST_RES")
            and hasattr(M_mod, "_MLP_POST_RES")
        ):
            mlp_dt = torch.bfloat16 if hidden_states.is_cuda else dtype
            g8 = bool(getattr(M_mod, "_G8_LIVE", False))
            g2k = bool(
                getattr(M_mod, "G2_KERNEL", False)
                and getattr(M_mod, "static_sconv_res", None) is not None
                and dtype in (torch.bfloat16, torch.float32)
                and getattr(blk, "post_attn_scale", None) is not None
                and getattr(blk, "post_mlp_scale", None) is not None
                and hasattr(M_mod, "_ATTN_POST_RES_K")
                and hasattr(M_mod, "_MLP_POST_RES_K")
            )
            g2_bwd2 = int(getattr(M_mod, "G2_BWD2", 0))
            if blk.is_block_boundary:
                if (
                    g2k
                    and getattr(M_mod, "G2_BOUNDARY", False)
                    and g2_bwd2 >= 2
                    and getattr(M_mod, "static_sconv_scale", None) is not None
                    and hasattr(M_mod, "_ATTN_POST_SCALE_K")
                ):
                    residual = M_mod._ATTN_POST_SCALE_K(
                        attn_out, q_in, blk.o_gate_proj.weight, blk.o_proj.weight,
                        blk.post_attn_sconv, same1, same2, same3, blk.post_attn_scale,
                    )
                else:
                    residual = M_mod._ATTN_POST(
                        attn_out, q_in, blk.o_gate_proj.weight, blk.o_proj.weight,
                        blk.post_attn_sconv, same1, same2, same3, blk.post_attn_scale,
                    )
                normed_br = M_mod._IAR2.unweighted_rms_norm_bf16(block_residual, blk.eps, dtype)
                if g8 and hasattr(M_mod._IAR2, "g8_sink"):
                    normed_br = M_mod._IAR2.g8_sink(normed_br)
                mlp_blocks = [*normed_blocks, normed_br]
            elif g2k:
                residual = M_mod._ATTN_POST_RES_K(
                    attn_out, q_in, blk.o_gate_proj.weight, blk.o_proj.weight,
                    blk.post_attn_sconv, same1, same2, same3, blk.post_attn_scale, block_residual, g2_bwd2,
                )
                normed_br = None
                mlp_blocks = normed_blocks
            else:
                residual = M_mod._ATTN_POST_RES(
                    attn_out, q_in, blk.o_gate_proj.weight, blk.o_proj.weight,
                    blk.post_attn_sconv, same1, same2, same3, blk.post_attn_scale, block_residual,
                )
                normed_br = None
                mlp_blocks = normed_blocks
            tap_r = M_mod._IAR2.G8Tap() if g8 else None
            m_h = M_mod._IAR2.block_attn_res_rms_norm(
                mlp_blocks, residual, blk.mlp_res_query, blk.post_attention_layernorm, blk.eps, mlp_dt,
                dp_tap=tap_r,
            )
            if g8:
                residual = M_mod._IAR2.g8_tap(residual, tap_r)
            if g2k:
                new_h = M_mod._MLP_POST_RES_K(
                    m_h, blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight,
                    blk.post_mlp_sconv, same1, same2, same3, blk.gate_cap, blk.up_cap, blk.post_mlp_scale,
                    residual, dtype, g2_bwd2,
                )
            else:
                new_h = M_mod._MLP_POST_RES(
                    m_h, blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight,
                    blk.post_mlp_sconv, same1, same2, same3, blk.gate_cap, blk.up_cap, blk.post_mlp_scale,
                    residual, dtype,
                )
            nbr = normed_br
        else:
            a_f32 = M_mod._ATTN_POST(
                attn_out, q_in, blk.o_gate_proj.weight, blk.o_proj.weight,
                blk.post_attn_sconv, same1, same2, same3, blk.post_attn_scale,
            )
            if blk.is_block_boundary:
                if fused:
                    normed_br = M_mod._IAR2.unweighted_rms_norm_bf16(block_residual, blk.eps, dtype)
                else:
                    normed_br = M_mod.unweighted_rms_norm_f32(block_residual, blk.eps).to(dtype)
                mlp_blocks = [*normed_blocks, normed_br]
                residual = a_f32
            else:
                normed_br = None
                mlp_blocks = normed_blocks
                residual = block_residual.float() + a_f32

            if fused:
                m_h = M_mod._IAR2.block_attn_res_rms_norm(
                    mlp_blocks, residual, blk.mlp_res_query, blk.post_attention_layernorm, blk.eps, torch.bfloat16
                )
                m_f32 = M_mod._MLP_POST_NORMED(
                    m_h, blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight,
                    blk.post_mlp_sconv, same1, same2, same3, blk.gate_cap, blk.up_cap, blk.post_mlp_scale,
                )
                new_h, nbr = (residual + m_f32).to(dtype), normed_br
            else:
                m_in = M_mod._BLOCK_AR(mlp_blocks, residual, blk.mlp_res_query, blk.eps)
                m_f32 = M_mod._MLP_POST(
                    m_in, blk.post_attention_layernorm,
                    blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight,
                    blk.post_mlp_sconv, same1, same2, same3, blk.gate_cap, blk.up_cap, blk.eps,
                    blk.post_mlp_scale,
                )
                new_h, nbr = (residual + m_f32).to(dtype), normed_br
    if nbr is not None:
        normed_blocks = [*normed_blocks, nbr]
    return new_h, normed_blocks


def build_super_segment_callables(
    M_mod,
    model,
    static_meta: tuple,
    use_ckpt: bool,
    sliding_fn: Optional[Callable] = None,
    full_pre_fn: Optional[Callable] = None,
    full_post_fn: Optional[Callable] = None,
) -> tuple[list[int], list[Callable]]:
    """Decompose `Inkling2Mini.hidden` into `K + 1` static-shape Super-Segments split ONLY at `K` varlen full-attn calls."""
    layers = list(model.layers)
    full_indices = [i for i, blk in enumerate(layers) if not blk.is_sliding]
    K = len(full_indices)

    if K == 0:
        def seg_all(_anchor: torch.Tensor, ids: torch.Tensor) -> tuple[torch.Tensor]:
            h = _stem_forward(M_mod, model, ids, static_meta[3])
            nbs: list[torch.Tensor] = []
            for blk in layers:
                h, nbs = _sliding_block_step(M_mod, blk, h, nbs, static_meta, use_ckpt, sliding_fn=sliding_fn)
            out_h = _final_norm_forward(M_mod, model, h, nbs)
            return (out_h,)

        return full_indices, [seg_all]

    callables: list[Callable] = []
    f0 = full_indices[0]
    sl_0 = layers[:f0]
    blk_f0 = layers[f0]

    def seg_first(_anchor: torch.Tensor, ids: torch.Tensor) -> tuple[torch.Tensor, ...]:
        h = _stem_forward(M_mod, model, ids, static_meta[3])
        nbs: list[torch.Tensor] = []
        for blk in sl_0:
            h, nbs = _sliding_block_step(M_mod, blk, h, nbs, static_meta, use_ckpt, sliding_fn=sliding_fn)
        q, k, v, rel_states, sinks, q_in = _full_block_pre(
            M_mod, blk_f0, h, nbs, static_meta, use_ckpt, full_pre_fn=full_pre_fn, full_post_fn=full_post_fn
        )
        return (q, k, v, rel_states, sinks, q_in, h, *nbs)

    callables.append(seg_first)

    for j in range(K - 1):
        fj = full_indices[j]
        fj_next = full_indices[j + 1]
        blk_prev = layers[fj]
        sl_mid = layers[fj + 1 : fj_next]
        blk_next = layers[fj_next]

        def _make_mid(bp=blk_prev, sm=sl_mid, bn=blk_next):
            def seg_mid(attn_out: torch.Tensor, q_in: torch.Tensor, h: torch.Tensor, *nbs_in: torch.Tensor) -> tuple[torch.Tensor, ...]:
                n_in_nbs = len(nbs_in)
                nbs = list(nbs_in)
                h2, nbs = _full_block_post(M_mod, bp, attn_out, q_in, h, nbs, static_meta, use_ckpt, full_post_fn=full_post_fn)
                for blk in sm:
                    h2, nbs = _sliding_block_step(M_mod, blk, h2, nbs, static_meta, use_ckpt, sliding_fn=sliding_fn)
                q, k, v, rel_states, sinks, q_in_next = _full_block_pre(
                    M_mod, bn, h2, nbs, static_meta, use_ckpt, full_pre_fn=full_pre_fn, full_post_fn=full_post_fn
                )
                new_nbs = nbs[n_in_nbs:]
                return (q, k, v, rel_states, sinks, q_in_next, h2, *new_nbs)

            return seg_mid

        callables.append(_make_mid())

    f_last = full_indices[-1]
    blk_last = layers[f_last]
    sl_tail = layers[f_last + 1 :]

    def seg_last(attn_out: torch.Tensor, q_in: torch.Tensor, h: torch.Tensor, *nbs_in: torch.Tensor) -> tuple[torch.Tensor]:
        nbs = list(nbs_in)
        h2, nbs = _full_block_post(M_mod, blk_last, attn_out, q_in, h, nbs, static_meta, use_ckpt, full_post_fn=full_post_fn)
        for blk in sl_tail:
            h2, nbs = _sliding_block_step(M_mod, blk, h2, nbs, static_meta, use_ckpt, sliding_fn=sliding_fn)
        out_h = _final_norm_forward(M_mod, model, h2, nbs)
        return (out_h,)

    callables.append(seg_last)
    return full_indices, callables


class _CpuMockGraph:
    """CPU replay stand-in so `GraphedTrunkEngine.capture(_dryrun_cpu_capture=True)` is 100% CPU unit-testable."""

    def __init__(self) -> None:
        self._fn: Optional[Callable[[], None]] = None

    def replay(self) -> None:
        if self._fn is not None:
            self._fn()

    def reset(self) -> None:
        self._fn = None


class _CapturedSegment:
    """Holds static I/O surfaces, parameter grad accumulator views, and `fwd`/`bwd` `CUDAGraph`s for one Super-Segment."""

    def __init__(
        self,
        fn: Callable,
        static_inputs: tuple[torch.Tensor, ...],
        use_cuda_graph: bool = True,
    ):
        self.fn = fn
        self.static_inputs = static_inputs
        self.fwd_graph = torch.cuda.CUDAGraph() if use_cuda_graph else _CpuMockGraph()
        self.bwd_graph = torch.cuda.CUDAGraph() if use_cuda_graph else _CpuMockGraph()
        self.static_outputs: tuple[torch.Tensor, ...] = ()
        self.static_grad_outputs: tuple[Optional[torch.Tensor], ...] = ()
        self.static_grad_inputs: tuple[Optional[torch.Tensor], ...] = ()
        self.active_params: tuple[nn.Parameter, ...] = ()
        self.active_grad_views: list[torch.Tensor] = []
        self.final_params: tuple[nn.Parameter, ...] = ()
        self.wrapped_fn: Optional[Callable] = None


def _wrap_captured_segment(seg: _CapturedSegment, clear_in_flight_cb: Optional[Callable[[], None]] = None) -> Callable:
    static_inputs = seg.static_inputs
    n_in = len(static_inputs)
    fwd_graph = seg.fwd_graph
    bwd_graph = seg.bwd_graph
    static_outputs = seg.static_outputs
    static_grad_outputs = seg.static_grad_outputs
    static_grad_inputs = seg.static_grad_inputs
    final_params = seg.final_params
    float_in_idx = tuple(i for i in range(n_in) if static_inputs[i].is_floating_point() and static_inputs[i].numel() > 0)
    int_in_idx = tuple(i for i in range(n_in) if not static_inputs[i].is_floating_point())

    class _GraphedSuperSegment(torch.autograd.Function):
        @staticmethod
        def forward(ctx, *inputs: torch.Tensor) -> tuple[torch.Tensor, ...]:
            if len(inputs) != n_in:
                raise RuntimeError(f"_GraphedSuperSegment input count mismatch: got {len(inputs)}, expected {n_in}")
            for i in int_in_idx:
                if static_inputs[i].data_ptr() != inputs[i].data_ptr():
                    static_inputs[i].copy_(inputs[i])
            if float_in_idx:
                dsts = [static_inputs[i] for i in float_in_idx if static_inputs[i].data_ptr() != inputs[i].data_ptr()]
                srcs = [inputs[i] for i in float_in_idx if static_inputs[i].data_ptr() != inputs[i].data_ptr()]
                if len(dsts) == 1:
                    dsts[0].copy_(srcs[0])
                elif dsts:
                    torch._foreach_copy_(dsts, srcs)
            fwd_graph.replay()
            return tuple(o.detach() for o in static_outputs)

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx, *grads: torch.Tensor) -> tuple[Optional[torch.Tensor], ...]:
            try:
                dsts = []
                srcs = []
                for g_buf, g_in in zip(static_grad_outputs, grads):
                    if g_buf is not None and g_in is not None and g_buf.data_ptr() != g_in.data_ptr():
                        dsts.append(g_buf)
                        srcs.append(g_in)
                if len(dsts) == 1:
                    dsts[0].copy_(srcs[0])
                elif dsts:
                    torch._foreach_copy_(dsts, srcs)
                bwd_graph.replay()
                for p in final_params:
                    hooks = getattr(p, "_post_accumulate_grad_hooks", None)
                    if hooks:
                        for hook_fn in tuple(hooks.values()):
                            hook_fn(p)
                return tuple(gi.detach() if gi is not None else None for gi in static_grad_inputs)
            finally:
                if clear_in_flight_cb is not None:
                    clear_in_flight_cb()

    def _run(*inputs: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return _GraphedSuperSegment.apply(*inputs)

    return _run


class GraphedTrunkEngine:
    """Manages Super-Segment `CUDAGraph` capture, permanent FP32 `muon_params` grad slab, and runtime replay."""

    def __init__(
        self,
        M_mod,
        model: nn.Module,
        opt,
        N_micro: int,
        eos_id: int,
        sliding_fn: Optional[Callable] = None,
        full_pre_fn: Optional[Callable] = None,
        full_post_fn: Optional[Callable] = None,
    ):
        self.M = M_mod
        self.model = model
        self.opt = opt
        self.captured_N = int(N_micro)
        self.eos_id = int(eos_id)
        self.device = next(model.parameters()).device
        self.use_ckpt = bool(model.c.get("checkpoint_loop", True))
        self.ready = False
        self.in_flight = False

        # Bind permanent flat FP32 `.grad` buffer for `opt.muon_params` (matching `opt.adam_flat_buf` for `adam_params`).
        # `opt.zero_grads()` becomes a single GPU `memset` (`muon_grad_flat_buf.zero_()`) instead of 240+ per-step
        # `p.grad = None` frees & re-allocations, and allows `torch._foreach_add_` inside `bwd_graph` across `n_micro`.
        self.muon_params: list[nn.Parameter] = list(opt.muon_params)
        muon_numel = sum(p.numel() for p in self.muon_params)
        self.muon_grad_flat_buf = torch.zeros(muon_numel, dtype=torch.float32, device=self.device)
        self.muon_grad_views: list[torch.Tensor] = []
        off = 0
        for p in self.muon_params:
            n = p.numel()
            gv = self.muon_grad_flat_buf[off : off + n].view_as(p)
            self.muon_grad_views.append(gv)
            p.grad = gv
            off += n

        self._param_grad_map: dict[int, torch.Tensor] = {}
        for p, gv in zip(self.muon_params, self.muon_grad_views):
            self._param_grad_map[id(p)] = gv
        z1 = getattr(opt, "zero1_adam", None) if getattr(opt, "use_zero1_adam", False) else None
        if z1 is not None:
            self._param_grad_map[id(opt.emb)] = z1.emb_g_view
            opt.emb.grad = z1.emb_g_view
            for p, fv in zip(opt.non_2d, z1._non2d_grad_views):
                self._param_grad_map[id(p)] = fv
                p.grad = fv
        else:
            for p, fv in zip(opt.adam_params, opt._adam_flat_views):
                self._param_grad_map[id(p)] = fv
                p.grad = fv
        self._saved_ag_defer_mlp: Optional[bool] = None

        self._patch_optimizer_zero_grads(opt)

        self.meta_engine = StaticTrunkMeta(
            M_mod,
            N=self.captured_N,
            n_floor=int(model.c["log_scaling_n_floor"]),
            alpha=float(model.c["log_scaling_alpha"]),
            window=int(model.c["sliding_window_size"]),
            rel_ext=int(model.c["rel_extent"]),
            device=self.device,
        )
        self.full_indices, self.raw_callables = build_super_segment_callables(
            M_mod,
            model,
            self.meta_engine.static_meta_tuple,
            self.use_ckpt,
            sliding_fn=sliding_fn,
            full_pre_fn=full_pre_fn,
            full_post_fn=full_post_fn,
        )
        self._anchor = torch.empty(0, dtype=torch.float32, device=self.device, requires_grad=True)
        self.segments: list[_CapturedSegment] = []
        self.mempool = torch.cuda.graph_pool_handle() if self.device.type == "cuda" else None

    def _patch_optimizer_zero_grads(self, opt) -> None:
        if getattr(opt, "_sr63_patched_zero_grads", False):
            return
        muon_buf = self.muon_grad_flat_buf
        muon_views = self.muon_grad_views
        muon_params = self.muon_params

        @torch.no_grad()
        def _zero_grads_graphed():
            muon_buf.zero_()
            for gv, p in zip(muon_views, muon_params):
                if p.grad is not gv:
                    p.grad = gv
            if getattr(opt, "use_zero1_adam", False) and getattr(opt, "zero1_adam", None) is not None:
                opt.zero1_adam.zero_grads()
            else:
                opt.adam_flat_buf.zero_()
                for fv, p in zip(opt._adam_flat_views, opt.adam_params):
                    if p.grad is not fv:
                        p.grad = fv

        opt._orig_zero_grads = opt.zero_grads
        opt.zero_grads = _zero_grads_graphed
        opt._sr63_patched_zero_grads = True
        opt.zero_grads()

    def _clear_in_flight(self) -> None:
        self.in_flight = False

    def _sync_a5_g8_flag(self) -> None:
        ic_mod = _live_ickpt()
        if hasattr(self.M, "install_a10_g8_bridge") and callable(self.M.install_a10_g8_bridge):
            self.M.install_a10_g8_bridge()
        if self.use_ckpt and hasattr(ic_mod, "install_a10_g8_bridge") and callable(ic_mod.install_a10_g8_bridge):
            ic_mod.install_a10_g8_bridge()
        if hasattr(self.M, "_G8_LIVE"):
            self.M._G8_LIVE = bool(
                getattr(self.M, "G8_ACCUM", False)
                and torch.is_grad_enabled()
                and not self.use_ckpt
                and getattr(self.M, "_IAR2", None) is not None
                and getattr(self.M, "_SLIDE_PRE", None) is not getattr(self.M, "_sliding_attn_pre", None)
            )

    def run_eager_segments(
        self,
        ids: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int = 0,
        prebuilt_meta: Optional[tuple] = None,
    ) -> torch.Tensor:
        """Execute the exact Super-Segment decomposition eagerly (used by CPU `fp32` unit tests & verification)."""
        _maybe_wait_a9_trunk_ag(self.opt)
        _maybe_refresh_a6_mlp_cache(self.M, self.model, ids.is_cuda)
        self._sync_a5_g8_flag()
        meta_full = self.meta_engine.refresh(cu_seqlens, max_seqlen=max_seqlen, prebuilt_meta=prebuilt_meta)
        K = len(self.full_indices)
        if K == 0:
            (out_h,) = self.raw_callables[0](self._anchor, ids)
            _maybe_finish_a9_head_ag(self.opt)
            return out_h
        outs = self.raw_callables[0](self._anchor, ids)
        all_nbs = list(outs[7:])
        for j, fi in enumerate(self.full_indices):
            q, k, v, rel_states, sinks, q_in, h = outs[:7]
            blk_f = self.model.layers[fi]
            attn_out = self.M._attn_call(blk_f, q, k, v, rel_states, sinks, meta_full)
            outs = self.raw_callables[j + 1](attn_out, q_in, h, *all_nbs)
            if j + 1 < K:
                all_nbs.extend(outs[7:])
        _maybe_finish_a9_head_ag(self.opt)
        return outs[0]

    def capture(
        self,
        sample_ids_1d: torch.Tensor,
        sample_cu: Optional[torch.Tensor] = None,
        warmup_iters: int = 2,
        _dryrun_cpu_capture: bool = False,
    ) -> None:
        """Capture `meta_prep_graph` and all `K + 1` trunk Super-Segments (`fwd 0..K`, then `bwd K..0`)."""
        is_cuda = self.device.type == "cuda"
        if not is_cuda and not _dryrun_cpu_capture:
            raise RuntimeError("GraphedTrunkEngine.capture requires a CUDA device")
        if int(sample_ids_1d.numel()) != self.captured_N:
            raise ValueError(f"sample_ids_1d numel {sample_ids_1d.numel()} != captured_N {self.captured_N}")
        if int(self.model.c.get("loop_num_passes", 1)) != 1:
            raise RuntimeError("GraphedTrunkEngine supports single-pass Inkling 2 Mini (`loop_num_passes == 1`)")
        if float(getattr(self.model, "emb_drop_p", 0.0)) != 0.0:
            raise RuntimeError("GraphedTrunkEngine requires `emb_drop == 0.0` (zero trunk RNG)")

        cpu_rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state(self.device) if is_cuda else None
        was_training = self.model.training
        self.model.train()

        try:
            _drain_a9_all_ag(self.opt)
            ag_eng = getattr(self.opt, "_ag_engine", None)
            if ag_eng is not None and hasattr(ag_eng, "_defer_mlp_ag"):
                self._saved_ag_defer_mlp = bool(ag_eng._defer_mlp_ag)
                ag_eng._defer_mlp_ag = False
            _maybe_refresh_a6_mlp_cache(self.M, self.model, is_cuda or _dryrun_cpu_capture)
            self._sync_a5_g8_flag()
            if is_cuda:
                torch.cuda.synchronize(self.device)
                gc.collect()
                torch.cuda.empty_cache()
            capture_stream = torch.cuda.Stream(device=self.device) if is_cuda else None

            sample_mx = 0
            if sample_cu is None:
                sample_cu, sample_mx_raw = self.M.doc_boundaries(sample_ids_1d.view(1, self.captured_N), self.eos_id)
                sample_mx = int(sample_mx_raw)
            elif isinstance(sample_cu, tuple):
                sample_mx = int(sample_cu[1]) if len(sample_cu) > 1 else 0
                sample_cu = sample_cu[0]
            elif _is_a3_far_inplace(self.meta_engine.iaf) and getattr(sample_cu, "_a11_preseed", None) is None:
                sample_mx = int((sample_cu[1:] - sample_cu[:-1]).max().item()) if int(sample_cu.numel()) > 1 else self.captured_N

            # 1. Capture `meta_prep_graph` and seed static bounds cache for segment capture
            if is_cuda:
                self.meta_engine.capture(capture_stream, self.mempool)
            _ = self.meta_engine.refresh(sample_cu, max_seqlen=sample_mx)
            self.meta_engine.seed_bounds_cache_for_capture()

            # 2. Warmup Super-Segments (`0 .. K`) on `capture_stream` and discover active parameter sets,
            #    then release ALL temporary warmup tensors & default-pool cached blocks before graph-pool capture.
            #    Uses a single `retain_graph=False` `torch.autograd.grad` per forward pass so AOTAutograd
            #    `donated_buffer=True` backward graphs (`M.compile_blocks()`) never see `retain_graph=True`,
            #    and avoids triggering redundant `no_grad` Dynamo compilations during training capture.
            candidate_params = tuple(
                p for p in self.model.parameters()
                if p.requires_grad and id(p) in self._param_grad_map
            )
            static_ids = sample_ids_1d.detach().clone()
            K = len(self.full_indices)
            self.segments = []
            has_sample_pre = (
                _A11_PIPE is not None
                and getattr(_A11_PIPE, "ENABLED", False)
                and getattr(sample_cu, "_a11_preseed", None) is not None
            )
            probe_far_or_fl = (
                int(sample_mx if sample_mx > 0 else self.captured_N)
                if (_is_a3_far_inplace(self.meta_engine.iaf) and not has_sample_pre)
                else None
            )
            meta_full_probe = (
                self.meta_engine.doc_start.view(self.captured_N),
                self.meta_engine.doc_end.view(self.captured_N),
                self.meta_engine.log_scale,
                self.meta_engine.same1,
                self.meta_engine.same2,
                self.meta_engine.same3,
                sample_cu,
                None,
                probe_far_or_fl,
            )

            active_params_per_seg: list[tuple[nn.Parameter, ...]] = []
            active_grad_views_per_seg: list[list[torch.Tensor]] = []
            if is_cuda:
                torch.cuda.synchronize(self.device)
            stream_ctx = torch.cuda.stream(capture_stream) if is_cuda else contextlib.nullcontext()
            with stream_ctx:
                warm_in: tuple[torch.Tensor, ...] = (
                    self._anchor.detach().requires_grad_(True),
                    static_ids,
                )
                probe_all_nbs: list[torch.Tensor] = []
                n_warm = max(1, int(warmup_iters))
                for j in range(K + 1):
                    raw_fn = self.raw_callables[j]
                    in_req = tuple(inp for inp in warm_in if inp.requires_grad and inp.numel() > 0)
                    probe_outs_detached: Optional[tuple[torch.Tensor, ...]] = None
                    seg_ap: tuple[nn.Parameter, ...] = ()
                    seg_gv: list[torch.Tensor] = []
                    for w_it in range(n_warm):
                        self.meta_engine.seed_bounds_cache_for_capture()
                        outs = raw_fn(*warm_in)
                        if j < K and w_it == 0:
                            probe_outs_detached = tuple(t.detach().clone() for t in outs)
                        outs_grad = tuple(o for o in outs if o.requires_grad)
                        go = tuple(torch.zeros_like(o) for o in outs_grad)
                        if w_it == 0:
                            d_probe = torch.autograd.grad(
                                outputs=outs_grad,
                                inputs=in_req + candidate_params,
                                grad_outputs=go,
                                retain_graph=False,
                                only_inputs=True,
                                allow_unused=True,
                            )
                            p_grads = d_probe[len(in_req) :]
                            seg_ap = tuple(
                                p for p, g in zip(candidate_params, p_grads) if g is not None
                            )
                            seg_gv = [self._param_grad_map[id(p)] for p in seg_ap]
                            d_params = tuple(g for g in p_grads if g is not None)
                            if d_params:
                                torch._foreach_add_(seg_gv, d_params)
                            del d_probe, p_grads, d_params
                        else:
                            d_all = torch.autograd.grad(
                                outputs=outs_grad,
                                inputs=in_req + seg_ap,
                                grad_outputs=go,
                                retain_graph=False,
                                only_inputs=True,
                            )
                            d_params = d_all[len(in_req) :]
                            if d_params:
                                torch._foreach_add_(seg_gv, d_params)
                            del d_all, d_params
                        del outs, outs_grad, go

                    active_params_per_seg.append(seg_ap)
                    active_grad_views_per_seg.append(seg_gv)
                    del in_req

                    if j < K:
                        assert probe_outs_detached is not None
                        probe_all_nbs.extend(
                            t.detach().clone().requires_grad_(True) for t in probe_outs_detached[7:]
                        )
                        with torch.no_grad():
                            q, k, v, rel_states, sinks, q_in, h_mid = probe_outs_detached[:7]
                            self.meta_engine.seed_bounds_cache_for_capture()
                            attn_out = self.M._attn_call(
                                self.model.layers[self.full_indices[j]],
                                q,
                                k,
                                v,
                                rel_states,
                                sinks,
                                meta_full_probe,
                            )
                        warm_in = (
                            attn_out.detach().clone().requires_grad_(True),
                            q_in.detach().clone().requires_grad_(True),
                            h_mid.detach().clone().requires_grad_(True),
                            *(t.detach().clone().requires_grad_(True) for t in probe_all_nbs),
                        )
                        del probe_outs_detached, q, k, v, rel_states, sinks, q_in, h_mid, attn_out

                del warm_in, probe_all_nbs

            if is_cuda:
                torch.cuda.synchronize(self.device)
                gc.collect()
                torch.cuda.empty_cache()

            # 4. Capture forward graphs in execution order (`0 .. K`) sharing `self.mempool`.
            #    Inter-segment `q_in`, `h`, and `*all_nbs` inputs share `seg[0..j].static_outputs` zero-copy
            #    (`static_inputs[i].data_ptr() == inputs[i].data_ptr()`), saving 6+ GiB HBM and 12+ GiB/step memcpy.
            captured_all_nbs: list[torch.Tensor] = []
            next_seg_in: tuple[torch.Tensor, ...] = (
                self._anchor.detach().requires_grad_(True),
                static_ids,
            )
            for j in range(K + 1):
                seg = _CapturedSegment(self.raw_callables[j], next_seg_in, use_cuda_graph=is_cuda)
                seg.active_params = active_params_per_seg[j]
                seg.active_grad_views = active_grad_views_per_seg[j]
                self.segments.append(seg)
                self.meta_engine.seed_bounds_cache_for_capture()
                if is_cuda:
                    with torch.cuda.graph(
                        seg.fwd_graph,
                        pool=self.mempool,
                        stream=capture_stream,
                        capture_error_mode="thread_local",
                    ):
                        seg.static_outputs = seg.fn(*seg.static_inputs)
                else:
                    init_outs = seg.fn(*seg.static_inputs)
                    seg.static_outputs = tuple(t.detach().clone().requires_grad_(t.requires_grad) for t in init_outs)
                    seg._cpu_live_outs = init_outs

                    def _make_cpu_fwd(s: _CapturedSegment):
                        def _fwd_replay() -> None:
                            with torch.enable_grad():
                                s._cpu_live_outs = s.fn(*s.static_inputs)
                            for dst, src in zip(s.static_outputs, s._cpu_live_outs):
                                dst.data.copy_(src.detach())

                        return _fwd_replay

                    seg.fwd_graph._fn = _make_cpu_fwd(seg)

                if j < K:
                    with stream_ctx, torch.no_grad():
                        q_s, k_s, v_s, rel_s, sinks_s, q_in_s, h_s = seg.static_outputs[:7]
                        self.meta_engine.seed_bounds_cache_for_capture()
                        attn_sample = self.M._attn_call(
                            self.model.layers[self.full_indices[j]],
                            q_s,
                            k_s,
                            v_s,
                            rel_s,
                            sinks_s,
                            meta_full_probe,
                        )
                        attn_static_in = attn_sample.detach().clone().requires_grad_(True)
                        del attn_sample, q_s, k_s, v_s, rel_s, sinks_s
                    if is_cuda:
                        torch.cuda.synchronize(self.device)
                    captured_all_nbs.extend(
                        t.detach().requires_grad_(t.requires_grad) for t in seg.static_outputs[7:]
                    )
                    next_seg_in = (
                        attn_static_in,
                        q_in_s.detach().requires_grad_(q_in_s.requires_grad),
                        h_s.detach().requires_grad_(h_s.requires_grad),
                        *(t.detach().requires_grad_(t.requires_grad) for t in captured_all_nbs),
                    )
                    del q_in_s, h_s, attn_static_in

            del captured_all_nbs, next_seg_in, meta_full_probe, active_params_per_seg, active_grad_views_per_seg

            # 5. Capture backward graphs in exact reverse execution order (`K .. 0`) sharing `self.mempool`
            for seg in reversed(self.segments):
                seg.static_grad_outputs = tuple(
                    torch.empty_like(o) if o.requires_grad else None for o in seg.static_outputs
                )
                outs_grad = tuple(o for o in seg.static_outputs if o.requires_grad)
                go_non_none = tuple(g for g in seg.static_grad_outputs if g is not None)
                in_req = tuple(inp for inp in seg.static_inputs if inp.requires_grad and inp.numel() > 0)

                self.meta_engine.seed_bounds_cache_for_capture()
                if is_cuda:
                    with torch.cuda.graph(
                        seg.bwd_graph,
                        pool=self.mempool,
                        stream=capture_stream,
                        capture_error_mode="thread_local",
                    ):
                        d_all = torch.autograd.grad(
                            outputs=outs_grad,
                            inputs=in_req + seg.active_params,
                            grad_outputs=go_non_none,
                            only_inputs=True,
                        )
                        d_in = d_all[: len(in_req)]
                        d_params = d_all[len(in_req) :]
                        if d_params:
                            torch._foreach_add_(seg.active_grad_views, d_params)
                        del d_params, d_all
                else:
                    for g in go_non_none:
                        g.zero_()
                    live_grad_outs = tuple(o for o in seg._cpu_live_outs if o.requires_grad)
                    d_probe_in = torch.autograd.grad(
                        outputs=live_grad_outs,
                        inputs=in_req + seg.active_params,
                        grad_outputs=go_non_none,
                        only_inputs=True,
                    )
                    d_in = tuple(g.detach().clone() for g in d_probe_in[: len(in_req)])
                    seg._cpu_live_outs = ()

                    def _make_cpu_bwd(
                        s: _CapturedSegment,
                        in_r: tuple[torch.Tensor, ...],
                        go_nn: tuple[torch.Tensor, ...],
                        d_in_bufs: tuple[torch.Tensor, ...],
                    ):
                        def _bwd_replay() -> None:
                            with torch.enable_grad():
                                lo = tuple(o for o in s._cpu_live_outs if o.requires_grad)
                                d_res = torch.autograd.grad(
                                    outputs=lo,
                                    inputs=in_r + s.active_params,
                                    grad_outputs=go_nn,
                                    only_inputs=True,
                                )
                            s._cpu_live_outs = ()
                            for dst, src in zip(d_in_bufs, d_res[: len(in_r)]):
                                dst.copy_(src)
                            dp = d_res[len(in_r) :]
                            if dp:
                                torch._foreach_add_(s.active_grad_views, dp)

                        return _bwd_replay

                    seg.bwd_graph._fn = _make_cpu_bwd(seg, in_req, go_non_none, d_in)

                grad_inputs_list: list[Optional[torch.Tensor]] = []
                idx_req = 0
                for inp in seg.static_inputs:
                    if inp.requires_grad and inp.numel() > 0:
                        grad_inputs_list.append(d_in[idx_req])
                        idx_req += 1
                    elif inp.requires_grad and inp.numel() == 0:
                        grad_inputs_list.append(torch.empty_like(inp))
                    else:
                        grad_inputs_list.append(None)
                seg.static_grad_inputs = tuple(grad_inputs_list)
                del d_in, outs_grad, go_non_none

            if is_cuda:
                torch.cuda.synchronize(self.device)
            min_seg_for_pid: dict[int, int] = {}
            for idx_seg, seg in enumerate(self.segments):
                for p in seg.active_params:
                    pid = id(p)
                    if pid not in min_seg_for_pid:
                        min_seg_for_pid[pid] = idx_seg
            per_seg_final: list[list[nn.Parameter]] = [[] for _ in self.segments]
            for p in reversed(candidate_params):
                j_fin = min_seg_for_pid.get(id(p))
                if j_fin is not None:
                    per_seg_final[j_fin].append(p)
            for idx_seg, seg in enumerate(self.segments):
                seg.final_params = tuple(per_seg_final[idx_seg])
                cb = self._clear_in_flight if idx_seg == 0 else None
                seg.wrapped_fn = _wrap_captured_segment(seg, clear_in_flight_cb=cb)

            self.in_flight = False
            self.ready = True
        finally:
            self.opt.zero_grads()
            _IAF._BOUNDS_CACHE.clear()
            _IAF._BOUNDS_OWNER = (None, None, -1, -1)
            if hasattr(_IAF, "_BOUNDS_DOC"):
                _IAF._BOUNDS_DOC = None
            if not was_training:
                self.model.eval()
            torch.set_rng_state(cpu_rng)
            if is_cuda and cuda_rng is not None:
                torch.cuda.set_rng_state(cuda_rng, self.device)
            if is_cuda:
                gc.collect()
                torch.cuda.empty_cache()

    def run_hidden(
        self,
        ids: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int = 0,
        prebuilt_meta: Optional[tuple] = None,
    ) -> torch.Tensor:
        """Replay captured trunk Super-Segments separated only by eager varlen full-attention calls."""
        self.in_flight = True
        try:
            _maybe_wait_a9_trunk_ag(self.opt)
            _maybe_refresh_a6_mlp_cache(self.M, self.model, ids.is_cuda or (self.device.type == "cpu"))
            self._sync_a5_g8_flag()
            meta_full = self.meta_engine.refresh(cu_seqlens, max_seqlen=max_seqlen, prebuilt_meta=prebuilt_meta)
            K = len(self.full_indices)
            if K == 0:
                (out_h,) = self.segments[0].wrapped_fn(self._anchor, ids)
                _maybe_finish_a9_head_ag(self.opt)
                return out_h
            outs = self.segments[0].wrapped_fn(self._anchor, ids)
            all_nbs = list(outs[7:])
            for j, fi in enumerate(self.full_indices):
                q, k, v, rel_states, sinks, q_in, h = outs[:7]
                blk_f = self.model.layers[fi]
                attn_out = self.M._attn_call(blk_f, q, k, v, rel_states, sinks, meta_full)
                outs = self.segments[j + 1].wrapped_fn(attn_out, q_in, h, *all_nbs)
                if j + 1 < K:
                    all_nbs.extend(outs[7:])
            _maybe_finish_a9_head_ag(self.opt)
            return outs[0]
        except Exception:
            self.in_flight = False
            raise


def _clear_a10_plan_caches() -> None:
    ic_mod = _live_ickpt()
    if hasattr(ic_mod, "_PLAN_CACHE") and isinstance(ic_mod._PLAN_CACHE, dict):
        ic_mod._PLAN_CACHE.clear()
    sac_mod = _get_sac_mod()
    if sac_mod is not None and hasattr(sac_mod, "_SAC_PLAN_CACHE") and isinstance(sac_mod._SAC_PLAN_CACHE, dict):
        sac_mod._SAC_PLAN_CACHE.clear()


def install_graphed_trunk(
    M_mod,
    model: nn.Module,
    opt,
    N_micro: int,
    eos_id: int,
    sample_ids_1d: torch.Tensor,
    sample_cu: Optional[torch.Tensor] = None,
    warmup_iters: int = 2,
    _dryrun_cpu_capture: bool = False,
    sliding_fn: Optional[Callable] = None,
    full_pre_fn: Optional[Callable] = None,
    full_post_fn: Optional[Callable] = None,
) -> Optional[GraphedTrunkEngine]:
    """Create, capture, and attach `GraphedTrunkEngine` to `model` (works on unmodified `model.py`)."""
    uninstall_graphed_trunk(model, opt)
    if bool(model.c.get("checkpoint_loop", False)) and not _ckpt_supports_split_capture(
        M_mod, model, full_pre_fn=full_pre_fn, full_post_fn=full_post_fn
    ):
        _set_cg_active_flags(M_mod, False)
        return None
    prepare_compile_cache(64)
    _set_cg_active_flags(M_mod, True)
    ic_mod = _live_ickpt()
    if hasattr(ic_mod, "_torch_ckpt") and not getattr(ic_mod, "_sr63_patched_torch_ckpt", False):
        orig_ckpt = ic_mod._torch_ckpt

        def _graphsafe_ckpt(fn, *args, **kw):
            kw.setdefault("preserve_rng_state", False)
            return orig_ckpt(fn, *args, **kw)

        ic_mod._sr63_orig_torch_ckpt = orig_ckpt
        ic_mod._torch_ckpt = _graphsafe_ckpt
        ic_mod._sr63_patched_torch_ckpt = True
    try:
        engine = GraphedTrunkEngine(
            M_mod,
            model,
            opt,
            N_micro=N_micro,
            eos_id=eos_id,
            sliding_fn=sliding_fn,
            full_pre_fn=full_pre_fn,
            full_post_fn=full_post_fn,
        )
        engine.capture(
            sample_ids_1d,
            sample_cu=sample_cu,
            warmup_iters=warmup_iters,
            _dryrun_cpu_capture=_dryrun_cpu_capture,
        )
        model._cuda_graph_engine = engine
        had_instance_hidden = "hidden" in model.__dict__
        orig_bound_hidden = model.hidden
        model._sr63_had_instance_hidden = had_instance_hidden
        model._sr63_orig_hidden = orig_bound_hidden
        try:
            accepts_prebuilt_meta = "prebuilt_meta" in inspect.signature(orig_bound_hidden).parameters
        except Exception:
            accepts_prebuilt_meta = False

        def _sr63_hidden(
            ids: torch.Tensor,
            cu_seqlens: torch.Tensor,
            max_seqlen: int = 0,
            num_passes=None,
            prebuilt_meta=None,
        ):
            n_passes = model.c["loop_num_passes"] if num_passes is None else int(num_passes)
            if (
                engine.ready
                and (not engine.in_flight)
                and n_passes == 1
                and model.training
                and torch.is_grad_enabled()
                and (not torch.is_inference_mode_enabled())
                and ids.device == engine.device
                and (ids.is_cuda or _dryrun_cpu_capture)
                and ids.ndim == 1
                and ids.numel() == engine.captured_N
            ):
                return engine.run_hidden(ids, cu_seqlens, max_seqlen, prebuilt_meta=prebuilt_meta)
            if prebuilt_meta is not None and accepts_prebuilt_meta:
                return orig_bound_hidden(
                    ids, cu_seqlens, max_seqlen, num_passes=num_passes, prebuilt_meta=prebuilt_meta
                )
            return orig_bound_hidden(ids, cu_seqlens, max_seqlen, num_passes=num_passes)

        model.__dict__["hidden"] = _sr63_hidden
        return engine
    except Exception:
        uninstall_graphed_trunk(model, opt)
        _set_cg_active_flags(M_mod, False)
        raise


def uninstall_graphed_trunk(model: nn.Module, opt=None) -> None:
    """Detach any active `GraphedTrunkEngine`, restore `model.hidden` & `opt.zero_grads`, and release graph pools."""
    if hasattr(model, "_sr63_orig_hidden"):
        if getattr(model, "_sr63_had_instance_hidden", False):
            model.__dict__["hidden"] = model._sr63_orig_hidden
        else:
            model.__dict__.pop("hidden", None)
        model.__dict__.pop("_sr63_orig_hidden", None)
        model.__dict__.pop("_sr63_had_instance_hidden", None)
    engine = getattr(model, "_cuda_graph_engine", None)
    eff_opt = opt if opt is not None else (getattr(engine, "opt", None) if engine is not None else None)
    was_cuda = False
    if eff_opt is not None and getattr(eff_opt, "_sr63_patched_zero_grads", False):
        eff_opt.zero_grads = eff_opt._orig_zero_grads
        delattr(eff_opt, "_orig_zero_grads")
        delattr(eff_opt, "_sr63_patched_zero_grads")
        eff_opt.zero_grads()
    for _ic_cand in (_live_ickpt(), _ICKPT):
        if _ic_cand is not None and getattr(_ic_cand, "_sr63_patched_torch_ckpt", False):
            _ic_cand._torch_ckpt = _ic_cand._sr63_orig_torch_ckpt
            delattr(_ic_cand, "_sr63_orig_torch_ckpt")
            delattr(_ic_cand, "_sr63_patched_torch_ckpt")
    if engine is not None:
        was_cuda = engine.device.type == "cuda"
        if hasattr(engine, "M") and engine.M is not None:
            _set_cg_active_flags(engine.M, False)
        ag_eng = getattr(eff_opt, "_ag_engine", None) if eff_opt is not None else None
        if ag_eng is not None and engine._saved_ag_defer_mlp is not None:
            ag_eng._defer_mlp_ag = engine._saved_ag_defer_mlp
            engine._saved_ag_defer_mlp = None
        engine.ready = False
        engine.in_flight = False
        for seg in engine.segments:
            seg.wrapped_fn = None
            seg.static_outputs = ()
            seg.static_grad_outputs = ()
            seg.static_grad_inputs = ()
            seg.static_inputs = ()
            seg.active_params = ()
            seg.final_params = ()
            seg.active_grad_views.clear()
            if was_cuda:
                seg.fwd_graph.reset()
                seg.bwd_graph.reset()
        engine.segments.clear()
        if engine.meta_engine._meta_graph is not None:
            if was_cuda:
                engine.meta_engine._meta_graph.reset()
            engine.meta_engine._meta_graph = None
        engine.muon_grad_views.clear()
        engine._param_grad_map.clear()
        engine.muon_grad_flat_buf = None
        engine.mempool = None
        model._cuda_graph_engine = None
    _clear_a10_plan_caches()
    _IAF._BOUNDS_CACHE.clear()
    _IAF._BOUNDS_OWNER = (None, None, -1, -1)
    if hasattr(_IAF, "_BOUNDS_DOC"):
        _IAF._BOUNDS_DOC = None
    if was_cuda:
        gc.collect()
        torch.cuda.empty_cache()
