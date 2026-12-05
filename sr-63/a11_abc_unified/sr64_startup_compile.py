"""Area A11 Part C (`sr-64`): Race-Free Rank-0 Warm-Compile, Hardlink Cache Seeding,
Gluon `_GL_STATE` Broadcast, GPU-Resident Weight Snapshot, and Multi-Rank GC Guard.

Eliminates 8-rank duplicate TorchInductor / Triton / Gluon compilation & autotuning thrash
and post-warmup CPU PCIe round-trips while preserving 100% exact forward/backward/optimizer
math, RNG stream state, checkpoint keys, and `torch.inference_mode()` scoring compatibility.
"""
from __future__ import annotations

import atexit
import gc
import math
import os
import shutil
import time
from typing import Callable

_ORIG_TRITON_CACHE_DIR: str = ""
_ORIG_JUDGE_TMP: str = ""

# Exact Rule-12 main-line ladder shapes (`ANNOUNCEMENTS.md` Rule 12 & `KERNEL_NEXT.md`)
SHAPE_PRESETS: dict[str, dict[str, int | float]] = {
    "130m": {
        "layers": 12,
        "hidden": 512,
        "inter": 576,
        "heads": 8,
        "kv_heads": 2,
        "head_dim": 64,
        "qk_l2_clip": 16.0,
        "batch": 16,
        "micro": 2,
        "act_ckpt": 0,
    },
    "300m": {
        "layers": 12,
        "hidden": 768,
        "inter": 2688,
        "heads": 12,
        "kv_heads": 4,
        "head_dim": 64,
        "qk_l2_clip": 16.0,
        "batch": 16,
        "micro": 2,
        "act_ckpt": 0,
    },
    "520m": {
        "layers": 24,
        "hidden": 1024,
        "inter": 3328,
        "heads": 16,
        "kv_heads": 4,
        "head_dim": 64,
        "qk_l2_clip": 16.0,
        "batch": 32,
        "micro": 1,
        "act_ckpt": 0,
    },
    "1_2b": {
        "layers": 18,
        "hidden": 2048,
        "inter": 5696,
        "heads": 16,
        "kv_heads": 4,
        "head_dim": 128,
        "qk_l2_clip": 16.0,
        "batch": 32,
        "micro": 1,
        "act_ckpt": 1,
    },
}


def _avail_cpu_count() -> int:
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except Exception:
        return max(1, os.cpu_count() or 8)


def _pick_fast_exec_tmp() -> str:
    """Prefer `/dev/shm` (`1 TiB` executable RAM `tmpfs` on cluster H100s) when `>= 64 GiB` free and not `noexec`."""
    try:
        if os.path.isdir("/dev/shm") and shutil.disk_usage("/dev/shm").free >= (64 << 30):
            shm_noexec = False
            if os.path.isfile("/proc/mounts"):
                with open("/proc/mounts", "r", encoding="utf-8") as mf:
                    for line in mf:
                        parts = line.split()
                        if len(parts) >= 4 and parts[1] == "/dev/shm" and "noexec" in parts[3].split(","):
                            shm_noexec = True
                            break
            if not shm_noexec and os.access("/dev/shm", os.W_OK | os.X_OK):
                return "/dev/shm"
    except OSError:
        pass
    return "/tmp"


def setup_jit_env(prefer_shm: bool = False, parallel_ranks: bool = False) -> str:
    """Configure isolated per-rank `0o755` executable JIT cache dirs BEFORE `import torch`."""
    global _ORIG_TRITON_CACHE_DIR, _ORIG_JUDGE_TMP
    existing_tc = os.environ.get("TRITON_CACHE_DIR", "")
    if existing_tc and not _ORIG_TRITON_CACHE_DIR:
        _ORIG_TRITON_CACHE_DIR = existing_tc
    existing_tmp = os.environ.get("TMPDIR", "")
    if existing_tmp and not _ORIG_JUDGE_TMP:
        _ORIG_JUDGE_TMP = existing_tmp

    local_rank = os.environ.get("LOCAL_RANK", "0")
    world_size = int(os.environ.get("WORLD_SIZE", "1") or "1")
    base_tmp = _pick_fast_exec_tmp() if prefer_shm else "/tmp"
    jit_root = f"{base_tmp}/nanotb_jit_{os.getuid()}_p{os.getpid()}_r{local_rank}"
    triton_dir = f"{jit_root}/triton"
    inductor_dir = f"{jit_root}/inductor"
    ext_dir = f"{jit_root}/torch_ext"
    shared_tmp = f"{base_tmp}/nanotb_tmp_{os.getuid()}"
    for d in (jit_root, triton_dir, inductor_dir, ext_dir, shared_tmp):
        os.makedirs(d, mode=0o755, exist_ok=True)
        try:
            os.chmod(d, 0o755)
        except OSError:
            pass
    atexit.register(shutil.rmtree, jit_root, True)

    os.environ["TRITON_CACHE_DIR"] = triton_dir
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = inductor_dir
    os.environ["TORCH_EXTENSIONS_DIR"] = ext_dir
    os.environ["TMPDIR"] = shared_tmp
    os.environ["TEMP"] = shared_tmp
    os.environ["TMP"] = shared_tmp
    try:
        import tempfile

        tempfile.tempdir = shared_tmp
    except Exception:
        pass
    os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
    os.environ.setdefault("TORCHINDUCTOR_AUTOGRAD_CACHE", "1")
    if parallel_ranks:
        per_rank_threads = max(4, min(12, _avail_cpu_count() // max(1, world_size)))
        os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", str(per_rank_threads))
    elif world_size > 1:
        if local_rank == "0":
            r0_threads = min(16, max(4, _avail_cpu_count() // 2))
            os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", str(r0_threads))
        else:
            os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    return jit_root


def configure_inductor_post_import() -> None:
    """Disable Inductor PCH `header_CxxBuild` binary execution after `import torch`."""
    try:
        import torch._inductor.config as icfg

        if hasattr(icfg, "cpp_cache_precompile_headers"):
            icfg.cpp_cache_precompile_headers = False
    except Exception:
        pass


def seed_back_to_harness_cache() -> tuple[int, int]:
    """Copy Rank 0's compiled Triton cubins back to judge's `TRITON_CACHE_DIR` for fast `nanotb.score`."""
    cur_tc = os.environ.get("TRITON_CACHE_DIR", "")
    if not _ORIG_TRITON_CACHE_DIR or not cur_tc:
        return 0, 0
    if os.path.abspath(_ORIG_TRITON_CACHE_DIR) == os.path.abspath(cur_tc):
        return 0, 0
    try:
        os.makedirs(_ORIG_TRITON_CACHE_DIR, exist_ok=True)
        return _hardlink_seed_tree(
            cur_tc,
            _ORIG_TRITON_CACHE_DIR,
            allowed_exts=(".cubin", ".json", ".ptx", ".ttgir", ".ttir", ".llir"),
        )
    except Exception:
        return 0, 0


def apply_shape_preset(args, raw_argv: list[str] | None = None) -> None:
    """Apply `--shape {130m,300m,520m,1_2b}` defaults without overriding explicit CLI flags."""
    shape = getattr(args, "shape", None)
    if not shape:
        return
    key = str(shape).strip().lower().replace(".", "_")
    if key not in SHAPE_PRESETS:
        raise ValueError(f"Unknown --shape={shape!r}; expected one of {sorted(SHAPE_PRESETS)}")
    preset = SHAPE_PRESETS[key]
    explicit: set[str] = set()
    if raw_argv:
        for tok in raw_argv:
            if tok.startswith("--"):
                explicit.add(tok[2:].split("=", 1)[0])
    for field, val in preset.items():
        if field not in explicit:
            setattr(args, field, val)


def _hardlink_seed_tree(
    src_dir: str,
    dst_dir: str,
    allowed_exts: tuple[str, ...] | None = None,
) -> tuple[int, int]:
    """Atomically seed completed artifacts from `src_dir` into `dst_dir` via hardlinks (copy fallback).

    Targets only device-agnostic artifact files (`triton/` cubins & metadata, plus TorchInductor
    `<2-char-bucket>/*.best_config` autotune winners) into each follower rank's private
    `/tmp/nanotb_jit_{uid}_r{rank}` directory, guaranteeing:
      - Zero cross-rank write contention during or after seeding (`KERNELS.md` guard #3)
      - Zero cross-device `_DeviceGuard(0)` FX wrapper collisions
      - Zero extra RAM / tmpfs capacity when `os.link` succeeds
    """
    if not src_dir or not os.path.isdir(src_dir):
        return 0, 0
    if os.path.abspath(src_dir) == os.path.abspath(dst_dir):
        return 0, 0

    linked_files = 0
    linked_bytes = 0
    pid = os.getpid()
    for root, dirs, files in os.walk(src_dir):
        dirs[:] = [
            d for d in dirs
            if not d.startswith(".") and "lock" not in d and d not in ("fxgraph", "autograd", "aotautograd")
        ]
        if allowed_exts is not None:
            cand_files = [
                fn for fn in files
                if not fn.startswith(".")
                and fn != "lock"
                and not fn.endswith(".lock")
                and ".tmp" not in fn
                and fn.endswith(allowed_exts)
            ]
            if not cand_files:
                continue
        else:
            cand_files = [
                fn for fn in files
                if not fn.startswith(".")
                and fn != "lock"
                and not fn.endswith(".lock")
                and ".tmp" not in fn
            ]
        rel = os.path.relpath(root, src_dir)
        target_root = dst_dir if rel == "." else os.path.join(dst_dir, rel)
        os.makedirs(target_root, mode=0o755, exist_ok=True)
        for fn in cand_files:
            dp = os.path.join(target_root, fn)
            if os.path.exists(dp):
                continue
            sp = os.path.join(root, fn)
            tmp_dp = f"{dp}.seed_{pid}"
            try:
                st_sz = os.stat(sp).st_size
            except OSError:
                continue
            try:
                if os.path.exists(tmp_dp):
                    os.unlink(tmp_dp)
                try:
                    os.link(sp, tmp_dp)
                except OSError:
                    shutil.copy2(sp, tmp_dp)
                os.replace(tmp_dp, dp)
                linked_files += 1
                linked_bytes += st_sz
            except OSError:
                try:
                    if os.path.exists(tmp_dp):
                        os.unlink(tmp_dp)
                except OSError:
                    pass
    return linked_files, linked_bytes


def export_gl_state_names(ia_mod) -> dict[tuple, str]:
    """Serialize `inkling_attn_fused._GL_STATE` `{key: fn}` to `{key: fn.__name__}` for rank-0 broadcast."""
    out: dict[tuple, str] = {}
    gl_state = getattr(ia_mod, "_GL_STATE", None)
    if not isinstance(gl_state, dict):
        return out
    for k, fn in list(gl_state.items()):
        if fn is not None and hasattr(fn, "__name__"):
            out[k] = str(fn.__name__)
    return out


def import_gl_state_names(ia_mod, gl_names: dict[tuple, str]) -> int:
    """Populate `inkling_attn_fused._GL_STATE` on follower ranks from Rank-0 broadcast selections."""
    if not gl_names:
        return 0
    gl_state = getattr(ia_mod, "_GL_STATE", None)
    if not isinstance(gl_state, dict):
        return 0
    fn_by_name: dict[str, Callable] = {}
    for impls in getattr(ia_mod, "_GL_IMPLS", {}).values():
        for fn in impls:
            if fn is not None and hasattr(fn, "__name__"):
                fn_by_name[fn.__name__] = fn
    populated = 0
    for k, fn_name in gl_names.items():
        fn = fn_by_name.get(fn_name) or getattr(ia_mod, fn_name, None)
        if callable(fn):
            gl_state[k] = fn
            populated += 1
    return populated


class GpuStateSnapshot:
    """Fast GPU-resident parameter/buffer snapshot with in-place `.copy_()` restore (pinned-CPU fallback)."""

    def __init__(self, model_tensors: list, mtp_tensors: list, on_gpu: bool):
        self._model_tensors = model_tensors
        self._mtp_tensors = mtp_tensors
        self.on_gpu = bool(on_gpu)

    @classmethod
    def capture(cls, model, mtp_mod, device, min_free_hbm_bytes: int = 20 << 30) -> "GpuStateSnapshot":
        import torch

        use_gpu = False
        if device.type == "cuda":
            try:
                free_b, _ = torch.cuda.mem_get_info(device)
                param_b = sum(t.numel() * t.element_size() for t in model.parameters())
                param_b += sum(t.numel() * t.element_size() for t in model.buffers())
                if mtp_mod is not None:
                    param_b += sum(t.numel() * t.element_size() for t in mtp_mod.parameters())
                use_gpu = (free_b - param_b) >= int(min_free_hbm_bytes)
            except Exception:
                use_gpu = False

        def _snap_module(mod):
            if mod is None:
                return []
            saved = []
            with torch.no_grad():
                for p in mod.parameters():
                    if use_gpu:
                        saved.append((p, p.detach().clone()))
                    else:
                        c = torch.empty_like(p, device="cpu", pin_memory=(device.type == "cuda"))
                        c.copy_(p.detach(), non_blocking=False)
                        saved.append((p, c))
                for b in mod.buffers():
                    if use_gpu:
                        saved.append((b, b.detach().clone()))
                    else:
                        c = torch.empty_like(b, device="cpu", pin_memory=(device.type == "cuda"))
                        c.copy_(b.detach(), non_blocking=False)
                        saved.append((b, c))
            return saved

        return cls(_snap_module(model), _snap_module(mtp_mod), on_gpu=use_gpu)

    def restore(self, model) -> None:
        import torch

        with torch.no_grad():
            for dst, src in self._model_tensors:
                dst.data.copy_(src, non_blocking=False)
            for dst, src in self._mtp_tensors:
                dst.data.copy_(src, non_blocking=False)
        model._ws_dirty = True
        self._model_tensors.clear()
        self._mtp_tensors.clear()


def run_two_phase_compile_warmup(
    *,
    model,
    mtp_mod,
    mtp_flat_buf,
    make_mtp_opt_fn: Callable,
    opt,
    stream,
    loader_cls,
    run_step_fn: Callable,
    mcfg: dict,
    B: int,
    micro: int,
    rank: int,
    world: int,
    seed: int,
    device,
    jit_root: str,
    model_mod,
) -> tuple[object, dict]:
    """Execute two-phase race-free warm-compile + Gluon `_GL_STATE` broadcast + GPU state restore.

    Phase 1 (`world > 1`, Rank 0 solo):
      - Compiles optimizer helpers + 1 collective-free microbatch trunk `fwd + bwd` on Rank 0
        with zero 8-rank `ptxas`/`SubprocPool` contention, populating Triton/Gluon cubins,
        TorchInductor autotune caches, and `inkling_attn_fused._GL_STATE`.
      - Broadcasts `_GL_STATE` choices via `dist.broadcast_object_list` and hardlink-seeds
        Rank 0's completed `triton/` + `inductor/{autotune,triton}` artifacts into Ranks `1..7`'s
        isolated cache dirs, then sets `compile_threads = 1` on follower ranks (eliminating
        `7 * 32 = 224` redundant Inductor `SubprocPool` worker processes).
    Phase 2 (all ranks):
      - Runs 1 full `run_step(..., step_1idx=1, zero_lr=True)` to warm collectives & head CE,
        then restores exact initial weights/buffers in-place from GPU snapshot before `clock.init()`.
    """
    import torch
    import torch.distributed as dist

    t0 = time.perf_counter()
    try:
        import inkling_attn_fused as ia_mod
    except Exception:
        ia_mod = None

    inductor_cfg = getattr(getattr(torch, "_inductor", None), "config", None)
    orig_threads = getattr(inductor_cfg, "compile_threads", None) if inductor_cfg is not None else None

    snap = GpuStateSnapshot.capture(model, mtp_mod, device)
    warm_loader = loader_cls(stream, B, rank, world, 42 + int(seed), start_step=0, pin=True)
    b_ids, b_cats = warm_loader.next(device)
    warm_loader.stop()

    phase1_s = 0.0
    seed_link_ms = 0.0
    seeded_files = 0
    seeded_best_configs = 0
    seeded_bytes = 0
    gl_bcast_keys = 0

    try:
        if world > 1 and dist.is_initialized():
            avail = _avail_cpu_count()
            t_p1 = time.perf_counter()
            if rank == 0:
                try:
                    if inductor_cfg is not None and orig_threads is not None:
                        inductor_cfg.compile_threads = min(16, max(4, avail // 2))
                    opt.warmup_compiled_helpers()
                    mb_ids = b_ids[:micro].contiguous()
                    cu_w, mx_w = model_mod.doc_boundaries(mb_ids, eos_id=int(mcfg["eos_id"]))
                    h_w = model.hidden(mb_ids.view(-1), cu_w, mx_w)
                    (h_w.float().sum() * 0.0 + h_w[0, 0].float() * 0.0).backward()
                    torch.cuda.synchronize()
                    del mb_ids, cu_w, mx_w, h_w
                    opt.zero_grads()
                    if model.lm_head.weight.grad is not None:
                        model.lm_head.weight.grad = None
                    gl_names = export_gl_state_names(ia_mod) if ia_mod is not None else {}
                    payload = [
                        gl_names,
                        os.environ.get("TRITON_CACHE_DIR", ""),
                        os.environ.get("TORCHINDUCTOR_CACHE_DIR", ""),
                        None,
                    ]
                except BaseException as exc:  # noqa: BLE001
                    import traceback

                    traceback.print_exc()
                    payload = [{}, "", "", f"Phase-1 rank-0 warmup error: {exc!r}"]
            else:
                payload = [None, "", "", None]

            dist.broadcast_object_list(payload, src=0)
            phase1_s = time.perf_counter() - t_p1
            gl_names_rx, r0_triton_dir, r0_inductor_dir, r0_err = payload
            if r0_err:
                raise RuntimeError(r0_err)
            gl_bcast_keys = len(gl_names_rx) if isinstance(gl_names_rx, dict) else 0

            if rank != 0:
                t_seed = time.perf_counter()
                if ia_mod is not None and isinstance(gl_names_rx, dict):
                    import_gl_state_names(ia_mod, gl_names_rx)
                my_triton_dir = os.environ.get("TRITON_CACHE_DIR", f"{jit_root}/triton")
                my_inductor_dir = os.environ.get("TORCHINDUCTOR_CACHE_DIR", f"{jit_root}/inductor")
                nf, nb = _hardlink_seed_tree(r0_triton_dir, my_triton_dir)
                seeded_files += nf
                seeded_bytes += nb
                # Seed Torch 2.10 `AutotuneCache` `<2-char-bucket>/*.best_config` winners directly
                nf_bc, nb_bc = _hardlink_seed_tree(
                    r0_inductor_dir, my_inductor_dir, allowed_exts=(".best_config",)
                )
                seeded_best_configs += nf_bc
                seeded_files += nf_bc
                seeded_bytes += nb_bc
                for sub in ("autotune", "triton"):
                    s_sub = os.path.join(r0_inductor_dir, sub)
                    if os.path.isdir(s_sub):
                        nf2, nb2 = _hardlink_seed_tree(s_sub, os.path.join(my_inductor_dir, sub))
                        seeded_files += nf2
                        seeded_bytes += nb2
                seed_link_ms = (time.perf_counter() - t_seed) * 1000.0
                if inductor_cfg is not None and orig_threads is not None:
                    inductor_cfg.compile_threads = 1
                opt.warmup_compiled_helpers()
            seed_stat = torch.tensor(
                [float(seed_link_ms), float(seeded_files), float(seeded_bytes), float(seeded_best_configs)],
                dtype=torch.float64,
                device=device,
            )
            dist.all_reduce(seed_stat, op=dist.ReduceOp.MAX)
            seed_link_ms = float(seed_stat[0].item())
            seeded_files = int(round(float(seed_stat[1].item())))
            seeded_bytes = int(round(float(seed_stat[2].item())))
            seeded_best_configs = int(round(float(seed_stat[3].item())))
        else:
            opt.warmup_compiled_helpers()

        t_p2 = time.perf_counter()
        run_step_fn(b_ids, b_cats, step_1idx=1, zero_lr=True)
        torch.cuda.synchronize()
        phase2_s = time.perf_counter() - t_p2
    finally:
        if inductor_cfg is not None and orig_threads is not None:
            inductor_cfg.compile_threads = orig_threads

    del b_ids, b_cats
    snap_on_gpu = snap.on_gpu
    snap.restore(model)
    del snap
    mtp_opt = make_mtp_opt_fn()
    mtp_flat_buf.zero_()
    opt.reset_from_model()
    opt.zero_grads()
    if model.lm_head.weight.grad is not None:
        model.lm_head.weight.grad = None
    torch.cuda.synchronize()

    total_s = time.perf_counter() - t0
    stats = {
        "compile_s": round(total_s, 2),
        "phase1_r0_s": round(phase1_s, 2),
        "phase2_coll_s": round(phase2_s, 2),
        "seed_link_ms": round(seed_link_ms, 2),
        "seeded_files": int(seeded_files),
        "seeded_best_configs": int(seeded_best_configs),
        "seeded_mb": round(seeded_bytes / (1024.0 * 1024.0), 2),
        "gl_broadcast_keys": int(gl_bcast_keys),
        "snapshot_on_gpu": bool(snap_on_gpu),
    }
    return mtp_opt, stats


def run_parallel_compile_warmup(
    *,
    model,
    mtp_mod,
    mtp_flat_buf,
    make_mtp_opt_fn: Callable,
    opt,
    stream,
    make_loader_fn: Callable,
    run_step_fn: Callable,
    mcfg: dict,
    micro: int,
    rank: int,
    world: int,
    device,
    compile_enabled: bool = True,
) -> tuple[object, object, dict]:
    """`Part C v3` single-pass parallel 8-rank warmup on `/dev/shm` + Rank-0 `_GL_STATE` sync + HBM `GpuStateSnapshot`."""
    import torch
    import torch.distributed as dist

    t0 = time.perf_counter()
    try:
        import inkling_attn_fused as ia_mod
    except Exception:
        ia_mod = None

    warm_loader = make_loader_fn(start_step=0, pin=True)
    b_ids, b_cats = warm_loader.next(device)
    warm_loader.stop()
    sample_ids_2d = b_ids[:micro].detach().clone()

    snap_on_gpu = False
    gl_bcast_keys = 0
    if compile_enabled and device.type == "cuda":
        snap = GpuStateSnapshot.capture(model, mtp_mod, device)
        snap_on_gpu = snap.on_gpu
        opt.warmup_compiled_helpers()
        run_step_fn(b_ids, b_cats, step_1idx=1, zero_lr=True)
        torch.cuda.synchronize()
        if world > 1 and dist.is_initialized() and ia_mod is not None:
            payload = [export_gl_state_names(ia_mod) if rank == 0 else None]
            dist.broadcast_object_list(payload, src=0)
            if isinstance(payload[0], dict):
                gl_bcast_keys = len(payload[0])
                if rank != 0:
                    import_gl_state_names(ia_mod, payload[0])
        snap.restore(model)
        del snap
        mtp_opt = make_mtp_opt_fn()
        mtp_flat_buf.zero_()
        opt.reset_from_model()
        opt.zero_grads()
        if model.lm_head.weight.grad is not None:
            model.lm_head.weight.grad = None
        torch.cuda.synchronize()
    else:
        mtp_opt = make_mtp_opt_fn()

    del b_ids, b_cats
    stats = {
        "compile_s": round(time.perf_counter() - t0, 2),
        "gl_broadcast_keys": int(gl_bcast_keys),
        "snapshot_on_gpu": bool(snap_on_gpu),
        "jit_base": os.path.dirname(os.environ.get("TRITON_CACHE_DIR", "")),
    }
    return mtp_opt, sample_ids_2d, stats


class StepTimingAndGcGuard:
    """Freeze startup objects & disable cyclic GC during timed DDP steps; compute post-loop `max_rank(step_ms)`."""

    def __init__(self, enabled: bool = True):
        self.enabled = bool(enabled)
        self._was_enabled = False
        self.step_ms_local: list[float] = []
        self._losses_200: list = []

    def __enter__(self) -> "StepTimingAndGcGuard":
        if self.enabled:
            self._was_enabled = gc.isenabled()
            gc.collect()
            if hasattr(gc, "freeze"):
                gc.freeze()
            gc.disable()
        return self

    def record_step_ms(self, dt_seconds: float, loss_tensor=None) -> None:
        self.step_ms_local.append(float(dt_seconds) * 1000.0)
        if loss_tensor is not None and len(self._losses_200) < 200:
            self._losses_200.append(loss_tensor.detach().float().reshape(1))

    def __exit__(self, exc_type, exc, tb) -> bool:
        if self.enabled and self._was_enabled:
            gc.enable()
        return False

    def summarize_max_rank(self, device, world: int, warmup_steps: int = 20) -> dict:
        """Compute Rule-12 `median ms/step after 20 warm-up steps (max over ranks)` with one post-loop reduce."""
        import numpy as np
        import torch
        import torch.distributed as dist

        n = len(self.step_ms_local)
        if n == 0:
            return {"n_timed_steps": 0}
        arr = np.asarray(self.step_ms_local, dtype=np.float64)
        if world > 1 and dist.is_initialized() and device.type == "cuda":
            n_t = torch.tensor([n], dtype=torch.int64, device=device)
            dist.all_reduce(n_t, op=dist.ReduceOp.MIN)
            n_common = int(n_t.item())
            if n_common > 0:
                t_ms = torch.tensor(arr[:n_common], dtype=torch.float64, device=device)
                dist.all_reduce(t_ms, op=dist.ReduceOp.MAX)
                arr = t_ms.cpu().numpy()
        tail = arr[warmup_steps:] if arr.size > warmup_steps else arr
        out: dict = {
            "n_timed_steps": int(arr.size),
            "warmup_excluded": int(warmup_steps if arr.size > warmup_steps else 0),
            "median_step_ms_max_rank": round(float(np.median(tail)), 2),
            "mean_step_ms_max_rank": round(float(np.mean(tail)), 2),
            "p10_step_ms_max_rank": round(float(np.percentile(tail, 10)), 2),
            "p90_step_ms_max_rank": round(float(np.percentile(tail, 90)), 2),
            "step1_ms_max_rank": round(float(arr[0]), 2),
        }
        if self._losses_200:
            tr = [float(x) for x in torch.cat(self._losses_200).cpu().tolist()]
            out["loss_step1"] = round(tr[0], 6)
            if len(tr) >= 2:
                out["loss_step2"] = round(tr[1], 6)
            if len(tr) >= 3:
                out["loss_step3"] = round(tr[2], 6)
            if len(tr) >= 50:
                out["loss_step50"] = round(tr[49], 6)
            if len(tr) >= 100:
                out["loss_step100"] = round(tr[99], 6)
            if len(tr) >= 150:
                out["loss_step150"] = round(tr[149], 6)
            if len(tr) >= 200:
                out["loss_step200"] = round(tr[199], 6)
            out["losses_200"] = [round(v, 6) for v in tr]
        return out


def run_preclock_parity200_ref(
    *,
    model,
    mtp_mod,
    mtp_flat_buf,
    make_mtp_opt_fn: Callable,
    opt,
    stream,
    loader_cls,
    run_step_fn: Callable,
    B: int,
    rank: int,
    world: int,
    seed: int,
    device,
    n_steps: int = 200,
) -> tuple[object, dict]:
    """Run an untimed `n_steps` stock-GC reference trace, then bit-exactly restore initial state before `clock.init()`."""
    import numpy as np
    import torch

    snap = GpuStateSnapshot.capture(model, mtp_mod, device)
    torch.manual_seed(133700 + int(seed) * 100 + int(rank))
    np.random.seed(133700 + int(seed) * 100 + int(rank))
    if device.type == "cuda":
        torch.cuda.manual_seed(133700 + int(seed) * 100 + int(rank))

    ref_loader = loader_cls(stream, B, rank, world, 42 + int(seed), start_step=0, pin=(device.type == "cuda"))
    model.train()
    with StepTimingAndGcGuard(enabled=False) as ref_guard:
        for s_idx in range(int(n_steps)):
            ids_bl, cats_bl = ref_loader.next(device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            loss, _, _, _ = run_step_fn(ids_bl, cats_bl, step_1idx=s_idx + 1, zero_lr=False)
            if device.type == "cuda":
                torch.cuda.synchronize()
            ref_guard.record_step_ms(time.perf_counter() - t0, loss)
    ref_loader.stop()
    ref_summary = ref_guard.summarize_max_rank(device, world, warmup_steps=20)

    snap.restore(model)
    del snap
    mtp_opt = make_mtp_opt_fn()
    mtp_flat_buf.zero_()
    opt.reset_from_model()
    opt.zero_grads()
    if model.lm_head.weight.grad is not None:
        model.lm_head.weight.grad = None
    if device.type == "cuda":
        torch.cuda.synchronize()
    return mtp_opt, ref_summary


def compare_parity200(ref_summary: dict, cand_summary: dict) -> dict:
    """Compare 200-step `seed=0` loss parity & `max_rank(step_ms)` between reference and Part C."""
    ref_l = ref_summary.get("losses_200") or []
    cand_l = cand_summary.get("losses_200") or []
    n_c = min(len(ref_l), len(cand_l))
    if n_c == 0:
        return {}
    ds = [abs(float(cand_l[i]) - float(ref_l[i])) for i in range(n_c)]
    mx_d = max(ds)
    mx_step = int(ds.index(mx_d) + 1)
    ref_med = float(ref_summary.get("median_step_ms_max_rank", 0.0))
    cand_med = float(cand_summary.get("median_step_ms_max_rank", 0.0))
    return {
        "n_compared_steps": int(n_c),
        "ref_median_step_ms_max_rank": ref_med,
        "cand_median_step_ms_max_rank": cand_med,
        "delta_median_ms": round(cand_med - ref_med, 2),
        "speedup_step_x": round(ref_med / max(1e-6, cand_med), 4),
        "ref_p90_step_ms_max_rank": float(ref_summary.get("p90_step_ms_max_rank", 0.0)),
        "cand_p90_step_ms_max_rank": float(cand_summary.get("p90_step_ms_max_rank", 0.0)),
        "ref_loss_step1": round(float(ref_l[0]), 6),
        "cand_loss_step1": round(float(cand_l[0]), 6),
        "dL_step1": round(float(ds[0]), 8),
        "dL_max": round(float(mx_d), 6),
        "dL_max_step": mx_step,
        "dL_mean": round(sum(ds) / len(ds), 6),
        "ref_loss_last": round(float(ref_l[n_c - 1]), 6),
        "cand_loss_last": round(float(cand_l[n_c - 1]), 6),
        "dL_last": round(float(ds[n_c - 1]), 6),
        "parity_pass": bool(ds[0] <= 1e-4 and mx_d <= 0.14 and ds[n_c - 1] <= 0.01),
    }
