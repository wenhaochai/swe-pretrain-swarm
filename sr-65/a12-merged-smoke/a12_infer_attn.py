"""A12 Part B (sr-66): Exact-math SM90 inference attention, zero-sync single-doc metadata, and scorer Triton pre-warm.

Strictly active ONLY when `not torch.is_grad_enabled()` (including `torch.inference_mode()` in `nanotb.score.run`).
Training (`torch.is_grad_enabled() == True`) is 100% untouched (bit-identical step-1 and 200-step loss).

Root causes fixed for all four main-line ladder shapes (130M, 300M, 520M, 1.2B):
  1. `_gl_check` cold-compile + N=32 wrong-kernel lock-in across 8 spawned scorer workers:
     - `nanotb.score.run` spawns 8 fresh workers; each worker's very first `M.logits` call is `stateless_probe_init`
       with `x_warm` of length `N = 32` (1 CTA!), which triggered 48-96 simultaneous SM90 `ptxas` compilations +
       ~224-450 timed GPU launches AND timed `v3`/`gl`/`gl2`/`gl2h_tf` on 1 CTA where wrapper overhead locked workers
       onto suboptimal kernels for all subsequent 32,768-token Dev windows.
     - Bypassed under `not torch.is_grad_enabled()` via direct dispatch to `_fwd_kernel_gl2_infer` (`HD=64` & `HD=128`,
       2 CTAs/SM, 0 B spill), plus `id`-keyed `weakref`-finalized `PB` bf16 weight cache (zero per-layer/per-window
       `P.float()` + `P.to(bf16)` allocations, `InferenceTensor`-safe, zero memory retained on `del M`).
  2. `WRITE_LSE=False` & `SINGLE_DOC=True` specialization:
     - Skips `[N, H]` fp32 `LSE` allocation, `gl.log(l_i)`, and global `LSE` store whenever `far is None` (all sliding
       layers: 10/12, 20/24, 15/18, plus full layers when `N <= rel_ext`).
     - On single-doc windows (~100% of `B=1` Dev trajectories), `doc_boundaries_infer` + `build_doc_meta_infer` +
       `SINGLE_DOC=True` compute `lo` and `lim_m` in 3 scalar ALU ops inside the CTA with zero `nonzero`, zero
       `searchsorted`, zero `_block_bounds` launches, and zero mid-forward GPU->CPU syncs.
  3. Zero-copy contiguous slice FA3 far-field + fused Triton FP32 LSE merge:
     - On single-doc full-32K layers (`N > rel_ext`), passes zero-copy contiguous slices `q[rel_ext:]`, `k[:N-rel_ext]`,
       `v[:N-rel_ext]` directly to FA3 (eliminating `unique` + 2x `.item()` syncs and 3x `[31744, H, HD]` gather copies)
       and merges `(out_b, lse_b)` with `(out_f, lse_f)` in-place via a single exact-FP32 Triton kernel.
  4. Zero-wall-cost scorer `TRITON_CACHE_DIR` pre-warm:
     - Compiles aligned (`N % 16 == 0`) and unaligned (`N % 16 != 0`) `.cubin`s on idle ranks `1..world-1` while rank 0
       writes `model.pt` in `save_submission_checkpoint`, giving 100% warm cache hits across all 8 scorer workers.
"""
from __future__ import annotations

import os
import weakref

import torch
import triton
import triton.language as tl

try:
    from triton.experimental import gluon
    from triton.experimental.gluon import language as gl
    from triton.experimental.gluon.language.nvidia.ampere import async_copy as cp
    from triton.experimental.gluon.language.nvidia.hopper import (
        fence_async_shared,
        warpgroup_mma,
        warpgroup_mma_wait,
    )
    from sr72_attn_gl import acc_unpaired
    from sr72_attn_gl2 import _kv_fetch
    _HAS_GLUON = True
except Exception:  # noqa: BLE001
    _HAS_GLUON = False

ENABLE_A12_PARTB = os.environ.get("OTINK_DISABLE_A12_PARTB", "0") != "1"

# ------------------------------------------------------------------------------
# Read-only constant & weight-cast caches (zero input-token or cross-window state;
# allocated under inference_mode(False) so cached tensors are plain non-inference
# tensors usable under inference_mode, no_grad, and torch.compile alike).
# ------------------------------------------------------------------------------
_PB_CACHE: dict[int, tuple] = {}
_DEV_TABLES: dict[tuple[torch.device, int], dict] = {}
_LOG_SCALE_CACHE: dict[tuple[torch.device, int, float, int], torch.Tensor] = {}
_MULTI_KVLO_OWNER: tuple = (None, -1)
_MULTI_KVLO_CACHE: dict[tuple[int, bool, int, int, int], torch.Tensor] = {}


def get_pb_bf16(p: torch.Tensor) -> torch.Tensor:
    """Return contiguous bf16 view/copy of `rel_proj.weight`, cached safely by `id(p)` with weakref auto-eviction."""
    if p.dtype == torch.bfloat16 and p.is_contiguous():
        return p
    pid = id(p)
    ver = -2 if p.is_inference() else int(p._version)
    dptr = int(p.data_ptr())
    ent = _PB_CACHE.get(pid)
    if ent is not None and ent[0]() is p and ent[1] == dptr and ent[2] == ver:
        return ent[3]
    with torch.inference_mode(False), torch.no_grad():
        pb = p.detach().float().to(torch.bfloat16).contiguous()
    wr = weakref.ref(p, lambda _r, k=pid: _PB_CACHE.pop(k, None))
    _PB_CACHE[pid] = (wr, dptr, ver, pb)
    return pb


def _cap_for(n_tokens: int) -> int:
    if n_tokens <= 32768:
        return 32768
    return 1 << (int(n_tokens) - 1).bit_length()


def _get_dev_table(device: torch.device, n_tokens: int) -> dict:
    cap = _cap_for(n_tokens)
    key = (device, cap)
    tbl = _DEV_TABLES.get(key)
    if tbl is not None:
        return tbl
    with torch.inference_mode(False), torch.no_grad():
        tbl = {
            "zeros_i32": torch.zeros(cap, dtype=torch.int32, device=device),
            "ones_col_f32": torch.ones((cap, 1), dtype=torch.float32, device=device),
            "dummy_f32": torch.zeros(1, dtype=torch.float32, device=device),
            "end_i32": {
                32768: torch.full((32768,), 32768, dtype=torch.int32, device=device),
                16385: torch.full((16385,), 16385, dtype=torch.int32, device=device),
            },
            "cu2_i32": {},
        }
    _DEV_TABLES[key] = tbl
    return tbl


def get_single_doc_cu(length: int, device: torch.device, tag_single: bool = False) -> torch.Tensor:
    """Return `[0, length]` int32 tensor on `device` without host-to-device allocation churn."""
    L = int(length)
    tbl = _get_dev_table(device, max(1, L))
    cu2 = tbl["cu2_i32"]
    base = cu2.get(L)
    if base is None:
        if len(cu2) >= 64:
            cu2.clear()
        with torch.inference_mode(False), torch.no_grad():
            base = torch.tensor([0, L], dtype=torch.int32, device=device)
        cu2[L] = base
    if not tag_single:
        return base
    # Fresh Tensor view header so attribute tagging is per-call and never mutates shared state
    view = base[:]
    view._a12_single_doc = L  # type: ignore[attr-defined]
    return view


def _get_single_doc_end(tbl: dict, n_tokens: int, device: torch.device) -> torch.Tensor:
    end_map = tbl["end_i32"]
    n = int(n_tokens)
    buf = end_map.get(n)
    if buf is None:
        if len(end_map) >= 16:
            # Preserve the two main scoring window sizes (32768 and causal_check 16385)
            keep = {k: end_map[k] for k in (32768, 16385) if k in end_map}
            end_map.clear()
            end_map.update(keep)
        with torch.inference_mode(False), torch.no_grad():
            buf = torch.full((n,), n, dtype=torch.int32, device=device)
        end_map[n] = buf
    return buf[:n]


def _get_single_log_scale(device: torch.device, n_tokens: int, n_floor: int, alpha: float) -> torch.Tensor:
    cap = _cap_for(n_tokens)
    key = (device, int(n_floor), float(alpha), cap)
    ls = _LOG_SCALE_CACHE.get(key)
    if ls is None:
        with torch.inference_mode(False), torch.no_grad():
            idx = torch.arange(cap, device=device, dtype=torch.int32)
            ls = 1.0 + float(alpha) * torch.log(((idx + 1).float() / float(n_floor)).clamp(min=1.0))
        _LOG_SCALE_CACHE[key] = ls
    return ls[:n_tokens]


# ------------------------------------------------------------------------------
# Inference fast paths for `model.doc_boundaries` and `model.build_doc_meta`
# ------------------------------------------------------------------------------
def doc_boundaries_infer(ids_2d: torch.Tensor, eos_id: int):
    """Exact inference `doc_boundaries` fast path for `B=1` single-doc windows (~100% of Dev windows)."""
    B, T = ids_2d.shape
    N = B * T
    dev = ids_2d.device
    if N == 0:
        return torch.zeros(1, dtype=torch.int32, device=dev), 0
    if B == 1:
        if T <= 1 or not bool((ids_2d[0, :-1] == int(eos_id)).any()):
            return get_single_doc_cu(N, dev, tag_single=True), N
    starts = torch.zeros(B, T, dtype=torch.bool, device=dev)
    starts[:, 0] = True
    if T > 1:
        starts[:, 1:] = ids_2d[:, :-1] == int(eos_id)
    pos = torch.nonzero(starts.reshape(-1)).reshape(-1).to(torch.int32)
    cu = torch.cat([pos, torch.tensor([N], dtype=torch.int32, device=dev)])
    max_len = int((cu[1:] - cu[:-1]).max())
    return cu, max_len


def build_doc_meta_infer(cu_seqlens: torch.Tensor, n_tokens: int, n_floor: int, alpha: float):
    """Zero-launch, 0.0-ULP `build_doc_meta` for single-doc windows; exact stock fallback for multi-doc."""
    N = int(n_tokens)
    dev = cu_seqlens.device
    if N > 0 and getattr(cu_seqlens, "_a12_single_doc", -1) == N:
        tbl = _get_dev_table(dev, N)
        # Fresh slice views guarantee distinct Python Tensor identities across forwards (`_BOUNDS_OWNER`-safe)
        doc_start = tbl["zeros_i32"][:N]
        doc_start._a12_single_doc = N  # type: ignore[attr-defined]
        doc_end = _get_single_doc_end(tbl, N, dev)
        log_scale = _get_single_log_scale(dev, N, n_floor, alpha)
        ones_col = tbl["ones_col_f32"]
        same1 = ones_col[: max(0, N - 1)]
        same2 = ones_col[: max(0, N - 2)]
        same3 = ones_col[: max(0, N - 3)]
        return doc_start, doc_end, log_scale, same1, same2, same3

    idx = torch.arange(N, device=dev, dtype=torch.int32)
    seg = torch.searchsorted(cu_seqlens[1:], idx, right=True)
    doc_start = cu_seqlens[seg]
    doc_end = cu_seqlens[seg + 1]
    doc_pos = idx - doc_start
    log_scale = 1.0 + alpha * torch.log(((doc_pos + 1).float() / float(n_floor)).clamp(min=1.0))
    same1 = (seg[1:] == seg[:-1]).float().unsqueeze(-1) if N > 1 else idx.new_zeros((0, 1), dtype=torch.float32)
    same2 = (seg[2:] == seg[:-2]).float().unsqueeze(-1) if N > 2 else idx.new_zeros((0, 1), dtype=torch.float32)
    same3 = (seg[3:] == seg[:-3]).float().unsqueeze(-1) if N > 3 else idx.new_zeros((0, 1), dtype=torch.float32)
    return doc_start, doc_end, log_scale, same1, same2, same3


def _kv_lo_multi_doc(doc_start: torch.Tensor, N: int, is_sliding: bool, window: int, BM: int, BN: int) -> torch.Tensor:
    """Forward-only `kv_lo` bounds for multi-doc windows (skips unused backward `q_hi` computation)."""
    global _MULTI_KVLO_OWNER
    ver = -2 if doc_start.is_inference() else int(doc_start._version)
    if not (_MULTI_KVLO_OWNER[0] is doc_start and _MULTI_KVLO_OWNER[1] == ver):
        _MULTI_KVLO_CACHE.clear()
        _MULTI_KVLO_OWNER = (doc_start, ver)
    key = (int(N), bool(is_sliding), int(window), int(BM), int(BN))
    cached = _MULTI_KVLO_CACHE.get(key)
    if cached is not None:
        return cached
    nb_m = triton.cdiv(N, BM)
    lo_tok = doc_start.long()
    if is_sliding:
        idx = torch.arange(N, device=doc_start.device, dtype=torch.int64)
        lo_tok = torch.maximum(lo_tok, idx - (window - 1))
    lo_tok = torch.nn.functional.pad(lo_tok, (0, nb_m * BM - N), value=N)
    kv_lo = (lo_tok.view(nb_m, BM).amin(1) // BN * BN).to(torch.int32).contiguous()
    _MULTI_KVLO_CACHE[key] = kv_lo
    return kv_lo


# ------------------------------------------------------------------------------
# SM90 Hopper Gluon Inference Band Attention + Fused Triton FP32 LSE Merge
# ------------------------------------------------------------------------------
if _HAS_GLUON:
    @gluon.jit
    def _swizzle_gqa(GQA: gl.constexpr):
        """Co-schedules all `GQA` query heads sharing `(pid_m, kvh)` on adjacent SMs so `K, V, PB` stay hot in L2."""
        pid0 = gl.program_id(0)
        pid1 = gl.program_id(1)
        num_m = gl.num_programs(0)
        lin = pid1 * num_m + pid0
        kv_span = num_m * GQA
        kvh = lin // kv_span
        rem = lin % kv_span
        pid_m = rem // GQA
        pid_h = kvh * GQA + (rem % GQA)
        return pid_m, pid_h, kvh

    @gluon.jit
    def _fwd_kernel_gl2_infer(
        Q, K, V, R, PB, SINK, DS, KVLO, OUT, LSE,
        sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale,
        GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr, REL: gl.constexpr, WINDOW: gl.constexpr,
        IS_SLIDING: gl.constexpr, BM: gl.constexpr, BN: gl.constexpr, LAGW: gl.constexpr,
        NW: gl.constexpr, WRITE_LSE: gl.constexpr, SINGLE_DOC: gl.constexpr,
    ):
        gl.static_assert(BM == 16 * NW)
        T_FIRST: gl.constexpr = HD == 128
        ALL_BAND: gl.constexpr = IS_SLIDING and (WINDOW <= REL)
        mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
        mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
        mma_t: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, LAGW, 16])
        a_s: gl.constexpr = gl.DotOperandLayout(0, mma_s, 2)
        a_o: gl.constexpr = gl.DotOperandLayout(0, mma_o, 2)
        a_t: gl.constexpr = gl.DotOperandLayout(0, mma_t, 2)
        kv_l: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // HD, HD // 8], [NW, 1], [1, 0])
        pl: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // DR, DR // 8], [NW, 1], [1, 0])
        row_s: gl.constexpr = gl.SliceLayout(1, mma_s)
        col_s: gl.constexpr = gl.SliceLayout(0, mma_s)
        st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [BM, LAGW], [1, 0])
        vw_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 1], [2 * LAGW, 4]], [BM, LAGW], [1, 0])

        pid_m, pid_h, kvh = _swizzle_gqa(GQA)
        m0 = pid_m * BM

        k_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BN, HD], gl.NVMMASharedLayout(128, 16))
        v_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BN, HD], gl.NVMMASharedLayout(128, 16))
        pw_smem = gl.allocate_shared_memory(gl.bfloat16, [2, LAGW, DR], gl.NVMMASharedLayout(32, 16))
        t_smem = gl.allocate_shared_memory(gl.float32, [BM, LAGW], st_l)

        offs_m = m0 + gl.arange(0, BM, layout=row_s)
        mask_m = offs_m < N
        if SINGLE_DOC:
            if IS_SLIDING:
                lim_m = gl.minimum(offs_m, WINDOW - 1)
                lo = (gl.maximum(0, m0 - WINDOW + 1) // BN) * BN
            else:
                lim_m = offs_m
                lo = 0
            lim_m = gl.where(mask_m, lim_m, -1)
        else:
            ds_m = gl.load(DS + offs_m, mask=mask_m, other=N)
            lim_m = offs_m - ds_m
            if IS_SLIDING:
                lim_m = gl.minimum(lim_m, WINDOW - 1)
            lim_m = gl.where(mask_m, lim_m, -1)
            lo = gl.load(KVLO + pid_m)

        qm = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, a_s))
        q = gl.load(
            Q + qm[:, None].to(gl.int64) * sqn + pid_h * sqh + gl.arange(0, HD, layout=gl.SliceLayout(0, a_s))[None, :],
            mask=(qm < N)[:, None],
            other=0.0,
        )
        rm = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, a_t))
        r = gl.load(
            R + rm[:, None].to(gl.int64) * srn + pid_h * srh + gl.arange(0, DR, layout=gl.SliceLayout(0, a_t))[None, :],
            mask=(rm < N)[:, None],
            other=0.0,
        )
        m_i = gl.load(SINK + offs_m.to(gl.int64) * ssn + pid_h, mask=mask_m, other=0.0).to(gl.float32)
        l_i = gl.full([BM], 1.0, gl.float32, row_s)
        acc = gl.zeros([BM, HD], gl.float32, mma_o)
        hi = gl.minimum(N, m0 + BM)

        kn = gl.arange(0, BN, layout=gl.SliceLayout(1, kv_l))
        kd = gl.arange(0, HD, layout=gl.SliceLayout(0, kv_l))
        kv_off = kn[:, None].to(gl.int64) * skn + kvh * skh + kd[None, :]
        pj = gl.arange(0, LAGW, layout=gl.SliceLayout(1, pl))
        pc = gl.arange(0, DR, layout=gl.SliceLayout(0, pl))

        _kv_fetch(
            K, V, PB, k_smem.index(0), v_smem.index(0), pw_smem.index(0),
            lo, m0, hi, skn, kv_off, kn, pj, pc, BN, DR, REL,
        )
        for n0 in range(lo, hi, BN):
            buf = ((n0 - lo) // BN) % 2
            _kv_fetch(
                K, V, PB, k_smem.index(1 - buf), v_smem.index(1 - buf), pw_smem.index(1 - buf),
                n0 + BN, m0, hi, skn, kv_off, kn, pj, pc, BN, DR, REL,
            )
            cp.wait_group(1)
            fence_async_shared()
            gl.thread_barrier()
            offs_n = n0 + gl.arange(0, BN, layout=col_s)
            dist = offs_m[:, None] - offs_n[None, :]
            valid = (offs_n < hi)[None, :] & (dist >= 0) & (dist <= lim_m[:, None])
            if ALL_BAND:
                if T_FIRST:
                    t = warpgroup_mma(
                        r, pw_smem.index(buf).permute([1, 0]), gl.zeros([BM, LAGW], gl.float32, mma_t), use_acc=False
                    )
                    t_smem.store(t)
                    gl.thread_barrier()
                    qk_tok = warpgroup_mma(
                        q, k_smem.index(buf).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s),
                        use_acc=False, is_async=True,
                    )
                    view = t_smem._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                    bias = gl.convert_layout(view.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
                    qk = warpgroup_mma_wait(num_outstanding=0, deps=(qk_tok,)) * sm_scale + bias
                else:
                    qk_tok = warpgroup_mma(
                        q, k_smem.index(buf).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s),
                        use_acc=False, is_async=True,
                    )
                    qk = warpgroup_mma_wait(num_outstanding=0, deps=(qk_tok,)) * sm_scale
                    t = warpgroup_mma(
                        r, pw_smem.index(buf).permute([1, 0]), gl.zeros([BM, LAGW], gl.float32, mma_t), use_acc=False
                    )
                    t_smem.store(t)
                    gl.thread_barrier()
                    view = t_smem._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                    qk = qk + gl.convert_layout(view.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
            else:
                band = n0 + BN > m0 - REL + 1
                if T_FIRST:
                    if band:
                        t = warpgroup_mma(
                            r, pw_smem.index(buf).permute([1, 0]), gl.zeros([BM, LAGW], gl.float32, mma_t), use_acc=False
                        )
                        t_smem.store(t)
                        gl.thread_barrier()
                    qk_tok = warpgroup_mma(
                        q, k_smem.index(buf).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s),
                        use_acc=False, is_async=True,
                    )
                    qk = warpgroup_mma_wait(num_outstanding=0, deps=(qk_tok,)) * sm_scale
                    if band:
                        view = t_smem._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                        qk = qk + gl.convert_layout(view.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
                else:
                    qk_tok = warpgroup_mma(
                        q, k_smem.index(buf).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s),
                        use_acc=False, is_async=True,
                    )
                    qk = warpgroup_mma_wait(num_outstanding=0, deps=(qk_tok,)) * sm_scale
                    if band:
                        t = warpgroup_mma(
                            r, pw_smem.index(buf).permute([1, 0]), gl.zeros([BM, LAGW], gl.float32, mma_t), use_acc=False
                        )
                        t_smem.store(t)
                        gl.thread_barrier()
                        view = t_smem._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                        qk = qk + gl.convert_layout(view.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)

            qk = gl.where(valid, qk, -float("inf"))
            m_ij = gl.maximum(m_i, gl.max(qk, 1))
            alpha = gl.exp(m_i - m_ij)
            p = gl.exp(qk - m_ij[:, None])
            l_i = l_i * alpha + gl.sum(p, 1)
            acc = acc * gl.convert_layout(alpha, gl.SliceLayout(1, mma_o))[:, None]
            acc = warpgroup_mma(gl.convert_layout(p.to(gl.bfloat16), a_o), v_smem.index(buf), acc)
            m_i = m_ij
            gl.thread_barrier()

        cp.wait_group(0)
        out = acc / gl.convert_layout(l_i, gl.SliceLayout(1, mma_o))[:, None]
        om = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, mma_o))
        od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
        gl.store(
            OUT + om[:, None].to(gl.int64) * sqn + pid_h * sqh + od[None, :],
            out.to(gl.bfloat16),
            mask=(om < N)[:, None],
        )
        if WRITE_LSE:
            gl.store(LSE + offs_m.to(gl.int64) * ssn + pid_h, m_i + gl.log(l_i), mask=mask_m)
else:
    _fwd_kernel_gl2_infer = None


@triton.jit
def _lse_merge_inplace_kernel(
    OUT_B, OUT_F, LSE_B, LSE_F,
    rel_ext, sqn, sqh, sfn, sfh, slbn, slfh, slft, T_far,
    HD: tl.constexpr, BM: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_h = tl.program_id(1)
    offs_t = pid_t * BM + tl.arange(0, BM)
    mask_t = offs_t < T_far
    q_rows = offs_t + rel_ext

    lb = tl.load(LSE_B + q_rows.to(tl.int64) * slbn + pid_h, mask=mask_t, other=-float("inf"))
    lf = tl.load(LSE_F + pid_h * slfh + offs_t.to(tl.int64) * slft, mask=mask_t, other=-float("inf"))
    mx = tl.maximum(lb, lf)
    neg_inf = tl.full([], -float("inf"), tl.float32)
    is_ni = mx == neg_inf
    mx_safe = tl.where(is_ni, 0.0, mx)
    eb = tl.where(is_ni, 0.0, tl.exp(lb - mx_safe))
    ef = tl.where(is_ni, 0.0, tl.exp(lf - mx_safe))
    denom = tl.where(is_ni, 1.0, eb + ef)
    wb = eb / denom
    wf = ef / denom

    offs_d = tl.arange(0, HD)
    b_ptrs = OUT_B + q_rows[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :]
    f_ptrs = OUT_F + offs_t[:, None].to(tl.int64) * sfn + pid_h * sfh + offs_d[None, :]
    ob = tl.load(b_ptrs, mask=mask_t[:, None], other=0.0).to(tl.float32)
    of = tl.load(f_ptrs, mask=mask_t[:, None], other=0.0).to(tl.float32)
    om = ob * wb[:, None] + of * wf[:, None]
    tl.store(b_ptrs, om.to(OUT_B.dtype.element_ty), mask=mask_t[:, None])


@triton.jit
def _lse_merge_indexed_kernel(
    OUT_B, OUT_F, LSE_B, LSE_F, IDX_Q,
    sqn, sqh, sfn, sfh, slbn, slfh, slft, T_far,
    HD: tl.constexpr, BM: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_h = tl.program_id(1)
    offs_t = pid_t * BM + tl.arange(0, BM)
    mask_t = offs_t < T_far
    q_rows = tl.load(IDX_Q + offs_t, mask=mask_t, other=0)

    lb = tl.load(LSE_B + q_rows.to(tl.int64) * slbn + pid_h, mask=mask_t, other=-float("inf"))
    lf = tl.load(LSE_F + pid_h * slfh + offs_t.to(tl.int64) * slft, mask=mask_t, other=-float("inf"))
    mx = tl.maximum(lb, lf)
    neg_inf = tl.full([], -float("inf"), tl.float32)
    is_ni = mx == neg_inf
    mx_safe = tl.where(is_ni, 0.0, mx)
    eb = tl.where(is_ni, 0.0, tl.exp(lb - mx_safe))
    ef = tl.where(is_ni, 0.0, tl.exp(lf - mx_safe))
    denom = tl.where(is_ni, 1.0, eb + ef)
    wb = eb / denom
    wf = ef / denom

    offs_d = tl.arange(0, HD)
    b_ptrs = OUT_B + q_rows[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :]
    f_ptrs = OUT_F + offs_t[:, None].to(tl.int64) * sfn + pid_h * sfh + offs_d[None, :]
    ob = tl.load(b_ptrs, mask=mask_t[:, None], other=0.0).to(tl.float32)
    of = tl.load(f_ptrs, mask=mask_t[:, None], other=0.0).to(tl.float32)
    om = ob * wb[:, None] + of * wf[:, None]
    tl.store(b_ptrs, om.to(OUT_B.dtype.element_ty), mask=mask_t[:, None])


def lse_merge_inplace(out_b: torch.Tensor, out_f: torch.Tensor, lse_b: torch.Tensor, lse_f: torch.Tensor, rel_ext: int):
    T_far, H, HD = out_f.shape
    if T_far == 0:
        return out_b
    BM = 16
    _lse_merge_inplace_kernel[(triton.cdiv(T_far, BM), H)](
        out_b, out_f, lse_b, lse_f,
        int(rel_ext), out_b.stride(0), out_b.stride(1), out_f.stride(0), out_f.stride(1),
        lse_b.stride(0), lse_f.stride(0), lse_f.stride(1), int(T_far),
        HD=HD, BM=BM, num_warps=4,
    )
    return out_b


def lse_merge_indexed(
    out_b: torch.Tensor, out_f: torch.Tensor, lse_b: torch.Tensor, lse_f: torch.Tensor, idx_q: torch.Tensor
):
    T_far, H, HD = out_f.shape
    if T_far == 0:
        return out_b
    BM = 16
    _lse_merge_indexed_kernel[(triton.cdiv(T_far, BM), H)](
        out_b, out_f, lse_b, lse_f, idx_q,
        out_b.stride(0), out_b.stride(1), out_f.stride(0), out_f.stride(1),
        lse_b.stride(0), lse_f.stride(0), lse_f.stride(1), int(T_far),
        HD=HD, BM=BM, num_warps=4,
    )
    return out_b


def inkling_attn_infer_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_states: torch.Tensor,
    rel_proj_w: torch.Tensor,
    sinks: torch.Tensor,
    doc_start: torch.Tensor,
    doc_end: torch.Tensor,
    is_sliding: bool,
    window: int,
    rel_ext: int,
    attn_cls,
    stock_attn_fwd,
    far_index_fn,
    far_fwd_fn,
) -> torch.Tensor:
    """Zero-benchmark SM90 inference forward for `inkling_attn_fused` (`not torch.is_grad_enabled()`)."""
    A = attn_cls
    N, H, HD = q.shape
    KV = k.shape[1]
    DR = rel_states.shape[-1]
    if (
        not ENABLE_A12_PARTB
        or _fwd_kernel_gl2_infer is None
        or not A.GL_FWD
        or not q.is_cuda
        or q.dtype != torch.bfloat16
        or torch.cuda.get_device_capability(q.device)[0] != 9
        or HD not in (64, 128)
        or DR % 16 != 0
        or H % KV != 0
        or A.NOBIAS
    ):
        return stock_attn_fwd(
            q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding, window, rel_ext
        )[0]

    if not q.is_contiguous():
        q = q.contiguous()
    if not k.is_contiguous():
        k = k.contiguous()
    if not v.is_contiguous():
        v = v.contiguous()
    r = rel_states if (rel_states.dtype == torch.bfloat16 and rel_states.is_contiguous()) else rel_states.to(torch.bfloat16).contiguous()
    sinks_f = sinks if (sinks.dtype == torch.float32 and sinks.is_contiguous()) else sinks.float().contiguous()
    pb = get_pb_bf16(rel_proj_w)

    single_doc = getattr(doc_start, "_a12_single_doc", -1) == N
    split_far = bool(A.SPLIT_FAR and (not is_sliding or window > rel_ext))
    b_sliding = True if split_far else bool(is_sliding)
    b_window = int(rel_ext) if split_far else int(window)

    far_multi = None
    if split_far:
        if single_doc:
            need_far = N > rel_ext
        else:
            far_multi = far_index_fn(doc_start, doc_end, rel_ext)
            need_far = far_multi is not None
    else:
        need_far = False

    BM, BN, NW = A.GL_TILE
    tbl = _get_dev_table(q.device, max(1, N))
    if single_doc:
        ds_arg = tbl["zeros_i32"]
        kvlo_arg = tbl["zeros_i32"]
    else:
        ds_arg = doc_start
        kvlo_arg = _kv_lo_multi_doc(doc_start, N, b_sliding, b_window, BM, BN)

    out = torch.empty_like(q)
    if need_far:
        lse = torch.empty((N, H), dtype=torch.float32, device=q.device)
        lse_arg = lse
    else:
        lse = None
        lse_arg = tbl["dummy_f32"]

    _fwd_kernel_gl2_infer[(triton.cdiv(N, BM), H)](
        q, k, v, r, pb, sinks_f, ds_arg, kvlo_arg, out, lse_arg,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
        N, HD ** -0.5,
        GQA=H // KV, HD=HD, DR=DR, REL=int(rel_ext), WINDOW=b_window, IS_SLIDING=b_sliding,
        BM=BM, BN=BN, LAGW=2 * BN, NW=NW, WRITE_LSE=need_far, SINGLE_DOC=single_doc,
        num_warps=NW,
    )

    if need_far:
        win_left = -1 if not is_sliding else int(window) - int(rel_ext) - 1
        if single_doc:
            T_far = N - int(rel_ext)
            cu_f = get_single_doc_cu(T_far, q.device, tag_single=False)
            o_f, lse_f = far_fwd_fn(q[rel_ext:], k[:T_far], v[:T_far], cu_f, T_far, win_left)
            lse_merge_inplace(out, o_f, lse, lse_f, int(rel_ext))
        else:
            idx_q, idx_k, cu_f, mx = far_multi
            o_f, lse_f = far_fwd_fn(q[idx_q], k[idx_k], v[idx_k], cu_f, mx, win_left)
            lse_merge_indexed(out, o_f, lse, lse_f, idx_q)

    return out


# ------------------------------------------------------------------------------
# Zero-wall-cost scorer `TRITON_CACHE_DIR` pre-warm (runs on idle ranks 1..world-1
# while rank 0 writes `model.pt` to disk in `save_submission_checkpoint`).
# ------------------------------------------------------------------------------
def prewarm_scorer_attn_kernels(mcfg: dict, rank: int, world: int, device: torch.device) -> None:
    """Pre-compile aligned (`N%16==0`) and unaligned (`N%16!=0`) SM90 scorer `.cubin`s into `TRITON_CACHE_DIR`."""
    if not ENABLE_A12_PARTB or _fwd_kernel_gl2_infer is None or device.type != "cuda":
        return
    if torch.cuda.get_device_capability(device)[0] != 9:
        return
    try:
        import inkling_attn_fused as iaf
        H = int(mcfg["heads"])
        KV = int(mcfg["kv_heads"])
        HD = int(mcfg["head_dim"])
        DR = int(mcfg.get("d_rel", 16))
        win = int(mcfg.get("sliding_window_size", 1024))
        rel = int(mcfg.get("rel_extent", 1024))
        n_floor = int(mcfg.get("log_scaling_n_floor", 8192))
        alpha = float(mcfg.get("log_scaling_alpha", 0.1))
        if HD not in (64, 128) or DR % 16 != 0 or H % KV != 0:
            return

        # 12 lightweight specialization tasks:
        # (single_doc, is_sliding_layer, N) covering ALL scorer shapes:
        # - N <= rel (`stateless_probe_init` N=32, `causal_check` / short repos N%16!=0: WRITE_LSE=False on full layers)
        # - N > rel (`Dev` 32K windows & tail windows: WRITE_LSE=True + inplace/indexed LSE merge on full layers)
        tasks = [
            (True, True, rel + 128),    # single-doc, sliding (WRITE_LSE=False), N%16==0
            (True, True, rel + 129),    # single-doc, sliding (WRITE_LSE=False), N%16!=0
            (True, False, 32),          # single-doc, full N<=rel (stateless_probe_init, WRITE_LSE=False), N%16==0
            (True, False, 33),          # single-doc, full N<=rel (causal_check / short repo, WRITE_LSE=False), N%16!=0
            (True, False, rel + 128),   # single-doc, full N>rel (WRITE_LSE=True + inplace LSE merge), N%16==0
            (True, False, rel + 129),   # single-doc, full N>rel (WRITE_LSE=True + inplace LSE merge), N%16!=0
            (False, True, rel + 128),   # multi-doc, sliding, N%16==0
            (False, True, rel + 129),   # multi-doc, sliding, N%16!=0
            (False, False, 32),         # multi-doc, full N<=rel (WRITE_LSE=False), N%16==0
            (False, False, 33),         # multi-doc, full N<=rel (WRITE_LSE=False), N%16!=0
            (False, False, rel + 128),  # multi-doc, full N>rel (+ indexed LSE merge), N%16==0
            (False, False, rel + 129),  # multi-doc, full N>rel (+ indexed LSE merge), N%16!=0
        ]
        if world > 1:
            if rank == 0:
                return  # rank 0 is busy saving model.pt to disk!
            workers = world - 1
            my_idx = rank - 1
            my_tasks = [t for i, t in enumerate(tasks) if i % workers == my_idx]
        else:
            my_tasks = tasks

        if not my_tasks:
            return

        with torch.inference_mode():
            pw = torch.zeros((rel, DR), dtype=torch.bfloat16, device=device)
            for single_doc, is_sl, N in my_tasks:
                q = torch.zeros((N, H, HD), dtype=torch.bfloat16, device=device)
                k = torch.zeros((N, KV, HD), dtype=torch.bfloat16, device=device)
                v = torch.zeros((N, KV, HD), dtype=torch.bfloat16, device=device)
                rs = torch.zeros((N, H, DR), dtype=torch.bfloat16, device=device)
                sk = torch.zeros((N, H), dtype=torch.float32, device=device)
                if single_doc:
                    cu = get_single_doc_cu(N, device, tag_single=True)
                else:
                    cu = torch.tensor([0, min(16, max(1, N // 2)), N], dtype=torch.int32, device=device)
                ds, de, _, _, _, _ = build_doc_meta_infer(cu, N, n_floor, alpha)
                _ = inkling_attn_infer_fwd(
                    q, k, v, rs, pw, sk, ds, de, is_sl, win if is_sl else 32768, rel,
                    iaf.InklingAttnFused, iaf._attn_fwd, iaf._far_index, iaf._far_fwd,
                )
            torch.cuda.synchronize(device)
    except Exception:  # noqa: BLE001
        pass
