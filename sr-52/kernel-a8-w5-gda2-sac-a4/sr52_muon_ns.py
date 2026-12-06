"""Area A8 Part B v5 (`sr-52`): Exact-Math SM90a Host-TMA + L2-Swizzled SYRK `PolarExpress` & Barrier-Free NorMuonH Shard Step.

Owns `optim_zero1.py:23-115` (`polar_express_fp32`, `norm_preserving`, `_muon_shard_step_{row,col}{,_wd}`) across all
four Inkling 2 main-line ladder shapes (`130M`, `300M`, `520M`, `1.2B`) at the exact same math and precision:
  1. Tier 1 (`M = min(d_out, d_in) <= 16`, e.g. `(8, 512)`, `(12, 768)`, `(16, 768)`, `(16, 1024)`, `(16, 2048)`):
     Single-launch persistent CTA-per-matrix Triton kernel (`_muon_small16_col_persistent_kernel`, `0/0 B` spill) fusing
     Pre-NS Nesterov momentum + Frobenius pre-norm + all 5 `PolarExpress` iterations + Post-NS NorMuonH `v_buf_sh` EMA +
     exact FP64 quadratic FBall retraction + `P_sh` FP32 & zero-copy `out_bf16` (`act_dtype`) shard output (~27 -> 1 launch).
  2. Tier 2 (`M > 16`, e.g. `128..2048 x 512..5696`):
     - Layout-matched single-pass Pre-NS prologue (`_muon_pre_ns_part1_kernel`, `BLOCK=512, ITEMS=8`: `40 regs`, `16 CTAs/SM`,
       `32 B` SMEM, `2 bar.sync` even with BF16 `g_raw_sh` + `ITEMS=4` `_muon_pre_ns_scale_kernel`, `0 B` SMEM, `0` barriers).
     - Symmetric 5-step `PolarExpress`: SM90 Hardware Host-TMA (`cp.async.bulk.tensor.2d`, `0 B` global scratch) + uniform
       diagonal single-load (`pid_m == pid_n`) + O(1) `GROUP_M=4` 2D block-triangular L2 swizzle across `S = X @ X.mT` and
       2-half `tl.split` `Q = b*S + c*(S @ S)` (`syrk_128_bk64_s3` `1 CTA/SM` keeping single `46.66 MB` `[2048, 5696]` shard
       in H100's `50 MB` L2, `syrk_128_s3` `2 CTAs/SM`, `hybrid_q64`, `cublas_pp`), with seamless non-TMA fallback.
     - Loop-hoisted FP64 register-accumulated Post-NS Pass 1 (`0` inner-loop barriers, `61x` fewer dynamic barriers on `1.2B`
       MLP) + zero-SMEM, zero-barrier `ITEMS_M=8, BN=512` Pass 2 (`17 ld.global.v4`, `0 B` spill), writing `P_sh` + `out_bf16`.
  3. Precision, Safety & Phase-2 `A8 + A9` Composition Contract:
     - Queries `torch.backends.cuda.matmul.allow_tf32` dynamically so `tl.dot` uses `"ieee"` when `allow_tf32=False`
       (strict IEEE-754 FP32 unit tests) and `"tf32"` when `allow_tf32=True` (matching `v1_130m/train.py` `torch.bmm`).
     - All momentum, variance EMA, Frobenius norms, and FBall retractions run in strict IEEE-754 FP32 / FP64 (`0/0 B` spill
       across all SM90a kernels, zero GPU->CPU `.item()` syncs, `torch.inference_mode()` safe, order-independent `A8`/`A9`/`SR26` install).
"""
from __future__ import annotations

import os
import torch

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
    if os.environ.get("TRITON_INTERPRET") == "1":
        import triton.runtime.interpreter as _ti
        if not getattr(_ti, "_sr52_np2_patched", False):
            _orig_patch_lt = _ti._patch_lang_tensor
            def _sr52_patch_lt(tensor, scope):
                _orig_patch_lt(tensor, scope)
                scope.set_attr(tensor, "__index__", lambda self: int(self.handle.data.item()))
            _ti._patch_lang_tensor = _sr52_patch_lt
            _ti._sr52_np2_patched = True
    try:
        from triton.tools.tensor_descriptor import TensorDescriptor as _TensorDescriptor
        _HAS_TMA = True
    except Exception:
        _TensorDescriptor = None
        _HAS_TMA = False
except Exception:
    triton = None
    tl = None
    _TensorDescriptor = None
    _HAS_TRITON = False
    _HAS_TMA = False

PE_COEFFS = (
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
)

if _HAS_TRITON:
    _PE0_A = tl.constexpr(PE_COEFFS[0][0])
    _PE0_B = tl.constexpr(PE_COEFFS[0][1])
    _PE0_C = tl.constexpr(PE_COEFFS[0][2])
    _PE1_A = tl.constexpr(PE_COEFFS[1][0])
    _PE1_B = tl.constexpr(PE_COEFFS[1][1])
    _PE1_C = tl.constexpr(PE_COEFFS[1][2])
    _PE2_A = tl.constexpr(PE_COEFFS[2][0])
    _PE2_B = tl.constexpr(PE_COEFFS[2][1])
    _PE2_C = tl.constexpr(PE_COEFFS[2][2])
    _PE3_A = tl.constexpr(PE_COEFFS[3][0])
    _PE3_B = tl.constexpr(PE_COEFFS[3][1])
    _PE3_C = tl.constexpr(PE_COEFFS[3][2])
    _PE4_A = tl.constexpr(PE_COEFFS[4][0])
    _PE4_B = tl.constexpr(PE_COEFFS[4][1])
    _PE4_C = tl.constexpr(PE_COEFFS[4][2])

# Selected NS implementation per `(per, M, N, allow_tf32)`: `"triton_syrk"` or `"cublas_pp"`.
NS_IMPL: dict[tuple[int, int, int, bool], str] = {}
ENABLED: bool = True


# -----------------------------------------------------------------------------
# Reference PyTorch implementations (CPU fallback & exact unit-test oracle)
# -----------------------------------------------------------------------------

def ref_polar_express_fp32(G: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    tr = G.shape[-2] > G.shape[-1]
    X = (G.mT if tr else G).float()
    X = X / (torch.linalg.matrix_norm(X, keepdim=True) * 1.02 + eps)
    for a, b, c in PE_COEFFS:
        S = X @ X.mT
        X = a * X + (b * S + c * (S @ S)) @ X
    return X.mT if tr else X


def ref_norm_preserving(P: torch.Tensor, U: torch.Tensor, lr, pn_target=None) -> torch.Tensor:
    pn = torch.linalg.matrix_norm(P, keepdim=True)
    un = torch.linalg.matrix_norm(U, keepdim=True).clamp(min=1e-10)
    newp = P - lr * U * pn / un
    tgt = pn if pn_target is None else pn_target
    return newp / torch.linalg.matrix_norm(newp, keepdim=True).clamp(min=1e-10) * tgt


def ref_muon_shard_step_row(
    P_sh, pn_init, g_raw_sh, buf_sh, v_buf_sh, clip_coef, mom, lr, v_alpha, bc2, fball_scale, act_dtype: torch.dtype
):
    g_sh = g_raw_sh.float() * clip_coef
    buf_sh.mul_(mom).add_(g_sh)
    U_sh = g_sh + mom * buf_sh
    O = ref_polar_express_fp32(U_sh)
    v_mean = O.square().mean(dim=-1, keepdim=True)
    v_buf_sh.lerp_(v_mean, v_alpha)
    v_hat = v_buf_sh / bc2
    O_eq = O * v_hat.clamp(min=1e-12).rsqrt()
    newP = ref_norm_preserving(P_sh, O_eq, lr, pn_target=pn_init * fball_scale)
    P_sh.copy_(newP)
    return newP.to(act_dtype)


def ref_muon_shard_step_col(
    P_sh, pn_init, g_raw_sh, buf_sh, v_buf_sh, clip_coef, mom, lr, v_alpha, bc2, fball_scale, act_dtype: torch.dtype
):
    g_sh = g_raw_sh.float() * clip_coef
    buf_sh.mul_(mom).add_(g_sh)
    U_sh = g_sh + mom * buf_sh
    O = ref_polar_express_fp32(U_sh)
    v_mean = O.square().mean(dim=-2, keepdim=True)
    v_buf_sh.lerp_(v_mean, v_alpha)
    v_hat = v_buf_sh / bc2
    O_eq = O * v_hat.clamp(min=1e-12).rsqrt()
    newP = ref_norm_preserving(P_sh, O_eq, lr, pn_target=pn_init * fball_scale)
    P_sh.copy_(newP)
    return newP.to(act_dtype)


def ref_muon_shard_step_row_wd(
    P_sh, pn_init, g_raw_sh, buf_sh, v_buf_sh, clip_coef, mom, lr, wd: float, v_alpha, bc2, fball_scale, act_dtype: torch.dtype
):
    g_sh = g_raw_sh.float() * clip_coef
    buf_sh.mul_(mom).add_(g_sh)
    U_sh = g_sh + mom * buf_sh
    O = ref_polar_express_fp32(U_sh)
    v_mean = O.square().mean(dim=-1, keepdim=True)
    v_buf_sh.lerp_(v_mean, v_alpha)
    v_hat = v_buf_sh / bc2
    O_eq = O * v_hat.clamp(min=1e-12).rsqrt()
    un = torch.linalg.matrix_norm(O_eq, keepdim=True).clamp(min=1e-10)
    cap_n = pn_init * fball_scale
    newP = P_sh * (1.0 - lr * wd) - lr * O_eq * (cap_n / un)
    new_n = torch.linalg.matrix_norm(newP, keepdim=True).clamp(min=1e-10)
    scale = torch.clamp(cap_n / new_n, max=1.0) * torch.clamp((0.25 * pn_init) / new_n, min=1.0)
    newP = newP * scale
    P_sh.copy_(newP)
    return newP.to(act_dtype)


def ref_muon_shard_step_col_wd(
    P_sh, pn_init, g_raw_sh, buf_sh, v_buf_sh, clip_coef, mom, lr, wd: float, v_alpha, bc2, fball_scale, act_dtype: torch.dtype
):
    g_sh = g_raw_sh.float() * clip_coef
    buf_sh.mul_(mom).add_(g_sh)
    U_sh = g_sh + mom * buf_sh
    O = ref_polar_express_fp32(U_sh)
    v_mean = O.square().mean(dim=-2, keepdim=True)
    v_buf_sh.lerp_(v_mean, v_alpha)
    v_hat = v_buf_sh / bc2
    O_eq = O * v_hat.clamp(min=1e-12).rsqrt()
    un = torch.linalg.matrix_norm(O_eq, keepdim=True).clamp(min=1e-10)
    cap_n = pn_init * fball_scale
    newP = P_sh * (1.0 - lr * wd) - lr * O_eq * (cap_n / un)
    new_n = torch.linalg.matrix_norm(newP, keepdim=True).clamp(min=1e-10)
    scale = torch.clamp(cap_n / new_n, max=1.0) * torch.clamp((0.25 * pn_init) / new_n, min=1.0)
    newP = newP * scale
    P_sh.copy_(newP)
    return newP.to(act_dtype)


# -----------------------------------------------------------------------------
# Per-device reusable workspace cache (inference_mode safe via torch.empty)
# -----------------------------------------------------------------------------

class _DeviceScalarCache:
    """Caches tiny 0-D scalar tensors when Python floats are passed instead of GPU tensors (zero VRAM footprint)."""

    def __init__(self, device: torch.device):
        self.device = device
        self.scalar_tmp: dict[tuple[float, bool], torch.Tensor] = {}

    def as_f32_tensor(self, val) -> torch.Tensor:
        if isinstance(val, torch.Tensor):
            return val
        fv = float(val)
        inf_mode = bool(torch.is_inference_mode_enabled())
        key = (fv, inf_mode)
        t = self.scalar_tmp.get(key)
        if t is None:
            t = torch.tensor(fv, dtype=torch.float32, device=self.device)
            self.scalar_tmp[key] = t
        return t


_SCALAR_CACHES: dict[int, _DeviceScalarCache] = {}


def _get_sc_cache(device: torch.device) -> _DeviceScalarCache:
    idx = 0 if device.index is None else int(device.index)
    sc = _SCALAR_CACHES.get(idx)
    if sc is None or sc.device != device:
        sc = _DeviceScalarCache(device)
        _SCALAR_CACHES[idx] = sc
    return sc


class _NSStreamWorkspace:
    """Stream-indexed stateless scratch buffers (`inference_mode(False)` safe; zero cross-call zeroing invariants)."""

    def __init__(self, device: torch.device):
        self.device = device
        self.tma_cache: dict[tuple[int, int, int, int, int], object] = {}
        with torch.inference_mode(False):
            self.x0_flat = torch.empty((0,), dtype=torch.float32, device=device)
            self.x1_flat = torch.empty((0,), dtype=torch.float32, device=device)
            self.s_flat = torch.empty((0,), dtype=torch.float32, device=device)
            self.q_flat = torch.empty((0,), dtype=torch.float32, device=device)
            self.inv_v_flat = torch.empty((0,), dtype=torch.float32, device=device)
            self.u_part = torch.empty((0,), dtype=torch.float64, device=device)
            self.sc_part = torch.empty((0,), dtype=torch.float64, device=device)

    def get_tma_2d(self, t3: torch.Tensor, BM: int, BK: int):
        B, R, C = int(t3.shape[0]), int(t3.shape[1]), int(t3.shape[2])
        rows = B * R
        key = (int(t3.data_ptr()), rows, C, BM, BK)
        desc = self.tma_cache.get(key)
        if desc is None or getattr(desc, "base", None).data_ptr() != key[0]:
            if len(self.tma_cache) >= 256:
                self.tma_cache.clear()
            desc = _TensorDescriptor(t3, [rows, C], [C, 1], [BM, BK])
            self.tma_cache[key] = desc
        return desc

    def get_small16(self, B: int, N: int) -> torch.Tensor:
        need = B * 16 * N
        if self.x0_flat.numel() < need:
            with torch.inference_mode(False):
                self.x0_flat = torch.empty((need,), dtype=torch.float32, device=self.device)
        return self.x0_flat.narrow(0, 0, need).view(B, 16, N)

    def get_tier2(
        self, B: int, M: int, N: int, v_len: int, n_cta_pre: int, n_cta_p1: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mn = B * M * N
        mm = B * M * M
        bv = B * v_len
        nu = B * n_cta_pre
        nsc = 3 * B * n_cta_p1
        with torch.inference_mode(False):
            if self.x0_flat.numel() < mn:
                self.x0_flat = torch.empty((mn,), dtype=torch.float32, device=self.device)
            if self.x1_flat.numel() < mn:
                self.x1_flat = torch.empty((mn,), dtype=torch.float32, device=self.device)
            if self.s_flat.numel() < mm:
                self.s_flat = torch.empty((mm,), dtype=torch.float32, device=self.device)
            if self.q_flat.numel() < mm:
                self.q_flat = torch.empty((mm,), dtype=torch.float32, device=self.device)
            if self.inv_v_flat.numel() < bv:
                self.inv_v_flat = torch.empty((bv,), dtype=torch.float32, device=self.device)
            if self.u_part.numel() < nu:
                self.u_part = torch.empty((nu,), dtype=torch.float64, device=self.device)
            if self.sc_part.numel() < nsc:
                self.sc_part = torch.empty((nsc,), dtype=torch.float64, device=self.device)
        return (
            self.x0_flat.narrow(0, 0, mn).view(B, M, N),
            self.x1_flat.narrow(0, 0, mn).view(B, M, N),
            self.s_flat.narrow(0, 0, mm).view(B, M, M),
            self.q_flat.narrow(0, 0, mm).view(B, M, M),
            self.inv_v_flat.narrow(0, 0, bv).view(B, v_len),
            self.u_part.narrow(0, 0, nu),
            self.sc_part.narrow(0, 0, nsc),
        )


_STREAM_WORKSPACES: dict[tuple[int, int], _NSStreamWorkspace] = {}


def _get_stream_ws(device: torch.device) -> _NSStreamWorkspace:
    idx = 0 if device.index is None else int(device.index)
    s_id = int(torch.cuda.current_stream(device).cuda_stream) if device.type == "cuda" else 0
    key = (idx, s_id)
    ws = _STREAM_WORKSPACES.get(key)
    if ws is None or ws.device != device:
        ws = _NSStreamWorkspace(device)
        _STREAM_WORKSPACES[key] = ws
    return ws


def clear_workspaces() -> None:
    """Releases cached scratch workspaces (e.g. between benchmark shapes/arms for clean peak-HBM measurement)."""
    _STREAM_WORKSPACES.clear()


def _allow_tf32() -> bool:
    return bool(torch.backends.cuda.matmul.allow_tf32)


_SM90_CAP_CACHE: dict[int, bool] = {}


def _sm_at_least_90(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    idx = 0 if device.index is None else int(device.index)
    ok = _SM90_CAP_CACHE.get(idx)
    if ok is None:
        maj, _ = torch.cuda.get_device_capability(device)
        ok = int(maj) >= 9
        _SM90_CAP_CACHE[idx] = ok
    return ok


def _can_use_host_tma(device: torch.device, M: int, N: int, BM: int, *tensors: torch.Tensor) -> bool:
    if (not _HAS_TMA) or os.environ.get("TRITON_INTERPRET") == "1":
        return False
    if M <= 0 or N <= 0 or (M % BM) != 0 or (M & 3) != 0 or (N & 3) != 0:
        return False
    if not _sm_at_least_90(device):
        return False
    for t in tensors:
        if (int(t.data_ptr()) & 15) != 0:
            return False
    return True


# -----------------------------------------------------------------------------
# SM90 Triton Kernels
# -----------------------------------------------------------------------------

if _HAS_TRITON:

    @triton.jit
    def _pe_coeffs_at(step_idx):
        a = tl.where(step_idx == 0, _PE0_A, tl.where(step_idx == 1, _PE1_A, tl.where(step_idx == 2, _PE2_A, _PE3_A)))
        b = tl.where(step_idx == 0, _PE0_B, tl.where(step_idx == 1, _PE1_B, tl.where(step_idx == 2, _PE2_B, _PE3_B)))
        c = tl.where(step_idx == 0, _PE0_C, tl.where(step_idx == 1, _PE1_C, tl.where(step_idx == 2, _PE2_C, _PE3_C)))
        return a, b, c

    @triton.jit
    def _polar_small16_kernel(
        G_ptr,
        Out_ptr,
        ws_ptr,
        M,
        N,
        stride_gb,
        stride_gm,
        stride_gn,
        stride_ob,
        stride_om,
        stride_on,
        eps,
        BN: tl.constexpr,
    ):
        """Standalone `polar_express_fp32` persistent 1-CTA-per-matrix kernel for `M <= 16 <= N` (strict IEEE-754 FP32)."""
        PREC: tl.constexpr = "ieee"
        b = tl.program_id(0)
        rm = tl.arange(0, 16)
        mask_m = rm < M
        base_ws = b * 16 * N

        u_sq = tl.zeros((), dtype=tl.float64)
        for n0 in tl.range(0, N, BN, num_stages=1):
            rn = n0 + tl.arange(0, BN)
            mask = mask_m[:, None] & (rn[None, :] < N)
            g = tl.load(G_ptr + b * stride_gb + rm[:, None] * stride_gm + rn[None, :] * stride_gn, mask=mask, other=0.0).to(tl.float32)
            tl.store(ws_ptr + base_ws + rm[:, None] * N + rn[None, :], g, mask=mask)
            g64 = g.to(tl.float64)
            u_sq += tl.sum(g64 * g64)

        tl.debug_barrier()
        inv_norm = (1.0 / (tl.math.sqrt(u_sq) * 1.02 + eps)).to(tl.float32)
        for n0 in tl.range(0, N, BN, num_stages=1):
            rn = n0 + tl.arange(0, BN)
            mask = mask_m[:, None] & (rn[None, :] < N)
            g = tl.load(ws_ptr + base_ws + rm[:, None] * N + rn[None, :], mask=mask, other=0.0)
            tl.store(ws_ptr + base_ws + rm[:, None] * N + rn[None, :], g * inv_norm, mask=mask)
        tl.debug_barrier()

        for step_idx in tl.range(0, 4, num_stages=1):
            a_c, b_c, c_c = _pe_coeffs_at(step_idx)
            s_acc = tl.zeros((16, 16), dtype=tl.float32)
            for n0 in tl.range(0, N, BN, num_stages=1):
                rn = n0 + tl.arange(0, BN)
                mask = mask_m[:, None] & (rn[None, :] < N)
                x_tile = tl.load(ws_ptr + base_ws + rm[:, None] * N + rn[None, :], mask=mask, other=0.0)
                s_acc = tl.dot(x_tile, tl.trans(x_tile), s_acc, input_precision=PREC)
            q_mat = s_acc * b_c + tl.dot(s_acc, s_acc, input_precision=PREC) * c_c
            tl.debug_barrier()
            for n0 in tl.range(0, N, BN, num_stages=1):
                rn = n0 + tl.arange(0, BN)
                mask = mask_m[:, None] & (rn[None, :] < N)
                x_tile = tl.load(ws_ptr + base_ws + rm[:, None] * N + rn[None, :], mask=mask, other=0.0)
                x_new = x_tile * a_c + tl.dot(q_mat, x_tile, input_precision=PREC)
                tl.store(ws_ptr + base_ws + rm[:, None] * N + rn[None, :], x_new, mask=mask)
            tl.debug_barrier()

        s_acc4 = tl.zeros((16, 16), dtype=tl.float32)
        for n0 in tl.range(0, N, BN, num_stages=1):
            rn = n0 + tl.arange(0, BN)
            mask = mask_m[:, None] & (rn[None, :] < N)
            x_tile = tl.load(ws_ptr + base_ws + rm[:, None] * N + rn[None, :], mask=mask, other=0.0)
            s_acc4 = tl.dot(x_tile, tl.trans(x_tile), s_acc4, input_precision=PREC)
        q4 = s_acc4 * _PE4_B + tl.dot(s_acc4, s_acc4, input_precision=PREC) * _PE4_C
        tl.debug_barrier()

        for n0 in tl.range(0, N, BN, num_stages=1):
            rn = n0 + tl.arange(0, BN)
            mask = mask_m[:, None] & (rn[None, :] < N)
            x_tile = tl.load(ws_ptr + base_ws + rm[:, None] * N + rn[None, :], mask=mask, other=0.0)
            o_tile = x_tile * _PE4_A + tl.dot(q4, x_tile, input_precision=PREC)
            tl.store(Out_ptr + b * stride_ob + rm[:, None] * stride_om + rn[None, :] * stride_on, o_tile, mask=mask)

    @triton.jit
    def _muon_small16_col_persistent_kernel(
        P_ptr,
        pn_init_ptr,
        G_ptr,
        Buf_ptr,
        V_ptr,
        Out_ptr,
        ws_ptr,
        clip_ptr,
        mom_ptr,
        lr_ptr,
        va_ptr,
        bc2_ptr,
        fbs_ptr,
        wd,
        M,
        N,
        eps,
        HAS_WD: tl.constexpr,
        OUT_BF16: tl.constexpr,
        BN: tl.constexpr,
    ):
        """Single-launch persistent NorMuonH shard step for `M <= 16 < N` (`v_dim = -2`, strict IEEE-754 FP32)."""
        PREC: tl.constexpr = "ieee"
        b = tl.program_id(0)
        rm = tl.arange(0, 16)
        mask_m = rm < M
        base_mat = b * M * N
        base_ws = b * 16 * N

        clip = tl.load(clip_ptr).to(tl.float32)
        mom = tl.load(mom_ptr).to(tl.float32)

        # 1. Pre-NS: g_sh = g_raw * clip, buf = mom * buf + g_sh, U = g_sh + mom * buf, ||U||_F^2
        u_sq_pre = tl.zeros((), dtype=tl.float64)
        for n0 in tl.range(0, N, BN, num_stages=1):
            rn = n0 + tl.arange(0, BN)
            mask = mask_m[:, None] & (rn[None, :] < N)
            offs = base_mat + rm[:, None] * N + rn[None, :]
            g = tl.load(G_ptr + offs, mask=mask, other=0.0).to(tl.float32) * clip
            buf_old = tl.load(Buf_ptr + offs, mask=mask, other=0.0)
            buf_new = mom * buf_old + g
            tl.store(Buf_ptr + offs, buf_new, mask=mask)
            u = g + mom * buf_new
            tl.store(ws_ptr + base_ws + rm[:, None] * N + rn[None, :], u, mask=mask)
            u64 = u.to(tl.float64)
            u_sq_pre += tl.sum(u64 * u64)

        tl.debug_barrier()
        inv_norm = (1.0 / (tl.math.sqrt(u_sq_pre) * 1.02 + eps)).to(tl.float32)
        for n0 in tl.range(0, N, BN, num_stages=1):
            rn = n0 + tl.arange(0, BN)
            mask = mask_m[:, None] & (rn[None, :] < N)
            u = tl.load(ws_ptr + base_ws + rm[:, None] * N + rn[None, :], mask=mask, other=0.0)
            tl.store(ws_ptr + base_ws + rm[:, None] * N + rn[None, :], u * inv_norm, mask=mask)
        tl.debug_barrier()

        # 2. PolarExpress steps 0..3 as compact runtime loop (zero unroll register bloat)
        for step_idx in tl.range(0, 4, num_stages=1):
            a_c, b_c, c_c = _pe_coeffs_at(step_idx)
            s_acc = tl.zeros((16, 16), dtype=tl.float32)
            for n0 in tl.range(0, N, BN, num_stages=1):
                rn = n0 + tl.arange(0, BN)
                mask = mask_m[:, None] & (rn[None, :] < N)
                x_tile = tl.load(ws_ptr + base_ws + rm[:, None] * N + rn[None, :], mask=mask, other=0.0)
                s_acc = tl.dot(x_tile, tl.trans(x_tile), s_acc, input_precision=PREC)
            q_mat = s_acc * b_c + tl.dot(s_acc, s_acc, input_precision=PREC) * c_c
            tl.debug_barrier()
            for n0 in tl.range(0, N, BN, num_stages=1):
                rn = n0 + tl.arange(0, BN)
                mask = mask_m[:, None] & (rn[None, :] < N)
                x_tile = tl.load(ws_ptr + base_ws + rm[:, None] * N + rn[None, :], mask=mask, other=0.0)
                x_new = x_tile * a_c + tl.dot(q_mat, x_tile, input_precision=PREC)
                tl.store(ws_ptr + base_ws + rm[:, None] * N + rn[None, :], x_new, mask=mask)
            tl.debug_barrier()

        s_acc4 = tl.zeros((16, 16), dtype=tl.float32)
        for n0 in tl.range(0, N, BN, num_stages=1):
            rn = n0 + tl.arange(0, BN)
            mask = mask_m[:, None] & (rn[None, :] < N)
            x_tile = tl.load(ws_ptr + base_ws + rm[:, None] * N + rn[None, :], mask=mask, other=0.0)
            s_acc4 = tl.dot(x_tile, tl.trans(x_tile), s_acc4, input_precision=PREC)
        q4 = s_acc4 * _PE4_B + tl.dot(s_acc4, s_acc4, input_precision=PREC) * _PE4_C
        tl.debug_barrier()

        # 3. Fused step-4 output + column `v_buf_sh` update + `O_eq` + exact FP64 `(u_sq, wu_dot, w_sq)`
        va = tl.load(va_ptr).to(tl.float32)
        bc2 = tl.load(bc2_ptr).to(tl.float32)
        inv_m = tl.div_rn(1.0, M.to(tl.float32))
        u_sq = tl.zeros((), dtype=tl.float64)
        wu_dot = tl.zeros((), dtype=tl.float64)
        w_sq = tl.zeros((), dtype=tl.float64)

        for n0 in tl.range(0, N, BN, num_stages=1):
            rn = n0 + tl.arange(0, BN)
            mask_n = rn < N
            mask = mask_m[:, None] & mask_n[None, :]
            offs = base_mat + rm[:, None] * N + rn[None, :]

            x_tile = tl.load(ws_ptr + base_ws + rm[:, None] * N + rn[None, :], mask=mask, other=0.0)
            o_tile = x_tile * _PE4_A + tl.dot(q4, x_tile, input_precision=PREC)
            o_tile = tl.where(mask, o_tile, 0.0)

            v_mean = tl.sum(o_tile * o_tile, axis=0) * inv_m
            v_offs = b * N + rn
            v_old = tl.load(V_ptr + v_offs, mask=mask_n, other=0.0)
            v_new = v_old + va * (v_mean - v_old)
            tl.store(V_ptr + v_offs, v_new, mask=mask_n)

            bc2_vec = tl.zeros((BN,), dtype=tl.float32) + bc2
            inv_v = tl.rsqrt(tl.maximum(tl.div_rn(v_new, bc2_vec), 1e-12))
            o_eq = tl.where(mask, o_tile * inv_v[None, :], 0.0)
            tl.store(ws_ptr + base_ws + rm[:, None] * N + rn[None, :], o_eq, mask=mask)

            p_tile = tl.load(P_ptr + offs, mask=mask, other=0.0)
            p64 = p_tile.to(tl.float64)
            oe64 = o_eq.to(tl.float64)
            u_sq += tl.sum(oe64 * oe64)
            wu_dot += tl.sum(p64 * oe64)
            w_sq += tl.sum(p64 * p64)

        tl.debug_barrier()

        # 4. Exact FP64 quadratic sphere / FBall retraction
        lr = tl.load(lr_ptr).to(tl.float32)
        fbs = tl.load(fbs_ptr).to(tl.float32)
        pn_i = tl.load(pn_init_ptr + b).to(tl.float32)
        un = tl.maximum(tl.math.sqrt(u_sq), 1e-10)
        cap_n = (pn_i * fbs).to(tl.float64)
        lr64 = lr.to(tl.float64)
        if HAS_WD:
            decay64 = 1.0 - lr64 * wd
            alpha64 = lr64 * cap_n / un
            new_sq = decay64 * decay64 * w_sq - 2.0 * decay64 * alpha64 * wu_dot + alpha64 * alpha64 * u_sq
            new_n = tl.maximum(tl.math.sqrt(tl.maximum(new_sq, 0.0)), 1e-10)
            floor_n = 0.25 * pn_i.to(tl.float64)
            scale64 = tl.minimum(cap_n / new_n, 1.0) * tl.maximum(floor_n / new_n, 1.0)
        else:
            pn = tl.math.sqrt(w_sq)
            decay64 = tl.full((), 1.0, dtype=tl.float64)
            alpha64 = lr64 * pn / un
            new_sq = w_sq - 2.0 * alpha64 * wu_dot + alpha64 * alpha64 * u_sq
            new_n = tl.maximum(tl.math.sqrt(tl.maximum(new_sq, 0.0)), 1e-10)
            scale64 = cap_n / new_n

        decay = decay64.to(tl.float32)
        alpha = alpha64.to(tl.float32)
        scale = scale64.to(tl.float32)

        for n0 in tl.range(0, N, BN, num_stages=1):
            rn = n0 + tl.arange(0, BN)
            mask = mask_m[:, None] & (rn[None, :] < N)
            offs = base_mat + rm[:, None] * N + rn[None, :]
            p_tile = tl.load(P_ptr + offs, mask=mask, other=0.0)
            o_eq = tl.load(ws_ptr + base_ws + rm[:, None] * N + rn[None, :], mask=mask, other=0.0)
            p_new = (decay * p_tile - alpha * o_eq) * scale
            tl.store(P_ptr + offs, p_new, mask=mask)
            if OUT_BF16:
                tl.store(Out_ptr + offs, p_new.to(tl.bfloat16), mask=mask)
            else:
                tl.store(Out_ptr + offs, p_new, mask=mask)

    @triton.jit
    def _muon_pre_ns_part1_kernel(
        G_ptr,
        Buf_ptr,
        X_ptr,
        u_part_ptr,
        clip_ptr,
        mom_ptr,
        MN,
        n_cta_pre,
        BLOCK: tl.constexpr,
        ITEMS_PER_CTA: tl.constexpr,
    ):
        """Zero-atomic Pre-NS prologue: updates `buf_sh`, writes `U_sh`, stores per-CTA FP64 `||U_cta||_F^2`."""
        b = tl.program_id(0)
        pid = tl.program_id(1)
        clip = tl.load(clip_ptr).to(tl.float32)
        mom = tl.load(mom_ptr).to(tl.float32)
        base = b * MN
        start = pid * (BLOCK * ITEMS_PER_CTA)
        acc_vec = tl.zeros((BLOCK,), dtype=tl.float64)
        for it in tl.static_range(ITEMS_PER_CTA):
            offs = start + it * BLOCK + tl.arange(0, BLOCK)
            mask = offs < MN
            g = tl.load(G_ptr + base + offs, mask=mask, other=0.0).to(tl.float32) * clip
            buf_old = tl.load(Buf_ptr + base + offs, mask=mask, other=0.0)
            buf_new = mom * buf_old + g
            tl.store(Buf_ptr + base + offs, buf_new, mask=mask)
            u = g + mom * buf_new
            tl.store(X_ptr + base + offs, u, mask=mask)
            u64 = tl.where(mask, u, 0.0).to(tl.float64)
            acc_vec += u64 * u64
        tl.store(u_part_ptr + b * n_cta_pre + pid, tl.sum(acc_vec, axis=0))

    @triton.jit
    def _muon_pre_ns_scale_kernel(
        X_ptr,
        u_part_ptr,
        MN,
        n_cta_pre,
        eps,
        BLOCK: tl.constexpr,
        ITEMS_PER_CTA: tl.constexpr,
    ):
        """Deterministic fixed-tree FP64 partial reduction of `u_part_ptr` + vectorized in-place `1 / (||U||_F * 1.02 + eps)`."""
        b = tl.program_id(0)
        pid_1 = tl.program_id(1)
        tid = tl.arange(0, BLOCK)
        u_acc = tl.zeros((BLOCK,), dtype=tl.float64)
        p_base = u_part_ptr + b * n_cta_pre
        for r0 in tl.range(0, n_cta_pre, BLOCK):
            idx = r0 + tid
            u_acc += tl.load(p_base + idx, mask=idx < n_cta_pre, other=0.0)
        u_sq = tl.sum(u_acc, axis=0)
        inv_norm = (1.0 / (tl.math.sqrt(u_sq) * 1.02 + eps)).to(tl.float32)
        base = b * MN
        start = pid_1 * (BLOCK * ITEMS_PER_CTA)
        for it in tl.static_range(ITEMS_PER_CTA):
            offs = start + it * BLOCK + tl.arange(0, BLOCK)
            mask = offs < MN
            x = tl.load(X_ptr + base + offs, mask=mask, other=0.0)
            tl.store(X_ptr + base + offs, x * inv_norm, mask=mask)

    @triton.jit
    def _polar_copy_norm_part1_kernel(
        G_ptr,
        X_ptr,
        u_part_ptr,
        M,
        N,
        n_cta_c,
        stride_gb,
        stride_gm,
        stride_gn,
        BM: tl.constexpr,
        BN: tl.constexpr,
    ):
        b = tl.program_id(0)
        pid = tl.program_id(1)
        n_tiles_n = tl.cdiv(N, BN)
        pid_m = pid // n_tiles_n
        pid_n = pid - pid_m * n_tiles_n
        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BN + tl.arange(0, BN)
        mask = (rm[:, None] < M) & (rn[None, :] < N)
        g = tl.load(G_ptr + b * stride_gb + rm[:, None] * stride_gm + rn[None, :] * stride_gn, mask=mask, other=0.0).to(tl.float32)
        tl.store(X_ptr + b * M * N + rm[:, None] * N + rn[None, :], g, mask=mask)
        g64 = g.to(tl.float64)
        tl.store(u_part_ptr + b * n_cta_c + pid, tl.sum(g64 * g64))

    @triton.jit
    def _tri_block_swizzle(pid_tri, T, GROUP: tl.constexpr):
        """Exact O(1) 2D block-triangular L2 swizzle mapping `0..T*(T+1)//2 - 1` -> `(pid_m <= pid_n)`."""
        c = ((tl.math.sqrt((8 * pid_tri + 1).to(tl.float64)) - 1.0) * 0.5).to(tl.int32)
        c = tl.where((c + 1) * (c + 2) // 2 <= pid_tri, c + 1, c)
        c = tl.where(c * (c + 1) // 2 > pid_tri, c - 1, c)
        s = c // GROUP
        n0 = s * GROUP
        n1 = tl.minimum(n0 + GROUP, T)
        w = n1 - n0
        base_strip = (n0 * (n0 + 1)) // 2
        local = pid_tri - base_strip
        rect_cnt = n0 * w
        in_rect = local < rect_cnt
        l_rect = tl.where(in_rect, local, 0)
        blk_sz = GROUP * w
        mg = l_rect // blk_sz
        rem = l_rect - mg * blk_sz
        m_base = mg * GROUP
        m_span = tl.maximum(tl.minimum(GROUP, n0 - m_base), 1)
        pid_n_rect = n0 + (rem // m_span)
        pid_m_rect = m_base + (rem % m_span)
        l_tri = tl.where(in_rect, 0, local - rect_cnt)
        ct = ((tl.math.sqrt((8 * l_tri + 1).to(tl.float64)) - 1.0) * 0.5).to(tl.int32)
        ct = tl.where((ct + 1) * (ct + 2) // 2 <= l_tri, ct + 1, ct)
        ct = tl.where(ct * (ct + 1) // 2 > l_tri, ct - 1, ct)
        pid_n_tri = n0 + ct
        pid_m_tri = n0 + (l_tri - (ct * (ct + 1)) // 2)
        return tl.where(in_rect, pid_m_rect, pid_m_tri), tl.where(in_rect, pid_n_rect, pid_n_tri)

    @triton.jit
    def _syrk_xxt_host_tma_kernel(
        desc_x,
        S_ptr,
        M,
        N,
        ALLOW_TF32: tl.constexpr,
        BM: tl.constexpr,
        BK: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        """SM90 Hardware-TMA (`cp.async.bulk.tensor.2d`) + diagonal single-load + 2D-swizzled `S = X @ X.mT`."""
        PREC: tl.constexpr = "tf32" if ALLOW_TF32 else "ieee"
        b = tl.program_id(1)
        n_tiles = tl.cdiv(M, BM)
        pid_m, pid_n = _tri_block_swizzle(tl.program_id(0), n_tiles, GROUP_M)
        row_a = b * M + pid_m * BM
        acc = tl.zeros((BM, BM), dtype=tl.float32)
        if pid_m == pid_n:
            for k0 in tl.range(0, N, BK):
                a_tile = desc_x.load([row_a, k0])
                acc = tl.dot(a_tile, tl.trans(a_tile), acc, input_precision=PREC)
        else:
            row_b = b * M + pid_n * BM
            for k0 in tl.range(0, N, BK):
                a_tile = desc_x.load([row_a, k0])
                b_tile = desc_x.load([row_b, k0])
                acc = tl.dot(a_tile, tl.trans(b_tile), acc, input_precision=PREC)

        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BM + tl.arange(0, BM)
        mask_m = rm < M
        mask_n = rn < M
        base_s = b * M * M
        tl.store(S_ptr + base_s + rm[:, None] * M + rn[None, :], acc, mask=mask_m[:, None] & mask_n[None, :])
        if pid_m < pid_n:
            tl.store(S_ptr + base_s + rn[:, None] * M + rm[None, :], tl.trans(acc), mask=mask_n[:, None] & mask_m[None, :])

    @triton.jit
    def _syrk_q_ss_host_tma_kernel(
        desc_s,
        S_ptr,
        Q_ptr,
        M,
        b_coeff,
        c_coeff,
        ALLOW_TF32: tl.constexpr,
        BM: tl.constexpr,
        BK: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        """SM90 Hardware-TMA + diagonal single-load + 2D-swizzled `Q = b_coeff * S + c_coeff * (S @ S)`."""
        PREC: tl.constexpr = "tf32" if ALLOW_TF32 else "ieee"
        HALF: tl.constexpr = BM // 2
        b = tl.program_id(1)
        n_tiles = tl.cdiv(M, BM)
        pid_m, pid_n = _tri_block_swizzle(tl.program_id(0), n_tiles, GROUP_M)
        row_a = b * M + pid_m * BM
        acc = tl.zeros((BM, BM), dtype=tl.float32)
        if pid_m == pid_n:
            for k0 in tl.range(0, M, BK):
                a_tile = desc_s.load([row_a, k0])
                acc = tl.dot(a_tile, tl.trans(a_tile), acc, input_precision=PREC)
        else:
            row_b = b * M + pid_n * BM
            for k0 in tl.range(0, M, BK):
                a_tile = desc_s.load([row_a, k0])
                b_tile = desc_s.load([row_b, k0])
                acc = tl.dot(a_tile, tl.trans(b_tile), acc, input_precision=PREC)

        acc0, acc1 = tl.split(tl.permute(tl.reshape(acc, (2, HALF, BM)), (1, 2, 0)))
        base_s = b * M * M
        rn = pid_n * BM + tl.arange(0, BM)
        mask_n = rn < M

        rm0 = pid_m * BM + tl.arange(0, HALF)
        mask_m0 = rm0 < M
        mask0 = mask_m0[:, None] & mask_n[None, :]
        s0 = tl.load(S_ptr + base_s + rm0[:, None] * M + rn[None, :], mask=mask0, other=0.0)
        q0 = b_coeff * s0 + c_coeff * acc0
        tl.store(Q_ptr + base_s + rm0[:, None] * M + rn[None, :], q0, mask=mask0)
        if pid_m < pid_n:
            tl.store(Q_ptr + base_s + rn[:, None] * M + rm0[None, :], tl.trans(q0), mask=mask_n[:, None] & mask_m0[None, :])

        tl.debug_barrier()

        rm1 = pid_m * BM + HALF + tl.arange(0, HALF)
        mask_m1 = rm1 < M
        mask1 = mask_m1[:, None] & mask_n[None, :]
        s1 = tl.load(S_ptr + base_s + rm1[:, None] * M + rn[None, :], mask=mask1, other=0.0)
        q1 = b_coeff * s1 + c_coeff * acc1
        tl.store(Q_ptr + base_s + rm1[:, None] * M + rn[None, :], q1, mask=mask1)
        if pid_m < pid_n:
            tl.store(Q_ptr + base_s + rn[:, None] * M + rm1[None, :], tl.trans(q1), mask=mask_n[:, None] & mask_m1[None, :])

    @triton.jit
    def _syrk_xxt_kernel(
        X_ptr,
        S_ptr,
        M,
        N,
        ALLOW_TF32: tl.constexpr,
        BM: tl.constexpr,
        BK: tl.constexpr,
        GROUP_M: tl.constexpr = 4,
    ):
        """Upper-triangular symmetric Gram `S = X @ X.mT` (non-TMA fallback with 2D swizzle & diagonal single-load)."""
        PREC: tl.constexpr = "tf32" if ALLOW_TF32 else "ieee"
        b = tl.program_id(1)
        n_tiles = tl.cdiv(M, BM)
        pid_m, pid_n = _tri_block_swizzle(tl.program_id(0), n_tiles, GROUP_M)
        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BM + tl.arange(0, BM)
        mask_m = rm < M
        mask_n = rn < M
        base_x = b * M * N
        acc = tl.zeros((BM, BM), dtype=tl.float32)
        if pid_m == pid_n:
            for k0 in tl.range(0, N, BK):
                rk = k0 + tl.arange(0, BK)
                mask_k = rk < N
                a_tile = tl.load(X_ptr + base_x + rm[:, None] * N + rk[None, :], mask=mask_m[:, None] & mask_k[None, :], other=0.0)
                acc = tl.dot(a_tile, tl.trans(a_tile), acc, input_precision=PREC)
        else:
            for k0 in tl.range(0, N, BK):
                rk = k0 + tl.arange(0, BK)
                mask_k = rk < N
                a_tile = tl.load(X_ptr + base_x + rm[:, None] * N + rk[None, :], mask=mask_m[:, None] & mask_k[None, :], other=0.0)
                b_tile = tl.load(X_ptr + base_x + rn[:, None] * N + rk[None, :], mask=mask_n[:, None] & mask_k[None, :], other=0.0)
                acc = tl.dot(a_tile, tl.trans(b_tile), acc, input_precision=PREC)

        base_s = b * M * M
        mask_out = mask_m[:, None] & mask_n[None, :]
        tl.store(S_ptr + base_s + rm[:, None] * M + rn[None, :], acc, mask=mask_out)
        if pid_m < pid_n:
            mask_out_t = mask_n[:, None] & mask_m[None, :]
            tl.store(S_ptr + base_s + rn[:, None] * M + rm[None, :], tl.trans(acc), mask=mask_out_t)

    @triton.jit
    def _syrk_q_ss_kernel(
        S_ptr,
        Q_ptr,
        M,
        b_coeff,
        c_coeff,
        ALLOW_TF32: tl.constexpr,
        BM: tl.constexpr,
        BK: tl.constexpr,
        GROUP_M: tl.constexpr = 4,
    ):
        """Upper-triangular `Q = b_coeff * S + c_coeff * (S @ S)` (non-TMA fallback with 2D swizzle & diagonal single-load)."""
        PREC: tl.constexpr = "tf32" if ALLOW_TF32 else "ieee"
        HALF: tl.constexpr = BM // 2
        b = tl.program_id(1)
        n_tiles = tl.cdiv(M, BM)
        pid_m, pid_n = _tri_block_swizzle(tl.program_id(0), n_tiles, GROUP_M)
        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BM + tl.arange(0, BM)
        mask_m = rm < M
        mask_n = rn < M
        base_s = b * M * M
        acc = tl.zeros((BM, BM), dtype=tl.float32)
        if pid_m == pid_n:
            for k0 in tl.range(0, M, BK):
                rk = k0 + tl.arange(0, BK)
                mask_k = rk < M
                a_tile = tl.load(S_ptr + base_s + rm[:, None] * M + rk[None, :], mask=mask_m[:, None] & mask_k[None, :], other=0.0)
                acc = tl.dot(a_tile, tl.trans(a_tile), acc, input_precision=PREC)
        else:
            for k0 in tl.range(0, M, BK):
                rk = k0 + tl.arange(0, BK)
                mask_k = rk < M
                a_tile = tl.load(S_ptr + base_s + rm[:, None] * M + rk[None, :], mask=mask_m[:, None] & mask_k[None, :], other=0.0)
                b_tile = tl.load(S_ptr + base_s + rn[:, None] * M + rk[None, :], mask=mask_n[:, None] & mask_k[None, :], other=0.0)
                acc = tl.dot(a_tile, tl.trans(b_tile), acc, input_precision=PREC)

        acc0, acc1 = tl.split(tl.permute(tl.reshape(acc, (2, HALF, BM)), (1, 2, 0)))

        rm0 = pid_m * BM + tl.arange(0, HALF)
        mask_m0 = rm0 < M
        mask0 = mask_m0[:, None] & mask_n[None, :]
        s0 = tl.load(S_ptr + base_s + rm0[:, None] * M + rn[None, :], mask=mask0, other=0.0)
        q0 = b_coeff * s0 + c_coeff * acc0
        tl.store(Q_ptr + base_s + rm0[:, None] * M + rn[None, :], q0, mask=mask0)
        if pid_m < pid_n:
            tl.store(Q_ptr + base_s + rn[:, None] * M + rm0[None, :], tl.trans(q0), mask=mask_n[:, None] & mask_m0[None, :])

        tl.debug_barrier()

        rm1 = pid_m * BM + HALF + tl.arange(0, HALF)
        mask_m1 = rm1 < M
        mask1 = mask_m1[:, None] & mask_n[None, :]
        s1 = tl.load(S_ptr + base_s + rm1[:, None] * M + rn[None, :], mask=mask1, other=0.0)
        q1 = b_coeff * s1 + c_coeff * acc1
        tl.store(Q_ptr + base_s + rm1[:, None] * M + rn[None, :], q1, mask=mask1)
        if pid_m < pid_n:
            tl.store(Q_ptr + base_s + rn[:, None] * M + rm1[None, :], tl.trans(q1), mask=mask_n[:, None] & mask_m1[None, :])

    @triton.jit
    def _muon_post_ns_row_part1_kernel(
        O_ptr,
        P_ptr,
        V_ptr,
        inv_v_ptr,
        sc_part_ptr,
        va_ptr,
        bc2_ptr,
        B,
        M,
        N,
        n_cta_p1,
        BM: tl.constexpr,
        BN: tl.constexpr,
    ):
        """Zero-atomic Pass 1 (`ROW`, `v_dim = -1`): loop-hoisted `(BM, BN)` FP64 accumulation + SOA partial store."""
        b = tl.program_id(0)
        pid_m = tl.program_id(1)
        rm = pid_m * BM + tl.arange(0, BM)
        mask_m = rm < M
        va = tl.load(va_ptr).to(tl.float32)
        bc2 = tl.load(bc2_ptr).to(tl.float32)

        acc_o2 = tl.zeros((BM, BN), dtype=tl.float64)
        acc_po = tl.zeros((BM, BN), dtype=tl.float64)
        acc_p2 = tl.zeros((BM, BN), dtype=tl.float64)
        base = b * M * N

        for n0 in tl.range(0, N, BN):
            rn = n0 + tl.arange(0, BN)
            mask = mask_m[:, None] & (rn[None, :] < N)
            offs = base + rm[:, None] * N + rn[None, :]
            o = tl.load(O_ptr + offs, mask=mask, other=0.0)
            p = tl.load(P_ptr + offs, mask=mask, other=0.0)
            o64 = o.to(tl.float64)
            p64 = p.to(tl.float64)
            acc_o2 += o64 * o64
            acc_po += p64 * o64
            acc_p2 += p64 * p64

        row_o2 = tl.sum(acc_o2, axis=1)
        row_po = tl.sum(acc_po, axis=1)
        row_p2 = tl.sum(acc_p2, axis=1)

        v_mean = (row_o2 * (1.0 / N.to(tl.float64))).to(tl.float32)
        v_offs = b * M + rm
        v_old = tl.load(V_ptr + v_offs, mask=mask_m, other=0.0)
        v_new = v_old + va * (v_mean - v_old)
        tl.store(V_ptr + v_offs, v_new, mask=mask_m)

        bc2_vec = tl.zeros((BM,), dtype=tl.float32) + bc2
        inv_v = tl.rsqrt(tl.maximum(tl.div_rn(v_new, bc2_vec), 1e-12))
        tl.store(inv_v_ptr + v_offs, inv_v, mask=mask_m)

        r64 = tl.where(mask_m, inv_v.to(tl.float64), 0.0)
        u_sq = tl.sum(r64 * r64 * row_o2)
        wu_dot = tl.sum(r64 * row_po)
        w_sq = tl.sum(tl.where(mask_m, row_p2, 0.0))

        stride_c = B * n_cta_p1
        p_idx = b * n_cta_p1 + pid_m
        tl.store(sc_part_ptr + 0 * stride_c + p_idx, u_sq)
        tl.store(sc_part_ptr + 1 * stride_c + p_idx, wu_dot)
        tl.store(sc_part_ptr + 2 * stride_c + p_idx, w_sq)

    @triton.jit
    def _muon_post_ns_col_part1_kernel(
        O_ptr,
        P_ptr,
        V_ptr,
        inv_v_ptr,
        sc_part_ptr,
        va_ptr,
        bc2_ptr,
        B,
        M,
        N,
        n_cta_p1,
        BM: tl.constexpr,
        BN: tl.constexpr,
    ):
        """Zero-atomic Pass 1 (`COL`, `v_dim = -2`): loop-hoisted `(BM, BN)` FP64 accumulation + SOA partial store."""
        b = tl.program_id(0)
        pid_n = tl.program_id(1)
        rn = pid_n * BN + tl.arange(0, BN)
        mask_n = rn < N
        va = tl.load(va_ptr).to(tl.float32)
        bc2 = tl.load(bc2_ptr).to(tl.float32)

        acc_o2 = tl.zeros((BM, BN), dtype=tl.float64)
        acc_po = tl.zeros((BM, BN), dtype=tl.float64)
        acc_p2 = tl.zeros((BM, BN), dtype=tl.float64)
        base = b * M * N

        for m0 in tl.range(0, M, BM):
            rm = m0 + tl.arange(0, BM)
            mask = (rm[:, None] < M) & mask_n[None, :]
            offs = base + rm[:, None] * N + rn[None, :]
            o = tl.load(O_ptr + offs, mask=mask, other=0.0)
            p = tl.load(P_ptr + offs, mask=mask, other=0.0)
            o64 = o.to(tl.float64)
            p64 = p.to(tl.float64)
            acc_o2 += o64 * o64
            acc_po += p64 * o64
            acc_p2 += p64 * p64

        col_o2 = tl.sum(acc_o2, axis=0)
        col_po = tl.sum(acc_po, axis=0)
        col_p2 = tl.sum(acc_p2, axis=0)

        v_mean = (col_o2 * (1.0 / M.to(tl.float64))).to(tl.float32)
        v_offs = b * N + rn
        v_old = tl.load(V_ptr + v_offs, mask=mask_n, other=0.0)
        v_new = v_old + va * (v_mean - v_old)
        tl.store(V_ptr + v_offs, v_new, mask=mask_n)

        bc2_vec = tl.zeros((BN,), dtype=tl.float32) + bc2
        inv_v = tl.rsqrt(tl.maximum(tl.div_rn(v_new, bc2_vec), 1e-12))
        tl.store(inv_v_ptr + v_offs, inv_v, mask=mask_n)

        r64 = tl.where(mask_n, inv_v.to(tl.float64), 0.0)
        u_sq = tl.sum(r64 * r64 * col_o2)
        wu_dot = tl.sum(r64 * col_po)
        w_sq = tl.sum(tl.where(mask_n, col_p2, 0.0))

        stride_c = B * n_cta_p1
        p_idx = b * n_cta_p1 + pid_n
        tl.store(sc_part_ptr + 0 * stride_c + p_idx, u_sq)
        tl.store(sc_part_ptr + 1 * stride_c + p_idx, wu_dot)
        tl.store(sc_part_ptr + 2 * stride_c + p_idx, w_sq)

    @triton.jit
    def _muon_post_ns_part2_kernel(
        P_ptr,
        O_ptr,
        inv_v_ptr,
        sc_part_ptr,
        pn_init_ptr,
        lr_ptr,
        fbs_ptr,
        Out_ptr,
        wd,
        B,
        M,
        N,
        n_cta_p1,
        IS_COL: tl.constexpr,
        HAS_WD: tl.constexpr,
        OUT_BF16: tl.constexpr,
        ITEMS_M: tl.constexpr,
        BN: tl.constexpr,
    ):
        """Pass 2: deterministic fixed-tree SOA reduction + 1D multi-row exact FP64 FBall retraction (`40 regs`, `0 B` spill)."""
        b = tl.program_id(0)
        pid = tl.program_id(1)
        n_tiles_n = tl.cdiv(N, BN)
        pid_m = pid // n_tiles_n
        pid_n = pid - pid_m * n_tiles_n

        tid = tl.arange(0, BN)
        u_acc = tl.zeros((BN,), dtype=tl.float64)
        wu_acc = tl.zeros((BN,), dtype=tl.float64)
        w_acc = tl.zeros((BN,), dtype=tl.float64)
        stride_c = B * n_cta_p1
        p_base = sc_part_ptr + b * n_cta_p1
        for r0 in tl.range(0, n_cta_p1, BN):
            idx = r0 + tid
            m_p = idx < n_cta_p1
            u_acc += tl.load(p_base + 0 * stride_c + idx, mask=m_p, other=0.0)
            wu_acc += tl.load(p_base + 1 * stride_c + idx, mask=m_p, other=0.0)
            w_acc += tl.load(p_base + 2 * stride_c + idx, mask=m_p, other=0.0)
        u_sq = tl.sum(u_acc, axis=0)
        wu_dot = tl.sum(wu_acc, axis=0)
        w_sq = tl.sum(w_acc, axis=0)

        pn_i = tl.load(pn_init_ptr + b).to(tl.float32)
        lr = tl.load(lr_ptr).to(tl.float32)
        fbs = tl.load(fbs_ptr).to(tl.float32)

        un = tl.maximum(tl.math.sqrt(u_sq), 1e-10)
        cap_n = (pn_i * fbs).to(tl.float64)
        lr64 = lr.to(tl.float64)

        if HAS_WD:
            decay64 = 1.0 - lr64 * wd
            alpha64 = lr64 * cap_n / un
            new_sq = decay64 * decay64 * w_sq - 2.0 * decay64 * alpha64 * wu_dot + alpha64 * alpha64 * u_sq
            new_n = tl.maximum(tl.math.sqrt(tl.maximum(new_sq, 0.0)), 1e-10)
            floor_n = 0.25 * pn_i.to(tl.float64)
            scale64 = tl.minimum(cap_n / new_n, 1.0) * tl.maximum(floor_n / new_n, 1.0)
        else:
            pn = tl.math.sqrt(w_sq)
            decay64 = tl.full((), 1.0, dtype=tl.float64)
            alpha64 = lr64 * pn / un
            new_sq = w_sq - 2.0 * alpha64 * wu_dot + alpha64 * alpha64 * u_sq
            new_n = tl.maximum(tl.math.sqrt(tl.maximum(new_sq, 0.0)), 1e-10)
            scale64 = cap_n / new_n

        decay = decay64.to(tl.float32)
        alpha = alpha64.to(tl.float32)
        scale = scale64.to(tl.float32)

        rn = pid_n * BN + tid
        mask_n = rn < N
        if IS_COL:
            inv_v_col = tl.load(inv_v_ptr + b * N + rn, mask=mask_n, other=0.0)
        else:
            inv_v_col = tl.zeros((BN,), dtype=tl.float32)

        m_base = pid_m * ITEMS_M
        base_b = b * M * N
        for it in tl.static_range(ITEMS_M):
            m = m_base + it
            in_m = m < M
            mask = in_m & mask_n
            offs = base_b + m * N + rn
            p = tl.load(P_ptr + offs, mask=mask, other=0.0)
            o = tl.load(O_ptr + offs, mask=mask, other=0.0)
            if IS_COL:
                o_eq = o * inv_v_col
            else:
                inv_v_m = tl.load(inv_v_ptr + b * M + m, mask=in_m, other=0.0)
                o_eq = o * inv_v_m
            p_new = (decay * p - alpha * o_eq) * scale
            tl.store(P_ptr + offs, p_new, mask=mask)
            if OUT_BF16:
                tl.store(Out_ptr + offs, p_new.to(tl.bfloat16), mask=mask)
            else:
                tl.store(Out_ptr + offs, p_new, mask=mask)

    @triton.jit
    def _norm_preserving_part1_kernel(
        P_ptr,
        U_ptr,
        sc_part_ptr,
        B,
        MN,
        n_cta_p1,
        BLOCK: tl.constexpr,
        ITEMS_PER_CTA: tl.constexpr,
    ):
        b = tl.program_id(0)
        pid = tl.program_id(1)
        base = b * MN
        start = pid * (BLOCK * ITEMS_PER_CTA)
        u_vec = tl.zeros((BLOCK,), dtype=tl.float64)
        wu_vec = tl.zeros((BLOCK,), dtype=tl.float64)
        w_vec = tl.zeros((BLOCK,), dtype=tl.float64)
        for it in tl.static_range(ITEMS_PER_CTA):
            offs = start + it * BLOCK + tl.arange(0, BLOCK)
            mask = offs < MN
            p = tl.load(P_ptr + base + offs, mask=mask, other=0.0).to(tl.float64)
            u = tl.load(U_ptr + base + offs, mask=mask, other=0.0).to(tl.float64)
            u_vec += u * u
            wu_vec += p * u
            w_vec += p * p
        stride_c = B * n_cta_p1
        p_idx = b * n_cta_p1 + pid
        tl.store(sc_part_ptr + 0 * stride_c + p_idx, tl.sum(u_vec, axis=0))
        tl.store(sc_part_ptr + 1 * stride_c + p_idx, tl.sum(wu_vec, axis=0))
        tl.store(sc_part_ptr + 2 * stride_c + p_idx, tl.sum(w_vec, axis=0))

    @triton.jit
    def _norm_preserving_part2_kernel(
        P_ptr,
        U_ptr,
        sc_part_ptr,
        lr_ptr,
        tgt_ptr,
        Out_ptr,
        B,
        MN,
        n_cta_p1,
        HAS_TGT: tl.constexpr,
        BLOCK: tl.constexpr,
        ITEMS_PER_CTA: tl.constexpr,
    ):
        b = tl.program_id(0)
        pid = tl.program_id(1)
        tid = tl.arange(0, BLOCK)
        u_acc = tl.zeros((BLOCK,), dtype=tl.float64)
        wu_acc = tl.zeros((BLOCK,), dtype=tl.float64)
        w_acc = tl.zeros((BLOCK,), dtype=tl.float64)
        stride_c = B * n_cta_p1
        p_base = sc_part_ptr + b * n_cta_p1
        for r0 in tl.range(0, n_cta_p1, BLOCK):
            idx = r0 + tid
            m_p = idx < n_cta_p1
            u_acc += tl.load(p_base + 0 * stride_c + idx, mask=m_p, other=0.0)
            wu_acc += tl.load(p_base + 1 * stride_c + idx, mask=m_p, other=0.0)
            w_acc += tl.load(p_base + 2 * stride_c + idx, mask=m_p, other=0.0)
        u_sq = tl.sum(u_acc, axis=0)
        wu_dot = tl.sum(wu_acc, axis=0)
        w_sq = tl.sum(w_acc, axis=0)
        lr64 = tl.load(lr_ptr).to(tl.float64)

        pn = tl.math.sqrt(w_sq)
        un = tl.maximum(tl.math.sqrt(u_sq), 1e-10)
        alpha64 = lr64 * pn / un
        new_sq = w_sq - 2.0 * alpha64 * wu_dot + alpha64 * alpha64 * u_sq
        new_n = tl.maximum(tl.math.sqrt(tl.maximum(new_sq, 0.0)), 1e-10)
        tgt64 = tl.load(tgt_ptr + b).to(tl.float64) if HAS_TGT else pn
        scale = (tgt64 / new_n).to(tl.float32)
        alpha = alpha64.to(tl.float32)

        base = b * MN
        start = pid * (BLOCK * ITEMS_PER_CTA)
        for it in tl.static_range(ITEMS_PER_CTA):
            offs = start + it * BLOCK + tl.arange(0, BLOCK)
            mask = offs < MN
            p = tl.load(P_ptr + base + offs, mask=mask, other=0.0)
            u = tl.load(U_ptr + base + offs, mask=mask, other=0.0)
            tl.store(Out_ptr + base + offs, (p - alpha * u) * scale, mask=mask)


# -----------------------------------------------------------------------------
# Host Dispatchers & Pre-Clock Auto-Selector
# -----------------------------------------------------------------------------

def _tma_2d(ws: _NSStreamWorkspace | None, t3: torch.Tensor, BM: int, BK: int):
    if ws is not None:
        return ws.get_tma_2d(t3, BM, BK)
    B, R, C = int(t3.shape[0]), int(t3.shape[1]), int(t3.shape[2])
    return _TensorDescriptor(t3, [B * R, C], [C, 1], [BM, BK])


def _run_pe_5steps_syrk_cfg(
    X0: torch.Tensor,
    X1: torch.Tensor,
    S_buf: torch.Tensor,
    Q_buf: torch.Tensor,
    allow_tf32: bool,
    BM: int,
    BK: int,
    nw: int,
    ns: int,
    ws: _NSStreamWorkspace | None = None,
) -> torch.Tensor:
    B, M, N = X0.shape
    n_tiles = (M + BM - 1) // BM
    num_tri = n_tiles * (n_tiles + 1) // 2
    grid = (num_tri, B)
    if _can_use_host_tma(X0.device, M, N, BM, X0, X1, S_buf):
        d_cur = _tma_2d(ws, X0, BM, BK)
        d_nxt = _tma_2d(ws, X1, BM, BK)
        d_s = _tma_2d(ws, S_buf, BM, BK)
        cur, nxt = X0, X1
        for a, b_c, c_c in PE_COEFFS:
            _syrk_xxt_host_tma_kernel[grid](
                d_cur, S_buf, M, N, ALLOW_TF32=allow_tf32, BM=BM, BK=BK, GROUP_M=4, num_warps=nw, num_stages=ns
            )
            _syrk_q_ss_host_tma_kernel[grid](
                d_s, S_buf, Q_buf, M, b_c, c_c, ALLOW_TF32=allow_tf32, BM=BM, BK=BK, GROUP_M=4, num_warps=nw, num_stages=ns
            )
            torch.baddbmm(cur, Q_buf, cur, beta=a, alpha=1.0, out=nxt)
            cur, nxt = nxt, cur
            d_cur, d_nxt = d_nxt, d_cur
        return cur

    cur, nxt = X0, X1
    for a, b_c, c_c in PE_COEFFS:
        _syrk_xxt_kernel[grid](
            cur, S_buf, M, N, ALLOW_TF32=allow_tf32, BM=BM, BK=BK, GROUP_M=4, num_warps=nw, num_stages=ns
        )
        _syrk_q_ss_kernel[grid](
            S_buf, Q_buf, M, b_c, c_c, ALLOW_TF32=allow_tf32, BM=BM, BK=BK, GROUP_M=4, num_warps=nw, num_stages=ns
        )
        torch.baddbmm(cur, Q_buf, cur, beta=a, alpha=1.0, out=nxt)
        cur, nxt = nxt, cur
    return cur


def _run_pe_5steps_hybrid_q64(
    X0: torch.Tensor,
    X1: torch.Tensor,
    S_buf: torch.Tensor,
    Q_buf: torch.Tensor,
    allow_tf32: bool,
    BK_q: int = 64,
    ws: _NSStreamWorkspace | None = None,
) -> torch.Tensor:
    """cuBLAS `bmm` for skinny `M << N` `X @ X.mT` + SM90 Host-TMA SYRK for square `Q = b*S + c*(S@S)`."""
    B, M, _ = X0.shape
    if allow_tf32:
        BM = 64 if M >= 64 else 32
        BK = BK_q if M >= 64 else 32
        nw, ns = 4, 3
    else:
        BM, BK, nw, ns = 32, 32, 4, 2
    n_tiles = (M + BM - 1) // BM
    num_tri = n_tiles * (n_tiles + 1) // 2
    grid = (num_tri, B)
    use_tma = _can_use_host_tma(S_buf.device, M, M, BM, S_buf)
    d_s = _tma_2d(ws, S_buf, BM, BK) if use_tma else None
    cur, nxt = X0, X1
    for a, b_c, c_c in PE_COEFFS:
        torch.bmm(cur, cur.mT, out=S_buf)
        if use_tma:
            _syrk_q_ss_host_tma_kernel[grid](
                d_s, S_buf, Q_buf, M, b_c, c_c, ALLOW_TF32=allow_tf32, BM=BM, BK=BK, GROUP_M=4, num_warps=nw, num_stages=ns
            )
        else:
            _syrk_q_ss_kernel[grid](
                S_buf, Q_buf, M, b_c, c_c, ALLOW_TF32=allow_tf32, BM=BM, BK=BK, GROUP_M=4, num_warps=nw, num_stages=ns
            )
        torch.baddbmm(cur, Q_buf, cur, beta=a, alpha=1.0, out=nxt)
        cur, nxt = nxt, cur
    return cur


def _run_pe_5steps_cublas_pp(
    X0: torch.Tensor, X1: torch.Tensor, S_buf: torch.Tensor, Q_buf: torch.Tensor
) -> torch.Tensor:
    cur, nxt = X0, X1
    for a, b_c, c_c in PE_COEFFS:
        torch.bmm(cur, cur.mT, out=S_buf)
        torch.baddbmm(S_buf, S_buf, S_buf, beta=b_c, alpha=c_c, out=Q_buf)
        torch.baddbmm(cur, Q_buf, cur, beta=a, alpha=1.0, out=nxt)
        cur, nxt = nxt, cur
    return cur


def _run_pe_5steps_dispatch(
    impl: str,
    X0: torch.Tensor,
    X1: torch.Tensor,
    S_buf: torch.Tensor,
    Q_buf: torch.Tensor,
    allow_tf32: bool,
    ws: _NSStreamWorkspace | None = None,
) -> torch.Tensor:
    if not allow_tf32:
        return _run_pe_5steps_syrk_cfg(X0, X1, S_buf, Q_buf, False, BM=32, BK=32, nw=4, ns=2, ws=ws)
    if impl == "cublas_pp":
        return _run_pe_5steps_cublas_pp(X0, X1, S_buf, Q_buf)
    if impl == "hybrid_q64":
        return _run_pe_5steps_hybrid_q64(X0, X1, S_buf, Q_buf, allow_tf32, BK_q=64, ws=ws)
    if impl == "hybrid_q64_bk32":
        return _run_pe_5steps_hybrid_q64(X0, X1, S_buf, Q_buf, allow_tf32, BK_q=32, ws=ws)
    if impl == "syrk_128_bk64_s3":
        return _run_pe_5steps_syrk_cfg(X0, X1, S_buf, Q_buf, allow_tf32, BM=128, BK=64, nw=8, ns=3, ws=ws)
    if impl == "syrk_128_bk64":
        return _run_pe_5steps_syrk_cfg(X0, X1, S_buf, Q_buf, allow_tf32, BM=128, BK=64, nw=8, ns=2, ws=ws)
    if impl == "syrk_128_s3":
        return _run_pe_5steps_syrk_cfg(X0, X1, S_buf, Q_buf, allow_tf32, BM=128, BK=32, nw=8, ns=3, ws=ws)
    if impl == "syrk_64_bk64":
        return _run_pe_5steps_syrk_cfg(X0, X1, S_buf, Q_buf, allow_tf32, BM=64, BK=64, nw=4, ns=3, ws=ws)
    if impl == "syrk_64_s3":
        return _run_pe_5steps_syrk_cfg(X0, X1, S_buf, Q_buf, allow_tf32, BM=64, BK=32, nw=4, ns=3, ws=ws)
    return _run_pe_5steps_syrk_cfg(X0, X1, S_buf, Q_buf, allow_tf32, BM=64, BK=32, nw=4, ns=2, ws=ws)


def _pick_ns_impl(B: int, M: int, N: int, allow_tf32: bool) -> str:
    key = (B, M, N, allow_tf32)
    choice = NS_IMPL.get(key)
    if choice is not None:
        return choice
    if not allow_tf32:
        return "syrk_ieee32"
    if M <= 256:
        return "hybrid_q64"
    if M >= 1024 and (M % 128 == 0):
        # Single `[2048, 5696]` fp32 matrix is `46.66 MB` (`<= 50 MB` H100 L2 at `1 CTA/SM` = `132 <= 136` tiles);
        # two `[2048, 2048]` matrices are `33.55 MB` (`<= 50 MB` H100 L2 at `2 CTAs/SM` = `264` CTAs).
        return "syrk_128_bk64_s3" if (M * N >= 8 * 1024 * 1024) else "syrk_128_s3"
    return "syrk_64_bk64" if M >= 512 else "syrk_64_s3"


def bucket_shapes_for_model(model, world: int) -> list[tuple[int, int, int]]:
    """Extracts exact canonical `(per, M, N)` Muon bucket tuples for `model` at `world` ranks."""
    groups: dict[tuple[int, int], int] = {}
    w = max(1, int(world))
    for blk in model.layers:
        for _, p in blk.named_parameters():
            if p.ndim == 2:
                r, c = int(p.shape[0]), int(p.shape[1])
                key = (c, r) if r > c else (r, c)
                groups[key] = groups.get(key, 0) + 1
    return [((cnt + w - 1) // w, m_d, n_d) for (m_d, n_d), cnt in groups.items()]


@torch.no_grad()
def select_ns_impl(
    device: torch.device,
    shapes: list[tuple[int, int, int]],
    iters: int = 20,
) -> tuple[dict[tuple[int, int, int, bool], str], list[str]]:
    """Pre-clock rank-0 microbenchmark selecting the fastest exact 5-step NS backend per `(per, M, N)`."""
    choices: dict[tuple[int, int, int, bool], str] = {}
    lines: list[str] = []
    if device.type != "cuda" or not _HAS_TRITON:
        return choices, lines
    allow_tf32 = _allow_tf32()
    ws = _get_stream_ws(device)
    for B, M, N in shapes:
        if M <= 16:
            choices[(B, M, N, allow_tf32)] = "persistent_small16"
            lines.append(f"[sr52_muon_ns] ({B}, {M}, {N}) -> persistent_small16")
            continue
        X0 = torch.empty((B, M, N), dtype=torch.float32, device=device)
        X1 = torch.empty((B, M, N), dtype=torch.float32, device=device)
        S_buf = torch.empty((B, M, M), dtype=torch.float32, device=device)
        Q_buf = torch.empty((B, M, M), dtype=torch.float32, device=device)
        X_init = torch.randn((B, M, N), dtype=torch.float32, device=device)
        X_init.div_(torch.linalg.matrix_norm(X_init, keepdim=True) * 1.02 + 1e-6)

        cands = ["syrk_64_s3", "syrk_64_bk64", "hybrid_q64_bk32", "hybrid_q64", "cublas_pp"]
        if M >= 512 and (M % 128 == 0):
            cands.insert(2, "syrk_128_s3")
            cands.insert(3, "syrk_128_bk64")
            cands.insert(4, "syrk_128_bk64_s3")

        X_ref = X_init.clone()
        for a, b_c, c_c in PE_COEFFS:
            S_ref = X_ref @ X_ref.mT
            X_ref = a * X_ref + (b_c * S_ref + c_c * (S_ref @ S_ref)) @ X_ref
        chk_tol = 1e-2 if allow_tf32 else 2e-5

        for cname in cands:
            for w_i in range(3):
                X0.copy_(X_init)
                got = _run_pe_5steps_dispatch(cname, X0, X1, S_buf, Q_buf, allow_tf32, ws=ws)
                if w_i == 0:
                    err = float((got - X_ref).abs().max().item())
                    if not (err <= chk_tol):
                        raise RuntimeError(
                            f"sr52_muon_ns.select_ns_impl candidate {cname!r} failed check on {(B, M, N)}: "
                            f"max_diff={err:.3e} > {chk_tol:.3e}"
                        )
        torch.cuda.synchronize(device)

        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        timings: dict[str, float] = {}
        for cname in cands:
            ev0.record()
            for _ in range(iters):
                _run_pe_5steps_dispatch(cname, X0, X1, S_buf, Q_buf, allow_tf32, ws=ws)
            ev1.record()
            torch.cuda.synchronize(device)
            timings[cname] = ev0.elapsed_time(ev1) / float(iters)

        ws.tma_cache.clear()
        winner = min(timings, key=timings.get)
        choices[(B, M, N, allow_tf32)] = winner
        t_str = " ".join(f"{k}={v:.3f}ms" for k, v in timings.items())
        lines.append(f"[sr52_muon_ns] ({B}, {M}, {N}) tf32={int(allow_tf32)}: {t_str} -> {winner}")
    return choices, lines


@torch.no_grad()
def ensure_ns_tuned(
    device: torch.device,
    shapes: list[tuple[int, int, int]],
    rank: int = 0,
    world: int = 1,
    iters: int = 20,
) -> None:
    """DDP-hang-safe rank-0 PolarExpress backend autotuner + broadcast into `NS_IMPL`."""
    if device.type != "cuda" or not _HAS_TRITON or not shapes:
        return
    import traceback
    import torch.distributed as dist

    allow_tf32 = _allow_tf32()
    missing = sorted(
        {
            (int(b), int(min(r, c)), int(max(r, c)))
            for (b, r, c) in shapes
            if int(b) > 0 and (int(b), int(min(r, c)), int(max(r, c)), allow_tf32) not in NS_IMPL
        }
    )
    if not missing:
        return
    obj: list = [{}, [], None]
    if int(rank) == 0:
        try:
            ch, lines = select_ns_impl(device, missing, iters=iters)
            obj = [ch, lines, None]
        except BaseException as exc:
            tb_str = traceback.format_exc()
            traceback.print_exc()
            obj = [{}, [], f"{exc!r}\n{tb_str}"]
    if int(world) > 1 and dist.is_initialized():
        dist.broadcast_object_list(obj, src=0)
    if obj[2] is not None:
        raise RuntimeError(f"rank 0 sr52_muon_ns.select_ns_impl failed: {obj[2]}")
    NS_IMPL.update(obj[0])
    if int(rank) == 0:
        for ln in obj[1]:
            print(ln, flush=True)
    torch.cuda.empty_cache()


def polar_express_fp32(G: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if (not ENABLED) or (not _HAS_TRITON) or (not G.is_cuda) or G.ndim < 2 or G.numel() == 0:
        return ref_polar_express_fp32(G, eps=eps)

    orig_shape = G.shape
    R, C = int(orig_shape[-2]), int(orig_shape[-1])
    B = int(G.numel() // (R * C))
    G3 = G.reshape(B, R, C)
    tr = R > C
    Xin = G3.mT if tr else G3
    M, N = int(Xin.shape[1]), int(Xin.shape[2])
    allow_tf32 = _allow_tf32()

    if M <= 16 and N >= 16:
        out = torch.empty((B, M, N), dtype=torch.float32, device=G.device)
        ws_small = torch.empty((B, 16, N), dtype=torch.float32, device=G.device)
        _polar_small16_kernel[(B,)](
            Xin, out, ws_small,
            M, N,
            Xin.stride(0), Xin.stride(1), Xin.stride(2),
            out.stride(0), out.stride(1), out.stride(2),
            float(eps),
            BN=64,
            num_warps=4,
            num_stages=1,
        )
    else:
        X0 = torch.empty((B, M, N), dtype=torch.float32, device=G.device)
        X1 = torch.empty((B, M, N), dtype=torch.float32, device=G.device)
        S_buf = torch.empty((B, M, M), dtype=torch.float32, device=G.device)
        Q_buf = torch.empty((B, M, M), dtype=torch.float32, device=G.device)
        BM_C, BN_C = 32, 64
        n_cta_c = ((M + BM_C - 1) // BM_C) * ((N + BN_C - 1) // BN_C)
        u_part = torch.empty((B * n_cta_c,), dtype=torch.float64, device=G.device)
        _polar_copy_norm_part1_kernel[(B, n_cta_c)](
            Xin, X0, u_part,
            M, N, n_cta_c,
            Xin.stride(0), Xin.stride(1), Xin.stride(2),
            BM=BM_C, BN=BN_C, num_warps=4,
        )
        MN = M * N
        SCALE_BLK, SCALE_IT = 1024, 4
        _muon_pre_ns_scale_kernel[(B, (MN + SCALE_BLK * SCALE_IT - 1) // (SCALE_BLK * SCALE_IT))](
            X0, u_part, MN, n_cta_c, float(eps), BLOCK=SCALE_BLK, ITEMS_PER_CTA=SCALE_IT, num_warps=4
        )
        impl = _pick_ns_impl(B, M, N, allow_tf32)
        out = _run_pe_5steps_dispatch(impl, X0, X1, S_buf, Q_buf, allow_tf32, ws=None)

    res_out = out.mT if tr else out
    return res_out.reshape(orig_shape)


def norm_preserving(P: torch.Tensor, U: torch.Tensor, lr, pn_target=None) -> torch.Tensor:
    if (
        (not ENABLED)
        or (not _HAS_TRITON)
        or (not P.is_cuda)
        or P.dtype != torch.float32
        or U.dtype != torch.float32
        or (not P.is_contiguous())
        or (not U.is_contiguous())
        or P.shape != U.shape
        or P.ndim < 2
        or P.numel() == 0
    ):
        return ref_norm_preserving(P, U, lr, pn_target=pn_target)

    orig_shape = P.shape
    MN = int(orig_shape[-2] * orig_shape[-1])
    B = int(P.numel() // MN)
    scc = _get_sc_cache(P.device)
    lr_t = scc.as_f32_tensor(lr)
    has_tgt = pn_target is not None
    if has_tgt:
        tgt_t = pn_target.contiguous() if isinstance(pn_target, torch.Tensor) else scc.as_f32_tensor(pn_target).expand(B)
        if tgt_t.numel() != B:
            return ref_norm_preserving(P, U, lr, pn_target=pn_target)
    else:
        tgt_t = lr_t

    BLOCK_P1, ITEMS_P1 = 512, 8
    n_cta_p1 = (MN + BLOCK_P1 * ITEMS_P1 - 1) // (BLOCK_P1 * ITEMS_P1)
    sc_part = torch.empty((3 * B * n_cta_p1,), dtype=torch.float64, device=P.device)
    _norm_preserving_part1_kernel[(B, n_cta_p1)](
        P, U, sc_part, B, MN, n_cta_p1, BLOCK=BLOCK_P1, ITEMS_PER_CTA=ITEMS_P1, num_warps=4
    )
    out = torch.empty_like(P)
    BLOCK_P2, ITEMS_P2 = 1024, 4
    n_cta_p2 = (MN + BLOCK_P2 * ITEMS_P2 - 1) // (BLOCK_P2 * ITEMS_P2)
    _norm_preserving_part2_kernel[(B, n_cta_p2)](
        P, U, sc_part, lr_t, tgt_t, out, B, MN, n_cta_p1, HAS_TGT=has_tgt, BLOCK=BLOCK_P2, ITEMS_PER_CTA=ITEMS_P2, num_warps=4
    )
    return out.view(orig_shape)


def _muon_shard_step_impl(
    P_sh: torch.Tensor,
    pn_init: torch.Tensor,
    g_raw_sh: torch.Tensor,
    buf_sh: torch.Tensor,
    v_buf_sh: torch.Tensor,
    clip_coef,
    mom,
    lr,
    v_alpha,
    bc2,
    fball_scale,
    act_dtype: torch.dtype,
    is_col: bool,
    has_wd: bool,
    wd: float = 0.0,
    out_bf16: torch.Tensor | None = None,
) -> torch.Tensor:
    if (
        (not ENABLED)
        or (not _HAS_TRITON)
        or (not P_sh.is_cuda)
        or P_sh.ndim != 3
        or P_sh.dtype != torch.float32
        or (not P_sh.is_contiguous())
        or (not buf_sh.is_contiguous())
        or (not g_raw_sh.is_contiguous())
        or (not v_buf_sh.is_contiguous())
        or (not pn_init.is_contiguous())
        or act_dtype not in (torch.bfloat16, torch.float32)
    ):
        if has_wd:
            fn = ref_muon_shard_step_col_wd if is_col else ref_muon_shard_step_row_wd
            res = fn(P_sh, pn_init, g_raw_sh, buf_sh, v_buf_sh, clip_coef, mom, lr, wd, v_alpha, bc2, fball_scale, act_dtype)
        else:
            fn = ref_muon_shard_step_col if is_col else ref_muon_shard_step_row
            res = fn(P_sh, pn_init, g_raw_sh, buf_sh, v_buf_sh, clip_coef, mom, lr, v_alpha, bc2, fball_scale, act_dtype)
        if out_bf16 is not None:
            out_bf16.copy_(res)
            return out_bf16
        return res

    B, M, N = int(P_sh.shape[0]), int(P_sh.shape[1]), int(P_sh.shape[2])
    if M > N:
        # Fallback if non-canonical `M > N` is ever passed directly in standalone tests
        if has_wd:
            fn = ref_muon_shard_step_col_wd if is_col else ref_muon_shard_step_row_wd
            res = fn(P_sh, pn_init, g_raw_sh, buf_sh, v_buf_sh, clip_coef, mom, lr, wd, v_alpha, bc2, fball_scale, act_dtype)
        else:
            fn = ref_muon_shard_step_col if is_col else ref_muon_shard_step_row
            res = fn(P_sh, pn_init, g_raw_sh, buf_sh, v_buf_sh, clip_coef, mom, lr, v_alpha, bc2, fball_scale, act_dtype)
        if out_bf16 is not None:
            out_bf16.copy_(res)
            return out_bf16
        return res

    scc = _get_sc_cache(P_sh.device)
    clip_t = scc.as_f32_tensor(clip_coef)
    mom_t = scc.as_f32_tensor(mom)
    lr_t = scc.as_f32_tensor(lr)
    va_t = scc.as_f32_tensor(v_alpha)
    bc2_t = scc.as_f32_tensor(bc2)
    fbs_t = scc.as_f32_tensor(fball_scale)
    allow_tf32 = _allow_tf32()
    out_is_bf16 = (act_dtype == torch.bfloat16)

    use_direct_out = (
        out_bf16 is not None
        and out_bf16.is_contiguous()
        and out_bf16.dtype == act_dtype
        and out_bf16.shape == (B, M, N)
        and out_bf16.device == P_sh.device
    )
    out_act = out_bf16 if use_direct_out else torch.empty((B, M, N), dtype=act_dtype, device=P_sh.device)
    ws = _get_stream_ws(P_sh.device)

    # Tier 1: Single-launch persistent fused kernel for `M <= 16` (`COL`, `N >= 16`)
    if is_col and M <= 16 and N >= 16:
        ws_small = ws.get_small16(B, N)
        _muon_small16_col_persistent_kernel[(B,)](
            P_sh, pn_init, g_raw_sh, buf_sh, v_buf_sh, out_act, ws_small,
            clip_t, mom_t, lr_t, va_t, bc2_t, fbs_t,
            float(wd), M, N, 1e-6,
            HAS_WD=has_wd,
            OUT_BF16=out_is_bf16,
            BN=64,
            num_warps=8,
            num_stages=1,
        )
        if out_bf16 is not None and not use_direct_out:
            out_bf16.copy_(out_act)
            return out_bf16
        return out_act

    # Tier 2: Stateless zero-atomic Pre-NS + Symmetric 5-step PolarExpress + deterministic 2-pass Post-NS retraction
    v_len = N if is_col else M
    MN = M * N
    BLOCK_PRE, ITEMS_PRE = 512, 8
    n_cta_pre = (MN + BLOCK_PRE * ITEMS_PRE - 1) // (BLOCK_PRE * ITEMS_PRE)
    BM_P1, BN_P1 = 16, 64
    n_cta_p1 = ((N + BN_P1 - 1) // BN_P1) if is_col else ((M + BM_P1 - 1) // BM_P1)
    X0, X1, S_buf, Q_buf, inv_v, u_part, sc_part = ws.get_tier2(B, M, N, v_len, n_cta_pre, n_cta_p1)

    # 1. Zero-atomic Pre-NS prologue + deterministic fixed-tree FP64 partial reduction
    _muon_pre_ns_part1_kernel[(B, n_cta_pre)](
        g_raw_sh, buf_sh, X0, u_part, clip_t, mom_t, MN, n_cta_pre,
        BLOCK=BLOCK_PRE, ITEMS_PER_CTA=ITEMS_PRE, num_warps=4,
    )
    SCALE_BLK, SCALE_IT = 1024, 4
    n_cta_sc = (MN + SCALE_BLK * SCALE_IT - 1) // (SCALE_BLK * SCALE_IT)
    _muon_pre_ns_scale_kernel[(B, n_cta_sc)](
        X0, u_part, MN, n_cta_pre, 1e-6, BLOCK=SCALE_BLK, ITEMS_PER_CTA=SCALE_IT, num_warps=4,
    )

    # 2. 5-step PolarExpress (`O` has shape `[B, M, N]` since `M <= N`)
    impl = _pick_ns_impl(B, M, N, allow_tf32)
    O = _run_pe_5steps_dispatch(impl, X0, X1, S_buf, Q_buf, allow_tf32, ws=ws)

    # 3. Zero-atomic Post-NS Pass 1 + deterministic SOA reduction in Pass 2
    if is_col:
        _muon_post_ns_col_part1_kernel[(B, n_cta_p1)](
            O, P_sh, v_buf_sh, inv_v, sc_part, va_t, bc2_t, B, M, N, n_cta_p1,
            BM=BM_P1, BN=BN_P1, num_warps=4, num_stages=3,
        )
    else:
        _muon_post_ns_row_part1_kernel[(B, n_cta_p1)](
            O, P_sh, v_buf_sh, inv_v, sc_part, va_t, bc2_t, B, M, N, n_cta_p1,
            BM=BM_P1, BN=BN_P1, num_warps=4, num_stages=3,
        )

    ITEMS_M_P2, BN_P2 = 8, 512
    grid_p2 = (B, ((M + ITEMS_M_P2 - 1) // ITEMS_M_P2) * ((N + BN_P2 - 1) // BN_P2))
    _muon_post_ns_part2_kernel[grid_p2](
        P_sh, O, inv_v, sc_part, pn_init, lr_t, fbs_t, out_act,
        float(wd), B, M, N, n_cta_p1,
        IS_COL=is_col,
        HAS_WD=has_wd,
        OUT_BF16=out_is_bf16,
        ITEMS_M=ITEMS_M_P2,
        BN=BN_P2,
        num_warps=4,
    )
    if out_bf16 is not None and not use_direct_out:
        out_bf16.copy_(out_act)
        return out_bf16
    return out_act


def muon_shard_step_row(
    P_sh, pn_init, g_raw_sh, buf_sh, v_buf_sh, clip_coef, mom, lr, v_alpha, bc2, fball_scale,
    act_dtype: torch.dtype, out_bf16: torch.Tensor | None = None,
):
    return _muon_shard_step_impl(
        P_sh, pn_init, g_raw_sh, buf_sh, v_buf_sh, clip_coef, mom, lr, v_alpha, bc2, fball_scale,
        act_dtype, is_col=False, has_wd=False, wd=0.0, out_bf16=out_bf16,
    )


def muon_shard_step_col(
    P_sh, pn_init, g_raw_sh, buf_sh, v_buf_sh, clip_coef, mom, lr, v_alpha, bc2, fball_scale,
    act_dtype: torch.dtype, out_bf16: torch.Tensor | None = None,
):
    return _muon_shard_step_impl(
        P_sh, pn_init, g_raw_sh, buf_sh, v_buf_sh, clip_coef, mom, lr, v_alpha, bc2, fball_scale,
        act_dtype, is_col=True, has_wd=False, wd=0.0, out_bf16=out_bf16,
    )


def muon_shard_step_row_wd(
    P_sh, pn_init, g_raw_sh, buf_sh, v_buf_sh, clip_coef, mom, lr, wd: float, v_alpha, bc2, fball_scale,
    act_dtype: torch.dtype, out_bf16: torch.Tensor | None = None,
):
    return _muon_shard_step_impl(
        P_sh, pn_init, g_raw_sh, buf_sh, v_buf_sh, clip_coef, mom, lr, v_alpha, bc2, fball_scale,
        act_dtype, is_col=False, has_wd=True, wd=float(wd), out_bf16=out_bf16,
    )


def muon_shard_step_col_wd(
    P_sh, pn_init, g_raw_sh, buf_sh, v_buf_sh, clip_coef, mom, lr, wd: float, v_alpha, bc2, fball_scale,
    act_dtype: torch.dtype, out_bf16: torch.Tensor | None = None,
):
    return _muon_shard_step_impl(
        P_sh, pn_init, g_raw_sh, buf_sh, v_buf_sh, clip_coef, mom, lr, v_alpha, bc2, fball_scale,
        act_dtype, is_col=True, has_wd=True, wd=float(wd), out_bf16=out_bf16,
    )


_muon_shard_step_row = muon_shard_step_row
_muon_shard_step_col = muon_shard_step_col
_muon_shard_step_row_wd = muon_shard_step_row_wd
_muon_shard_step_col_wd = muon_shard_step_col_wd


def set_sr52_enabled(oz_module, enabled: bool) -> None:
    """Zero-overhead runtime switch between `sr52_muon_ns` and pre-compiled stock `torch.compile` Muon helpers."""
    global ENABLED
    ENABLED = bool(enabled)
    if enabled:
        oz_module.polar_express_fp32 = polar_express_fp32
        oz_module.norm_preserving = norm_preserving
        oz_module._muon_shard_step_row = muon_shard_step_row
        oz_module._muon_shard_step_col = muon_shard_step_col
        oz_module._muon_shard_step_row_wd = muon_shard_step_row_wd
        oz_module._muon_shard_step_col_wd = muon_shard_step_col_wd
        oz_module._muon_shard_c_row = muon_shard_step_row
        oz_module._muon_shard_c_col = muon_shard_step_col
        oz_module._muon_shard_c_row_wd = muon_shard_step_row_wd
        oz_module._muon_shard_c_col_wd = muon_shard_step_col_wd
    else:
        oz_module.polar_express_fp32 = ref_polar_express_fp32
        oz_module.norm_preserving = ref_norm_preserving
        oz_module._muon_shard_step_row = ref_muon_shard_step_row
        oz_module._muon_shard_step_col = ref_muon_shard_step_col
        oz_module._muon_shard_step_row_wd = ref_muon_shard_step_row_wd
        oz_module._muon_shard_step_col_wd = ref_muon_shard_step_col_wd
        stock_c = getattr(oz_module, "_sr52_stock_compiled", None)
        if stock_c is not None:
            oz_module._muon_shard_c_row, oz_module._muon_shard_c_col, oz_module._muon_shard_c_row_wd, oz_module._muon_shard_c_col_wd = stock_c
        else:
            oz_module._muon_shard_c_row = ref_muon_shard_step_row
            oz_module._muon_shard_c_col = ref_muon_shard_step_col
            oz_module._muon_shard_c_row_wd = ref_muon_shard_step_row_wd
            oz_module._muon_shard_c_col_wd = ref_muon_shard_step_col_wd


def install_into_optim_zero1(oz_module, enabled: bool = True) -> None:
    """Wires `sr52_muon_ns` into `optim_zero1` cleanly (order-independent with `SR26` and `A9` `SR27AsyncAllGatherEngine`)."""
    prev_compile_helpers = getattr(oz_module, "compile_optim_helpers", None)

    def _is_sr26_fn(fn) -> bool:
        return bool(
            getattr(fn, "_sr26_triton", False)
            or getattr(fn, "__name__", "").startswith("_sr26_")
        )

    def _compile_optim_helpers_sr52(**kw):
        if getattr(prev_compile_helpers, "_sr26_wrapped", False):
            prev_compile_helpers(**kw)
        if not kw and getattr(oz_module, "_sr52_stock_compiled", None) is not None:
            set_sr52_enabled(oz_module, ENABLED)
            return
        # Compile stock `ref_muon_shard_step_*` once so `set_sr52_enabled(oz, False)` runs genuine stock `torch.compile`.
        oz_module._sr52_stock_compiled = (
            torch.compile(ref_muon_shard_step_row, **kw),
            torch.compile(ref_muon_shard_step_col, **kw),
            torch.compile(ref_muon_shard_step_row_wd, **kw),
            torch.compile(ref_muon_shard_step_col_wd, **kw),
        )
        set_sr52_enabled(oz_module, ENABLED)
        if not getattr(prev_compile_helpers, "_sr26_wrapped", False):
            if not (_is_sr26_fn(oz_module._adamh_sharded_part1) or _is_sr26_fn(getattr(oz_module, "_adamh_sh1_c", None))):
                oz_module._adamh_sh1_c = torch.compile(oz_module._adamh_sharded_part1, **kw)
            if not (_is_sr26_fn(oz_module._adamh_sharded_part2) or _is_sr26_fn(getattr(oz_module, "_adamh_sh2_c", None))):
                oz_module._adamh_sh2_c = torch.compile(oz_module._adamh_sharded_part2, **kw)
            if not (_is_sr26_fn(oz_module._adamh_sharded_part2_wd) or _is_sr26_fn(getattr(oz_module, "_adamh_sh2_wd_c", None))):
                oz_module._adamh_sh2_wd_c = torch.compile(oz_module._adamh_sharded_part2_wd, **kw)

    if not getattr(prev_compile_helpers, "_sr52_wrapped", False):
        _compile_optim_helpers_sr52._sr52_wrapped = True
        oz_module.compile_optim_helpers = _compile_optim_helpers_sr52
        oz_module.enable_compiled_helpers = _compile_optim_helpers_sr52
    set_sr52_enabled(oz_module, enabled)


@torch.no_grad()
def warmup_both_muon_modes(opt, oz_module) -> None:
    """Warms up both stock `torch.compile` Muon helpers (`enabled=False`) and `sr52_muon_ns` (`enabled=True`)."""
    prev = ENABLED
    if getattr(oz_module, "_sr52_stock_compiled", None) is not None:
        set_sr52_enabled(oz_module, False)
        opt.warmup_compiled_helpers()
    set_sr52_enabled(oz_module, True)
    opt.warmup_compiled_helpers()
    set_sr52_enabled(oz_module, prev)


# 4-Ladder-Shape Canonical `(per, d_out, d_in)` Bucket Table (`world = 8`)
LADDER_SHARD_BUCKETS: dict[str, tuple[tuple[int, int, int], ...]] = {
    "130M": ((5, 512, 512), (5, 128, 512), (2, 8, 512), (2, 16, 1024), (5, 512, 576)),
    "300M": (
        (5, 768, 768), (3, 256, 768), (2, 12, 768), (2, 192, 768),
        (2, 16, 1024), (5, 768, 2688), (1, 16, 768),
    ),
    "520M": ((9, 1024, 1024), (9, 256, 1024), (7, 16, 1024), (9, 1024, 3328)),
    "1.2B": (
        (7, 2048, 2048), (5, 512, 2048), (3, 16, 2048),
        (3, 256, 2048), (3, 16, 1024), (7, 2048, 5696),
    ),
}


@torch.no_grad()
def verify_fp32_all_shapes(device: torch.device, check_tf32: bool = True) -> list[str]:
    """Runs strict IEEE-754 FP32 (`allow_tf32=False`) + TF32 unit tests across representative 4-ladder buckets."""
    lines: list[str] = []
    prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    modes = [False, True] if (check_tf32 and device.type == "cuda") else [False]
    test_shapes = [
        (2, 8, 512),    # 130M small persistent
        (2, 12, 768),   # 300M small persistent
        (3, 16, 2048),  # 1.2B small persistent
        (5, 128, 512),  # 130M COL
        (5, 512, 512),  # 130M ROW
        (5, 512, 576),  # 130M MLP COL
        (2, 192, 768),  # 300M COL
        (5, 768, 768),  # 300M ROW
        (3, 1024, 1024),  # 520M ROW
        (2, 512, 2048),   # 1.2B COL
    ]
    try:
        for tf32_flag in modes:
            if device.type == "cuda":
                torch.backends.cuda.matmul.allow_tf32 = tf32_flag
            tol = 2e-5 if not tf32_flag else 6e-3
            max_pe = 0.0
            max_np = 0.0
            max_p_sh = 0.0
            max_v_sh = 0.0
            max_bf16_ulp = 0.0

            g_gen = torch.Generator(device=device)
            g_gen.manual_seed(1337)

            # Also verify tall `R > C` transpose handling in `polar_express_fp32`
            G_tall = torch.randn((3, 576, 128), generator=g_gen, dtype=torch.float32, device=device)
            pe_ref = ref_polar_express_fp32(G_tall)
            pe_got = polar_express_fp32(G_tall)
            max_pe = max(max_pe, float((pe_got - pe_ref).abs().max().item()))

            for B, M, N in test_shapes:
                G = torch.randn((B, M, N), generator=g_gen, dtype=torch.float32, device=device)
                pe_r = ref_polar_express_fp32(G)
                pe_g = polar_express_fp32(G)
                max_pe = max(max_pe, float((pe_g - pe_r).abs().max().item()))

                P0 = torch.randn((B, M, N), generator=g_gen, dtype=torch.float32, device=device) * 0.02
                U0 = torch.randn((B, M, N), generator=g_gen, dtype=torch.float32, device=device)
                pn_i = torch.linalg.matrix_norm(P0, keepdim=True).clamp(min=1e-10)
                lr_t = torch.tensor(0.015, dtype=torch.float32, device=device)
                np_r = ref_norm_preserving(P0, U0, lr_t, pn_target=pn_i * 0.98)
                np_g = norm_preserving(P0, U0, lr_t, pn_target=pn_i * 0.98)
                max_np = max(max_np, float((np_g - np_r).abs().max().item()))

                for has_wd in (False, True):
                    is_col = (M < N)
                    v_shape = (B, 1, N) if is_col else (B, M, 1)
                    P_r = P0.clone()
                    P_g = P0.clone()
                    buf_r = (torch.randn((B, M, N), generator=g_gen, dtype=torch.float32, device=device) * 0.01)
                    buf_g = buf_r.clone()
                    v_r = torch.rand(v_shape, generator=g_gen, dtype=torch.float32, device=device) * 0.01
                    v_g = v_r.clone()
                    clip_t = torch.tensor(0.85, dtype=torch.float32, device=device)
                    mom_t = torch.tensor(0.95, dtype=torch.float32, device=device)
                    va_t = torch.tensor(0.05, dtype=torch.float32, device=device)
                    bc2_t = torch.tensor(0.90, dtype=torch.float32, device=device)
                    fbs_t = torch.tensor(0.99, dtype=torch.float32, device=device)
                    act_dt = torch.bfloat16 if device.type == "cuda" else torch.float32

                    if has_wd:
                        fn_r = ref_muon_shard_step_col_wd if is_col else ref_muon_shard_step_row_wd
                        fn_g = muon_shard_step_col_wd if is_col else muon_shard_step_row_wd
                        out_r = fn_r(P_r, pn_i, G, buf_r, v_r, clip_t, mom_t, lr_t, 0.02, va_t, bc2_t, fbs_t, act_dt)
                        out_g = fn_g(P_g, pn_i, G, buf_g, v_g, clip_t, mom_t, lr_t, 0.02, va_t, bc2_t, fbs_t, act_dt)
                    else:
                        fn_r = ref_muon_shard_step_col if is_col else ref_muon_shard_step_row
                        fn_g = muon_shard_step_col if is_col else muon_shard_step_row
                        out_r = fn_r(P_r, pn_i, G, buf_r, v_r, clip_t, mom_t, lr_t, va_t, bc2_t, fbs_t, act_dt)
                        out_g = fn_g(P_g, pn_i, G, buf_g, v_g, clip_t, mom_t, lr_t, va_t, bc2_t, fbs_t, act_dt)

                    max_p_sh = max(max_p_sh, float((P_g - P_r).abs().max().item()))
                    max_v_sh = max(max_v_sh, float((v_g - v_r).abs().max().item()))
                    max_bf16_ulp = max(max_bf16_ulp, float((out_g.float() - out_r.float()).abs().max().item()))

            assert max_pe <= tol, f"polar_express_fp32 diff {max_pe:.3e} > {tol:.3e} (tf32={tf32_flag})"
            assert max_np <= 1e-6, f"norm_preserving diff {max_np:.3e} > 1e-6 (tf32={tf32_flag})"
            assert max_p_sh <= tol, f"muon P_sh diff {max_p_sh:.3e} > {tol:.3e} (tf32={tf32_flag})"
            assert max_v_sh <= tol, f"muon v_buf_sh diff {max_v_sh:.3e} > {tol:.3e} (tf32={tf32_flag})"
            lines.append(
                f"[sr52_muon_ns verify] tf32={int(tf32_flag)} PASS: "
                f"max|dPE|={max_pe:.2e} max|dNP|={max_np:.2e} max|dP_sh|={max_p_sh:.2e} "
                f"max|dV_sh|={max_v_sh:.2e} max|dOut|={max_bf16_ulp:.2e}"
            )
    finally:
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    return lines


@torch.no_grad()
def bench_4_ladder_shapes_cuda(device: torch.device, iters: int = 12) -> list[str]:
    """Benchmarks stock `torch.compile` Muon shard step vs `sr52_muon_ns` across all 4 ladder shapes (`world=8` shards)."""
    lines: list[str] = []
    if device.type != "cuda" or not _HAS_TRITON:
        return lines

    one = torch.tensor(0.85, dtype=torch.float32, device=device)
    mom = torch.tensor(0.95, dtype=torch.float32, device=device)
    lr = torch.tensor(0.015, dtype=torch.float32, device=device)
    va = torch.tensor(0.05, dtype=torch.float32, device=device)
    bc2 = torch.tensor(0.95, dtype=torch.float32, device=device)
    fbs = torch.tensor(0.99, dtype=torch.float32, device=device)

    all_buckets = sorted({b for bs in LADDER_SHARD_BUCKETS.values() for b in bs})
    ch, _ = select_ns_impl(device, all_buckets, iters=10)
    NS_IMPL.update(ch)

    for label, buckets in LADDER_SHARD_BUCKETS.items():
        ref_row_c = torch.compile(lambda *a: ref_muon_shard_step_row(*a))
        ref_col_c = torch.compile(lambda *a: ref_muon_shard_step_col(*a))
        states = []
        for per, d_out, d_in in buckets:
            P = torch.randn((per, d_out, d_in), dtype=torch.float32, device=device) * 0.02
            pn = torch.linalg.matrix_norm(P, keepdim=True).clamp(min=1e-10)
            G = torch.randn((per, d_out, d_in), dtype=torch.float32, device=device) * 0.01
            B_sh = torch.zeros_like(P)
            v_sh = torch.zeros((per, 1, d_in) if d_out < d_in else (per, d_out, 1), dtype=torch.float32, device=device)
            out_b = torch.empty((per, d_out, d_in), dtype=torch.bfloat16, device=device)
            states.append((d_out < d_in, P, pn, G, B_sh, v_sh, out_b))

        for _ in range(3):
            for is_col, P, pn, G, B_sh, v_sh, _ in states:
                fn_r = ref_col_c if is_col else ref_row_c
                _ = fn_r(P, pn, G, B_sh, v_sh, one, mom, lr, va, bc2, fbs, torch.bfloat16).contiguous()
            for is_col, P, pn, G, B_sh, v_sh, out_b in states:
                fn_g = muon_shard_step_col if is_col else muon_shard_step_row
                _ = fn_g(P, pn, G, B_sh, v_sh, one, mom, lr, va, bc2, fbs, torch.bfloat16, out_bf16=out_b)
        torch.cuda.synchronize(device)

        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(iters):
            for is_col, P, pn, G, B_sh, v_sh, _ in states:
                fn_r = ref_col_c if is_col else ref_row_c
                _ = fn_r(P, pn, G, B_sh, v_sh, one, mom, lr, va, bc2, fbs, torch.bfloat16).contiguous()
        ev1.record()
        torch.cuda.synchronize(device)
        ms_ref = ev0.elapsed_time(ev1) / float(iters)

        ev0.record()
        for _ in range(iters):
            for is_col, P, pn, G, B_sh, v_sh, out_b in states:
                fn_g = muon_shard_step_col if is_col else muon_shard_step_row
                _ = fn_g(P, pn, G, B_sh, v_sh, one, mom, lr, va, bc2, fbs, torch.bfloat16, out_bf16=out_b)
        ev1.record()
        torch.cuda.synchronize(device)
        ms_new = ev0.elapsed_time(ev1) / float(iters)

        for t in states:
            del t
        del states
        torch.cuda.empty_cache()

        sp = ms_ref / max(ms_new, 1e-6)
        lines.append(
            f"[sr52_muon_ns 4-shape bench] {label:4s} (world=8 Muon shards): "
            f"stock_compile={ms_ref:.3f}ms -> sr52_muon_ns={ms_new:.3f}ms ({sp:.2f}x, -{ms_ref - ms_new:.3f}ms)"
        )
    return lines
