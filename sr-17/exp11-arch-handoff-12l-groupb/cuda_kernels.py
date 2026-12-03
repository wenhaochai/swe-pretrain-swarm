"""Hopper SM90 Gen-10 396-CTA 100%-SMEM Branchless Vector-Max Pure-BF16 Online-Softmax HomoConj-CE (`nanotb-16/exp10`).

Gen-10 Upgrades over Gen-9:
  1. Preserves Gen-8/9's guaranteed 396 resident CTAs (`__launch_bounds__(256, 3)` at `V <= 32,768` / 64 KiB SMEM),
     NVRTC `--use_fast_math`, `U4BF16` 128-bit vector loads/stores, native SM90 `__bfloat1622float2` /
     `__floats2bfloat162_rn` conversions, branchless 8-wide Vector-Max online softmax (8x SFU ILP), zero-cold-HBM
     SMEM target read, and chunk-0 direct FP32 TensorCore epilogue -> async FP32 `reduce_scatter_tensor` (58.7 MB).
  2. Fuses Transducer Escape/Gutter `HomoConj-CE` (`conj_targets`, `beta_conj`) with ZERO extra SMEM, ZERO extra
     barriers, and ZERO extra warp branches (`conj_i = -1` when disabled -> 0 overhead in Stage 3).
  3. Supports `compute_wgrad=False` and `alloc_wgrad=False` so zero-sync fixed-budget `topk` Detached-Head
     `<tool_call>` `TF-MTP-{2,3}` shares the exact same 396-CTA SMEM CE kernel with 0 `wgrad` GEMM / 0 extra HBM.
"""
import os

import torch
import torch.distributed as dist
import torch.nn.functional as F

CE_BLOCK_SIZE = 256
CE_VEC_WIDTH = 8
_CE_KERNEL_CACHE = {}

_DENSE_CE_ONLINE_BF16_INPLACE_SOURCE = r"""
#include <cuda_bf16.h>

#define int64_t long long

struct __align__(16) U4BF16 {
    uint4 v;
};

#define CEIL_DIV(M, N) (((M) + (N) - 1) / (N))

extern "C" __global__ __launch_bounds__(BLOCK_SIZE, MIN_BLOCKS)
void dense_ce_online_bf16_inplace_kernel(
    __nv_bfloat16* __restrict__ logits_and_grad,
    const int64_t* __restrict__ targets,
    const int64_t* __restrict__ conj_targets,
    const float* __restrict__ weights,
    const float* __restrict__ ta_mask,
    const float* __restrict__ tau_rows,
    const float* __restrict__ inv_n_ptr,
    const float* __restrict__ beta_conj_ptr,
    const float* __restrict__ z_coeff_ptr,
    const float* __restrict__ floor_inv_temp_ptr,
    const float* __restrict__ softcap_ptr,
    float* __restrict__ w_losses,
    float* __restrict__ ta_losses,
    float* __restrict__ raw_nll
) {
    constexpr int VEC_WIDTH = 8;
    constexpr int STRIDE = BLOCK_SIZE * VEC_WIDTH;
    constexpr int NUM_FULL_LOADS = VOCAB_SIZE / STRIDE;
    constexpr int NUM_LOADS = CEIL_DIV(VOCAB_SIZE, STRIDE);
    static_assert(VOCAB_SIZE % VEC_WIDTH == 0);
    static_assert(SMEM_ELEMS % STRIDE == 0);

    const int64_t row = (int64_t)blockIdx.x;
    const float w_i = weights[row];
    const float ta_i = ta_mask[row];
    const int64_t target64 = targets[row];
    const bool valid_tgt = (target64 >= 0 && target64 < VOCAB_SIZE);
    const int tgt_i = valid_tgt ? (int)target64 : -1;
    const int64_t conj64 = conj_targets[row];
    const float b_raw = *beta_conj_ptr;
    const bool has_conj = (b_raw > 0.0f && conj64 >= 0 && conj64 < VOCAB_SIZE && (int)conj64 != tgt_i);
    const int conj_i = has_conj ? (int)conj64 : -1;
    const float b_eff = has_conj ? b_raw : 0.0f;
    const int64_t row_offset = row * (int64_t)VOCAB_SIZE;
    __nv_bfloat16* row_ptr = logits_and_grad + row_offset;

    // Fast exit on zero-weight / invalid-target rows: never read HBM logits!
    if ((w_i == 0.0f && ta_i == 0.0f) || !valid_tgt) {
        if (threadIdx.x == 0) {
            w_losses[row] = 0.0f;
            ta_losses[row] = 0.0f;
            raw_nll[row] = 0.0f;
        }
        U4BF16 zeros;
        zeros.v = make_uint4(0u, 0u, 0u, 0u);
        #pragma unroll 8
        for (int i = 0; i < NUM_LOADS; i++) {
            int idx = i * STRIDE + threadIdx.x * VEC_WIDTH;
            if (i < NUM_FULL_LOADS || idx < VOCAB_SIZE) {
                *reinterpret_cast<U4BF16*>(&row_ptr[idx]) = zeros;
            }
        }
        return;
    }

    const float sc = *softcap_ptr;
    const bool use_sc = (sc > 0.0f);
    const float inv_sc = use_sc ? (1.0f / sc) : 0.0f;

    // Overflow guard only if VOCAB_SIZE > SMEM_ELEMS (never taken at V=32,768)
    float z_t_overflow = 0.0f;
    float z_c_overflow = 0.0f;
    if (threadIdx.x == 0) {
        if (tgt_i >= SMEM_ELEMS) {
            z_t_overflow = __bfloat162float(row_ptr[tgt_i]);
            if (use_sc) z_t_overflow = sc * tanhf(z_t_overflow * inv_sc);
        }
        if (has_conj && conj_i >= SMEM_ELEMS) {
            z_c_overflow = __bfloat162float(row_ptr[conj_i]);
            if (use_sc) z_c_overflow = sc * tanhf(z_c_overflow * inv_sc);
        }
    }

    extern __shared__ __nv_bfloat16 smem[];

    // Pass 1: 128-bit HBM -> SMEM + branchless 8-wide vector-max online softmax (8x SFU ILP)
    float m = -1e30f;
    float d = 0.0f;
    #pragma unroll 8
    for (int i = 0; i < NUM_LOADS; i++) {
        int idx = i * STRIDE + threadIdx.x * VEC_WIDTH;
        if (i < NUM_FULL_LOADS || idx < VOCAB_SIZE) {
            U4BF16 u = *reinterpret_cast<const U4BF16*>(&row_ptr[idx]);
            if (idx < SMEM_ELEMS) {
                *reinterpret_cast<U4BF16*>(&smem[idx]) = u;
            }
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
            float2 f0 = __bfloat1622float2(b2[0]);
            float2 f1 = __bfloat1622float2(b2[1]);
            float2 f2 = __bfloat1622float2(b2[2]);
            float2 f3 = __bfloat1622float2(b2[3]);
            if (use_sc) {
                f0.x = sc * tanhf(f0.x * inv_sc); f0.y = sc * tanhf(f0.y * inv_sc);
                f1.x = sc * tanhf(f1.x * inv_sc); f1.y = sc * tanhf(f1.y * inv_sc);
                f2.x = sc * tanhf(f2.x * inv_sc); f2.y = sc * tanhf(f2.y * inv_sc);
                f3.x = sc * tanhf(f3.x * inv_sc); f3.y = sc * tanhf(f3.y * inv_sc);
            }
            float mv = fmaxf(
                fmaxf(fmaxf(f0.x, f0.y), fmaxf(f1.x, f1.y)),
                fmaxf(fmaxf(f2.x, f2.y), fmaxf(f3.x, f3.y))
            );
            float m_new = fmaxf(m, mv);
            d = (d == 0.0f) ? 0.0f : (d * __expf(m - m_new));
            d += (__expf(f0.x - m_new) + __expf(f0.y - m_new))
               + (__expf(f1.x - m_new) + __expf(f1.y - m_new))
               + (__expf(f2.x - m_new) + __expf(f2.y - m_new))
               + (__expf(f3.x - m_new) + __expf(f3.y - m_new));
            m = m_new;
        }
    }

    constexpr int NUM_WARPS = BLOCK_SIZE / 32;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    __shared__ float warp_m[NUM_WARPS];
    __shared__ float warp_d[NUM_WARPS];

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float m_o = __shfl_down_sync(0xFFFFFFFF, m, offset);
        float d_o = __shfl_down_sync(0xFFFFFFFF, d, offset);
        float m_new = fmaxf(m, m_o);
        float s0 = (d == 0.0f) ? 0.0f : (d * __expf(m - m_new));
        float s1 = (d_o == 0.0f) ? 0.0f : (d_o * __expf(m_o - m_new));
        d = s0 + s1;
        m = m_new;
    }
    if (lane_id == 0) {
        warp_m[warp_id] = m;
        warp_d[warp_id] = d;
    }
    __syncthreads();

    float block_m = warp_m[0];
    #pragma unroll
    for (int w = 1; w < NUM_WARPS; w++) {
        block_m = fmaxf(block_m, warp_m[w]);
    }
    float block_d = 0.0f;
    #pragma unroll
    for (int w = 0; w < NUM_WARPS; w++) {
        float dw = warp_d[w];
        if (dw > 0.0f) {
            block_d += dw * __expf(warp_m[w] - block_m);
        }
    }
    const float lse = block_m + __logf(block_d);

    const float z_coeff = *z_coeff_ptr;

    // Zero cold HBM read: fetch z_t (and optional z_c) straight from SMEM after __syncthreads()!
    // Optional Smooth Convex Per-Token Loss Flooring (CtxFloor): L_eff = tau + s * softplus((nll_eff - tau) / s)
    __shared__ float sh_g_floor;
    if (threadIdx.x == 0) {
        float z_t = (tgt_i < SMEM_ELEMS) ? __bfloat162float(smem[tgt_i]) : z_t_overflow;
        if (use_sc && tgt_i < SMEM_ELEMS) z_t = sc * tanhf(z_t * inv_sc);
        float nll_t = lse - z_t;
        float nll_eff = nll_t;
        if (has_conj) {
            float z_c = (conj_i < SMEM_ELEMS) ? __bfloat162float(smem[conj_i]) : z_c_overflow;
            if (use_sc && conj_i < SMEM_ELEMS) z_c = sc * tanhf(z_c * inv_sc);
            nll_eff = (1.0f - b_eff) * nll_t + b_eff * (lse - z_c);
        }
        const float tau_i = tau_rows[row];
        float g_floor = 1.0f;
        float loss_eff = nll_eff;
        if (tau_i > 0.0f) {
            const float inv_s = *floor_inv_temp_ptr;
            const float x = (nll_eff - tau_i) * inv_s;
            if (x >= 0.0f) {
                const float ex = __expf(-x);
                g_floor = 1.0f / (1.0f + ex);
                loss_eff = tau_i + (x + __logf(1.0f + ex)) / inv_s;
            } else {
                const float ex = __expf(x);
                g_floor = ex / (1.0f + ex);
                loss_eff = tau_i + __logf(1.0f + ex) / inv_s;
            }
        }
        sh_g_floor = g_floor;
        float z_pen = (z_coeff > 0.0f) ? (z_coeff * lse * lse) : 0.0f;
        w_losses[row] = w_i * (loss_eff + z_pen);
        ta_losses[row] = ta_i * nll_t;
        raw_nll[row] = nll_t;
    }
    __syncthreads();

    const float base_scale = w_i * (*inv_n_ptr);
    const float ce_scale = base_scale * sh_g_floor;
    const float p_scale = (z_coeff > 0.0f) ? (ce_scale + base_scale * (2.0f * z_coeff * lse)) : ce_scale;
    const float tgt_sub = ce_scale * (1.0f - b_eff);
    const float conj_sub = ce_scale * b_eff;
    #pragma unroll 8
    for (int i = 0; i < NUM_LOADS; i++) {
        int idx = i * STRIDE + threadIdx.x * VEC_WIDTH;
        if (i < NUM_FULL_LOADS || idx < VOCAB_SIZE) {
            U4BF16 u = (idx < SMEM_ELEMS)
                ? *reinterpret_cast<const U4BF16*>(&smem[idx])
                : *reinterpret_cast<const U4BF16*>(&row_ptr[idx]);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
            U4BF16 out_u;
            __nv_bfloat162* out_b2 = reinterpret_cast<__nv_bfloat162*>(&out_u);
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                float2 f2 = __bfloat1622float2(b2[k]);
                float t0 = 0.0f, t1 = 0.0f;
                float c_val0 = f2.x, c_val1 = f2.y;
                if (use_sc) {
                    t0 = tanhf(f2.x * inv_sc);
                    t1 = tanhf(f2.y * inv_sc);
                    c_val0 = sc * t0;
                    c_val1 = sc * t1;
                }
                int c0 = idx + 2 * k;
                float g0 = p_scale * __expf(c_val0 - lse) - ((c0 == tgt_i) ? tgt_sub : 0.0f) - ((c0 == conj_i) ? conj_sub : 0.0f);
                float g1 = p_scale * __expf(c_val1 - lse) - (((c0 + 1) == tgt_i) ? tgt_sub : 0.0f) - (((c0 + 1) == conj_i) ? conj_sub : 0.0f);
                if (use_sc) {
                    g0 *= (1.0f - t0 * t0);
                    g1 *= (1.0f - t1 * t1);
                }
                out_b2[k] = __floats2bfloat162_rn(g0, g1);
            }
            *reinterpret_cast<U4BF16*>(&row_ptr[idx]) = out_u;
        }
    }
}
"""


def _ensure_cuda_include_dirs():
    sp = os.path.dirname(os.path.dirname(torch.__file__))
    nv_rt = os.path.join(sp, "nvidia", "cuda_runtime")
    if (not os.environ.get("CUDA_HOME") or not os.path.isdir(os.environ.get("CUDA_HOME", ""))) and os.path.isdir(nv_rt):
        os.environ["CUDA_HOME"] = nv_rt
        try:
            import torch.utils.cpp_extension as _cext
            _cext.CUDA_HOME = nv_rt
        except Exception:
            pass
    inc = [p for p in (os.path.join(nv_rt, "include"), "/usr/local/cuda/include") if os.path.isdir(p)]
    return inc or ["/usr/local/cuda/include"]


_DENSE_CE_GATE = {"checked": False, "enabled": True}


def get_dense_bf16_ce_kernel(vocab_size: int):
    """Compiles and caches the SM90 396-CTA in-place 1-pass Online-Softmax BF16 HomoConj-CE kernel."""
    if not _DENSE_CE_GATE["enabled"]:
        return None
    if not torch.cuda.is_available():
        return None
    major, _ = torch.cuda.get_device_capability()
    if major < 8 or vocab_size % CE_VEC_WIDTH != 0:
        return None
    dev_idx = torch.cuda.current_device()
    key = (dev_idx, vocab_size)
    if key in _CE_KERNEL_CACHE:
        return _CE_KERNEL_CACHE[key]

    try:
        inc_dirs = _ensure_cuda_include_dirs()
        stride = CE_BLOCK_SIZE * CE_VEC_WIDTH  # 2048
        max_smem_elems = 98304 if major >= 9 else 49152
        if vocab_size <= max_smem_elems and vocab_size % stride == 0:
            smem_elems = vocab_size
        else:
            smem_elems = min(max_smem_elems, (vocab_size // stride) * stride)
        min_blocks = 3 if (major >= 9 and smem_elems <= 32768) else 2
        decls = (
            f"constexpr int VOCAB_SIZE = {vocab_size};\n"
            f"constexpr int BLOCK_SIZE = {CE_BLOCK_SIZE};\n"
            f"constexpr int SMEM_ELEMS = {smem_elems};\n"
            f"constexpr int MIN_BLOCKS = {min_blocks};\n"
        )
        cc = "90" if major >= 9 else f"{major}0"
        kern = torch.cuda._compile_kernel(
            decls + _DENSE_CE_ONLINE_BF16_INPLACE_SOURCE,
            "dense_ce_online_bf16_inplace_kernel",
            compute_capability=cc,
            cuda_include_dirs=inc_dirs,
            nvcc_options=["-lineinfo", "--use_fast_math"],
        )
        if smem_elems > 0:
            kern.set_shared_memory_config(smem_elems * 2)
        _CE_KERNEL_CACHE[key] = (kern, smem_elems)
    except Exception as exc:
        if int(os.environ.get("RANK", "0")) == 0:
            print(f"[warn] SM90 BF16 SMEM CE kernel compile fallback: {exc}", flush=True)
        _CE_KERNEL_CACHE[key] = None
    return _CE_KERNEL_CACHE[key]


def compose_surface_matrix(W_raw: torch.Tensor, owners_4v: torch.Tensor, out: torch.Tensor = None) -> torch.Tensor:
    """Composes 4-channel morphological DualSurface matrix [V, D] from raw owner table [V, D].

    Channel splits: [0:D/2] private, [D/2:3D/4] stem, [3D/4:7D/8] prefix3, [7D/8:D] suffix3.
    """
    V, D = W_raw.shape
    assert D % 8 == 0, f"DualSurface requires D % 8 == 0, got D={D}"
    d0 = D // 2
    d1 = D // 4
    d2 = D // 8
    c1 = d0 + d1
    c2 = c1 + d2
    if out is None:
        out = torch.empty_like(W_raw)
    out[:, :d0].copy_(W_raw[:, :d0])
    out[:, d0:c1].copy_(W_raw[owners_4v[1], d0:c1])
    out[:, c1:c2].copy_(W_raw[owners_4v[2], c1:c2])
    out[:, c2:D].copy_(W_raw[owners_4v[3], c2:D])
    return out


class DenseBF16CEWorkspace:
    """Preallocated zero-alloc HBM workspace for streaming in-place Pure-BF16 SMEM HomoConj-CE + Sharded lm_head."""

    def __init__(
        self, chunk: int, vocab: int, hidden: int, device: torch.device,
        world: int = 1, alloc_wgrad: bool = True,
    ):
        self.chunk = int(chunk)
        self.vocab = int(vocab)
        self.hidden = int(hidden)
        self.device = device
        self.world = max(1, int(world))
        self.head_per_rank = (self.vocab + self.world - 1) // self.world
        self.vocab_pad = self.head_per_rank * self.world
        act_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
        self.buf_bf16 = torch.empty((chunk, vocab), dtype=act_dt, device=device)
        self.w_losses = torch.empty((chunk,), dtype=torch.float32, device=device)
        self.ta_losses = torch.empty((chunk,), dtype=torch.float32, device=device)
        self.raw_nll = torch.empty((chunk,), dtype=torch.float32, device=device)
        self.inv_n_buf = torch.empty((), dtype=torch.float32, device=device)
        self.beta_conj_buf = torch.zeros((), dtype=torch.float32, device=device)
        self.z_coeff_buf = torch.zeros((), dtype=torch.float32, device=device)
        self.floor_inv_temp_buf = torch.full((), 20.0, dtype=torch.float32, device=device)
        self.softcap_buf = torch.zeros((), dtype=torch.float32, device=device)
        self.dummy_conj = torch.full((chunk,), -1, dtype=torch.long, device=device)
        self.dummy_tau = torch.zeros((chunk,), dtype=torch.float32, device=device)
        if alloc_wgrad:
            self.gW_fp32_pad = torch.zeros((self.vocab_pad, hidden), dtype=torch.float32, device=device)
            self.gW_fp32 = self.gW_fp32_pad[:self.vocab]
            self.gW_surf_tmp = None
        else:
            self.gW_fp32_pad = None
            self.gW_fp32 = None
            self.gW_surf_tmp = None
        self.W_surf_buf = None
        self.use_mm_fp32_out = False
        self.use_addmm_fp32_out = False
        if alloc_wgrad:
            try:
                _a = torch.zeros((16, 16), dtype=torch.bfloat16, device=device)
                _b = torch.zeros((16, 16), dtype=torch.bfloat16, device=device)
                _o = torch.empty((16, 16), dtype=torch.float32, device=device)
                torch.mm(_a.t(), _b, out=_o, out_dtype=torch.float32)
                self.use_mm_fp32_out = True
                try:
                    torch.addmm(_o, _a.t(), _b, out=_o)
                    self.use_addmm_fp32_out = True
                except Exception:
                    self.use_addmm_fp32_out = False
            except Exception:
                self.use_mm_fp32_out = False
            if self.use_mm_fp32_out and not self.use_addmm_fp32_out:
                self.gW_chunk = torch.empty((vocab, hidden), dtype=torch.float32, device=device)
            elif not self.use_mm_fp32_out:
                self.gW_chunk = torch.empty((vocab, hidden), dtype=torch.bfloat16, device=device)
            else:
                self.gW_chunk = None
        else:
            self.gW_chunk = None


class FusedDenseBF16CE(torch.autograd.Function):
    """Streaming In-Place Pure-BF16 396-CTA 100%-SMEM 1-Pass Online-Softmax HomoConj-CE -> Async Sharded `reduce_scatter`.

    Overlaps `lm_head` FP32 `reduce_scatter_tensor` (58.7 MB ring traffic vs 117.4 MB `all_reduce`) 100%
    with the entire 12-layer GAU trunk backward! Also supports `compute_wgrad=False` for detached-head TF-MTP.
    """

    @staticmethod
    def forward(
        ctx, h, W_bf16, tgt, w, a_mask, w_mean, w_work, min_denom: float,
        ws: DenseBF16CEWorkspace, g_head_sh, head_works_list, args_stats_out,
        conj_tgt=None, beta_conj: float = 0.0, compute_wgrad: bool = True,
        z_loss_coeff: float = 0.0, tok_nll_out=None, surf_owners=None,
        grad_scale: float = 1.0, accum_wgrad: bool = False, launch_rs: bool = True,
        tau_rows=None, floor_temp: float = 0.05, head_bias=None, gb_fp32=None,
        logit_softcap: float = 0.0, args_only_hb_grad: bool = False,
    ):
        V, D = W_bf16.shape
        N = h.shape[0]
        kern_info = get_dense_bf16_ce_kernel(V) if (h.is_cuda and h.dtype == torch.bfloat16) else None

        if w_work is not None:
            w_work.wait()
        inv_w = float(grad_scale) / w_mean.clamp(min=min_denom)
        ws.inv_n_buf.copy_(inv_w)
        b_conj_val = float(beta_conj) if (conj_tgt is not None and float(beta_conj) > 0.0) else 0.0
        ws.beta_conj_buf.fill_(b_conj_val)
        z_c_val = float(z_loss_coeff) if float(z_loss_coeff) > 0.0 else 0.0
        ws.z_coeff_buf.fill_(z_c_val)
        inv_floor_s = 1.0 / max(1e-4, float(floor_temp))
        ws.floor_inv_temp_buf.fill_(inv_floor_s)
        sc_val = float(logit_softcap) if float(logit_softcap) > 0.0 else 0.0
        ws.softcap_buf.fill_(sc_val)

        chunk = ws.chunk
        gh = torch.empty_like(h)
        if compute_wgrad and (not accum_wgrad) and (not ws.use_mm_fp32_out or kern_info is None or N == 0):
            ws.gW_fp32.zero_()
        loss = torch.zeros((), device=h.device, dtype=torch.float32)
        a_nll = torch.zeros((), device=h.device, dtype=torch.float32)

        if surf_owners is not None:
            if ws.W_surf_buf is None or ws.W_surf_buf.shape != (V, D) or ws.W_surf_buf.dtype != W_bf16.dtype:
                ws.W_surf_buf = torch.empty((V, D), dtype=W_bf16.dtype, device=W_bf16.device)
            if not accum_wgrad:
                compose_surface_matrix(W_bf16, surf_owners, out=ws.W_surf_buf)
            W_use = ws.W_surf_buf
        else:
            W_use = W_bf16
        W_t = W_use.t()
        hb_dt = head_bias.to(device=h.device, dtype=ws.buf_bf16.dtype).contiguous() if head_bias is not None else None
        for i in range(0, N, chunk):
            m = min(chunk, N - i)
            hc = h[i:i + m]
            buf_c = ws.buf_bf16[:m]
            wl_c = ws.w_losses[:m]
            tl_c = ws.ta_losses[:m]
            rn_c = ws.raw_nll[:m]
            ct_c = conj_tgt[i:i + m] if (b_conj_val > 0.0 and conj_tgt is not None) else ws.dummy_conj[:m]
            tau_c = tau_rows[i:i + m] if (tau_rows is not None) else ws.dummy_tau[:m]

            if hb_dt is not None:
                torch.addmm(hb_dt, hc, W_t, out=buf_c)
            else:
                torch.mm(hc, W_t, out=buf_c)
            if kern_info is not None:
                kern, smem_elems = kern_info
                kern(
                    (m, 1, 1),
                    (CE_BLOCK_SIZE, 1, 1),
                    (
                        buf_c,
                        tgt[i:i + m],
                        ct_c,
                        w[i:i + m],
                        a_mask[i:i + m],
                        tau_c,
                        ws.inv_n_buf,
                        ws.beta_conj_buf,
                        ws.z_coeff_buf,
                        ws.floor_inv_temp_buf,
                        ws.softcap_buf,
                        wl_c,
                        tl_c,
                        rn_c,
                    ),
                    shared_mem=smem_elems * 2,
                )
                loss = loss + wl_c.sum()
                a_nll = a_nll + tl_c.sum()
                if tok_nll_out is not None:
                    tok_nll_out[i:i + m].copy_(rn_c)
            else:
                tc = tgt[i:i + m]
                wc = w[i:i + m]
                ac = a_mask[i:i + m]
                lf_raw = buf_c.float()
                if sc_val > 0.0:
                    t_sc = torch.tanh(lf_raw * (1.0 / sc_val))
                    lf = sc_val * t_sc
                else:
                    t_sc = None
                    lf = lf_raw
                lse = torch.logsumexp(lf, dim=-1)
                logp = lf - lse[:, None]
                nll_t = F.nll_loss(logp, tc, reduction="none")
                p_f = logp.exp()
                if b_conj_val > 0.0:
                    has_c = (ct_c >= 0) & (ct_c < V) & (ct_c != tc)
                    ct_safe = ct_c.clamp(min=0, max=V - 1)
                    nll_c = F.nll_loss(logp, ct_safe, reduction="none")
                    nll_eff = torch.where(has_c, (1.0 - b_conj_val) * nll_t + b_conj_val * nll_c, nll_t)
                else:
                    has_c = None
                    ct_safe = None
                    nll_eff = nll_t
                if tau_rows is not None:
                    has_tau = tau_c > 0.0
                    x_f = (nll_eff - tau_c) * inv_floor_s
                    g_floor = torch.where(has_tau, torch.sigmoid(x_f), torch.ones_like(nll_eff))
                    loss_eff = torch.where(has_tau, tau_c + F.softplus(x_f) / inv_floor_s, nll_eff)
                else:
                    g_floor = torch.ones_like(nll_eff)
                    loss_eff = nll_eff
                if z_c_val > 0.0:
                    g_f = p_f * (g_floor + 2.0 * z_c_val * lse)[:, None]
                else:
                    g_f = p_f * g_floor[:, None]
                if b_conj_val > 0.0:
                    tgt_sub = torch.where(has_c, -(1.0 - b_conj_val) * g_floor, -g_floor).unsqueeze(1)
                    conj_sub = torch.where(has_c, -b_conj_val * g_floor, torch.zeros_like(g_floor)).unsqueeze(1)
                    g_f.scatter_add_(1, tc[:, None], tgt_sub)
                    g_f.scatter_add_(1, ct_safe[:, None], conj_sub)
                else:
                    g_f.scatter_add_(1, tc[:, None], (-g_floor).unsqueeze(1))
                if z_c_val > 0.0:
                    loss_eff = loss_eff + z_c_val * (lse * lse)
                loss = loss + (loss_eff * wc).sum()
                a_nll = a_nll + (nll_t * ac).sum()
                if tok_nll_out is not None:
                    tok_nll_out[i:i + m].copy_(nll_t.detach())
                g_f.mul_((wc * inv_w)[:, None])
                if t_sc is not None:
                    g_f.mul_(1.0 - t_sc * t_sc)
                buf_c.copy_(g_f.to(buf_c.dtype))

            if gb_fp32 is not None:
                if args_only_hb_grad:
                    gb_fp32.add_((a_mask[i:i + m].to(buf_c.dtype).unsqueeze(0) @ buf_c).float().squeeze(0))
                else:
                    gb_fp32.add_(buf_c.float().sum(dim=0))

            torch.mm(buf_c, W_use, out=gh[i:i + m])

            if compute_wgrad:
                if ws.use_mm_fp32_out and kern_info is not None:
                    if i == 0 and (not accum_wgrad):
                        torch.mm(buf_c.t(), hc, out=ws.gW_fp32, out_dtype=torch.float32)
                    elif ws.use_addmm_fp32_out:
                        torch.addmm(ws.gW_fp32, buf_c.t(), hc, out=ws.gW_fp32)
                    else:
                        torch.mm(buf_c.t(), hc, out=ws.gW_chunk, out_dtype=torch.float32)
                        ws.gW_fp32.add_(ws.gW_chunk)
                else:
                    ws.gW_fp32.add_(torch.mm(buf_c.t(), hc).float())

        if compute_wgrad and launch_rs:
            if surf_owners is not None:
                d0 = D // 2
                d1 = D // 4
                d2 = D // 8
                c1 = d0 + d1
                c2 = c1 + d2
                if ws.gW_surf_tmp is None or ws.gW_surf_tmp.shape != (V, D - d0):
                    ws.gW_surf_tmp = torch.empty((V, D - d0), dtype=torch.float32, device=h.device)
                ws.gW_surf_tmp.zero_()
                ws.gW_surf_tmp[:, :d1].index_add_(0, surf_owners[1], ws.gW_fp32[:, d0:c1])
                ws.gW_surf_tmp[:, d1:d1 + d2].index_add_(0, surf_owners[2], ws.gW_fp32[:, c1:c2])
                ws.gW_surf_tmp[:, d1 + d2:].index_add_(0, surf_owners[3], ws.gW_fp32[:, c2:D])
                ws.gW_fp32[:, d0:D].copy_(ws.gW_surf_tmp)
            if ws.vocab_pad > V:
                ws.gW_fp32_pad[V:].zero_()

            if head_works_list is not None and dist.is_initialized() and dist.get_world_size() > 1:
                if g_head_sh is not None and dist.get_backend() != "gloo":
                    head_works_list.append(
                        dist.reduce_scatter_tensor(g_head_sh, ws.gW_fp32_pad, op=dist.ReduceOp.AVG, async_op=True)
                    )
                else:
                    head_works_list.append(
                        dist.all_reduce(ws.gW_fp32_pad, op=dist.ReduceOp.AVG, async_op=True)
                    )
            elif g_head_sh is not None:
                g_head_sh.copy_(ws.gW_fp32_pad[:g_head_sh.shape[0]])

        if args_stats_out is not None:
            args_stats_out[0] = a_nll.detach()
            args_stats_out[1] = a_mask.sum().detach()
        ctx.save_for_backward(gh)
        return loss * inv_w

    @staticmethod
    def backward(ctx, go):
        (gh,) = ctx.saved_tensors
        return (
            gh * go.to(gh.dtype),
            None, None, None, None, None, None, None,
            None, None, None, None, None, None, None,
            None, None, None, None, None, None, None, None, None, None,
            None, None,
        )


def verify_dense_bf16_ce(vocab: int, hidden: int, device: torch.device) -> bool:
    """Strict pre-clock numerical equivalence self-test on GPU against exact FP32 HomoConj-CE + Z-Loss + CtxFloor + Softcap."""
    if get_dense_bf16_ce_kernel(vocab) is None:
        return False
    gen = torch.Generator(device=device).manual_seed(12345)
    N = 1024
    h = torch.randn((N, hidden), generator=gen, device=device, dtype=torch.bfloat16) * 0.5
    W = torch.randn((vocab, hidden), generator=gen, device=device, dtype=torch.bfloat16) * 0.05
    tgt = torch.randint(0, vocab, (N,), generator=gen, device=device, dtype=torch.long)
    conj = torch.randint(0, vocab, (N,), generator=gen, device=device, dtype=torch.long)
    conj[::3] = -1
    conj[1::7] = tgt[1::7]
    w = torch.rand((N,), generator=gen, device=device, dtype=torch.float32)
    w[:128] = 0.0
    a_mask = (torch.rand((N,), generator=gen, device=device, dtype=torch.float32) > 0.7).float()
    a_mask[:64] = 0.0
    w_mean = w.sum()
    ws = DenseBF16CEWorkspace(512, vocab, hidden, device, world=1)

    hb_test = torch.randn((vocab,), generator=gen, device=device, dtype=torch.float32) * 0.5
    for beta_conj, z_coeff, tau_v, use_hb, sc_v in (
        (0.0, 0.0, 0.0, False, 0.0),
        (0.10, 0.0, 0.0, False, 0.0),
        (0.0, 2e-4, 0.0, True, 0.0),
        (0.10, 2e-4, 0.35, True, 0.0),
        (0.0, 0.0, 0.35, True, 30.0),
    ):
        tau_r = torch.where(a_mask > 0.5, torch.zeros_like(w), torch.full_like(w, tau_v)) if tau_v > 0.0 else None
        hb_cur = hb_test if use_hb else None
        gb_cur = torch.zeros((vocab,), device=device, dtype=torch.float32) if use_hb else None
        h1 = h.detach().clone().requires_grad_(True)
        stats = [torch.zeros((), device=device), torch.zeros((), device=device)]
        raw_out = torch.zeros((N,), device=device, dtype=torch.float32)
        loss1 = FusedDenseBF16CE.apply(
            h1, W, tgt, w, a_mask, w_mean, None, 1.0, ws, None, None, stats,
            conj if beta_conj > 0.0 else None, beta_conj, True,
            z_coeff, raw_out, None, 1.0, False, True, tau_r, 0.05, hb_cur, gb_cur,
            sc_v, False,
        )
        loss1.backward()

        h2 = h.detach().float().clone().requires_grad_(True)
        W2 = W.detach().float().clone().requires_grad_(True)
        hb2 = hb_cur.detach().float().clone().requires_grad_(True) if use_hb else None
        logits2 = h2 @ W2.t()
        if hb2 is not None:
            logits2 = logits2 + hb2[None, :]
        if sc_v > 0.0:
            logits2 = sc_v * torch.tanh(logits2 * (1.0 / sc_v))
        lse2 = torch.logsumexp(logits2, dim=-1)
        logp2 = logits2 - lse2[:, None]
        nll_t2 = F.nll_loss(logp2, tgt, reduction="none")
        if beta_conj > 0.0:
            has_c = (conj >= 0) & (conj < vocab) & (conj != tgt)
            nll_c2 = F.nll_loss(logp2, conj.clamp(min=0, max=vocab - 1), reduction="none")
            nll2 = torch.where(has_c, (1.0 - beta_conj) * nll_t2 + beta_conj * nll_c2, nll_t2)
        else:
            nll2 = nll_t2
        if tau_r is not None:
            has_t = tau_r > 0.0
            nll2 = torch.where(has_t, tau_r + 0.05 * F.softplus((nll2 - tau_r) / 0.05), nll2)
        if z_coeff > 0.0:
            nll2 = nll2 + z_coeff * (lse2 * lse2)
        loss2 = (nll2 * w).sum() / w_mean.clamp(min=1.0)
        loss2.backward()

        l_err = abs(float(loss1.item()) - float(loss2.item()))
        a_err = abs(float(stats[0].item()) - float((nll_t2 * a_mask).sum().item()))
        gh_rel = float((h1.grad.float() - h2.grad).norm() / h2.grad.norm().clamp(min=1e-8))
        gw_rel = float((ws.gW_fp32 - W2.grad).norm() / W2.grad.norm().clamp(min=1e-8))
        gb_ok = True
        if use_hb and gb_cur is not None and hb2 is not None and hb2.grad is not None:
            gb_rel = float((gb_cur - hb2.grad).norm() / hb2.grad.norm().clamp(min=1e-8))
            gb_ok = (gb_rel < 2e-2)
        if not (l_err < 1e-2 and a_err < 2e-1 and gh_rel < 2e-2 and gw_rel < 2e-2 and gb_ok):
            return False
    return True


def select_verified_dense_ce(
    prefer_dense_ce: bool, vocab: int, hidden: int, device: torch.device
) -> bool:
    """Runs cross-rank SM90 BF16 CE + CtxFloor + head_bias VJP parity check and synchronizes gate across DDP."""
    if not prefer_dense_ce or device.type != "cuda":
        _DENSE_CE_GATE["checked"] = True
        _DENSE_CE_GATE["enabled"] = False
        return False
    _DENSE_CE_GATE["enabled"] = True
    ok_local = 1 if verify_dense_bf16_ce(vocab=vocab, hidden=hidden, device=device) else 0
    if dist.is_initialized() and dist.get_world_size() > 1:
        flag = torch.tensor([ok_local], dtype=torch.int32, device=device if dist.get_backend() != "gloo" else "cpu")
        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
        ok_local = int(flag.item())
    _DENSE_CE_GATE["checked"] = True
    _DENSE_CE_GATE["enabled"] = bool(ok_local == 1)
    return _DENSE_CE_GATE["enabled"]
