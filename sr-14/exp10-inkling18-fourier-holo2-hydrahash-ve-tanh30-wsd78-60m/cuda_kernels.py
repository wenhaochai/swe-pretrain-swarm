"""Hopper SM90 Gen-11 396-CTA 100%-SMEM Pre-Bias Softcap (`asym23` / `tanh30` / `linear`) Pure-BF16 Online-Softmax HomoConj-CE.

Gen-11 Upgrades over Gen-10:
  1. Fuses pre-bias asymmetric sigmoid softcap (`"asym23"`: `cap * sigmoid((raw + 5.0) / 7.5) + b_v`) and `"tanh30"`
     directly inside the 396-CTA 64-KiB SMEM kernel (`__launch_bounds__(256, 3)` at `V <= 32,768`, `0` extra SMEM,
     `0` extra HBM): `smem` stores raw `h @ W^T` in BF16, Pass 1 evaluates `lg(raw) + b_v` in FP32 registers for online
     softmax, and Pass 2 applies exact Jacobian `jac(raw)` (`(cap / 7.5) * sig * (1 - sig)`) before BF16 `dH` & `dW` GEMMs.
  2. Moves `head_bias` (`[V]` FP32, 128 KiB L2-resident) inside the kernel via 128-bit `float4` loads so `torch.mm`
     replaces `torch.addmm` and `head_bias` retains full FP32 precision after pre-bias softcap.
  3. Preserves `HomoConj-CE`, `z_loss`, `compute_wgrad=False` (for `TF-MTP-{2,3}`), and overlapped ZeRO-1 `reduce_scatter`.
"""
import os

import torch
import torch.distributed as dist
import torch.nn.functional as F

import lexical as LEX

CE_BLOCK_SIZE = 256
CE_VEC_WIDTH = 8
SOFTCAP_LINEAR = 0
SOFTCAP_ASYM23 = 1
SOFTCAP_TANH30 = 2
_CE_KERNEL_CACHE = {}


def parse_softcap_mode(head_mode: str | None, softcap_scale: float | None = None) -> tuple[int, float]:
    """Return `(mode_id, cap_or_scale)` matching `model.py` (`linear` -> `(0, scale)`, `asym23` -> `(1, 23.0)`, `tanh30` -> `(2, 30.0)`)."""
    m = (head_mode or "linear").strip().lower()
    if m in ("", "none", "linear", "off"):
        sc = 1.0 if softcap_scale is None else float(softcap_scale)
        return SOFTCAP_LINEAR, sc
    if m in ("asym23", "asym_sig23", "sig23"):
        sc = 23.0 if softcap_scale is None else float(softcap_scale)
        return SOFTCAP_ASYM23, sc
    if m in ("tanh30", "tanh"):
        sc = 30.0 if softcap_scale is None else float(softcap_scale)
        return SOFTCAP_TANH30, sc
    raise ValueError(f"Unsupported head_mode={head_mode!r}")


_DENSE_CE_ONLINE_BF16_INPLACE_SOURCE = r"""
#include <cuda_bf16.h>

#define int64_t long long

struct __align__(16) U4BF16 {
    uint4 v;
};

#define CEIL_DIV(M, N) (((M) + (N) - 1) / (N))

__device__ __forceinline__ float eval_logit_scalar(float raw, float b, float cap) {
    if constexpr (SOFTCAP_MODE == 0) {
        return raw * cap + b;
    } else if constexpr (SOFTCAP_MODE == 1) {
        float u = 1.0f / (1.0f + __expf(-(raw + 5.0f) * (1.0f / 7.5f)));
        return cap * u + b;
    } else {
        float x = raw * (1.0f / 30.0f);
        float ax = fabsf(x);
        float e = __expf(-2.0f * ax);
        float t = copysignf((1.0f - e) / (1.0f + e), x);
        return cap * t + b;
    }
}

__device__ __forceinline__ void eval_logit_and_jac(float raw, float b, float cap, float& lg, float& jac) {
    if constexpr (SOFTCAP_MODE == 0) {
        lg = raw * cap + b;
        jac = cap;
    } else if constexpr (SOFTCAP_MODE == 1) {
        float u = 1.0f / (1.0f + __expf(-(raw + 5.0f) * (1.0f / 7.5f)));
        lg = cap * u + b;
        jac = (cap * (1.0f / 7.5f)) * u * (1.0f - u);
    } else {
        float x = raw * (1.0f / 30.0f);
        float ax = fabsf(x);
        float e = __expf(-2.0f * ax);
        float t = copysignf((1.0f - e) / (1.0f + e), x);
        lg = cap * t + b;
        jac = (cap * (1.0f / 30.0f)) * (1.0f - t * t);
    }
}

extern "C" __global__ __launch_bounds__(BLOCK_SIZE, MIN_BLOCKS)
void dense_ce_online_bf16_inplace_kernel(
    __nv_bfloat16* __restrict__ logits_and_grad,
    const float* __restrict__ head_bias,
    const int64_t* __restrict__ targets,
    const int64_t* __restrict__ conj_targets,
    const float* __restrict__ weights,
    const float* __restrict__ ta_mask,
    const float* __restrict__ ls_weights,
    const float* __restrict__ inv_n_ptr,
    const float* __restrict__ beta_conj_ptr,
    const float* __restrict__ z_coeff_ptr,
    const float* __restrict__ cap_ptr,
    float* __restrict__ w_losses,
    float* __restrict__ ta_losses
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
    const float ls_raw = ls_weights[row];
    const float ls_i = (ls_raw > 0.0f) ? fminf(ls_raw, 0.999f) : 0.0f;
    const int64_t target64 = targets[row];
    const bool valid_tgt = (target64 >= 0 && target64 < VOCAB_SIZE);
    const int tgt_i = valid_tgt ? (int)target64 : -1;
    const int64_t conj64 = conj_targets[row];
    const float b_raw = *beta_conj_ptr;
    const bool has_conj = (b_raw > 0.0f && conj64 >= 0 && conj64 < VOCAB_SIZE && (int)conj64 != tgt_i);
    const int conj_i = has_conj ? (int)conj64 : -1;
    const float b_eff = has_conj ? b_raw : 0.0f;
    const float cap = *cap_ptr;
    const int64_t row_offset = row * (int64_t)VOCAB_SIZE;
    __nv_bfloat16* row_ptr = logits_and_grad + row_offset;

    // Fast exit on zero-weight / invalid-target rows: never read HBM logits!
    if ((w_i == 0.0f && ta_i == 0.0f) || !valid_tgt) {
        if (threadIdx.x == 0) {
            w_losses[row] = 0.0f;
            ta_losses[row] = 0.0f;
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

    // Overflow guard only if VOCAB_SIZE > SMEM_ELEMS (never taken at V=32,768)
    float raw_t_overflow = 0.0f;
    float raw_c_overflow = 0.0f;
    if (threadIdx.x == 0) {
        if (tgt_i >= SMEM_ELEMS) {
            raw_t_overflow = __bfloat162float(row_ptr[tgt_i]);
        }
        if (has_conj && conj_i >= SMEM_ELEMS) {
            raw_c_overflow = __bfloat162float(row_ptr[conj_i]);
        }
    }

    extern __shared__ __nv_bfloat16 smem[];

    // Pass 1: 128-bit HBM -> SMEM + branchless 8-wide vector-max online softmax (8x SFU ILP)
    float m = -1e30f;
    float d = 0.0f;
    float sum_lg = 0.0f;
    #pragma unroll 8
    for (int i = 0; i < NUM_LOADS; i++) {
        int idx = i * STRIDE + threadIdx.x * VEC_WIDTH;
        if (i < NUM_FULL_LOADS || idx < VOCAB_SIZE) {
            U4BF16 u = *reinterpret_cast<const U4BF16*>(&row_ptr[idx]);
            if (idx < SMEM_ELEMS) {
                *reinterpret_cast<U4BF16*>(&smem[idx]) = u;
            }
            float4 hb0, hb1;
            if constexpr (HAS_BIAS) {
                hb0 = *reinterpret_cast<const float4*>(&head_bias[idx]);
                hb1 = *reinterpret_cast<const float4*>(&head_bias[idx + 4]);
            } else {
                hb0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                hb1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
            float2 f0 = __bfloat1622float2(b2[0]);
            float2 f1 = __bfloat1622float2(b2[1]);
            float2 f2 = __bfloat1622float2(b2[2]);
            float2 f3 = __bfloat1622float2(b2[3]);
            float lg0 = eval_logit_scalar(f0.x, hb0.x, cap);
            float lg1 = eval_logit_scalar(f0.y, hb0.y, cap);
            float lg2 = eval_logit_scalar(f1.x, hb0.z, cap);
            float lg3 = eval_logit_scalar(f1.y, hb0.w, cap);
            float lg4 = eval_logit_scalar(f2.x, hb1.x, cap);
            float lg5 = eval_logit_scalar(f2.y, hb1.y, cap);
            float lg6 = eval_logit_scalar(f3.x, hb1.z, cap);
            float lg7 = eval_logit_scalar(f3.y, hb1.w, cap);
            sum_lg += ((lg0 + lg1) + (lg2 + lg3)) + ((lg4 + lg5) + (lg6 + lg7));
            float mv = fmaxf(
                fmaxf(fmaxf(lg0, lg1), fmaxf(lg2, lg3)),
                fmaxf(fmaxf(lg4, lg5), fmaxf(lg6, lg7))
            );
            float m_new = fmaxf(m, mv);
            d = (d == 0.0f) ? 0.0f : (d * __expf(m - m_new));
            d += (__expf(lg0 - m_new) + __expf(lg1 - m_new))
               + (__expf(lg2 - m_new) + __expf(lg3 - m_new))
               + (__expf(lg4 - m_new) + __expf(lg5 - m_new))
               + (__expf(lg6 - m_new) + __expf(lg7 - m_new));
            m = m_new;
        }
    }

    constexpr int NUM_WARPS = BLOCK_SIZE / 32;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    __shared__ float warp_m[NUM_WARPS];
    __shared__ float warp_d[NUM_WARPS];
    __shared__ float warp_s[NUM_WARPS];

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float m_o = __shfl_down_sync(0xFFFFFFFF, m, offset);
        float d_o = __shfl_down_sync(0xFFFFFFFF, d, offset);
        float s_o = __shfl_down_sync(0xFFFFFFFF, sum_lg, offset);
        float m_new = fmaxf(m, m_o);
        float s0 = (d == 0.0f) ? 0.0f : (d * __expf(m - m_new));
        float s1 = (d_o == 0.0f) ? 0.0f : (d_o * __expf(m_o - m_new));
        d = s0 + s1;
        m = m_new;
        sum_lg += s_o;
    }
    if (lane_id == 0) {
        warp_m[warp_id] = m;
        warp_d[warp_id] = d;
        warp_s[warp_id] = sum_lg;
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

    // Zero cold HBM read: fetch raw_t (and optional raw_c) straight from SMEM after __syncthreads()!
    if (threadIdx.x == 0) {
        float raw_t = (tgt_i < SMEM_ELEMS) ? __bfloat162float(smem[tgt_i]) : raw_t_overflow;
        float b_t = HAS_BIAS ? head_bias[tgt_i] : 0.0f;
        float z_t = eval_logit_scalar(raw_t, b_t, cap);
        float nll_t = lse - z_t;
        float nll_eff = nll_t;
        if (has_conj) {
            float raw_c = (conj_i < SMEM_ELEMS) ? __bfloat162float(smem[conj_i]) : raw_c_overflow;
            float b_c = HAS_BIAS ? head_bias[conj_i] : 0.0f;
            float z_c = eval_logit_scalar(raw_c, b_c, cap);
            nll_eff = (1.0f - b_eff) * nll_t + b_eff * (lse - z_c);
        }
        if (ls_i > 0.0f) {
            float total_lg = 0.0f;
            #pragma unroll
            for (int w = 0; w < NUM_WARPS; w++) {
                total_lg += warp_s[w];
            }
            float mean_lg = total_lg * (1.0f / (float)VOCAB_SIZE);
            nll_eff = (1.0f - ls_i) * nll_eff + ls_i * (lse - mean_lg);
        }
        float z_pen = (z_coeff > 0.0f) ? (z_coeff * lse * lse) : 0.0f;
        w_losses[row] = w_i * (nll_eff + z_pen);
        ta_losses[row] = ta_i * nll_t;
    }

    const float scale = w_i * (*inv_n_ptr);
    const float p_scale = (z_coeff > 0.0f) ? (scale * (1.0f + 2.0f * z_coeff * lse)) : scale;
    const float one_m_ls = 1.0f - ls_i;
    const float tgt_sub = scale * one_m_ls * (1.0f - b_eff);
    const float conj_sub = scale * one_m_ls * b_eff;
    const float unif_sub = scale * ls_i * (1.0f / (float)VOCAB_SIZE);
    #pragma unroll 8
    for (int i = 0; i < NUM_LOADS; i++) {
        int idx = i * STRIDE + threadIdx.x * VEC_WIDTH;
        if (i < NUM_FULL_LOADS || idx < VOCAB_SIZE) {
            U4BF16 u = (idx < SMEM_ELEMS)
                ? *reinterpret_cast<const U4BF16*>(&smem[idx])
                : *reinterpret_cast<const U4BF16*>(&row_ptr[idx]);
            float hb_arr[8];
            if constexpr (HAS_BIAS) {
                float4 hb0 = *reinterpret_cast<const float4*>(&head_bias[idx]);
                float4 hb1 = *reinterpret_cast<const float4*>(&head_bias[idx + 4]);
                hb_arr[0] = hb0.x; hb_arr[1] = hb0.y; hb_arr[2] = hb0.z; hb_arr[3] = hb0.w;
                hb_arr[4] = hb1.x; hb_arr[5] = hb1.y; hb_arr[6] = hb1.z; hb_arr[7] = hb1.w;
            } else {
                #pragma unroll
                for (int r = 0; r < 8; r++) hb_arr[r] = 0.0f;
            }
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
            U4BF16 out_u;
            __nv_bfloat162* out_b2 = reinterpret_cast<__nv_bfloat162*>(&out_u);
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                float2 f2 = __bfloat1622float2(b2[k]);
                int c0 = idx + 2 * k;
                float lg0, jac0, lg1, jac1;
                eval_logit_and_jac(f2.x, hb_arr[2 * k], cap, lg0, jac0);
                eval_logit_and_jac(f2.y, hb_arr[2 * k + 1], cap, lg1, jac1);
                float dp0 = p_scale * __expf(lg0 - lse) - unif_sub - ((c0 == tgt_i) ? tgt_sub : 0.0f) - ((c0 == conj_i) ? conj_sub : 0.0f);
                float dp1 = p_scale * __expf(lg1 - lse) - unif_sub - (((c0 + 1) == tgt_i) ? tgt_sub : 0.0f) - (((c0 + 1) == conj_i) ? conj_sub : 0.0f);
                out_b2[k] = __floats2bfloat162_rn(dp0 * jac0, dp1 * jac1);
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


def get_dense_bf16_ce_kernel(vocab_size: int, softcap_mode: int = 0, has_bias: bool = False):
    """Compiles and caches the SM90 396-CTA in-place 1-pass Online-Softmax BF16 Softcap+HomoConj-CE kernel."""
    if not torch.cuda.is_available():
        return None
    major, _ = torch.cuda.get_device_capability()
    if major < 8 or vocab_size % CE_VEC_WIDTH != 0:
        return None
    dev_idx = torch.cuda.current_device()
    key = (dev_idx, int(vocab_size), int(softcap_mode), bool(has_bias))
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
            f"constexpr int VOCAB_SIZE = {int(vocab_size)};\n"
            f"constexpr int BLOCK_SIZE = {CE_BLOCK_SIZE};\n"
            f"constexpr int SMEM_ELEMS = {smem_elems};\n"
            f"constexpr int MIN_BLOCKS = {min_blocks};\n"
            f"constexpr int SOFTCAP_MODE = {int(softcap_mode)};\n"
            f"constexpr bool HAS_BIAS = {'true' if has_bias else 'false'};\n"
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


class DenseBF16CEWorkspace:
    """Preallocated zero-alloc HBM workspace for streaming in-place Pure-BF16 SMEM Softcap+HomoConj-CE + Sharded lm_head."""

    def __init__(
        self, chunk: int, vocab: int, hidden: int, device: torch.device,
        world: int = 1, alloc_wgrad: bool = True, surf_rows=None,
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
        self.inv_n_buf = torch.empty((), dtype=torch.float32, device=device)
        self.beta_conj_buf = torch.zeros((), dtype=torch.float32, device=device)
        self.z_coeff_buf = torch.zeros((), dtype=torch.float32, device=device)
        self.cap_buf = torch.ones((), dtype=torch.float32, device=device)
        self.head_bias_buf = torch.zeros((vocab,), dtype=torch.float32, device=device)
        self._hb_cache_key = None
        self.dummy_conj = torch.full((chunk,), -1, dtype=torch.long, device=device)
        self.dummy_ls = torch.zeros((chunk,), dtype=torch.float32, device=device)
        self.surf_rows = surf_rows.to(device=device, dtype=torch.long) if surf_rows is not None else None
        if alloc_wgrad:
            self.gW_fp32_pad = torch.zeros((self.vocab_pad, hidden), dtype=torch.float32, device=device)
            self.gW_fp32 = self.gW_fp32_pad[:self.vocab]
            self.surf_tmp = (
                torch.empty((vocab, max(1, hidden // 4)), dtype=torch.float32, device=device)
                if self.surf_rows is not None
                else None
            )
        else:
            self.gW_fp32_pad = None
            self.gW_fp32 = None
            self.surf_tmp = None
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

    def get_aligned_head_bias(self, head_bias: torch.Tensor) -> torch.Tensor:
        key = (int(head_bias.data_ptr()), int(head_bias._version))
        if self._hb_cache_key != key:
            self.head_bias_buf.copy_(head_bias.to(device=self.device, dtype=torch.float32))
            self._hb_cache_key = key
        return self.head_bias_buf


def _eval_softcap_and_jac_torch(raw_f32: torch.Tensor, mode_id: int, cap: float, b_f32=None):
    if mode_id == SOFTCAP_LINEAR:
        lg = raw_f32 * cap if cap != 1.0 else raw_f32
        jac = cap
    elif mode_id == SOFTCAP_ASYM23:
        u = torch.sigmoid((raw_f32 + 5.0) * (1.0 / 7.5))
        lg = cap * u
        jac = (cap * (1.0 / 7.5)) * u * (1.0 - u)
    else:
        t = torch.tanh(raw_f32 * (1.0 / 30.0))
        lg = cap * t
        jac = (cap * (1.0 / 30.0)) * (1.0 - t * t)
    if b_f32 is not None:
        lg = lg + b_f32
    return lg, jac


class FusedDenseBF16CE(torch.autograd.Function):
    """Streaming In-Place Pure-BF16 396-CTA 100%-SMEM 1-Pass Online-Softmax Softcap+HomoConj-CE -> Async Sharded `reduce_scatter`."""

    @staticmethod
    def forward(
        ctx, h, W_bf16, tgt, w, a_mask, w_mean, w_work, min_denom: float,
        ws: DenseBF16CEWorkspace, g_head_sh, head_works_list, args_stats_out,
        conj_tgt=None, beta_conj: float = 0.0, compute_wgrad: bool = True,
        z_loss_coeff: float = 0.0, head_bias=None,
        head_mode: str = "linear", softcap_scale: float | None = None,
        ls_weights=None,
    ):
        V, D = W_bf16.shape
        N = h.shape[0]
        mode_id, cap_val = parse_softcap_mode(head_mode, softcap_scale)
        has_bias = (head_bias is not None and head_bias.numel() == V)
        kern_info = (
            get_dense_bf16_ce_kernel(V, softcap_mode=mode_id, has_bias=has_bias)
            if (h.is_cuda and h.dtype == torch.bfloat16)
            else None
        )

        if w_work is not None:
            w_work.wait()
        inv_w = 1.0 / w_mean.clamp(min=min_denom)
        ws.inv_n_buf.copy_(inv_w)
        b_conj_val = float(beta_conj) if (conj_tgt is not None and float(beta_conj) > 0.0) else 0.0
        ws.beta_conj_buf.fill_(b_conj_val)
        z_c_val = float(z_loss_coeff) if float(z_loss_coeff) > 0.0 else 0.0
        ws.z_coeff_buf.fill_(z_c_val)
        ws.cap_buf.fill_(float(cap_val))

        hb_aligned = ws.get_aligned_head_bias(head_bias) if has_bias else ws.head_bias_buf
        b_f32_row = hb_aligned.unsqueeze(0) if has_bias else None

        chunk = ws.chunk
        gh = torch.empty_like(h)
        if compute_wgrad and (not ws.use_mm_fp32_out or kern_info is None or N == 0):
            ws.gW_fp32.zero_()
        loss = torch.zeros((), device=h.device, dtype=torch.float32)
        a_nll = torch.zeros((), device=h.device, dtype=torch.float32)

        W_t = W_bf16.t()
        for i in range(0, N, chunk):
            m = min(chunk, N - i)
            hc = h[i:i + m]
            buf_c = ws.buf_bf16[:m]
            wl_c = ws.w_losses[:m]
            tl_c = ws.ta_losses[:m]
            ct_c = conj_tgt[i:i + m] if (b_conj_val > 0.0 and conj_tgt is not None) else ws.dummy_conj[:m]
            ls_c = ls_weights[i:i + m] if ls_weights is not None else ws.dummy_ls[:m]

            torch.mm(hc, W_t, out=buf_c)
            if kern_info is not None:
                kern, smem_elems = kern_info
                kern(
                    (m, 1, 1),
                    (CE_BLOCK_SIZE, 1, 1),
                    (
                        buf_c,
                        hb_aligned,
                        tgt[i:i + m],
                        ct_c,
                        w[i:i + m],
                        a_mask[i:i + m],
                        ls_c,
                        ws.inv_n_buf,
                        ws.beta_conj_buf,
                        ws.z_coeff_buf,
                        ws.cap_buf,
                        wl_c,
                        tl_c,
                    ),
                    shared_mem=smem_elems * 2,
                )
                loss = loss + wl_c.sum()
                a_nll = a_nll + tl_c.sum()
            else:
                tc = tgt[i:i + m]
                wc = w[i:i + m]
                ac = a_mask[i:i + m]
                raw_f = buf_c.float()
                lf, jac_f = _eval_softcap_and_jac_torch(raw_f, mode_id, cap_val, b_f32_row)
                lse = torch.logsumexp(lf, dim=-1)
                logp = lf - lse[:, None]
                nll_t = F.nll_loss(logp, tc, reduction="none")
                p_f = logp.exp()
                g_f = p_f * (1.0 + 2.0 * z_c_val * lse)[:, None] if z_c_val > 0.0 else p_f
                if ls_weights is not None:
                    lsc = ls_c.to(dtype=torch.float32).clamp(0.0, 0.999)
                    one_m_ls = (1.0 - lsc).unsqueeze(1)
                else:
                    lsc = None
                    one_m_ls = 1.0
                if b_conj_val > 0.0:
                    has_c = (ct_c >= 0) & (ct_c < V) & (ct_c != tc)
                    ct_safe = ct_c.clamp(min=0, max=V - 1)
                    nll_c = F.nll_loss(logp, ct_safe, reduction="none")
                    nll_eff = torch.where(has_c, (1.0 - b_conj_val) * nll_t + b_conj_val * nll_c, nll_t)
                    tgt_sub = torch.where(has_c, -(1.0 - b_conj_val), -1.0).unsqueeze(1) * one_m_ls
                    conj_sub = torch.where(has_c, -b_conj_val, 0.0).unsqueeze(1) * one_m_ls
                    g_f.scatter_add_(1, tc[:, None], tgt_sub)
                    g_f.scatter_add_(1, ct_safe[:, None], conj_sub)
                else:
                    nll_eff = nll_t
                    t_sub = (
                        -one_m_ls
                        if isinstance(one_m_ls, torch.Tensor)
                        else torch.full((m, 1), -1.0, device=lf.device, dtype=torch.float32)
                    )
                    g_f.scatter_add_(1, tc[:, None], t_sub)
                if lsc is not None:
                    mean_lf = lf.mean(dim=-1)
                    nll_eff = (1.0 - lsc) * nll_eff + lsc * (lse - mean_lf)
                    g_f.sub_((lsc * (1.0 / float(V))).unsqueeze(1))
                if z_c_val > 0.0:
                    nll_eff = nll_eff + z_c_val * (lse * lse)
                loss = loss + (nll_eff * wc).sum()
                a_nll = a_nll + (nll_t * ac).sum()
                if isinstance(jac_f, torch.Tensor):
                    g_f.mul_(jac_f)
                elif jac_f != 1.0:
                    g_f.mul_(jac_f)
                g_f.mul_((wc * inv_w)[:, None])
                buf_c.copy_(g_f.to(buf_c.dtype))

            torch.mm(buf_c, W_bf16, out=gh[i:i + m])

            if compute_wgrad:
                if ws.use_mm_fp32_out and kern_info is not None:
                    if i == 0:
                        torch.mm(buf_c.t(), hc, out=ws.gW_fp32, out_dtype=torch.float32)
                    elif ws.use_addmm_fp32_out:
                        torch.addmm(ws.gW_fp32, buf_c.t(), hc, out=ws.gW_fp32)
                    else:
                        torch.mm(buf_c.t(), hc, out=ws.gW_chunk, out_dtype=torch.float32)
                        ws.gW_fp32.add_(ws.gW_chunk)
                else:
                    ws.gW_fp32.add_(torch.mm(buf_c.t(), hc).float())

        if compute_wgrad:
            if ws.surf_rows is not None:
                LEX.scatter_surface_grad_(ws.gW_fp32, ws.surf_rows, ws.surf_tmp)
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
            None, None, None, None, None,
        )


def verify_dense_bf16_ce(vocab: int, hidden: int, device: torch.device) -> bool:
    """Strict pre-clock numerical equivalence self-test on GPU against exact FP32 Softcap+HomoConj-CE + Z-Loss + Split-LS."""
    if get_dense_bf16_ce_kernel(vocab, softcap_mode=SOFTCAP_LINEAR, has_bias=False) is None:
        return False
    if get_dense_bf16_ce_kernel(vocab, softcap_mode=SOFTCAP_ASYM23, has_bias=True) is None:
        return False
    if get_dense_bf16_ce_kernel(vocab, softcap_mode=SOFTCAP_TANH30, has_bias=True) is None:
        return False
    gen = torch.Generator(device=device).manual_seed(12345)
    N = 1024
    h = torch.randn((N, hidden), generator=gen, device=device, dtype=torch.bfloat16) * 0.5
    W = torch.randn((vocab, hidden), generator=gen, device=device, dtype=torch.bfloat16) * 0.08
    tgt = torch.randint(0, vocab, (N,), generator=gen, device=device, dtype=torch.long)
    conj = torch.randint(0, vocab, (N,), generator=gen, device=device, dtype=torch.long)
    conj[::3] = -1
    conj[1::7] = tgt[1::7]
    w = torch.rand((N,), generator=gen, device=device, dtype=torch.float32)
    w[:128] = 0.0
    a_mask = (torch.rand((N,), generator=gen, device=device, dtype=torch.float32) > 0.7).float()
    a_mask[:64] = 0.0
    ls_vec = torch.zeros((N,), device=device, dtype=torch.float32)
    ls_vec[1::3] = 0.45
    ls_vec[2::3] = 0.20
    ls_vec = torch.where(a_mask > 0.0, torch.zeros_like(ls_vec), ls_vec)
    w_mean = w.sum()
    ws = DenseBF16CEWorkspace(512, vocab, hidden, device, world=1)

    hb_vec = torch.randn((vocab,), generator=gen, device=device, dtype=torch.float32) * 0.25
    cases = (
        (0.0, 0.0, None, "linear", 1.0, None),
        (0.10, 0.0, None, "linear", 1.0, ls_vec),
        (0.0, 2e-4, hb_vec, "linear", 1.0, ls_vec),
        (0.10, 2e-4, hb_vec, "asym23", 23.0, None),
        (0.10, 2e-4, hb_vec, "tanh30", 30.0, ls_vec),
    )
    for beta_conj, z_coeff, hb, hmode, sc_scale, ls_w in cases:
        h1 = h.detach().clone().requires_grad_(True)
        stats = [torch.zeros((), device=device), torch.zeros((), device=device)]
        loss1 = FusedDenseBF16CE.apply(
            h1, W, tgt, w, a_mask, w_mean, None, 1.0, ws, None, None, stats,
            conj if beta_conj > 0.0 else None, beta_conj, True, z_coeff, hb,
            hmode, sc_scale, ls_w,
        )
        loss1.backward()

        h2 = h.detach().float().clone().requires_grad_(True)
        W2 = W.detach().float().clone().requires_grad_(True)
        raw2 = h2 @ W2.t()
        if hmode == "asym23":
            logits2 = sc_scale * torch.sigmoid((raw2 + 5.0) * (1.0 / 7.5))
        elif hmode == "tanh30":
            logits2 = sc_scale * torch.tanh(raw2 * (1.0 / 30.0))
        else:
            logits2 = raw2 * sc_scale
        if hb is not None:
            logits2 = logits2 + hb.float().unsqueeze(0)
        lse2 = torch.logsumexp(logits2, dim=-1)
        logp2 = logits2 - lse2[:, None]
        nll_t2 = F.nll_loss(logp2, tgt, reduction="none")
        if beta_conj > 0.0:
            has_c = (conj >= 0) & (conj < vocab) & (conj != tgt)
            nll_c2 = F.nll_loss(logp2, conj.clamp(min=0, max=vocab - 1), reduction="none")
            nll2 = torch.where(has_c, (1.0 - beta_conj) * nll_t2 + beta_conj * nll_c2, nll_t2)
        else:
            nll2 = nll_t2
        if ls_w is not None:
            nll2 = (1.0 - ls_w) * nll2 + ls_w * (lse2 - logits2.mean(dim=-1))
        if z_coeff > 0.0:
            nll2 = nll2 + z_coeff * (lse2 * lse2)
        loss2 = (nll2 * w).sum() / w_mean.clamp(min=1.0)
        loss2.backward()

        l_err = abs(float(loss1.item()) - float(loss2.item()))
        a_err = abs(float(stats[0].item()) - float((nll_t2 * a_mask).sum().item()))
        gh_rel = float((h1.grad.float() - h2.grad).norm() / h2.grad.norm().clamp(min=1e-8))
        gw_rel = float((ws.gW_fp32 - W2.grad).norm() / W2.grad.norm().clamp(min=1e-8))
        if not (l_err < 1.5e-2 and a_err < 2.5e-1 and gh_rel < 2.5e-2 and gw_rel < 2.5e-2):
            mode_id, _ = parse_softcap_mode(hmode, sc_scale)
            _CE_KERNEL_CACHE[(device.index, vocab, mode_id, hb is not None)] = None
            return False
    return True
