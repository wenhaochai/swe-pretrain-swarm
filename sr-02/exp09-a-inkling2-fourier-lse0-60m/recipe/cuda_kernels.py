"""Hopper SM90 Gen-10 396-CTA 100%-SMEM Branchless Vector-Max Pure-BF16 Online-Softmax HomoConj-CE (`exp09`).

Capabilities:
  1. Guaranteed 396 resident CTAs (`__launch_bounds__(256, 3)` at `V <= 32,768` / 64 KiB SMEM),
     NVRTC `--use_fast_math`, `U4BF16` 128-bit vector loads/stores, native SM90 `__bfloat1622float2` /
     `__floats2bfloat162_rn` conversions, branchless 8-wide Vector-Max online softmax, zero-cold-HBM
     SMEM target read, and chunk-0 direct FP32 TensorCore epilogue -> async FP32 `reduce_scatter_tensor`.
  2. Zero-overhead cuBLASLt epilogue `head_bias` (`torch.addmm(b_bf16, hc, W_t, out=buf_c)`) for
     `logsumexp(b) == 0` `<tool_args>` marginal log-prior (`0` extra HBM reads/writes).
  3. Zero-buffer multi-microbatch `accum_mode` (`0`=single, `1`=first, `2`=mid, `3`=final) + `grad_scale`
     so constant-`N_loc=32,768` Stage-3 `grad_accum=2` runs with `0` extra HBM, `0` Inductor recompile,
     and only ONE `DualSurface` scatter + ONE `reduce_scatter_tensor` per optimizer step.
"""
import os

import torch
import torch.distributed as dist
import torch.nn.functional as F

import lexical as LEX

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
    const float* __restrict__ inv_n_ptr,
    const float* __restrict__ beta_conj_ptr,
    const float* __restrict__ beta_conf_ptr,
    const float* __restrict__ z_loss_ptr,
    const float* __restrict__ ls_nonargs_ptr,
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
    const float raw_ta = ta_mask[row];
    const float ta_i = (raw_ta > 0.0f) ? 1.0f : 0.0f;
    const int64_t target64 = targets[row];
    const bool valid_tgt = (target64 >= 0 && target64 < VOCAB_SIZE);
    const int tgt_i = valid_tgt ? (int)target64 : -1;
    const int64_t conj64 = conj_targets[row];
    const float b_raw = *beta_conj_ptr;
    const float b_conf = (raw_ta > 1.5f) ? 0.0f : (*beta_conf_ptr);
    const bool use_conf = (b_conf > 0.0f);
    const bool has_conj = (b_raw > 0.0f && conj64 >= 0 && conj64 < VOCAB_SIZE && (int)conj64 != tgt_i);
    const int conj_i = has_conj ? (int)conj64 : -1;
    const float b_eff = has_conj ? b_raw : 0.0f;
    const int64_t row_offset = row * (int64_t)VOCAB_SIZE;
    __nv_bfloat16* row_ptr = logits_and_grad + row_offset;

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

    float z_t_overflow = 0.0f;
    float z_c_overflow = 0.0f;
    if (threadIdx.x == 0) {
        if (tgt_i >= SMEM_ELEMS) {
            z_t_overflow = __bfloat162float(row_ptr[tgt_i]);
        }
        if (has_conj && conj_i >= SMEM_ELEMS) {
            z_c_overflow = __bfloat162float(row_ptr[conj_i]);
        }
    }

    extern __shared__ __nv_bfloat16 smem[];
    const float ls_eff = (ta_i == 0.0f) ? (*ls_nonargs_ptr) : 0.0f;
    const bool use_ls = (ls_eff > 0.0f);

    float m = -1e30f;
    float d = 0.0f;
    float edz = 0.0f;
    float z_sum = 0.0f;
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
            if (use_ls) {
                z_sum += (f0.x + f0.y) + (f1.x + f1.y) + (f2.x + f2.y) + (f3.x + f3.y);
            }
            float mv = fmaxf(
                fmaxf(fmaxf(f0.x, f0.y), fmaxf(f1.x, f1.y)),
                fmaxf(fmaxf(f2.x, f2.y), fmaxf(f3.x, f3.y))
            );
            float m_new = fmaxf(m, mv);
            float sc = (d == 0.0f) ? 0.0f : __expf(m - m_new);
            float d_prev = d * sc;
            float dz0x = f0.x - m_new, dz0y = f0.y - m_new;
            float dz1x = f1.x - m_new, dz1y = f1.y - m_new;
            float dz2x = f2.x - m_new, dz2y = f2.y - m_new;
            float dz3x = f3.x - m_new, dz3y = f3.y - m_new;
            float e0x = __expf(dz0x), e0y = __expf(dz0y);
            float e1x = __expf(dz1x), e1y = __expf(dz1y);
            float e2x = __expf(dz2x), e2y = __expf(dz2y);
            float e3x = __expf(dz3x), e3y = __expf(dz3y);
            if (use_conf) {
                edz = (d == 0.0f) ? 0.0f : (edz * sc + d_prev * (m - m_new));
                edz += (e0x * dz0x + e0y * dz0y)
                     + (e1x * dz1x + e1y * dz1y)
                     + (e2x * dz2x + e2y * dz2y)
                     + (e3x * dz3x + e3y * dz3y);
            }
            d = d_prev + (e0x + e0y) + (e1x + e1y) + (e2x + e2y) + (e3x + e3y);
            m = m_new;
        }
    }

    constexpr int NUM_WARPS = BLOCK_SIZE / 32;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    __shared__ float warp_m[NUM_WARPS];
    __shared__ float warp_d[NUM_WARPS];
    __shared__ float warp_edz[NUM_WARPS];
    __shared__ float warp_z[NUM_WARPS];

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float m_o = __shfl_down_sync(0xFFFFFFFF, m, offset);
        float d_o = __shfl_down_sync(0xFFFFFFFF, d, offset);
        float edz_o = use_conf ? __shfl_down_sync(0xFFFFFFFF, edz, offset) : 0.0f;
        float z_o = use_ls ? __shfl_down_sync(0xFFFFFFFF, z_sum, offset) : 0.0f;
        float m_new = fmaxf(m, m_o);
        float s0 = (d == 0.0f) ? 0.0f : __expf(m - m_new);
        float s1 = (d_o == 0.0f) ? 0.0f : __expf(m_o - m_new);
        float ds0 = d * s0;
        float ds1 = d_o * s1;
        if (use_conf) {
            float e0 = (d == 0.0f) ? 0.0f : (edz * s0 + ds0 * (m - m_new));
            float e1 = (d_o == 0.0f) ? 0.0f : (edz_o * s1 + ds1 * (m_o - m_new));
            edz = e0 + e1;
        }
        d = ds0 + ds1;
        m = m_new;
        z_sum += z_o;
    }
    if (lane_id == 0) {
        warp_m[warp_id] = m;
        warp_d[warp_id] = d;
        warp_edz[warp_id] = edz;
        warp_z[warp_id] = z_sum;
    }
    __syncthreads();

    float block_m = warp_m[0];
    #pragma unroll
    for (int w = 1; w < NUM_WARPS; w++) {
        block_m = fmaxf(block_m, warp_m[w]);
    }
    float block_d = 0.0f;
    float block_edz = 0.0f;
    float block_z = 0.0f;
    #pragma unroll
    for (int w = 0; w < NUM_WARPS; w++) {
        float dw = warp_d[w];
        if (dw > 0.0f) {
            float dm = warp_m[w] - block_m;
            float sw = __expf(dm);
            float dws = dw * sw;
            block_d += dws;
            if (use_conf) {
                block_edz += warp_edz[w] * sw + dws * dm;
            }
        }
        if (use_ls) {
            block_z += warp_z[w];
        }
    }
    const float log_d = __logf(block_d);
    const float lse = block_m + log_d;
    const float ent = use_conf ? (log_d - block_edz / fmaxf(block_d, 1e-12f)) : 0.0f;
    const float z_loss_val = *z_loss_ptr;

    if (threadIdx.x == 0) {
        float z_t = (tgt_i < SMEM_ELEMS) ? __bfloat162float(smem[tgt_i]) : z_t_overflow;
        float nll_t = lse - z_t;
        float nll_hard = nll_t;
        if (has_conj) {
            float z_c = (conj_i < SMEM_ELEMS) ? __bfloat162float(smem[conj_i]) : z_c_overflow;
            nll_hard = (1.0f - b_eff) * nll_t + b_eff * (lse - z_c);
        }
        float nll_eff = use_ls
            ? ((1.0f - ls_eff) * nll_hard + ls_eff * (lse - block_z * (1.0f / (float)VOCAB_SIZE)))
            : nll_hard;
        float row_loss = nll_eff - b_conf * ent;
        if (z_loss_val > 0.0f) {
            row_loss += z_loss_val * lse * lse;
        }
        w_losses[row] = w_i * row_loss;
        ta_losses[row] = ta_i * nll_t;
    }

    const float scale = w_i * (*inv_n_ptr);
    const float z_grad_shift = (z_loss_val > 0.0f) ? (2.0f * z_loss_val * lse) : 0.0f;
    const float p_scale = scale * (1.0f + z_grad_shift);
    const float uni_sub = use_ls ? (scale * ls_eff * (1.0f / (float)VOCAB_SIZE)) : 0.0f;
    const float tgt_sub = scale * (1.0f - ls_eff) * (1.0f - b_eff);
    const float conj_sub = scale * (1.0f - ls_eff) * b_eff;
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
            if (use_conf) {
                #pragma unroll
                for (int k = 0; k < 4; k++) {
                    float2 f2 = __bfloat1622float2(b2[k]);
                    int c0 = idx + 2 * k;
                    float lp0 = f2.x - lse;
                    float lp1 = f2.y - lse;
                    float p0 = __expf(lp0);
                    float p1 = __expf(lp1);
                    float g0 = scale * p0 * (1.0f + b_conf * (lp0 + ent) + z_grad_shift) - uni_sub - ((c0 == tgt_i) ? tgt_sub : 0.0f) - ((c0 == conj_i) ? conj_sub : 0.0f);
                    float g1 = scale * p1 * (1.0f + b_conf * (lp1 + ent) + z_grad_shift) - uni_sub - (((c0 + 1) == tgt_i) ? tgt_sub : 0.0f) - (((c0 + 1) == conj_i) ? conj_sub : 0.0f);
                    out_b2[k] = __floats2bfloat162_rn(g0, g1);
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 4; k++) {
                    float2 f2 = __bfloat1622float2(b2[k]);
                    int c0 = idx + 2 * k;
                    float g0 = p_scale * __expf(f2.x - lse) - uni_sub - ((c0 == tgt_i) ? tgt_sub : 0.0f) - ((c0 == conj_i) ? conj_sub : 0.0f);
                    float g1 = p_scale * __expf(f2.y - lse) - uni_sub - (((c0 + 1) == tgt_i) ? tgt_sub : 0.0f) - (((c0 + 1) == conj_i) ? conj_sub : 0.0f);
                    out_b2[k] = __floats2bfloat162_rn(g0, g1);
                }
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


def get_dense_bf16_ce_kernel(vocab_size: int):
    """Compiles and caches the SM90 396-CTA in-place 1-pass Online-Softmax BF16 HomoConj-CE kernel."""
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
        stride = CE_BLOCK_SIZE * CE_VEC_WIDTH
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


class DenseBF16CEWorkspace:
    """Preallocated zero-alloc HBM workspace for streaming in-place Pure-BF16 SMEM HomoConj-CE + Sharded lm_head."""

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
        self.beta_conf_buf = torch.zeros((), dtype=torch.float32, device=device)
        self.z_loss_buf = torch.zeros((), dtype=torch.float32, device=device)
        self.ls_nonargs_buf = torch.zeros((), dtype=torch.float32, device=device)
        self.dummy_conj = torch.full((chunk,), -1, dtype=torch.long, device=device)
        self.tgt_hits = torch.zeros((vocab,), dtype=torch.float32, device=device)
        self.sW_bf16_pad = None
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


class FusedDenseBF16CE(torch.autograd.Function):
    """Streaming In-Place Pure-BF16 396-CTA 100%-SMEM Online-Softmax HomoConj-CE -> Async Sharded `reduce_scatter`."""

    @staticmethod
    def forward(
        ctx, h, W_bf16, tgt, w, a_mask, w_mean, w_work, min_denom: float,
        ws: DenseBF16CEWorkspace, g_head_sh, head_works_list, args_stats_out,
        conj_tgt=None, beta_conj: float = 0.0, compute_wgrad: bool = True,
        beta_conf: float = 0.0, sand_head_s_sh=None, z_loss: float = 0.0,
        head_bias=None, accum_mode: int = 0, grad_scale: float = 1.0,
        ls_nonargs: float = 0.0,
    ):
        V, D = W_bf16.shape
        N = h.shape[0]
        kern_info = get_dense_bf16_ce_kernel(V) if (h.is_cuda and h.dtype == torch.bfloat16) else None
        is_first = int(accum_mode) in (0, 1)
        is_final = int(accum_mode) in (0, 3)

        if w_work is not None:
            w_work.wait()
        inv_w = 1.0 / w_mean.clamp(min=min_denom)
        ws.inv_n_buf.copy_(inv_w)
        b_conj_val = float(beta_conj) if (conj_tgt is not None and float(beta_conj) > 0.0) else 0.0
        b_conf_val = float(beta_conf) if float(beta_conf) > 0.0 else 0.0
        z_loss_val = float(z_loss) if float(z_loss) > 0.0 else 0.0
        ls_na_val = max(0.0, min(0.95, float(ls_nonargs))) if float(ls_nonargs) > 0.0 else 0.0
        ws.beta_conj_buf.fill_(b_conj_val)
        ws.beta_conf_buf.fill_(b_conf_val)
        ws.z_loss_buf.fill_(z_loss_val)
        ws.ls_nonargs_buf.fill_(ls_na_val)

        chunk = ws.chunk
        gh = torch.empty_like(h)
        if compute_wgrad and is_first and (not ws.use_mm_fp32_out or kern_info is None or N == 0):
            ws.gW_fp32.zero_()
        loss = torch.zeros((), device=h.device, dtype=torch.float32)
        a_nll = torch.zeros((), device=h.device, dtype=torch.float32)

        W_t = W_bf16.t()
        b_bias_dt = (
            head_bias.to(device=h.device, dtype=ws.buf_bf16.dtype).reshape(-1)
            if head_bias is not None
            else None
        )
        for i in range(0, N, chunk):
            m = min(chunk, N - i)
            hc = h[i:i + m]
            buf_c = ws.buf_bf16[:m]
            wl_c = ws.w_losses[:m]
            tl_c = ws.ta_losses[:m]
            ct_c = conj_tgt[i:i + m] if (b_conj_val > 0.0 and conj_tgt is not None) else ws.dummy_conj[:m]

            if b_bias_dt is not None:
                torch.addmm(b_bias_dt, hc, W_t, out=buf_c)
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
                        ws.inv_n_buf,
                        ws.beta_conj_buf,
                        ws.beta_conf_buf,
                        ws.z_loss_buf,
                        ws.ls_nonargs_buf,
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
                ac_raw = a_mask[i:i + m]
                ac = (ac_raw > 0.0).float()
                ls_row = torch.where(ac > 0.0, 0.0, ls_na_val) if ls_na_val > 0.0 else None
                lf = buf_c.float()
                lse_f = torch.logsumexp(lf, dim=-1)
                logp = lf - lse_f[:, None]
                nll_t = F.nll_loss(logp, tc, reduction="none")
                p_f = logp.exp()
                z_grad_col = (2.0 * z_loss_val * lse_f)[:, None] if z_loss_val > 0.0 else 0.0
                if b_conf_val > 0.0:
                    bc_row = torch.where(ac_raw > 1.5, 0.0, b_conf_val)
                    ent = -(p_f * logp).sum(dim=-1)
                    g_f = p_f * (1.0 + bc_row.unsqueeze(1) * (logp + ent.unsqueeze(1)) + z_grad_col)
                else:
                    bc_row = None
                    ent = None
                    g_f = p_f * (1.0 + z_grad_col) if z_loss_val > 0.0 else p_f.clone()
                one_m_ls = (1.0 - ls_row) if ls_row is not None else 1.0
                if b_conj_val > 0.0:
                    has_c = (ct_c >= 0) & (ct_c < V) & (ct_c != tc)
                    ct_safe = ct_c.clamp(min=0, max=V - 1)
                    nll_c = F.nll_loss(logp, ct_safe, reduction="none")
                    nll_hard = torch.where(has_c, (1.0 - b_conj_val) * nll_t + b_conj_val * nll_c, nll_t)
                    tgt_sub = (torch.where(has_c, -(1.0 - b_conj_val), -1.0) * one_m_ls).unsqueeze(1)
                    conj_sub = (torch.where(has_c, -b_conj_val, 0.0) * one_m_ls).unsqueeze(1)
                    g_f.scatter_add_(1, tc[:, None], tgt_sub)
                    g_f.scatter_add_(1, ct_safe[:, None], conj_sub)
                else:
                    nll_hard = nll_t
                    if ls_row is not None:
                        g_f.scatter_add_(1, tc[:, None], (-one_m_ls).unsqueeze(1))
                    else:
                        g_f.scatter_add_(1, tc[:, None], torch.full((m, 1), -1.0, device=lf.device, dtype=torch.float32))
                if ls_row is not None:
                    nll_eff = one_m_ls * nll_hard + ls_row * (lse_f - lf.mean(dim=-1))
                    g_f.sub_((ls_row * (1.0 / float(V))).unsqueeze(1))
                else:
                    nll_eff = nll_hard
                if b_conf_val > 0.0:
                    nll_eff = nll_eff - bc_row * ent
                if z_loss_val > 0.0:
                    nll_eff = nll_eff + z_loss_val * (lse_f * lse_f)
                loss = loss + (nll_eff * wc).sum()
                a_nll = a_nll + (nll_t * ac).sum()
                g_f.mul_((wc * inv_w)[:, None])
                buf_c.copy_(g_f.to(buf_c.dtype))

            torch.mm(buf_c, W_bf16, out=gh[i:i + m])

            if compute_wgrad:
                if ws.use_mm_fp32_out and kern_info is not None:
                    if is_first and i == 0:
                        torch.mm(buf_c.t(), hc, out=ws.gW_fp32, out_dtype=torch.float32)
                    elif ws.use_addmm_fp32_out:
                        torch.addmm(ws.gW_fp32, buf_c.t(), hc, out=ws.gW_fp32)
                    else:
                        torch.mm(buf_c.t(), hc, out=ws.gW_chunk, out_dtype=torch.float32)
                        ws.gW_fp32.add_(ws.gW_chunk)
                else:
                    ws.gW_fp32.add_(torch.mm(buf_c.t(), hc).float())

        if compute_wgrad and is_final:
            if abs(float(grad_scale) - 1.0) > 1e-12:
                ws.gW_fp32.mul_(float(grad_scale))
            if ws.surf_rows is not None:
                LEX.scatter_surface_grad_(ws.gW_fp32, ws.surf_rows, ws.surf_tmp)
            if ws.vocab_pad > V:
                ws.gW_fp32_pad[V:].zero_()

            if sand_head_s_sh is not None:
                if ws.sW_bf16_pad is None or ws.sW_bf16_pad.dtype != sand_head_s_sh.dtype:
                    ws.sW_bf16_pad = torch.zeros(
                        (ws.vocab_pad, D), dtype=sand_head_s_sh.dtype, device=h.device
                    )
                ws.tgt_hits.zero_()
                ws.tgt_hits.scatter_add_(
                    0, tgt.clamp(0, V - 1), ((w > 0.0) & (tgt >= 0) & (tgt < V)).float()
                )
                is_tgt_f = (ws.tgt_hits > 0.0).unsqueeze(1).to(ws.gW_fp32.dtype)
                row_rms = ws.gW_fp32.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
                ws.sW_bf16_pad[:V].copy_(
                    (torch.tanh(ws.gW_fp32 / row_rms) * is_tgt_f).to(sand_head_s_sh.dtype)
                )
                if ws.vocab_pad > V:
                    ws.sW_bf16_pad[V:].zero_()

            if head_works_list is not None and dist.is_initialized() and dist.get_world_size() > 1:
                if g_head_sh is not None and dist.get_backend() != "gloo":
                    head_works_list.append(
                        dist.reduce_scatter_tensor(g_head_sh, ws.gW_fp32_pad, op=dist.ReduceOp.AVG, async_op=True)
                    )
                    if sand_head_s_sh is not None:
                        head_works_list.append(
                            dist.reduce_scatter_tensor(
                                sand_head_s_sh, ws.sW_bf16_pad, op=dist.ReduceOp.AVG, async_op=True
                            )
                        )
                else:
                    head_works_list.append(
                        dist.all_reduce(ws.gW_fp32_pad, op=dist.ReduceOp.AVG, async_op=True)
                    )
                    if sand_head_s_sh is not None:
                        head_works_list.append(
                            dist.all_reduce(ws.sW_bf16_pad, op=dist.ReduceOp.AVG, async_op=True)
                        )
            else:
                if g_head_sh is not None:
                    g_head_sh.copy_(ws.gW_fp32_pad[:g_head_sh.shape[0]])
                if sand_head_s_sh is not None:
                    sand_head_s_sh.copy_(ws.sW_bf16_pad[:sand_head_s_sh.shape[0]])

        if args_stats_out is not None:
            a_cur = a_nll.detach()
            c_cur = (a_mask > 0.0).float().sum().detach()
            if is_first or args_stats_out[0] is None:
                args_stats_out[0] = a_cur
                args_stats_out[1] = c_cur
            else:
                args_stats_out[0] = args_stats_out[0] + a_cur
                args_stats_out[1] = args_stats_out[1] + c_cur
        ctx.save_for_backward(gh)
        return loss * inv_w

    @staticmethod
    def backward(ctx, go):
        (gh,) = ctx.saved_tensors
        return (
            gh * go.to(gh.dtype),
            None, None, None, None, None, None, None,
            None, None, None, None, None, None, None,
            None, None, None, None, None, None, None,
        )


def verify_dense_bf16_ce(vocab: int, hidden: int, device: torch.device) -> bool:
    """Strict pre-clock numerical equivalence self-test on GPU against exact FP32 HomoConj + HeadBias + ls_nonargs + GradAccum CE."""
    if get_dense_bf16_ce_kernel(vocab) is None:
        return False
    gen = torch.Generator(device=device).manual_seed(12345)
    N = 1024
    h = torch.randn((N, hidden), generator=gen, device=device, dtype=torch.bfloat16) * 0.5
    W = torch.randn((vocab, hidden), generator=gen, device=device, dtype=torch.bfloat16) * 0.05
    b_raw = torch.randn((vocab,), generator=gen, device=device, dtype=torch.float32) * 0.8
    b_lse0 = b_raw - torch.logsumexp(b_raw.double(), dim=0).float()
    tgt = torch.randint(0, vocab, (N,), generator=gen, device=device, dtype=torch.long)
    conj = torch.randint(0, vocab, (N,), generator=gen, device=device, dtype=torch.long)
    conj[::3] = -1
    conj[1::7] = tgt[1::7]
    w = torch.rand((N,), generator=gen, device=device, dtype=torch.float32)
    w[:128] = 0.0
    a_mask = (torch.rand((N,), generator=gen, device=device, dtype=torch.float32) > 0.7).float()
    a_mask[2::5] = 2.0
    a_mask[:64] = 0.0
    a_mask_bin = (a_mask > 0.0).float()
    w_mean = w.sum()
    ws = DenseBF16CEWorkspace(512, vocab, hidden, device, world=1)

    for beta_conj, beta_conf, z_loss, hbias, ls_na in (
        (0.0, 0.0, 0.0, None, 0.0),
        (0.10, 0.0, 2e-4, b_lse0, 0.0),
        (0.0, 0.15, 0.0, None, 0.22),
        (0.10, 0.15, 2e-4, b_lse0, 0.22),
    ):
        h1 = h.detach().clone().requires_grad_(True)
        stats = [torch.zeros((), device=device), torch.zeros((), device=device)]
        loss1 = FusedDenseBF16CE.apply(
            h1, W, tgt, w, a_mask, w_mean, None, 1.0, ws, None, None, stats,
            conj if beta_conj > 0.0 else None, beta_conj, True, beta_conf, None, z_loss,
            hbias, 0, 1.0, ls_na,
        )
        loss1.backward()

        h2 = h.detach().float().clone().requires_grad_(True)
        W2 = W.detach().float().clone().requires_grad_(True)
        logits2 = h2 @ W2.t()
        if hbias is not None:
            logits2 = logits2 + hbias.to(torch.bfloat16).float().unsqueeze(0)
        lse2 = torch.logsumexp(logits2, dim=-1)
        logp2 = logits2 - lse2[:, None]
        nll_t2 = F.nll_loss(logp2, tgt, reduction="none")
        if beta_conj > 0.0:
            has_c = (conj >= 0) & (conj < vocab) & (conj != tgt)
            nll_c2 = F.nll_loss(logp2, conj.clamp(min=0, max=vocab - 1), reduction="none")
            nll_h2 = torch.where(has_c, (1.0 - beta_conj) * nll_t2 + beta_conj * nll_c2, nll_t2)
        else:
            nll_h2 = nll_t2
        if ls_na > 0.0:
            ls_r2 = torch.where(a_mask_bin > 0.0, 0.0, float(ls_na))
            nll2 = (1.0 - ls_r2) * nll_h2 + ls_r2 * (lse2 - logits2.mean(dim=-1))
        else:
            nll2 = nll_h2
        if beta_conf > 0.0:
            ent2 = -(logp2.exp() * logp2).sum(dim=-1)
            bc_row2 = torch.where(a_mask > 1.5, 0.0, float(beta_conf))
            nll2 = nll2 - bc_row2 * ent2
        if z_loss > 0.0:
            nll2 = nll2 + z_loss * (lse2 * lse2)
        loss2 = (nll2 * w).sum() / w_mean.clamp(min=1.0)
        loss2.backward()

        l_err = abs(float(loss1.item()) - float(loss2.item()))
        a_cnt_ref = max(1.0, float(a_mask_bin.sum().item()))
        a_err = abs(float(stats[0].item()) - float((nll_t2 * a_mask_bin).sum().item())) / a_cnt_ref
        gh_rel = float((h1.grad.float() - h2.grad).norm() / h2.grad.norm().clamp(min=1e-8))
        gw_rel = float((ws.gW_fp32 - W2.grad).norm() / W2.grad.norm().clamp(min=1e-8))
        if not (l_err < 1.5e-2 and a_err < 2.0e-2 and gh_rel < 2.5e-2 and gw_rel < 2.5e-2):
            if int(os.environ.get("RANK", "0")) == 0:
                print(
                    f"[warn] verify_dense_bf16_ce mismatch: l_err={l_err:.4e} a_err={a_err:.4e} "
                    f"gh_rel={gh_rel:.4e} gw_rel={gw_rel:.4e}",
                    flush=True,
                )
            _CE_KERNEL_CACHE[(torch.cuda.current_device(), vocab)] = None
            return False

    # Verify 2-microbatch `accum_mode = 1 -> 3` + `grad_scale = 0.5`
    n2 = N // 2
    ha = h[:n2].detach().clone().requires_grad_(True)
    hb = h[n2:].detach().clone().requires_grad_(True)
    wm_a = w[:n2].sum()
    wm_b = w[n2:].sum()
    st_acc = [None, None]
    la = FusedDenseBF16CE.apply(
        ha, W, tgt[:n2], w[:n2], a_mask[:n2], wm_a, None, 1.0, ws, None, None, st_acc,
        None, 0.0, True, 0.0, None, 2e-4, b_lse0, 1, 0.5,
    )
    (la * 0.5).backward()
    lb = FusedDenseBF16CE.apply(
        hb, W, tgt[n2:], w[n2:], a_mask[n2:], wm_b, None, 1.0, ws, None, None, st_acc,
        None, 0.0, True, 0.0, None, 2e-4, b_lse0, 3, 0.5,
    )
    (lb * 0.5).backward()
    W_ref = W.detach().float().clone().requires_grad_(True)
    ha_r = h[:n2].detach().float().clone().requires_grad_(True)
    hb_r = h[n2:].detach().float().clone().requires_grad_(True)
    b_f = b_lse0.to(torch.bfloat16).float().unsqueeze(0)
    z_a = ha_r @ W_ref.t() + b_f
    z_b = hb_r @ W_ref.t() + b_f
    lse_a = torch.logsumexp(z_a, dim=-1)
    lse_b = torch.logsumexp(z_b, dim=-1)
    la_r = ((F.nll_loss(z_a - lse_a[:, None], tgt[:n2], reduction="none") + 2e-4 * lse_a * lse_a) * w[:n2]).sum() / wm_a.clamp(min=1.0)
    lb_r = ((F.nll_loss(z_b - lse_b[:, None], tgt[n2:], reduction="none") + 2e-4 * lse_b * lse_b) * w[n2:]).sum() / wm_b.clamp(min=1.0)
    (0.5 * (la_r + lb_r)).backward()
    if float((ws.gW_fp32 - W_ref.grad).norm() / W_ref.grad.norm().clamp(min=1e-8)) >= 2.5e-2:
        _CE_KERNEL_CACHE[(torch.cuda.current_device(), vocab)] = None
        return False
    return True
