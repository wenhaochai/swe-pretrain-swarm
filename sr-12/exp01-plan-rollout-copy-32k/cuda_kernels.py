"""Hopper SM90 396-CTA 100%-SMEM Branchless Vector-Max Pure-BF16 Online-Softmax CopyMix + HomoConj-CE (`sr-12/exp01`).

Upgrades:
  1. Preserves guaranteed 396 resident CTAs (`__launch_bounds__(256, 3)` at `V <= 32,768` / 64 KiB SMEM),
     NVRTC `--use_fast_math`, `U4BF16` 128-bit vector loads/stores, native SM90 `__bfloat1622float2` /
     `__floats2bfloat162_rn` conversions, branchless 8-wide Vector-Max online softmax (8x SFU ILP), zero-cold-HBM
     SMEM target read, and chunk-0 direct FP32 TensorCore epilogue -> async FP32 `reduce_scatter_tensor`.
  2. Exact Responsibility-Weighted Probability-Space Copy Mixture (`log_1m_alpha`, `log_p_copy_tgt`) fused directly
     inside the 1-pass SMEM CE kernel with ZERO extra `[N, V]` HBM tensors:
       `log p_mix(y) = logaddexp(log(1 - alpha) + z_y - lse, log(alpha * p_copy(y)))`
       `r_base = exp(log(1 - alpha) + z_y - lse - log p_mix(y))`
       `g_v = scale * ((1 - b_eff) * r_base + b_eff) * exp(z_v - lse) - [v==y]*scale*(1 - b_eff)*r_base - [v==c]*scale*b_eff`
     returning exact `d_log_1m_alpha` and `d_log_p_copy_tgt` to PyTorch autograd.
  3. Supports `compute_wgrad=False` and `alloc_wgrad=False` for Detached-Head Sequential `<tool_call>` `MTP-{2,3}`.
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
    const float* __restrict__ inv_n_ptr,
    const float* __restrict__ beta_conj_ptr,
    const float* __restrict__ gamma_base_ptr,
    const float* __restrict__ log_1m_alpha,
    const float* __restrict__ log_p_copy_tgt,
    int use_copy_mix,
    float* __restrict__ w_losses,
    float* __restrict__ ta_losses,
    float* __restrict__ grad_l1ma,
    float* __restrict__ grad_lpct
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
            if (use_copy_mix) {
                grad_l1ma[row] = 0.0f;
                grad_lpct[row] = 0.0f;
            }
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
    __shared__ float s_r_base;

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
    const float scale = w_i * (*inv_n_ptr);

    // Zero cold HBM read: fetch z_t straight from SMEM after __syncthreads()!
    if (threadIdx.x == 0) {
        float z_t = (tgt_i < SMEM_ELEMS) ? __bfloat162float(smem[tgt_i]) : z_t_overflow;
        float r_b = 1.0f;
        float r_c = 0.0f;
        float nll_base = lse - z_t;
        float nll_mix = nll_base;
        float nll_primary = nll_base;
        float g_base = *gamma_base_ptr;
        if (use_copy_mix) {
            float l1ma = log_1m_alpha[row];
            float lpct = log_p_copy_tgt[row];
            float a_term = l1ma + (z_t - lse);
            if (lpct > -1e20f) {
                float mx_ab = fmaxf(a_term, lpct);
                float ea = expf(a_term - mx_ab);
                float eb = expf(lpct - mx_ab);
                float sab = ea + eb;
                nll_mix = -(mx_ab + logf(sab));
                r_b = ea / sab;
                r_c = eb / sab;
            } else {
                nll_mix = -a_term;
                r_b = 1.0f;
                r_c = 0.0f;
            }
            nll_primary = (1.0f - g_base) * nll_mix + g_base * nll_base;
            float w_mix = scale * (1.0f - b_eff) * (1.0f - g_base);
            grad_l1ma[row] = -w_mix * r_b;
            grad_lpct[row] = -w_mix * r_c;
            s_r_base = (1.0f - g_base) * r_b + g_base;
        } else {
            s_r_base = 1.0f;
        }
        float nll_eff = nll_primary;
        if (has_conj) {
            float z_c = (conj_i < SMEM_ELEMS) ? __bfloat162float(smem[conj_i]) : z_c_overflow;
            nll_eff = (1.0f - b_eff) * nll_primary + b_eff * (lse - z_c);
        }
        w_losses[row] = w_i * nll_eff;
        ta_losses[row] = ta_i * nll_mix;
    }
    if (use_copy_mix) {
        __syncthreads();
    }

    const float r_base = use_copy_mix ? s_r_base : 1.0f;
    const float tgt_sub = scale * (1.0f - b_eff) * r_base;
    const float conj_sub = scale * b_eff;
    const float p_scale = tgt_sub + conj_sub;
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
                int c0 = idx + 2 * k;
                float g0 = p_scale * __expf(f2.x - lse) - ((c0 == tgt_i) ? tgt_sub : 0.0f) - ((c0 == conj_i) ? conj_sub : 0.0f);
                float g1 = p_scale * __expf(f2.y - lse) - (((c0 + 1) == tgt_i) ? tgt_sub : 0.0f) - (((c0 + 1) == conj_i) ? conj_sub : 0.0f);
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


def get_dense_bf16_ce_kernel(vocab_size: int):
    """Compiles and caches the SM90 396-CTA in-place 1-pass Online-Softmax BF16 CopyMix + HomoConj-CE kernel."""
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


class DenseBF16CEWorkspace:
    """Preallocated zero-alloc HBM workspace for streaming in-place Pure-BF16 SMEM CopyMix + HomoConj-CE."""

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
        self.inv_n_buf = torch.empty((), dtype=torch.float32, device=device)
        self.beta_conj_buf = torch.zeros((), dtype=torch.float32, device=device)
        self.gamma_base_buf = torch.zeros((), dtype=torch.float32, device=device)
        self.dummy_conj = torch.full((chunk,), -1, dtype=torch.long, device=device)
        self.dummy_f32 = torch.zeros((1,), dtype=torch.float32, device=device)
        if alloc_wgrad:
            self.gW_fp32_pad = torch.zeros((self.vocab_pad, hidden), dtype=torch.float32, device=device)
            self.gW_fp32 = self.gW_fp32_pad[:self.vocab]
        else:
            self.gW_fp32_pad = None
            self.gW_fp32 = None
        self.use_mm_fp32_out = False
        self.use_addmm_fp32_out = False
        if alloc_wgrad and device.type == "cuda":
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
    """Streaming In-Place Pure-BF16 396-CTA 100%-SMEM 1-Pass Online-Softmax CopyMix + HomoConj-CE."""

    @staticmethod
    def forward(
        ctx, h, W_bf16, tgt, w, a_mask, w_mean, w_work, min_denom: float,
        ws: DenseBF16CEWorkspace, g_head_sh, head_works_list, args_stats_out,
        conj_tgt=None, beta_conj: float = 0.0, compute_wgrad: bool = True,
        log_1m_alpha=None, log_p_copy_tgt=None, gamma_base: float = 0.0,
    ):
        V, D = W_bf16.shape
        N = h.shape[0]
        kern_info = get_dense_bf16_ce_kernel(V) if (h.is_cuda and h.dtype == torch.bfloat16) else None

        if w_work is not None:
            w_work.wait()
        inv_w = 1.0 / w_mean.clamp(min=min_denom)
        ws.inv_n_buf.copy_(inv_w)
        b_conj_val = float(beta_conj) if (conj_tgt is not None and float(beta_conj) > 0.0) else 0.0
        ws.beta_conj_buf.fill_(b_conj_val)
        g_base_val = min(1.0, max(0.0, float(gamma_base)))
        ws.gamma_base_buf.fill_(g_base_val)

        use_copy_mix = (log_1m_alpha is not None) and (log_p_copy_tgt is not None)
        if use_copy_mix:
            l1ma_f = log_1m_alpha.contiguous().float()
            lpct_f = log_p_copy_tgt.contiguous().float()
            g_l1ma = torch.empty_like(l1ma_f)
            g_lpct = torch.empty_like(lpct_f)
        else:
            l1ma_f = lpct_f = g_l1ma = g_lpct = None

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
                        ws.gamma_base_buf,
                        l1ma_f[i:i + m] if use_copy_mix else ws.dummy_f32,
                        lpct_f[i:i + m] if use_copy_mix else ws.dummy_f32,
                        1 if use_copy_mix else 0,
                        wl_c,
                        tl_c,
                        g_l1ma[i:i + m] if use_copy_mix else ws.dummy_f32,
                        g_lpct[i:i + m] if use_copy_mix else ws.dummy_f32,
                    ),
                    shared_mem=smem_elems * 2,
                )
                loss = loss + wl_c.sum()
                a_nll = a_nll + tl_c.sum()
            else:
                tc = tgt[i:i + m]
                wc = w[i:i + m]
                ac = a_mask[i:i + m]
                valid_row = ((wc != 0.0) | (ac != 0.0)) & (tc >= 0) & (tc < V)
                tc_safe = tc.clamp(min=0, max=V - 1)
                lf = buf_c.float()
                logp = F.log_softmax(lf, dim=-1)
                logp_t = logp.gather(1, tc_safe[:, None]).squeeze(1)

                if b_conj_val > 0.0:
                    has_c = valid_row & (ct_c >= 0) & (ct_c < V) & (ct_c != tc_safe)
                    ct_safe = ct_c.clamp(min=0, max=V - 1)
                    b_row = torch.where(has_c, b_conj_val, 0.0)
                    nll_c = -logp.gather(1, ct_safe[:, None]).squeeze(1)
                else:
                    has_c = None
                    ct_safe = None
                    b_row = torch.zeros_like(wc)
                    nll_c = torch.zeros_like(wc)

                if use_copy_mix:
                    l1ma_c = l1ma_f[i:i + m]
                    lpct_c = lpct_f[i:i + m]
                    a_term = l1ma_c + logp_t
                    has_hit = lpct_c > -1e20
                    mx_ab = torch.where(has_hit, torch.maximum(a_term, lpct_c), a_term)
                    ea = torch.where(has_hit, torch.exp(a_term - mx_ab), torch.ones_like(a_term))
                    eb = torch.where(has_hit, torch.exp(lpct_c - mx_ab), torch.zeros_like(a_term))
                    sab = ea + eb
                    log_pmix = torch.where(has_hit, mx_ab + torch.log(sab), a_term)
                    nll_mix = torch.where(valid_row, -log_pmix, torch.zeros_like(log_pmix))
                    nll_base_r = torch.where(valid_row, -logp_t, torch.zeros_like(logp_t))
                    nll_primary = (1.0 - g_base_val) * nll_mix + g_base_val * nll_base_r
                    r_b_raw = torch.where(valid_row, ea / sab, torch.zeros_like(ea))
                    r_copy = torch.where(valid_row, eb / sab, torch.zeros_like(eb))
                    r_base = torch.where(
                        valid_row,
                        (1.0 - g_base_val) * r_b_raw + g_base_val,
                        torch.zeros_like(r_b_raw),
                    )
                    w_mix = torch.where(
                        valid_row,
                        wc * inv_w * (1.0 - b_row) * (1.0 - g_base_val),
                        torch.zeros_like(wc),
                    )
                    g_l1ma[i:i + m].copy_(-w_mix * r_b_raw)
                    g_lpct[i:i + m].copy_(-w_mix * r_copy)
                    nll_t = nll_mix
                else:
                    nll_t = torch.where(valid_row, -logp_t, torch.zeros_like(logp_t))
                    nll_primary = nll_t
                    r_base = torch.where(valid_row, torch.ones_like(wc), torch.zeros_like(wc))

                nll_eff = (1.0 - b_row) * nll_primary + b_row * nll_c
                scale_row = torch.where(valid_row, wc * inv_w, torch.zeros_like(wc))
                tgt_sub = scale_row * (1.0 - b_row) * r_base
                conj_sub = scale_row * b_row
                p_scale = tgt_sub + conj_sub

                g_f = logp.exp().mul_(p_scale[:, None])
                g_f.scatter_add_(1, tc_safe[:, None], (-tgt_sub)[:, None])
                if b_conj_val > 0.0:
                    g_f.scatter_add_(1, ct_safe[:, None], (-conj_sub)[:, None])

                loss = loss + (nll_eff * wc).sum()
                a_nll = a_nll + (nll_t * ac).sum()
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
        ctx.use_copy_mix = use_copy_mix
        if use_copy_mix:
            ctx.save_for_backward(gh, g_l1ma, g_lpct)
        else:
            ctx.save_for_backward(gh)
        return loss * inv_w

    @staticmethod
    def backward(ctx, go):
        saved = ctx.saved_tensors
        gh = saved[0]
        go_f = go.float()
        dl1ma = (saved[1] * go_f) if ctx.use_copy_mix else None
        dlpct = (saved[2] * go_f) if ctx.use_copy_mix else None
        return (
            gh * go.to(gh.dtype),
            None, None, None, None, None, None, None,
            None, None, None, None, None, None, None,
            dl1ma, dlpct, None,
        )


def verify_dense_bf16_ce(vocab: int, hidden: int, device: torch.device) -> bool:
    """Strict pre-clock numerical equivalence self-test on GPU against exact FP32 CopyMix + HomoConj-CE."""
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
    alpha_raw = torch.sigmoid(torch.randn((N,), generator=gen, device=device, dtype=torch.float32) - 0.5)
    l1ma_base = torch.log1p(-alpha_raw.clamp(max=0.9999))
    lpct_base = torch.log(alpha_raw.clamp(min=1e-6)) + torch.randn((N,), generator=gen, device=device, dtype=torch.float32) - 1.5
    lpct_base[::2] = -1e30  # half targets not in cand_ids!
    ws = DenseBF16CEWorkspace(512, vocab, hidden, device, world=1)

    for use_mix in (False, True):
        for beta_conj in (0.0, 0.10):
            gb = 0.25 if use_mix else 0.0
            h1 = h.detach().clone().requires_grad_(True)
            l1ma1 = l1ma_base.detach().clone().requires_grad_(True) if use_mix else None
            lpct1 = lpct_base.detach().clone().requires_grad_(True) if use_mix else None
            stats = [torch.zeros((), device=device), torch.zeros((), device=device)]
            loss1 = FusedDenseBF16CE.apply(
                h1, W, tgt, w, a_mask, w_mean, None, 1.0, ws, None, None, stats,
                conj if beta_conj > 0.0 else None, beta_conj, True,
                l1ma1, lpct1, gb,
            )
            loss1.backward()

            h2 = h.detach().float().clone().requires_grad_(True)
            W2 = W.detach().float().clone().requires_grad_(True)
            l1ma2 = l1ma_base.detach().clone().requires_grad_(True) if use_mix else None
            lpct2 = lpct_base.detach().clone().requires_grad_(True) if use_mix else None
            logits2 = h2 @ W2.t()
            logp2 = F.log_softmax(logits2, dim=-1)
            logp_t2 = logp2.gather(1, tgt[:, None]).squeeze(1)
            if use_mix:
                a_term2 = l1ma2 + logp_t2
                hit2 = lpct2 > -1e20
                nll_t2 = -torch.where(hit2, torch.logaddexp(a_term2, lpct2), a_term2)
                nll_prim2 = (1.0 - gb) * nll_t2 + gb * (-logp_t2)
            else:
                nll_t2 = -logp_t2
                nll_prim2 = nll_t2
            if beta_conj > 0.0:
                has_c = (conj >= 0) & (conj < vocab) & (conj != tgt)
                nll_c2 = F.nll_loss(logp2, conj.clamp(min=0, max=vocab - 1), reduction="none")
                nll2 = torch.where(has_c, (1.0 - beta_conj) * nll_prim2 + beta_conj * nll_c2, nll_prim2)
            else:
                nll2 = nll_prim2
            loss2 = (nll2 * w).sum() / w_mean.clamp(min=1.0)
            loss2.backward()

            l_err = abs(float(loss1.item()) - float(loss2.item()))
            a_err = abs(float(stats[0].item()) - float((nll_t2 * a_mask).sum().item()))
            gh_rel = float((h1.grad.float() - h2.grad).norm() / h2.grad.norm().clamp(min=1e-8))
            gw_rel = float((ws.gW_fp32 - W2.grad).norm() / W2.grad.norm().clamp(min=1e-8))
            if not (l_err < 1.5e-2 and a_err < 2.5e-1 and gh_rel < 2.5e-2 and gw_rel < 2.5e-2):
                return False
            if use_mix:
                ga_rel = float((l1ma1.grad - l1ma2.grad).norm() / l1ma2.grad.norm().clamp(min=1e-8))
                gc_rel = float((lpct1.grad - lpct2.grad).norm() / lpct2.grad.norm().clamp(min=1e-8))
                if not (ga_rel < 2e-2 and gc_rel < 2e-2):
                    return False
    return True
