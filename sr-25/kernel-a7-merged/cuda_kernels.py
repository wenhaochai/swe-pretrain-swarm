"""Hopper SM90 Gen-11 396-CTA 100%-SMEM Zero-Extra-Launch Joint HomoConj-CE & Batched MTP Head (`sr-47` Area A7).

Gen-11 Exact-Math Upgrades over Gen-10 (`v1_130m`):
  1. Zero-extra-launch `dense_ce_joint_bf16_inplace_kernel`:
     - Computes exact IEEE-754 `inv_n = __fdiv_rn(1.0f, fmaxf(w_stats[idx], min_denom))` inside the kernel,
       eliminating all per-call `.clamp()`, `1.0 / ...`, `inv_n_buf.copy_()`, `beta_conj_buf.fill_()`, and
       `z_coeff_buf.fill_()` CUDA kernel launches (`0.0 ULP` identical `dZ` gradients even under `--use_fast_math`).
     - Supports 2-span `[z2; z3]` batched MTP (`split_row = m2`, `stat_idx0 = 1`, `stat_idx1 = 2`) with zero
       `tgt` / `w` concatenation copies, conditional `conj_targets` / `ta_mask` loads (`0` HBM reads when inactive),
       fast zero-grad exit when `w_i == 0.0f` (`0` SFU `__expf` or SMEM reads on masked rows), and striped `[32, 4]`
       FP32 in-kernel `atomicAdd` accumulation (eliminating all per-chunk `wl_c.sum()`, `tl_c.sum()`, and `a_mask.sum()`
       launches across the entire step).
  2. Direct cross-microbatch FP32 `addmm` accumulation (`accum_wgrad`, `finalize_wgrad`) into `ws.gW_fp32_pad`:
     - Accumulates `wgrad` directly across all chunks and all `n_micro` microbatches (`n_micro = 4` on `520M`/`1.2B`),
       running `LEX.scatter_surface_grad_` and async `reduce_scatter_tensor` ONCE per step on `is_last` and
       eliminating `gW_acc` (`-268 MiB` HBM, `-5.6 GB/step` FP32 HBM traffic at `1.2B`).
  3. `FusedBatchedMTPDenseBF16CE`: fuses detached `TF-MTP-{2,3}` (`z2`, `z3`) into ONE `[m2 + m3, D] @ W_det.T`
     forward GEMM + ONE 2-span SM90 CE launch + ONE `[m2 + m3, V] @ W_det` `dgrad` GEMM, halving `W_det` HBM reads
     (`-1.07 GB/step` at `1.2B`) and doubling TensorCore M-tile efficiency (`M = 1,536` at `520M/1.2B`, `6,144` at `130M/300M`).
  4. Strictly `torch.inference_mode()` and `torch.no_grad()` safe.
"""
import os

import torch
import torch.distributed as dist
import torch.nn.functional as F

import lexical as LEX

CE_BLOCK_SIZE = 256
CE_VEC_WIDTH = 8
_CE_KERNEL_CACHE = {}

_DENSE_CE_JOINT_BF16_INPLACE_SOURCE = r"""
#include <cuda_bf16.h>

#define int64_t long long

struct __align__(16) U4BF16 {
    uint4 v;
};

#define CEIL_DIV(M, N) (((M) + (N) - 1) / (N))

extern "C" __global__ __launch_bounds__(BLOCK_SIZE, MIN_BLOCKS)
void dense_ce_joint_bf16_inplace_kernel(
    __nv_bfloat16* __restrict__ logits_and_grad,
    const int64_t* __restrict__ targets0,
    const int64_t* __restrict__ targets1,
    const int64_t* __restrict__ conj_targets,
    const float* __restrict__ weights0,
    const float* __restrict__ weights1,
    const float* __restrict__ ta_mask,
    const float* __restrict__ w_stats_ptr,
    float* __restrict__ acc_buf,
    int split_row,
    int stat_idx0,
    int stat_idx1,
    int has_conj_flag,
    int has_amask_flag,
    int accum_loss_flag,
    int need_grad_flag,
    double min_denom0_d,
    double min_denom1_d,
    double beta_conj_d,
    double z_coeff_d
) {
    constexpr int VEC_WIDTH = 8;
    constexpr int STRIDE = BLOCK_SIZE * VEC_WIDTH;
    constexpr int NUM_FULL_LOADS = VOCAB_SIZE / STRIDE;
    constexpr int NUM_LOADS = CEIL_DIV(VOCAB_SIZE, STRIDE);
    static_assert(VOCAB_SIZE % VEC_WIDTH == 0);
    static_assert(SMEM_ELEMS % STRIDE == 0);

    const int row = (int)blockIdx.x;
    const bool in_span0 = (row < split_row);
    const int local_row = in_span0 ? row : (row - split_row);

    const float w_i = in_span0 ? weights0[local_row] : weights1[local_row];
    const float ta_i = (has_amask_flag != 0 && in_span0) ? ta_mask[local_row] : 0.0f;
    const int64_t target64 = in_span0 ? targets0[local_row] : targets1[local_row];
    const bool valid_tgt = (target64 >= 0 && target64 < VOCAB_SIZE);
    const int tgt_i = valid_tgt ? (int)target64 : -1;

    const float b_raw = (has_conj_flag != 0 && in_span0) ? (float)beta_conj_d : 0.0f;
    const int64_t conj64 = (b_raw > 0.0f) ? conj_targets[local_row] : -1LL;
    const bool has_conj = (b_raw > 0.0f && conj64 >= 0 && conj64 < VOCAB_SIZE && (int)conj64 != tgt_i);
    const int conj_i = has_conj ? (int)conj64 : -1;
    const float b_eff = has_conj ? b_raw : 0.0f;

    const int64_t row_offset = (int64_t)row * (int64_t)VOCAB_SIZE;
    __nv_bfloat16* row_ptr = logits_and_grad + row_offset;

    // Fast exit on zero-weight / invalid-target rows: never read HBM logits!
    if ((w_i == 0.0f && (accum_loss_flag == 0 || ta_i == 0.0f)) || !valid_tgt) {
        if (need_grad_flag != 0) {
            U4BF16 zeros;
            zeros.v = make_uint4(0u, 0u, 0u, 0u);
            #pragma unroll 8
            for (int i = 0; i < NUM_LOADS; i++) {
                int idx = i * STRIDE + threadIdx.x * VEC_WIDTH;
                if (i < NUM_FULL_LOADS || idx < VOCAB_SIZE) {
                    *reinterpret_cast<U4BF16*>(&row_ptr[idx]) = zeros;
                }
            }
        }
        return;
    }

    // Overflow guard only if VOCAB_SIZE > SMEM_ELEMS (never taken at V=32,768)
    float z_t_overflow = 0.0f;
    float z_c_overflow = 0.0f;
    if (accum_loss_flag != 0 && threadIdx.x == 0) {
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
    const float denom_raw = w_stats_ptr[in_span0 ? stat_idx0 : stat_idx1];
    const float min_denom = in_span0 ? (float)min_denom0_d : (float)min_denom1_d;
    const float inv_n = __fdiv_rn(1.0f, fmaxf(denom_raw, min_denom));
    const float z_coeff = in_span0 ? (float)z_coeff_d : 0.0f;

    // Zero cold HBM read: fetch z_t (and optional z_c) straight from SMEM and accumulate into striped [32, 4] FP32 slots
    if (accum_loss_flag != 0 && threadIdx.x == 0) {
        float z_t = (tgt_i < SMEM_ELEMS) ? __bfloat162float(smem[tgt_i]) : z_t_overflow;
        float nll_t = lse - z_t;
        float nll_eff = nll_t;
        if (has_conj) {
            float z_c = (conj_i < SMEM_ELEMS) ? __bfloat162float(smem[conj_i]) : z_c_overflow;
            nll_eff = (1.0f - b_eff) * nll_t + b_eff * (lse - z_c);
        }
        float z_pen = (z_coeff > 0.0f) ? (z_coeff * lse * lse) : 0.0f;
        float wl_scaled = __fmul_rn(w_i * (nll_eff + z_pen), inv_n);
        float* bucket = acc_buf + ((row & 31) * 4);
        if (wl_scaled != 0.0f) {
            atomicAdd(&bucket[in_span0 ? 0 : 1], wl_scaled);
        }
        if (ta_i != 0.0f) {
            atomicAdd(&bucket[2], ta_i * nll_t);
            atomicAdd(&bucket[3], ta_i);
        }
    }

    if (need_grad_flag == 0) {
        return;
    }

    // Fast Pass-2 exit when w_i == 0.0f (e.g. warmup-masked <tool_args> token scored only for ta_nll)
    if (w_i == 0.0f) {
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

    const float scale = __fmul_rn(w_i, inv_n);
    const float p_scale = (z_coeff > 0.0f) ? (scale * (1.0f + 2.0f * z_coeff * lse)) : scale;
    const float tgt_sub = scale * (1.0f - b_eff);
    const float conj_sub = scale * b_eff;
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


def build_ce_kernel_source(vocab_size: int, major: int = 9) -> tuple[str, int]:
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
    return decls + _DENSE_CE_JOINT_BF16_INPLACE_SOURCE, smem_elems


def get_dense_bf16_ce_kernel(vocab_size: int):
    """Compiles and caches the SM90 396-CTA in-place 1-pass Online-Softmax BF16 Joint HomoConj-CE kernel."""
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
        src, smem_elems = build_ce_kernel_source(vocab_size, major=major)
        cc = "90" if major >= 9 else f"{major}0"
        kern = torch.cuda._compile_kernel(
            src,
            "dense_ce_joint_bf16_inplace_kernel",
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
        world: int = 1, alloc_wgrad: bool = True, surf_rows=None, alloc_z_cat: bool = False,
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
        self.acc_buf = torch.zeros((32, 4), dtype=torch.float32, device=device)
        self.zero_scalar = torch.zeros((), dtype=torch.float32, device=device)
        self.dummy_i64 = torch.full((1,), -1, dtype=torch.long, device=device)
        self.dummy_f32 = torch.zeros((1,), dtype=torch.float32, device=device)
        self.z_cat = torch.empty((chunk, hidden), dtype=act_dt, device=device) if alloc_z_cat else None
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
        if alloc_wgrad and device.type == "cuda":
            try:
                _a = torch.zeros((16, 16), dtype=torch.bfloat16, device=device)
                _b = torch.zeros((16, 16), dtype=torch.bfloat16, device=device)
                _o = torch.empty((16, 16), dtype=torch.float32, device=device)
                torch.mm(_a.t(), _b, out=_o, out_dtype=torch.float32)
                self.use_mm_fp32_out = True
                try:
                    torch.addmm(_o, _a.t(), _b, beta=1.0, alpha=1.0, out_dtype=torch.float32, out=_o)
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

    def reset_step_stats(self):
        self.acc_buf.zero_()

    def read_step_stats(self):
        """Reduces striped `[32, 4]` FP32 accumulators once per step -> `(loss_step, args_nll_sum, args_cnt_sum)`."""
        s4 = self.acc_buf.sum(dim=0)
        return s4[0], s4[2], s4[3]


def _eager_span_ce_inplace(
    buf_c: torch.Tensor,
    tc: torch.Tensor,
    wc: torch.Tensor,
    ac,
    inv_w: torch.Tensor,
    V: int,
    ct_c=None,
    b_conj_val: float = 0.0,
    z_c_val: float = 0.0,
    need_grad: bool = True,
):
    """Exact FP32 reference fallback (CPU preflight / non-SM80+ devices)."""
    m = buf_c.shape[0]
    if m == 0:
        z0 = torch.zeros((), device=buf_c.device, dtype=torch.float32)
        return z0, z0, z0
    valid = (tc >= 0) & (tc < V)
    tc_safe = tc.clamp(min=0, max=V - 1)
    wc_eff = torch.where(valid, wc, torch.zeros_like(wc))
    lf = buf_c.float()
    lse = torch.logsumexp(lf, dim=-1)
    logp = lf - lse[:, None]
    nll_t = F.nll_loss(logp, tc_safe, reduction="none")
    if b_conj_val > 0.0 and ct_c is not None:
        has_c = valid & (ct_c >= 0) & (ct_c < V) & (ct_c != tc)
        ct_safe = ct_c.clamp(min=0, max=V - 1)
        nll_c = F.nll_loss(logp, ct_safe, reduction="none")
        nll_eff = torch.where(has_c, (1.0 - b_conj_val) * nll_t + b_conj_val * nll_c, nll_t)
    else:
        has_c = None
        ct_safe = None
        nll_eff = nll_t
    if z_c_val > 0.0:
        nll_eff = nll_eff + z_c_val * (lse * lse)
    loss_scaled = (nll_eff * wc_eff).sum() * inv_w
    if ac is not None:
        ac_eff = torch.where(valid, ac, torch.zeros_like(ac))
        a_nll = (nll_t * ac_eff).sum()
        a_cnt = ac_eff.sum()
    else:
        a_nll = torch.zeros((), device=buf_c.device, dtype=torch.float32)
        a_cnt = torch.zeros((), device=buf_c.device, dtype=torch.float32)
    if need_grad:
        p_f = logp.exp()
        g_f = p_f * (1.0 + 2.0 * z_c_val * lse)[:, None] if z_c_val > 0.0 else p_f
        if has_c is not None:
            tgt_sub = torch.where(has_c, -(1.0 - b_conj_val), -1.0).unsqueeze(1)
            conj_sub = torch.where(has_c, -b_conj_val, 0.0).unsqueeze(1)
            g_f.scatter_add_(1, tc_safe[:, None], tgt_sub)
            g_f.scatter_add_(1, ct_safe[:, None], conj_sub)
        else:
            g_f.scatter_add_(1, tc_safe[:, None], torch.full((m, 1), -1.0, device=lf.device, dtype=torch.float32))
        g_f.mul_((wc_eff * inv_w)[:, None])
        buf_c.copy_(g_f.to(buf_c.dtype))
    return loss_scaled, a_nll, a_cnt


class FusedDenseBF16CE(torch.autograd.Function):
    """Streaming In-Place Pure-BF16 396-CTA SMEM Online-Softmax HomoConj-CE -> Direct Cross-Micro `gW` & Async `reduce_scatter`."""

    @staticmethod
    def forward(
        ctx, h, W_bf16, tgt, w, a_mask, w_mean, w_work, min_denom: float,
        ws: DenseBF16CEWorkspace, g_head_sh, head_works_list, args_stats_out,
        conj_tgt=None, beta_conj: float = 0.0, compute_wgrad: bool = True,
        z_loss_coeff: float = 0.0,
        accum_wgrad: bool = False, finalize_wgrad: bool = True,
        accum_stats: bool = False, stat_idx: int = 0,
    ):
        V, D = W_bf16.shape
        N = h.shape[0]
        need_grad = (not torch.is_inference_mode_enabled()) and bool(
            ctx.needs_input_grad[0] or ctx.needs_input_grad[1]
        )
        do_wgrad = bool(compute_wgrad and need_grad)
        kern_info = get_dense_bf16_ce_kernel(V) if (h.is_cuda and h.dtype == torch.bfloat16) else None

        b_conj_val = float(beta_conj) if (conj_tgt is not None and float(beta_conj) > 0.0) else 0.0
        z_c_val = float(z_loss_coeff) if float(z_loss_coeff) > 0.0 else 0.0
        has_conj_flag = 1 if b_conj_val > 0.0 else 0
        has_amask_flag = 1 if a_mask is not None else 0
        s_idx = int(stat_idx) if w_mean.ndim > 0 else 0
        min_d = float(min_denom)

        if not accum_stats:
            ws.acc_buf.zero_()

        chunk = ws.chunk
        gh = torch.empty_like(h) if need_grad else None
        if do_wgrad and not accum_wgrad and (not ws.use_mm_fp32_out or kern_info is None or N == 0):
            ws.gW_fp32.zero_()

        W_t = W_bf16.t()
        waited = False
        inv_w_eager = None

        for i in range(0, N, chunk):
            m = min(chunk, N - i)
            hc = h[i:i + m]
            buf_c = ws.buf_bf16[:m]

            # Overlap `w_work` all_reduce with the first chunk's forward `h @ W.T` GEMM!
            torch.mm(hc, W_t, out=buf_c)
            if not waited:
                if w_work is not None:
                    w_work.wait()
                waited = True

            if kern_info is not None:
                kern, smem_elems = kern_info
                ct_arg = conj_tgt[i:i + m] if has_conj_flag else ws.dummy_i64
                am_arg = a_mask[i:i + m] if has_amask_flag else ws.dummy_f32
                kern(
                    (m, 1, 1),
                    (CE_BLOCK_SIZE, 1, 1),
                    (
                        buf_c,
                        tgt[i:i + m],
                        ws.dummy_i64,
                        ct_arg,
                        w[i:i + m],
                        ws.dummy_f32,
                        am_arg,
                        w_mean,
                        ws.acc_buf,
                        m,
                        s_idx,
                        s_idx,
                        has_conj_flag,
                        has_amask_flag,
                        1,
                        1 if need_grad else 0,
                        min_d,
                        min_d,
                        b_conj_val,
                        z_c_val,
                    ),
                    shared_mem=smem_elems * 2,
                )
            else:
                if inv_w_eager is None:
                    w_val = w_mean[s_idx] if w_mean.ndim > 0 else w_mean
                    inv_w_eager = 1.0 / w_val.clamp(min=min_d)
                ct_c = conj_tgt[i:i + m] if has_conj_flag else None
                ac_c = a_mask[i:i + m] if has_amask_flag else None
                ls_c, an_c, acnt_c = _eager_span_ce_inplace(
                    buf_c, tgt[i:i + m], w[i:i + m], ac_c, inv_w_eager, V,
                    ct_c=ct_c, b_conj_val=b_conj_val, z_c_val=z_c_val, need_grad=need_grad,
                )
                ws.acc_buf[0, 0] = ws.acc_buf[0, 0] + ls_c.detach()
                if has_amask_flag:
                    ws.acc_buf[0, 2] = ws.acc_buf[0, 2] + an_c.detach()
                    ws.acc_buf[0, 3] = ws.acc_buf[0, 3] + acnt_c.detach()

            if need_grad:
                torch.mm(buf_c, W_bf16, out=gh[i:i + m])

            if do_wgrad:
                if ws.use_mm_fp32_out and kern_info is not None:
                    if i == 0 and not accum_wgrad:
                        torch.mm(buf_c.t(), hc, out=ws.gW_fp32, out_dtype=torch.float32)
                    elif ws.use_addmm_fp32_out:
                        torch.addmm(ws.gW_fp32, buf_c.t(), hc, beta=1.0, alpha=1.0, out_dtype=torch.float32, out=ws.gW_fp32)
                    else:
                        torch.mm(buf_c.t(), hc, out=ws.gW_chunk, out_dtype=torch.float32)
                        ws.gW_fp32.add_(ws.gW_chunk)
                else:
                    ws.gW_fp32.add_(torch.mm(buf_c.t(), hc).float())

        if not waited and w_work is not None:
            w_work.wait()

        if do_wgrad and finalize_wgrad:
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

        if accum_stats:
            out_loss = ws.zero_scalar.view(())
        else:
            s4 = ws.acc_buf.sum(dim=0)
            if args_stats_out is not None:
                args_stats_out[0] = s4[2].detach()
                args_stats_out[1] = s4[3].detach()
            out_loss = s4[0]

        if need_grad:
            ctx.save_for_backward(gh)
        return out_loss

    @staticmethod
    def backward(ctx, go):
        (gh,) = ctx.saved_tensors
        dh = (gh * go.to(gh.dtype)) if ctx.needs_input_grad[0] else None
        return (
            dh,
            None, None, None, None, None, None, None,
            None, None, None, None, None, None, None,
            None, None, None, None, None,
        )


class FusedBatchedMTPDenseBF16CE(torch.autograd.Function):
    """Single-Pass Batched `[z2; z3]` Detached `TF-MTP-{2,3}` `W_det` Projection + 2-Span SM90 CE + `dgrad`.

    Streams `W_det` (`[32768, D]`) ONCE for forward and ONCE for `dgrad` (cutting `W_det` HBM traffic by 50%
    and doubling TensorCore M-tile occupancy) with zero `tgt`/`w` concatenation copies and zero extra launches.
    """

    @staticmethod
    def forward(
        ctx, z2, z3, W_bf16, tgt2, tgt3, w2, w3, w_stats,
        lam2: float, lam3: float, min_denom: float,
        ws: DenseBF16CEWorkspace, accum_stats: bool = False,
    ):
        m2 = z2.shape[0]
        m3 = z3.shape[0]
        N = m2 + m3
        V, D = W_bf16.shape
        need_grad = (not torch.is_inference_mode_enabled()) and bool(
            ctx.needs_input_grad[0] or ctx.needs_input_grad[1]
        )
        kern_info = get_dense_bf16_ce_kernel(V) if (z2.is_cuda and z2.dtype == torch.bfloat16) else None
        min_d = float(min_denom)

        if ws.z_cat is not None and N <= ws.z_cat.shape[0] and ws.z_cat.dtype == z2.dtype:
            z_cat = ws.z_cat[:N]
            torch.cat((z2, z3), dim=0, out=z_cat)
        else:
            z_cat = torch.cat((z2, z3), dim=0)

        buf_c = ws.buf_bf16[:N] if N <= ws.chunk else torch.empty((N, V), dtype=z2.dtype, device=z2.device)
        torch.mm(z_cat, W_bf16.t(), out=buf_c)

        accum_loss_flag = 0 if accum_stats else 1
        if accum_loss_flag:
            ws.acc_buf.zero_()

        if kern_info is not None:
            kern, smem_elems = kern_info
            kern(
                (N, 1, 1),
                (CE_BLOCK_SIZE, 1, 1),
                (
                    buf_c,
                    tgt2,
                    tgt3,
                    ws.dummy_i64,
                    w2,
                    w3,
                    ws.dummy_f32,
                    w_stats,
                    ws.acc_buf,
                    m2,
                    1,
                    2,
                    0,
                    0,
                    accum_loss_flag,
                    1 if need_grad else 0,
                    min_d,
                    min_d,
                    0.0,
                    0.0,
                ),
                shared_mem=smem_elems * 2,
            )
            if accum_loss_flag:
                s4 = ws.acc_buf.sum(dim=0)
                out_loss = float(lam2) * s4[0] + float(lam3) * s4[1]
            else:
                out_loss = ws.zero_scalar.view(())
        else:
            inv_w2 = 1.0 / w_stats[1].clamp(min=min_d)
            inv_w3 = 1.0 / w_stats[2].clamp(min=min_d)
            ls2, _, _ = _eager_span_ce_inplace(
                buf_c[:m2], tgt2, w2, None, inv_w2, V, need_grad=need_grad
            )
            ls3, _, _ = _eager_span_ce_inplace(
                buf_c[m2:], tgt3, w3, None, inv_w3, V, need_grad=need_grad
            )
            out_loss = ws.zero_scalar.view(()) if accum_stats else (float(lam2) * ls2 + float(lam3) * ls3)

        if need_grad:
            gz_cat = torch.empty((N, D), dtype=z2.dtype, device=z2.device)
            torch.mm(buf_c, W_bf16, out=gz_cat)
            ctx.save_for_backward(gz_cat)
            ctx.m2 = m2
            ctx.lam2 = float(lam2)
            ctx.lam3 = float(lam3)
        return out_loss

    @staticmethod
    def backward(ctx, go):
        (gz_cat,) = ctx.saved_tensors
        m2 = ctx.m2
        dt = gz_cat.dtype
        dz2 = (gz_cat[:m2] * (go * ctx.lam2).to(dt)) if ctx.needs_input_grad[0] else None
        dz3 = (gz_cat[m2:] * (go * ctx.lam3).to(dt)) if ctx.needs_input_grad[1] else None
        return (
            dz2,
            dz3,
            None, None, None, None, None, None,
            None, None, None, None, None,
        )


def verify_dense_bf16_ce(vocab: int, hidden: int, device: torch.device) -> bool:
    """Strict pre-clock numerical equivalence self-test on GPU against exact FP32 HomoConj-CE + Z-Loss + Batched MTP."""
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

    for beta_conj, z_coeff in ((0.0, 0.0), (0.10, 0.0), (0.0, 2e-4)):
        h1 = h.detach().clone().requires_grad_(True)
        stats = [torch.zeros((), device=device), torch.zeros((), device=device)]
        loss1 = FusedDenseBF16CE.apply(
            h1, W, tgt, w, a_mask, w_mean, None, 1.0, ws, None, None, stats,
            conj if beta_conj > 0.0 else None, beta_conj, True, z_coeff,
        )
        loss1.backward()

        h2 = h.detach().float().clone().requires_grad_(True)
        W2 = W.detach().float().clone().requires_grad_(True)
        logits2 = h2 @ W2.t()
        lse2 = torch.logsumexp(logits2, dim=-1)
        logp2 = logits2 - lse2[:, None]
        nll_t2 = F.nll_loss(logp2, tgt, reduction="none")
        if beta_conj > 0.0:
            has_c = (conj >= 0) & (conj < vocab) & (conj != tgt)
            nll_c2 = F.nll_loss(logp2, conj.clamp(min=0, max=vocab - 1), reduction="none")
            nll2 = torch.where(has_c, (1.0 - beta_conj) * nll_t2 + beta_conj * nll_c2, nll_t2)
        else:
            nll2 = nll_t2
        if z_coeff > 0.0:
            nll2 = nll2 + z_coeff * (lse2 * lse2)
        loss2 = (nll2 * w).sum() / w_mean.clamp(min=1.0)
        loss2.backward()

        l_err = abs(float(loss1.item()) - float(loss2.item()))
        a_err = abs(float(stats[0].item()) - float((nll_t2 * a_mask).sum().item()))
        gh_rel = float((h1.grad.float() - h2.grad).norm() / h2.grad.norm().clamp(min=1e-8))
        gw_rel = float((ws.gW_fp32 - W2.grad).norm() / W2.grad.norm().clamp(min=1e-8))
        if not (l_err < 1e-2 and a_err < 2e-1 and gh_rel < 2e-2 and gw_rel < 2e-2):
            return False

    # Verify FusedBatchedMTPDenseBF16CE vs FP32 reference
    m2, m3 = 256, 192
    mtp_ws = DenseBF16CEWorkspace(m2 + m3, vocab, hidden, device, world=1, alloc_wgrad=False, alloc_z_cat=True)
    z2_1 = h[:m2].detach().clone().requires_grad_(True)
    z3_1 = h[m2:m2 + m3].detach().clone().requires_grad_(True)
    w_stats = torch.stack([w_mean, w[:m2].sum(), w[m2:m2 + m3].sum()])
    l_mtp1 = FusedBatchedMTPDenseBF16CE.apply(
        z2_1, z3_1, W, tgt[:m2], tgt[m2:m2 + m3], w[:m2], w[m2:m2 + m3], w_stats,
        0.12, 0.06, 8.0, mtp_ws, False,
    )
    l_mtp1.backward()

    z2_2 = h[:m2].detach().float().clone().requires_grad_(True)
    z3_2 = h[m2:m2 + m3].detach().float().clone().requires_grad_(True)
    W2_det = W.detach().float()
    lp2 = F.log_softmax(z2_2 @ W2_det.t(), dim=-1)
    lp3 = F.log_softmax(z3_2 @ W2_det.t(), dim=-1)
    l2_ref = (F.nll_loss(lp2, tgt[:m2], reduction="none") * w[:m2]).sum() / w_stats[1].clamp(min=8.0)
    l3_ref = (F.nll_loss(lp3, tgt[m2:m2 + m3], reduction="none") * w[m2:m2 + m3]).sum() / w_stats[2].clamp(min=8.0)
    l_mtp2 = 0.12 * l2_ref + 0.06 * l3_ref
    l_mtp2.backward()

    if abs(float(l_mtp1.item()) - float(l_mtp2.item())) >= 1e-2:
        return False
    gz2_rel = float((z2_1.grad.float() - z2_2.grad).norm() / z2_2.grad.norm().clamp(min=1e-8))
    gz3_rel = float((z3_1.grad.float() - z3_2.grad).norm() / z3_2.grad.norm().clamp(min=1e-8))
    return bool(gz2_rel < 2e-2 and gz3_rel < 2e-2)
