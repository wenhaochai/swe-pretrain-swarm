"""Hopper SM90 396-CTA 100%-SMEM Pure-BF16 Online-Softmax CE with Fused `B-TokenSelfRHO` + `B-ConfPen`.

Group B Data-Efficiency Kernel Upgrades (0 extra SMEM barriers, 0 extra `__expf` calls in Pass 1, 396 resident CTAs):
  1. Preserves 396 resident CTAs (`__launch_bounds__(256, 3)` at `V <= 32,768` / 64 KiB dynamic SMEM + 96 B warp SMEM),
     128-bit `U4BF16` loads/stores, branchless 8-wide Vector-Max online softmax, SMEM broadcast target read, and
     direct FP32 TensorCore epilogue -> async FP32 `reduce_scatter_tensor` overlapped with GAU trunk backward.
  2. `B-ConfPen` (Pereyra et al., ICLR 2017): Tracks `q = sum_v (z_v - m) exp(z_v - m)` alongside `(m, d)` in Pass 1
     using the shift identity `q <- (q + (m - m_new) * d) * exp(m - m_new) + sum_j delta_j * exp(delta_j)` (ZERO extra
     `__expf` calls!), yielding exact Shannon entropy `H(p) = log(block_d) - block_q / block_d` and exact analytical
     reverse-KL confidence-penalty gradient `+scale_eff * p_c * cp_i * ((z_c - lse) + H(p))` on non-copy categories.
  3. `B-TokenSelfRHO` (Mindermann et al., ICML 2022): Broadcast-reads `z_t = smem[tgt_i]` across all 256 threads right
     after the existing `__syncthreads()` (0 extra barriers). On Pass 1 (`prev_q8 == 255`), emits quantized 8-bit NLL
     `round(nll_t * 20.0)` (`0.05`-nat resolution) for async host `/dev/shm` writeback; on Pass 2+ (`prev_q8 < 255`),
     applies stop-gradient excess-loss & aleatoric-noise gating while leaving `cat == 7` (`args_copy`) untouched (`1.0`).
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
    const unsigned char* __restrict__ prev_q8,
    const unsigned char* __restrict__ row_cats,
    const float* __restrict__ cp_mask,
    const float* __restrict__ inv_n_ptr,
    const float* __restrict__ beta_conj_ptr,
    const float* __restrict__ beta_cp_ptr,
    const float* __restrict__ selfrho_ptr,
    const float* __restrict__ z_loss_ptr,
    float* __restrict__ w_losses,
    float* __restrict__ ta_losses,
    unsigned char* __restrict__ new_q8_out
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
            new_q8_out[row] = (unsigned char)255;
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

    extern __shared__ __nv_bfloat16 smem[];

    // Pass 1: 128-bit HBM -> SMEM + branchless 8-wide online softmax + zero-extra-expf entropy moment `q`
    float m = -1e30f;
    float d = 0.0f;
    float q = 0.0f;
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
            float shift = (d == 0.0f) ? 0.0f : __expf(m - m_new);
            float q_prev_acc = (d == 0.0f) ? 0.0f : ((q + (m - m_new) * d) * shift);
            float d_prev_acc = d * shift;

            float x0 = f0.x - m_new, y0 = f0.y - m_new;
            float x1 = f1.x - m_new, y1 = f1.y - m_new;
            float x2 = f2.x - m_new, y2 = f2.y - m_new;
            float x3 = f3.x - m_new, y3 = f3.y - m_new;

            float ex0 = __expf(x0), ey0 = __expf(y0);
            float ex1 = __expf(x1), ey1 = __expf(y1);
            float ex2 = __expf(x2), ey2 = __expf(y2);
            float ex3 = __expf(x3), ey3 = __expf(y3);

            d = d_prev_acc + ((ex0 + ey0) + (ex1 + ey1)) + ((ex2 + ey2) + (ex3 + ey3));
            q = q_prev_acc + ((x0 * ex0 + y0 * ey0) + (x1 * ex1 + y1 * ey1))
                           + ((x2 * ex2 + y2 * ey2) + (x3 * ex3 + y3 * ey3));
            m = m_new;
        }
    }

    constexpr int NUM_WARPS = BLOCK_SIZE / 32;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    __shared__ float warp_m[NUM_WARPS];
    __shared__ float warp_d[NUM_WARPS];
    __shared__ float warp_q[NUM_WARPS];

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float m_o = __shfl_down_sync(0xFFFFFFFF, m, offset);
        float d_o = __shfl_down_sync(0xFFFFFFFF, d, offset);
        float q_o = __shfl_down_sync(0xFFFFFFFF, q, offset);
        float m_new = fmaxf(m, m_o);
        float sh0 = (d == 0.0f) ? 0.0f : __expf(m - m_new);
        float sh1 = (d_o == 0.0f) ? 0.0f : __expf(m_o - m_new);
        float q0 = (d == 0.0f) ? 0.0f : ((q + (m - m_new) * d) * sh0);
        float q1 = (d_o == 0.0f) ? 0.0f : ((q_o + (m_o - m_new) * d_o) * sh1);
        d = d * sh0 + d_o * sh1;
        q = q0 + q1;
        m = m_new;
    }
    if (lane_id == 0) {
        warp_m[warp_id] = m;
        warp_d[warp_id] = d;
        warp_q[warp_id] = q;
    }
    __syncthreads();

    float block_m = warp_m[0];
    #pragma unroll
    for (int w = 1; w < NUM_WARPS; w++) {
        block_m = fmaxf(block_m, warp_m[w]);
    }
    float block_d = 0.0f;
    float block_q = 0.0f;
    #pragma unroll
    for (int w = 0; w < NUM_WARPS; w++) {
        float dw = warp_d[w];
        if (dw > 0.0f) {
            float mw = warp_m[w];
            float sh = __expf(mw - block_m);
            block_d += dw * sh;
            block_q += (warp_q[w] + (mw - block_m) * dw) * sh;
        }
    }
    const float log_bd = __logf(block_d);
    const float lse = block_m + log_bd;
    const float H_p = fmaxf(0.0f, log_bd - block_q / block_d);

    // SMEM broadcast read of z_t across all 256 threads (0 extra barriers!)
    const float z_t = (tgt_i < SMEM_ELEMS) ? __bfloat162float(smem[tgt_i]) : __bfloat162float(row_ptr[tgt_i]);
    const float nll_t_raw = lse - z_t;
    const float nll_t_pos = fmaxf(0.0f, nll_t_raw);

    // Pillar 2: Fused B-TokenSelfRHO stop-gradient gate
    float m_rho = 1.0f;
    unsigned char q_emit = (unsigned char)255;
    if (*selfrho_ptr > 0.5f && w_i > 0.0f) {
        const unsigned char qp = prev_q8[row];
        const unsigned char cat_i = row_cats[row];
        if (qp == (unsigned char)255) {
            int qi = __float2int_rn(fminf(254.0f, nll_t_pos * 20.0f));
            q_emit = (unsigned char)qi;
        } else if (cat_i != (unsigned char)7) {
            float l_pass1 = 0.05f * (float)qp;
            float ref_cap = fminf(l_pass1, 4.2f);
            float delta = nll_t_pos - 0.55f * ref_cap;
            float sig = 1.0f / (1.0f + __expf(-delta / 0.45f));
            float m_min = (cat_i == (unsigned char)6) ? 0.30f : 0.12f;
            float g_exc = m_min + (1.0f - m_min) * sig;
            float g_ale = (cat_i == (unsigned char)6) ? 1.0f : __expf(-0.35f * fmaxf(0.0f, l_pass1 - 4.2f));
            m_rho = g_exc * g_ale;
        }
    }

    const float w_eff = w_i * m_rho;
    const float cp_i = (*beta_cp_ptr) * cp_mask[row];
    const float z_loss_c = *z_loss_ptr;

    if (threadIdx.x == 0) {
        float nll_eff = nll_t_raw;
        if (has_conj) {
            float z_c = (conj_i < SMEM_ELEMS) ? __bfloat162float(smem[conj_i]) : __bfloat162float(row_ptr[conj_i]);
            nll_eff = (1.0f - b_eff) * nll_t_raw + b_eff * (lse - z_c);
        }
        w_losses[row] = w_eff * (nll_eff - cp_i * H_p + z_loss_c * lse * lse);
        ta_losses[row] = ta_i * nll_t_raw;
        new_q8_out[row] = q_emit;
    }

    const float scale = w_eff * (*inv_n_ptr);
    const float base_mult = 1.0f + 2.0f * z_loss_c * lse;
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
                float lp0 = f2.x - lse;
                float lp1 = f2.y - lse;
                float p0 = __expf(lp0);
                float p1 = __expf(lp1);
                float g0 = scale * p0 * (base_mult + cp_i * (lp0 + H_p))
                         - ((c0 == tgt_i) ? tgt_sub : 0.0f)
                         - ((c0 == conj_i) ? conj_sub : 0.0f);
                float g1 = scale * p1 * (base_mult + cp_i * (lp1 + H_p))
                         - (((c0 + 1) == tgt_i) ? tgt_sub : 0.0f)
                         - (((c0 + 1) == conj_i) ? conj_sub : 0.0f);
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
    """Compiles and caches the SM90 396-CTA in-place BF16 SelfRHO + ConfPen + HomoConj CE kernel."""
    if not torch.cuda.is_available():
        return None
    major, _ = torch.cuda.get_device_capability()
    if major < 8 or vocab_size % CE_VEC_WIDTH != 0:
        return None
    dev_idx = torch.cuda.current_device()
    key = (dev_idx, vocab_size, "groupb_v2")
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


def compute_selfrho_gate_torch(
    nll_t: torch.Tensor,
    w: torch.Tensor,
    prev_q8: torch.Tensor,
    row_cats: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact PyTorch reference for `B-TokenSelfRHO` matching the SM90 kernel."""
    nll_pos = nll_t.clamp(min=0.0)
    active = w > 0.0
    is_pass1 = active & (prev_q8 == 255)
    q_int = torch.round(nll_pos.clamp(max=12.7) * 20.0).clamp(min=0.0, max=254.0).to(torch.uint8)
    q_emit = torch.where(is_pass1, q_int, torch.full_like(prev_q8, 255))

    is_revisit = active & (prev_q8 < 255) & (row_cats != 7)
    l_pass1 = prev_q8.to(torch.float32) * 0.05
    ref_cap = l_pass1.clamp(max=4.2)
    delta = nll_pos - 0.55 * ref_cap
    sig = torch.sigmoid(delta / 0.45)
    m_min = torch.where(row_cats == 6, 0.30, 0.12)
    g_exc = m_min + (1.0 - m_min) * sig
    g_ale = torch.where(
        row_cats == 6,
        torch.ones_like(l_pass1),
        torch.exp(-0.35 * (l_pass1 - 4.2).clamp(min=0.0)),
    )
    m_rho = torch.where(is_revisit, g_exc * g_ale, torch.ones_like(nll_pos))
    return m_rho, q_emit


class DenseBF16CEWorkspace:
    """Preallocated zero-alloc HBM workspace for streaming Pure-BF16 SMEM SelfRHO+ConfPen+HomoConj CE."""

    def __init__(
        self, chunk: int, vocab: int, hidden: int, device: torch.device,
        world: int = 1, alloc_wgrad: bool = True,
        surf_rows: torch.Tensor = None, surf_variant: int = 0,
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
        self.beta_cp_buf = torch.zeros((), dtype=torch.float32, device=device)
        self.selfrho_buf = torch.zeros((), dtype=torch.float32, device=device)
        self.z_loss_buf = torch.zeros((), dtype=torch.float32, device=device)
        self.dummy_conj = torch.full((chunk,), -1, dtype=torch.long, device=device)
        self.dummy_q8 = torch.full((chunk,), 255, dtype=torch.uint8, device=device)
        self.dummy_cats = torch.zeros((chunk,), dtype=torch.uint8, device=device)
        self.dummy_cp_mask = torch.zeros((chunk,), dtype=torch.float32, device=device)
        self.dummy_new_q8 = torch.empty((chunk,), dtype=torch.uint8, device=device)
        if alloc_wgrad:
            self.gW_fp32_pad = torch.zeros((self.vocab_pad, hidden), dtype=torch.float32, device=device)
            self.gW_fp32 = self.gW_fp32_pad[:self.vocab]
            if surf_rows is not None:
                import lexical as LEX
                self.surf_rows = surf_rows[:self.vocab].to(device=device, dtype=torch.long).contiguous()
                self.surf_variant = int(surf_variant)
                cuts = LEX._cuts(hidden, self.surf_variant)
                max_w = max(hi - lo for lo, hi in zip(cuts[1:-1], cuts[2:]))
                self.surf_tmp = torch.empty((self.vocab, max_w), dtype=torch.float32, device=device)
            else:
                self.surf_rows = None
                self.surf_variant = 0
                self.surf_tmp = None
        else:
            self.gW_fp32_pad = None
            self.gW_fp32 = None
            self.surf_rows = None
            self.surf_variant = 0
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
    """Streaming In-Place Pure-BF16 396-CTA 100%-SMEM Online-Softmax SelfRHO + ConfPen + HomoConj CE."""

    @staticmethod
    def forward(
        ctx, h, W_bf16, tgt, w, a_mask, w_mean, w_work, min_denom: float,
        ws: DenseBF16CEWorkspace, g_head_sh, head_works_list, args_stats_out,
        conj_tgt=None, beta_conj: float = 0.0, compute_wgrad: bool = True,
        prev_q8=None, row_cats=None, cp_mask=None, beta_cp: float = 0.0,
        selfrho_on: bool = False, new_q8_out=None, z_loss: float = 0.0,
    ):
        V, D = W_bf16.shape
        N = h.shape[0]
        kern_info = get_dense_bf16_ce_kernel(V) if (h.is_cuda and h.dtype == torch.bfloat16) else None

        if w_work is not None:
            w_work.wait()
        inv_w = 1.0 / w_mean.clamp(min=min_denom)
        ws.inv_n_buf.copy_(inv_w)
        b_conj_val = float(beta_conj) if (conj_tgt is not None and float(beta_conj) > 0.0) else 0.0
        b_cp_val = float(beta_cp) if (cp_mask is not None and float(beta_cp) > 0.0) else 0.0
        z_loss_val = max(0.0, float(z_loss))
        rho_active = bool(selfrho_on) and (prev_q8 is not None) and (row_cats is not None)
        ws.beta_conj_buf.fill_(b_conj_val)
        ws.beta_cp_buf.fill_(b_cp_val)
        ws.selfrho_buf.fill_(1.0 if rho_active else 0.0)
        ws.z_loss_buf.fill_(z_loss_val)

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
            pq_c = prev_q8[i:i + m] if rho_active else ws.dummy_q8[:m]
            rc_c = row_cats[i:i + m] if rho_active else ws.dummy_cats[:m]
            cpm_c = cp_mask[i:i + m] if (b_cp_val > 0.0 and cp_mask is not None) else ws.dummy_cp_mask[:m]
            nq_c = new_q8_out[i:i + m] if (new_q8_out is not None) else ws.dummy_new_q8[:m]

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
                        pq_c,
                        rc_c,
                        cpm_c,
                        ws.inv_n_buf,
                        ws.beta_conj_buf,
                        ws.beta_cp_buf,
                        ws.selfrho_buf,
                        ws.z_loss_buf,
                        wl_c,
                        tl_c,
                        nq_c,
                    ),
                    shared_mem=smem_elems * 2,
                )
                loss = loss + wl_c.sum()
                a_nll = a_nll + tl_c.sum()
            else:
                tc = tgt[i:i + m]
                wc = w[i:i + m]
                ac = a_mask[i:i + m]
                valid_t = (tc >= 0) & (tc < V)
                tc_safe = tc.clamp(min=0, max=V - 1)
                lf = buf_c.float()
                lse = torch.logsumexp(lf, dim=-1)
                logp = lf - lse[:, None]
                p_f = logp.exp()
                nll_t = torch.where(valid_t, F.nll_loss(logp, tc_safe, reduction="none"), torch.zeros_like(wc))

                if rho_active:
                    m_rho, q_em = compute_selfrho_gate_torch(nll_t, wc * valid_t.float(), pq_c, rc_c)
                    if new_q8_out is not None:
                        nq_c.copy_(q_em)
                else:
                    m_rho = torch.ones_like(wc)
                    if new_q8_out is not None:
                        nq_c.fill_(255)

                w_eff = torch.where(valid_t, wc * m_rho, torch.zeros_like(wc))
                if b_conj_val > 0.0:
                    has_c = valid_t & (ct_c >= 0) & (ct_c < V) & (ct_c != tc_safe)
                    ct_safe = ct_c.clamp(min=0, max=V - 1)
                    nll_c = F.nll_loss(logp, ct_safe, reduction="none")
                    nll_eff = torch.where(has_c, (1.0 - b_conj_val) * nll_t + b_conj_val * nll_c, nll_t)
                else:
                    has_c = None
                    ct_safe = None
                    nll_eff = nll_t

                base_mult = (1.0 + 2.0 * z_loss_val * lse)[:, None] if z_loss_val > 0.0 else 1.0
                if b_cp_val > 0.0:
                    cp_i = b_cp_val * cpm_c
                    H_p = (-(p_f * logp).sum(dim=-1)).clamp(min=0.0)
                    g_f = p_f * (base_mult + cp_i[:, None] * (logp + H_p[:, None]))
                    row_obj = nll_eff - cp_i * H_p
                else:
                    g_f = p_f * base_mult if z_loss_val > 0.0 else p_f.clone()
                    row_obj = nll_eff
                if z_loss_val > 0.0:
                    row_obj = row_obj + z_loss_val * lse.square()

                if b_conj_val > 0.0:
                    tgt_sub = torch.where(has_c, -(1.0 - b_conj_val), -1.0).unsqueeze(1)
                    conj_sub = torch.where(has_c, -b_conj_val, 0.0).unsqueeze(1)
                    g_f.scatter_add_(1, tc_safe[:, None], tgt_sub)
                    g_f.scatter_add_(1, ct_safe[:, None], conj_sub)
                else:
                    g_f.scatter_add_(1, tc_safe[:, None], torch.full((m, 1), -1.0, device=lf.device, dtype=torch.float32))

                loss = loss + (row_obj * w_eff).sum()
                a_nll = a_nll + (nll_t * ac * valid_t.float()).sum()
                g_f.mul_((w_eff * inv_w)[:, None])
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
                import lexical as LEX
                LEX.scatter_surface_grad_(ws.gW_fp32, ws.surf_rows, ws.surf_tmp, variant=ws.surf_variant)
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
            None, None, None, None, None, None, None,
        )


def verify_dense_bf16_ce(vocab: int, hidden: int, device: torch.device) -> bool:
    """Strict pre-clock GPU numerical equivalence self-test for HomoConj + B-TokenSelfRHO + B-ConfPen."""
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
    prev_q8 = torch.randint(40, 256, (N,), generator=gen, device=device, dtype=torch.uint8)
    prev_q8[::4] = 255
    row_cats = torch.randint(0, 9, (N,), generator=gen, device=device, dtype=torch.uint8)
    cp_mask = ((row_cats != 7) & (row_cats != 9)).float()
    new_q8_gpu = torch.empty((N,), dtype=torch.uint8, device=device)

    w_mean = w.sum()
    ws = DenseBF16CEWorkspace(512, vocab, hidden, device, world=1)

    for beta_conj, beta_cp, selfrho_on, z_loss in ((0.0, 0.0, False, 0.0), (0.10, 0.03, True, 2e-4)):
        h1 = h.detach().clone().requires_grad_(True)
        stats = [torch.zeros((), device=device), torch.zeros((), device=device)]
        loss1 = FusedDenseBF16CE.apply(
            h1, W, tgt, w, a_mask, w_mean, None, 1.0, ws, None, None, stats,
            conj if beta_conj > 0.0 else None, beta_conj, True,
            prev_q8 if selfrho_on else None,
            row_cats if selfrho_on else None,
            cp_mask if beta_cp > 0.0 else None,
            beta_cp,
            selfrho_on,
            new_q8_gpu if selfrho_on else None,
            z_loss,
        )
        loss1.backward()

        h2 = h.detach().float().clone().requires_grad_(True)
        W2 = W.detach().float().clone().requires_grad_(True)
        logits2 = h2 @ W2.t()
        lse2 = torch.logsumexp(logits2, dim=-1)
        logp2 = logits2 - lse2[:, None]
        p2 = logp2.exp()
        nll_t2 = F.nll_loss(logp2, tgt, reduction="none")
        if selfrho_on:
            with torch.no_grad():
                m_rho, q_ref = compute_selfrho_gate_torch(nll_t2, w, prev_q8, row_cats)
            w_eff2 = w * m_rho
        else:
            w_eff2 = w
            q_ref = None

        if beta_conj > 0.0:
            has_c = (conj >= 0) & (conj < vocab) & (conj != tgt)
            nll_c2 = F.nll_loss(logp2, conj.clamp(min=0, max=vocab - 1), reduction="none")
            nll2 = torch.where(has_c, (1.0 - beta_conj) * nll_t2 + beta_conj * nll_c2, nll_t2)
        else:
            nll2 = nll_t2

        if beta_cp > 0.0:
            H2 = -(p2 * logp2).sum(dim=-1)
            obj2 = nll2 - (beta_cp * cp_mask) * H2
        else:
            obj2 = nll2
        if z_loss > 0.0:
            obj2 = obj2 + z_loss * lse2.square()

        loss2 = (obj2 * w_eff2).sum() / w_mean.clamp(min=1.0)
        loss2.backward()

        l_err = abs(float(loss1.item()) - float(loss2.item()))
        a_err = abs(float(stats[0].item()) - float((nll_t2 * a_mask).sum().item()))
        gh_rel = float((h1.grad.float() - h2.grad).norm() / h2.grad.norm().clamp(min=1e-8))
        gw_rel = float((ws.gW_fp32 - W2.grad).norm() / W2.grad.norm().clamp(min=1e-8))
        q_ok = True
        if selfrho_on and q_ref is not None:
            q_diff = (new_q8_gpu.int() - q_ref.int()).abs()
            q_ok = bool((q_diff <= 1).all().item())
        if not (l_err < 2e-2 and a_err < 2e-1 and gh_rel < 2.5e-2 and gw_rel < 2.5e-2 and q_ok):
            return False
    return True
