"""Hopper SM90 Gen-11 396-CTA 100%-SMEM Branchless Pure-BF16 Online-Softmax CE + In-Kernel FP32 `head_bias`.

Gen-11 Upgrades over Gen-10 (`exp07_inkling_b60m`):
  1. Preserves Gen-8..10's guaranteed 396 resident CTAs (`__launch_bounds__(256, 3)` at `V <= 32,768` / 64 KiB SMEM),
     NVRTC `--use_fast_math`, `U4BF16` 128-bit vector loads/stores, native SM90 `__bfloat1622float2` /
     `__floats2bfloat162_rn` conversions, branchless 8-wide Vector-Max online softmax (8x SFU ILP), zero-cold-HBM
     SMEM target read, and chunk-0 direct FP32 TensorCore epilogue -> async FP32 `reduce_scatter_tensor` (58.7 MB).
  2. Fuses constant FP32 `head_bias[V]` (`ArgsOnly-LSE0`, Menon et al. ICLR 2021 `arXiv:2007.07314`) directly in
     registers via L2-resident `float4`/`float2` loads (`128 KiB` total in H100's `50 MiB` L2 cache) with ZERO extra
     SMEM (`64 KiB` preserved -> 396 resident CTAs) and ZERO `torch.addmm` 1D broadcast overhead (`torch.mm` pure WGMMA).
  3. Supports `compute_wgrad=False` and `alloc_wgrad=False` so Detached-Head `TF-MTP-{2,3}` shares the exact same
     static `[chunk, V]` BF16 workspace (`0 B` extra HBM, 2 GEMMs per MTP head instead of 4).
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
    const float* __restrict__ z_loss_ptr,
    const float* __restrict__ eps_nonargs_ptr,
    const float* __restrict__ head_bias_ptr,
    const int has_head_bias,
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

    // Pass 1: 128-bit HBM -> SMEM + L2-cached FP32 head_bias + branchless 8-wide vector-max online softmax
    const float eps_na_raw = *eps_nonargs_ptr;
    const float eps_i = (ta_i > 0.0f) ? 0.0f : eps_na_raw;
    float m = -1e30f;
    float d = 0.0f;
    float s_z = 0.0f;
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
            if (has_head_bias) {
                float4 hb0 = *reinterpret_cast<const float4*>(&head_bias_ptr[idx]);
                float4 hb1 = *reinterpret_cast<const float4*>(&head_bias_ptr[idx + 4]);
                f0.x += hb0.x; f0.y += hb0.y;
                f1.x += hb0.z; f1.y += hb0.w;
                f2.x += hb1.x; f2.y += hb1.y;
                f3.x += hb1.z; f3.y += hb1.w;
            }
            if (eps_i > 0.0f) {
                s_z += (f0.x + f0.y) + (f1.x + f1.y) + (f2.x + f2.y) + (f3.x + f3.y);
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
    __shared__ float warp_s[NUM_WARPS];

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float m_o = __shfl_down_sync(0xFFFFFFFF, m, offset);
        float d_o = __shfl_down_sync(0xFFFFFFFF, d, offset);
        float s_o = __shfl_down_sync(0xFFFFFFFF, s_z, offset);
        float m_new = fmaxf(m, m_o);
        float s0 = (d == 0.0f) ? 0.0f : (d * __expf(m - m_new));
        float s1 = (d_o == 0.0f) ? 0.0f : (d_o * __expf(m_o - m_new));
        d = s0 + s1;
        m = m_new;
        s_z += s_o;
    }
    if (lane_id == 0) {
        warp_m[warp_id] = m;
        warp_d[warp_id] = d;
        warp_s[warp_id] = s_z;
    }
    __syncthreads();

    float block_m = warp_m[0];
    #pragma unroll
    for (int w = 1; w < NUM_WARPS; w++) {
        block_m = fmaxf(block_m, warp_m[w]);
    }
    float block_d = 0.0f;
    float block_s = 0.0f;
    #pragma unroll
    for (int w = 0; w < NUM_WARPS; w++) {
        float dw = warp_d[w];
        if (dw > 0.0f) {
            block_d += dw * __expf(warp_m[w] - block_m);
        }
        block_s += warp_s[w];
    }
    const float lse = block_m + __logf(block_d);
    const float z_loss_val = *z_loss_ptr;
    const float inv_vocab = 1.0f / (float)VOCAB_SIZE;

    // Zero cold HBM read: fetch z_t straight from SMEM (+ L2-cached FP32 head_bias) after __syncthreads()!
    if (threadIdx.x == 0) {
        float z_t = ((tgt_i < SMEM_ELEMS) ? __bfloat162float(smem[tgt_i]) : z_t_overflow)
                  + (has_head_bias ? head_bias_ptr[tgt_i] : 0.0f);
        float nll_t = lse - z_t;
        float nll_eff = nll_t;
        if (has_conj) {
            float z_c = ((conj_i < SMEM_ELEMS) ? __bfloat162float(smem[conj_i]) : z_c_overflow)
                      + (has_head_bias ? head_bias_ptr[conj_i] : 0.0f);
            nll_eff = (1.0f - b_eff) * nll_t + b_eff * (lse - z_c);
        }
        if (eps_i > 0.0f) {
            nll_eff = (1.0f - eps_i) * nll_eff + eps_i * (lse - block_s * inv_vocab);
        }
        if (z_loss_val > 0.0f) {
            nll_eff += z_loss_val * lse * lse;
        }
        w_losses[row] = w_i * nll_eff;
        ta_losses[row] = ta_i * nll_t;
    }

    const float scale = w_i * (*inv_n_ptr);
    const float p_scale = scale * (1.0f + 2.0f * z_loss_val * lse);
    const float keep_ls = 1.0f - eps_i;
    const float tgt_sub = scale * keep_ls * (1.0f - b_eff);
    const float conj_sub = scale * keep_ls * b_eff;
    const float uni_sub = scale * eps_i * inv_vocab;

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
                if (has_head_bias) {
                    float2 hb = *reinterpret_cast<const float2*>(&head_bias_ptr[c0]);
                    f2.x += hb.x;
                    f2.y += hb.y;
                }
                float g0 = p_scale * __expf(f2.x - lse) - uni_sub - ((c0 == tgt_i) ? tgt_sub : 0.0f) - ((c0 == conj_i) ? conj_sub : 0.0f);
                float g1 = p_scale * __expf(f2.y - lse) - uni_sub - (((c0 + 1) == tgt_i) ? tgt_sub : 0.0f) - (((c0 + 1) == conj_i) ? conj_sub : 0.0f);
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
    """Compiles and caches the SM90 396-CTA in-place 1-pass Online-Softmax BF16 CE + FP32 head_bias kernel."""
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


def disable_dense_bf16_ce_kernel(vocab_size: int = 0) -> None:
    """Poison cached SM90 BF16 CE kernel so `FusedDenseBF16CE` falls back to exact PyTorch FP32 CE on all ranks."""
    if not torch.cuda.is_available():
        return
    dev_idx = torch.cuda.current_device()
    if vocab_size > 0:
        _CE_KERNEL_CACHE[(dev_idx, int(vocab_size))] = None
    else:
        for k in list(_CE_KERNEL_CACHE.keys()):
            _CE_KERNEL_CACHE[k] = None


def select_verified_dense_ce(vocab: int, hidden: int, device: torch.device, use_ddp: bool = False) -> bool:
    """Run `verify_dense_bf16_ce` and synchronize pass/fail across DDP; disable CUDA CE on all ranks if any rank fails."""
    if device.type != "cuda":
        return False
    ok_local = 1 if verify_dense_bf16_ce(vocab, hidden, device) else 0
    if use_ddp and dist.is_initialized():
        ok_t = torch.tensor([ok_local], device=device, dtype=torch.int32)
        dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
        ok_local = int(ok_t.item())
    if not ok_local:
        disable_dense_bf16_ce_kernel(vocab)
        return False
    return True


class DenseBF16CEWorkspace:
    """Preallocated zero-alloc HBM workspace for streaming in-place Pure-BF16 SMEM CE + Sharded `lm_head`."""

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
        act_dt = torch.bfloat16
        self.buf_bf16 = torch.empty((chunk, vocab), dtype=act_dt, device=device)
        self.w_losses = torch.empty((chunk,), dtype=torch.float32, device=device)
        self.ta_losses = torch.empty((chunk,), dtype=torch.float32, device=device)
        self.inv_n_buf = torch.empty((), dtype=torch.float32, device=device)
        self.beta_conj_buf = torch.zeros((), dtype=torch.float32, device=device)
        self.z_loss_buf = torch.zeros((), dtype=torch.float32, device=device)
        self.eps_nonargs_buf = torch.zeros((), dtype=torch.float32, device=device)
        self.dummy_conj = torch.full((chunk,), -1, dtype=torch.long, device=device)
        self.dummy_head_bias = torch.zeros((8,), dtype=torch.float32, device=device)
        self.hb_grad_fp32 = torch.zeros((vocab,), dtype=torch.float32, device=device)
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
    """Streaming In-Place Pure-BF16 396-CTA 100%-SMEM 1-Pass Online-Softmax CE + FP32 `head_bias` -> Async `reduce_scatter`.

    Overlaps `lm_head` FP32 `reduce_scatter_tensor` (58.7 MB ring traffic vs 117.4 MB `all_reduce`) 100%
    with the entire 24-layer Inkling trunk backward! Also supports `compute_wgrad=False` for detached-head TF-MTP.
    """

    @staticmethod
    def forward(
        ctx, h, W_bf16, tgt, w, a_mask, w_mean, w_work, min_denom: float,
        ws: DenseBF16CEWorkspace, g_head_sh, head_works_list, args_stats_out,
        conj_tgt=None, beta_conj: float = 0.0, compute_wgrad: bool = True, z_loss: float = 0.0,
        head_bias=None, eps_nonargs: float = 0.0, compute_hb_grad: bool = False,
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
        z_loss_val = max(0.0, float(z_loss))
        ws.z_loss_buf.fill_(z_loss_val)
        eps_na_val = max(0.0, min(0.5, float(eps_nonargs)))
        ws.eps_nonargs_buf.fill_(eps_na_val)

        has_hb = int(head_bias is not None and head_bias.numel() == V)
        hb_f = head_bias.float().contiguous() if has_hb else ws.dummy_head_bias
        do_hb_grad = bool(compute_hb_grad and has_hb)
        if do_hb_grad:
            ws.hb_grad_fp32.zero_()

        chunk = ws.chunk
        use_fast_wgrad = ws.use_mm_fp32_out and (kern_info is not None) and (N >= 2) and (N % chunk != 1)
        gh = torch.empty_like(h)
        if compute_wgrad and not use_fast_wgrad:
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
            wc = w[i:i + m]
            ac = a_mask[i:i + m]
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
                        wc,
                        ac,
                        ws.inv_n_buf,
                        ws.beta_conj_buf,
                        ws.z_loss_buf,
                        ws.eps_nonargs_buf,
                        hb_f,
                        has_hb,
                        wl_c,
                        tl_c,
                    ),
                    shared_mem=smem_elems * 2,
                )
                loss = loss + wl_c.sum()
                a_nll = a_nll + tl_c.sum()
                if do_hb_grad:
                    denom_r = wc * inv_w
                    q_hb = torch.where((ac > 0.0) & (denom_r > 0.0), ac / denom_r.clamp(min=1e-30), 0.0)
                    ws.hb_grad_fp32.add_(torch.matmul(q_hb.to(buf_c.dtype), buf_c).float())
            else:
                tc = tgt[i:i + m]
                lf = buf_c.float()
                if has_hb:
                    lf = lf + hb_f.unsqueeze(0)
                lse = torch.logsumexp(lf, dim=-1)
                logp = lf - lse.unsqueeze(-1)
                nll_t = F.nll_loss(logp, tc, reduction="none")
                p_f = logp.exp()
                if do_hb_grad:
                    g_hb_row = p_f.clone()
                    g_hb_row.scatter_add_(1, tc[:, None], torch.full((m, 1), -1.0, device=lf.device, dtype=torch.float32))
                    ws.hb_grad_fp32.add_(torch.matmul(ac.float(), g_hb_row))
                g_f = p_f * (1.0 + 2.0 * z_loss_val * lse).unsqueeze(-1) if z_loss_val > 0.0 else p_f.clone()
                eps_row = torch.where(ac > 0.0, 0.0, eps_na_val)
                keep_ls = 1.0 - eps_row
                if b_conj_val > 0.0:
                    has_c = (ct_c >= 0) & (ct_c < V) & (ct_c != tc)
                    ct_safe = ct_c.clamp(min=0, max=V - 1)
                    nll_c = F.nll_loss(logp, ct_safe, reduction="none")
                    nll_eff = torch.where(has_c, (1.0 - b_conj_val) * nll_t + b_conj_val * nll_c, nll_t)
                    tgt_sub = (-(keep_ls * torch.where(has_c, 1.0 - b_conj_val, 1.0))).unsqueeze(1)
                    conj_sub = (-(keep_ls * torch.where(has_c, b_conj_val, 0.0))).unsqueeze(1)
                    g_f.scatter_add_(1, tc[:, None], tgt_sub)
                    g_f.scatter_add_(1, ct_safe[:, None], conj_sub)
                else:
                    nll_eff = nll_t
                    g_f.scatter_add_(1, tc[:, None], (-keep_ls).unsqueeze(1))
                if eps_na_val > 0.0:
                    nll_uni = lse - lf.mean(dim=-1)
                    nll_eff = keep_ls * nll_eff + eps_row * nll_uni
                    g_f.sub_((eps_row * (1.0 / float(V))).unsqueeze(1))
                if z_loss_val > 0.0:
                    nll_eff = nll_eff + z_loss_val * (lse * lse)
                loss = loss + (nll_eff * wc).sum()
                a_nll = a_nll + (nll_t * ac).sum()
                g_f.mul_((wc * inv_w)[:, None])
                buf_c.copy_(g_f.to(buf_c.dtype))

            torch.mm(buf_c, W_bf16, out=gh[i:i + m])

            if compute_wgrad:
                if use_fast_wgrad:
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
            None, None, None, None, None, None, None, None, None, None, None,
        )


def verify_dense_bf16_ce(vocab: int, hidden: int, device: torch.device) -> bool:
    """Strict pre-clock numerical equivalence self-test on GPU against exact FP32 CE + Z-loss + eps_nonargs + head_bias."""
    if get_dense_bf16_ce_kernel(vocab) is None:
        return False
    try:
        gen = torch.Generator(device=device).manual_seed(12345)
        N = 1024
        h = torch.randn((N, hidden), generator=gen, device=device, dtype=torch.bfloat16) * 0.5
        W = torch.randn((vocab, hidden), generator=gen, device=device, dtype=torch.bfloat16) * 0.05
        hb = torch.randn((vocab,), generator=gen, device=device, dtype=torch.float32) * 1.2
        hb = hb - torch.logsumexp(hb, dim=0)
        tgt = torch.randint(0, vocab, (N,), generator=gen, device=device, dtype=torch.long)
        conj = torch.randint(0, vocab, (N,), generator=gen, device=device, dtype=torch.long)
        conj[::3] = -1
        conj[1::7] = tgt[1::7]
        w = torch.rand((N,), generator=gen, device=device, dtype=torch.float32) + 0.05
        w[:128] = 0.0
        a_mask = (torch.rand((N,), generator=gen, device=device, dtype=torch.float32) > 0.7).float()
        a_mask[:128] = 0.0
        w_mean = w.sum()
        ws = DenseBF16CEWorkspace(512, vocab, hidden, device, world=1)

        cases = (
            (0.0, 0.0, False, 0.0, False),
            (0.0, 0.0, True, 0.08, True),
            (0.0, 2e-4, True, 0.0, False),
            (0.10, 2e-4, True, 0.08, False),
        )
        for beta_conj, z_loss, use_hb, eps_na, do_hbg in cases:
            h1 = h.detach().clone().requires_grad_(True)
            stats = [torch.zeros((), device=device), torch.zeros((), device=device)]
            hb_arg = hb if use_hb else None
            loss1 = FusedDenseBF16CE.apply(
                h1, W, tgt, w, a_mask, w_mean, None, 1.0, ws, None, None, stats,
                conj if beta_conj > 0.0 else None, beta_conj, True, z_loss, hb_arg, eps_na, do_hbg,
            )
            loss1.backward()

            h2 = h.detach().float().clone().requires_grad_(True)
            W2 = W.detach().float().clone().requires_grad_(True)
            hb2 = hb.detach().float().clone().requires_grad_(do_hbg) if hb_arg is not None else None
            logits2 = h2 @ W2.t()
            if hb2 is not None:
                logits2 = logits2 + hb2.unsqueeze(0)
            lse2 = torch.logsumexp(logits2, dim=-1)
            logp2 = logits2 - lse2.unsqueeze(-1)
            nll_t2 = F.nll_loss(logp2, tgt, reduction="none")
            if beta_conj > 0.0:
                has_c = (conj >= 0) & (conj < vocab) & (conj != tgt)
                nll_c2 = F.nll_loss(logp2, conj.clamp(min=0, max=vocab - 1), reduction="none")
                nll2 = torch.where(has_c, (1.0 - beta_conj) * nll_t2 + beta_conj * nll_c2, nll_t2)
            else:
                nll2 = nll_t2
            if eps_na > 0.0:
                eps_r = torch.where(a_mask > 0.0, 0.0, eps_na)
                nll2 = (1.0 - eps_r) * nll2 + eps_r * (lse2 - logits2.mean(dim=-1))
            if z_loss > 0.0:
                nll2 = nll2 + z_loss * (lse2 * lse2)
            loss2 = (nll2 * w).sum() / w_mean.clamp(min=1.0)
            loss2.backward()

            l_err = abs(float(loss1.item()) - float(loss2.item()))
            a_err = abs(float(stats[0].item()) - float((nll_t2 * a_mask).sum().item()))
            gh_rel = float((h1.grad.float() - h2.grad).norm() / h2.grad.norm().clamp(min=1e-8))
            gw_rel = float((ws.gW_fp32 - W2.grad).norm() / W2.grad.norm().clamp(min=1e-8))
            if do_hbg:
                ta_loss2 = (nll_t2 * a_mask).sum()
                (ghb2,) = torch.autograd.grad(ta_loss2, (hb2,), retain_graph=False)
                ghb_rel = float((ws.hb_grad_fp32 - ghb2).norm() / ghb2.norm().clamp(min=1e-8))
                if ghb_rel >= 3e-2:
                    disable_dense_bf16_ce_kernel(vocab)
                    return False
            if not (l_err < 1e-2 and a_err < 2e-1 and gh_rel < 2e-2 and gw_rel < 2e-2):
                disable_dense_bf16_ce_kernel(vocab)
                return False
        return True
    except Exception:
        disable_dense_bf16_ce_kernel(vocab)
        return False
