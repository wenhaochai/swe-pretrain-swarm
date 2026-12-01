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
    const float* __restrict__ inv_n_ptr,
    const float* __restrict__ beta_conj_ptr,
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

    // Zero cold HBM read: fetch z_t (and optional z_c) straight from SMEM after __syncthreads()!
    if (threadIdx.x == 0) {
        float z_t = (tgt_i < SMEM_ELEMS) ? __bfloat162float(smem[tgt_i]) : z_t_overflow;
        float nll_t = lse - z_t;
        float nll_eff = nll_t;
        if (has_conj) {
            float z_c = (conj_i < SMEM_ELEMS) ? __bfloat162float(smem[conj_i]) : z_c_overflow;
            nll_eff = (1.0f - b_eff) * nll_t + b_eff * (lse - z_c);
        }
        w_losses[row] = w_i * nll_eff;
        ta_losses[row] = ta_i * nll_t;
    }

    const float scale = w_i * (*inv_n_ptr);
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
                float g0 = scale * __expf(f2.x - lse) - ((c0 == tgt_i) ? tgt_sub : 0.0f) - ((c0 == conj_i) ? conj_sub : 0.0f);
                float g1 = scale * __expf(f2.y - lse) - (((c0 + 1) == tgt_i) ? tgt_sub : 0.0f) - (((c0 + 1) == conj_i) ? conj_sub : 0.0f);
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
        self.inv_n_buf = torch.empty((), dtype=torch.float32, device=device)
        self.beta_conj_buf = torch.zeros((), dtype=torch.float32, device=device)
        self.dummy_conj = torch.full((chunk,), -1, dtype=torch.long, device=device)
        if alloc_wgrad:
            self.gW_fp32_pad = torch.zeros((self.vocab_pad, hidden), dtype=torch.float32, device=device)
            self.gW_fp32 = self.gW_fp32_pad[:self.vocab]
        else:
            self.gW_fp32_pad = None
            self.gW_fp32 = None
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
                lf = buf_c.float()
                logp = F.log_softmax(lf, dim=-1)
                nll_t = F.nll_loss(logp, tc, reduction="none")
                g_f = logp.exp()
                if b_conj_val > 0.0:
                    has_c = (ct_c >= 0) & (ct_c < V) & (ct_c != tc)
                    ct_safe = ct_c.clamp(min=0, max=V - 1)
                    nll_c = F.nll_loss(logp, ct_safe, reduction="none")
                    nll_eff = torch.where(has_c, (1.0 - b_conj_val) * nll_t + b_conj_val * nll_c, nll_t)
                    tgt_sub = torch.where(has_c, -(1.0 - b_conj_val), -1.0).unsqueeze(1)
                    conj_sub = torch.where(has_c, -b_conj_val, 0.0).unsqueeze(1)
                    g_f.scatter_add_(1, tc[:, None], tgt_sub)
                    g_f.scatter_add_(1, ct_safe[:, None], conj_sub)
                else:
                    nll_eff = nll_t
                    g_f.scatter_add_(1, tc[:, None], torch.full((m, 1), -1.0, device=lf.device, dtype=torch.float32))
                loss = loss + (nll_eff * wc).sum()
                a_nll = a_nll + (nll_t * ac).sum()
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
        )


def verify_dense_bf16_ce(vocab: int, hidden: int, device: torch.device) -> bool:
    """Strict pre-clock numerical equivalence self-test on GPU against exact FP32 HomoConj-CE."""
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

    for beta_conj in (0.0, 0.10):
        h1 = h.detach().clone().requires_grad_(True)
        stats = [torch.zeros((), device=device), torch.zeros((), device=device)]
        loss1 = FusedDenseBF16CE.apply(
            h1, W, tgt, w, a_mask, w_mean, None, 1.0, ws, None, None, stats,
            conj if beta_conj > 0.0 else None, beta_conj, True,
        )
        loss1.backward()

        h2 = h.detach().float().clone().requires_grad_(True)
        W2 = W.detach().float().clone().requires_grad_(True)
        logits2 = h2 @ W2.t()
        logp2 = F.log_softmax(logits2, dim=-1)
        nll_t2 = F.nll_loss(logp2, tgt, reduction="none")
        if beta_conj > 0.0:
            has_c = (conj >= 0) & (conj < vocab) & (conj != tgt)
            nll_c2 = F.nll_loss(logp2, conj.clamp(min=0, max=vocab - 1), reduction="none")
            nll2 = torch.where(has_c, (1.0 - beta_conj) * nll_t2 + beta_conj * nll_c2, nll_t2)
        else:
            nll2 = nll_t2
        loss2 = (nll2 * w).sum() / w_mean.clamp(min=1.0)
        loss2.backward()

        l_err = abs(float(loss1.item()) - float(loss2.item()))
        a_err = abs(float(stats[0].item()) - float((nll_t2 * a_mask).sum().item()))
        gh_rel = float((h1.grad.float() - h2.grad).norm() / h2.grad.norm().clamp(min=1e-8))
        gw_rel = float((ws.gW_fp32 - W2.grad).norm() / W2.grad.norm().clamp(min=1e-8))
        if not (l_err < 1e-2 and a_err < 2e-1 and gh_rel < 2e-2 and gw_rel < 2e-2):
            return False
    return True


# ======================================================================================
# 2. SM90 144-KiB SMEM Causal Dual-Stream Suffix-Chain + Unbounded-Cursor Matcher
#    + O(1) Causal Role Scanner (`SignedBayesCopy` + `CausalGutterCollapse`)
# ======================================================================================

COPY_NUM_CANDS = 8
COPY_FEAT_DIM = 24
_COPY_KERNEL_CACHE = {}
_SB_CE_KERNEL_CACHE = {}

_CAUSAL_DUAL_COPY_SOURCE = r"""
#include <cuda_bf16.h>
#include <math_constants.h>

typedef long long int64_t;
typedef unsigned short uint16_t;
typedef unsigned char uint8_t;
typedef unsigned int uint32_t;

extern "C" __global__ __launch_bounds__(32, 1)
void causal_dual_copy_kernel(
    const int64_t* __restrict__ ids_flat,
    const int* __restrict__ cu_seqlens,
    const uint8_t* __restrict__ is_gutter,
    const int* __restrict__ indent_nl,
    const int* __restrict__ canon_lut,
    const int* __restrict__ esc_lut,
    const int* __restrict__ spec_ids,
    int vocab_size,
    int* __restrict__ out_cands,
    __nv_bfloat16* __restrict__ out_feats,
    int64_t* __restrict__ out_roles
) {
    // Dynamic SMEM layout (155,648 bytes = 152 KiB <= 227 KiB SM90):
    //   head_s  : 8192  * uint16_t (16 KiB)  -- 2-gram hash heads (local pos 0..32767, 0xFFFF empty)
    //   last1_s : 4096  * uint16_t (8 KiB)   -- 1-gram recency fallback
    //   prev_s  : 32768 * uint16_t (64 KiB)  -- suffix chain links
    //   canon_s : 32768 * uint16_t (64 KiB)  -- gutter-collapsed canonical token IDs
    extern __shared__ uint16_t smem_u16[];
    uint16_t* head_s  = smem_u16;
    uint16_t* last1_s = head_s + 8192;
    uint16_t* prev_s  = last1_s + 4096;
    uint16_t* canon_s = prev_s + 32768;

    const int seg = (int)blockIdx.x;
    const int lane = (int)threadIdx.x;
    const int seg_start = cu_seqlens[seg];
    const int seg_end   = cu_seqlens[seg + 1];
    const int L = seg_end - seg_start;
    if (L <= 0) return;

    // Clear hash tables to 0xFFFF
    uint32_t* head_u32 = reinterpret_cast<uint32_t*>(head_s);
    for (int i = lane; i < (8192 + 4096) / 2; i += 32) {
        head_u32[i] = 0xFFFFFFFFu;
    }
    __syncwarp();

    // Unpack special token IDs for O(1) causal role FSM
    const int sh_id    = spec_ids[0];
    const int eh_id    = spec_ids[1];
    const int eot_id   = spec_ids[2];
    const int thk_s    = spec_ids[3];
    const int thk_e    = spec_ids[4];
    const int tc_s     = spec_ids[5];
    const int tc_e     = spec_ids[6];
    const int tr_s     = spec_ids[7];
    const int tr_e     = spec_ids[8];
    const int sys_tok  = spec_ids[9];
    const int usr_tok  = spec_ids[10];
    const int asst_tok = spec_ids[11];
    const int tool_tok = spec_ids[12];

    int role = 0;
    int hdr_mode = 0;
    int hdr_role = 0;

    int cur_pos[4] = {-1, -1, -1, -1};
    int cur_len[4] = {0, 0, 0, 0};
    int streak = 0;

    const int64_t* seg_ids = ids_flat + seg_start;

    for (int t = 0; t < L; t++) {
        // Window local offset if L > 32768 (safety clamp; speedrun L <= 32768)
        if (t >= 32768) {
            // Reset local window cleanly if ever > 32768
            if (t == 32768) {
                for (int i = lane; i < (8192 + 4096) / 2; i += 32) head_u32[i] = 0xFFFFFFFFu;
                cur_pos[0] = cur_pos[1] = cur_pos[2] = cur_pos[3] = -1;
                cur_len[0] = cur_len[1] = cur_len[2] = cur_len[3] = 0;
            }
            const int g_idx = seg_start + t;
            if (lane < 8) out_cands[g_idx * 8 + lane] = -1;
            if (lane < 24) out_feats[g_idx * 24 + lane] = __float2bfloat16(0.0f);
            if (lane == 0) out_roles[g_idx] = (int64_t)role;
            __syncwarp();
            continue;
        }

        int tok_t = (int)seg_ids[t];
        if (tok_t < 0 || tok_t >= vocab_size) tok_t = 0;

        // 1. Causal Role FSM update on tok_t
        int cur_role_base = role;
        if (tok_t == sh_id) {
            hdr_mode = 1;
            hdr_role = 0;
            cur_role_base = 0;
        } else if (hdr_mode == 1) {
            if (tok_t == eh_id) {
                hdr_mode = 0;
                role = hdr_role;
            } else if (hdr_role == 0) {
                if (tok_t == sys_tok) hdr_role = 1;
                else if (tok_t == usr_tok) hdr_role = 2;
                else if (tok_t == tool_tok) hdr_role = 3;
                else if (tok_t == asst_tok) hdr_role = 5;
            }
            cur_role_base = 0;
        } else if (tok_t == eot_id) {
            role = 0;
            cur_role_base = 0;
        } else if (tok_t == thk_s) {
            role = 4;
            cur_role_base = 4;
        } else if (tok_t == thk_e) {
            role = 5;
            cur_role_base = 5;
        } else if (tok_t == tc_s) {
            role = 6;
            cur_role_base = 6;
        } else if (tok_t == tc_e) {
            role = 5;
            cur_role_base = 5;
        } else if (tok_t == tr_s || tok_t == tr_e) {
            role = 3;
            cur_role_base = 3;
        }

        // 2. Causal RFC-8259 Escape + Gutter-Collapse canonical token c_t
        int c_t = canon_lut[tok_t];
        if (c_t < 0 || c_t >= vocab_size) c_t = tok_t;
        if (t > 0) {
            int prev_raw = (int)seg_ids[t - 1];
            if (prev_raw >= 0 && prev_raw < vocab_size && is_gutter[prev_raw]) {
                int inl = indent_nl[tok_t];
                if (inl >= 0) c_t = inl;
            }
        }
        if (lane == 0) {
            canon_s[t] = (uint16_t)c_t;
        }
        __syncwarp();

        // 3. Advance the 4 unbounded cursors on tok_t / c_t (with causal cat -n gutter jump!)
        float just_broke = 0.0f;
        int prev_top_len = cur_len[0];
        bool top_survived = false;
        for (int k = 0; k < 4; k++) {
            int q = cur_pos[k];
            if (q >= 0) {
                int q1 = q + 1;
                if (q1 < t && ((int)canon_s[q1] == c_t || (int)seg_ids[q1] == tok_t)) {
                    cur_pos[k] = q1;
                    cur_len[k] += 1;
                    if (k == 0) top_survived = true;
                } else if (q + 2 < t) {
                    int raw_q1 = (int)seg_ids[q1];
                    if (raw_q1 >= 0 && raw_q1 < vocab_size && is_gutter[raw_q1] && (int)canon_s[q + 2] == c_t) {
                        cur_pos[k] = q + 2;
                        cur_len[k] += 1;
                        if (k == 0) top_survived = true;
                    } else {
                        cur_pos[k] = -1;
                        cur_len[k] = 0;
                    }
                } else {
                    cur_pos[k] = -1;
                    cur_len[k] = 0;
                }
            }
        }
        if (top_survived) {
            streak += 1;
        } else {
            if (prev_top_len >= 3) just_broke = 1.0f;
            streak = 0;
        }

        // Pool of top source match positions (src_pos, mlen) for next-cursor seeding & candidate emission
        // Keep up to 8 best distinct source positions ranked by (mlen, src_pos)
        int best_pos[8];
        int best_len[8];
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            best_pos[i] = -1;
            best_len[i] = 0;
        }
        for (int k = 0; k < 4; k++) {
            if (cur_pos[k] >= 0 && cur_pos[k] < t) {
                // Insert into sorted best_pos/best_len (unique pos)
                int p_ins = cur_pos[k];
                int l_ins = cur_len[k];
                bool dup = false;
                for (int i = 0; i < 8; i++) {
                    if (best_pos[i] == p_ins) {
                        if (l_ins > best_len[i]) best_len[i] = l_ins;
                        dup = true;
                        break;
                    }
                }
                if (!dup) {
                    for (int i = 0; i < 8; i++) {
                        if (l_ins > best_len[i] || (l_ins == best_len[i] && p_ins > best_pos[i])) {
                            for (int j = 7; j > i; j--) {
                                best_pos[j] = best_pos[j - 1];
                                best_len[j] = best_len[j - 1];
                            }
                            best_pos[i] = p_ins;
                            best_len[i] = l_ins;
                            break;
                        }
                    }
                }
            }
        }

        // 4. Suffix-chain lookup on 2-gram hash (canon[t-1], c_t) using 32-lane warp ballot LCP
        uint32_t h13 = 0u;
        int n_chain_hits = 0;
        if (t >= 1) {
            int c_prev = (int)canon_s[t - 1];
            h13 = (((uint32_t)(c_prev) * 40503u) ^ (uint32_t)(c_t)) & 8191u;
            uint16_t p_u16 = head_s[h13];
            int steps = 0;
            while (p_u16 != 0xFFFFu && steps < 24) {
                int p = (int)p_u16;
                p_u16 = prev_s[p];
                steps += 1;
                if (p >= 1 && p < t && (int)canon_s[p] == c_t && (int)canon_s[p - 1] == c_prev) {
                    n_chain_hits += 1;
                    int ti = t - 2 - lane;
                    int pi = p - 2 - lane;
                    bool ok = (ti >= 0) && (pi >= 0) && (canon_s[ti] == canon_s[pi]);
                    unsigned int mism = __ballot_sync(0xFFFFFFFFu, !ok);
                    int extra = (mism == 0u) ? 32 : (__ffs(mism) - 1);
                    int mlen = 2 + extra;

                    // Check if p already in best_pos (e.g. from unbounded cursor with mlen > 34)
                    bool dup = false;
                    for (int i = 0; i < 8; i++) {
                        if (best_pos[i] == p) {
                            if (mlen > best_len[i]) best_len[i] = mlen;
                            dup = true;
                            break;
                        }
                    }
                    if (!dup) {
                        for (int i = 0; i < 8; i++) {
                            if (mlen > best_len[i] || (mlen == best_len[i] && p > best_pos[i])) {
                                for (int j = 7; j > i; j--) {
                                    best_pos[j] = best_pos[j - 1];
                                    best_len[j] = best_len[j - 1];
                                }
                                best_pos[i] = p;
                                best_len[i] = mlen;
                                break;
                            }
                        }
                    }
                }
            }
        }

        // 5. 1-gram recency fallback
        uint32_t h12 = ((uint32_t)(c_t)) & 4095u;
        uint16_t p1_u16 = last1_s[h12];
        if (p1_u16 != 0xFFFFu) {
            int p1 = (int)p1_u16;
            if (p1 < t && (int)canon_s[p1] == c_t) {
                bool dup = false;
                for (int i = 0; i < 8; i++) {
                    if (best_pos[i] == p1) { dup = true; break; }
                }
                if (!dup && best_pos[7] < 0) {
                    for (int i = 0; i < 8; i++) {
                        if (1 > best_len[i] || (1 == best_len[i] && p1 > best_pos[i])) {
                            for (int j = 7; j > i; j--) {
                                best_pos[j] = best_pos[j - 1];
                                best_len[j] = best_len[j - 1];
                            }
                            best_pos[i] = p1;
                            best_len[i] = 1;
                            break;
                        }
                    }
                }
            }
        }

        // Keep top-4 source positions as active unbounded cursors for step t+1
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            cur_pos[k] = best_pos[k];
            cur_len[k] = best_len[k];
        }

        // 6. Emit up to 8 DISTINCT candidate token IDs (with causal gutter-skip expansion!)
        int cand_tok[8];
        int cand_mlen[8];
        int cand_dist[8];
        int cand_strip[8];
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            cand_tok[k] = -1;
            cand_mlen[k] = 0;
            cand_dist[k] = 0;
            cand_strip[k] = 0;
        }
        int n_cands = 0;
        int n_agree_top = 0;
        int n_total_src = 0;

        for (int i = 0; i < 8; i++) {
            int p = best_pos[i];
            int ml = best_len[i];
            if (p < 0 || p + 1 > t) continue;
            n_total_src += 1;
            int raw1 = (int)seg_ids[p + 1];
            if (raw1 < 0 || raw1 >= vocab_size) continue;

            // Homomorphic RFC-8259 escape + cat -n gutter-skip target projection
            int base_c = canon_lut[raw1];
            if (base_c < 0 || base_c >= vocab_size) base_c = raw1;
            int used_strip = is_gutter[raw1] ? 1 : 0;
            if (used_strip && (p + 2 <= t)) {
                int raw2 = (int)seg_ids[p + 2];
                if (raw2 >= 0 && raw2 < vocab_size) {
                    int inl2 = indent_nl[raw2];
                    if (inl2 >= 0) base_c = inl2;
                }
            }

            int esc_c = esc_lut[base_c];
            int prim_tok = -1;
            int sec_tok = -1;
            if (cur_role_base == 6) {
                prim_tok = (esc_c >= 0 && esc_c < vocab_size) ? esc_c : base_c;
                sec_tok = (raw1 != prim_tok) ? raw1 : ((base_c != prim_tok) ? base_c : -1);
            } else {
                prim_tok = used_strip ? base_c : raw1;
                sec_tok = (raw1 != prim_tok) ? raw1 : ((esc_c >= 0 && esc_c < vocab_size && esc_c != prim_tok) ? esc_c : -1);
            }

            int emit_list[2] = { prim_tok, sec_tok };
            int emit_is_strip[2] = { used_strip, 0 };

            for (int e = 0; e < 2; e++) {
                int ct = emit_list[e];
                if (ct < 0) continue;
                if (e == 0 && n_cands > 0 && ct == cand_tok[0]) {
                    n_agree_top += 1;
                }
                bool seen = false;
                for (int c = 0; c < n_cands; c++) {
                    if (cand_tok[c] == ct) { seen = true; break; }
                }
                if (!seen && n_cands < 8) {
                    if (n_cands == 0) n_agree_top = 1;
                    cand_tok[n_cands] = ct;
                    cand_mlen[n_cands] = ml;
                    cand_dist[n_cands] = t - p;
                    cand_strip[n_cands] = emit_is_strip[e];
                    n_cands += 1;
                }
            }
        }

        // 7. Insert t into 2-gram suffix chain & 1-gram table AFTER querying (strictly causal: p < t)
        if (lane == 0) {
            if (t >= 1) {
                prev_s[t] = head_s[h13];
                head_s[h13] = (uint16_t)t;
            } else {
                prev_s[0] = 0xFFFFu;
            }
            last1_s[h12] = (uint16_t)t;
        }
        __syncwarp();

        // 8. Write out_cands[8], out_feats[24], out_roles[1]
        const int g_idx = seg_start + t;
        if (lane < 8) {
            out_cands[g_idx * 8 + lane] = cand_tok[lane];
        }
        if (lane == 0) {
            int out_r = cur_role_base;
            if (out_r == 6 && !(n_cands > 0 && cand_mlen[0] >= 2)) {
                out_r = 7; // tool_call_novel vs tool_call_copy (6)
            }
            out_roles[g_idx] = (int64_t)out_r;
        }
        if (lane < 24) {
            float fv = 0.0f;
            if (lane < 8) {
                int ml = cand_mlen[lane];
                fv = (ml > 0) ? (log2f(1.0f + (float)ml) * (1.0f / 8.0f)) : 0.0f;
            } else if (lane < 16) {
                int k = lane - 8;
                int d = cand_dist[k];
                fv = (cand_tok[k] >= 0) ? fmaxf(0.0f, 1.0f - log2f(1.0f + (float)d) * (1.0f / 15.0f)) : 0.0f;
            } else if (lane == 16) {
                fv = (n_cands > 0 && cand_mlen[0] >= 2 && cand_dist[0] <= 512) ? 1.0f : 0.0f;
            } else if (lane == 17) {
                fv = (n_cands > 0 && cand_strip[0] != 0) ? 1.0f : 0.0f;
            } else if (lane == 18) {
                fv = (n_total_src > 0) ? ((float)n_agree_top / (float)n_total_src) : 0.0f;
            } else if (lane == 19) {
                float l0 = (n_cands > 0) ? log2f(1.0f + (float)cand_mlen[0]) : 0.0f;
                float l1 = (n_cands > 1) ? log2f(1.0f + (float)cand_mlen[1]) : 0.0f;
                fv = (l0 - l1) * (1.0f / 6.0f);
            } else if (lane == 20) {
                fv = log2f(1.0f + (float)streak) * (1.0f / 8.0f);
            } else if (lane == 21) {
                fv = just_broke;
            } else if (lane == 22) {
                fv = (float)n_cands * (1.0f / 8.0f);
            } else if (lane == 23) {
                fv = log2f(1.0f + (float)t) * (1.0f / 15.0f);
            }
            out_feats[g_idx * 24 + lane] = __float2bfloat16(fv);
        }
    }
}
"""


def get_causal_dual_copy_kernel():
    if not torch.cuda.is_available():
        return None
    major, _ = torch.cuda.get_device_capability()
    if major < 8:
        return None
    dev_idx = torch.cuda.current_device()
    if dev_idx in _COPY_KERNEL_CACHE:
        return _COPY_KERNEL_CACHE[dev_idx]
    smem_bytes = (8192 + 4096 + 32768 + 32768) * 2  # 155,648 bytes = 152 KiB
    if major < 9 and smem_bytes > 98304:
        _COPY_KERNEL_CACHE[dev_idx] = None
        return None
    try:
        inc_dirs = _ensure_cuda_include_dirs()
        cc = "90" if major >= 9 else f"{major}0"
        kern = torch.cuda._compile_kernel(
            _CAUSAL_DUAL_COPY_SOURCE,
            "causal_dual_copy_kernel",
            compute_capability=cc,
            cuda_include_dirs=inc_dirs,
            nvcc_options=["-lineinfo"],
        )
        kern.set_shared_memory_config(smem_bytes)
        _COPY_KERNEL_CACHE[dev_idx] = (kern, smem_bytes)
    except Exception as exc:
        if int(os.environ.get("RANK", "0")) == 0:
            print(f"[warn] causal_dual_copy_kernel compile fallback: {exc}", flush=True)
        _COPY_KERNEL_CACHE[dev_idx] = None
    return _COPY_KERNEL_CACHE[dev_idx]


def _causal_dual_copy_cpu(
    ids_flat: torch.Tensor,
    cu_seqlens: torch.Tensor,
    is_gutter: torch.Tensor,
    indent_nl: torch.Tensor,
    canon_lut: torch.Tensor,
    esc_lut: torch.Tensor,
    spec_ids: torch.Tensor,
    vocab_size: int,
    out_dtype: torch.dtype,
):
    """Bit-exact Python/CPU reference matching `causal_dual_copy_kernel` (`causal_max_diff == 0.0`)."""
    import math as _math

    ids_l = ids_flat.detach().cpu().tolist()
    cu_l = cu_seqlens.detach().cpu().tolist()
    gut_l = is_gutter.detach().cpu().tolist()
    inl_l = indent_nl.detach().cpu().tolist()
    can_l = canon_lut.detach().cpu().tolist()
    esc_l = esc_lut.detach().cpu().tolist()
    sp = spec_ids.detach().cpu().tolist()
    sh_id, eh_id, eot_id, thk_s, thk_e, tc_s, tc_e, tr_s, tr_e, sys_tok, usr_tok, asst_tok, tool_tok = sp[:13]

    N = len(ids_l)
    out_cands = [[-1] * 8 for _ in range(N)]
    out_feats = [[0.0] * 24 for _ in range(N)]
    out_roles = [0] * N

    for seg in range(len(cu_l) - 1):
        seg_start = int(cu_l[seg])
        seg_end = int(cu_l[seg + 1])
        L = seg_end - seg_start
        if L <= 0:
            continue
        head_s = [0xFFFF] * 8192
        last1_s = [0xFFFF] * 4096
        prev_s = [0xFFFF] * min(L, 32768)
        canon_s = [0] * min(L, 32768)

        role = 0
        hdr_mode = 0
        hdr_role = 0
        cur_pos = [-1, -1, -1, -1]
        cur_len = [0, 0, 0, 0]
        streak = 0

        for t in range(L):
            g_idx = seg_start + t
            if t >= 32768:
                out_roles[g_idx] = role
                continue
            tok_t = int(ids_l[g_idx])
            if tok_t < 0 or tok_t >= vocab_size:
                tok_t = 0

            cur_role_base = role
            if tok_t == sh_id:
                hdr_mode = 1
                hdr_role = 0
                cur_role_base = 0
            elif hdr_mode == 1:
                if tok_t == eh_id:
                    hdr_mode = 0
                    role = hdr_role
                elif hdr_role == 0:
                    if tok_t == sys_tok:
                        hdr_role = 1
                    elif tok_t == usr_tok:
                        hdr_role = 2
                    elif tok_t == tool_tok:
                        hdr_role = 3
                    elif tok_t == asst_tok:
                        hdr_role = 5
                cur_role_base = 0
            elif tok_t == eot_id:
                role = 0
                cur_role_base = 0
            elif tok_t == thk_s:
                role = 4
                cur_role_base = 4
            elif tok_t == thk_e:
                role = 5
                cur_role_base = 5
            elif tok_t == tc_s:
                role = 6
                cur_role_base = 6
            elif tok_t == tc_e:
                role = 5
                cur_role_base = 5
            elif tok_t == tr_s or tok_t == tr_e:
                role = 3
                cur_role_base = 3

            c_t = can_l[tok_t]
            if c_t < 0 or c_t >= vocab_size:
                c_t = tok_t
            if t > 0:
                prev_raw = int(ids_l[g_idx - 1])
                if 0 <= prev_raw < vocab_size and gut_l[prev_raw]:
                    inl = inl_l[tok_t]
                    if inl >= 0:
                        c_t = inl
            canon_s[t] = c_t

            just_broke = 0.0
            prev_top_len = cur_len[0]
            top_survived = False
            for k in range(4):
                q = cur_pos[k]
                if q >= 0:
                    q1 = q + 1
                    if q1 < t and (canon_s[q1] == c_t or int(ids_l[seg_start + q1]) == tok_t):
                        cur_pos[k] = q1
                        cur_len[k] += 1
                        if k == 0:
                            top_survived = True
                    elif q + 2 < t:
                        raw_q1 = int(ids_l[seg_start + q1])
                        if 0 <= raw_q1 < vocab_size and gut_l[raw_q1] and canon_s[q + 2] == c_t:
                            cur_pos[k] = q + 2
                            cur_len[k] += 1
                            if k == 0:
                                top_survived = True
                        else:
                            cur_pos[k] = -1
                            cur_len[k] = 0
                    else:
                        cur_pos[k] = -1
                        cur_len[k] = 0
            if top_survived:
                streak += 1
            else:
                if prev_top_len >= 3:
                    just_broke = 1.0
                streak = 0

            best_pos = [-1] * 8
            best_len = [0] * 8

            def _ins_best(p_ins: int, l_ins: int):
                for i in range(8):
                    if best_pos[i] == p_ins:
                        if l_ins > best_len[i]:
                            best_len[i] = l_ins
                        return
                for i in range(8):
                    if l_ins > best_len[i] or (l_ins == best_len[i] and p_ins > best_pos[i]):
                        for j in range(7, i, -1):
                            best_pos[j] = best_pos[j - 1]
                            best_len[j] = best_len[j - 1]
                        best_pos[i] = p_ins
                        best_len[i] = l_ins
                        return

            for k in range(4):
                if 0 <= cur_pos[k] < t:
                    _ins_best(cur_pos[k], cur_len[k])

            h13 = 0
            if t >= 1:
                c_prev = canon_s[t - 1]
                h13 = (((c_prev * 40503) & 0xFFFFFFFF) ^ c_t) & 8191
                p_u16 = head_s[h13]
                steps = 0
                while p_u16 != 0xFFFF and steps < 24:
                    p = p_u16
                    p_u16 = prev_s[p]
                    steps += 1
                    if 1 <= p < t and canon_s[p] == c_t and canon_s[p - 1] == c_prev:
                        extra = 0
                        for lane in range(32):
                            ti = t - 2 - lane
                            pi = p - 2 - lane
                            if ti >= 0 and pi >= 0 and canon_s[ti] == canon_s[pi]:
                                extra += 1
                            else:
                                break
                        _ins_best(p, 2 + extra)

            h12 = c_t & 4095
            p1_u16 = last1_s[h12]
            if p1_u16 != 0xFFFF:
                p1 = p1_u16
                if p1 < t and canon_s[p1] == c_t:
                    if p1 not in best_pos and best_pos[7] < 0:
                        _ins_best(p1, 1)

            for k in range(4):
                cur_pos[k] = best_pos[k]
                cur_len[k] = best_len[k]

            cand_tok = [-1] * 8
            cand_mlen = [0] * 8
            cand_dist = [0] * 8
            cand_strip = [0] * 8
            n_cands = 0
            n_agree_top = 0
            n_total_src = 0
            for i in range(8):
                p = best_pos[i]
                ml = best_len[i]
                if p < 0 or p + 1 > t:
                    continue
                n_total_src += 1
                raw1 = int(ids_l[seg_start + p + 1])
                if raw1 < 0 or raw1 >= vocab_size:
                    continue
                base_c = can_l[raw1]
                if base_c < 0 or base_c >= vocab_size:
                    base_c = raw1
                used_strip = 1 if gut_l[raw1] else 0
                if used_strip and (p + 2 <= t):
                    raw2 = int(ids_l[seg_start + p + 2])
                    if 0 <= raw2 < vocab_size:
                        inl2 = inl_l[raw2]
                        if inl2 >= 0:
                            base_c = inl2
                esc_c = esc_l[base_c]
                if cur_role_base == 6:
                    prim_tok = esc_c if (0 <= esc_c < vocab_size) else base_c
                    sec_tok = raw1 if (raw1 != prim_tok) else (base_c if base_c != prim_tok else -1)
                else:
                    prim_tok = base_c if used_strip else raw1
                    sec_tok = raw1 if (raw1 != prim_tok) else (esc_c if (0 <= esc_c < vocab_size and esc_c != prim_tok) else -1)
                emit_list = [prim_tok, sec_tok]
                emit_strip = [used_strip, 0]
                for e in range(2):
                    ct = emit_list[e]
                    if ct < 0:
                        continue
                    if e == 0 and n_cands > 0 and ct == cand_tok[0]:
                        n_agree_top += 1
                    if ct not in cand_tok[:n_cands] and n_cands < 8:
                        if n_cands == 0:
                            n_agree_top = 1
                        cand_tok[n_cands] = ct
                        cand_mlen[n_cands] = ml
                        cand_dist[n_cands] = t - p
                        cand_strip[n_cands] = emit_strip[e]
                        n_cands += 1

            if t >= 1:
                prev_s[t] = head_s[h13]
                head_s[h13] = t
            else:
                prev_s[0] = 0xFFFF
            last1_s[h12] = t

            out_cands[g_idx] = cand_tok
            out_r = cur_role_base
            if out_r == 6 and not (n_cands > 0 and cand_mlen[0] >= 2):
                out_r = 7
            out_roles[g_idx] = out_r

            row_f = out_feats[g_idx]
            for k in range(8):
                ml = cand_mlen[k]
                row_f[k] = (_math.log2(1.0 + ml) / 8.0) if ml > 0 else 0.0
                row_f[8 + k] = max(0.0, 1.0 - _math.log2(1.0 + cand_dist[k]) / 15.0) if cand_tok[k] >= 0 else 0.0
            row_f[16] = 1.0 if (n_cands > 0 and cand_mlen[0] >= 2 and cand_dist[0] <= 512) else 0.0
            row_f[17] = 1.0 if (n_cands > 0 and cand_strip[0] != 0) else 0.0
            row_f[18] = (n_agree_top / n_total_src) if n_total_src > 0 else 0.0
            l0 = _math.log2(1.0 + cand_mlen[0]) if n_cands > 0 else 0.0
            l1 = _math.log2(1.0 + cand_mlen[1]) if n_cands > 1 else 0.0
            row_f[19] = (l0 - l1) / 6.0
            row_f[20] = _math.log2(1.0 + streak) / 8.0
            row_f[21] = just_broke
            row_f[22] = n_cands / 8.0
            row_f[23] = _math.log2(1.0 + t) / 15.0

    dev = ids_flat.device
    c_t = torch.tensor(out_cands, dtype=torch.int32, device=dev)
    f_t = torch.tensor(out_feats, dtype=torch.float32, device=dev).to(torch.bfloat16).to(out_dtype)
    r_t = torch.tensor(out_roles, dtype=torch.long, device=dev)
    return c_t, f_t, r_t


def causal_dual_copy(
    ids_flat: torch.Tensor,
    cu_seqlens: torch.Tensor,
    is_gutter: torch.Tensor,
    indent_nl: torch.Tensor,
    canon_lut: torch.Tensor,
    esc_lut: torch.Tensor,
    spec_ids: torch.Tensor,
    vocab_size: int,
    out_dtype: torch.dtype = torch.bfloat16,
):
    """Runs SM90 152-KiB SMEM causal dual-stream matcher (or bit-exact CPU fallback).
    Returns `(cand_ids [N, 8] int32, copy_feat [N, 24] out_dtype, role_ids [N] int64)`.
    """
    N = int(ids_flat.numel())
    if N == 0:
        return (
            torch.empty((0, 8), dtype=torch.int32, device=ids_flat.device),
            torch.empty((0, 24), dtype=out_dtype, device=ids_flat.device),
            torch.empty((0,), dtype=torch.long, device=ids_flat.device),
        )
    kern_info = get_causal_dual_copy_kernel() if ids_flat.is_cuda else None
    if kern_info is not None:
        kern, smem_bytes = kern_info
        num_segs = int(cu_seqlens.numel()) - 1
        out_cands = torch.empty((N, 8), dtype=torch.int32, device=ids_flat.device)
        out_feats_bf16 = torch.empty((N, 24), dtype=torch.bfloat16, device=ids_flat.device)
        out_roles = torch.empty((N,), dtype=torch.long, device=ids_flat.device)
        if num_segs > 0:
            kern(
                (num_segs, 1, 1),
                (32, 1, 1),
                (
                    ids_flat.contiguous(),
                    cu_seqlens.to(torch.int32).contiguous(),
                    is_gutter.to(torch.uint8).contiguous(),
                    indent_nl.to(torch.int32).contiguous(),
                    canon_lut.to(torch.int32).contiguous(),
                    esc_lut.to(torch.int32).contiguous(),
                    spec_ids.to(torch.int32).contiguous(),
                    int(vocab_size),
                    out_cands,
                    out_feats_bf16,
                    out_roles,
                ),
                shared_mem=smem_bytes,
            )
        return out_cands, out_feats_bf16.to(out_dtype), out_roles
    return _causal_dual_copy_cpu(
        ids_flat, cu_seqlens, is_gutter, indent_nl, canon_lut, esc_lut, spec_ids, vocab_size, out_dtype
    )


# ======================================================================================
# 3. SM90 396-CTA 64-KiB SMEM `SignedBayesCopy` Online-Softmax CE Kernel
#    Exact Posterior-Responsibility Pointer-Sentinel + In-Softmax Signed Anti-Copy Veto
# ======================================================================================

_SIGNED_BAYES_CE_SOURCE = r"""
#include <cuda_bf16.h>
#include <math_constants.h>

#define int64_t long long

struct __align__(16) U4BF16 {
    uint4 v;
};

#define CEIL_DIV(M, N) (((M) + (N) - 1) / (N))

extern "C" __global__ __launch_bounds__(BLOCK_SIZE, MIN_BLOCKS)
void signed_bayes_ce_online_bf16_inplace_kernel(
    __nv_bfloat16* __restrict__ logits_and_grad,
    const float* __restrict__ log_pi,
    const float* __restrict__ delta_veto,
    const int* __restrict__ cand_ids,
    const int64_t* __restrict__ targets,
    const int64_t* __restrict__ conj_targets,
    const float* __restrict__ weights,
    const float* __restrict__ ta_mask,
    const float* __restrict__ inv_n_ptr,
    const float* __restrict__ beta_conj_ptr,
    float* __restrict__ grad_gate,
    float* __restrict__ grad_veto,
    float* __restrict__ w_losses,
    float* __restrict__ ta_losses
) {
    constexpr int VEC_WIDTH = 8;
    constexpr int STRIDE = BLOCK_SIZE * VEC_WIDTH;
    constexpr int NUM_FULL_LOADS = VOCAB_SIZE / STRIDE;
    constexpr int NUM_LOADS = CEIL_DIV(VOCAB_SIZE, STRIDE);
    static_assert(VOCAB_SIZE % VEC_WIDTH == 0);
    static_assert(SMEM_ELEMS == VOCAB_SIZE);

    const int64_t row = (int64_t)blockIdx.x;
    const int tid = (int)threadIdx.x;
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

    __nv_bfloat16* row_ptr = logits_and_grad + row * (int64_t)VOCAB_SIZE;

    if ((w_i == 0.0f && ta_i == 0.0f) || !valid_tgt) {
        if (tid == 0) {
            w_losses[row] = 0.0f;
            ta_losses[row] = 0.0f;
        }
        if (tid < 9) {
            grad_gate[row * 9 + tid] = 0.0f;
        }
        if (tid < 8) {
            grad_veto[row * 8 + tid] = 0.0f;
        }
        U4BF16 zeros;
        zeros.v = make_uint4(0u, 0u, 0u, 0u);
        #pragma unroll 8
        for (int i = 0; i < NUM_LOADS; i++) {
            int idx = i * STRIDE + tid * VEC_WIDTH;
            if (i < NUM_FULL_LOADS || idx < VOCAB_SIZE) {
                *reinterpret_cast<U4BF16*>(&row_ptr[idx]) = zeros;
            }
        }
        return;
    }

    extern __shared__ __nv_bfloat16 smem[];

    // Step 1: 128-bit HBM -> SMEM load
    #pragma unroll 8
    for (int i = 0; i < NUM_LOADS; i++) {
        int idx = i * STRIDE + tid * VEC_WIDTH;
        if (i < NUM_FULL_LOADS || idx < VOCAB_SIZE) {
            *reinterpret_cast<U4BF16*>(&smem[idx]) = *reinterpret_cast<const U4BF16*>(&row_ptr[idx]);
        }
    }
    __syncthreads();

    // Step 2: Apply Signed Anti-Copy Veto in SMEM (8 distinct candidate indices -> race-free!)
    int ck_reg = -1;
    if (tid < 8) {
        ck_reg = cand_ids[row * 8 + tid];
        if (ck_reg >= 0 && ck_reg < VOCAB_SIZE) {
            float dv = delta_veto[row * 8 + tid];
            float z_new = __bfloat162float(smem[ck_reg]) + dv;
            smem[ck_reg] = __float2bfloat16(z_new);
        }
    }
    __syncthreads();

    // Step 3: 8-wide Vector-Max Online Softmax over vetoed SMEM logits
    float m = -1e30f;
    float d = 0.0f;
    #pragma unroll 8
    for (int i = 0; i < NUM_LOADS; i++) {
        int idx = i * STRIDE + tid * VEC_WIDTH;
        if (i < NUM_FULL_LOADS || idx < VOCAB_SIZE) {
            U4BF16 u = *reinterpret_cast<const U4BF16*>(&smem[idx]);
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
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    __shared__ float warp_m[NUM_WARPS];
    __shared__ float warp_d[NUM_WARPS];
    __shared__ float s_r0;

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float m_o = __shfl_down_sync(0xFFFFFFFFu, m, offset);
        float d_o = __shfl_down_sync(0xFFFFFFFFu, d, offset);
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
    const float inv_n = *inv_n_ptr;

    // Step 4: Exact Bayes Posterior Responsibility over (vocab, cand_0..cand_7)
    if (tid == 0) {
        const float* lp_row = log_pi + row * 9;
        const int* c_row = cand_ids + row * 8;
        float z_t = __bfloat162float(smem[tgt_i]);
        float log_p_vocab_y = z_t - lse;

        float u[9];
        u[0] = lp_row[0] + log_p_vocab_y;
        float u_max = u[0];
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            if (c_row[k] == tgt_i) {
                u[1 + k] = lp_row[1 + k];
                u_max = fmaxf(u_max, u[1 + k]);
            } else {
                u[1 + k] = -CUDART_INF_F;
            }
        }
        float sum_exp = 0.0f;
        #pragma unroll
        for (int j = 0; j < 9; j++) {
            sum_exp += (u[j] > -1e30f) ? expf(u[j] - u_max) : 0.0f;
        }
        float log_p_tot = u_max + logf(sum_exp);
        float nll_tot = -log_p_tot;
        float nll_eff = nll_tot;
        if (has_conj) {
            float z_c = __bfloat162float(smem[conj_i]);
            nll_eff = (1.0f - b_eff) * nll_tot + b_eff * (lse - z_c);
        }
        w_losses[row] = w_i * nll_eff;
        ta_losses[row] = ta_i * nll_tot;

        float r0 = expf(u[0] - log_p_tot);
        s_r0 = r0;
        const float g_scale = w_i * inv_n * (1.0f - b_eff);
        float* gg_row = grad_gate + row * 9;
        gg_row[0] = g_scale * (expf(lp_row[0]) - r0);
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            float rk = (u[1 + k] > -1e30f) ? expf(u[1 + k] - log_p_tot) : 0.0f;
            gg_row[1 + k] = g_scale * (expf(lp_row[1 + k]) - rk);
        }
    }
    __syncthreads();

    const float r0 = s_r0;
    const float base_scale = w_i * inv_n;
    const float tgt_sub = base_scale * (1.0f - b_eff) * r0;
    const float conj_sub = base_scale * b_eff;
    const float scale_vocab = tgt_sub + conj_sub;

    // Step 5: Exact FP32 gradient w.r.t. delta_veto[0..7]
    if (tid < 8) {
        float gv = 0.0f;
        if (ck_reg >= 0 && ck_reg < VOCAB_SIZE) {
            float z_ck = __bfloat162float(smem[ck_reg]);
            gv = scale_vocab * __expf(z_ck - lse)
               - ((ck_reg == tgt_i) ? tgt_sub : 0.0f)
               - ((ck_reg == conj_i) ? conj_sub : 0.0f);
        }
        grad_veto[row * 8 + tid] = gv;
    }

    // Step 6: Write r0-scaled trunk logit gradients back to row_ptr in 128-bit BF16 vectors
    #pragma unroll 8
    for (int i = 0; i < NUM_LOADS; i++) {
        int idx = i * STRIDE + tid * VEC_WIDTH;
        if (i < NUM_FULL_LOADS || idx < VOCAB_SIZE) {
            U4BF16 u = *reinterpret_cast<const U4BF16*>(&smem[idx]);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
            U4BF16 out_u;
            __nv_bfloat162* out_b2 = reinterpret_cast<__nv_bfloat162*>(&out_u);
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                float2 f2 = __bfloat1622float2(b2[k]);
                int c0 = idx + 2 * k;
                float g0 = scale_vocab * __expf(f2.x - lse) - ((c0 == tgt_i) ? tgt_sub : 0.0f) - ((c0 == conj_i) ? conj_sub : 0.0f);
                float g1 = scale_vocab * __expf(f2.y - lse) - (((c0 + 1) == tgt_i) ? tgt_sub : 0.0f) - (((c0 + 1) == conj_i) ? conj_sub : 0.0f);
                out_b2[k] = __floats2bfloat162_rn(g0, g1);
            }
            *reinterpret_cast<U4BF16*>(&row_ptr[idx]) = out_u;
        }
    }
}
"""


def get_signed_bayes_bf16_ce_kernel(vocab_size: int):
    if not torch.cuda.is_available():
        return None
    major, _ = torch.cuda.get_device_capability()
    stride = CE_BLOCK_SIZE * CE_VEC_WIDTH
    max_smem_elems = 98304 if major >= 9 else 49152
    if major < 8 or vocab_size > max_smem_elems or vocab_size % stride != 0:
        return None
    dev_idx = torch.cuda.current_device()
    key = (dev_idx, vocab_size)
    if key in _SB_CE_KERNEL_CACHE:
        return _SB_CE_KERNEL_CACHE[key]
    try:
        inc_dirs = _ensure_cuda_include_dirs()
        min_blocks = 3 if (major >= 9 and vocab_size <= 32768) else 2
        decls = (
            f"constexpr int VOCAB_SIZE = {vocab_size};\n"
            f"constexpr int BLOCK_SIZE = {CE_BLOCK_SIZE};\n"
            f"constexpr int SMEM_ELEMS = {vocab_size};\n"
            f"constexpr int MIN_BLOCKS = {min_blocks};\n"
        )
        cc = "90" if major >= 9 else f"{major}0"
        kern = torch.cuda._compile_kernel(
            decls + _SIGNED_BAYES_CE_SOURCE,
            "signed_bayes_ce_online_bf16_inplace_kernel",
            compute_capability=cc,
            cuda_include_dirs=inc_dirs,
            nvcc_options=["-lineinfo", "--use_fast_math"],
        )
        kern.set_shared_memory_config(vocab_size * 2)
        _SB_CE_KERNEL_CACHE[key] = (kern, vocab_size)
    except Exception as exc:
        if int(os.environ.get("RANK", "0")) == 0:
            print(f"[warn] signed_bayes_ce_kernel compile fallback: {exc}", flush=True)
        _SB_CE_KERNEL_CACHE[key] = None
    return _SB_CE_KERNEL_CACHE[key]


class FusedSignedBayesBF16CE(torch.autograd.Function):
    """Streaming 396-CTA 64-KiB SMEM `SignedBayesCopy` CE + Sharded `lm_head` `reduce_scatter`."""

    @staticmethod
    def forward(
        ctx, h, W_bf16, gate_logits, delta_veto, cand_ids,
        tgt, w, a_mask, w_mean, w_work, min_denom: float,
        ws: DenseBF16CEWorkspace, g_head_sh, head_works_list, args_stats_out,
        conj_tgt=None, beta_conj: float = 0.0, compute_wgrad: bool = True,
    ):
        V, _ = W_bf16.shape
        N = h.shape[0]
        kern_info = get_signed_bayes_bf16_ce_kernel(V) if (h.is_cuda and h.dtype == torch.bfloat16) else None

        if w_work is not None:
            w_work.wait()
        inv_w = 1.0 / w_mean.clamp(min=min_denom)
        ws.inv_n_buf.copy_(inv_w)
        b_conj_val = float(beta_conj) if (conj_tgt is not None and float(beta_conj) > 0.0) else 0.0
        ws.beta_conj_buf.fill_(b_conj_val)

        cands_i32 = cand_ids.to(torch.int32).contiguous()
        valid_cand_full = (cands_i32 >= 0) & (cands_i32 < V)
        gl_f = gate_logits.float()
        gl_masked = torch.cat([gl_f[:, :1], torch.where(valid_cand_full, gl_f[:, 1:], -1e9)], dim=-1)
        log_pi_full = F.log_softmax(gl_masked, dim=-1).contiguous()
        dv_full = delta_veto.float().contiguous()

        chunk = ws.chunk
        gh = torch.empty_like(h)
        g_gate = torch.empty((N, 9), dtype=torch.float32, device=h.device)
        g_veto = torch.empty((N, 8), dtype=torch.float32, device=h.device)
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
                        log_pi_full[i:i + m],
                        dv_full[i:i + m],
                        cands_i32[i:i + m],
                        tgt[i:i + m],
                        ct_c,
                        w[i:i + m],
                        a_mask[i:i + m],
                        ws.inv_n_buf,
                        ws.beta_conj_buf,
                        g_gate[i:i + m],
                        g_veto[i:i + m],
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
                lpc = log_pi_full[i:i + m]
                dvc = dv_full[i:i + m]
                cc = cands_i32[i:i + m].long()

                valid_t = (tc >= 0) & (tc < V)
                tc_safe = tc.clamp(min=0, max=V - 1)
                wc_eff = torch.where(valid_t, wc, torch.zeros_like(wc))
                ac_eff = torch.where(valid_t, ac, torch.zeros_like(ac))

                # Apply signed veto at distinct valid candidate slots
                lf = buf_c.float()
                valid_c = (cc >= 0) & (cc < V)
                cc_safe = cc.clamp(min=0, max=V - 1)
                dv_masked = torch.where(valid_c, dvc, torch.zeros_like(dvc))
                lf.scatter_add_(1, cc_safe, dv_masked)
                if buf_c.dtype == torch.bfloat16:
                    lf = lf.to(torch.bfloat16).float()

                logp_vocab = F.log_softmax(lf, dim=-1)
                log_p_vy = logp_vocab.gather(1, tc_safe[:, None])[:, 0]
                u0 = lpc[:, 0:1] + log_p_vy[:, None]
                hit_c = valid_c & (cc == tc_safe[:, None])
                uk = torch.where(hit_c, lpc[:, 1:], torch.full_like(lpc[:, 1:], -float("inf")))
                u_all = torch.cat([u0, uk], dim=-1)
                log_p_tot = torch.logsumexp(u_all, dim=-1)
                nll_tot = -log_p_tot

                resp = torch.exp(u_all - log_p_tot[:, None])
                r0 = resp[:, 0]

                if b_conj_val > 0.0:
                    has_c = valid_t & (ct_c >= 0) & (ct_c < V) & (ct_c != tc)
                    ct_safe = ct_c.clamp(min=0, max=V - 1)
                    nll_c = -logp_vocab.gather(1, ct_safe[:, None])[:, 0]
                    b_row = torch.where(has_c, torch.full_like(wc_eff, b_conj_val), torch.zeros_like(wc_eff))
                else:
                    ct_safe = tc_safe
                    nll_c = torch.zeros_like(nll_tot)
                    b_row = torch.zeros_like(wc_eff)

                nll_eff = (1.0 - b_row) * nll_tot + b_row * nll_c
                loss = loss + (nll_eff * wc_eff).sum()
                a_nll = a_nll + (nll_tot * ac_eff).sum()

                base_s = wc_eff * inv_w
                g_scale = base_s * (1.0 - b_row)
                g_gate[i:i + m] = g_scale[:, None] * (lpc.exp() - resp)

                tgt_sub = base_s * (1.0 - b_row) * r0
                conj_sub = base_s * b_row
                scale_vocab = tgt_sub + conj_sub

                p_vocab = logp_vocab.exp()
                gz = scale_vocab[:, None] * p_vocab
                gz.scatter_add_(1, tc_safe[:, None], -tgt_sub[:, None])
                if b_conj_val > 0.0:
                    gz.scatter_add_(1, ct_safe[:, None], -conj_sub[:, None])

                gv_chunk = gz.gather(1, cc_safe)
                g_veto[i:i + m] = torch.where(valid_c, gv_chunk, torch.zeros_like(gv_chunk))
                buf_c.copy_(gz.to(buf_c.dtype))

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
        ctx.save_for_backward(gh, g_gate, g_veto)
        return loss * inv_w

    @staticmethod
    def backward(ctx, go):
        gh, g_gate, g_veto = ctx.saved_tensors
        go_f = go.float()
        return (
            gh * go.to(gh.dtype),
            None,
            g_gate * go_f,
            g_veto * go_f,
            None,
            None, None, None, None, None, None,
            None, None, None, None, None, None, None,
        )


def verify_signed_bayes_bf16_ce(vocab: int, hidden: int, device: torch.device) -> bool:
    """Pre-training numerical verification of `FusedSignedBayesBF16CE` (gradients on h, W, gate, veto)."""
    gen = torch.Generator(device=device).manual_seed(54321)
    N = 256
    dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    h = (torch.randn((N, hidden), generator=gen, device=device, dtype=dt) * 0.5)
    W = (torch.randn((vocab, hidden), generator=gen, device=device, dtype=dt) * 0.05)
    gate = (torch.randn((N, 9), generator=gen, device=device, dtype=torch.float32) * 0.8)
    veto = -torch.rand((N, 8), generator=gen, device=device, dtype=torch.float32) * 4.0
    # Build distinct candidates per row
    base_c = torch.randint(0, vocab - 16, (N, 1), generator=gen, device=device, dtype=torch.int32)
    cands = base_c + torch.arange(8, device=device, dtype=torch.int32)[None, :]
    cands[::5, 4:] = -1
    tgt = torch.randint(0, vocab, (N,), generator=gen, device=device, dtype=torch.long)
    tgt[1::3] = cands[1::3, 0].long()
    tgt[2::5] = cands[2::5, 2].long()
    w = torch.rand((N,), generator=gen, device=device, dtype=torch.float32)
    w[:16] = 0.0
    a_mask = (torch.rand((N,), generator=gen, device=device, dtype=torch.float32) > 0.5).float()
    w_mean = w.sum()
    ws = DenseBF16CEWorkspace(128, vocab, hidden, device, world=1)

    h1 = h.detach().clone().requires_grad_(True)
    g1 = gate.detach().clone().requires_grad_(True)
    v1 = veto.detach().clone().requires_grad_(True)
    stats = [torch.zeros((), device=device), torch.zeros((), device=device)]
    loss1 = FusedSignedBayesBF16CE.apply(
        h1, W, g1, v1, cands, tgt, w, a_mask, w_mean, None, 1.0, ws, None, None, stats,
        None, 0.0, True,
    )
    loss1.backward()

    h2 = h.detach().float().clone().requires_grad_(True)
    W2 = W.detach().float().clone().requires_grad_(True)
    g2 = gate.detach().clone().requires_grad_(True)
    v2 = veto.detach().clone().requires_grad_(True)
    z = h2 @ W2.t()
    cc = cands.long()
    vc = (cc >= 0) & (cc < vocab)
    z_mod = z.scatter_add(1, cc.clamp(min=0), torch.where(vc, v2, torch.zeros_like(v2)))
    if dt == torch.bfloat16:
        z_mod = z_mod + (z_mod.to(torch.bfloat16).float() - z_mod).detach()
    logp_v = F.log_softmax(z_mod, dim=-1)
    g2_m = torch.cat([g2[:, :1], torch.where(vc, g2[:, 1:], -1e9)], dim=-1)
    lpc = F.log_softmax(g2_m, dim=-1)
    u0 = lpc[:, 0:1] + logp_v.gather(1, tgt[:, None])
    uk = torch.where(vc & (cc == tgt[:, None]), lpc[:, 1:], torch.full_like(lpc[:, 1:], -float("inf")))
    nll2 = -torch.logsumexp(torch.cat([u0, uk], dim=-1), dim=-1)
    loss2 = (nll2 * w).sum() / w_mean.clamp(min=1.0)
    loss2.backward()

    l_err = abs(float(loss1.item()) - float(loss2.item()))
    gh_rel = float((h1.grad.float() - h2.grad).norm() / h2.grad.norm().clamp(min=1e-8))
    gw_rel = float((ws.gW_fp32 - W2.grad).norm() / W2.grad.norm().clamp(min=1e-8))
    gg_rel = float((g1.grad - g2.grad).norm() / g2.grad.norm().clamp(min=1e-8))
    gv_rel = float((v1.grad - v2.grad).norm() / v2.grad.norm().clamp(min=1e-8))
    return bool(l_err < 2e-2 and gh_rel < 3e-2 and gw_rel < 3e-2 and gg_rel < 2e-2 and gv_rel < 3e-2)

