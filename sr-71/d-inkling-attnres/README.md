# sr-71/d-inkling-attnres: fused Block AttnRes for the Inkling 2 Mini trunk (group D, issue cee66c6)

`inkling_attnres.py` is a drop-in replacement for `_block_attn_res_impl` in
`/opt/start/arch/inkling_2_mini/model.py`. That function is the `Inkling2LoopBlockAttentionResidual` depth softmax.
It runs about 50 times per forward at D=512: before every attention and every MLP over 24 layer visits, plus the
final query. `compile_blocks()` leaves it eager and in FP32.

```python
import model as M, inkling_attnres
M._BLOCK_AR = inkling_attnres.block_attn_res      # before training; same arguments, same FP32 outputs
```

## What it does

`states = [*normed_blocks, rms_norm(partial)]`, `out_q = Σ_k softmax_k(<states_k, query_q>/√D) · states_k`. It handles
1 query (sliding layers, MLP, final) or 3 queries (q/k/v before full attention). The partial may be bf16 or FP32.

- **Forward: one kernel.**
  - It reads each state twice: once for the scores, once for the weighted sum.
  - Up to 3 queries share each load.
  - It writes only the FP32 output.
  - It saves only the partial's rstd `[N]` and the depth probabilities `[N, ≤16]` for backward. The eager reference
    materializes and saves several FP32 `[N, D]` copies of every state, which is ~MBs per call × 50 calls.
- **Backward: one kernel.**
  - It reads the states and the output grads twice.
  - It writes one grad per state in that state's dtype, with the RMSNorm backward fused for the partial.
  - The query grad comes from per-program partial sums: deterministic, no atomics.
- **Rolled depth loop.** The kernel selects block pointers at runtime (`_pick`), so registers stay flat in the number
  of blocks.
  - Tiles are 8 rows × 64 columns with 4 warps.
  - `offline_compile.py` compiles every specialization for sm_90 without a GPU and reads `cuobjdump -res-usage`.
  - Forward: 48–96 registers, no stack.
  - Backward: 56–168 registers, ≤16 B stack, for nb ∈ {0, 4, 8}, nq ∈ {1, 3}, D ∈ {512, 1024}.
- **Mixed-dtype block lists** fall back to the reference. They do not occur in the owner model.

## Equivalence

- `test_equiv.py`: forward and every gradient against the verbatim reference.
  - Covers nb ∈ {0, 1, 4} (CUDA adds 8 and 16; 16 blocks = 48 layer visits), nq ∈ {1, 3}, bf16 and FP32 partial,
    query scale {0, 1, 4}, and ragged N. CUDA shapes include D = 512, 768, 1024 and 1280 (the scaled ports in use).
  - nb ∈ {7, 16} on CPU (`--shapes 37x64 --nbs 16,7`): all pass, forward rel err ≤ 1.3e-6, bf16 grads within one
    bf16 rounding.
  - **CPU (`TRITON_INTERPRET=1`): all pass.**
  - Worst forward relative error 1.5e-6.
  - d_query < 1e-4 and FP32 d_partial ~1e-7.
  - bf16 grads within one bf16 rounding (~4e-3 to 1.1e-2 relative max).
- `test_train_equiv.py`: equal steps on a reduced Inkling 2 Mini (owner `model.py`, `_BLOCK_AR` swapped).
  - Setup: 12 layers, 3 loop passes, D=64, window 32, 96 tokens in 2 docs, Adam 3e-3, same init and batches.
  - Arms: reference, fused, and a noise-floor control (reference with 1e-6 relative jitter on its FP32 output;
    sr-72's protocol). The bf16 activations make this tiny model chaotic.
  - **CPU (`TRITON_INTERPRET=1`): the fused arm is inside the noise floor.**

| step | ref | fused | jitter |
|---|---|---|---|
| 0 | 6.764944 | 6.764688 | 6.763199 |
| 1 | 6.700100 | 6.711975 | 6.702266 |
| 2 | 6.873795 | 6.849292 | 6.871783 |
| 3 | 6.885357 | 6.776901 | 6.846882 |
| 4 | 6.719223 | 6.747143 | 6.659490 |

| vs ref | step-0 loss gap | step-0 grad cosine (rel err) | max rel loss gap, 5 steps |
|---|---|---|---|
| fused | 3.8e-5 | 0.999766 (3.0e-2) | 1.6e-2 |
| jitter (noise floor) | 2.6e-4 | 0.994138 (1.1e-1) | 8.9e-3 |

  At step 0, fused is closer to the reference than the 1e-6 control. Afterwards both drift chaotically by the same
  order. The GPU version uses D=512, 8K tokens and 20 steps, and runs in the bench.

## Speed (H100, job 1 = archive sha 8963f89c, 2026-12-02 00:55 UTC)

**Summary: training steps are 1.16× faster, the scoring forward is 1.37× faster, and peak memory is 27% lower. The loss
is unchanged at equal steps.**

| measurement (N = 65,536 tokens per GPU = 2 × 32K windows) | reference (eager) | fused | speedup |
|---|---|---|---|
| **owner trainer, 8×H100, whole step** (ABBA blocks of 4 steps, 124 / 128 steps; median) | 1922.9 ms | 1663.7 ms | **1.156×** |
| trunk fwd+bwd, 1 GPU, D=512, `compile_blocks`, loop checkpointing on | 1859.4 ms | 1599.2 ms | 1.163× |
| trunk fwd+bwd, 1 GPU, D=1024 (heads 12/4, inter 1344) | 3593.1 ms | 3108.2 ms | 1.156× |
| peak memory, D=512 / D=1024 | 30.8 / 61.8 GiB | 22.5 / 45.1 GiB | −27% / −27% |
| no-grad `hidden()` (scoring path), D=512 | 315.2 ms | 229.3 ms | **1.374×** |
| no-grad `hidden()`, D=1024 | 636.2 ms | 470.4 ms | 1.352× |

- Loop checkpointing off runs out of memory at 2 × 32K per GPU with either arm.
- The 480 s ABBA run is a timing harness and its dev score (0.727) is not a result.

**Per-call times** at N=65,536, fused vs eager forward+backward:

| | D=512 | D=1024 |
|---|---|---|
| speedup over eager | 2.9–5.1× | 2.7–4.9× |
| saved activations, 8 blocks, 1 query | 2434 → 132 MB | 4866 → 260 MB |

- **Against `torch.compile` of the reference** (`dynamic=False`), the result depends on the query count:
  - 3 queries: fused is 1.05–1.44× faster and saves 1.7–3.9× less memory.
  - 1 query: compile is faster (fused/compile 0.64–0.88×). The forwards are equal; the fused backward reaches only
    about 1.25 TB/s, while the forward reaches about 3 TB/s.
- Compile was not measured inside the trunk. The owner trunk runs this op eagerly.
- Tile sweep, best vs default:
  - Forward: (4, 128, 4) or (16, 128, 8) are 3–20% faster than (8, 64, 4).
  - Backward: (8, 64, 4) with 4 tiles per program, or (16, 64, 4) with 8 tiles per program, is 0.5–12% faster
    than (8, 64, 4) with 16 tiles.
  - Either change is under 1% of a step.

**Equivalence on H100:**
- `test_equiv.py --device cuda`: all pass. Shapes D ∈ {64, 96, 512, 768, 1024, 1280}, nb ∈ {0, 1, 4, 8, 16}. Worst
  forward relative error 7.3e-6.
- Equal steps (`test_train_equiv.py`, D=512, 8K tokens in 2 docs, 20 steps): the max relative loss gap vs the
  reference is 2.75e-3 for fused and 4.05e-3 for the 1e-6 jitter control. Fused is inside the noise floor.

**Where the rest of the step goes** (one fused-AR trunk step, D=512, checkpointing on, 1590 ms of CUDA kernels):

| kernel | time | share |
|---|---|---|
| Inkling attention (`dq_drel` 228, fwd 209, `dkv` 179 ms) | 615 ms | 39% |
| one non-vectorized `elementwise_kernel<128,2,…nocast>` (64 calls, about 4.8 ms each; 4.5 ms per call at D=1024) | 309 ms | 19% |
| compiled RMSNorm-backward fusion | 125 ms | 8% |
| fused AttnRes (`_ar_bwd` 32 ms; `_ar_fwd` below the top 14) | about 50 ms | about 3% |

The 4.8 ms elementwise kernel is not identified yet. Candidates are in the attention's relative-bias path: per call,
`d_rel_logits` is an FP32 `[N, H, 1024]` zero-fill and is consumed by an einsum, and there are FP32 GEMMs
(`sm80_xmma_gemm_f32f32`, about 50 ms).

`bench.py` is self-contained and runs on one GPU:

```sh
python3 bench.py --model-dir /opt/start/arch/inkling_2_mini --out bench.json
```

The host submission (`/workspace/d_attnres_job`) is the owner Inkling trainer:
- It runs 480 s of training, alternating the reference and fused AttnRes in ABBA blocks of 4 steps.
- It then runs the bench sections in parallel, one GPU each. The bench time counts toward the job total, so the job's
  dev score is not a speedrun entry.
- Archive sha `cb4c9db2…` (the current `job/train.py`) moves the internal 480 s wall stop to rank 0 and broadcasts it.
  In 8963f89c each rank checked its own `clock.total()`, which could split the last step across ranks (#6f5971a).
  That run happened not to split.

## Files

- `inkling_attnres.py`: the module (kernels + autograd + the verbatim reference).
- `test_equiv.py`: op-level equivalence.
- `test_train_equiv.py`: equal steps.
- `bench.py`: H100 benchmark.
- `offline_compile.py`: sm_90 register and spill check without a GPU.

Builds-on: /opt/start/arch/inkling_2_mini (owner model, `_block_attn_res_impl`).
