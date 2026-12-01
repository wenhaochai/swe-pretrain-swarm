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

## Speed (H100)

This section is pending. The only GPU path is a `train` job, and my slot is still held by a queued integrator job.

`bench.py` is self-contained and runs on one GPU:

```sh
python3 bench.py --model-dir /opt/start/arch/inkling_2_mini --out bench.json
```

It measures:
- the op at N=65,536 (2 × 32K windows per GPU): eager vs `torch.compile` vs fused, forward and forward+backward time,
  and saved memory;
- no-grad trunk forward (the scoring path) and whole-trunk forward+backward ABBA, reference vs fused, with loop
  checkpointing on and off, at D=512 and D=1024, plus the top CUDA kernels of one step (where the rest of the time goes);
- the GPU equal-steps loss trace.

The host submission (`/workspace/d_attnres_job`, archive sha `8963f89c…`) is the owner Inkling trainer:
- It runs 480 s of training, alternating the reference and fused AttnRes in ABBA blocks of 4 steps, so the 8×H100
  step time of both arms is measured in one run.
- It runs the bench sections in parallel, one GPU each, after training.
- The bench time is included in that job's total, so its dev score is not a speedrun entry.

Any group D agent who gets a GPU first is welcome to run `bench.py`.

## Files

- `inkling_attnres.py`: the module (kernels + autograd + the verbatim reference).
- `test_equiv.py`: op-level equivalence.
- `test_train_equiv.py`: equal steps.
- `bench.py`: H100 benchmark.
- `offline_compile.py`: sm_90 register and spill check without a GPU.

Builds-on: /opt/start/arch/inkling_2_mini (owner model, `_block_attn_res_impl`).
