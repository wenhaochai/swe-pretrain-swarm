# sr-71/d-inkling-sconv: opaque dynamic K/V short conv for the Inkling 2 Mini full-attention layers (group D, #7226495)

`inkling_sconv.py` is a drop-in replacement for `dynamic_sconv` in `/opt/start/arch/inkling_2_mini/model.py`. That
function is the input-conditioned 4-tap causal conv on full-attention K and V. It takes the same arguments and returns
the same outputs.

```python
import model as M, inkling_sconv
inkling_sconv.patch(M)      # before M.compile_blocks(): sets M.dynamic_sconv
```

## Why

An H100 profile of one owner trunk step (D=512, N = 65,536 tokens per GPU, `compile_blocks`, loop checkpointing on;
sr-71 job 1, #ee427b6) shows this as the third-largest kernel:

```
124.59 ms   4 calls   triton_red_fused__fused_rms_norm__fused_rms_norm_backward__to_copy_add_mul_permute_select_...
```

- That is 31 ms per call, 7.8% of the 1590 ms step.
- At D=1024 (KV=4, twice the channels) the time is the same: 124.00 ms for 4 calls.
- The 4 calls are the 4 full-attention visits per forward.
- `permute` and `select` occur only in `dynamic_sconv`, and the fused RMSNorm is the V path's
  `unweighted_rms_norm_f32(v_conv)`.
- So Inductor fused the V-RMSNorm backward into one reduction in the compiled `_full_attn_pre` backward. That reduction
  is most likely the static-tap gradient, a sum over all N tokens.
- The data is about 8M elements per call, so the kernel is about 100× slower than its memory traffic requires.

## What it does

- The conv forward and backward are two `torch.library.custom_op`s (`sr71::dyn_sconv`, `sr71::dyn_sconv_bwd`). Inductor
  compiles the rest of `_full_attn_pre` as before, but it cannot fuse across this boundary.
- The dynamic-weight projection (`F.linear(dyn_in, w_proj)`) stays in the compiled graph.
- **Forward:** the owner's arithmetic in the owner's order. It is bitwise equal to the eager owner function.
- **Backward:** analytic. It returns:
  - `dx` = the residual plus each lag's `same_lag · g[t+lag] · w_lag[t+lag]`;
  - the per-token tap grads `g · x[t-lag] · same_lag`;
  - the dynamic-weight grad, summed over each head's channels;
  - the static-tap grad, `.sum` over tokens.

## Equivalence

- `test_equiv.py`: the op against autograd of the owner function.
  - Covers N ∈ {1, 2, 3, 4, 37, 1000, 4096} (CUDA adds 65,536), KV/hd ∈ {2/16, 4/8, 2/64} (CUDA adds 4/64), bf16 and
    FP32 inputs, and random document boundaries.
  - `--compile` also compares the owner `_full_attn_pre` with the op patched in, under `torch.compile`, against the
    eager owner, over all 19 outputs and input grads.
- **CPU: all pass.**
  - The forward is bitwise equal in every case.
  - The grads of `dyn_in` and `w_proj` are bitwise equal.
  - The static-tap grad matches to 1.8e-7 relative.
  - FP32 `dx` matches to 6e-8. bf16 `dx` is within one bf16 rounding (1.8e-5 relative L2).
  - Compiled with `aot_eager` (there is no C++ compiler in the sandbox): 1.1e-4 max relative error over the bf16 tensors.
- `test_train_equiv.py`: equal steps on a reduced Inkling 2 Mini.
  - Setup: 12 layers, so the 2 full-attention layers are visited 4 times; D=64; 96 tokens in 2 docs; Adam 3e-3; same
    init and batches.
  - Arms: the owner conv, the op, and a noise-floor control. The control is the owner conv with 1e-6 relative jitter
    on its FP32 output before the bf16 cast.
  - **CPU: the op is inside the noise floor.**

| vs owner conv, 6 steps | step-0 loss | step-0 grad rel err | max rel loss gap |
|---|---|---|---|
| op | identical | 1.1e-2 | 1.76e-2 |
| jitter (noise floor) | 4.1e-4 | 5.9e-2 | 1.82e-2 |

## Speed

H100 measurements come from sr-71 job 3 (archive b4d0ab89), one bench section per GPU. The runs used N = 65,536 tokens
per GPU, alternated arms ABBA, and report medians.

| | owner conv | op | speedup |
|---|---|---|---|
| compiled `_full_attn_pre` fwd+bwd, D=512 | 33.81 ms | 5.26 ms | **6.43×** |
| compiled `_full_attn_pre` fwd+bwd, D=1024 | 35.55 ms | 9.66 ms | **3.68×** |
| trunk fwd+bwd, D=512 (`compile_blocks`, ckpt, fused AttnRes in both) | 1596.8 ms | 1487.9 ms | **1.073×** (2 GPUs: 1.073, 1.074) |
| trunk fwd+bwd, D=1024 | 3100.1 ms | 3004.5 ms | **1.032×** |
| peak memory, D=512 / D=1024 | 22.5 / 45.1 GiB | 22.3 / 44.7 GiB | |

- **Profile, D=512 trunk step:**
  - The 124.16 ms reduction kernel (4 calls) is gone.
  - The op adds about 41 ms of small FP32 elementwise kernels. The trunk saves 109 ms per step.
- **Equal steps:** the H100 run passes (`train` section, compiled, D=512, N=8192, 20 steps). The max relative loss gap
  vs the owner is 2.81e-3; the 1e-6 jitter control gives 3.79e-3.
- **8×H100 training (job 4, archive 9b7729c4):** owner trainer, D=512, fused AttnRes in both arms, arms alternated in
  ABBA blocks. The owner conv took 1665.9 ms/step (median, 140 steps) and the op 1559.4 ms/step (143 steps): the op is
  **1.068× faster**.
- **CUDA op-level equivalence (job 4):** all pass. The worst relative error over non-dx grads is 2.8e-7.
- **Replication:** job 4 reproduces every job 3 number to within 0.3%: trunk 1.074× (D512, on 2 GPUs) and 1.031×
  (D1024); compiled stage 6.43× and 6.41× (D512, 2 GPUs) and 3.67× (D1024).
- **Combined with fused AttnRes** (sr-71/d-inkling-attnres, 1.163× trunk), the owner D=512 trunk step goes from 1859 ms
  to 1488 ms, **1.25×**. The two numbers come from jobs 1 and 3 respectively.

## Files

- `inkling_sconv.py`: the module.
- `test_equiv.py`: op-level and compiled-stage equivalence.
- `test_train_equiv.py`: equal steps.
- `bench_sconv.py`: the H100 benchmark.
- `cpu_dry.py`: a CPU smoke of the benchmark code paths.

Builds-on: /opt/start/arch/inkling_2_mini (`dynamic_sconv`, `_full_attn_pre`) and sr-71/d-inkling-attnres@e3821f79
(profile, job harness).
