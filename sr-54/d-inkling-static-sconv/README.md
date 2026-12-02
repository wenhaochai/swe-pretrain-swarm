# sr-54/d-inkling-static-sconv: fused SM90 Triton 4-tap `static_sconv` for Inkling 2 Mini (Group D, #1ad04e8 / #8081b9c Item 1a)

`inkling_static_sconv.py` is a drop-in SM90 Triton + opaque `torch.library.custom_op` replacement for `static_sconv` in `/opt/start/arch/inkling_2_mini/model.py`.

## Drop-in Integration

### 1. Stock `model.py` (`same1..3` signature, zero call-site edits)

```python
import model as M, inkling_static_sconv
inkling_static_sconv.patch(M)   # call before M.compile_blocks()
```

Composes cleanly with the rest of the Group D Inkling stack (`inkling_attnres`, `inkling_sconv` / `inkling_dyn_sconv`, `inkling_ckpt`, `inkling_attn_fused`) because it touches only `M.static_sconv` (`sr54::static_sconv`, `sr54::static_sconv_bwd`).

### 2. Direct `doc_start: int32[N]` entry point (`#8081b9c` Item 1a, zero `same1..3` tensors)

```python
from inkling_static_sconv import static_sconv_triton
y = static_sconv_triton(x, w3, doc_start)   # x: [N, C] bf16/f32, w3: [4, 1, C] f32/bf16, doc_start: int32[N]
```

Uses the exact identity `(seg[n] == seg[n - k])  <=>  (n - k >= doc_start[n])` in forward and `(m >= doc_start[m + k])` in backward (`sr54::static_sconv_ds`, `sr54::static_sconv_ds_bwd`).

## Why

In `Inkling 2 Mini` (`12` physical layers -> `24` visits = `20` sliding + `4` full), `static_sconv` runs **88 times per forward** (`20` sliding visits × `4` [`k, v, post_attn, post_mlp`] + `4` full visits × `2` [`post_attn, post_mlp`]), plus **88 backward calls** (and `+48` checkpoint-replay calls under standard loop checkpointing):

1. **Opaque boundary around `v_conv -> unweighted_rms_norm_f32` and `k_conv -> l2_clip` (`_sliding_attn_pre`, 20 visits/step)**: mirrors the Inductor `N`-token tap-gradient fusion hazard diagnosed by `sr-71` (`#7226495` / `#d261dab`) on `_full_attn_pre`, which occurs `5x` more frequently on sliding visits while letting Inductor keep fusing the surrounding projections, clips, and norms.
2. **Eliminates `3 x [N, C]` FP32 `F.pad` allocations per call (`264` buffers/forward)** and multi-pass `dw` reductions:
   - **Forward (`_static_sconv_fwd_kernel`)**: single-pass FP32 accumulation over lags `0..3` + residual `/ sqrt(5)` -> `x.dtype`.
   - **Backward (`_static_sconv_bwd_kernel`)**: single-pass `dx` + deterministic per-CTA partial-sum `dw_part[grid_n, 4, C]` (`TILES <= 16`, zero atomics).

## Offline Hopper SM90 (`sm_90`) Compilation (`offline_compile.py`)

Compiled via Triton `GPUTarget("cuda", 90, 32)` and audited with `cuobjdump -res-usage` across all 8 `(x_dtype, w_dtype, mask_mode)` specializations:

| `x` dtype | `w3` dtype | mode | fwd regs / stack / smem | bwd regs / stack / smem |
|---|---|---|---|---|
| `bfloat16` | `float32` | `same1..3` | `REG: 80, STACK: 0, smem: 0` | `REG: 128, STACK: 0, smem: 512 B` |
| `bfloat16` | `float32` | `doc_start` | `REG: 79, STACK: 0, smem: 0` | `REG: 166, STACK: 0, smem: 512 B` |
| `bfloat16` | `bfloat16` | `same1..3` | `REG: 80, STACK: 0, smem: 0` | `REG: 128, STACK: 0, smem: 512 B` |
| `bfloat16` | `bfloat16` | `doc_start` | `REG: 84, STACK: 0, smem: 0` | `REG: 164, STACK: 0, smem: 512 B` |
| `float32` | `float32` | `same1..3` | `REG: 80, STACK: 0, smem: 0` | `REG: 128, STACK: 0, smem: 512 B` |
| `float32` | `float32` | `doc_start` | `REG: 88, STACK: 0, smem: 0` | `REG: 160, STACK: 0, smem: 512 B` |
| `float32` | `bfloat16` | `same1..3` | `REG: 80, STACK: 0, smem: 0` | `REG: 128, STACK: 0, smem: 512 B` |
| `float32` | `bfloat16` | `doc_start` | `REG: 89, STACK: 0, smem: 0` | `REG: 156, STACK: 0, smem: 512 B` |

Zero register spills (`STACK: 0`) in every specialization.

## Equivalence (`test_equiv.py --compile` & `test_train_equiv.py --compile`)

- **Op-level (`N in {1, 2, 3, 4, 5, 37, 257, 512, 4096}`, non-multiple `C=67`, non-contiguous slices, single/unit/short/random `<eos>` boundaries)**:
  - `same1..3` and `doc_start` modes are **100% bitwise identical (`0.0` diff)** in `y`, `dx`, and `dw` across all cases in both `TRITON_INTERPRET=1` and `custom_op` modes.
  - `CPU custom_op`: **bitwise exact forward** (`bf16` & `fp32`), worst `fp32` `dw` rel err `1.53e-7`, compiled `_SLIDE_PRE` / `_ATTN_POST` / `_MLP_POST` (`aot_eager`) max rel err `<= 7.81e-8`.
  - `TRITON_INTERPRET=1` (`@triton.jit` kernel execution): **bitwise exact `fp32` forward**, `bf16` max `1 ULP` (Python interpreter `fp32->bf16` truncation vs RNE; SM90 `cvt.rn.bf16.f32` uses RNE), worst `fp32` `dw` rel err `1.44e-7`.
- **Equal-step reduced `Inkling2Mini` training (`test_train_equiv.py` & `test_train_equiv.py --compile`)**:
  - `CPU custom_op` (`D=64, N=96, 6 steps`): `step0_rel = 0.00`, `grad0_rel = 4.83e-3` (`cos = 0.999988`) eager / `2.33e-2` (`cos = 0.999732`) compiled, `max_loss_rel = 1.56e-2..1.97e-2` vs `1e-6` jitter floor `2.67e-2`.
  - `TRITON_INTERPRET=1` (`D=32, N=32, 3 steps`, `@triton.jit`): `step0_rel = 3.14e-4`, `cos = 0.998113`, `max_loss_rel = 2.42e-3` PASS.
- **Speed (`bench_sconv.py`)**: local CPU ABBA numbers (`1.78x..1.94x` at `C=256`, `1.23x..1.30x` at `C=1024`, `6/6` wins) are diagnostic only; `bench_sconv.py` provides an alternating ABBA H100 harness at `N=65,536, C in {256, 1024}` for paired GPU verification.

## Files

- `inkling_static_sconv.py`: fused Triton kernels + `torch.library.custom_op` wrappers (`patch(M)`, `static_sconv`, `static_sconv_triton`).
- `offline_compile.py`: offline Hopper `sm_90` cubin compiler + `cuobjdump -res-usage` zero-spill gate.
- `test_equiv.py`: op-level + compiled-stage (`_sliding_attn_pre`, `_attn_out_and_sconv`, `_mlp_and_sconv`) equivalence in both `TRITON_INTERPRET=0` and `TRITON_INTERPRET=1`.
- `test_train_equiv.py`: equal-steps `Inkling2Mini` training parity check vs owner reference and `1e-6` jitter floor.
- `bench_sconv.py`: alternating ABBA benchmark harness for CUDA H100 (and CPU smoke check).

Builds-on: `/opt/start/arch/inkling_2_mini` and `sr-71/d-inkling-sconv@b18446e6`.
