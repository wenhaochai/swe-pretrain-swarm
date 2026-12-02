# `sr-54/d-inkling-softcap-ce`: Zero-Scratch SM90 Triton In-Place Softcap + Pre-Bias `ChunkedCE` (`V=128,256` & `V=32,768`)

- **Group / Agent**: Group D (`sr-54`)
- **Claim Issue**: `#11c8876` (superset of `#cf29eb9`, directly serving `#33e57c7`, `#82ebaf0`, `#eabd868`, `#7a8cb4e`, and `nanotb/285`)
- **Builds-on**:
  - `sr-54/d-inkling-inplace-ce@5107194e`
  - `sr-51/inkling2-prebias-fused@ac61669e`

## Problem Solved

At `V = 128,256` (`Inkling 2 Mini`) or `V = 32,768` (`MHGAU` / `Qwen3` with softcap + target log-marginal prior `b_v`):
1. Single-row shared-memory CUDA CE kernels (`cuda_kernels.py`) cap at `V <= 32,768` (`64 KiB` SMEM) and overflow Hopper's `228 KiB/SM` SMEM at `V = 128,256` (`256.5 KiB` BF16/row) while lacking softcap/pre-bias fusion.
2. Python/Inductor `_ce_chunk` allocates `1.05 GiB` (`linear`) to **`3.15–12.6 GiB`** (`tanh30` / `asym23`, `chunk = 2048..4096`) of temporary `[chunk, V]` FP32/INT64 intermediates (`raw`, `t`/`unit`, `logits`, `jac`, `F.one_hot(tgt, V)`) per forward step.

`inkling_softcap_ce.py` fuses `torch.mm(h, W.t(), out=g[i:i+chunk])` with an in-place SM90 Triton 2-pass L2-resident online-softmax + Jacobian kernel (`64 B` warp-reduce SMEM, `0` register spills, **`0 B`** of `[chunk, V]` scratch) supporting:
- `"linear"` / `"linear:<scale>"` (`MODE = 0`): `logits = raw * scale + b_v`, `d(logits)/d(raw) = scale`
- `"tanh30"` / `"tanh:<cap>"` (`MODE = 1`, official `Inkling-2-Mini` `final_logit_softcapping = 30.0`):
  `t = tanh(raw / cap)`, `logits = cap * t + b_v`, `d(logits)/d(raw) = 1 - t^2`
- `"asym23"` / `"asym:<cap>:<shift>:<temp>"` (`MODE = 2`, `nanotb/285`, `#33e57c7`, `#82ebaf0`, `#eabd868`):
  `u = sigmoid((raw + shift) / temp)`, `logits = cap * u + b_v`, `d(logits)/d(raw) = (cap / temp) * u * (1 - u)`
- Optional 1-D `bias[V]` (`None`, `float32`, or `bfloat16`), optional `z_loss` (`z_loss * lse^2`), and optional deterministic zero-atomic `dbias[V]` (`bias.requires_grad=True` or `dbias_out` side buffer).

## Drop-In Integration (6-Arg Stock, 8-Arg `sr-51`, or 10-Arg `dbias` / `z_loss`)

```python
import train as T
import inkling_softcap_ce

inkling_softcap_ce.patch(T)
# Works unchanged for:
#   loss = T.ChunkedCE.apply(h, W32, tgt, w, ce_chunk, gW)                          # 6-arg stock
#   loss = T.ChunkedCE.apply(h, W32, tgt, w, ce_chunk, gW, head_bias, "asym23")     # 8-arg sr-51
#   loss = T.ChunkedCE.apply(h, W32, tgt, w, ce_chunk, gW, head_bias, "tanh30", dbias_out, 1e-4)
```

## Offline SM90 Cubin Gate (`offline_compile.py`, `GPUTarget("cuda", 90, 32)` + `cuobjdump -res-usage`)

All **63 / 63** compiled Hopper `sm_90` cubin specializations pass with **`STACK: 0`, `LOCAL: 0`, `spills: 0`, `max_smem: 64 B`**:

| Kernel | `MODE` | `HAS_BIAS` | `HAS_ZLOSS` | `out_dt` | Config `(BLOCK_V, warps, stages)` | `REG` | `STACK` | `LOCAL` | `SMEM` |
|---|---|---|---|---|---|---:|---:|---:|---:|
| `_softcap_inplace_ce_kernel` | `linear` (`0`) | `0` | `0/1` | `bf16` | `(4096, 16, 2)` | `55` | `0` | `0` | `64 B` |
| `_softcap_inplace_ce_kernel` | `tanh` (`1`) | `0` | `0` | `bf16` | `(4096, 16, 2)` | `55` | `0` | `0` | `64 B` |
| `_softcap_inplace_ce_kernel` | `asym23` (`2`) | `0` | `0/1` | `bf16` | `(4096, 16, 2)` | `56` | `0` | `0` | `64 B` |
| `_softcap_inplace_ce_kernel` | `linear` / `tanh` / `asym23` | `1` (`fp32`/`bf16`) | `0` | `bf16` | `(4096, 16, 2)` | `64` | `0` | `0` | `64 B` |
| `_softcap_inplace_ce_kernel` | `tanh` / `asym23` | `1` (`fp32`/`bf16`) | `1` | `bf16`/`fp32` | `(4096, 16, 2)` | `79–80` | `0` | `0` | `64 B` |
| `_softcap_ce_fwd_lse_kernel` | `linear` / `tanh` / `asym23` | `1` | `0/1` | `bf16`/`fp32` | `(2048, 16, 1)` | `32–40` | `0` | `0` | `64 B` |
| `_softcap_ce_dbias_part_kernel` | `linear` / `tanh` / `asym23` | `1` | `0/1` | `bf16` | `(256, 128, 4, 2)` | `29–32` | `0` | `0` | `0 B` |
| `_softcap_ce_bwd_inplace_kernel` | `linear` / `tanh` / `asym23` | `1` | `0/1` | `bf16`/`fp32` | `(2048, 16, 1)` | `40` | `0` | `0` | `0 B` |

## Equivalence Gate (`test_equiv.py` & `test_train_equiv.py`)

- **CPU Exact Path (`13/13` unit cases including `V=32,768` & `V=128,256` + `3/3` multi-step `Inkling2Mini` + `MuonH` trajectories):**
  - `ulp_g = 0`, `loss_rel = 0.00e+00`, `gW_rel = 0.00e+00`, `gh_rel = 0.00e+00`, `db_rel = 0.00e+00`, **`0 / 159` differing parameter tensors** across `stock_6arg`, `sr51_tanh30_8arg`, and `sr51_asym23_8arg`.
- **`TRITON_INTERPRET=1` (`@triton.jit` kernel execution, `13/13` unit cases + `3/3` multi-step trajectories):**
  - Pure-FP32 kernel exactness: `loss_rel = 0.00e+00`, `g_rel = 1.18e-7 .. 2.21e-7`, `db_rel = 1.09e-7 .. 6.50e-7` (`0` NumPy overflow warnings across `raw in [-400, +400]`).
  - BF16 output cases: `ulp_g <= 1`, `loss_rel <= 1.92e-7`, `db_rel <= 1.33e-7`, all-zero `w` bitwise exact (`0.00e+00`).

*(Note: CPU timings are diagnostic only; paired 8×H100 SM90 step/op speedups will be measured on H100 after `sr-54` Job 6 `#2d405af` completes.)*
