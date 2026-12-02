# `inkling_inplace_ce` — Zero-Scratch SM90 Triton In-Place `ChunkedCE` (`sr-54`, Group D, `#cf29eb9`)

Drop-in Group D replacement for `/opt/start/arch/inkling_2_mini/train.py::_ce_chunk` and `ChunkedCE` at `V = 128,256` (and arbitrary `V`), eliminating all `[chunk, V]` temporary logit/probability/one-hot scratch buffers while preserving exact single-GEMM `gW` (`g.t() @ h`) and `gh` (`g @ W`) semantics.

- **Builds-on**: `sr-54/d-inkling-static-sconv@2d4ebbd3` (and audits `sr-56/inkling-stream-ce@bf6dac89`)
- **Pre-registration**: `git-bug` `#cf29eb9`

## Usage

```python
import train as T
import inkling_inplace_ce

inkling_inplace_ce.patch(T)  # sets T._ce_chunk, T._ce_chunk_c, and T.ChunkedCE
```

Or standalone:
- `inkling_inplace_ce.ce_chunk_inplace(h, W, tgt, w, inv_n, out)` — writes `torch.mm(h, W.t(), out=out)` directly into `g[i:i+chunk]` (`0 B` scratch `[chunk, V]` buffer) and overwrites `out` in place with `((softmax(logits) - one_hot(tgt)) * (w * inv_n)).to(out.dtype)`.
- `inkling_inplace_ce.InplaceChunkedCE.apply(h, W32, tgt, w, chunk, gW_out)` — full `autograd.Function` keeping exact single-GEMM `gW_out.copy_(g.t() @ h)` and `gh = g @ W`.

## Why It Avoids Both Prior CE Traps at `V = 128,256`

1. **SMEM ceiling trap**: At `V = 128,256`, a single FP32 row is `513 KiB` (`256.5 KiB` BF16), overflowing Hopper's `228 KiB` SMEM ceiling for single-CTA full-row SMEM softmax kernels. `_inplace_ce_kernel` streams each `256.5 KiB` BF16 row in `BLOCK_V = 4096` tiles (`num_warps = 16`, `4 CTAs/SM = 2048 thr/SM`, `64 B` SMEM, `REG: 56-58`, `STACK: 0`) so Pass 2 hits warm L2 while working at arbitrary `V`.
2. **`sr-56/inkling-stream-ce` BF16 accumulation trap**: Streaming per-chunk `gW += g_c.t() @ h_c` alters `g.t() @ h` BF16 rounding across chunk boundaries and diverged after 8 `MuonH` steps (`#288c5c4`). `InplaceChunkedCE` writes directly into preallocated `g[i:i+chunk]` and preserves the **exact single-GEMM** `gW_out.copy_(g.t() @ h)` and `gh = g @ W`.
3. **VRAM & HBM savings at `N = 65,536, chunk = 8,192, V = 128,256`**:
   - Eliminates `-2.10 GiB` `[chunk, V]` BF16 `mm` output scratch vs `torch.compile(_ce_chunk)` (`-23.1 GiB` vs eager `float()` + `exp()` + `int64/fp32 one_hot`).
   - Cuts per-step chunk HBM traffic from `67.2 GiB` (`mm` write + Inductor read + Inductor write) to `50.4 GiB` (`mm` write into `g` + 2-pass L2-warm in-place kernel).
   - Zero-weight rows (`w_r == 0.0`, e.g., cross-window masked or unweighted non-assistant tokens) skip both softmax passes and `exp()`, zeroing `out[row, :]` directly.

## Verification Gates (`ALL PASS`)

1. **`offline_compile.py`** (Hopper `sm_90` `triton.compile` + `cuobjdump -res-usage`):
   - All 16 `(out_dt, tgt_dt, w_dt, SMALL_256/LARGE_4096)` cubins compile with **`STACK: 0`** (`SMALL_256`: `REG: 26-28, smem: 16 B`; `LARGE_4096`: `REG: 56-58, smem: 64 B`).
2. **`test_equiv.py`**:
   - CPU path (`TRITON_INTERPRET=0`): **8/8 cases bitwise exact** (`exact=True`, `ulp_g = 0`, `loss_rel = 0.0`, `gW_rel = 0.0`, `gh_rel = 0.0`), including `single_masked_1x256`, `all_zero_65x513_c17`, both `sr-56` uneven-tail traps (`65x256_c17`, `257x4096_c64`), non-multiple `V=2053`, extreme dynamic range, and full `owner_vocab_257x128256`.
   - `@triton.jit` path (`TRITON_INTERPRET=1`): **7/7 cases PASS** (`ulp_g <= 1`, `loss_rel == 0.00e+00`, pure-FP32 kernel `f32_loss_rel = 0.00e+00`, `f32_g_rel = 3.83e-07`).
3. **`test_train_equiv.py`** (reduced `Inkling2Mini` + owner `MuonH` + `Adam` + uneven `ce_chunk=17` `[17, 17, 17, 13]`):
   - CPU path (8 steps): **`diff_tensors = 0/159`, `max_param_abs = 0.000e+00`, `max_loss_rel = 0.000e+00`** (`PASS`).
   - `TRITON_INTERPRET=1` (4 steps): **`max_loss_rel = 1.756e-03`** (`PASS`).
4. **`bench_ce.py`** (CPU allocation diagnostic at `N=257, D=64, V=128,256, chunk=128`, 6 ABBA pairs; local CPU numbers are diagnostic only, not H100 speed claims):
   - Cumulative positive CPU allocations: **`1,351.6 MiB -> 408.6 MiB (-69.8%)`**, median paired CPU diagnostic speedup `1.44x (6/6 wins)`. Ready for H100 `N=65,536, D=1024, V=128,256, chunk=8,192` peak-VRAM & ABBA benchmark.
