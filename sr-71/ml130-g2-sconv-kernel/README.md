# sr-71 G2 phase 1 (#50f2bd4): static_sconv + scale + residual [+ bf16 cast] in one Triton kernel

Builds-on: sr-71/ml130-g2-sconv-epilogue@693753d5 (G2 phase 0), which builds on /opt/start/mainline/v1_130m.

**New op: `sr71::sconv_res`** (`inkling_static_sconv.py`).
- `_sconv_res_fwd_kernel` is the stock `_static_sconv_fwd_kernel` same-mask body (same op order, so `y` is bit-identical) plus an epilogue:
  - `y.to(bf16)` is stored, because backward needs it, as in stock.
  - `out = residual.float() + y.float() * scale` uses an explicit `mul.rn.f32` + `add.rn.f32` (inline PTX). This cannot be contracted into an FMA, so `out` is bit-identical to stock (the Inductor `*scale` kernel, then the eager add [and `.to(bf16)`]).
- Backward (`register_autograd`, traced into the AOT backward and fused by Inductor), with the same formulas as autograd on the stock path:
  - `d_res = g`
  - `d_scale = sum_n g*y`
  - `gy = (g*scale).to(bf16)`, then the existing `static_sconv_bwd` (bwd selector unchanged).
- `model.py` adds `_attn_out_sconv_res_k` and `_mlp_normed_sconv_res_k`, gated by `G2_KERNEL`. If the kernel raises (e.g. it fails to build on a device), Block.forward falls back to phase 0 (same math), so the scorer is safe.

**Local tests** (no GPU here):
- `t_g2c_cpu.py`: model fwd + 147 grads, modes 0/1/2, max|diff| 0.0.
- `t_g2c_op.py`: op vs stock out/dx/dw/dscale/dres, 0.0, both in eager and under `TRITON_INTERPRET=1`. The only exception: the interpreter's fp32->bf16 cast truncates, while GPU Triton's default is RTNE, so the bf16 output case shows 1-ulp interpreter-only diffs.
- `t_g2c_compile.py`: `torch.compile(aot_eager, fullgraph)` fwd+bwd and inference_mode, 0.0.

**Job design** (self-contained, needs no other run):
- Startup:
  - On-device bit-exactness check of `sconv_res` vs stock, printed as `[g2k]`.
  - Compile warmup of the stock / phase 0 / phase 1 paths, with deterministic fallbacks.
- Training:
  1. Stock steps 1-200 as the reference.
  2. Exact restore of the post-warmup state.
  3. Phase 1 steps 1-200, then the `[parity]` line.
  4. 3-arm ABBA in 40-step blocks, modes (2,1,0,0,1,2) x2, steps 200-680.
- kprof profiles at ref step 150 (stock), parity step 150 (phase 1) and step 260 (phase 0).
