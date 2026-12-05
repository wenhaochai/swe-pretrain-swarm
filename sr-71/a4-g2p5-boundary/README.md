# sr-71 A4 Part A: G2 phase 5, the block-boundary attention post path as one sconv+scale kernel (exact math)

**Phase 5 (this dir).** Builds-on: sr-71/a4-g2p4-res-dres@085b8dd6. On block-boundary layers (`layer_idx % 3 == 0`:
4 of 12 at 130M/300M, 8 of 24 at 520M) the attention post path is `static_sconv(proj).float() * scale` with NO residual
add, so phases 1-4 never covered it: the job 16 kprof shows the stock sconv fwd/bwd kernels plus Inductor mul / cast /
sum passes there. New op `sr71::sconv_scale3` = the phase-3 forward kernel with constexpr `HAS_RES=False`
(`out = y.float() * scale` in fp32, y not stored, no residual read) and its backward = the phase-3 reverse scan
(`sconv_res3_bwd_op`: gy = (g * scale).to(bf16) rebuilt per row, d_scale partials, dx, dw). model.py hook
`_ATTN_POST_SCALE_K` (compiled like the other post pieces; inkling_ckpt's split `_post` at 1.2B does not call it).
- CPU (TRITON_INTERPRET, 5 shapes incl. N=3, C=300): out BITWISE equal to `static_sconv(x).float() * scale`;
  dx/dw/d_scale BITWISE equal to `sconv_res3_bwd_op` with the same g_out; vs autograd through the stock formula
  rel <= 7e-3 (interpreter truncating bf16 casts); inference_mode and aot_eager ok (tests/t_scale3.py).
- sm_90a (FWD_CFG 16x64, 4 warps): 80 regs, 0 spill, 8 fewer global loads than HAS_RES=True; the scale is a plain
  `mul.f32` (no add to contract).
- `check_scale3` (startup, rank 0, D on the device): forward bitwise vs the stock formula and backward bitwise vs the
  phase-3 backward op, else phase 5 off (`[g2e]`, runs phase 4).
- Modes: g2 = 6 phase 5 (`model.G2_BOUNDARY`). Run: `[parity]` at g2=6; ABC-CBA (6,1)/(5,1)/(0,0); ladder bench g2
  0/2/3/4/5/6 (`p5` = (6)-(5)).

# sr-71 A4 Part A: G2 phase 4, d_residual written by the sconv_res backward scan (exact math)

**Phase 4 (this dir).** Builds-on: sr-71/a4-g2p3-res-recompute@f7d0541d. The residual input of each post-sublayer
op has a different dtype than its output (attention: fp32 g_out -> bf16 residual; MLP: bf16 g_out -> fp32 residual), so
autograd ran one more elementwise cast kernel over g_out. Phase 4 (`sr71::sconv_res4` / `sr71::sconv_res4_bwd`, constexpr
`WRITE_DRES` in `_sconv_res3_bwd_scan_kernel`) stores `go.to(res dtype)` (RTNE) per row in the same reverse scan, from the
g_out row it already loads. When the dtypes match, d_res is g_out itself as before.
- CPU (TRITON_INTERPRET, 6 shapes incl. N=3, C=300, both directions): dx/dw/d_scale BITWISE equal to phase 3 for all 5
  configs; d_res equal to the cast (the interpreter truncates fp32->bf16, GPU RTNE); autograd p3 vs p4 equal; aot_eager ok.
- `check_res4_bwd` (startup, picked config, both directions on the device): bitwise vs phase 3 + the torch cast, else
  phase 4 off (`[g2d]`).
- Modes: g2 = 5 phase 4 (`model.G2_BWD2` 3). Run: `[parity]` at g2=5; ABC-CBA (5,1)/(4,1)/(0,0); ladder bench g2
  0/2/3/4/5 (`p4` = (5)-(4)).

# sr-71 A4 Part A: G2 phase 3, y recomputed in the sconv_res backward scan instead of stored (exact math)

**Phase 3 (this dir).** New ops `sr71::sconv_res3` (the phase-1 forward kernel with `STORE_Y=False`: writes only `out`,
saves only x/w/masks/scale) and `sr71::sconv_res3_bwd` (kernel `_sconv_res3_bwd_scan_kernel`: the phase-2 reverse scan,
with y rows rebuilt from x rows m..m-3 carried in registers, same op tree as the forward
`fma(x3*s3, w3, fma(x2*s2, w2, fma(x0, w0, (x1*s1)*w1))) + x0, * inv_sqrt5, -> bf16`, checked in the sm_90a PTX).
- CPU (TRITON_INTERPRET, random data, 5 shapes incl. N=3, C=300): out, dx, dw, d_scale, d_res BITWISE equal to phase 2
  for all 5 configs. sm_90a: 111-113 regs, 0 spill, 11 loop carries. `select_res3_bwd_impl` accepts a config only if dx,
  dw and d_scale are bitwise equal to phase 2 with the same config on the device (y from the real forward kernel).
- Modes: g2 = 0 stock, 1 epilogue, 2 phase 1, 3 phase 2, 4 phase 3 (`model.G2_BWD2` 0/1/2). Run: stock ref 1-200 +
  `[parity]` at g2=4; ABC-CBA (4,1)/(3,1)/(0,0); ladder bench g2 0/2/3/4 at the 4 rule-12 shapes (`p3` = (4)-(3)).

# sr-71 A4 Part A: G2 phase 2, the sconv_res backward prologue fused into the sconv backward scan (exact math)

Area A4 plan: #dbc99fe. Builds-on: sr-71/g8-ladder-bench@039c2612 (v1_130m + G1 + G2 phase 1 + G5 + G8).

**Change.** `inkling_static_sconv.py`: new op `sr71::sconv_res_bwd` (kernel `_sconv_res_bwd_scan_kernel`) and the
forward op `sr71::sconv_res2` (same forward kernel as `sr71::sconv_res`, phase-2 backward). The phase-1 backward did
`gf = g_out.float()`, `d_scale = sum(gf * y)`, `gy = (gf * scale).to(bf16)`, then the sconv backward on gy. Phase 2
reads g_out directly in the reverse scan, rebuilds each gy row in registers with the same rounding, and accumulates
d_scale partials in the same pass; d_residual is g_out itself when the dtypes match.
- CPU (TRITON_INTERPRET, bf16-exact scales): dx and dw bitwise equal to phase 1 with the scan variant; d_scale rel 1e-7
  (fp32 sum order). Startup selector `select_res_bwd_impl` (5 configs) accepts only configs whose dx is bitwise equal
  on the device.
- `model.py`: `G2_BWD2` flag, passed as `bwd2` into `_ATTN_POST_RES_K` / `_MLP_POST_RES_K`. train.py g2 mode 3.
- Run: in-run stock reference steps 1-200 + `[parity]`; main run steps 1-200 at the top mode; ABC-CBA (g2,g8) =
  (3,1)/(2,1)/(0,0) from step 200; then `ladder_bench.py` at the exact rule-12 shapes with g2 = 0/2/3 (ranks 0-3 no
  ckpt, ranks 4-6 repeats, rank 7 = 1.2B split ckpt where G2 is bypassed by `inkling_ckpt._post`).

---

# sr-71: G2 + G8 at the four ladder shapes (Group D, exact math)

Builds-on: sr-71/ml130-g8-gradacc@651a4d95 (G8, job 12) + sr-53/v2-130m-g5-attnres@92da987e + sr-71/ml130-g1g2-stack-prof@37d5d364.

**Changes vs sr-71/ml130-g8-gradacc.**
- `model.py`: G8 is also live under activation checkpointing (non-reentrant). CPU check (TRITON_INTERPRET, aot_eager
  compiled pieces, `checkpoint_loop=True`): all param grads bit-exact, 34 taps and 23 in-kernel block
  accumulations engaged. Kernel check at D=2048 (N=13 and N=520 with 3 blocks): bit-exact.
- `ladder_bench.py` (new) runs after the 130M checkpoint is saved. Each GPU builds one ladder shape (rank % 4) with
  act ckpt off (ranks 0-3) or on (ranks 4-7), on its own real batch rows (65536, or 32768 on OOM):
  - 130M L12 D512 H8/2 hd64, 300M L16 D768 H12/4 hd64, 520M L24 D1024 H16/4 hd64, 1.2B L18 D2048 H16/4 hd128
    (inter = 1.125 x D and the 300M depth are guesses; the host's exact args are asked on #354219c).
  - Bitwise grad check per shape: (g2,g8) = (0,0) twice, (2,0), (2,1) against the first.
  - model.hidden fwd+bwd timed with CUDA events in ABC-CBA rounds, (g2,g8) = (0,0) / (2,0) / (2,1).
  - Results are gathered over a gloo group and printed as `[ladder]` notes on rank 0.

---

# sr-71: G8, in-kernel gradient accumulation for AttnRes (Group D, exact math)

Builds-on: sr-53/v2-130m-g5-attnres@92da987e (G5, `inkling_attnres_v2.py`) + sr-71/ml130-g1g2-stack-prof@37d5d364 (G1 + G2 stack).

**What it does.** Autograd sums the gradients of multi-consumer activations with one `aten::add_ [65536x512]` per
extra consumer: 96 per v1_130m step, about 7.1 ms/step. G8 moves these sums into the AttnRes backward kernels.
The order and rounding are the same as autograd's InputBuffer, so the result is bit-exact.
- `g8_sink(normed_block)`: an identity Function. In backward, every AttnRes call that read the block adds its `db_k`
  in the kernel to one shared buffer, `acc = bf16(f32(acc) + f32(bf16(db)))`, and returns None. The final AttnRes,
  which runs first in backward, stores the buffer. The sink returns the buffer.
- `dp_tap`: the other consumer of the AttnRes `partial` stashes its gradient `g`. That consumer is the residual
  input of ATTN_POST_RES / MLP_POST_RES, or the boundary RMSNorm. The AttnRes backward writes `dp = g + dp` into a
  fresh buffer.
- `dy_tap`: the o_gate input of ATTN_POST (`q_in`) stashes its gradient. The AttnRes backward adds it to dy on load.
- G8 is live only with grad enabled (with or without act ckpt here), 1 pass, the compiled PRE graphs, and the G2 path. It is off
  under inference_mode.

**Checks.**
- CPU, under the Triton interpreter:
  - Kernel-level: fp32 grads are bit-exact against plain autograd at 2 and 10 blocks. bf16 grads are bit-exact once
    the interpreter's truncating bf16 cast is replaced by RTNE.
  - Model-level: with the aot_eager-compiled pieces, all param grads are bit-exact.
- GPU, in the run: `[g8check]` runs the same backward with G8 off, off again, and on, and compares every param grad
  bitwise.

**Run.**
- Steps 1-40 run the stack (g2=2, g8=1). Step 30 is profiled.
- Steps 40-520 run an ABC-CBA in 40-step blocks: (g2, g8) = (2,1) / (2,0) / (0,0).
- This is a 520-step profile run, with no dev-score target.
