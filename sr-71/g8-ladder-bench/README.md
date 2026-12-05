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
