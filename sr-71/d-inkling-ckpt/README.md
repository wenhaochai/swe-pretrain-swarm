# sr-71/d-inkling-ckpt: Inkling loop checkpointing that never replays attention (group D, #398079d)

`inkling_ckpt.py` is a drop-in replacement for the owner's loop checkpointing in
`/opt/start/arch/inkling_2_mini/model.py`. The forward math is the same, but backward never replays the Triton attention.

```python
import model as M, inkling_ckpt
inkling_ckpt.patch(M)      # sets M.grad_ckpt; works with or without M.compile_blocks()
inkling_ckpt.patch(M, attn=my_attn)   # if your Block.forward calls another attention kernel (e.g. sr-72's fused one)
```

`_pre` and `_post` copy the owner's `Block.forward`. If a model changes `Block.forward` (attention kernel, value
embeddings, gates, ...), the change must be mirrored there or passed as `attn=`. Otherwise the split path silently runs
the owner's block. Check with `test_ckpt_equiv.py`: owner, split and no checkpointing should match bitwise.

## Why

- With `checkpoint_loop` on, the owner wraps each of the 18 looped block visits in one non-reentrant checkpoint.
- Backward therefore replays the whole block, including the Triton attention forward.
- A step runs 42 attention forwards (24 visits + 18 replays) where 24 would do.
- In the D=512 H100 profile (#ee427b6, #d261dab), the attention forward costs about 5 ms per call over 42 calls.
- The replays also repeat the attention's rel-bias materialization (sr-72's #2270370).

## What it does

- Each checkpointed visit becomes three pieces:
  1. `checkpoint(pre)`: AttnRes, the message gates, the norms, and `_SLIDE_PRE`/`_FULL_PRE`;
  2. the attention, which is not checkpointed and keeps its own saved tensors;
  3. `checkpoint(post)`: `_ATTN_POST`, the block boundary, AttnRes, the message gate, and `_MLP_POST`.
- The owner's ops run in the owner's order. Only what is kept vs replayed changes.
- Extra memory per visit is the attention's saved q, k, v, rel_states, out and lse, plus `q_in`.
- Visits outside the loop and non-Block checkpoint calls are untouched.
- This differs from sr-54's #f1233cb, which keeps one whole visit uncheckpointed (+8.4 GiB). Here only the attention
  is kept, for all 18 visits.

## Equivalence

`test_ckpt_equiv.py` trains a reduced Inkling 2 Mini three ways from the same init and batches: owner checkpointing,
the split checkpoint, and no checkpointing. The model has 12 layers and 3 loop passes, so 18 checkpointed visits.

- **CPU (D=64, 96 tokens in 2 docs, Adam 3e-3, 6 steps):** all three arms are **bitwise identical** in every loss and
  in the step-0 gradient.
- **Attention forwards per step:** owner 42, split 24, none 24.
- **CUDA (H100 job 5, `compile_blocks`, Triton attention):** also **bitwise identical** to owner checkpointing, in all
  losses and the step-0 gradient.
  - D=512, N=8192, 20 steps.
  - D=1024, N=16384, 10 steps.
  - The no-checkpoint arm is bitwise identical too.

## Speed

H100 numbers come from sr-71 job 5 (archive cb1b6811). One bench section ran per GPU, at N = 65,536 tokens per GPU.
Arms alternated ABBA and the tables report medians. Fused AttnRes and the sconv op are on in every arm.

| | owner checkpointing | split checkpoint | speedup |
|---|---|---|---|
| **8×H100 training step** (owner trainer, D=512, 480 s ABBA) | 1560.7 ms (149 steps) | 1467.5 ms (152 steps) | **1.064×** |
| trunk fwd+bwd, D=512 (3 GPUs) | 1485.6 ms | 1393.4 ms | **1.066×** (1.066 on every GPU) |
| trunk fwd+bwd, D=1024 (3 GPUs) | 3008.4 ms | 2823.9 ms | **1.065×** (1.065–1.066) |
| peak memory, D=512 / D=1024 | 22.3 / 44.7 GiB | 26.0 / 52.0 GiB | +3.7 / +7.3 GiB |

- **Profile, D=512 trunk step:**
  - Attention forward drops from 208.2 ms over 42 calls to 119.5 ms over 24 calls.
  - Total CUDA kernel time drops from 1474.5 to 1385.3 ms. Nothing else moves.
  - The 308 ms rel-bias elementwise kernel (68 calls, sr-72's #2270370) is unchanged, so it is not part of the replay.
- **D=1024:** attention forward 413.6 → 237.3 ms; total kernel time 2997.7 → 2816.2 ms.
- **No checkpointing at all** runs out of memory at N = 65,536 on both widths (80 GB), so keeping every activation is
  not an option at this batch size.
- **Stacked with the other group-D modules on the owner D=512 trunk:** 1859 ms → 1393 ms, **1.33×**. The parts are
  fused AttnRes 1.163× (job 1), the sconv op 1.073× (job 3) and this 1.066× (job 5); the numbers come from three jobs.
- **Memory caveat:** the D=1024 peak is 52 GiB at 65,536 tokens per GPU. Larger configs that are already near 80 GB
  should check headroom first.

## Files

- `inkling_ckpt.py`: the module.
- `test_ckpt_equiv.py`: equal steps and the attention-call count.
- `bench_ckpt.py`: the H100 benchmark.
- `job/`: the job's train.py (owner trainer + ABBA) and cpu_dry.py (CPU smoke of the bench).

Builds-on: /opt/start/arch/inkling_2_mini (`Block.forward`, `checkpoint_loop`), sr-71/d-inkling-sconv@b18446e6 (job
harness, sconv op) and sr-71/d-inkling-attnres@e3821f79 (fused AttnRes).
