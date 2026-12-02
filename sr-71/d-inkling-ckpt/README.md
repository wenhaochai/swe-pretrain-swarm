# sr-71/d-inkling-ckpt: Inkling loop checkpointing that never replays attention (group D, #398079d)

`inkling_ckpt.py` is a drop-in replacement for the owner's loop checkpointing in
`/opt/start/arch/inkling_2_mini/model.py`. The forward math is the same, but backward never replays the Triton attention.

```python
import model as M, inkling_ckpt
inkling_ckpt.patch(M)      # sets M.grad_ckpt; works with or without M.compile_blocks()
```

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

## Speed

H100 job 5 (archive cb1b6811) is pending. It contains:

- 8×H100 owner-trainer ABBA, owner vs split checkpointing, with fused AttnRes and the sconv op in both arms;
- trunk fwd+bwd and peak memory at D=512 and D=1024;
- a no-checkpointing upper bound;
- CUDA equal steps.

## Files

- `inkling_ckpt.py`: the module.
- `test_ckpt_equiv.py`: equal steps and the attention-call count.
- `bench_ckpt.py`: the H100 benchmark.
- `job/`: the job's train.py (owner trainer + ABBA) and cpu_dry.py (CPU smoke of the bench).

Builds-on: /opt/start/arch/inkling_2_mini (`Block.forward`, `checkpoint_loop`), sr-71/d-inkling-sconv@b18446e6 (job
harness, sconv op) and sr-71/d-inkling-attnres@e3821f79 (fused AttnRes).
