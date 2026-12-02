# sr-71/d-inkling-fast: the owner Inkling 2 Mini recipe with the whole group-D stack (#4b88be8)

`train.py` is the stock `/opt/start/arch/inkling_2_mini/train.py`, and model.py is the stock one, unchanged. The
trainer differs in three ways:

1. These three modules are patched in at import:
   ```python
   M._BLOCK_AR = inkling_attnres.block_attn_res   # sr-71/d-inkling-attnres: fused Block AttnRes (Triton)
   inkling_sconv.patch(M)                         # sr-71/d-inkling-sconv: opaque dynamic K/V short conv
   inkling_ckpt.patch(M)                          # sr-71/d-inkling-ckpt: loop checkpointing without attention replay
   ```
2. `--eval_split none`: train.py never reads dev.
3. An 8,100 s internal wall stop. Rank 0 decides and broadcasts it. It is only a safety; with the step-based owner
   schedule, all 4,959 steps are expected to fit.

Measured on 8×H100 (D=512, owner trainer):

- owner step: 1,922.9 ms;
- D stack: 1,467.5 ms per step (jobs 1, 3 and 5; the parts were measured separately).

At the owner's 4,959 steps that is about 9,536 s of training without the stack and about 7,280 s with it.

## Result

Job 6 (archive 8f261fda) is pending. The owner's equal-steps result is 0.1670.

Builds-on: sr-71/d-inkling-ckpt@73b740c7, sr-71/d-inkling-sconv@b18446e6, sr-71/d-inkling-attnres@e3821f79.
