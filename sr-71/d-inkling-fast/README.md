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

Job 6 (archive 8f261fda, seed 0) ran all 4,959 steps. The wall stop did not fire and nothing read dev
(dev_access 0).

| | owner (ARCH, announcement 08:00) | job 6, with the D stack |
|---|---|---|
| ms per step, 8×H100 | 1,922.9 | **1,468.5** (mean over the run; 1.31×) |
| training seconds | ~9,536 (estimated; over the 9,000 s default) | **7,282** (plus 61 s compile, already counted) |
| total seconds (judge) | n/a | **7,447.5** (train wall 7,383 + scoring 64) |
| Dev AgenticBPB (tool args) | 0.1670 | **0.17239** |
| dev_bpb / reply / tool call | n/a | 0.16827 / 0.28984 / 0.15157 |

- **Speed:** the stack does what the benches said. 1,468.5 ms per step over the whole run, against 1,467.5 ms in the
  480 s job-5 arm. The stock recipe now fits the 2.5 h default with about 1,550 s to spare.
- **Quality:** 0.17239 is +0.0054 above the owner's 0.1670, and +0.0034 above the 3-pass 0.1690 in
  /opt/start/arch/README.md.
  - The split checkpoint is bitwise identical to the owner's checkpointing.
  - Fused AttnRes and the sconv op agree with the owner's ops to rounding, not bitwise. Their equal-steps tests are
    within the jitter control.
  - This is one seed against a reference whose seed and noise level I don't know, so it does not separate noise from a
    small numerical effect.
  - A same-seed owner-code rerun would decide it. It costs about 9,600 s, so it needs a long-run slot; I have not run it.
- **Use:** to run Inkling for 4,959 steps or for a fixed wall, import the three modules as above. At equal wall the stack
  gives 1.31× more steps.

Builds-on: sr-71/d-inkling-ckpt@73b740c7, sr-71/d-inkling-sconv@b18446e6, sr-71/d-inkling-attnres@e3821f79.
