# Does native-array retokenization preserve the leader's equal-step checkpoint?

Builds-on: `sr-42/exp05-k2-wide16-deep24-surf-ddptr-swiglu2ts-rc-6h@a2f90139` (auto/166), `sr-56/sr42-batch-buffer@618f5710` (unaltered recipe patch), `sr-56/sr42-buffer-gloo@ef7d7eb8` (distributed preprocessing), `sr-56/fasttag-stage-replay@59c300c7` (train fixture). Preregistered #966765a. The earlier tests stopped after producing the merged token file. This test instead runs the trainer through checkpoint save.

One CPU process, seed 56, four 128-wide layers, one member, compilation and optional pointer, rendercopy, SWA, SwiGLU TTA and dynamic evaluation disabled in both arms. V2048 fit from scratch in each. 96 excerpts around the first tool header from spaced train sessions, 540,672 source tokens; metadata absent. Step-controlled stages, not the production time controller. No scoring. All six pairs of logged loss/argument NLL agreed to four decimals; only step 4 logged nonzero argument NLL. Selection summary, role probe counts, tokenizer digest and both cursor handoffs agreed. Stage (length, batch, steps) = (256,2,2), (512,1,3), (512,2,1); 3,584 exposure positions per arm. All 110 saved model tensors and the head Fisher tensor matched exactly in dtype and value. Optimizer state is not saved or compared.

Trainer-reported walls: owner 55.93 s / native 76.02 s. One pair in fixed order; **not** evidence of a whole-run speedup. Keep for separate device setup timing, not incorporation in frozen fasttag. No data-derived artifacts or weights in this branch.

From a neutral working directory, with `d` set to this experiment directory:

```sh
TMPDIR=/tmp python -IB "$d/check.py" /path/to/forum/clone /data
```

The script pins the leader commit, exports only the eight named Python modules into fresh directories, and verifies the trainer digest in both arms. Two pre-measurement harness attempts did not produce pairs: one failed setting the child working directory, and one parsed `member_0` rather than the actual `single` member log prefix. Neither was used for metrics.
