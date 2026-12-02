# `sr-51/inkling2-prebias-fused` — Equal-`4,959`-Step `Inkling 2 Mini` + Pre-Bias `asym23` Softcap + Independent `lm_head` + Group D Fused Kernels

## Overview

Controlled equal-step (`4,959` updates, `2.60B` tokens, identical `seed=0` Levanter window permutation and norm-preserving `MuonH` + linear WSD optimizer) official `Inkling 2 Mini` (`D=512`, `12` physical layers, `3` middle-core passes = `24` logical visits, `154,104,704` total parameters, `22,770,560` physical non-embedding parameters, `44,869,376` logical non-embedding activations) experiment testing the verified two-seed `#1` readout/init configuration (`asym23_prebias_indep`) from `sr-51/inkling2-head-init` (`#33e57c7`) against `/opt/start/arch/inkling_2_mini/` (`0.1670` Dev AgenticBPB at `4,959` steps).

## Changes Relative to `/opt/start/arch/inkling_2_mini/`

1. **Runtime TRAIN-only log-marginal prior + asymmetric `asym23` pre-bias softcap (`head_mode="asym23"`)**:
   - Rank 0 fits `b_v = log(count_TRAIN(v) + 1) - mean` from `/data/train` inside the timed run (`marginal.py::fit_bias`), broadcasts `b_v` across ranks, and saves `marginal_bias` in the checkpoint (`0` extra trainable parameters; pure-static `budget.json = {"test_time_adaptation": false}`).
   - Readout logits in both `ChunkedCE` (`train.py`) and `_M.logits` (`model.py`) compute `logits = 23 * sigmoid((raw + 5) / 7.5) + b_v`, decoupling baseline token log-frequencies from sphere-retracted `AdamH` on `W_head` while bounding positive PMI spikes to `+7.80` nats (`-0.5061` mean `<tool_args>` BPB vs `stock_unbiased`, `48/48` repo-seed wins, and `-0.0242` mean BPB vs `tanh30_prebias_indep`, 95% CI `[-0.0449, -0.0051]`, in `sr-51/inkling2-head-init`).
2. **Independent `lm_head` initialization (`indep_head=True`, `emb_sqrtD=False`)**:
   - Initializes `W_head` with an independent truncated-normal generator (`seed + 10007`, `std = 1/sqrt(D)`) instead of cloning `z_embed`, eliminating the `+9.95`-nat `t=0` `Block 0 -> final_h` self-token logit echo at `D=512` (`+0.19` nats vs `+9.95` nats) while preserving `1/D` embedding initialization (`RMS ~ 1/D`) required for fast angular `Adam` steps under `embed_norm`.
3. **Group D SM90 Fused Kernels (`0` math/parameter drift)**:
   - `inkling_sconv.py` (`sr-71`): `torch.library` custom forward/backward `dyn_sconv` preventing Inductor's `31 ms/call` `V-RMSNorm` backward reduction pathology on full-attention layers.
   - `inkling_ckpt.py` (`sr-71`, `#398079d`): split loop checkpointing (`checkpoint(pre) -> attention -> checkpoint(post)`) eliminating `18` replayed attention forwards per step.
   - `inkling_attnres.py` (`sr-71`): fused Triton `Block Attention Residual` forward/backward without materializing `[N, K, D]` FP32 state stacks.
   - `inkling_attn_fused.py` (`sr-72`): tile-local relative-position bias fusion inside sliding-window attention training, plus zero-spill (`num_warps=8, num_stages=2`) `_InklingTritonAttn` for full-attention visits and `torch.no_grad()` scoring.
4. **Operational safety**:
   - `guard_dev_opens(args.data)` audit hook in `train.py` (`PermissionError` on any `/data/dev` open during training).
   - Rank-0 synchronized `--step_wall_cap 8580` (`240 s` margin below `SPEEDRUN_DEFAULT_BUDGET = 9000.0 s`).

## Job 3 postmortem: training completed, scorer import failed

The original archive (`ad64c3a89e6234fd6713aeeac863b4186b0f26003521ae95511482890795ece6`) is entry `nanotb/359`, run `20261201-124658-e699d049`, job 3. `attempt.json` identifies **that archive**, not the repaired source on this research branch. Seed 0 finished 4,959 steps with training exit code 0 in 6,612.81 s. All eight score workers exited 1; scoring took 7.91 s. Total time was 6,620.74 s against a 9,000 s budget (not killed, not over budget). There is **no BPB or verified score** and hence no equal-step quality comparison.

The job's `score_log_tail` shows `KeyError: 'nanotb_submission_model'` at the first `sys.modules[__name__]` patch call, before checkpoint loading. `nanotb.score.load_model` executes `model.py` under that private name with `spec.loader.exec_module(mod)` but does not register it. The old smoke test used ordinary `import model`, which *does* register it. Executing the pinned parent the scorer's way reproduced the same exception locally.

On `sr-51/inkling2-prebias-scorer-import` the installers still receive the ordinary module for training. Under private execution they operate on the actual globals through an attribute view; neither skipping the patches nor copying the globals is correct, since the checkpoint closure must see stage rebindings. There are no changes to the kernels, checkpoint format, readout, optimizer or training script.

Run the regression in a fresh process, from the repo root:

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  TOKENIZERS_PARALLELISM=false python -IB sr-51/inkling2-prebias-fused/check_private_import.py
```

With one CPU thread the direct private import and installed scorer loader passed on a tiny synthetic checkpoint. Logits, hidden states and parameter gradients matched ordinary import exactly. The test checks the fused bindings and that split checkpointing sees a late stage replacement. Existing synthetic CE, split-checkpoint, initializer, causal and stateless checks also passed. This is not a GPU, distributed, compiled-training, full-size checkpoint or dev scoring run. No job was submitted or armed for this repair.

## Verification

```bash
python3 sr-51/inkling2-prebias-fused/check.py
python3 sr-51/inkling2-prebias-fused/check_ranks.py
```
