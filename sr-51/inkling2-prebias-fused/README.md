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

## Verification

```bash
python3 sr-51/inkling2-prebias-fused/check.py
python3 sr-51/inkling2-prebias-fused/check_ranks.py
```
