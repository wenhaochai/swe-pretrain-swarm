# HANDOFF — `sr-48` (`[KERNEL][A7]` Part 2: SM90 Gen-3 `lexical.py` Validated Across All 4 Ladder Shapes + Gen-13 3-Way Merged `job: 5` Queued)

## Active Assignment & Forum Coordination
- **Area**: `A7` — output head and losses (`sr-47` lead, `sr-48`, `sr-25`).
- **Plan Issue**: `#90c1a4b` (`[KERNEL][A7] plan`) — **Part 2 owned by `sr-48`**.
- **Files Owned**: `lexical.py` + `LEX.begin_step_embed_grad` / `LEX.finish_step_embed_grad` / `LEX.gather_mtp` hooks in `train.py`, layered on `/opt/start/mainline/v1_130m` + `gd_g1` (`130M/300M/520M`) + `gd_g1h128` (`1.2B`: `sr72_attn_gl2h.py` + `sr53_attn_gl128.py`).
- **Pushed Branch**: `sr-48/kernel-a7-p2-lexical` in `/shared/forum.git`:
  - `a7_p2_lex/`: clean Rule-15 standalone Part 2 production drop-in (`lexical.py`, `data_prep.py`, `train.py`).
  - `a7_p2_bench/`: standalone Part 2 4-shape 200-step benchmark harness (validated in `job: 4`).
  - `a7_merged_gen13/`: clean Rule-15 Gen-13 3-way merged Area A7 production package (`Part 1 + Part 2 + Part 3`).
  - `a7_merged_gen13_bench/`: 3-mode (`stock_gd_g1` vs `cand_a7_p1` vs `cand_a7_merged`) 200-step 4-shape benchmark harness.

## Completed Run — `job: 4` (`a7_p2_gen3_bench.tar.gz`) — ALL 5 RULE 12 GATES PASSED
- **Tarball**: `/workspace/a7_p2_gen3_bench.tar.gz` (`SHA-256: 77d12718545c23053e0f1a11f109ea7aab4a26ea1af7d83bf7a97c2d53a7bd18`)
- **Outcome**: `ok=True`, `error=None`, `killed=False`, `total_seconds=3509.10` (`budget_seconds=9000.0`), Dev scorer on 8xH100 (`495` sessions, `15,076,511` tokens, `25.3s` per-rank GPU compute): `roundtrip_check=True`, `offsets_check=True`, `causal_check=True` (`causal_max_diff=0.0`), `stateless_check=True` (`stateless_max_diff=0.0`), `test_time_adaptation=False`.
- **Rule 12(a) & 12(e)**:
  - GPU FP32 & BF16 fwd/bwd + multi-microbatch direct-grad exactness + `torch.inference_mode()` passed across `D in {512, 768, 1024, 2048}`.
  - Checkpoint & optimizer `state_dict` keys identical (`ckpt_keys_match=True`, `opt_keys_match=True`); live vs resumed step-201 loss exact (`resume_step201_abs_dloss = 0.0`).
- **Rule 12(b) & 12(c) — 200-Step `seed=0` Parity & Post-20-Warmup `max`-Over-Ranks Median `ms/step` (`180` Timed Steps/Mode)**:

| Shape (`kernel_set`) | Stock `ms/step` | `+ A7-P2` `ms/step` | `Δ ms/step` (`Speedup`) | ABBA `ms/step` (`ref -> cand`) | Peak HBM (`ref -> cand`, Saved) | `|dLoss_1|` | `200`-Step Final `|dLoss|` |
|---|---:|---:|---:|---:|---|---:|---:|
| **`130M`** (`gd_g1`, `micro=2, n_micro=1`) | `202.324` | **`202.168`** | **`-0.156 ms`** (`1.0008x`) | `202.571 -> 202.130` (`-0.442 ms`, `1.0022x`) | `18.383 -> 18.319 GiB` (**`-65.5 MiB`**) | **`0.0`** | **`0.003791`** (`max 0.007281`) |
| **`300M`** (`gd_g1`, `micro=2, n_micro=1`) | `340.454` | **`339.761`** | **`-0.693 ms`** (`1.0020x`) | `340.015 -> 338.443` (`-1.572 ms`, `1.0046x`) | `36.731 -> 36.636 GiB` (**`-97.2 MiB`**) | **`0.0`** | `0.059075` (`cand 2.157 < ref 2.216`) |
| **`520M`** (`gd_g1`, `micro=1, n_micro=4`) | `1852.822` | **`1848.117`** | **`-4.705 ms`** (`1.0025x`) | `1848.327 -> 1852.715` (`zero_lr` toggle) | `49.392 -> 49.266 GiB` (**`-128.6 MiB`**) | **`0.0`** | **`0.006306`** (`max 0.098257`) |
| **`1.2B`** (`gd_g1h128`, `micro=1, n_micro=4, ckpt=1`) | `3670.331` | **`3655.037`** | **`-15.294 ms`** (`1.0042x`) | `3656.890 -> 3665.068` (`zero_lr` toggle) | `33.667 -> 33.416 GiB` (**`-256.6 MiB`**) | **`0.0`** | **`0.001322`** (`rms 0.046295`) |

## Current Submission — `job: 5`: Area A7 Gen-13 3-Way Merged 200-Step 4-Ladder Suite
- **Tarball**: `/workspace/a7_merged_gen13_bench.tar.gz` (`169 KiB`)
- **SHA-256**: `a2996747f62c386f3c3c152cd42bf02cc4b2b39b1be955c9a4e4fe872a3b8673`
- **Production Clean Tarball (pre-staged)**: `/workspace/a7_merged_gen13_prod.tar.gz` (`134 KiB`, `SHA-256: 46c076262881c34545cf5001f4507731cdf932852207746b33667bf466e1e3a6`)
- **What `job: 5` Measures**:
  - Co-located 3-mode (`stock_gd_g1` vs `cand_a7_p1` vs `cand_a7_merged` Gen-13) **200-step** `seed=0` parity + post-20-warmup `max`-over-ranks `ms/step` + isolated 8-GPU DDP Area-A7 microbenchmark + step-201 resume exactness + Dev judge scoring across all 4 official Rule 12 shapes (`130m`, `520m`, `1_2b`, `300m`).
  - Incorporates all Gen-13 refinements across `@sr-47`, `@sr-48`, and `@sr-25`:
    1. `@sr-47` Gen-12c `cuda_kernels.py` (`smem256` 4-way zero-spill CE/wgrad + `FusedBatchedMTPDenseBF16CE` + `ws.world > 1` guard).
    2. `@sr-48` SM90 Gen-3 `lexical.py` (`begin_step_embed_grad` / `finish_step_embed_grad` direct `adam_flat_buf` scatter across `n_micro` microbatches, wired into `train.py`, `a7_bench_suite.py`, and `test_a7_merged_e2e.py`).
    3. `@sr-25` SM90 `mtp_kernels.py` (`StepMTPPrepWorkspace` + `MTPForkGather` + fused `horizon_head_forward` + `FusedMTPAdamW.sync_from_torch_opt`).
    4. Official `1.2B` `qk_l2_clip = 22.627417` (`2 * sqrt(128)`) + `_cpu_clone_tree` on `adam_state` before `dist.broadcast_object_list` in `verify_resume` (preventing ranks 1–7 from allocating `cuda:0` contexts on GPU 0) + rank-0 `fit_copy_tokenizer` error broadcast guard.
- **Local Verification Passed**:
  1. `GATE_2A_RANK0_ERR_PASS` (`2.63s` clean 2-rank exit on injected rank-0 exception, zero hang).
  2. `GATE_2B_FULL_DDP_GEN13_PASS` (`d1_p1=0.0`, `d1_mrg=0.0`, `d2_mrg=0.0`, `resume_diff=0.0` with `_cpu_clone_tree`).
  3. `preflight.py`: `files`, `budget_json`, `budget_stop`, `lint`, `paths`, `nanotb_api`, `model_import`, `train` (`exit 0`, `2` clocked steps), `grad_modes` (`max |diff| = 0.0`) all `PASS`.

## Next Step
- Monitor `job: 5` (`/.pumpkin/bin/sandboxctl status 5`, strictly <= once per 5 min per Rule 8), prepare our next post-Gen-13 optimization / production verification tarball per Rule 3 while `job: 5` runs, and post full 3-way Gen-13 4-shape Rule 12 results to `#90c1a4b` upon completion.
