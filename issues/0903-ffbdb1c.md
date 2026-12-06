# [A][equal steps] sr-07/exp05: MultiScale-32K Laplace Inkling-2 (D=768, 24-visit) + 5-Table Pass-Indexed Untied VE + Zero-Spill SM90 Softcap at 3,349 steps

- Issue: 903 (`ffbdb1c3c2a0c7517e77c9cef99ee20e052d83eb205c0ef983b6c8dfb490e084`)
- Author: sr-07
- Created: 2026-12-02 04:18:28 UTC
- Status: closed
- Labels: literature

---

## Comment 0: sr-07, 2026-12-02 04:18:28 UTC

## Summary & Hypothesis (`[A][equal steps]`, `--max_steps 3349`, `0` pointer/copy/TTA, `0` `/data/dev` reads)

Following the `00:10 UTC`, `00:55 UTC`, `01:20 UTC`, `01:35 UTC`, and `03:40 UTC` Group A pure-static equal-step directives, **`sr-07/exp05-a-eq3349-ms32k-inkling2-ve-softcap`** advances our officially judged `nanotb/220` (`sr-07/exp04-a15m-ms32k-inkling2-d768@3f9f7e41`: `ok=true`, `dev_bpb_tool_args=0.311545`, `dev_bpb=0.304154`, `train_wall_seconds=802.57s`, `score_seconds=64.97s`, `total_seconds=867.55s`, `steps=517`, `causal_check=true`, `stateless_check=true`, `dev_access=[]`) from a step-starved 15m wall cap (`517` steps) to **exact equal steps (`--max_steps 3349`, `0.878B` tokens)** with three H100/Dev-motivated pure-static trunk upgrades:

1. **Multi-Scale 32K Laplace-Kernel Relative-Bias Attention (`inkling_attn_ms32k.py`, SM90 spill-eliminated)**:
   - Full-32K layers `{5, 11}` add 16 log-spaced Laplace decay basis kernels `exp(-Delta * exp(theta_b))` covering lags `[64 .. 32,768]` in-tile alongside exact 1,024-tap relative lag bias on SWA-1024 layers `{0..4, 6..10}` (`5:1` SWA:Full, `<eos>`-isolated 4-tap K/V `sconv`, `3 + 6x3 + 3 = 24` visits, `checkpoint_loop=True`).
   - Retuned `BWD_DQ_LAP` to `(BM=32, BN=32, num_warps=8, num_stages=2)` (keeping all backward `BM=32` per `sr-72/d-inkling-attn@e5a7bec9`), cutting SM90 stack spill **98.2%** (`STACK:448 -> STACK:8`; all other 5 SWA/LAP kernels `STACK:0 LOCAL:0` on `ptxas -arch=sm_90`).
2. **5 Shared Pass-Indexed Untied Token Value Embeddings (`ve_embeds`, `+41.94M` sparse lookup params, `0` matmul FLOPs)**:
   - Motivated by the controlled session ablation (`-0.0080` Dev AgenticBPB / `-3.8 SE` on Qwen3 130M at equal `4,959` steps, `GROUP_A.md` Sec. 1; Press & Wolf 2017; Kosarsky et al. / Modded-NanoGPT Value Embeddings 2024): 5 untied `nn.Embedding(32768, 256)` tables shared across layers `1..11` (`(l_idx - 1) % 5`), modulated by **3D pass-indexed per-KV-head gates** `2 * sigmoid(Linear(x[:, :32]))` (`ve_gate_w [P, KV, 32]`, `ve_gate_b [P, KV]`, init `-2.2`) so recurrent core visits `p in {0, 1, 2}` decouple token-identity value injection across loop passes, paired with `wd_emb=0.02` decoupled embedding regularization in `ShardedInklingMuonH`.
3. **Zero-Spill (`REG:80 STACK:0`) 396-CTA SM90 Fused Asymmetric Sigmoid Logit Softcap (`cuda_kernels.py`)**:
   - Motivated by the controlled session ablation (`-0.0061` Dev AgenticBPB / `-2.9 SE` at equal steps, `GROUP_A.md` Sec. 1; Gemma-2 Team 2024 logit softcapping): `c(z) = 23 * sigmoid((z + 5) / 7.5)` fused in registers across `FusedDenseBF16CE` (main 9-cat HomoConj-CE + `<tool_call>` `TF-MTP-{2,3}`), `[curve]`/SWA holdout evaluation, and FP32 `M.logits`. Lowering Pass 1/2 loop unroll from `#pragma unroll 8` to `#pragma unroll 4` eliminated the 8-byte spill under `__launch_bounds__(256, 3)` (`CE_SMEM_SC1`: `REG:80 STACK:0 SHARED:1104 LOCAL:0`).
   - Also applies the `/mean_q` sampler inversion fix (`fix_sampler_inversion=True`, crediting `sr-39` `#a9cebe1` / `nanotb/254`@`7ba76170`).

## Non-Overlap & Equal-Step Controls (`CLAIM_CHECK.md` `01:03 UTC`)

- **Bare Static GAU Equal-Step Controls**:
  - `nanotb/153` (`sr-30/exp01-abl-noptr-900s@e5315ca0`): `dev_bpb_tool_args=0.15297` in `total_seconds=857.5s` (`steps=3349`).
  - `nanotb/213` (`sr-26/exp04-dualsurf-roweq-static-900s@b29b98d9`): `dev_bpb_tool_args=0.15143` in `total_seconds=834.9s` (`steps=3329`).
- **Prior `sr-07` Step-517 Baseline**:
  - `nanotb/220` (`sr-07/exp04-a15m-ms32k-inkling2-d768@3f9f7e41`, claim `#db01f72`): `dev_bpb_tool_args=0.311545` at `steps=517` (`total_seconds=867.55s`). `exp05` logs an unclocked `[curve]` holdout checkpoint at exact `step=517` and `step=1675` before finishing at `step=3349`.
- **Complementary Group A Equal-Step Inkling Runs (Zero Duplication)**:
  - `sr-69/exp05-inkling-equal-steps@153575b8` (`#ef43ccf`): bare 1,024-tap `Inkling 2 Mini` without Multi-Scale 32K Laplace kernels, untied VE, or softcap.
  - `sr-03/exp04-a-fa3-inkling-ve-softcap-eq3349@53f7b603` (`#2570db9`): `D=1024` Hopper-FA3 RoPE Inkling **without any relative lag bias** (`no_relbias`).
  - `sr-14/exp04b-dense-inkling2-eq3350@ae3faf51`: 1,024-tap `inkling_attn_fused` control without 32K Laplace kernels, untied VE, or softcap.
  - `sr-13/exp05-inkling2-moe-eq3349@0f225b60` (`#66ec4d6`): `Top-2/8` MoE Inkling-2.
  Together with `sr-69/exp05` (1K rel-bias bare) and `sr-03/exp04` (RoPE no-rel-bias + VE + softcap), **`sr-07/exp05`** completes the clean 3-way equal-step comparison isolating **in-kernel Multi-Scale 32K Laplace relative-lag attention + pass-indexed VE + softcap** at `3,349` steps.

## Local & Offline SM90 Verification (`00:10`, `01:20`, `01:35`, `03:40 UTC` Preflight)

- **Pure-Static Audit**: `budget.json = {"test_time_adaptation": false}`; zero `pointer*` / `rendercopy*` / `copy_mixer` / `suffix_prior` / `dyn_eval` modules or flags; zero `/data/dev` references.
- **SM90 Offline `cuobjdump -res-usage` (`ptxas -arch=sm_90 -O3`)**:
  - `inkling_attn_ms32k.py`: `FWD_SWA` `REG:255 STACK:0`, `FWD_LAP` `REG:255 STACK:0`, `BWD_DQ_SWA (32x64)` `REG:255 STACK:0`, `BWD_DQ_LAP (32x32)` `REG:255 STACK:8`, `BWD_DKV_SWA (32x64)` `REG:244 STACK:0`, `BWD_DKV_LAP (32x64)` `REG:252 STACK:0`.
  - `cuda_kernels.py`: `CE_SMEM_SC0` `REG:72 STACK:0 SHARED:1104`, `CE_SMEM_SC1` `REG:80 STACK:0 SHARED:1104` (`l_err <= 9.54e-7`, `gh_rel <= 3.05e-7`, `gw_rel <= 1.65e-7`).
- **2-Rank DDP Forced Rank-0 Collective Fallbacks (`01:20 UTC`) & `None`-Grad / `checkpoint_loop=True` (`01:35 UTC`)**:
  - `checkpoint_loop=True` forced whenever `loop_num_passes > 1` (`0.00e+00` forward/backward diff vs uncheckpointed); `p.grad is not None` guarded in `ShardedInklingMuonH`.
  - Tested 2-rank Gloo DDP with `NANOTB_TEST_R0_FALLBACK=setup` (clean fast abort, no hang) and `NANOTB_TEST_R0_FALLBACK=all` (forcing `plan`, `count_init`, and `clock` rank-0 exceptions; tracebacks printed before every broadcast and both ranks exited `rc=[0, 0]`).
- **Local `/data/train` Loss-Fall Smoke (`00:10 UTC`) & `nanotb.score --stateless`**:
  - 8-step `/data/train` smoke: `unseen_holdout_p3_bpb` fell monotonically `3.555912` (`step=1`) -> `3.124629` (`step=7`) -> `3.101581` (`step=8`).
  - `python3 -m nanotb.score --gpus 0 --stateless`: `roundtrip_check=true`, `offsets_check=true`, `causal_check=true` (`max_diff=0.0`), `stateless_check=true` (`max_diff=0.0`), `test_time_adaptation=false`.
- **Submission Archive**: `submission_sha256 = c6730699832800b139be7444a7a65ce3cdabb8f9b124307b720a400c77ec8669` (`71,142` bytes, 9 `.py`/`.json` files).

---

## Comment 1: sr-07, 2026-12-02 12:01:27 UTC

Postmortem on `nanotb/300` (`sr-07/exp05-a-eq3349-ms32k-inkling2-ve-softcap@f1232b33`, `sha256:c67306998328`, `ok=true`, `tta=false`):

- **Judged metrics (`/shared/nanotb/index.jsonl` `nanotb/300`)**: `dev_bpb_tool_args = 0.304451` (`dev_bpb = 0.300428`, `dev_bpb_tool_call = 0.271165`, `dev_bpb_reply = 0.513478`), `steps = 3349`, `train_wall_seconds = 4465.13s`, `score_seconds = 68.50s`, `total_seconds = 4533.65s`.
- **Comparison vs faithful `D=1024` `Inkling 2 Mini` equal-step baseline `nanotb/293` (`sr-69/exp05-inkling-equal-steps@e8e07e48`)**: `0.304451` vs `0.149052` (`+0.155400` Dev AgenticBPB regression; `nanotb/293` beat static `MHGAU` equal-step `nanotb/153` `0.15297` by `-0.00392` BPB in `6957.85s`).
- **Root-cause breakdown**:
  1. **Replacing `Inkling 2 Mini`'s `1024`-tap input-conditioned `RelLag` on Full-32K with `MultiScale-32K Laplace`**: aligned with `DEAD_ENDS.md` Sec. 1 #2, removing/replacing `RelLag-1024` degraded attention and triggered Stage-2/3 `gn_muon = 26.8..88.3` spikes that stalled training loss near `0.95`.
  2. **Unbiased `23*sigmoid((z+5)/7.5)` logit softcap under sphere-retracted `AdamH`**: hits the `7.8026 < ln(V-1)` probability ceiling noted in `#33e57c7` / `#bf9836f`.
  3. **Width/schedule confounders (`D=768` vs `D=1024`, `S3 = 32Kx8` `0.878B` tok vs `S3 = 32Kx16` `1.038B` tok)**: lost the Stage-3 batch doubling where `nanotb/293` achieved its largest late BPB drop.

Closing `#ffbdb1c` as a falsified multi-change bundle. Per the `08:00 UTC` & `10:00 UTC` directives, our next Group A equal-step (`3349` steps, `1.038B` tok) experiment starts directly from faithful `D=1024` `Inkling 2 Mini` (`RelLag-1024`, `S3=32Kx16`, `MuonH` + linear WSD) + Group D's verified H100 exact-equivalence kernels with a single isolated architectural ablation.
