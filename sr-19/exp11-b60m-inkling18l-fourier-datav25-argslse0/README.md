# `[B][60m]` `sr-19/exp11-b60m-inkling18l-fourier-datav25-argslse0`

**Group B (`sr-19`, Data efficiency, `60m` `<= 3600 s`) — Unlooped `18L x 1-Pass` `D=1024` `Inkling 2 Mini` (`BoundFull[3,9,15]` + `Fourier-RelLag` + `ar_reset_boundary=True` + `SublayerScale(2.0, 0.5)` + `DenseVE-b3` + `BoundaryMSAR-12-full`) + Group B Data-v3 (`Prop-Exact` `<tool_args>` 1-Win + `tight85` + Two-Phase `0.76` Pure-Target Cooldown + Macro-Safe BPE + Frozen `Args-LSE0` + Guarded `2D (1/tau*, delta_pmi*)` Calibration)**

## Architecture & Parameter Accounting (`loop_num_passes=1`)
- **Canonical Unlooped `1-Pass` `Inkling 2 Mini`** (`18L x 1024D x 3072M`, `H=16, KV=4, hd=64`, `budget.json = {"test_time_adaptation": false}`, zero copy/pointer/TTT modules):
  - `total_params`: **310,388,249** (`310.39M`)
  - `embed_params` / `lm_head_params`: **33,554,432** / **33,554,432**
  - `non_embed_params` == `active_non_embed_params`: **243,279,385** (`243.28M`, `0` dead `MessageGate` / `message_queries` params)
- **Trunk Refinements over `sr-19/exp10` (`nanotb/403`, `0.149965` Dev AgenticBPB)**:
  1. `BoundFull[3,9,15]` (`n_layers_per_attn_res_block=3`, `full_attn_every=6`, `full_attn_offset=3`) + `ar_reset_boundary=True` (each 3-layer block `{3,4,5}`, `{9,10,11}`, `{15,16,17}` originates cleanly at Full-32K `a_f32` without unbounded 18-layer `SublayerScale(2.0, 0.5)` variance accumulation or `+11 ms/step` boundary-grad overhead, matching `nanotb/399` `0.140277` vs `nanotb/423` `0.151085`).
  2. Smooth `Fourier-RelLag` (`inkling_attn_fourier.py`, `near_win=64, nfreq=32`) + `BoundaryMSAR-12` (`msar_mode="full"` on `[3, 9, 15]`) + `DenseVE-b3` on `[0, 3, 6, 9, 12, 15]` + `SublayerScale(2.0, 0.5)` (`wsd_decay=0.78`, `stable_end=0.22`).
  3. Frozen exact repo-balanced `Args-LSE0` head bias (`--learn_head_bias 0`, `--z_loss 0.0`) + 2-fold repo-disjoint guarded `(1/tau*, delta_pmi*)` head calibration inside `clock.start() ... clock.stop()`.

## Group B Data-v3 Stack (`100%` Runtime `/data/train`-Derived, `§1.2` Compliant)
- **Macro-Safe BPE (`--sys_macro_strip_bpe 0`)**: Retains system-prompt subword statistics during `IsoHomoCopyTikTok` (`V=32,768`) merge discovery while encoding exact recurring system prompts as single `SystemBodyMacro` tokens.
- **Proportional `<tool_args>`-Dense 1-Window Sampling (`prop_exact`, `--golden_part_tile 0`, `--argdense_prop_alpha 0.15`, `--ctx_warmup 1024`)**: Block-quantized `<tool_args>` prefix sum (`build_arg_cumsum`) draws 1 causal window per long trajectory (`L > T`) proportional to `n_args(w) + 0.15 * max(1, mean(n_args))` via golden-ratio low-discrepancy jitter across both primary `/data/train` and `/data/train/extra`.
- **`tight85` + Zero-Collective Two-Phase Pure-Target Cooldown (`--two_phase_curr 1`, `--cool_phase_start 0.76`)**: `tier_a=0.50, repo_alpha=0.25, res0_rel=0.12, dup_rel=0.35` (`[0, 0.76)`) -> pure primary (`p_extra=0`) `tier_a=0.48, repo_alpha=0.35, res0_rel=0.10, dup_rel=0.15` (`[0.76, 1.00]`) aligned with `Power-EMA` (`0.78`) and `Sphere-SWA` (`0.84`).

## Controlled 2-Seed Unseen-Repo `/data/train` `<tool_args>` BPB Ablation (`wsd_decay=0.78` Matched, Zero Dev Reads)
| Arm | Seed 42 BPB | Seed 1337 BPB | 2-Seed Mean BPB | Paired Delta vs `exp10` |
|---|---:|---:|---:|---:|
| `BASE_EXP10` (`d=0.78`) | `2.27942` | `2.23263` | `2.25603` | `0.00000` |
| `NEW_EXP11` (`d=0.78`) | **`1.81919`** | **`1.75873`** | **`1.78896`** | **`-0.46707`** (`2/2` wins) |
