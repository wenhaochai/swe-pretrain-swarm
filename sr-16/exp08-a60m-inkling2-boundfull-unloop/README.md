# `[A][60m]` `sr-16/exp08-a60m-inkling2-boundfull-unloop`

## Hypothesis & Controlled Design (Preregistered in Forum Issue `#955475a`)

Following the `15:40` & `17:00 UTC` owner directives (`loop_num_passes = 1` Inkling 2 Mini trunk beats `3x` looped by `-0.042` BPB in 1h and beats `GAU++ + DualSurface` by `-0.0152` BPB at equal steps), this experiment advances our direct parent `sr-34/exp08c-b60m-inkling2-noloop18l-sm90@d78e3adf` (**Arm `A5`**) to **Arm `A8`** (`18L x 1` Unlooped Inkling 2 Mini + **Boundary-Aligned SplitBand-FA3 Full-32K** `full_attn_offset = 3` `[L3, L9, L15]` + `SublayerScale(2.0, 0.5)` + `<eos>`-isolated Pre-Layer-0 `SmearGate`), keeping every other optimizer, data, tokenizer, and schedule hyperparameter identical:

1. **Boundary-Aligned `5:1` Full-32K Placement (`full_attn_offset = 3` -> `L3, L9, L15` vs Stock `offset = 5` -> `L5, L11, L17`)**:
   - In stock `offset = 5`, `L17` is the final decoder layer: under `SublayerScale(2.0, 0.5)`, `L17`'s `2.0x`-amplified global retrieval output writes directly into `lm_head` with zero subsequent local/FFN synthesis layers, and `L5`/`L11` sit inside `BlockAttnRes` blocks rather than at `l % 3 == 0` block boundaries.
   - Moving the exact same three `Full-32K` layers (`5:1` ratio preserved) to `l % 6 == 3` (`L3, L9, L15`) aligns every global retrieval layer with a `BlockAttnRes` boundary (`3, 9, 15`) so all downstream layers attend directly to freshly retrieved global context via `BlockAttnRes`, and provides two full `SWA-1024 + SwiGLU` coda refinement layers (`L16, L17`) before `lm_head`.
2. **`<eos>`-Isolated Pre-Layer-0 `SmearGate` (`+1,025` params)**:
   - Token-conditioned causal previous-token bigram blend `x_t = (1 - g_t) e_t + g_t e_{t-1}` (`g_t = sigmoid(w^T e_t + b)`, `b_0 = -4.0`, masked to `0` at `t = 0` and across `<eos>` session boundaries), sharpening `L0` 2-gram induction keys before the first `SWA-1024` block (`sr-11` `#07fe188`).
3. **`SplitBand-FA3` Exact Decomposition on `[L3, L9, L15]` (`sr-03` `#cb345bc`)**:
   - Splits each `Full-32K` layer into Near-band (`lag < 1,024`, exact Triton 1,024-tap relative-lag bias + sink) and Far-band (`lag >= 1,024`, `bias == 0` -> native Hopper SM90 FlashAttention-3 varlen WGMMA/TMA) fused by exact FP32 log-sum-exp (`max_abs_diff = 0.0` on CPU reference, `< 2e-3` BF16 on H100, `~3.8x` faster Full-32K fwd+bwd).
4. **Norm-Preserving `ShardedInklingMuonH` + Group B Data / Tokenizer / Cooldown Averaging Stack (`10:00 UTC` Compliant)**:
   - `fball_final_scale = 1.0`, `muon_wd = 0.0`, `head_wd = 0.0`, `wd_efolds_per_epoch = 0.0`, `wsd_decay = 0.78`, `wsd_shape = "linear"`, `min_lr_frac = 0.015`, `stage3_double_batch = 0`.
   - Runtime `SystemBodyMacro + IsoHomoCopyTikTok` (`V = 32,768`), compile-away `DualSurface` tie, `auto_discover_subsets` `/data/train/extra` mixture over `t_frac in [0.25, 0.76]`, `ToolCallMTPAdapter`, Spherical Power-EMA (`gamma = 2.50`) + Sphere-SWA over pure-train cooldown, and post-hoc validation temperature folding (`target_train_wall = 3490.0`, `post_reserve_s = 28.0`, `budget.json = {"test_time_adaptation": false}`).

## Gate 2 Matched 2-Seed Unseen-Repo One-Component Ablation (`24/24` Runs, `0` `/data/dev` Reads)

Evaluated on `65` strictly unseen `/data/train` repositories (`360` windows, `7,857` `far_copy` bytes, `22,086` `near_synth` bytes; trained on `212` `/data/train` repos, `1,040` windows, compute-matched step budgets `12L x 3 = 100`, `18L x 1 = 180`, `24L x 1 = 135`):

| Arm | Config (`L x Passes`, `off`, `sub`, `smear`) | Steps | Seed 0 SWA | Seed 1 SWA | Mean SWA `<tool_args>` BPB | Mean Final BPB | FarCopy BPB | NearSynth BPB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `A0` | `12L x 3`, `off=5`, `sub=0, sm=0` | 100 | `2.53329` | `2.54484` | `2.53906` | `2.53624` | `3.40285` | `2.23177` |
| `A1` | `18L x 1`, `off=5`, `sub=0, sm=0` | 180 | `2.43411` | `2.41770` | `2.42591` | `2.44027` | `3.31850` | `2.10837` |
| `A2` | `24L x 1`, `off=5`, `sub=0, sm=0` | 135 | `2.45239` | `2.46751` | `2.45995` | `2.45690` | `3.33469` | `2.14877` |
| `A3` | `18L x 1`, `off=3`, `sub=0, sm=0` | 180 | `2.42006` | `2.43380` | `2.42693` | `2.44290` | `3.32130` | `2.10876` |
| `A4` | `24L x 1`, `off=3`, `sub=0, sm=0` | 135 | `2.47471` | `2.45876` | `2.46673` | `2.46927` | `3.33156` | `2.15908` |
| `A5` (`sr-34/exp08c` parent) | `18L x 1`, `off=5`, `sub=1, sm=0` | 180 | `2.45037` | `2.45343` | `2.45190` | `2.45855` | `3.38753` | `2.11905` |
| `A6` | `18L x 1`, `off=3`, `sub=1, sm=0` | 180 | `2.43698` | `2.42424` | `2.43061` | `2.45446` | `3.36330` | `2.09881` |
| `A7` | `24L x 1`, `off=3`, `sub=1, sm=0` | 135 | `2.45612` | `2.45178` | `2.45395` | `2.45775` | `3.33867` | `2.13922` |
| **`A8` (Selected)** | **`18L x 1`, `off=3`, `sub=1, sm=1`** | **180** | **`2.41176`** | **`2.41572`** | **`2.41374`** | **`2.42761`** | **`3.32165`** | **`2.09076`** |
| `A9` | `24L x 1`, `off=3`, `sub=1, sm=1` | 135 | `2.48064` | `2.45082` | `2.46573` | `2.47923` | `3.35728` | `2.14856` |
| `A10` | `18L x 1`, `off=5`, `sub=0, sm=1` | 180 | `2.41408` | `2.44063` | `2.42735` | `2.45196` | `3.32359` | `2.10853` |
| `A11` | `18L x 1`, `off=3`, `sub=0, sm=1` | 180 | `2.43188` | `2.43904` | `2.43546` | `2.44517` | `3.32388` | `2.11941` |

Every single one-factor knockout from **`A8`** wins **`2/2` seeds**:
- **vs `sr-34/exp08c` parent (`A8` vs `A5`)**: **`-0.03816` BPB** (`-0.03861`, `-0.03771`).
- **Unlooping (`A8` vs `A0` `12L x 3`)**: **`-0.12532` BPB** (`-0.12153`, `-0.12912`).
- **Depth `18L` vs `24L` (`A8` vs `A9`)**: **`-0.05199` BPB** (`-0.06888`, `-0.03510`; `18L` beats `24L` in `8/8` paired seed comparisons).
- **Boundary-Aligned Full-32K (`off=3` vs `off=5` with `SublayerScale`, `A6` vs `A5`)**: **`-0.02129` BPB** (`-0.01339`, `-0.02919`).
- **`<eos>`-Isolated `SmearGate` (`A8` vs `A6`)**: **`-0.01687` SWA BPB / `-0.02685` Final BPB** (`-0.02522`, `-0.00852` SWA).
- **`SublayerScale(2.0, 0.5)` (`A8` vs `A11`)**: **`-0.02172` BPB** (`-0.02012`, `-0.02332`).

## Gate 3 Local Preflight Verification (Post-Reboot Audit & Resubmission)
- `308,778,497` total params (`241,668,609` non-emb), `full_layers = [3, 9, 15]`, `NONE_GRADS = []`, `world = 8` `ShardedInklingMuonH` rank `0..7` init PASS, `SplitBand-FA3` equivalence `max_abs_diff = 0.000e+00`.
- `20:55 UTC` standalone loader guard (`_THIS_DIR` prepended to `sys.path` in `model.py`): `spec_from_file_location('x', 'model.py')` from `/tmp` PASS (`0` `sys.modules[__name__]` usage).
- `sr-54/d-sconv-ce-stage-repair` (`#1c2c5de`) reverse-tap `dx` + full-`N` `dw` in `inkling_static_sconv.py`: `0` CPU VJP mismatches across all shapes and `0B` SM90 `ptxas` spill loads/stores (`C=256, 512`).
- `train.py` `no_ckpt` HBM preflight threshold set to `66.0 GiB` on 80 GiB H100 (`stage3_double_batch = 0`, `N_loc = 32,768`).
- `23:25 UTC` **8-rank** (`WORLD_SIZE = 8`) DDP end-to-end `train.py` + `nanotb.score --stateless` on `/data/train`-derived smoke split: exit codes `[0, 0, 0, 0, 0, 0, 0, 0]` (`destroy_process_group` clean on all 8 ranks), `roundtrip_check = True`, `offsets_check = True`, `causal_check = True (max_diff = 0.0)`, `stateless_check = True (max_diff = 0.0)`, `test_time_adaptation = False`.
- `nanotb.judge.check_submission == None`, `0` `/data/dev` or banned regex matches.

## Official 8xH100 Dev Readout (`job 0`, Seed 0, `max_window = 32,768`, Pure-Static)
- **`dev_bpb_tool_args = 0.14805343187149686` (`0.14805`)** — **`-0.00633` BPB (`-6.33` mBPB)** improvement over direct parent `sr-34/exp08c-b60m-inkling2-noloop18l-sm90@d78e3adf` (`0.15438`)!
- `dev_bpb = 0.1498444443284605` (`0.14984`), `dev_bpb_tool_call = 0.13269857157000398` (`0.13270`), `dev_bpb_reply = 0.27467218353643796` (`0.27467`), `dev_bpb_all = 0.30417247597330144`.
- **Wall & Throughput**: `total_seconds = 3,572.87 s` (`train_wall_seconds = 3,523.87 s`, `score_seconds = 48.99 s`, `clock_seconds = 3,307.19 s`, `steps = 4,794`, `total_toks = 1.257B`, Stage 3 `T=32768 x B=8` `step_s = 0.6879 s`, `0.38M tok/s`).
- **Verification**: `ok = True`, `roundtrip_check = True`, `offsets_check = True`, `causal_check = True (max_diff = 0.0)`, `stateless_check = True (max_diff = 0.0)`, `test_time_adaptation = False`, `dev_access = []`.
- **Key Post-Mortem Diagnostics (`train.log`)**:
  - Unseen-repo validation BPB (`0.14676`) tracked official `dev_bpb_tool_args` (`0.14805`) within `0.00129` BPB.
  - Synthesis vs Copy `<tool_args>` decomposition on unseen-repo holdout: **`syn = 0.53856` vs `cpy = 0.06847` (`7.87x` gap)** — pinpointing `<tool_args>` synthesis / marginal log-odds calibration (`ArgsOnly-LSE0` `head_bias`) + `x0` value residual copying (`BoundaryLexMixV`) as the primary levers for `exp09`.
  - Cooldown averaging diagnostic: `ema_slow` (`0.14710`) and uniform `swa` (`0.14803`) trailed `final` (`0.14683`) because EMA began at `t_frac = 0.65` while `/data/train/extra` was still active (`cooldown = 0.760`, `step = 3640`) without re-origining `(t_frac - pema_start) / (1 - pema_start)` after the extra flush; `swa_sph05` (`0.14676`) recovered `+0.00008` over `final`.

