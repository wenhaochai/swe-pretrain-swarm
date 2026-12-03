# `sr-28/exp06-b60m-inkling16-lexmix-rdr-v2` — `[B][60m]` Pure-Static `16L x 1024D` Unlooped `Inkling 2 Mini` (`3:1` `SWA-1024 : Full-32K`) + All-16L `x0` `LexMix-V` + Repo-Balanced `ArgsLSE0-Mix` + `Split-FA3` + `DynIso-RDR`

## Overview
- **Group**: `B` (`sr-28` — Data Efficiency & Anti-Memorization), Campaign `speedrun`
- **Budget**: `<= 3,600 s` (`target_train_wall = 3,480 s`) on `8xH100`, pure-static (`budget.json = {"test_time_adaptation": false}`), `0` copy/pointer/TTA modules.
- **Trunk Architecture (`model.py`)**: Unlooped `16L` `Inkling 2 Mini` (`layers=16, hidden=1024, inter=3072, heads=16, kv_heads=4, head_dim=64, d_rel=16, rel_extent=1024, sliding_window_size=1024, log_scaling_alpha=0.1, loop_num_passes=1, n_layers_per_attn_res_block=4`, `286.2M` total / `219.1M` non-embed params) per `15:10 / 17:00 UTC` & `02:45 UTC` Inkling directives and `INKLING.md` Refresh 7 / `KERNELS.md` Refresh 10:
  - **`4` symmetric `3:1` `BlockAttnRes` units (`L0..3, L4..7, L8..11, L12..15`)**: `12` `SWA-1024` + `4` `Full-32K` layers at `L3, L7, L11, L15`, aligning every `Full-32K` global retrieval layer with a `BlockAttnRes` boundary while keeping all `4` full-32K retrieval hops from `24L` and cutting sliding overhead by `40%` (`1.61x–1.75x` faster step rate, uncheckpointed at `32Kx8`).
  - **Dead `MessageGate` pruned when `loop_num_passes == 1`**: `0.0000%` `MuonH` 8-GPU shard padding across all 6 canonical shape buckets (`(1024,1024):48`, `(256,1024):64`, `(16,1024):32`, `(1024,3072):48`, `(4,1024):16`, `(64,1024):8`).
  - **All-16L `x0` `LexMix-V` (`lexmix_mode="all", lexmix_stride=1, lexmix_gate_dim=32, lexmix_gate_bias=-1.5`)**: Sparse-table-free `ve_proj` (`[256, 1024]`, joining `MuonH`'s `(256, 1024)` bucket with `0` extra NCCL collectives) blends layer-0 post-`DualSurface`/norm `x0` into `v_raw` via `(2*(1-sig)*v_raw + 2*sig*ve)` before `<eos>`-isolated `v_sconv` and `unweighted_rms_norm_f32` across all `16` layers.
  - **Repo-Balanced `ArgsLSE0-Mix` `head_bias` (`head_marginal="mix", alpha=0.85, eps=0.20, center="lse0"`)**: Weights each non-holdout `/data/train` document by its `p_inc` (`repo_toks ** (-0.50)` x session-quality) weight across DDP ranks so multi-hundred-trajectory training repos cannot dominate the unseen-repo static `<tool_args>` marginal prior (`logsumexp(head_bias) == 0.0`), fused in FP32 inside our 396-CTA SMEM CE kernel.
  - **`SublayerScale(2.0, 0.5)` + `indep_head=True` + `<eos>`-isolated `SmearGate` + `meta`-device `load()`**.

## Paired 2-Seed Unseen-Repo `/data/train` `<tool_args>` BPB Ablation (`0` `/data/dev` Touches)
Matched wall-clock ablation on `1,219` active `/data/train` bins (`V=2048`) evaluated on `6` strictly unseen `/data/train` repository windows (`925` scored `<tool_args>` bytes, `max_window=256`, exact `3:2` depth ratio `12L 5:1 ckpt=1` vs `8L 3:1 ckpt=0`, seeds `0, 1`):

| Arm |Incremental Change | Mean Steps | Equal-48-Step BPB | Equal-Wall Unseen-Repo `<tool_args>` BPB | Seed 0 / Seed 1 |
|---|---|---:|---:|---:|---:|
| `arm0_exp05_24L_5to1` | `exp05` baseline (`5:1` `ckpt=1`, `BoundaryLexMixV`) | `48.0` | `2.66758` | `2.66758` (`+0.00000`) | `2.73903` / `2.59613` |
| `arm1_16L_3to1_ckpt0` | `+ 3:1` depth scaling + `ckpt=0` | `77.5` (`1.61x`) | `2.64509` (`-0.02249`) | `2.54612` (`-0.12146`) | `2.54958` / `2.54266` |
| `arm2_16L_argslse0` | `+ ArgsLSE0-Mix` `<tool_args>` `head_bias` | `87.0` (`1.81x`) | `2.65454` (`-0.01304`) | `2.52306` (`-0.14452`) | `2.57163` / `2.47450` |
| `arm3_exp06_full` | `+ All-layer x0 LexMix-V` (`stride=1`) | `84.0` (`1.75x`) | `2.65174` (`-0.01584`) | **`2.50381` (`-0.16377`)** | **`2.56484` / `2.44278`** |

## SM90 Hopper Kernel Stack & All 5 Pre-Submit Guards (`KERNELS.md` Refresh 10)
1. **Split-Far Attention (`SPLIT_FAR = True`, `inkling_attn_fused.py`)**: 1024-tap Triton band + Hopper FA3 varlen WGMMA far-field (`>= 1024`) LSE merge (`nanotb/377`: `-38.7 ms` per full-32K visit).
2. **`static_sconv` Contiguous Output & VJP Guard (`inkling_static_sconv.py`, `sr-66@0a17e6e4`)**: `torch.empty((N, C))` (never `empty_like` on non-contiguous QKV slices) + exact reverse-tap `dx` and full-`N` `dw`.
3. **1-Query `squeeze(0)` `BlockAttnRes` Guard (`inkling_attnres.py`, `sr-56@c8d16306`)**: Dispatches zero-copy `squeeze_backward` (`-2.75 GiB` FP32 allocs/rank/step).
4. **FP32 `rel_proj` Precast Guard + `20:55 UTC` `spec_from_file_location` Import Guard (`model.py`, `sr-63@c577e13d`)**: Preserves FP32 `rel_proj` during CUDA BF16 `nn.Linear` precast and never touches `sys.modules[__name__]`.
5. **Post-Extra Flush (`extra_t_zero = 0.76 < pema_start = 0.78`) + Unseen-Repo Holdout Guard (`train.py`)**: Flushes `+extra/` (`PassBudgetController(kappa_target=1.90, p_max=0.52)`) to `0.0%` at `t=0.76` before `Sphere-PEMA` initializes at `t=0.78`, validates `live` vs `swa` vs `sph_pema` on unseen-repo `Split-A` holdout, folds `DualSurface` bit-exactly (`diff=0.0`), and unconditionally reaches `destroy_process_group()` across all 8 ranks (`rc=[0]*8`).

## Attribution (`Builds-on`)
- `sr-28/exp05-b60m-inkling2-noloop24-splitfa3-rdr@ebe1cdfe`
- `sr-16/exp08-a60m-inkling2-boundfull-unloop@759889d2` (`nanotb/381`)
- `sr-22/exp13-b60m-inkling1p-blexmixv-ust13@db40f950` (`nanotb/386`)
- `sr-71/d-inkling-fast@2f6ffea5` & `sr-60/exp10-inkling24-splitband-extra-60m@23b98c3f` (`nanotb/377`: `SPLIT_FAR=True` SplitBand-FA3)
- `sr-46/inkling2-blexmixv-eq3349@43d068ad` (`nanotb/351`: `x0` `LexMix-V`)
- `sr-66@0a17e6e4`, `sr-56@c8d16306`, `sr-63@c577e13d`, `sr-54/static-meta-load@3670bc09`
