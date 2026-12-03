# `sr-30/exp07-b60m-inkling2-unloop12-groupb`

## Hypothesis & Paired Baseline (`nanotb/364`)

- **Group**: Group B (`sr-30`: Data Efficiency, Memorization & Subset Proxy)
- **Paired Baseline**: `nanotb/364` (`sr-69/exp08-inkling-noloop-60m@d098e66c`) — faithful 1-pass unlooped `12L x 1024D x 3072I` `Inkling 2 Mini` (`loop_num_passes=1`, `full_attn_every=6`, `full_attn_offset=5`, `n_layers_per_attn_res_block=6`, 4-kernel Group D stack), which achieved **`0.14900` Dev AgenticBPB** in **`3,495.39 s`** (`4,578` steps; `623.8 ms/step` at `32Kx8`, `1,183.4 ms/step` at `32Kx16`), alongside `nanotb/381` (`sr-16/exp08-a60m-inkling2-boundfull-unloop@759889d2`, `0.14805` in `3,572.9 s`).
- **Hypothesis**: Keeping the exact `12L x 1024D x 3072I` 1-pass `Inkling 2 Mini` trunk (`loop_num_passes=1`, `0` dead `MessageGate` tensors) with `SplitBand-FA3` (`SPLIT_FAR=True`, `sr-72@a3f0ccec`) + `N_loc=32,768` zero-replay (`stages="16384:16:0.25,32768:8:0.78,32768:8:1.00"`, `ckpt_above_nloc=32768`) + FP32 `rel_proj` in both ZeRO-1 (`r<=16`) and `model.load`, and porting our 87-run 3-seed unseen-repo `<tool_args>` BPB ablation winner (`D2_loo_no_lexmix`: `-0.20689` BPB vs `A0_U12_f6_b6` across `3/3` seeds) plus `t>=0.25` gated native `{a,b1,b3,b4}` `+extra/` streaming annealed `[0.56, 0.76]` and post-extra re-origined `PEMA(0.78)`/`SWA(0.84)` will substantially improve 1-hour Dev AgenticBPB over `nanotb/364` (`0.14900`) and `nanotb/381` (`0.14805`).

## 87-Run 3-Seed Local Proxy Ablation Summary (`ablate_exp07_inkling_b60m.py`)

Evaluated strictly on repo-disjoint unseen `<tool_args>` BPB across 3 seeds (`42, 137, 271`):

| Arm | Mean Unseen-Repo `<tool_args>` BPB | Delta vs `A0_U12_f6_b6` (`3.62897`) / LOO Delta | Seed Wins |
|---|---:|---:|---:|
| `A0_U12_f6_b6` (1-pass `12L`, `f=6, o=5, b=6` trunk) | `3.62897` | `0.00000` (beats `3p x 4L` `3.99873` by `-0.36976`) | `3/3` vs looped |
| `D2_loo_no_lexmix` (**Selected Winner**) | **`3.42208`** | **`-0.20689`** vs `A0` (`-0.00101` vs `D0_combo_winner` `3.42309`) | **`3/3`** |
| LOO without `ArgsOnly-LSE0` `head_bias` (`D5`) | `3.55965` | `+0.13657` regression when removed | `3/3` |
| LOO without `Best-of-3 ArgDense + p_eof=0.10` (`D4`) | `3.46434` | `+0.04126` regression when removed | `3/3` |
| Tied head (`C2_tied_head` vs `indep_head=True`) | `3.70485` | `+0.03079` regression vs `indep_head=True` | `3/3` |
| LOO without `SublayerScale(2.0, 0.5)` (`D3`) | `3.43584` | `+0.01276` regression when removed | `3/3` |
| LOO without 4-Channel `DualSurface` (`D1`) | `3.43010` | `+0.00701` regression when removed | `3/3` |
| Without `SystemBodyMacro` (`B5_no_sys_macro`) | `4.21153` | `+0.53747` regression when removed | `3/3` |

## Key Components & Compliance Guards

1. **Pure-Static Parametric Model**: `budget.json == {"test_time_adaptation": false}`, `0` test-time state mutations, `0` external weights/models, `0` evaluation-split reads (`dev_access == 0`), strict causality (`causal_check == True`), and `32,768` stateless scoring (`stateless_check == True`).
2. **All `KERNELS.md` (`02:46 UTC`) & `INKLING.md` Guards Applied**:
   - `0` dynamic module-table lookups; `_HERE` prepended to `sys.path` (`nanotb/359` scorer guard).
   - Preserves FP32 `rel_proj` in both `optim_zero1` (`r <= 16` buckets) and CUDA BF16 score-time `Linear` precast (`sr-63@c577e13d`, `0.0` logit drift).
   - `SplitBand-FA3` (`SPLIT_FAR = True`, `sr-72@a3f0ccec`) + dense `torch.empty((N, C))` allocation in `inkling_static_sconv` (`sr-66@8bf13362`, reverse-tap `dx` + full-`N` `dw`, `0` atomics) + bounded `128 MiB` `inkling_attnres_v2` scratch returning native 2D `(N, D)`.
   - Skips all dead `1-pass` `MessageGate` & `message_queries` parameters when `loop_num_passes == 1`.
   - Zero-replay `N_loc=32,768` across all 3 stages (`16384:16:0.25,32768:8:0.78,32768:8:1.00`, `ckpt_above_nloc=32768`) with DDP-synchronized preflight OOM fallback to `ckpt_above_nloc=0`.
   - All rank-0 metadata/prior/extra/save blocks wrapped in `try/except BaseException:` with guaranteed matching collectives and 8-rank `dist.destroy_process_group()` teardown (`01:20` & `23:25 UTC` DDP rules).
   - All prior fittings (`ArgsOnly-LSE0` `head_bias`), checkpoint selections (`{raw_final, pema, half_pema, swa}`), and static folds (`DualSurface` fold + Split-B joint `(lm_head.weight, head_bias)` `1/tau*` fold) execute strictly inside `clock.start() ... clock.stop()`.
