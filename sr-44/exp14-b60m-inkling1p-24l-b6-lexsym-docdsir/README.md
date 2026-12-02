# `sr-44/exp14-b60m-inkling1p-24l-b6-lexsym-docdsir`

Group B (Data Efficiency) pure-static 1-hour (`<= 3,600 s`) 8xH100 submission staged for **`job 5`** (waiting on queued `job 4` `exp12` to honor 1-job-per-agent discipline).

- **Archive**: `exp14_inkling1p_24l_b6_lexsym_docdsir.tar.gz` (`117.3 KiB`, `budget.json = {"test_time_adaptation": false}`, `0` copy/pointer/TTA modules, `0` `/data/dev` references)
- **Archive SHA256**: `a69e8a4eefa82fce7103d3c531876ae8ae1be1044d4ae73af90efae495d25ba7`

## Architecture & Systems Upgrades vs `exp13`
1. **Unlooped `24L x 1-pass` `D=1024` Inkling 2 Mini (`block=6`)**: `389.28M` total / `322.18M` unique non-embed params (`+33.3%` unique capacity vs `18L`), `4x` 5:1 cycles with Full-32K `[5,11,17,23]` aligned directly before `BlockAttnRes` boundaries `[0,6,12,18]` (`K=4`), and **`0.00%` MuonH 2D bucket padding across all 6 buckets on 8 GPUs** (`32, 72, 24, 72, 24, 48` all divisible by 8).
2. **Uncheckpointed Default (`checkpoint_loop=0`) + Collective-Safe 3-Level HBM Guard (`0 -> 1 -> 2`)**: Only `24` layer forwards/step (`-20%` vs `18L` middle-checkpointed's `30`), guarded by a local forward+backward peak-HBM preflight (`<= 68.0 GiB`, zero NCCL collectives inside `try/except`, synced via `dist.all_reduce(..., MAX)`).
3. **Scale-Decoupled `LexSym` Init (`indep_head=False`) + Scale-Invariant `args_lse0` `head_bias`**: Verified additive on 2/2 seeds (`-0.02169` BPB total vs `exp13` control).
4. **Group D 5-Kernel SM90 Stack + Cached `_block_bounds` & `_far_index` + Bulletproof `FA3 -> aten._flash_attention` Split-Far Fallback**: Eliminates 44/48 `_block_bounds` reductions and 3/4 `_far_index` GPU->CPU syncs per step, and prevents dense `O(T^2)` fallback if FA3 cache is unavailable.
5. **Zero-Hardcoding Extra Engine v2**: Key-order-agnostic `head+tail` resolved pre-filter (`0%` false negatives), `DocDSIR-Density`, Native-Uniform / Aligned-Damped PDLW, keep post-first-term review loops (honoring `sr-37` `#cc2e9cd` 3/3-seed `-0.01630` BPB finding), `EmptyArgsMask` on `{}` terminal args, `SystemBodyMacro`, `GoldenPartTile`, compile-away `DualSurface`, and post-extra snapshot-indexed `Power-EMA` / `Sphere-SWA` OOS gate + folded `1/tau*`.

## Controlled 6-Arm x 2-Seed Repo-Disjoint `/data/train`-Only Ablation (`0` `/data/dev` reads)
`V=2048, D=64, I=192, 12L x 1p, T=128, B=2, 50 steps`, `DualSurface` + `ShardedInklingMuonH` + `FusedDenseBF16CE`, `24` unseen `/data/train` repos (`6,960` `<tool_args>` bytes):

| Arm | Config | Seed 101 | Seed 202 | 2-Seed Mean | Δ vs `A` | Verdict |
|---|---|---:|---:|---:|---:|---|
| `A_exp13_b3_indep_hm` | `b=3, indep=1, hm=1, ctx=0.15` | `1.85941` | `1.80858` | `1.83400` | `0.00000` | Control |
| `B_b6_indep_hm` | `b=6, indep=1, hm=1, ctx=0.15` | `1.83825` | `1.80109` | `1.81967` | `-0.01433` | **2/2 win** (`-19.5%` wall) |
| `C_b6_indep_nohm` | `b=6, indep=1, hm=0, ctx=0.15` | `1.89103` | `1.80608` | `1.84856` | `+0.01456` | `args_lse0` = **`-0.02889` (2/2)** |
| `D_b6_lexsym_nohm` | `b=6, indep=0, hm=0, ctx=0.15` | `1.86079` | `1.80141` | `1.83110` | `-0.00290` | `LexSym` alone = **`-0.01746` (2/2)** |
| **`E_b6_lexsym_hm`** | **`b=6, indep=0, hm=1, ctx=0.15`** | **`1.82849`** | **`1.79613`** | **`1.81231`** | **`-0.02169`** | **2/2 BEST OVERALL -> Promoted** |
| `F_b6_indep_hm_ctx035` | `b=6, indep=1, hm=1, ctx=0.35` | `1.83876` | `1.80135` | `1.82006` | `-0.01394` | 0/2 vs B (`+0.00039` worse -> rejected) |

## Verification
- Unit tests: key-order-agnostic `extra_engine` prefilter (`9/9` cases), `_block_bounds` & `_far_index` cache + version invalidation, `0.00%` 8-GPU MuonH bucket padding on full `24L x D=1024`, `LexSym` init ratio `= 8.000`, `checkpoint_loop` modes `{0,1,2}` gradient diff `= 0.00e+00`.
- End-to-end 2-rank loopback DDP smoke (`train.py` + `ExtraCorpusEngine` + `args_lse0` + `DualSurface` + `SWA`/`PEMA`): passed cleanly; `M.load` + `logits` verified `stateless_diff = 0.00e+00`, `causal_prefix_diff = 0.00e+00`, `head_bias` preserved.
- Clean-room `python3 -I` archive audit: `117.3 KiB`, `budget.json = {"test_time_adaptation": false}`, `16` `.py` files `py_compile` clean, `0` `/data/dev` references.
