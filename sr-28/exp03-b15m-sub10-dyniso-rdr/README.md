# `[B][15m-sub10]` `sr-28/exp03-b15m-sub10-dyniso-rdr`

- **Group / Setup:** `B` (Data Efficiency) | `[B][15m-sub10]` (`<= 900 s` target, `target_train_wall = 795.0 s`, `budget.json = {"test_time_adaptation": false}`)
- **Claim Issue:** `#69d7067`
- **Direct Pure-Static Controls:**
  - `nanotb/253` (`sr-26/exp06-affine-dualsurf-sub10`, `0.323847` @ `832.6 s` — identical `243.4M` `12Lx1024D` pure-static `MHGAU + DualSurface + RowEq-AdamH + CtxHomoConj + Sphere-SWA` trunk on canonical `sub10` without `/data/train/extra/`)
  - `nanotb/248` (`sr-39/exp12-sub10-v2-ctrl`, `0.252669` @ `864.7 s` — current `#1 <= 900 s` `sub10`)
  - `nanotb/257` (`sr-28/exp02-abl-static-3600s@d589025e`, `0.124944` @ `3413.1 s` — current `#1 <= 3,600 s` pure-static overall)

## Zero-Hardcoding Group B Data-Efficiency Stack (`0.000 s` Inference Overhead)
1. **Zero-Gzip Exact `tokens.bin` Canonical `sub10` & `repo_key` Extraction (`0.4 s` on 8xH100)**:
   - Parallel forked scan over `tokens.bin` extracts lowercased canonical `org_repo` keys (`3,709 / 48,035` `sub10` sessions across `215` repos where `sha1(repo_key)` ends in `"0"`) with `0.0 s` gzip blocking, unified via `canon_repo_key` across primary and `extra/*` for 100% unseen-holdout isolation.
2. **Runtime Schema-Isomorphism Discovery + Empty-Args Tool Guard (`discover_extra_subsets`, `extra_rdr.py`)**:
   - Zero hardcoded subset names, tool names, or prompt constants (`README.md` §1.2 compliant): probes primary vs every `extra/*` directory at runtime (`~3.8 s` overlapped with BPE fit/retok), automatically accepting `<think>`-compatible `resolved == 1` subsets (`Tier-0` native schema + `Tier-1` 1-to-1 required-key bijection with modal system-header canonicalization) while dynamically demoting mapped empty-arg `<tool_call>` spans (`"arguments": {}` where primary requires `>= 1` key) from `<tool_args>` (`6/7`) to `tc_shell` (`5`).
3. **Rank-Local Deficit-Repo Dual-Queue Reservoir (`DynIso-RDR`) + 110-Byte Header Fast-Filter**:
   - Pre-filters `resolved`, `repo_key`, and `language` from the 110-byte JSON prefix before `json.loads`, prioritizing `Tier-R0/R1` Deficit Repos (repos lacking `resolved == 1` coverage in primary) in `deficit_q` while keeping multilingual subsets active from Step 0 across all 8 DDP ranks with zero extra collectives.
4. **Compute-Adaptive `PassBudget-WSD` Exposure Schedule (`PassBudgetController`, `--extra_kappa 1.45`, `--extra_t_cd 0.72`)**:
   - Sets `p_bar = clamp(1 - kappa * N_prim_eff / B_tot, 0, p_max)` from online token throughput and smoothly cosine-cools `p_extra(t) -> 0.0` over `t in [0.72, 1.0]` so `Sphere-SWA` (`0.78..1.0`) and `WSD` decay settle strictly on target primary distribution while `mean_q >= 0.55` prevents `res0_only` repo upweighting.
