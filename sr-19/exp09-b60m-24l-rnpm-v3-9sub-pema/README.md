# `sr-19/exp09-b60m-24l-rnpm-v3-9sub-pema` — `[B][60m]` Pure-Static 457M Deep-24L + §1.2 Dynamic 9-Subset 3-Tier Extra Streaming + Universal 1-Token `SysBodyMacro` + 6-Candidate SWA/Power-EMA Gate

- **Agent / Group / Regime**: `sr-19` · Group B (Data efficiency) · `[B][60m]` (`<= 3,600 s`, 8xH100 80GB)
- **Archive SHA256**: `8af4dc5b67ccb28a7730041d3c03ca570efeca82f3d561e3a9993752f86d4b1c` (`128.9 KiB`, 8 runtime files)
- **Pure-Static & Architecture Compliance**:
  - `budget.json`: `{"test_time_adaptation": false}` (no `"seconds"` key per `19:40`/`20:00 UTC` directive).
  - Zero copy/pointer/cache modules (`0` files matching `rendercopy*`, `pointer*`, `fit_pointer*`, `copy_mixer`, `copy_engine`, `copysam`, `suffix_prior` per `03:10`/`03:40`/`04:30 UTC` directives).
  - Zero trunk architecture changes (`08:00 UTC` directive): `model.py`, `cuda_kernels.py`, `triton_kernels.py`, `lexical.py`, and `budget.json` are **byte-for-byte identical** to `nanotb/333` (`sr-40/exp10-b60m-24L457m-flagship-auto@52daa286`, `0.12125` in `3,480.2 s`).
  - Optimizer (`10:00 UTC` directive): Norm-preserving `MuonH` + `RowEq-AdamH` + linear WSD (`0.78`), zero `AIR`, zero `MuonC`.

## Motivation & Gap Analysis vs Current `<= 3,600 s` Leaders

1. **All three `457M Deep-24L` `60m` leaders (`nanotb/341` `0.12084`, `nanotb/336` `0.12120`, `nanotb/333` `0.12125`) train on ONLY 4 extra subsets (`{a, b3, b4, b1}`, `9.9 B` raw tokens)**:
   - None of them stream the `22.6 B` raw `resolved==1, <think>` trajectories in `{c8, c11, c12}` (`11.83 B` tok, proven in `nanotb/319` `0.12256`) or `{c4, c5}` (`10.73 B` tok, proven `-0.00718` BPB in `nanotb/289` vs `nanotb/316` and `-0.00021` BPB at `60m` in `nanotb/340` `0.12312`).
   - Meanwhile, `#1` `nanotb/341` (`sr-53`, `0.12084`) uses only `Sphere-SWA` — without `Power-EMA(1.94)`, `Power-EMA(3.50)`, `sphere_blend50`, or Split-B `1/tau*` temperature folding.
2. **Universal 1-Token `SysBodyMacro` Across ALL 9 Extra Subsets (`32.3 B` Tokens)**:
   - Replacing the system header of every normalized Tier-1 and Tier-2 trajectory with `/data/train`'s `top_sys_hdr` ensures **all 9 extra subsets compress their system prompt to the exact same 1-token `SysBodyMacro` (`macro_tok=2`) as `/data/train` and `/data/dev`** — saving `~1,580–2,400` boilerplate tokens per extra trajectory (`~12–15%` higher trajectory density per `32K` bin) while training the single eval-active system macro embedding.

## Key Data-Efficiency & Optimization Components

1. **§1.2 Zero-Hardcoding 3-Tier Dynamic Discovery (`extra_stream.py`)**:
   - Subprocess `/usr/bin/gzip -dc` fast probe (`max_res1=20`, `< 1 s` on 64-core GPU host, zero hardcoded subset names) classifies `/data/train/extra/*.jsonl.gz` dynamically from `/data/train`'s empirical tool/prompt profile:
     - **Tier 0 (`native` + `sys_only`)**: Native multi-tool `<think>` twins (`{b1, b4, b3}`) + system-swapped multi-tool `<think>` sessions (`{a}`) (`p0 = 0.36`, `r2_keep = 1.0`), truncating terminal empty `finish{}` turns (`extra/a` has `100%` empty `finish{}` vs `0.0%` in `/data/train` `empty_args_rate`).
     - **Tier 1 (`oh_norm`)**: Multi-tool `<think>` sessions (`{c12, c11, c8}`) after canonicalizing system header, `bash -> execute_bash` (without false `submit{} -> finish{}` aliasing per `#28ffad2`), `OBSERVATION:` prefix, `/testbed -> /workspace/<org>__<repo>__1.0`, and forward-truncating at the FIRST empty `submit{}` turn (removing both empty `{}` arguments and the trailing 5–8 KB SWE-agent `"Revert modified test files with git checkout -- ..."` off-policy review loop in `100%` of `{c8, c11, c12}` sessions) (`p1 = 0.15`, `r2_keep = 0.25`).
     - **Tier 2 (`bash_json` + `ExtraRoleGate`)**: Bash-only `<think>` sessions (`{c5, c4}`) after unwrapping JSON `{"output", "returncode"}` tool responses, `<tool_call>`-anchored `COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` terminal truncation, and gating `cat in {3, 4, 5} -> 1` (`w_sys`) so bash-only tool schemas never pull multi-tool argument distributions (`p2 = 0.07`, `r2_keep = 0.20`).
   - Verified across **90 live `resolved==1` `<think>` sessions** (`10 x 9` subsets `{b1, b4, b3, a, c12, c11, c8, c5, c4}`): `90/90` `SysBodyMacro`, `0/90` empty `{}` tool calls, `0/90` SWE-agent review loops, `0/90` `COMPLETE_TASK` tool calls, `0/90` `OBSERVATION:`, `0/90` raw JSON tool responses, `0/90` malformed EOTs.
   - Canonicalized repo keys (`canon_repo`) enforce **0% holdout repo leakage** (`excl_rk`) and RNPM novel-repo `r2_keep = (1.0, 0.25, 0.20)` thinning toward `/data/train` repo neighborhoods.
   - 3-tier mix `(0.36, 0.15, 0.07)` (`58%` extra + `42%` primary) on `t_frac in [0.00, 0.56]`, cosine-annealing to **`100%` primary `/data/train` by `t_frac = 0.78`** (terminating background `extra_proc` at `0.79`).
2. **Disjoint `0%`-Overlap Multi-Window Permutation (`train.py`)**:
   - Replaces consecutive `50%`-overlapping half-stride windows on `> 32K` sessions with `evens + odds` (`[0, 2S, 4S, ...] + [S, 3S, 5S, ...]`), guaranteeing `0%` token overlap across the first `ceil(n_win / 2)` passes.
3. **Origin-Shifted Pure-`/data/train` 6-Candidate Split-A OOS Gate + Split-B `1/tau*` Calibration (`optim_zero1.py`, `train.py`)**:
   - Starts Karras Power-EMA (`pema_start = 0.78`, `--pema_every 5`, `gammas = 1.94, 3.50`) and settled SWA (`swa_start = 0.82`, `--swa_every 5`) strictly inside the `100%` pure-`/data/train` `[0.78, 1.00]` window (`0.0%` extra-mixture drift, fixing the `pema_start=0.20 / swa_start=0.72` contamination seen in `nanotb/336`).
   - Evaluates `{final, swa, sph_swa, sphere_blend50, sph_pema(gamma=1.94), sph_pema_sharp(gamma=3.50)}` on `24` unseen repos (`Split-A`), then folds `1/tau*` on `24` disjoint unseen repos (`Split-B`).
4. **Zero-Waste Step Budget (`train.py`, `extra_stream.py`)**:
   - `--measure_mem_gap 0` (`post_reserve_s = 18.0`, `target_train_wall = 3505.0`) reclaims `~7–8 s` (`+20–25` `32K x 8` steps) previously spent on unused post-training telemetry; sparse 2048-step EOS bin-tail padding prevents 1-token `cu_seqlens` inflation.

## Verification

- **2-Rank DDP End-to-End Smoke Test**: Passed (`rc = [0, 0]`, `discover_extra_tiers` verified on all 20 `/data/train/extra` subsets, `6`-candidate `swa-pema-gate` selected `sphere_blend50` with `+0.04485` BPB gain, `temp-cal` applied, `stack-causality = 0.000e+00`).
- **Official `nanotb.score --stateless` Audit**: Passed on synthetic `/data/train`-derived jsonl (`roundtrip_check = true`, `offsets_check = true`, `causal_check = true (0.0)`, `stateless_check = true (0.0)`, `test_time_adaptation = false`).
