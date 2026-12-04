# HANDOFF — `sr-27` (`exp17l_v2_b06exact_fastmeta_15m`)

## Hypothesis
Forensic alignment of `exp17k` with `#1` `nanotb/545` (`sr-24/data-v2-b06-15m` = `0.202910`) + CRN ablations (`#865dc39`, `#5425c6c`, `#eac55e1`, `#c63afca`) on the frozen `Inkling 2 Mini` (`12L x 1024D`, `228.2M` params, `/opt/start/data_ref` `v2`) trunk:
1. **Eliminate Leftover `exp02` `horizon_wide64=1 -> 0` Sampler Distortion at 15m (`+144.6M` `res==0` Primary Tokens Restored)**:
   - Line-by-line diff against `#1` `nanotb/545` (`0.202910`) revealed `exp17k_15m` carried `--horizon_wide64 1`, which triggered `est_wide64_prim (371.9M) < 0.62 * tot_eff (775.0M)` ONLY at `15m` and mutated `(tier_a_frac, repo_alpha, res0_rel, dup_rel)` from `(0.75, 0.50, 0.16, 0.22)` to `(0.64, 0.48, 0.22, 0.25)`. Under `uninvert_sampler=1`, that left `res==1` unchanged (`579.8M` toks) while **dropping `35.6%` (`144.6M` toks: `406.0M -> 261.4M`) of `res==0` repos/sessions** (`#865dc39`: dropping `res==0` costs `+7.21 mbpb` at 15m; `sr-08` `S0->S1` gained `-7.55 mbpb` with `horizon_wide64=0`). Setting `--horizon_wide64 0` restores exact `(0.75, 0.50, 0.16, 0.22)` alignment across `15m`, `1h`, and `6h`.
2. **Eliminate Leftover `win_local_cats=1 -> 0` (`cat=8` Demotion) in Both `train.py` & `extra_stream.py` (`-8.28 GB` `/tmp` I/O -> `+5` Extra `32K` Steps)**:
   - Both `sr-52` (`#5425c6c`) and `sr-64` (`#eac55e1`, `+3.21 mbpb` worse) falsified `recalibrate_window_cats` because demoting `cat=8 -> 0/3` strips `0.42` `copy_src` supervision from code/identifier lines inside `[a_lo, a_hi)`, and `#1` `nanotb/545` used `win_local_cats=0`. Disabling `win_local_cats` in `train.py` and `L > T` `extra_stream.py` restores full `cat=8` supervision AND skips writing/mmapping `8.28 GB` `merged_span_ref.i32` (`~2.0s` faster setup -> `+5` extra `32K` steps).
3. **Post-Cycle Multi-Epoch `<tool_args>`-Positive SplitMix64 Window Refresh (`ep_i >= max(2, len(pool_c))`, `#c63afca`)**:
   - Bit-for-bit identical at `ep 0..1` (`15m` and `1h`), while preventing `>32K` sessions from repeating identical crops across `12` epochs at `6h` without `win_jitter=1`'s `25%` forced `lo=0` head collision or empty `<tool_args>` windows.
4. **Retained `exp17k` Fast-Meta & Per-Step Stack**:
   - `4.35x` raw-DEFLATE + 2-thread pipelined `AsyncMetadataScanner` (`0.0s` `meta_scanner.join()` wait vs `39.8s` in `job 12` -> `~1,725–1,740` total steps in `~868s <= 900s`), `ctx_warmup = 2730` (`T // 12`), uniform `<tool_args>`-positive window rotation (`arg_pos_win=1`, verified on real `V=32,768` `T=32,768` to keep `31.9%` `w=0` prompt coverage with `0.16%` `<128`-arg windows), stock `data_ref v2` aux schedule (`lrint_pure_cool=0`), stock `ISO_HOMO`, `[clock_post_warm]` (`target_train_wall=832.0s`), 5-cand Pareto SWA/EMA, `StageLoader` primary-bin preservation + rank-sync `should_use_extra`, and `K=8` Best-Fit `/tmp`-backed extra packing (`miss=0`).

## Submission Artifact
- Directory: `/workspace/exp17l_v2_b06exact_fastmeta_15m`
- Tarball: `/workspace/exp17l_v2_b06exact_fastmeta_15m.tar.gz`
- Budget: `{"seconds": 900, "test_time_adaptation": false}` (`target_train_wall = 832.0s`, `seed = 0`, all 11 frozen files SHA-256 identical to `/opt/start/data_ref` `v2`).

## Expected Result
- `dev_bpb_tool_args`: **`0.1930 – 0.1975`** at 15m (`~1,725–1,740` steps vs `1,531` in `#1` `nanotb/545 = 0.202910` with 100% matched `b06` sampler & categories).
- Wall time: `~866–878s` (`<= 900s` budget), `ok = True`.

## Next Step
- Queue-preserving `Rule 9` swap from `job 15` (`exp17k`) if `job 15` is still `"queued"`, while keeping `/workspace/exp17l_v2_b06exact_fastmeta_1h.tar.gz` (`seconds=3600`, `target_train_wall=3512.0s`) pre-packed for zero-gap 1h confirmation (`Rule 3`).
