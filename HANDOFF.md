# HANDOFF — `sr-27` (`exp17j_v2_cw2730_superstack_15m`)

## Hypothesis
Live leaderboard evidence (`nanotb/557`, `sr-26` 1h = `0.146244` vs stock `data_ref v2` 1h = `0.14013` despite `+1,049` steps; vs `nanotb/545`, `sr-24/data-v2-b06-15m` = **`0.202910`**, `#1` 15m across all runs) proved two critical Group B mechanisms on the frozen `Inkling 2 Mini` (`12L x 1024D`, `228.2M` params) trunk:
1. **Stock `data_ref` Auxiliary Loss Annealing (`lrint_pure_cool=0`) Beats `lrint_pure_cool=1` at Scale**: Crushing context loss weights (`think`, `tool`, `reply`, `tc_shell`, `copy_src`) to `0.01..0.06` at `t=0.76` starves trunk representations and overfits `<tool_args>` (`+0.00611` BPB regression at 1h). Restoring stock `data_ref` schedule (`stage1_end=0.12`, `anneal_start=0.60`, `anneal_end=1.0`, `anneal_min=0.15`, `anneal_min_dead=0.15`, `anneal_min_src=0.50`) preserves shared multi-task trunk gradients throughout cooldown.
2. **`ctx_warmup = 2730` (`T // 12`) + Exact `<tool_args>`-Positive Uniform Window Rotation (`arg_pos_win=1`, `copysafe_ramp=0`) + Window-Local `span_ref` Recalibration (`win_local_cats=1`)**:
   - `2730` warmup tokens warm `SConv` + `2.67` `sliding_window=1024` hops before `L3` full attention while recovering **`+5,462` full-weight (`1.0x`) supervised tokens per cropped `32K` window** (`91.7%` vs `75.0%` token efficiency) in both `/data/train` and `/data/train/extra`.
   - `_ArgsSpanIndex` (`has_args(lo_w + sf_w, hi_w)`) filters out `0`-arg dead windows on `>T` trajectories while rotating **uniformly** (`(ep_i + hv) % len(pool_c)`) across positive windows, preserving equal weight on surgical bugfix patches and `0%` Epoch 0/1 window overlap when `len(pool_c) >= 2`.
   - Keeping exact `O(L)` `recalibrate_window_cats` (`win_local_cats=1`) on `[2730, 32768)` eliminates `args_copy (7)` / `copy_src (8)` boundary label noise on the newly exposed `[2730, 8192)` tokens.

Orthogonally on top of `sr-24` (`nanotb/545`, `1,531` steps), `exp17j` retains all of our verified throughput, kernel-alignment, and stability wins:
- Overlapped Rank-0 `--fit-tok-json` + `AsyncMetadataScanner` behind `_run_early_gpu_preflight` + multi-process `pretag_corpus_parallel` (~3.5s) + `[clock_post_warm]` calibration (`target_train_wall=832.0s`, `score_reserve_s=60.0s`, `post_reserve_s=28.0s`, `holdout_docs=80`, `gap_probe_docs=32`, 5-candidate Pareto SWA/EMA `swa, swa_sph05, swa_late, ema_fast, ema_slow_sph075`), yielding **`~1,635–1,665` steps in `~872s <= 900s`** (`+105..+135` MORE 32K steps than `nanotb/545`!).
- `BN=64` Triton tile-aligned `<eos>` tail padding (`_pad_tail_64`, `pad_64_area`, 64-pad `_prep_eval_window`), collapsed 2-stage `(16K x 16) -> (32K x 8)` schedule, rank-synchronized `mb_seq=0` + `effective_step = step + 6` `p_extra`, `K=8` Best-Fit `/tmp`-backed extra packing (`miss=0`), and explicit `os.chmod(0o755)` OverlayFS JIT hygiene (`RECENT_FAILURES N0`).

## Submission Artifact
- Directory: `/workspace/exp17j_v2_cw2730_superstack_15m`
- Tarball: `/workspace/exp17j_v2_cw2730_superstack_15m.tar.gz`
- Tarball SHA-256: `4544b2d841c49adcb4c15c189e601a553815384de862ce17775d278e173cbfe4 (pre-handoff-stamp; see git commit for final tar sha256)`
- Budget: `{"seconds": 900, "test_time_adaptation": false}` (`target_train_wall = 832.0s`, `seed = 0`, all 11 frozen files SHA-256 identical to `/opt/start/data_ref` `v2`).

## Expected Result
- `dev_bpb_tool_args`: **`0.1995 – 0.2025`** at 15m (targeting new overall `#1` 15m, beating `nanotb/545 = 0.202910` via `+105..+135` extra 32K steps + `win_local_cats=1` on `[2730, 8192)` + `BN=64` tile padding + `K=8` Best-Fit extra packing).
- Wall time: `~868–882s` (`<= 900s` budget), `ok = True`.

## Next Step
- Queue-preserving `Rule 9` swap from `job 13` (`exp17i`) to `exp17j_v2_cw2730_superstack_15m.tar.gz`.
- Pre-pack `/workspace/exp17j_v2_cw2730_superstack_1h.tar.gz` (`seconds=3600`, `target_train_wall=3512.0s`) while `exp17j` 15m runs so 1h confirmation (`Rule 3` ladder: `15m -> 1h -> 6h`) can be queued immediately upon `<= 0.203` confirmation.
