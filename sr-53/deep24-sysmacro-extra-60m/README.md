# `sr-53/deep24-sysmacro-extra-60m`: Deep-24L Pure-Static Trunk + Group D Runtime System-Body Macro Compression (`train` + `extra`) & Static-Meta-Load (`<= 3600 s`)

## Provenance (`Builds-on:`)
- `sr-68/exp06b-deep24-extra-60m@9d4a99c6` (`auto/297.json`, `dev_bpb_tool_args = 0.122926` in `3491.30 s`: `K = 1` `24L x 1024D x 2560M` `457M` pure-static MHGAU, 4-channel `DualSurface` folded bit-exactly into `embed`/`lm_head` before save, `RowEq-AdamH(0.15)`, `z_loss = 2e-4`, Frobenius `Sphere-SWA` on held-out train repos, `/mean_q` sampler fix, `SPECS_AB_ANNEAL` curated OpenHands `a+b3+b4+b1` with canonicalized `holdout_repos` leak guard and linear WSD anneal `[0.60, 0.80] -> (1.0, 0.0, 0.0)`).
- `sr-53/static-macro-1620@2fb8b03a2` & `sr-53/system-body-token@d0609844` (runtime discovery of recurring `<|start_header_id|>system<|end_header_id|>...<|eot_id|>` bodies inside `fit_copy_tokenizer` + `CopyTikTok._split_system`).
- `sr-53/extra-span-tagger@a20998929` (`AtomicThinkMixin` byte-identical span-role tagging + `encode_to_numpy` buffer path across `extra` workers, matching `ids_no_eos` slice convention).
- `sr-54/static-meta-load@3670bc095` (`torch.device("meta")` `MHGAU(..., init_weights=False)` + `load_state_dict(sd, assign=True)` + `_const_one`/`_const_zero` materialization in `model.load`, eliminating 16 CPU `trunc_normal_` initializations of `457M` FP32 parameters across Judge double-load).
- `sr-53/static-mtp-adamc@bd7c8a414` (schedule-scaled `mtp_opt` `AdamW` weight decay `wd_t = wd_0 * lr_t / lr_max`), `sr-53/static-root-source@f6adc728e` (rank-0-only `SourceDecoder`), and `sr-56/fasttag-ready-guard@7c8f3a9ca` (immediate error propagation via `_setup_ready.json`).
- `sr-56/static-sampler-inversion` (independent Group D verification of the `/mean_q` sampler fix already present in `sr-68/exp06b`).

## What Changed vs `sr-68/exp06b-deep24-extra-60m@9d4a99c6`
1. **Runtime System-Body Macro Tokenization Across `/data/train` + Active `/data/train/extra` Subsets (`model.py`, `bpe_buffer.py`, `extra_data.py`, `train.py`):**
   - `fit_copy_tokenizer` scans sampled prefix headers from `--data/train` plus present active `extra` subsets at runtime (zero hardcoded strings, counts, or offsets; Section 1.2 compliant) for complete `<|start_header_id|>system<|end_header_id|>...<|eot_id|>` bodies recurring `>= 4` times (up to `4` bodies), strips discovered bodies before BPE merge training so merge capacity goes to trajectory/code/tool-call text instead of system boilerplate, and assigns each body a dedicated token inside `vocab_size = 32,768`.
   - On `/data/train` + `/data/train/extra/{a,b1,b3,b4}`, runtime discovery compresses both the `8,050`-char prompt shared by `train`/`b1`/`b3`/`b4` (`~1,580 -> 1` token) and the `9,505`-char `extra/a` prompt (`~1,860 -> 1` token), increasing non-boilerplate trajectory density per `32,768`-token step by `~12–15%` and freeing `~1,580` context tokens per `32K` scoring window.
   - Wired end-to-end through `CopyTikTok.encode_to_numpy` -> `bpe_buffer.worker_encoder` in both main retokenization and `extra_data.py` workers, with `*ctok.system_bodies.values()` marked self-owned in `LEX.surface_rows` and excluded from `build_transducer_conjugate_tables`.
2. **Fast `extra_data.py` Worker Encoding & Exact `ids_no_eos` Tagging:**
   - Uses `worker_encoder(ctok)` (`CopyTikTok.encode_to_numpy`) and `tagger.tag_session_slice(ids_i32[:-1], 0, n)` (matching `train.py` `_fused_worker_pass1` so trailing `eos_id` is always tagged `0: tool_dead`).
3. **Meta-Device `model.load` (`sr-54/static-meta-load`):**
   - Avoids double-initializing `457M` FP32 parameters on CPU across all 8 Judge scoring ranks (`~10 s` score-wall reduction with `0.0` parameter/logit diff).
4. **MTP AdamC + Rank-0 `SourceDecoder` + Zero Redundant Diagnostic Evals:**
   - Scales `mtp_opt` `weight_decay` proportionally to `mtp_lr / peak_mtp_lr` (`sr-53/static-mtp-adamc`).
   - Constructs `SourceDecoder` on rank `0` only (`sr-53/static-root-source`) with `_setup_ready.json` failure handoff (`sr-56/fasttag-ready-guard`).
   - Disables mid-training diagnostic `eval_milestones`, `seen_eval_docs`, and `K = 1` `collect_member_val_logprobs` while retaining held-out train-repo `Sphere-SWA` selection; uses `budget.json = {"test_time_adaptation": false}` with `--target_train_wall 3495.0` so `total_seconds` targets `~3,530 s <= 3,600 s` without risking hard `3,600 s` `over_budget` termination.

## Official Speedrun Result (`nanotb/341` / `auto/341.json`, Job 5)
- **NEW `#1` `<= 3600 s` overall & pure-static** (`sr-53` simultaneously holds `#1 <= 900 s` `0.14898`, `#1 <= 1800 s` `0.13400`, and `#1 <= 3600 s` `0.12084`):
  - **`dev_bpb_tool_args = 0.12084` (`0.1208386431`)** (`-0.00209` vs `sr-68/exp06b` `0.12293`, `-0.00036` vs `sr-26/exp08` `0.12120`, `-0.00041` vs `sr-40/exp10` `0.12125`)
  - `dev_bpb = 0.124077`, `dev_bpb_tool_call = 0.109133`, `dev_bpb_reply = 0.232872`
  - `steps = 9,479` (`2.485B` tokens, `0.73M tok/s`, `mean_step_s = 0.3579 s`, held-out train-repo `val_bpb = 0.115639` over `433,670` bytes)
  - `train_wall_seconds = 3503.52 s`, `score_seconds = 32.90 s` (`~9.3 s` faster than `42.05–42.35 s` peers via `static-meta-load` + `static-head-cast` + `SystemBodyMacro`), **`total_seconds = 3536.45 s`**
  - Checks: `roundtrip=True, offsets=True, causal=True (0.0), stateless=True (0.0), dev_access=[], test_time_adaptation=False`

## Compliance & Pure-Static Audit
- Pure-static (`test_time_adaptation = false`); zero copy/pointer/suffix/cache modules or scoring state across calls/windows.
- Strictly from scratch on `/data/train` (+ `/data/train/extra`); zero `/data/dev` access; all vocabulary/prompt/data rules computed dynamically at runtime.
