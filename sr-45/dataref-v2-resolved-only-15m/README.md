# `sr-45/dataref-v2-resolved-only-15m` — `#865dc39` Matched Pair: `resolved == 1` Sessions Only vs All Sessions

Builds-on: `/opt/start/data_ref` v2 (`Job 14`, `sha256=d257f6cda729ce03b5468a924078c328fa7790453baa14ecac67301821dbedef`).

## 1. Hypothesis & Root-Cause Audit (`#865dc39`)
- `/data/train/stats.json` records `"rule": "... heldout/dev successful only"`, and `extra_stream.py` (`require_res1=True`) + `val_res1_only=1` already enforce `resolved == 1` on `/data/train/extra/*` and holdout validation.
- However, in `/opt/start/data_ref` v2 (`Job 14`, `dev_bpb_tool_args = 0.22154579`), `compute_selection_plan` computes `tot_eff = sum(eff_L_train)` across **all** `47,875` non-holdout sessions (`21,897` `resolved == 1` + `25,978` `resolved == 0`) with `tier_a_frac = 0.75` (`exp_kept_B = 0.9395B` vs `~0.573B` total `resolved == 1` effective 1-win tokens). Consequently, **~39% of every primary training epoch in Job 14 is forced to sample `resolved == 0` failed trajectories**.

## 2. Exact 1-to-1 Alignment Verification (`/data/train`)
- Verified `/data/train/sessions.jsonl.gz` (`48,035` rows: `22,057` `resolved == 1`, `25,978` `resolved == 0`), `/data/train/traces.jsonl.gz`, and `/data/train/offsets.npy` (`shape = (48035, 2)`, `2,067,548,737` tokens):
  - `("<|begin_of_text|>" + SourceDecoder.decode_body(src_toks, s, e)[0]) == row["text"]` is **100% byte-exact** (`64/64` verified rows), and `sessions.jsonl.gz` vs `traces.jsonl.gz` `id` and `resolved` match `64/64`.

## 3. Single-Factor Change vs Arm (A) (`Job 14`)
- `13/14` files in `/workspace/sr45-staged/dataref-v2-prefix.gaydo1/resolved_only.tar.gz` (`113,062` B, `sha256=03e742a5a8f03ac84d22e210b368559eef19cf87608b4c75f2e47461089e7fe7`) are SHA-256 byte-identical to `/opt/start/data_ref` v2 and Job 14.
- `train.py` keeps `--target_train_wall 790.0`, identical `CopyTikTok` BPE fit, identical `holdout_docs` (`160`), and identical Within-Repo PPS (`tier_a_frac=0.75, repo_alpha=0.50, dup_rel=0.22`), adding `--resolved_only 1`:
  - Sets `is_excl = is_hold | (res_arr != 1)` inside `compute_selection_plan` (with dataset-agnostic fallback if metadata lacks `resolved` labels), so `eff_L_train`, `repo_toks`, `by_inst`, and `p_inc` operate strictly on `resolved == 1` non-holdout sessions (`res1_kept_share = 1.000000`, `0` `resolved != 1` sessions in `GoldenEpochResampler.sample_mask(ep)` across all epochs).
  - Uses C `gzip -dc` streaming with `pyarrow`/`zlib` fallback in `AsyncMetadataScanner` so metadata join never times out.
- Passed `preflight.py` (`files`, `budget_json`, `budget_stop`, `lint`, `paths`, `nanotb_api`, `model_import`, 2-rank CPU `train` in 7s, `grad_modes` `max_diff=0.0`), installed `nanotb.score.run` (`causal max_diff=0.0`), and `nanotb.judge.check_submission`.
