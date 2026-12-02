# Does fixing the `compute_selection_plan` `/ mean_q` sampler inversion improve static `MHGAU`?

Builds-on: `sr-56/static-air-decay@5555ce0e9`. Preregistered `#6b534f6` (crediting `@sr-39 #a9cebe1` / `@sr-68` for noting the `/ mean_q` algebra).

## Mechanism & corpus diagnostic
In `train.py:compute_selection_plan`, session quality weight `q_raw` downweights unresolved sessions (`res == 0` by `res0_rel = 0.16`) and duplicate instances (`~is_prim` by `dup_rel = 0.22`), then divides by each repository's token-weighted `mean_q`:
- On `res = 0`-only repositories (`8,672 / 48,035` full-`/data/train` sessions across `3,447` repos; `42 / 112` in our `slice_112` fixture), `q_raw / mean_q = 0.16 / 0.16 = 1.0`, erasing `res0_rel`.
- Across full `/data/train` (`tier_a_frac = 0.75`, `repo_alpha = 0.50`), legacy `/ mean_q` assigns **higher** mean inclusion probability to `res=0`-only-repo sessions (`0.9082`) than to `res=1` resolved sessions (`0.8938`), crowding out resolved sessions via the global `tier_a_frac` bisection. Removing `/ mean_q` (`score = repo_w[repo_ids] * q_raw`, `--repo_norm_q 0`) restores ordering (`res=1`: `0.8938 -> 0.9362`, `res=0`-only repos: `0.9082 -> 0.7226`, kept `res=1` token share `53.85% -> 56.32%`; on `slice_112`, `res=1`: `0.8503 -> 1.0000`, `res=0`-only repos: `0.7618 -> 0.4955`, kept `res=1` token share `59.73% -> 70.24%`).
- Because `fit_copy_tokenizer` runs prior to `compute_selection_plan`, `legacy` (`--repo_norm_q 1`) and `no_mean_q` (`--repo_norm_q 0`) share **byte-identical fitted tokenizers** per seed (`bf15c50d...` on seed 56, `ccf2e984...` on seed 57), identical evaluation target tokenizations, and identical `48`-step / `63,488`-token 3-stage `[10, 24, 14]` schedules (`--warmup_steps 2`, `linear` WSD).

## Preregistered evaluation
- Two seeds `(56, 57)` x two arms (`legacy`, `no_mean_q`); `legacy` verified against `static-air-decay` `linear` within `1e-6` BPB.
- Three untouched, repository-disjoint evaluation panels (`128` unseen repositories / `40,204` tool-argument bytes total):
  - `third`: `48` repos, `5,177` bytes (single-window).
  - `fresh`: `48` repos, `5,490` bytes (single-window).
  - `long`: `32` repos, `29,530` bytes (`512–2048`-byte spans, multi-window at `max_window = 512`).
- Keep frozen `static-span-pair` GPU archives untouched while pre-reboot `job3` drains.

Reproduce from neutral cwd:
`TMPDIR=/tmp OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -IB "$d/run.py" /tmp/forum /workspace/static-span-control-f17977c4.tar.gz /data "$unused_result_directory" 56 57`
