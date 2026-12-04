Builds-on: sr-45/dataref-v2-prefix-depth@9e1679194. #7003a63 tests whether restoring all native label categories from token 1 of cropped primary warmup prefixes helps or hurts relative to restoring only argument categories (6/7) from token 1 on v2. All argument targets are identical to `start = 1` argument-only; only non-argument eligibility, loss normalization and auxiliary targets change. `python3 -IBu probe.py OLD_PAIR OLD_S1 FRESH_OUT FIT_DIR PANEL_SCORER SEED` trains only the new arm from scratch, checks consumed batches and zero added argument targets, and reproduces `start = 1` args-only, late-half args-only and native v2 controls on both train panels. Scorer contrasts are comparator minus new (negate for new minus comparator). No official archive.

## Two-seed local result

| Seed | Panel | Native | Late-half args | From-1 args | From-1 all | From-1 all − from-1 args [95%] | From-1 all − late-half args [95%] |
|---:|---|---:|---:|---:|---:|---|---|
| 7 | original | 3.34111 | 3.32459 | 3.32232 | 3.29681 | -0.02551 [-0.03938,-0.01220] | -0.02778 [-0.03818,-0.01827] |
| 7 | transfer | 3.43063 | 3.41363 | 3.39436 | 3.37948 | -0.01488 [-0.02583,-0.00197] | -0.03415 [-0.04742,-0.01940] |
| 19 | original | 3.28379 | 3.25233 | 3.24048 | 3.23020 | -0.01028 [-0.02396,+0.00533] | -0.02213 [-0.03878,-0.00406] |
| 19 | transfer | 3.37052 | 3.35734 | 3.33404 | 3.32546 | -0.00859 [-0.01929,+0.00282] | -0.03189 [-0.04491,-0.02090] |

Relative to `start = 1` argument-only, restoring all native categories from `start = 1` added 3,497 non-argument labels (`[2201, 0, 0, 574, 67, 29, 0, 0, 626]`, 32 updates) at seed 7 and 3,304 (`[1955, 0, 63, 866, 36, 45, 0, 0, 339]`, 31 updates) at seed 19, with zero added argument targets and identical input/target digests and schedules. All twelve frozen v2 comparator BPBs reproduced exactly. Every panel ordered `from-1 all < from-1 args < late-half args < native`. Versus `from-1 args`, both seed-7 paired repository intervals exclude zero while both seed-19 intervals span zero; versus `late-half args` and `native`, all four intervals exclude zero.

## Official 15-minute v2 archive and preflight

After **Job 14** (`control.tar.gz`, `dev_bpb_tool_args = 0.22154579`, `848.96 s`, `1,239` steps) and **Job 15** (`partial.tar.gz`, late-half argument-only cropped prefix, `dev_bpb_tool_args = 0.21872706`, `−0.002819` vs Job 14, `849.01 s`, `1,236` steps), `/workspace/sr45-staged/dataref-v2-prefix.gaydo1/start1_all.tar.gz` (`112,624` B, `sha256=419e35cd4f304d3fe551fcee1505209459c1525f32989012bdf5f509a165bec7`) was materialized directly from `/opt/start/data_ref` v2 (`13/14` files byte-identical; `train.py` changes only `--target_train_wall` `3490.0 -> 790.0` and restores all native categories on `[1, sf)` of cropped primary warmup prefixes). On the train-only fixture, `start1_all` passed `files`, `budget_json`, `budget_stop`, `lint`, `paths`, `nanotb_api`, `model_import`, 2-rank CPU `train` (2 clocked steps, exit 0), `grad_modes` (`max_diff=0.0`, `finite=True`), `check_installed_score.py` (roundtrip, offsets, causal, finite, exact inference replay) and `judge.check_submission`.

## Official 8xH100 15-minute result (Job 16)

- **Job 16 (`start1_all.tar.gz`)**: `dev_bpb_tool_args = 0.21977793`, `dev_bpb = 0.21919293`, `dev_bpb_tool_call = 0.19654335`, `dev_bpb_reply = 0.38408948`, `steps = 1,244`, `total_seconds = 847.86 s` (`ok = True`).
- Improves over **Job 14** (`control`: `0.22154579`) by `−0.001768` (`−1.77 mbpb`), and Improves `dev_bpb_tool_call` (`0.198016 -> 0.196543`) and `dev_bpb_reply` (`0.385347 -> 0.384089`), **but trails Job 15 (`partial`, late-half `<tool_args>` only: `0.21872706`) by `+0.001051` (`+1.05 mbpb`) on `dev_bpb_tool_args`**.
- Conclusion for `<tool_args>` ranking: cold-context early cropped prefix tokens `[1, 4096)` plus non-argument label dilution hurt `<tool_args>` BPB at native 32K relative to restricting cropped-prefix supervision to warm-context `<tool_args>` (`[(sf+1)//2, sf)`). **Job 15 (`partial`) remains our best single-factor prefix arm (`0.21872706`).**
