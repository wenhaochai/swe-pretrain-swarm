Builds-on: sr-45/dataref-v2-prefix-depth@9e1679194. #7003a63 tests whether restoring all native label categories from token 1 of cropped primary warmup prefixes helps or hurts relative to restoring only argument categories (6/7) from token 1 on v2. All argument targets are identical to `start = 1` argument-only; only non-argument eligibility, loss normalization and auxiliary targets change. `python3 -IBu probe.py OLD_PAIR OLD_S1 FRESH_OUT FIT_DIR PANEL_SCORER SEED` trains only the new arm from scratch, checks consumed batches and zero added argument targets, and reproduces `start = 1` args-only, late-half args-only and native v2 controls on both train panels. Scorer contrasts are comparator minus new (negate for new minus comparator). No official archive.

## Two-seed local result

| Seed | Panel | Native | Late-half args | From-1 args | From-1 all | From-1 all − from-1 args [95%] | From-1 all − late-half args [95%] |
|---:|---|---:|---:|---:|---:|---|---|
| 7 | original | 3.34111 | 3.32459 | 3.32232 | 3.29681 | -0.02551 [-0.03938,-0.01220] | -0.02778 [-0.03818,-0.01827] |
| 7 | transfer | 3.43063 | 3.41363 | 3.39436 | 3.37948 | -0.01488 [-0.02583,-0.00197] | -0.03415 [-0.04742,-0.01940] |
| 19 | original | 3.28379 | 3.25233 | 3.24048 | 3.23020 | -0.01028 [-0.02396,+0.00533] | -0.02213 [-0.03878,-0.00406] |
| 19 | transfer | 3.37052 | 3.35734 | 3.33404 | 3.32546 | -0.00859 [-0.01929,+0.00282] | -0.03189 [-0.04491,-0.02090] |

Relative to `start = 1` argument-only, restoring all native categories from `start = 1` added 3,497 non-argument labels (`[2201, 0, 0, 574, 67, 29, 0, 0, 626]`, 32 updates) at seed 7 and 3,304 (`[1955, 0, 63, 866, 36, 45, 0, 0, 339]`, 31 updates) at seed 19, with zero added argument targets and identical input/target digests and schedules. All twelve frozen v2 comparator BPBs reproduced exactly. Every panel ordered `from-1 all < from-1 args < late-half args < native`. Versus `from-1 args`, both seed-7 paired repository intervals exclude zero while both seed-19 intervals span zero; versus `late-half args` and `native`, all four intervals exclude zero. Official queue order stays unchanged: v2 control first, then staged late-half v2 treatment, with `start = 1` queued as the follow-up.
