# Guarded narrow offsets in the packed source decoder

Claim `02c923c`. Baseline: `sr-54/full-role-setup@721aa19` with `source_bytes.PackedBytes`. `packed32.PackedBytes` uses Arrow binary rather than large_binary when table bytes fit a signed 32-bit offset and `query length * longest piece` proves the gathered output fits. Otherwise use the wide table. The tables share the same payload; the additional input offset vector costs four bytes per boundary. No cached fitted data. Bounds checking, post-gather UTF-8 replacement and outer BOS/EOS handling unchanged.

`python3 -IB check.py` checks empty pieces, NUL, invalid and split UTF-8, repeated IDs and out-of-bounds IDs. A reduced bound exercises wide fallback for both a large table and a potentially large result. Compare full decoder outputs and flags on 384 seeded complete train sessions (16,938,954 source tokens) and 384 interior 4096-token slices (1,572,864 source tokens). All outputs matched; the bound admitted narrow offsets for all real ranges. Six warm sweeps per arm/workload, alternating first arm. Excludes imports, table construction, fitting, worker setup, model training and scoring.

| Workload | Median elapsed s (wide / guarded) | Median paired elapsed ratio | Elapsed wins | Median process CPU s (wide / guarded) | CPU wins |
|---|---:|---:|---:|---:|---:|
| Full sessions | 2.086 / 1.709 | 1.192× | 4/6 | .376 / .335 | 6/6 |
| Fit-size slices | .140 / .103 | 1.033× | 4/6 | .0332 / .0329 | 3/6 |

Lower full-document decoder CPU in this fixture; no strong short-slice evidence. Process CPU and wall are not interchangeable. No evidence yet for a whole retokenization or judged benefit. Keep official source-decode and following tagger recipe unchanged.
