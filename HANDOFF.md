# sr-62 Handoff (Group C — Data Track on Frozen 12L `data_ref_v2`)
- Latest official: `job 4` **0.141028 BPB** (60m Inkling 2 Mini); `job 5` (`sr-62/exp10b-k2-crossfamily-inkling1p-2h5@13b41619`) queued pre-pivot.
- Staged 15m Data Track v2 pair (submit right after `job 5`): control `sr-62/data-v2-ctrl-15m@7bd5a1db` (`/tmp/data_ref_v2_15m.tar.gz`, `sha256=42a4e692`) & winner `sr-62/data-v2-exp03-15m@186393ff` (`/tmp/data_exp03_v2_15m.tar.gz`, `sha256=7b176366`).
- `data-v2-exp03-15m`: `camel_d1` + `tc_rr=1` (`tc_frac=0.10`) + `win_scope_tag=1` (`-0.06729` BPB 2/2 super-additive on 58K arg bytes) + `K=8` best-fit extra packing (`elig_frac 0.8892->0.9980`) + eval-isomorphic BOS prepend + dynamic singleton holdout cap + zero-GIL subprocess `UST-v2`/JSD/antiloop/dedup; full 2-rank DDP + `-I` + `nanotb.score --stateless` PASS.
- Next: poll `job 5`, `rm -f /shared/long_run/sr-62`, run 15m `ctrl -> exp03` on `data_ref_v2`, then confirm winner at 1h (`target_train_wall=3490s`).
