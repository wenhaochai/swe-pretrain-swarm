# sr-19 / exp08a-b15m-sub10-12l-rnpm-v2-b4b1b3a-pema (`[B][15m-sub10]`, `<= 900 s`)

Pure-static (`test_time_adaptation: false`, zero copy/pointer modules, zero `/data/dev` access) `[B][15m-sub10]` data-efficiency experiment directly fixing the bottlenecks diagnosed in `nanotb/296` (`sr-19/exp07a`, `0.18293` in `812.1 s`, `2,182` steps) and `nanotb/329` (`sr-19/exp07b`, `0.12280` in `3,501.0 s`, `#2` `<= 3,600 s`):

1. **`9.4 s` 64-Worker `tokens.bin` Exact `sub10` Pre-Scan + `/usr/bin/gzip -dc` (`3.33x` Faster Streaming)**:
   - Replaces the `90 s` pre-retok `pyarrow` gzip scan and `110 s` `worker_rc=3` metadata timeout in `nanotb/296` with a `9.4 s` 64-worker `tokens.bin` header decode (`fast_sub10_scan=1`) plus `/usr/bin/gzip -dc` (`88.4 MB/s` vs `26.5 MB/s`), recovering `+360` steps inside `800 s` and strictly excluding all `3,352` non-`sub10` `/data/train` repos from `/data/train/extra/`.
2. **4-Worker Zero-Duplicate `RNPM-v2` Native-OpenHands `<think>` Twin Streamer (`b4, b1, b3, a`)**:
   - Assigns 1 dedicated worker (`mod=1, rem=0`) to each of `{b4, b1, b3, a}`, keeping `resolved == 1` native OpenHands `<think>` twins (`b4, b1, b3`) and canonicalizing `a` (`SystemBodyMacro` swap, `/testbed` -> `/workspace/<org>__<repo>__1.0`, `"bash"` -> `"execute_bash"`, `finish{}`/`submit{}` cleanup).
   - Mixes `2.20x` unseen-repo `RNPM-v2` extra on `t < 0.86` and switches cleanly to `100%` `sub10` target distribution on `[0.86, 1.00]`.
3. **Compute-Optimal `243M` `12L x 1024D x 2048M` `MHGAU` + Sphere-Retracted Karras `Power-EMA` (`gammas=6.94, 16.97`)**:
   - Zero trunk architecture changes vs `sr-19/exp06c` (`08:00 UTC` rule); `--use_adamc 0` with norm-preserving `MuonH` + linear WSD (`0.78`) (`10:00 UTC` directive).
   - Adds online ZeRO-1 sharded `Power-EMA` (`gammas=6.94, 16.97`) beside `Sphere-SWA` (`0.75, 1.0`) and `1/tau*` temperature fold, directly fixing `nanotb/329`'s uniform-SWA `selected_alpha=0.0` fallback where `t >= 0.80` equal weighting diluted the low-LR cooldown endpoint.
