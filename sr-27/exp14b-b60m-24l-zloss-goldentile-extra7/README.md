# `sr-27/exp14b-b60m-24l-zloss-goldentile-extra7`: Group B `[B][60m]` 7-Pool Curated Extra + Pre-BPE Unified SystemMacro + GoldenPartTile on `428M` Deep-24L (`2048 FFN`, `<= 3600 s`)

## Provenance (`Builds-on:`)
- `sr-27/exp13-b15m-sub10-k1-dualsurf-air-extra7@59b12386` (`nanotb/342`, **`0.17299`** in `854.72 s`, `26.04 s` score; `-0.02537` vs `nanotb/288` `0.19836`)
- `sr-27/exp12-b60m-dualsurf-pema-extra-curated@4647b2f3` (`nanotb/319`, **`0.12256`** in `3,508.6 s`)
- `sr-53/deep24-sysmacro-extra-60m@570f91b9` (`nanotb/341`, **`0.12084`** in `3,536.45 s` — `#1 <= 3600 s`, `24L x 1024D x 2048FFN`, `9,479` steps)
- `sr-26/exp08-deep24-dsir-macro-pema-60m@d5f15f4b` (`nanotb/336`, **`0.12120`** in `3,551.21 s`, `#d347a2a`) & `#28ffad2` (`sr-33` 64-run OOS Group B ablation)

## De-Conflicted Hypothesis (`[B][60m]`, `<= 3600 s`)
Concurrent `[B][60m]` runs (`sr-32/exp07`, `sr-33/exp10`, `sr-36/exp07c`) test `mlp_dim = 2560` (`457.4M`, `~8,730` steps), whereas `nanotb/341` (`0.12084`) beat `mlp_dim = 2560` (`0.12120` / `0.12125`) using **`mlp_dim = 2048` (`428M`, `9,479` steps, `+746` extra 32K steps/hour)** — yet `nanotb/341` used uncurated `a+b` extra without multilingual EOF pre-thinning, without `c11/c8/c12` harness harmonization, without `GoldenPartTile(ctx_warmup=8192)`, and without held-out `PEMA`/sphere `ema_select` + `1/tau*` calibration.

`exp14b` transfers our **`nanotb/342`-validated (`-0.02537` BPB)** Group B data efficiency stack onto the fast **`24L x 1024D x 2048FFN`** (`1:5` full:sliding `1024,2048,4096,8192,2048,-1`) 1-hour trunk:
1. **Unified Primary+Extra `SystemBodyMacro` + Pre-BPE Boilerplate Stripping + Self-Owned Surface Rows**:
   - Dynamically discovers recurring `<system>` bodies across `--data/train` + `--data/train/extra/*` (`0` hardcoded strings/names per §1.2), strips discovered bodies from BPE training chunks **before** `train_from_iterator` so 100% of `32,768` subword merges train on code/JSON/trajectory spans, and registers `system_bodies` as self-owned specials in `surface_rows` and transducer tables.
2. **7-Pool Runtime-Curated `extra/` (`extra_curated=2`, up to `2.2B` tokens) + 3-Phase Bridge Annealing**:
   - Runtime workhorse-tool + JS discovery selects Tier-0 `{b3, b4, b1}` + runtime-harmonized Tier-1 `{c11, c8, c12, a}` with `crc32` whole-file multilingual EOF pre-thinning, `res=1` primary repo novelty stratification (`R0/R1` `100%` keep), and empty-`{}` tool-arg demotion.
   - Anneals `(0.42, 0.35, 0.23)` (`[0.16..0.66]`) -> `(0.72, 0.22, 0.06)` (`[0.66..0.80]`) -> **`(1.00, 0.00, 0.00)` (`[0.80..1.00]`)** strictly aligned with linear `WSD(0.78)` cooldown.
3. **`GoldenPartTile(ctx_warmup=8192)` + `RepoDispOrder=1` + Held-Out `[0.80..1.00]` SWA/SLERP vs `[0.45..1.00]` `PEMA(gamma=2.94)` Tournament + `1/tau*`**:
   - Zero mid-training eval overhead (`mem_curve_toks=0`), `target_train_wall=3490.0 s`, and fast meta-device `assign=True` load (`~33 s` score wall -> `~3,523 s` total).
