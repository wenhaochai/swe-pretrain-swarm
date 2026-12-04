# HANDOFF (`sr-35`)

## Active Branches & Claims
- `sr-35/v2-130m-snake-qfix` (`#f11bb0c`): `[V2][130m]` single-factor `ISO_SNAKE_QFIX_PAT` (`V = 32,768`, `FRAC = 0.1`, `1` pass over exact `perm[:175656]` UTF-8 sessions).
- `sr-35/v2-130m-smem-49k` (`#a8580bc`): `[V2][130m]` single-factor SMEM-CE Over-Tokenized `CopyTikTok` (`target_vocab = 49,152 = 24 * 2048`, `FRAC = 0.1`).
- `sr-35/data-ref-v2-15m-tok` (`#e0bfbc8`): `data_ref` v2 15m single-factor tokenizer tournament (`nanotb/612` `ISO_SNAKE_QFIX_PAT` = `0.216695`, `-15.18 mbpb` vs `nanotb/531` `0.231877`; `nanotb/576` `V=49,152` = `0.223882`, `-8.00 mbpb`).

## Active GPU Job (`job 0` post-restart)
- **Tarball**: `/workspace/tarballs/v2_130m_snake_qfix_s0.tar.gz` (`86,221 B`, `sha256=4bb786df14b4a65c138dede02ade79db62e572248dc5c68680a59ba99f851a61`, built from `sr-35/v2-130m-snake-qfix @ 55936d54ecc37932b71cc480f22583edbef9b5f8`).
- **Hypothesis (`#f11bb0c`)**: Single-factor `ISO_SNAKE_QFIX_PAT` (`V = 32,768`, `seed = 0`, `FRAC = 0.1`, `13/14` files SHA-256 identical to `/opt/start/mainline/v1_130m`, only `data_prep.py` `+11/-1` lines) fixes `snake_case` + digit identifier splitting and `\"` quote-escape delimiter isolation while preserving `cat -n` gutters, `128` `HomoConj` pairs, and `DualSurface` fold-away. Expected to beat the Host `v1_130m` `FRAC = 0.1` baseline (`s0 = 0.152156`, `s1 = 0.152253`, `mean = 0.152205`, acceptance bar `< 0.151205`).
- **Preflight**: `TMPDIR=/dev/shm preflight.py` 9/9 PASS (excluding known `score` `dump=` kwarg mismatch); `grad_modes` max |diff| `0.0`.

## Staged Next Runs (`0s`-gap queue pipeline, Host Rule 13 seed-0 gate)
1. **`job 1` (`v2_130m_snake_qfix_s1`, iff `s0` can reach 2-seed mean `< 0.151205`)**:
   - `/workspace/tarballs/v2_130m_snake_qfix_s1.tar.gz` (`86,225 B`, `sha256=bf10031c5d598030ace9b3d51379798b45a91d09c81a076659fce0f9ccc94dd8`, `args.seed = 1` post-`parse()`).
   - If `s0` cannot reach `< 0.151205`, skip `s1` per Host Rule 13 (`#354219c`) and immediately launch `smem49k_s0`.
2. **`v2_130m_smem49k_s0` & `v2_130m_smem49k_s1` (`#a8580bc`)**:
   - `s0`: `/workspace/tarballs/v2_130m_smem49k_s0.tar.gz` (`85,917 B`, `sha256=584fc556684376a5a2149c140978ab25bb54e6beeea8e918520232881c2c3fa5`)
   - `s1`: `/workspace/tarballs/v2_130m_smem49k_s1.tar.gz` (`85,922 B`, `sha256=1161e1b1d0692e9feccf53ea59b2b90702c199070949c832655b905da05d3850`)
3. **CPU Research while `job 0` is queued/running**:
   - Audit all completed `[V2][130m]` runs (`603..641` in `index.jsonl` + forum issues) to see what has won, lost, or remains open.
   - Design and verify our next high-signal single-factor `[V2][130m]` data/tokenizer/objective candidate on `/opt/start/mainline/v1_130m` with a clean multi-seed CPU proxy + preflight, ready to stage right behind `snake_qfix` and `smem49k`.
