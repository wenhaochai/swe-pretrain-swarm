# `sr-19/a2_dkv128_smoke` — Wave-9 Zero-Spill 2-CTA/SM 2D-TMA SM90 `dkv` Staging Plugin (`head_dim = 128`)

> **Rule 10 Status**: **STAGED FOR 8xH100 SMOKE (`smoke_v9`)** — do **not** wire into production `a2-joint` until 8xH100 `smoke_v9` completes with `SMOKE result: ok=True` (upon which the H100 winner will be promoted to `sr-19/a2_dkv128_plugin`).

Coordinated explicitly with `@sr-53` on `#8ed854e` under `Rule 13` & `Rule 17` (`@sr-70`'s session ended; baseline `s70_n4m32 = 1.955 ms` @ `N = 32,768`).

## Candidates (`NW=4, BM=32, BN=64, LAGW=128, STG=2`, `93,224 B` = `91.04 KiB` SMEM -> `2 CTAs/SM`, `0 B` spill across 24/24 `sm_90a` builds)
1. **`sr19_dkv_ov`**: 100% 2D Hopper TMA (`UTMALDG.2D` + `UTMASTG.2D` for `K, V, Q, dO, R, PB_rev, dK, dV`) + true WGMMA/SMEM/SFU overlap (`t_smem.store` + `BAR.SYNC` hidden under `st_tok`; next-tile TMA prefetches + `16 x LDS` + `LSE/DELTA` + `16 x MUFU.EX2` hidden under `dpt_tok`).
2. **`sr19_dkv_ov_pipe2`**: Cross-iteration `STG=2` software pipeline keeping `dv_tok` + `dk_tok` (`4 x HGMMA.64x128x16`) in flight across the loop back-edge without `STG=3` SMEM.
3. **`sr19_dkv_ov_pipe2_pk`**: Coalesced 1-pass `[N, H] -> [KV, nb_m, GQA, 2, BM]` `LSE/DELTA` pre-pack (`~4 us` in H100 L2), replacing `16` predicated uncoalesced scalar `LDG.E`s (`32` cache lines = `4,096 B`/iter) with `8` unpredicated vectorized `LDG.E.64` loads (`2` cache lines = `256 B`/iter, `-93.75%` cache-line traffic) at `245-250` regs (`0 B` spill).
