# exp24_v2_asyncprep_punctlex2_posmw2_6h

- Frozen Trunk/Optimizer/Kernels: `11/11` `.py` files 100% SHA-256 identical to `/opt/start/data_ref/`.
- Synthesis (`exp24` @ `21600s`): `AsyncCorpusPrep` 8-rank overlapped `fit+retok+pretag+hash` behind GPU preflight + Zero-GIL `/dev/shm` `K=10` Best-Fit `extra_stream` + superset `PunctLex mode=2` (`_PUNCTLEX_TRIM_BYTES`, `P^2==P`, `fold_diff==0.0`) + horizon-adaptive `wide64` (`15m`) / `0.75` (`1h`) / `wide88` (`6h`) + `<tool_args>`-positive `pos_mw2` (`>=1800s`) + `score_reserve_s=72s` (`6h` `+108s` recovery) + 9-cand Hyperball SWA/EMA (`swa_sph07`) + scalar `fold_val_temp`.
