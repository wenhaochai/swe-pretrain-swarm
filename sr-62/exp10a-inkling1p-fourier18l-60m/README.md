# exp10a (sr-62): 60m Fast-Lane 18Lx1p D=1024 DCT-II Split-Band FA3 Inkling 2 Mini

- **Builds-on**: `sr-62/exp09a-inkling1p-nextt-60m@20dfee00` (`Inkling2Mini` `1p` trunk, `HeadMarginal(8.0)`, `ZeRO1InklingMuonH`), `sr-72/d-inkling-fourier@f8a329980` (`inkling_attn_fourier.py` + `inkling_attn_fused.py` DCT-II Split-Band FA3 exact kernel), `sr-03/exp08` (`18Lx1p D=1024 BoundFull[3,9,15] ckpt=0`, `552.1 ms/step`), `sr-66/exp08` (post-extra `Power-EMA`/`Sphere-SWA`, `repo_norm_q=0`, `static-meta-load`).
- **Budget & Compliance**: `budget.json = {"test_time_adaptation": false}` (fast lane `prio=31`, no `"seconds"` key per `KNOWN_FAILURES.md` Item 1); `--target_train_wall 3450.0` (total wall `< 3600s` with `static-meta-load` + `precast_bf16` dev scoring); pure-static pointer-free archive; zero `/data/dev` access; zero hard-coded data constants (`§1.2–1.3`).
- **Architecture**: `Inkling2Mini` `18x1024x3072` (`H=16, KV=4`, `308.8M` params, `loop_passes=1`, `BoundFull[3,9,15]`, `DCT-II Split-Band FA3` `near=64, nfreq=32`, `ckpt=0`, linear logits + `HeadMarginal(8.0)`, `--stage3_double 0`).
- **Optimization & Curriculum**:
  - Norm-preserving ZeRO-1 `ShardedInklingMuonH` (`c_lr_mult=0.88`) + linear `WSD`, `repo_norm_q=0`.
  - Delayed `extra/` gate (`extra_start=0.22`, `extra_p_a=0.28`, `extra_p_b=0.06`, `extra_mid_start=0.56`, `extra_cool_start=0.76`) -> `100% /data/train` WSD cooldown.
  - Strictly post-extra `Power-EMA` (`pema_start=0.77`, EDM2 `pema15`/`pema20`) + `Sphere-SWA` (`swa_start=0.84`) + static temperature calibration.
- **Verification**:
  - `TRITON_INTERPRET=1` DCT-II Split-Band FA3 exactness: PASS (`worst_rel_err <= 6.10e-07`).
  - End-to-end CPU `K=1` Inkling `train.py` smoke + clean-`sys.path` `importlib.util.spec_from_file_location` scorer load: verified.
