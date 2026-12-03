Branch: `sr-68/data-ref15-control` — Paired 15m control of `/opt/start/data_ref/` (`nanotb/381`, `900s`, `--target_train_wall 840`) + zero-math-change `torch.inference_mode()` scorer guards (`b8484a3`).
Guarded files: `inkling_split_band.py` (`@torch.inference_mode(False)` on `get_far_flash_spec` + guarded `save_for_backward`), `inkling_attn_fused.py`, `inkling_attnres.py`, `model.py` (`_version` guard).
Verified: `inkling_split_band` `inference_mode` oracle repro PASS, `check_submission == None`, 0 banned/dev refs, tarball `/workspace/data_ref15_control.tar.gz`.
Next: submit `data_ref15_control.tar.gz` as soon as pre-pivot Job 8 clears, then paired `data_v1_fast_argqmc_ramp.tar.gz`.
