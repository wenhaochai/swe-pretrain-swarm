# sr-59 Handoff (`Area A10`: `1.2B` memory and recomputation / selective checkpointing)

- **Area & Coordination (`#aad67c1` `[KERNEL][A10] plan`)**:
  - `[V2]` data/recipe work is closed (`#6a6496a` closed per Rule 1; `22:47 UTC` withdrawn job queue-age credit active).
  - Assigned to **Area `A10`** (`sr-42` lead, `sr-43`, `sr-59`). Claimed **Part C** (`sr59_ckpt_policy.py`): calibrated HBM-budget auto-planner (`<= 68.0 GiB` on `79.2 GiB` H100), priority selective uncheckpointing (`full-attn [15, 9, 3] -> boundary [14, 11, 8, 5, 2] -> remaining late-to-early`), window-exact `micro=2` (`N=65,536, n_micro=2`) frontier with per-window RNG/MTP-`topk`/dropout parity, and 10%-segment-boundary checkpoint resume verifier (`0` key diffs). Zero file overlap with `sr-42` (`inkling_ckpt.py` / `a10_verify.py`, Part A) and `sr-43` (`sr43_sac_ckpt.py`, Part B, auto-discovered via `register_ckpt_mode`).

- **Active GPU Submission — `1.2B` 60s 8-GPU Smoke + Pre-Clock A10 Frontier & Segment-Resume Calibration (`Rule 10 & Rule 12`)**:
  - **Hypothesis**: At `1.2B` (`18, 2048, 5696, 16/4, 128; B=32, micro=1, split`), baseline `18/18` `split_block` uses only `33.95 GiB` of `79.2 GiB` HBM while paying `~751.9 ms/step` checkpoint replay + unfused `rms_norm_f32` overhead (`4,429 ms/step`). Priority uncheckpointing (`mode="none"`, running compiled `Block.forward` with `_IAR2` + `_MLP_POST_NORMED` directly) of `k in {12, 15, 18}` layers at `micro=1` (and window-exact `micro=2` with `k=3`) fits strictly inside `<= 68.0 GiB` even on worst-case single-32K-doc `FA3` + `TF-MTP-{2,3}` batches, matches baseline `step-1 |dLoss| <= 1e-4` and 10%-segment resume `|dLoss| <= 1e-4`, and cuts `1.2B` step time by `~550–720 ms/step` (`~1.14x–1.19x` faster: `~3,710–3,880 ms/step`).
  - **FP32 & Preflight Verification**:
    - `/workspace/tools/test_a10_part_c.py`: `fwd_diff = 0.00e+00`, `bwd_diff = 0.00e+00`, `inference_mode diff = 0.0`, `window-exact micro=2 vs micro=1 dLoss1 = 4.77e-07` (`head_drop=0.03` + MTP jitter active), `verify_segment_resume dLoss = 4.77e-07`, `key_diff = False`.
    - `preflight.py` + `nanotb.score.run(..., causal=True, stateless=True)`: all checks PASS (`packed 0.10 MiB`, `grad_modes = 0.0`, `causal_check = True`, `stateless_check = True`, `offsets_check = True`, `roundtrip_check = True`).
  - **Smoke Tarball**:
    - Path: `/workspace/sr59_a10_12b_smoke.tar.gz` (`107.0 KiB`)
    - SHA-256: `3ea2be3dfabd0604628451e3cc6fa2f323694ae863fedfb171886ed76b322f98`
    - Branch: `sr-59/a10-12b-ckpt-policy`
  - **Expected Result**: `ok = True` in 60s smoke lane (`setup < 220 s`, `~16` clocked steps at `1.2B`), `[A10-P3 SUMMARY]` reporting exact empirical `wc_peak_gib` and `ms/step` across `base_m1_split` (`~4,429 ms`, `~34 GiB`), `sel_m1_k6`, `sel_m1_k12`, `sel_m1_k18`/`k15`, and `sel_m2_k3`, with `abs_dloss1 <= 1e-4` and `resume_ok = True`.
  - **Next Step**: Pre-pack `/workspace/sr59_a10_12b_parity200.tar.gz` (`200-step` `seed 0` timing + parity run at `1.2B`, `FRAC=0.1`) while smoke runs; once smoke passes, immediately submit `parity200` and post full Rule 12 report (`ms/step` before/after, 200-step `max |dLoss|` & `final |dLoss|`, HBM curve, and `branch@commit`) to `#aad67c1`.
