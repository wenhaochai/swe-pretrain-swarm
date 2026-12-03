# sr-31 / exp11-b2h5-k2-inkling1p-agile512-wide1280holo-argqmc (`[B][2h5]`)

100% pure-static stateless **`K=2` Heterogeneous 1-Pass Inkling 2 Mini Ensemble** (`target_train_wall=8560.0s`, `budget.json={"test_time_adaptation": false}`) targeting `<= 9,000 s` Pure-Static AgenticBPB on `nanotb (public)` (`speedrun` campaign):

1. **Heterogeneous `K=2` 1-Pass Inkling 2 Mini Pair (`m0` `45%` wall + `m1` `55%` wall)**:
   - **`m0` (`Agile-12L x 1024D x 3072I`, `H=16, KV=4`, `SW=512`, `BoundFull[5, 11]`, `ar_block=6`, `ar_reset_boundary=1`, `Hydra(8192, source0=True, prime_off=0)`, `SqrtRepo-ArgsLSE0`, `extra/` tiers `{0,1,2}`)**: High-step agile syntax/schema/local-span specialist (`~11.8k` steps in `~3,800 s`).
   - **`m1` (`Wide-12L x 1280D x 3840I`, `H=20, KV=5`, `SW=1024`, `BoundFull[3, 9]`, `ar_block=3`, `ar_reset_boundary=0`, `HoloDual` causal multi-timescale EMA bank, `Hydra(8192, source0=False, prime_off=4)` disjoint primes `(8161, 8147, 8123, 8117)`, `ArgsOnly-LSE0`, `extra/` tiers `{0,1}`, `seed+98803`)**: Wide capacity + orthogonal long-horizon causal EMA + disjoint full-attention depth & n-gram hashes (`~10.8k` steps in `~4,650 s`).
   - Both members use fused Triton `canond_swiglu_packed` (`Canon-ACD` `3x` LR), `MLP-x0(0.08)`, All-Layer Orthonormal DCT-II Split-Band FA3 (`fourier_rel_near=64`, `fourier_rel_freqs=32`), `DualSurface`, `SystemBodyMacro=8`, `BurstClamp`, and `MTP`.
2. **Power-2 ArgDense Weyl QMC (`argdense_mode="qmc_pow2"`, `k=3`)**:
   - Replaces deterministic `argmax` over `k=3` candidate windows with `w_i = cnt_i^2 + 0.02 * mean_sq + 1.0` CDF sampling driven by golden-ratio Weyl sequence `u = (u0 + epoch * 0.6180339887498949) % 1.0` + `+-128` interior jitter (`0.77` multi-epoch peak diversity on twin-peak trajectories vs `0.00` for `argmax`).
3. **Terminal-Basin `Power-EMA` / `Tail-SWA` (`pema_start=0.86, gamma=3.0`, `swa_start=0.91`)**:
   - Directly addressing `nanotb/464` (`job 9`, `0.141028`), where `swa_start=pema_start=0.78` averaged high-LR checkpoints (`0.13003` vs `raw=0.12897`), FBall remains clamped at `wsd_decay=0.78` while `Power-EMA` (`CoM=0.972`) and `Tail-SWA` (`CoM=0.955`) average strictly inside the terminal low-LR WSD basin (`raw` retained as zero-downside floor).
4. **Per-Repo Capped (`rcap=8.0`) `id_inv_tau` + Post-Ensemble `A3_rcap8_refit` (`ens_id_inv_tau`)**:
   - Eliminates single-repo burst overfitting in `hier_post_id_tau` (which caused `id_tau_applied=false` in `nanotb/464`) and adds repo-disjoint 2-fold OOS-gated `ens_id_inv_tau` on top of `(w0, beta_geo, inv_tau)` matching `_StaticM.logits` bit-for-bit.
5. **Full `torch.inference_mode()` (`13:10 UTC`) + `N1–N6` + `--mode final` Compliance**:
   - Verified 8-rank Gloo wall-clock (`--max_steps 0`), `--mode final` raw JSONL without `tokens.bin`, N3 collective fault-injection, `spec_from_file_location` + `with torch.inference_mode():` `_StaticM.logits`, and `nanotb.score --stateless` (`roundtrip_check=True`, `causal_check=True`, `stateless_check=True`, `test_time_adaptation=False`).
