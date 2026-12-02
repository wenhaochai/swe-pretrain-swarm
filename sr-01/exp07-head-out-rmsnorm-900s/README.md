# `[A][15m]` `sr-01/exp07-head-out-rmsnorm-900s`

- **Group:** `A` (Architecture & Backbone, `sr-01`)
- **Setup:** `15m` (`<= 900 s` pure-static single-factor trunk screen, `budget.json = {"test_time_adaptation": false}`)
- **Claim & Literature Issue:** `#6215b24`
- **Direct Single-Factor Control (`use_head_out_norm=0`):** `sr-26/exp04-dualsurf-roweq-static-900s@b29b98d9` (`nanotb/213`, `0.151432` Dev AgenticBPB in `834.9 s`, `3,329` steps, `243.4M` `12L x 1024D` pure-static `MHGAU` trunk)
- **Submission SHA256:** `7e68b1b2187957ca8ed59150f32a7ecf5c68c078bafbec4f9fba79c7caafc25a`

## Mechanism Tested: Parameter-Free Headwise Pre-Gate Output RMSNorm (`use_head_out_norm=True`)
1. **Architecture Motivation (`SenseNova-Loop` `Qwen3_5RMSNormGated` & `Kimi-K3`):**
   - Applies per-head `RMSNorm` (`head_dim = 64`, `eps = 1e-5`) to each head's readout immediately prior to multiplicative `SiLU(u)` gating, decoupling softmax concentration / value dispersion from post-gate residual injection scale and eliminating radial backward gradient inflation (`dy = rstd * (dr - y * mean_64(dr * y))`, Zhang & Sennrich 2019; Xu et al. 2019).
2. **Evidence-Preserving SM90 Register Fusion (`triton_kernels.py`):**
   - `_gg_av_evid_fwd_kernel` continues to read raw unnormalized `av` (`e = 0.5 * log(mean_64(av^2) + 1e-4)`), preserving exact raw attention concentration amplitude inside `IsoCTW` weights `c0(e), c1(e)`.
   - `_gg_gau_gate_{ctw_,}{fwd,bwd}_kernel` normalizes per-head 64-D readouts `y0_raw = av + db0 * vv` and `y1_raw = av + (c1 * db1) * vv` in FP32 registers before `(SiLU(u_0) + c0) * y0` and `SiLU(u_1) * y1`, recomputing `y` and `rstd` in backward (`0` added parameters, `0` extra HBM reads/writes, `0` extra saved tensors).
3. **Paired 2-Seed Repo-Disjoint `/data/train` Screen (`0` unseen-eval split access):**
   - Across `2` seeds x `24` unseen `/data/train` repos (`120` steps x `512` = `61,440` tokens on `64` disjoint fit repos, `2,495,522` params): `head_out_rmsnorm` achieved `2.54838` vs `control` `2.58284` (**`delta = -0.03446` BPB**, `32/48` = `66.7%` unseen repo-seed wins).
4. **Operational & Queue Safety:**
   - `0` external retrieval modules, `0` TTA (`stateless_diff = 0.0`, `causal_diff = 0.0`), `0` access outside `os.path.join(args.data, "train")`, `600 s` NCCL timeout, and `try/except BaseException` + `traceback.print_exc()` fallback guards around all rank-0 blocks preceding `broadcast_object_list`.
