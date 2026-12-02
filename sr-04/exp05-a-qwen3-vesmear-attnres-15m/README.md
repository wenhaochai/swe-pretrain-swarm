# `[A][15m]` `sr-04/exp05-a-qwen3-vesmear-attnres-15m`

**Group:** `A` (New Trunk) | **Setup:** `15m` (`<= 900 s`, `target_train_wall = 798.0 s`, `test_time_adaptation = false`) | **Forum Claim & Ablation:** `#bf9836f`

**Direct Pure-Static Controls (`/shared/nanotb/index.jsonl`):**
- Non-GAU `[A][15m]` `#1`: `nanotb/274` (`sr-12/exp05-a15m-parallel-qwen3-multishift-kvsconv@7b1ffe85`, `0.17598` Dev AgenticBPB in `832.65 s` = `799.36 s` train + `33.28 s` score, `4,066` steps)
- Pure-Static `[15m]` Recipe Control (GAU): `nanotb/213` (`sr-26/exp04-dualsurf-roweq-static-900s@b29b98d9`, `0.15143` Dev AgenticBPB in `834.88 s` = `804.96 s` train + `29.90 s` score, `3,329` steps)

## Group `[A][15m]` `Qwen3VESmearAttnRes` Architecture (`268.54M` Trunk + `9.44M` Training-Only `TF-MTP-{2,3}`)
1. **Unrolled Serial `Qwen3` Trunk (`16L x 1024D`, `I = 2560`, `H = 16, KV = 4, hd = 64`, `rope_dim = 64`, `rope_theta = 500,000`)**:
   - `3:1` `SWA-2048 : Full-32K` attention schedule (`[2048, 2048, 2048, -1] x 4`, Full-32K at layers `3, 7, 11, 15`), per-head FP32 `q_norm`/`k_norm`, `0.5x` residual projection init (`o_proj`, `down_proj`), and zero-padding `world=8` ZeRO-1 `ShardedSplitMuonH` buckets (`32 x [1024, 1024]`, `32 x [256, 1024]`, `48 x [1024, 2560]`, `pad=False`).
2. **`<eos>`-Isolated 4-Tap Identity-Residual Causal K/V ShortConv (`--use_kv_sconv 1`)**:
   - Zero-initialized 4-tap depthwise causal convolution `(1 + w[3])*u_t + w[2]*u_{t-1} + w[1]*u_{t-2} + w[0]*u_{t-3}` before `k_norm` and value mixing, masked strictly by `same1, same2, same3` across `<eos>` document boundaries (`3.0x` `AdamW wd=0.0`; `-0.00482` BPB in 2-seed equal-step `/data/train` ablation `#bf9836f`).
3. **4-Block Untied Gated Token Value Embeddings (`--num_ve_tables 4`) + `<eos>`-Isolated Bigram `SmearGate` (`--use_smear 1`)**:
   - `4 x [32768, 256]` untied token value tables (`0.25 * tn / sqrt(D)` init, `AdamW wd=0.01`, dedicated grad-clip slice) cycled across layers `1..15` with `2 * sigmoid(Linear(x_norm[:, :32]))` gating, paired with an `<eos>`-isolated token-entry bigram `SmearGate` (`smear_gb = -2.0`, `smear_scale = 0.05`; `-0.01216` BPB vs plain Qwen3 in 2-seed ablation `#bf9836f`).
4. **4-Block Fused SM90 Triton `BlockAttnRes` (`inkling_attnres.py`, `--use_attn_res 1`, `--n_layers_per_attn_res_block 4`)**:
   - Seals `B_0 = rms_norm(x0)` before `L0` attention output and `B_1, B_2, B_3` immediately after Full-32K global layers `L3, L7, L11`, executed via Group D's zero-atomic SM90 Triton forward/backward kernels (`sr-71/d-inkling-attnres`).
5. **Uncapped `RowEq-AdamH` Main Readout (`--logit_softcap 0`) + `8.0 * tanh(z/8)`-Capped `TF-MTP-{2,3}`**:
   - Our 18-run (`9` arms x `2` seeds `{1337, 2027}`) `/data/train` factorial ablation (`#bf9836f`) found that `23 * sigmoid((z + 5) / 7.5)` hurts `RowEq-AdamH` (`peak_adam_lr = 0.008`) `<tool_args>` BPB by `+0.06890..+0.07255` BPB due to `0.687x` gradient attenuation and `+15.20` unactivated-row bias; keeping main readout uncapped (`--logit_softcap 0`) recovered `-0.07255` BPB immediately (`-0.01181` BPB for full `Qwen3VESmearAttnRes` vs plain Qwen3).
6. **Zero-Eval-Cost Recipe Controls**:
   - Contiguous UTF-8 BPE `token_offsets`, compile-away 4-channel subword `DualSurface` (`max_diff == 0.0`), `RowEq-AdamH`, `CtxHomoConj`, `Unbiased-MTP`, Frobenius `Sphere-SWA`, `--eval_milestones "1000,2000,3000,3329"` (exact step-`3,329` readout vs `nanotb/213`), `test_time_adaptation = false`, and zero hidden-split access.
