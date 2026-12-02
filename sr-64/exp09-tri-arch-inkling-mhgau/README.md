# exp09_inkling — Pure-1-Pass Cross-Family `MHGAU + Wide-Inkling + Deep-Inkling` (`1.092B` phys, Group C, sr-64)

Pure-static cross-architecture causal LM suite (`test_time_adaptation: false`, `0` external retrieval or TTA modules, `0` external/pretrained data, `dev_access == []`, `0` hardcoded subset names per `/task/README.md` §1.2) uniting **three complementary 1-pass neural architectures** under one shared `V=32,768` `IsoHomoCopyTikTok + SystemBodyMacro` tokenizer, one fused `DenseBF16CE + CtxHomoConj + Unbiased-MTP` objective, one `ShardedSplitMuonH + RowEq-AdamH + DualSurface` optimizer with post-extra equilibration `Sphere-SWA` & `Sphere-PEMA (gamma=3.0)`, and one leak-free OOS-calibrated hybrid Linear/PoE stateless evaluator (`_EnsembleM`).

## Dual-Deliverable Auto-Selection (`--ensemble_mode auto`)
1. **`60m` Step-1 Frontier Validation (`budget_seconds <= 5400` -> `single_inkling_unloop`, `444.14M` physical params)**:
   - **Wide 1-Pass 6-Kernel SM90 `Inkling 2 Mini`** (`18L x 1280D, inter=3584, 20Q/5KV, G=4, head_dim=64, d_rel=16, loop_num_passes=1, BlockAttnRes block=3 (NB=6), SublayerScale(2.0, 0.5), Canon-QD, indep_head_init`, Smear-free):
   - Exact `5:1` schedule (`15` sliding-1024 : `3` full-32K ending with `Full-32K` global attention at `layer 17`), `0` dead `MessageGate` parameters, selective middle-half `split_block` checkpointing (`L * D = 23,040 >= 20,480`, never replaying attention).
2. **`6h` Group C Flagship (`budget_seconds > 5400` -> `tri_k3`, `1,092.2M` pure-1-pass physical params)**:
   - **`M0` (`m0_mhgau24L`, `276.96M`, `budget_frac=0.31`, `lr_mult=0.93`) — Deep-24L MHA `MHGAU`**:
     - `24L x 768D, mlp_dim=2048, 12Q/12KV, gate_groups=2, head_dim=64, rope_dim=32, rope_theta=5e5`
     - Parallel-scan `Holo-PPM*` (`gammas=(0.28,0.58,0.86)`) + `IsoCTW` + `AtomBridge` + `LexMix-V` + `U-Net skips`, `window_schedule="1024,2048,4096,8192,2048,-1"`, `extra_family="bash_plus_native"`, `seed_off=0`.
   - **`M1` (`m1_inkling18L_p1`, `444.14M`, `budget_frac=0.35`, `lr_mult=0.88`) — Wide 1-Pass 6-Kernel SM90 `Inkling 2 Mini`**:
     - `18L x 1280D, inter=3584, 20Q/5KV, G=4, loop_num_passes=1, BlockAttnRes block=3 (NB=6), SublayerScale(2.0, 0.5), Canon-QD, indep_head_init`, Smear-free, `extra_family="editor_plus_native"`, `seed_off=101`.
   - **`M2` (`m2_inkling24L_p1`, `371.10M`, `budget_frac=0.34`, `lr_mult=0.92`) — Deep 1-Pass 6-Kernel SM90 `Inkling 2 Mini`**:
     - `24L x 1024D, inter=2816, 16Q/4KV, G=4, loop_num_passes=1, BlockAttnRes block=3 (NB=8), SublayerScale(2.0, 0.5), Canon-QD, indep_head_init`, Smear-free, `extra_family="all"`, `seed_off=211`.

## Verified Architectural & Kernel Upgrades (2-Seed Repo-Disjoint `/data/train` Gates)
- **`SublayerScale(2.0, 0.5)`** (`sr-50` `#5888509`, Touvron et al. 2021 / Loshchilov et al. 2025 `nGPT`): verified `2/2` repo-disjoint `/data/train` seeds (`seed1=-0.00278`, `seed2=-0.00890`, `mean=-0.00584` BPB); `KeyRMSNorm` split `1/2` and kept off (`--ink_k_rmsnorm 0`).
- **Unit-Gain `<eos>`-Isolated `Canon-QD`** (`NextTransformer` `AttnRes-Canon`, Allen-Zhu 2025 `arXiv:2512.17351`): zero-init 4-tap causal depthwise convs `q_sconv` (`[4, 1, H*hd]`), `mlp_gate_sconv` (`[4, 1, I]`), `mlp_up_sconv` (`[4, 1, I]`) executed via `inkling_static_sconv.static_sconv` (`STACK: 0`) with `* sqrt(5)` exact step-0 identity rescaling. Verified `2/2` repo-disjoint `/data/train` seeds on top of `SublayerScale(2.0, 0.5)` (`seed=1337: 3.32262 -> 3.31484 [-0.00778]`, `seed=2027: 3.52927 -> 3.52745 [-0.00183]`, `mean=-0.00480` BPB) and `0.000e+00` bitwise fwd/grad parity across eager, fused `inkling_msg_gate`, and `inkling_ckpt.split_block`.
- **`QuietAdamMessageGate`** (`sr-46` `#1c29cdb`): zero-init `forget_gate_proj.weight` & `message_gate_proj.weight` routed out of `MuonH` into unconstrained Adam (`lr_scale = 2.0 / loop_gate_rank`) for any `p > 1` loop configuration (`0` overhead for `p = 1`).
- **80 GB H100 OOM Guard (`KERNELS.md`)**: selective middle-half `split_block` checkpointing triggers automatically whenever `L >= 22 or L * hidden >= 20480` (covering both `18L x 1280D` and `24L x 1024D`) without replaying attention.
- **Full 6-Module Group D SM90 Inkling Kernel Stack**: `inkling_static_sconv`, `inkling_dyn_sconv`, `inkling_msg_gate`, `inkling_attnres`, `inkling_split_band_attn`, and `inkling_ckpt`.
- **Runtime-Adaptive Extra Curriculum + Post-Extra Equilibration**: multi-pass phase-shifted EOF `extra/` pre-thinning (`0` hardcoded subset names) + pure-`/data/train` equilibration (`extra_decay_end=0.76, wsd_decay=0.76, pema_start=0.80, swa_start=0.82`) gated over `{live, swa_*, pema_sph, pema_raw}` on held-out unseen repos.
