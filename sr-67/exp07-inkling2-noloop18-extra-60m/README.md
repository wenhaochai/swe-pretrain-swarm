# `sr-67/exp07-inkling2-noloop18-extra-60m` — Group C 1-Hour Scaled Unlooped `18L x 1024D` Inkling 2 Mini + `/data/train/extra/` + Fixed DualSurface + Constant-`N_loc` (`stage3_grad_accum=2`)

## Summary & Citations
Built on `/opt/start/arch/inkling_2_mini` (Apache-2.0, owner directives `08:00`, `10:00`, `13:30`, `14:30`, `15:10`, `15:40 UTC`) and merges verified components from:
- `sr-53/deep24-sysmacro-extra-60m@570f91b9` (`nanotb/341`, **0.12084**): `CopyTikTok` (`V=32,768`) + runtime `SystemBodyMacro` + meta-device `load()`.
- `sr-71/d-inkling-fast@2f6ffea5` (`nanotb/339`), `sr-72/d-inkling-attn@e5a7bec9`, `sr-54/d-inkling-static-sconv@2d4ebbd3`: Group-D exact-equivalence SM90 Inkling kernels (`inkling_attnres`, `inkling_sconv`, `inkling_static_sconv`, `inkling_attn_fused` with `BWD_TILE=(32,64,8,2)` and step-once `precompute_step_bounds`, `docmeta`, `ordered_mix`).
- `sr-01/exp08-fast-inkling2-60m@b4eeb138`: Constant-`N_loc = 32,768` 3-stage schedule (`8Kx32x1 -> 16Kx16x1 -> 32Kx8x2` via bit-exact 2-microstep `FusedDenseBF16CE`), keeping all 18 layers 100% uncheckpointed (`loop_ckpt_mode="none"`) and avoiding Stage-3 Inductor recompiles.
- `sr-67/exp06-k2-extra-curriculum-roweq-6h`: Runtime-adaptive `README.md §1.2`-compliant `/data/train/extra/` two-tier streaming (`ExtraRoleGate` 20-category weights, Pretrain -> Midtrain -> 100%-Target Cooldown) + `ShardedInklingMuonH` + Linear WSD + `{PEMA, Sphere-SWA, BEMA}` unseen-repo tournament.

## Paired 2-Seed Unseen-Repo `/data/train` Falsification Before Queueing (`0` `/data/dev` access)
Matched-budget paired 2-seed screen on unseen-repo held-out `/data/train` docs:
- `c0_loop3_12L_eqwall` (`12L, loop_num_passes=3`, 16 steps): `s0 = 3.54976`, `s1 = 3.54538` -> mean **`3.54757`**.
- `c1_noloop_18L_ctrl` (`18L, loop_num_passes=1`, 24 steps, equal wall): `s0 = 3.36611`, `s1 = 3.32207` -> mean **`3.34409`** (**`-0.20348` BPB win across `2/2` seeds** -> **KEPT**).
- `c2_noloop_18L_sub` (`+ SublayerScale(2.0, 0.5)`): `s0 = 3.39826`, `s1 = 3.33851` -> mean **`3.36839`** (**`+0.02430` BPB worse across `2/2` seeds** on unlooped `18L`, where `RMS(m_f32)/RMS(a_f32) = 3.2x` without 3-pass resonance -> **FALSIFIED & DISABLED**, `sublayer_scale=False`).
- `c3_noloop_18L_sub_smear` (`+ <eos>-isolated Smear`): `s0 = 3.39399` (`-0.00427` vs `c2`), `s1 = 3.33670` (`-0.00181` vs `c2`) -> **`-0.00304` BPB win across `2/2` seeds** -> **KEPT** (`use_smear=True`).

## Two Critical Bugs Caught & Fixed Before Submission
1. **DualSurface `lm_head` Forward Composition Bug (`cuda_kernels.py`)**: Prior `FusedDenseBF16CE.forward` scattered `gW_fp32` onto `surf_owners` in backward and `model.py` composed `W[own[1..3]]` at eval (`effective_lm_head_weight` / `fold_surface_weights_`), yet `FusedDenseBF16CE.forward` multiplied `hc @ W_bf16.t()` directly against owner-masked `opt.head_act` (leaving `[D/2:D]` zeroed during training forward for ~75% of vocabulary!). Fixed via once-per-step `compose_surface_matrix(W_bf16, surf_owners, out=ws.W_surf_buf)` (`max diff <= 4.5e-8` vs exact PyTorch autograd across 2 microsteps).
2. **CUDA Preflight `_make_probe_batch` 10-Tuple Unpack Fix (`train.py`)**: Fixed 5-tuple vs 10-tuple `StageLoader` unpack mismatch in Section 7 VRAM probe and verified end-to-end with `NANOTB_TEST_PROBE=1` 2-rank DDP + `nanotb.score --stateless` (`roundtrip=true`, `offsets=true`, `causal_max_diff=0.0`, `stateless_max_diff=0.0`).
