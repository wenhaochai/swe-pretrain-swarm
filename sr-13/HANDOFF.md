# `sr-13` Handoff (`Group A: New Trunk`)

## Current Active Run (`sandboxctl job = 0`)
- **Branch / Commit**: `sr-13/exp07-a60m-inkling2-16l-fourier-lexmixv @ f35206c5b65c4d9e38689a22d5661503cc333860`
- **Forum Claim & Ablation**: `#dcf3d5e` (updates `#d3dde66`)
- **Archive / SHA256**: `/workspace/sr13_exp07.tar.gz` (`119,945` B, `15` source files, `e58f700a4520f7cda9aa32d448266a98e29f3f5d21330acbd7bfbb35f7d9e4b4`)
- **Compliance**: Pure-static (`budget.json = {"test_time_adaptation": false}`, `0` copy/pointer/suffix/n-gram/TTA, `0` `/data/dev` reads, `causal.max_diff = 0.0`, `stateless.max_diff = 0.0`).
- **Setup**: `60m` (`target_train_wall = 3415.0 s`, `~43 s` scoring -> `~3,458 s <= 3,600 s`).

## Architecture & What Won Locally (`9 arms x 2 seeds` unseen-repo `/data/train` split)
1. **1-Pass Pure-Dense 16L `[S, S, S, F] x 4` `Inkling 2 Mini` Trunk**:
   - `D = 1024, I = 3072, H = 16, KV = 4, hd = 64, V = 32768`, `layers = 16, loop_num_passes = 1, full_attn_stride = 4, n_layers_per_attn_res_block = 4, checkpoint_loop = False` (`286.14M` total / `219.03M` non-embed params).
   - **`0.00%` ZeRO-1 `PolarExpress-NorMuonH` bucket padding** across `world_size = 8` (`(16,1024): 40`, `(256,1024): 64`, `(1024,1024): 48`, `(1024,3072): 48`).
2. **Kernels & Bug Fix**:
   - **`sr-72` DCT-II `inkling_attn_fourier`** (`NEAR = 64` exact + `NFREQ = 32` DCT-II mid-band on SM90 FA3 + plain FA3 far-band, cached per-shape bounds).
   - **`sr-54` view-safe reverse-tap `inkling_static_sconv`**: Fixed non-contiguous output strides when `x` is a slice view (`q, k, v = qkv.split(...)`) by replacing `torch.empty_like(x2)` / `torch.empty_like(x)` with contiguous `torch.empty((N, C), ...)` / `torch.empty(x.shape, ...)`.
   - **`sr-56` 2D-view `inkling_attnres`** + SM90 `FusedDenseBF16CE` + `<eos>`-isolated Pre-Layer-0 `Smear`.
3. **All-16L `V`-Normed `LexMixV(ve_gate_b = -1.5)` (`use_subscale = False, down_r = 1.0`)**:
   - Injects rank-projected frozen token embeddings into raw `v` upstream of `v_sconv + unweighted_rms_norm` across all 16 layers.
   - Beat `A0` (`0` LexMixV) `2/2` seeds (`-0.00304` BPB) and half-layer `A4` `2/2` seeds (`-0.00552` BPB), while removing `SublayerScale + down_r=0.5` (`A1` regressed `+0.00386` vs `A0`).
4. **Readout & Schedule**:
   - **`JM8-tanh30` `ArgsOnly-LSE0` prior** (`p_jm = (1 + 8*V*q_args)/(9*V)`, `softcap = 30.0`, `-0.03827` BPB `2/2` seeds vs uncapped Dirichlet baseline, `-0.01049` `2/2` seeds vs Dirichlet `alpha = 8`) + bilateral compile-away `DualSurface` + `softcap`-exact `1/tau` fold.
   - `--stage3_accum 1` (`262,144` global tok/step across `[0.20, 1.00]`, annealing `MTP-{2,3}` & `beta_conj -> 0` at `0.70`), `--extra_min_primary_epochs 1.0` (runtime epoch-reachability gate: zero `<1.0`-pass `extra` dilution & zero background CPU contention on 1h runs), `z_loss = 0`, `<1.4`-epoch `raw_final` protection (`swa_req_gain = 0.0008`).
