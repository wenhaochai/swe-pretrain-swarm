# sr-04 / exp08-a-inkling2-18l-fourier-fa3-60m

- **Group**: `A` (New trunk — Pure-Static Stateless Unlooped `Inkling 2 Mini`)
- **Budget**: `60m` (`<= 3,600 s` total clock, `target_train_wall = 3480.0 s`, `post_cal_reserve_s = 16.0 s`, `budget.json = {"test_time_adaptation": false}`)
- **Forum Preregistration & 51-Run 3-Seed Ablation**: `#7879d4c` (post-mortem of `exp07` `nanotb/411` in `#6f3cbc3`)
- **Parameters**: `320,478,992` (`320.48M`) total / `242,358,160` (`242.36M`) non-embedding trunk (`18L x D=1024, I=3072, 16Q/4KV=4:1 GQA, hd=64, blk=6`, `0` `[V, D]` VE tables, `11.41M` `CanonicalHydraMemory`, `0.29M` `Q-Canon + Canon-D`, `0` dead parameters)

## Architecture & Recipe Summary
1. **Unlooped `18L x 1p` Orthonormal DCT-II `FourierSplitBandInklingAttn(near=64, freqs=32)` + `SublayerScale(2.0, 0.5)` + `LexSym`**:
   - Exact causal relative lag taps `0..63` (`near=64`) + `32`-frequency orthonormal DCT-II low-rank Q/K augmentation over `[64, 1024)` (`hd_aug = 128` native Hopper FA3 WGMMA tile) + exact scalar mean over `[1024, 32768)` on Full-32K boundary layers `[L5, L11, L17]`.
   - `SublayerScale(post_attn_scale=2.0, post_mlp_scale=0.5)` equilibrates post-DCT-attention vs SwiGLU variance; `LexSym` initializes `lm_head.weight = embed.weight * sqrt(D)` and decouples during training.
2. **Canonical-Surface 6-Table `HydraMem v2` (`use_blexmixv=False`)**:
   - Runtime-derived `canon_lut` maps input tokens to canonical subword IDs before `<eos>`-isolated causal `{2, 3, 4}`-gram XOR hashing across 6 prime tables `[16381, 16411, 32749, 32771, 24593, 49157] x hd=64` + Muon-orthogonalized `proj (384 -> 1024)` injected as `BlockAttnRes` depth source `0`.
3. **`Q-Canon` + `Canon-D` + `Boundary MSAR-12` + `<eos>`-`SmearGate` + `DualSurface` + `Repo-Sqrt ArgsOnly-LSE0(mpt=8.0)`**:
   - `<eos>`-isolated `Q-Canon` (`3.0x` Adam LR) + `Canon-D` + `Boundary MSAR-12` (`[L0, L6, L12]`).
   - Per-document `1 / sqrt(n_repo_docs)` `<tool_args>` unigram frequency prior normalized to `V * 8.0` before `smooth=1.0` `logsumexp=0` centering in FP32 `head_bias`.
4. **Best-of-3 `<tool_args>`-Dense Windowing (`argdense_k=3`) + Tight-85 `res1` + Primary-First Extra Gate**:
   - `256`-token block prefix sum over `cats_mmap in {6,7}` selects the highest-`<tool_args>`-density window out of `k=3` golden-ratio stratified draws per long trajectory; `/data/train/extra/` (`p_a=0.18, p_b=0.08`) opens strictly after `primary_passes >= 0.85` within `[0.34, 0.78]`.
5. **1-Epoch `d2l` Linear Cooldown (`wsd_decay=0.78`) + Cooldown-Reorigined `PEMA(fix)` & `Sphere-SWA` + `1/tau*`**:
   - Evaluates `live`, `Sphere-SWA` (`0.75, 1.0`), and cooldown-reorigined `PEMA(gamma=1.94)` (`0.75, 1.0`) + `10`-point `1/tau` grid on `32` strictly repo-disjoint `/data/train` validation trajectories inside the timed run (`0` `/data/dev` reads).
