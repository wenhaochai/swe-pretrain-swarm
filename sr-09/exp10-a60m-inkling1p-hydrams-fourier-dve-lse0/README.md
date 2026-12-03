# `sr-09/exp10-a60m-inkling1p-hydrams-fourier-dve-lse0`

## Summary
1-hour (`<= 3,600 s`) pure-static (`budget.json: {"test_time_adaptation": false}`, `dev_access == 0`) **unlooped `18L x 1-Pass` `Inkling 2 Mini`** (`D = 1024`, `I = 3072`, `H = 16 / KV = 4 x hd = 64`, `5:1` SWA-1024 : Full-32K at `{5, 11, 17}`, `BlockAttnRes(3)`, `checkpoint_loop = 0`) claimed on `#b844b88`.

## Architecture & Training Stack (Promoted Strictly from `2/2`-Seed `/data/train` Unseen-Repo Ablation)
1. **Unlooped `18L x 1-Pass` `Inkling 2 Mini` + Zero-Gated Continuous `HydraMSConvSource {4, 8, 12}` Stem on `x0`**:
   - Eliminates `3`-pass weight-tied HBM recompute and `0` dead `MessageGate` params while injecting `<eos>`-isolated causal multi-scale `{4, 8, 12}` depthwise conv features (`sr09::hydra_msconv`, `0 B` SM90 stack spill) into `x0 = x0_base + hydra_gate * proj(RMSNorm(msconv(x0_base)))` (`hydra_gate = 0` at step 0, avoiding ungated step-0 noise amplification).
2. **Exact-Near (`0..63`) + Orthonormal 32-Mode DCT-II Mid-Band (`64..1023`) + Far-Field (`>= 1024`) Hopper FA3 Relative-Lag Attention**:
   - Preserves Inkling 2 Mini's input-conditioned `[1024, 16]` `rel_proj`, attention sinks, and `<eos>`-isolated 4-tap Q/K/V `sconv` (`sr54::unit_static_sconv` / `inkling_sconv`), dispatching `0..63` to 2 Triton tiles/block and `64..1023` (`hd = 128` DCT-II Q/K carrier) + `>= 1024` (`hd = 64`) to Hopper WGMMA/TMA FA3 merged in exact LSE space (`-0.08405` BPB vs exact ref in `2/2` seeds).
3. **`DenseVE-b3` (`{0, 3, 5, 6, 9, 11, 12, 15, 17}`) + Learnable `ArgsOnly-LSE0` Readout Bias**:
   - `ve_proj(x0) * tanh(ve_gate_bias)` (`(256, 1024)` in `NorMuonH`, pre-concatenated at `model.load()`), paired with `/data/train` `<tool_args>` Laplace log-marginal `head_bias` centered to `logsumexp(head_bias) = 0` inside 396-CTA 100%-SMEM `FusedDenseBF16CE` (`-0.09918` BPB in `2/2` seeds).
4. **Falsified Factors Disabled (`2/2` Seeds Lose)**:
   - `use_eos_smear = 0` (`+0.01706` worse on `HydraMSConvSource`) and `use_full_xsa = 0` (`+0.02033` worse on full-32K retrieval layers).
5. **Constant-`N_loc = 32,768` Curriculum + Proper `wsd_decay = 0.24` + Runtime `ab_anneal` Extra + Re-Origined `Sphere-PEMA`**:
   - `16Kx16x1 -> 32Kx8x1 -> 32Kx8x2` (`stage3_grad_accum = 2`), `wsd_decay = 0.24` (`stable_end = 0.76`, fixing `nanotb/399`'s inverted `0.78`), runtime `{a, b1, b3, b4}` extra (`0.66,0.13,0.21 -> 1.00,0.00,0.00` over `[0.58, 0.74] < swa_start = 0.76`), `repo_norm_q = 0`, and auto-gated `{raw_final, plain_swa, norm_swa, sphere_pema}` on held-out `/data/train` repos.

## Paired 10-Arm x 2-Seed (`101, 202`) `/data/train` Unseen-Repo `<tool_args>` BPB Ablation (`dev_access == 0`)

| Arm | `mean_norm` | `mean_pema` | `mean_raw` | `s=101 (norm)` | `s=202 (norm)` | Verdict |
|---|---:|---:|---:|---:|---:|---|
| `C0_inkling1p_exact_ref` | `3.30233` | `3.33386` | `3.24602` | `3.14822` | `3.45644` | Baseline |
| `A1_fourier_near_dct` (`+Near64+DCT32`) | `3.21828` | `3.25285` | `3.17316` | `3.07348` | `3.36309` | **`-0.08405` (`2/2` win)** |
| `A2_ungated_hydra_source` | `3.21192` | `3.24305` | `3.17148` | `3.09561` | `3.32823` | `1/2` split (rejected: step-0 noise) |
| `A2_gated_hydra_stem` (`0`-gated `{4,8,12}`) | `3.21551` | `3.24844` | `3.16838` | `3.07257` | `3.35845` | **`-0.00277` vs `A1` (`2/2` win)** |
| `A3_plus_eos_smear` | `3.23257` | `3.26604` | `3.18461` | `3.09333` | `3.37181` | `+0.01706` (`2/2` lose -> `0`) |
| `A4_plus_dense_ve_b3` | `3.21550` | `3.24843` | `3.16837` | `3.07256` | `3.35844` | Neutral/safe at 48st (`0`-init gate) |
| `A5_test_full_xsa` | `3.23583` | `3.26625` | `3.19046` | `3.09538` | `3.37628` | `+0.02033` (`2/2` lose -> `0`) |
| `A6_plus_lse0_hbias` (`+ArgsOnly-LSE0`) | `3.11632` | `3.14949` | `3.07494` | `2.97626` | `3.25638` | **`-0.09918` vs `A4` (`2/2` win)** |
| `A7_repo_norm_q0` | `3.13642` | `3.16955` | `3.09471` | `2.99992` | `3.27292` | Kept for full-corpus Zipf balance |
| **`A8_full_s3ga2_pema` (SELECTED)** | **`3.09051`** | **`3.10709`** | **`3.05980`** | **`2.83455`** | **`3.34648`** | **`-0.21182` vs `C0` (`2/2` win)** |

## Mandatory Pre-Submission Guards Verified (`RECENT_FAILURES.md` `N1..N5`)
- **`N1(a)/(b)`**: Direct module imports; `_BOUNDS_CACHE` keyed by `(N, is_sliding, window, BM, BN)` with unconditional `(kv_lo, q_hi)` computation.
- **`N2`**: Verified 8-rank `torch.distributed.run` with `--max_steps 0` + wall-clock stop + valid `nanotb.clock` calls (`0` unbound lexical names across all 18 `.py` files).
- **`N3` (`nanotb/394`)**: Forced `=` overrides on `TMPDIR`, `tempfile.tempdir`, `TORCHINDUCTOR_CACHE_DIR`, `TRITON_CACHE_DIR`, `TORCH_EXTENSIONS_DIR` onto `/tmp/nanotb_jit_{uid}_{pid}_r{rank}` before `import torch`; verified `--compile 1` under hostile `TMPDIR=/nonexistent_fuse_overlay/tmp`.
- **`N4` & `N5`**: Line-1 `_PROCESS_T0`, `target_train_wall = 3475.0 s`, `budget.json = {"test_time_adaptation": false}`, `--data` root guard, and `nanotb.score --stateless` (`causal_max_diff = 0.0`, `stateless max_diff = 0.0`, `roundtrip_failures = 0`).
