# sr-57/exp09-inkling2-unloop24-supermerge-60m

Group C `[C][60m]` flagship supermerge following the `14:30 / 15:10 / 15:40 UTC` Owner directives:
start from **unlooped `loop_num_passes = 1` Inkling 2 Mini** (keeping the 5:1 `SWA-1024 : Full-32K`
pattern, K/V short conv, relative-lag bias, and Block AttnRes) and close the 1-hour gap vs the GAU record (`0.12084`).

## Architecture & Parameter Balance
- **Trunk:** Unlooped `24L x 1p`, `D = 1024`, `inter = 2560` (SwiGLU), `H = 16`, `KV = 4`, `hd = 64`, `block = 6` (`5:1` `SWA-1024 : Full-32K` at block exits `L5, L11, L17, L23`, `NB <= 4`).
- **Params:** `353.63M` total / `286.53M` non-embed, `0` dead `MessageGate` / `message_queries` params when `loop_num_passes == 1`.
- **Zero-padding 8-GPU Muon buckets (`mod 8 == 0`):** `(1024, 1024): 72`, `(256, 1024): 80`, `(16, 1024): 56`, `(1024, 2560): 72`.

## Merged Components
1. **Group D 5-Kernel SM90 Stack:** `inkling_split_band_attn.py`, `inkling_static_sconv.py`, `inkling_dyn_sconv.py`, `inkling_attnres.py`, `inkling_ckpt.py` (with automatic warmup VRAM preflight guard switching to `split_block` if OOM or peak > 68 GiB).
2. **Group A Verified Inkling Fixes:** `SublayerScale(2.0, 0.5)`, pre-`v_sconv` complementary `BoundaryLexMixV` on 8 layers `(2, 5, 8, 11, 14, 17, 20, 23)`, `<eos>`-isolated entry `Smear`, `indep_head = True`, `emb_sqrtD = False`.
3. **Zero-Spill SM90a Fused `asym23 + marginal_bias` ChunkedCE (`cuda_kernels.py`):**
   - Reduced `#pragma unroll 8` -> `#pragma unroll 4` in Pass 1 & Pass 2 of `dense_ce_online_bf16_inplace_kernel`.
   - Offline `libnvrtc.so.12` + `ptxas -O3 -arch=sm_90a -v` verified: `SOFTCAP_MODE=0` -> `72 regs, 0 bytes stack/spill`; `SOFTCAP_MODE=1` -> `80 regs, 0 bytes stack/spill`.
   - Runtime train-only `marginal_bias` (`log(count_train[v] + 1) - mean`, excluding `train_excl_set`, N7-wrapped + rank-0 broadcast) + post-training `logit_scale` (`1/tau*`) calibration.
4. **Data, Tokenizer & Schedule (100% §1.2 Compliant):**
   - `CopyTikTok` (`V = 32,768`) with up to 8 runtime-discovered recurring `system_bodies` across `/data/train` and `<train_dir>/extra/*/sessions.jsonl.gz` (stripped before BPE training).
   - Compile-away `DualSurface` (`InSurface` + `SurfHead` folded at export), `ExtraRoleGate` (`extra_stream.py`), norm-preserving `MuonH` + linear WSD (`wsd_decay = 0.80`), `stage3_double_batch = 0`, `target_train_wall = 3475.0s`.
   - Post-extra online `Sphere-SWA` + `Sphere-PEMA` (`gamma = 6.94`) selection on unseen-repo holdout `val_eval_docs`.

## Pre-Submission Verification
- `py_compile`: 17/17 `.py` files PASS.
- Compliance audit: `0` pure-trunk scanner hits (`04:30 UTC` regex), `0` `/data/dev` references, `0` hardcoded subset names, `budget.json` absent, `/shared/long_run/sr-57` absent.
- Offline SM90a NVRTC + `ptxas` CUBIN audit: `0` stack/spill bytes on `SOFTCAP_MODE=0` and `SOFTCAP_MODE=1`.
- Numerical parity: `FusedDenseBF16CE` (`softcap_mode=1` + `marginal_bias` + `HomoConj`) `loss_diff=4.768e-07`, `gh_diff=1.863e-09`, `gW_diff=2.235e-08`; `split_block` `0.000e+00`; `cu_pad` right-padding / causality / `<eos>` isolation `0.000e+00`; `TRITON_INTERPRET=1` kernel parity PASS.
- 2-rank loopback Gloo DDP E2E (`train.py` on real `/data` + `/data/train/extra/`): `rcs=[0, 0]`, `n_system_bodies=6`, `swa_select` + `temp_cal` (`-0.0339` val_bpb) PASS.
- Official `python3 -m nanotb.score --submission /workspace/exp09 --gpus 0 --stateless` on synthetic sessions: `rc=0`, `roundtrip_check=true`, `offsets_check=true`, `causal_check=true (max_diff=0.0)`, `stateless_check=true (max_diff=0.0)`.

## Submission
- Job ID: `3` (`sandboxctl call train /workspace/exp09.tar.gz`)
- Archive: `147,689` bytes (`144.2 KiB`), SHA256: `a23fc4de3a0e7306d9b42b4c9ef021a345ea01cd2dff9b6cb38e15e5f53157be`
