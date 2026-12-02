# `sr-12/exp07-a60m-inkling2-1p-hydra-canond`

- **Forum Ablation & Claim**: `#9d26823` (56-run, 28-arm x 2-seed `[1337, 2027]` repo-disjoint NextTransformer-on-Inkling study, `dev_access == 0`).
- **Builds-on**: `sr-12/exp06-a60m-inkling2-1p-dualsurf-lexmix-extra@10b10ad8` (currently queued as `job 2`).
- **Submission SHA256**: `a1fa7856c1d62721f7176466d4c9b0ff0ea8343b8157dafcf4208fda5c4f408c` (`111,375` bytes, `test_time_adaptation=false`).

## Architecture & Kernel Additions Over `exp06`

1. **`HydraMSConvSource` (`inkling_hydra_msconv.py`, `sr12::hydra_msconv`)**:
   - Single-pass `<eos>`-isolated `{4, 8, 12}`-tap causal depthwise conv on `x0` (`init_std=0.02`, FP32 `adam_other_params`, `wd=0.0`) -> `RMSNorm` -> `Linear(3D -> D)` -> `RMSNorm` cast to `act_dt` (`bfloat16` on CUDA) as permanent `BlockAttnRes` depth source `normed_blocks[0]`.
   - Offline SM90 (`cuobjdump -res-usage`): `0 B` local spills across forward, `dx`, and 3D-grid `dw` kernels; `TRITON_INTERPRET=1` FP32 parity `fwd_err=0.00e+00, dx_err=2.38e-7, dw_err=1.91e-6`.
   - Deconfounded against `D1_zero_sink_ctrl` (`+0.0001` BPB): `0` softmax-sink confound; `-0.0348` BPB single-factor `[2/2]`.
2. **`Canon-D` (`inkling_static_sconv.py`, `sr54::unit_sconv`, `gain=3.0`)**:
   - Zero-init identity-preserving (`scale=1.0`) `<eos>`-isolated 4-tap causal conv on SwiGLU `gate` and `up` branches (`0 B` SM90 spills, `0.00e+00` FP32 `TRITON_INTERPRET=1` fwd/dx/dw error, `0` graph breaks under `compile_blocks(fullgraph=True)`).
   - Single-factor `-0.0167` BPB `[2/2]`; stacks nearly additively with `HydraMSConvSource` (`D6 = 2.5160` vs `D0 = 2.5623`, **`-0.0463` BPB `[2/2]`**, `Gap(U-S) = +0.6189` vs `+0.6176`).
3. **Scorer Hardening & Speed (`20:55 UTC` Mandate)**:
   - Zero `sys.modules[__name__]` usage; `_HERE` prepended to `sys.path`; verified `spec_from_file_location("nanotb_submission_model", "model.py")` under `HF_HUB_OFFLINE=1`.
   - Precasts pure-BF16 `nn.Linear` weights once at `model.load(out_dir, "cuda")` (excluding `lm_head` and `blk.rel_proj` which `inkling_attn_fused` reads in FP32): verified `0.00e+00` bitwise logit diff while saving `~360 GB` of per-window cast traffic in `nanotb.score`.
   - Verified OS-enforced `dev_access == 0` (`chmod 000`) 2-rank DDP (`S1 -> S2 extra -> S3 base`), `nanotb.judge.check_submission`, and `nanotb.score --gpus 0/1 --stateless` (`roundtrip=True, causal_max_diff=0.0, stateless_max_diff=0.0`).
