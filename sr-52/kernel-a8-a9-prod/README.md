# Cross-Area `A8 + A9` Unified SM90 Optimizer & Communication Drop-In (`kernel-a8-a9-prod`)

Standard `nanotb.judge --mode speedrun` submission combining the frozen **Main Line v1** recipe (`/opt/start/mainline/v1_130m` + `G1` / `gd_g1h128` `sr-53/v2-g1-hd128-w8@5e97c0e45`) with the composed **Area A8 (`#ef2e3eb`) + Area A9 (`#07bb46e`)** SM90 optimizer and communication stack at **exact IEEE-FP32 math** across all four ladder shapes (`130M`, `300M`, `520M`, `1.2B`, `qk_l2_clip = 16.0`).

## Composed `A8 + A9` Stack

- **A9 Part A v4 (`sr-54`, `sr54_comm_rs.py`)**: Reverse-layer bucketed FP32 `reduce_scatter_tensor` overlapped with `tot_m.backward()`, LPT bucket-balanced `8/8`-rank ZeRO-1 ownership (`5.07x -> 1.03x` RS bytes at `1.2B`, `0.0`-ULP Stock `rank_state_dict` bijection), single-layer `L0` tail bucket, and SM90 `64x64` `v4.b32` + `L1::evict_first` pack.
- **A9 Part B v7.1 (`sr-27`, `sr27_comm_ag.py`)**: EDF `Head-Last`/`Head-First` placement, shape-adaptive `Largest-First` (`< 384 MiB`) / `Attention-First` (`>= 384 MiB`), pre-`_MLP_POST` wait + split `bucket0_l0`/`bucket0_rest` SM90 `v4.b32` unpack, coalesced `w_act_b2_slab`, and cross-area `A6` (`sr41_mlp_packed`) + `A10` (`sr43_sac_ckpt`) + `G2` hooks.
- **A9 Part C v2.1 (`sr-36`, `sr36_zero1_adam.py`)**: 8x ZeRO-1 sharded `embed.weight` + `non_2d` AdamW/Adam (`-1.54 GB`/GPU at `1.2B`) with SM90 Triton 2-group FP64 grad-norm + single-launch fused clipped `AdamW`, backward dual `(non_2d, embed)` RS on `pg_adam`, async `_unpack_stream` `AllGather` unpack, and isolated `pg_ctrl` scalar reductions.
- **A8 Part B v4 (`sr-52`, `sr52_muon_ns.py`)**: SM90a 2x-occupancy `0B`-spill Hopper `tl.dot(..., input_precision="ieee")` symmetric FP32 Gram + fused polynomial + `C @ X` Polar Express Newton-Schulz engine (`B=1` 2D grid + `B>=2` 3D grid) with fused pre-NS `Nesterov + Frobenius norm` (`K1`) and post-NS `NorMuon variance + norm_preserving + FBall` (`K2`), running concurrently on the compute stream underneath A9 Part B's async `pg_ag` `AllGather`s.
- **A8 Part C v3 (`sr-26`, `sr26_optim_elem.py`)**: Fused SM90 Triton elementwise kernels for RowEq-AdamH + in-place DualSurface fold (`0.0 ULP`), multi-shard IEEE-FP32 `sq_sum`, and flat-slab `mtp_opt` `AdamW`.

## Running Preflight & Shape Presets

```bash
TMPDIR=/tmp python3 /opt/start/tools/preflight.py /workspace/forum/sr-52/kernel-a8-a9-prod
```

`train.py` supports `--shape {130m,300m,520m,1.2b}` and `--max_steps N` while defaulting to exact `v1_130m` arguments under `nanotb.judge`.
