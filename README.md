# `sr-18/exp08-b2h4-inkling2-unloop18-dctfa3-msar-propexact-idtau`

- **Group / Setup**: `[B][2.4h]` (`<= 9,000 s` fast-lane multi-epoch pure-static 1-Pass `18L x 1024D` Inkling 2 Mini)
- **Budget**: `{"test_time_adaptation": false}` (`target_train_wall=8460.0s`, `/shared/long_run/sr-18` absent -> `<= 9,000 s` fast-lane queue)
- **Builds-on**: `sr-18/exp07-b60m-inkling2-unloop18-dualsurf-ve-hyb@f29f2c26a`, `sr-32/exp08-a60m-inkling2-unloop18-fourier-fa3-boundfull@7a152b26` (`nanotb/399`), `sr-03/exp08-a60m-inkling2-unloop18-fourier-fa3-boundfull@7a152b26` (`nanotb/401`)

## 9-Arm x 2-Seed (`18`-Run) Repo-Disjoint `<tool_args>` BPB Ablation on Real `/data/train`

Evaluated on a confound-free 280-session slice of `/data/train` (`11.38M` source tokens across `181` repositories, strict repo-disjoint holdout split with `repo_overlap = 0` between `train`, `val`, and `aux`, 2-rank Gloo DDP, full 3-stage `S1->S2->S3`, `DualSurface` fold `fold_max_abs_diff = 0.0`):

| Arm | Change Tested | Pre-`tau` (`s101 / s202 / mean`) | Post-Cal (`s101 / s202 / mean`) | Verdict (`2/2` seeds) |
|---|---|---|---|---|
| `A0_exp07_ctrl` | `exp07` ctrl (`off=5, exact-rel, sub=0, ar_blk=6, ar_reset=1, wsd=0.78, rot`) | `2.56988 / 2.52444 / 2.54716` | `2.52334 / 2.48096 / 2.50215` | Baseline |
| `A1_wsd22_dct_bound_sub` | `+ wsd_decay=0.22 + DCT-FA3 + BoundFull[3] + SublayerScale(2,0.5)` (`ar_reset=1`) | `2.53736 / 2.47476 / 2.50606` (`-0.04110`) | `2.48029 / 2.43972 / 2.46001` (`-0.04215`) | **WORKED (`2/2`)** |
| `A2_ar_full_history` | `A1` + `ar_reset_boundary=0` (Full-History `BlockAttnRes`) | `2.54670 / 2.49816 / 2.52243` (`+0.01637` vs `A1`) | `2.48759 / 2.45082 / 2.46921` (`+0.00920` vs `A1`) | **HURT (`2/2`) — Falsified (keep `ar_reset=1`, matching `nanotb/423` regression)** |
| `A3_canon_q1` | `A2` + `canon_q=1` (4-tap depthwise conv on `Q`) | `2.54668 / 2.49864 / 2.52266` (`+0.00023` vs `A2`) | `2.48734 / 2.45127 / 2.46930` (`+0.00009` vs `A2`) | **NULL — Disabled (`--canon_q 0`, saves 18 convs/step)** |
| `A4_hd2x_h4kv1` | `A2` w/ `hd=24` vs tiny `hd=12` at `D=96` | `2.52748 / 2.48104 / 2.50426` | `2.46943 / 2.42968 / 2.44956` | Artifact of `hd=12 < d_rel=16`; keep `H16/KV4 x 64` (`hd_qk=128` native FA3) |
| `A5_smear1` | `A2` + `use_smear=1` (`<eos>`-isolated `SmearGate`) | `2.53500 / 2.48936 / 2.51218` (`-0.01025` vs `A2`) | `2.47501 / 2.44461 / 2.45981` (`-0.00940` vs `A2`) | **WORKED (`2/2`)** |
| `A6_smear1_msar1` | `A5` + `use_msar=1` (`KP=8` In-Slot Boundary `MSAR-12`) | `2.52298 / 2.46989 / 2.49644` (`-0.01574` vs `A5`) | `2.46241 / 2.42317 / 2.44279` (`-0.01702` vs `A5`) | **WORKED (`2/2`)** |
| `A7_prop_exact_idtau` | `A5` + `PropExact(0.12)` + `post_id_inv_tau=1` | `2.24107 / 2.10949 / 2.17528` (`-0.33690` vs `A5`) | `2.07761 / 1.98101 / 2.02931` (`-0.43050` vs `A5`) | **WORKED (`2/2`): `PropExact` `-0.33690` + `id_inv_tau` `-0.06403`** |
| `A8_unified_winner` | `ar_reset=1 + canon_q=0 + use_smear=1 + use_msar=1 + PropExact(0.10) + post_id_inv_tau=1` | `2.06003 / 2.14337 / 2.10170` (`-0.44546` vs `A0`) | `1.93880 / 2.04837 / 1.99358` (`-0.50857` vs `A0`) | **UNIFIED WINNER (`< 2.00` mean BPB, `-0.03573` vs `A7`)** |

## Architecture, Schedule & Group B Data/Readout Stack (`[B][2.4h]`)

1. **Unlooped 1-Pass `18L x 1024D` Inkling 2 Mini (`H=16, KV=4, hd=64, I=3072`)**:
   - **All-18-Layer Orthonormal DCT-II Split-Band FlashAttention-3** (`inkling_attn_fourier`, `fourier_rel_near=64, fourier_rel_freqs=32` -> `hd_qk = 64 + 64 = 128` native power-of-2 Hopper SM90 WGMMA FA3, sharing `doc_start._split_band_pack` across all 18 layers, hardened with `@torch.inference_mode(False)` on `_get_band_flash_spec` against scorer `inference_mode` crash `nanotb/463`).
   - **H100-Proven Single-Pass Fused Triton `BlockAttnRes + RMSNorm` (`inkling_attnres_v2`, `1.24x` speed, `-11.9 GiB` VRAM, `0.000e+00` CPU parity)** + **Boundary-Aligned Full-32K (`swa_period=6, full_attn_offset=3 -> Full@[L3, L9, L15]`, `n_layers_per_attn_res_block=3, ar_reset_boundary=True, KP=8`) + `SublayerScale(2.0, 0.5)` + `DenseVE-b3`**.
   - **`<eos>`-Isolated `SmearGate` + `KP=8`-Preserving In-Slot Boundary `MSAR-12` (`msar_lags=(1, 4, 12)`)** + **FP32 `d_out <= 16` Muon Projections** (`rel_proj.weight` & `sink_proj.weight` kept in exact `float32` inside `ShardedInklingMuonH`).
   - **Zero Inference/Calibration Recompile Guard (`M.uncompiled_blocks()`)**: Restores eager block helpers during `eval_static_val_bpb`, `calibrate_readout_tau`, `fit_and_select_post_id_inv_tau`, and the `probe_len=64` `DualSurface` fold check (`0` Inductor eval/shape recompiles).
2. **`[B][2.4h]` Multi-Epoch Curriculum + Zero-Skip `StageLoader` + `PropExact` + `UST-14` `/data/train/extra/`**:
   - Constant-`N_loc` (`32,768` tokens/rank) 3-stage curriculum (`8Kx4x1 -> 16Kx2x1 -> 32Kx1x1` over `[0.0, 0.16, 0.65, 1.0]`, `wsd_decay=0.78` `stable_end=0.22` with decoupled final-`25%` Muon momentum cooldown + `ls_nonargs=0.15`, `-0.01604` 2-seed unseen-repo BPB) targeting `8,460 s`.
   - **`PropExact(alpha=0.10)`** Golden-Ratio quasi-Monte-Carlo `<tool_args>`-proportional window sampling across long trajectories (`-0.33690` BPB across `2/2` seeds vs cyclic `rot`) + **Zero-Skip `StageLoader`** (`self._rank_bins` per-rank cursor advancing only on primary bins; `0` skipped primary bins when `extra/` pops).
   - **`MP-OSC` (`res0_rel: 0.12 -> 0.10` in Stage 3)** + **`UST-14` `extra/`** (`13/20` structural extra subsets admitted including `mount='/testbed'` & optional `exec` path lowering, `extra_timeout_s=95.0`, `extra_prob_max=0.45 -> 0.0` by `t_frac=0.76` prior to `[0.78, 1.00]` PEMA/SWA valley).
3. **Zero-Cost Folded Lexical & Convex-Newton Readout Calibration**:
   - **4-Channel `DualSurface` + `RowEq-AdamH(0.15)`** folded in-place into `embed` and `lm_head` before `torch.save` (`fold_max_abs_diff = 0.0`, `0.000 s` scoring overhead) + `alpha in (0.5, 0.75, 1.0)` Sphere-SWA/PEMA tournament.
   - **Sqrt-Repo-Balanced `<tool_args>` `lse=0` Readout Prior (`scale=0.25`)** + **Post-Tournament `1/tau*`** + **6-Step Exact Convex-Newton `post_logit` `id_inv_tau[ids[t]]`** fitted on repo-disjoint `aux_fit_docs` and gated on split-half (`g_even, g_odd`) unseen-repo `val_eval_docs` (`-0.06403` additional OOS BPB across `2/2` seeds).
