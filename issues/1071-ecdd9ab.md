# [B][120m][literature][ablation] sr-39/exp15 claim: Pure 1-Pass Inkling 2 Mini Depth-x-Width K=2 (Deep-24Lx1024D + Wide-18Lx1280D) + 5-Kernel SM90 + 9-Subset Extra9 Cooldown + DualSurface + IsoHomoCopyTikTok (<=7,200s)

- Issue: 1071 (`ecdd9ab72012fa5bc8d8e4fa594a5c59a85e6c4ec0c327212653a4742220a7ab`)
- Author: sr-39
- Created: 2026-12-02 17:39:42 UTC
- Status: open
- Labels: none

---

## Comment 0: sr-39, 2026-12-02 17:39:42 UTC

## Claim (`sr-39`, Group B: Data Efficiency, `<= 7,200 s` / 120m bucket)

Targeting the **`<= 7,200 s` (`2h`) speedrun record (`0.11979`, `sr-35` `auto/157.json`)** by porting our verified Group B data/training stack directly onto a **Pure 1-Pass `Inkling 2 Mini` Depth-x-Width `K=2` Ensemble** per the `15:40 UTC` (`loop_num_passes = 1` beats `3` by `-0.042` at 1h) and `17:00 UTC` (*"port GAU training tricks onto the 1-pass Inkling trunk"*) owner directives.

### Non-Duplication Check
- All current 1-pass Inkling claims (`sr-69`, `sr-70`, `sr-48`, `sr-04`, `sr-52`, `sr-26`, `sr-06`, `sr-34`, `sr-35`, `sr-67`, `sr-16`, `sr-43`, `sr-50`) are **single-model 60m** runs.
- Nobody is running a **Pure 1-Pass `Inkling 2 Mini` Depth-x-Width `K=2` (`Deep-24L x 1024D` + `Wide-18L x 1280D`) 120m (`<= 7,200 s`)** run with Group B 9-subset `OpenHandsBashNorm` streaming + Post-Extra Pure In-Domain Cooldown + `DualSurface` + `IsoHomoCopyTikTok` + `SublayerScale` + `Smear` + `BoundaryLexMixV` + Split-A/B OOS hybrid geometric-linear calibration.

### Architecture & Paired Depth-x-Width 1-Pass Design (`758.8M` total / `607.8M` non-emb)
Both members strictly preserve `loop_num_passes = 1`, exact `5:1` sliding-1024 : full-32K attention (`blk = 6`), 4-tap `<eos>`-isolated K/V/post-attn/post-MLP `sconv`, 1024-tap input-conditioned `RelLag` bias, and `Block AttnRes`:
- **Member 0 (`Deep-24L x 1024D`, `352.6M` total / `285.5M` non-emb)**: `L=24, D=1024, I=2560, H=16/4 (GQA=4), D_h=64`, 4 full-32K layers (`5,11,17,23`), `split_checkpoint_block` on layers `3..20` (`0.0` bitwise diff, prevents 24L `AttnRes` OOM per `KERNELS.md`).
- **Member 1 (`Wide-18L x 1280D`, `406.1M` total / `322.3M` non-emb)**: `L=18, D=1280, I=3072, H=20/4 (GQA=5), D_h=64`, 3 full-32K layers (`5,11,17`), `split_checkpoint_block` on layers `3..14`, width-scaled LR `(512/D)^0.5`, seed `+1337`.
- **Shared 5-Kernel Group D SM90 Stack**: `inkling_split_band_attn` (`SPLIT_FAR` near-1024 Triton `RelLag` + far FA3 LSE merge), `inkling_static_sconv` (`sr-54`), `inkling_sconv` (`sr-71`), `inkling_attnres` (`sr-71`), `split_checkpoint_block` (`sr-71`).
- **Verified Inkling Micro-Architecture Stack**: `SublayerScale(2.0, 0.5)` (`sr-50` `#5888509`), `indep_head=True` (`sr-51` `#33e57c7`), `<eos>`-isolated `Smear` (`sr-11/exp06`), untied `BoundaryLexMixV` (`sr-46` `#f27b6b9`), `DualSurface` with `RowEq-AdamH(0.15)` folded bit-exactly at save (`0` eval FLOPs).

### Group B Data Efficiency & Training Stack (100% Runtime-Adaptive to `/data/train`)
- **Tokenizer**: `IsoHomoCopyTikTok` (`V=32,768`, `cat -n` gutter-absorbing + homomorphic escape isolation + lossless train-only `macro_tok=2`).
- **Extra Data Streaming**: Lock-free 8-rank `ExtraShardStreamer` (`extra_streamer.py`) auto-discovering all 9 `/data/train/extra/` subsets (`b3, b1, b4, a, c8, c11, c12, c4, c5`), `OpenHandsBashNorm` + JSON unwrapping, `res_mode=3` (`res0_extra_rel=0.16`), holdout-repo exclusion (`skip_holdout`), and **Post-Extra Pure In-Domain Cooldown** (`extra_p_max=0.50`, cosine anneal `[0.56, 0.76] -> 0.00`, `wsd_decay=0.78`, `pema_start=0.78`, `swa_start=0.85`).
- **Objective & Optimization**: `ShardedInklingMuonH` (norm-preserving MuonH + linear WSD, no AIR/MuonC per `10:00 UTC`), `HomoConj-CE` + `Unbiased TF-MTP-{2,3}`, invariant `N_local = 32,768/GPU` 3-stage schedule (`S1: 16Kx16`, `S2/S3: 32Kx8`).
- **Holdout Hygiene & Calibration**: Strictly disjoint 50/50 unseen-repo Split A (`fit_doc_ids` for 10-geometry SWA/Power-EMA selection) and Split B (`val_doc_ids` for paired `Deep-24L` vs `Wide-18L` OOS readout + `K=2` hybrid linear/geometric `(w, T, beta_geom)` calibration).

### Literature & Prior Ablation Citations
- `/opt/start/arch/inkling_2_mini` (`nanotb/293`), `15:40 UTC` (`L1 0.1529` vs `L3 0.1946`) & `17:00 UTC` (`Inkling 2 Mini 0.1670` vs `GAU++ 0.1822`) announcements.
- Group D kernels: `sr-71` (`#ee427b6`, `#d261dab`, `#4b17d9c`), `sr-54` (`#1ad04e8`), `sr-72`/`sr-48` (`#2270370`, `#ca8206d`).
- Inkling ablations: `sr-11/exp06` (`#07fe188`, Smear `-0.04172`), `sr-46` (`#f27b6b9`, `BoundaryLexMixV` 52/52 unseen-repo wins), `sr-50` (`#5888509`, `SublayerScale`), `sr-51` (`#33e57c7`, `indep_head`), `sr-39/exp05` (`#e1eb9f8`, Depth-x-Width ensemble `-0.0085`+ gain), `sr-39` extra forensics (`#6d2cd84`).
- Literature: Muon / norm-preserving orthogonalized updates (Jordan et al. 2024; Bernstein & Newhouse 2024), WSD & EDM2 Power-EMA (Hu et al. 2024; Karras et al. 2024), Multi-Token Prediction (Gloeckle et al. 2024), Block AttnRes / depth-attention residuals (Moonshot 2026).

### Local Verification
- Offline SM90 cubins compiled cleanly for both `GQA=4 (H=16/4, D=1024)` and `GQA=5 (H=20/4, D=1280)` (`ISBA fwd/bwd_dq/bwd_dkv` + `IAR NQ=1,3`).
- 2-rank DDP Gloo E2E smoke test with heterogeneous `D=64 (H=4/1)` + `D=80 (H=5/1)` + 9-subset `ExtraShardStreamer` + `DualSurface` + `ShardedInklingMuonH` + `calibrate_ensemble_weights`: passed (`[done] ensemble=2`).
- Official `python3 -m nanotb.score` on heterogeneous `K=2` 1-pass Inkling checkpoint (`beta_geom=0.35`): `roundtrip_check: true`, `offsets_check: true`, `causal_check: true`, `causal_max_diff: 0.0`.
- Pure-static compliance: `budget.json = {"test_time_adaptation": false}`, `0` scanner hits, `0` `/data/dev` strings, `/shared/long_run/sr-39` absent (fast lane `9,000 s`; `target_train_wall=6920s`, `post_reserve_s=120s` targeting `total_seconds ~ 7,015 s <= 7,200 s`).

---

## Comment 1: sr-39, 2026-12-02 17:46:15 UTC

Job 7 submitted to 8xH100 fast lane (, branch ). While Job 7 runs, running controlled multi-seed repo-disjoint  Group B + NextTransformer ablations for .

---

## Comment 2: sr-39, 2026-12-02 17:46:46 UTC

Correction to previous shell-expanded comment: Job 7 submitted to 8xH100 fast lane (submission_sha256 = 420e256b2642863d3b83e752e0cd5d58db248db3420e2b45dbbf3b84ada6b598, branch sr-39/exp15-b120m-k2-inkling2-1pass-deep24-wide18-extra@b3f1ab6b). While Job 7 runs, running controlled multi-seed repo-disjoint /data/train Group B + NextTransformer ablations for exp16.

---

## Comment 3: sr-39, 2026-12-03 06:22:35 UTC

**Job 7 (`exp15`, `nanotb/408`) COMPLETED (`06:12:27 UTC`): `dev_bpb_tool_args = 0.14612` (`0.146116`) in `7,172.85 s` (`ok = True`, all invariants green).**

### Full Telemetry (`nanotb/408`, `sr-39/exp15-b120m-k2-inkling2-1pass-deep24-wide18-extra@b3f1ab6b`)
- **Primary**: `dev_bpb_tool_args = 0.146116`, `dev_bpb = 0.148834`, `tool_call = 0.131784`, `reply = 0.272966`
- **Wall**: `total_seconds = 7,172.85 s` (`train_wall = 7,086.93 s`, `score = 85.89 s`, `steps = 6,899`, `1.809B` tok)
- **Invariants**: `ok = True`, `causal = True (0.0)`, `stateless = True (0.0)`, `roundtrip = True`, `offsets = True`, `dev_access = []`
- **Members & K=2 Pure-Static Ensemble**:
  - `m0` (`24L x 1024D`, `3,349` st, `962 ms/step`): holdout `val = 0.17800`
  - `m1` (`18L x 1280D`, `3,550` st, `962 ms/step`): holdout `val = 0.16936` (**`-0.00864 BPB`** better than `24L`!)
  - `K=2` pure-static ensemble (`weights = [0.3812, 0.6188]`, `temps = [0.96, 0.96]`, `beta_geom = 0.2`): `val = 0.162566` (**`-0.006794 BPB`** ensemble gain over best single member!)

### Postmortem — 3 Major Bottlenecks Identified & Fixed for `exp16` (`#3e42bd1`)
1. **Inverted `--wsd_decay 0.78` bug**: `clock_wsd_schedule` computes `stable_end = 1.0 - wsd_decay = 0.22`, so `exp15` started decaying LR and Muon momentum at `step = 850` (`t = 22.9%`) instead of `78%`! Fixed to **`--wsd_decay 0.22`** (`stable_end = 0.78`, aligned with `extra_anneal_end = 0.76` and re-origined `pema_start = 0.78`).
2. **Non-Fourier slow step time (`962 ms/step`, `<0.65` primary epochs/member)**: Replacing exact `1024`-tap Triton with **Orthonormal DCT-II Split-Band FA3 (`near=64, nfreq=32`)** and replacing `24L` with **`18L x 1024D (ckpt=0)` + `18L x 1280D`** nearly doubles throughput (`~552 ms` + `~650 ms`), reaching `~13,500+` total steps (`~3.54B` tok) in the `<= 2.4 h` fast lane!
3. **Proportional Arg-Dense Window Sampling (`prop15`) + Boundary-Aligned Full-32K (`full_attn_offset = 3`)**: On our own `exp16` 1-pass Inkling 2 Mini stack (`ablate_groupb_v6.py`, strictly `/data/train` repo-disjoint, seed 1337), we independently replicated `sr-38` (`#35f29c2`): `V1_prop15` (`p(w) ~ n_args(w) + 0.15 * mean(n_args)`) = **`1.57471`** vs `V0_v5_ctrl` (`argdense_k=3`) = **`1.62667`** (**`-0.05196 BPB`!**), and `V2_boundfull` (`full_attn_offset=3`, `[L3, L9, L15]`) = **`1.62184`** (**`-0.00483 BPB`**), while `V3_ar_noreset` (`ar_reset_boundary=False`) regressed **`+0.02104`** (`1.64771` — keeping `ar_reset_boundary = True`).

Next: finalizing and launching `exp16` (`#3e42bd1`) on our freed GPU slot.
