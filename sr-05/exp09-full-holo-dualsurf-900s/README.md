# `[A][15m]` `sr-05/exp09-full-holo-dualsurf-900s`

**Group:** `A` (New Trunk / Attention & Pre-Attention Representation Screen) | **Setup:** `15m` (`<= 900 s`, `target_train_wall = 798.0 s`, `budget.json = {"test_time_adaptation": false}`)
**Preregistered Claim & Literature Issue:** `#f4f9805`
**Submission Archive SHA256:** `d43330472389a7e28dd60d3574093b96efd7f3207ad9e9e46f868308afdbe67f` (`97,660` bytes, `12` pure-static files)
**Direct Pure-Static Seed-0 Control:** `sr-26/exp04-dualsurf-roweq-static-900s@b29b98d9` (`nanotb/213`, **`0.151432` Dev AgenticBPB** in `834.88 s`, `3,329` steps, `#1 <= 900 s` pure-static trunk)

## Single-Component Trunk Change vs `sr-26/exp04@b29b98d9` (`holo_mode: 0 -> 1`)
- **Zero Copy / Pointer / TTA (`03:40 UTC` Fast-Lane Compliant):** Zero `pointer*`, `fit_pointer*`, `rendercopy*`, `copy_mixer`, `copy_engine`, `copysam`, or `suffix_prior` files; `budget.json = {"test_time_adaptation": false}`; `0` `/data/dev` reads; passes `roundtrip_check`, `offsets_check`, `causal_check` (`max_diff = 0.0`), and `stateless_check` (`max_diff = 0.0`).
- **Exact Single-Flag Trunk Unlock (`--holo_mode 1`, `--ssmax_mode 0`):**
  - On `12L x 1024D` `MHGAU` (`6` encoder + `6` U-Net decoder, `window_schedule = (1024, 2048, 4096, 8192, 2048, -1)`), `sr-26/exp04` (`holo_mode = 0`) masked `use_holo = False` on **4 of 12 layers (`33.3%`)**: **Trunk Entry (`L0, 1`, windows `1024, 2048`)** and **U-Net Decoder Entry (`L6, 7`, receiving `skip_5, skip_4`)**.
  - Masking `use_holo = False` disabled three fused pre-attention mechanisms simultaneously on `33.3%` of the backbone:
    1. **Causal Complex EMA Pre-Attention Q/K Short-Conv (`Holo-PPM*`, `gammas=(0.35, 0.65, 0.82)`)** — 1.54, 2.86, and 5.56-token causal short-conv (`Allen-Zhu & Li 2024` Physics of LMs 4.1 `arXiv:2404.05405`; `Gu & Dao 2023` Mamba `arXiv:2312.00752`; `Poli et al. 2023` Hyena `arXiv:2302.10866`; consistent with `GROUP_A.md` §1 where removing pre-attention short-conv hurt Inkling-2 by `+0.0100` Dev BPB).
    2. **Single-Layer `1-Hop KeyShift` (`yk_prev`)** — prefix-matching induction (`Olsson et al. 2022` `arXiv:2209.11895`; `Jelassi et al. 2024` `arXiv:2402.01032`; `Fu et al. 2023` H3 `arXiv:2212.14052`), enabling pure attention copying inside the trunk without external copy/pointer heads.
    3. **`AtomBridge` (`ve[:, :, 32:]` into Q/K)** — token-identity Q/K conditioning (`_VEAllProjFn` already projected `ve_all` for all 12 layers even when `L0,1,6,7` discarded `ve[:, :, 32:]`, and `DualSurface` (`Bojanowski et al. 2017` `arXiv:1607.04606`) already enriches `x0` at `L0` with 4-channel subword features).
  - Setting `holo_mode = 1` enables `use_holo = True` uniformly across all `12/12` layers (`243.360M` params vs `243.323M` in `sr-26/exp04`, `+36,928` params = `+0.015%`), reusing the exact same SM90 `_holo_scan_fwd_kernel` + `_gg_qk_rope_ssmax_fwd_kernel` already validated on `L2..5, L8..11`.

## Local 4-Seed (`[0, 1]` Discovery + `[2, 3]` Out-of-Sample Confirmation) Repo-Disjoint `/data/train` Ablation
Evaluated on `48` strictly unseen-repo `/data/train` validation sessions (`0` `/data/dev` reads) across `4` seeds (`192` unseen-repo session evaluations) on the scale-isomorphic `6L` (`3` encoder + `3` U-Net decoder, exact `33.3%` `L0 + L3` mask) proxy:

| Arm | `Disc(0,1)` `sph05` | `OOS(2,3)` `sph05` | 4-Seed `raw` | 4-Seed `sph05` | $\Delta$ vs `c00` | `c6` (Copied) | `c7` (Synth) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `c00_sr26_ctrl` (`holo_mode=0, ssmax_mode=0`) | `1.274620` | `1.595174` | `1.430365` | `1.434897` | `+0.000000` | `0.868873` | `4.373864` |
| **`c10_holo_all` (`holo_mode=1, ssmax_mode=0`)** | **`1.262761`** | **`1.525673`** | **`1.385085`** | **`1.394217`** | **`-0.040680`** | **`0.821070`** | **`4.370174`** |
| `c01_ssmax_glob` (`holo_mode=0, ssmax_mode=1`) | `1.271837` | `1.584707` | `1.423132` | `1.428272` | `-0.006625` | `0.866456` | `4.345397` |
| `c11_holo_all_ssglob` (`holo_mode=1, ssmax_mode=1`) | `1.267308` | `1.527162` | `1.387478` | `1.397235` | `-0.037662` | `0.817932` | `4.405151` |
