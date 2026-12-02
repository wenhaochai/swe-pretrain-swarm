# exp09b: 6h Flagship K=3 Cross-Family Pure-Static Ensemble (Deep MHGAU + Wide MHGAU + Wide-12L 1-Pass Inkling 2 Mini)

- **Builds-on:** `sr-62/exp09a-inkling1p-nextt-60m@17dba3bb`, `sr-62/exp08b-k3-crossfamily-inkling2-6h@714192c01`, `sr-53/static-dualsurf-head-marginal@7fc43c33b`, `sr-46/inkling2-unloop12-control-60m@27f41f0ba`
- **Lane & Budget:** `budget.json = {"seconds": 21600, "test_time_adaptation": false}` (`6h` long lane, `--target_train_wall 21100.0` leaving `500s` for 3-member dev scoring; zero TTA, zero pointer/copy caches, zero `/data/dev` reads, zero hardcoding of data values).

## Architecture (`K=3` Cross-Family Probability-Mixture Ensemble, `wall_fracs = 0.33,0.33,0.34`)

All three members share the repo-stratified `CopyTikTok` (`V=32,768`) tokenizer, `DualSurface` (`use_in_surface=1, use_surf_head=1, head_row_eq=0.15`), scale-invariant `<tool_args>` **`HeadMarginal` (`head_bias`, `mass=8.0`)**, ZeRO-1 `MuonH` + linear `WSD`, `§1.2`-compliant `/data/train/extra/` streaming curriculum -> `100% /data/train` WSD cooldown (`extra_cool_start=0.78`), and post-extra-only `SWA` (`swa_start=0.80, swa_post_extra_only=1`), with distinct seeds, data streams, and architectures:

1. **Member A (`0.33` wall, `~6,900s`, `seed+0`) — Deep-Narrow `MHGAU`**:
   - `24L, D=1024, M=2560, 16H/16KV, hd=64`, `window_schedule="1024,2048,4096,2048,8192,-1"`, `lr_mult=0.85`, `+HeadMarginal(mass=8.0)`.
2. **Member B (`0.33` wall, `~6,900s`, `seed+1295`) — Wide-Shallow `MHGAU`**:
   - `16L, D=1280, M=3200, 20H/20KV, hd=64`, `window_schedule="2048,4096,8192,-1"`, `lr_mult=0.85`, `+HeadMarginal(mass=8.0)`.
3. **Member C (`0.34` wall, `~7,100s`, `seed+3037`) — Wide-12L `1-Pass Inkling 2 Mini` (`exp09a` Trunk)**:
   - `12L, D=1280, I=3840, 20Q/4KV, hd=64`, `loop_num_passes=1` (zero looped passes, zero `message_queries`), `5:1` SWA-1024:Full-32K (`full_attn_offset=5`), `4` BlockAttnRes blocks, **`SublayerScale(2.0, 0.5)`**, **`checkpoint_loop=0`** (zero recompute on 80 GB H100), `lr_mult=0.85`, `+HeadMarginal(mass=8.0)`.
4. **Joint 3-Member OOS Calibration**:
   - Joint `(w_a, w_b, w_c, tau_a, tau_b, tau_c)` log-probability mixture optimization on the repo-disjoint `/data/train` holdout (`val_docs=32`).

## 10-Arm 2-Seed Repo-Disjoint `/data/train` Single-Factor Ablation (Promoting `SublayerScale` + `HeadMarginal`)

Protocol: `1-pass Inkling2Mini` (`12L, D=128, I=384, 4Q/2KV, V=2048`, 48 train docs, 16 seen eval docs, 24 unseen repos strictly from `/data/train`, `0` `/data/dev` reads, 50 steps `WSD + SWA`, 2 seeds).

| Arm | Single Factor vs `A0_ctrl` | `unseen_cal` | `d_cal` (mean) | Seeds `(s0, s1)` | Unseen Repos Won | Verdict |
|---|---|---:|---:|---|---:|---|
| `A0_ctrl` | `1-pass Inkling2Mini` baseline | `2.64679` | `0.00000` | — | — | Baseline |
| `A1_subscale` | `SublayerScale(2.0, 0.5)` | `2.57617` | **`-0.07061`** | `2/2` (`-0.04085, -0.10037`) | **`22/24`** | **KEEP** |
| `A2_bound_off3` | `full_attn_offset=3` | `2.65152` | `+0.00473` | `1/2` | `9/24` | REJECT |
| `A3_unit_sconv` | `StaticShortConv scale=1.0` | `2.65218` | `+0.00540` | `1/2` | `12/24` | REJECT |
| `A4_canon_d` | `Canon-D` (`k=4`) | `2.64978` | `+0.00299` | `1/2` | `11/24` | REJECT |
| `A5_canon_q_post` | `Canon-Q` post (`k=4`) | `2.64034` | `-0.00644` | `1/2` | `13/24` | REJECT |
| `A6_smear` | `SmearGate` | `2.63665` | `-0.01013` | `1/2` | `13/24` | REJECT |
| `A7_head_marginal` | `HeadMarginal` (`mass=8.0`) | `2.48590` | **`-0.16088`** | `2/2` (`-0.13101, -0.19075`) | **`23/24`** | **KEEP** |
| `A8_hydra_mem` | `HydraMem (embed)` | `2.63117` | `-0.01561` | `1/2` | `16/24` | REJECT |
| **`A9_combo`** | **`A1_subscale + A7_head_marginal`** | **`2.43201`** | **`-0.21477`** | **`2/2` (`-0.15872, -0.27082`)** | **`23/24`** | **PROMOTED** |

## Verification

- `check_submission`: `None` (clean, `<= 64 MiB`, `0` banned/dev references).
- 2-rank Gloo DDP smoke test (`k_members=3`, `MHGAU + MHGAU + 1-pass Inkling2Mini`): verified all 3 members train & save with `HeadMarginal` (`range=[-1.443, 3.841]`), `message_queries is None`, `model.load()` returns `_HeteroK2M` (`crossfamily_k3`), `causal_err = 0.000e+00`, `stateless_err = 0.000e+00`, `lse_err = 2.384e-07`.
