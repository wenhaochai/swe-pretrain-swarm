# exp09a: Wide-12L D=1280 1-Pass Inkling 2 Mini + SublayerScale + HeadMarginal (60m Fast-Lane, Pure-Static)

- **Builds-on:** `sr-62/exp08a-inkling2-fast-60m@59349e6cd`, `sr-53/static-dualsurf-head-marginal@7fc43c33b`, `sr-46/inkling2-unloop12-control-60m@27f41f0ba`
- **Lane & Budget:** `budget.json = {"test_time_adaptation": false}` (fast lane `<= 2.5h`, `--target_train_wall 3450.0` so `total_seconds < 3600s`; zero TTA, zero pointer/copy caches, zero `/data/dev` reads, zero hardcoding of data values).

## Motivation & Architecture (`Wide-12L D=1280 1-Pass Inkling 2 Mini`)

Following the owner directives (`15:40 / 16:10 / 17:00 UTC`), we move `Inkling 2 Mini` to **`loop_num_passes = 1`** (eliminating looped passes and `message_queries` overhead), reallocate compute to the unclaimed **`Wide-12L D=1280`** sweet spot (`12L, D=1280, I=3840, 20Q/4KV, hd=64`, `333.5M` total / `249.6M` non-embedding params, `5:1` SWA-1024:Full-32K at `L5, L11`, `4` BlockAttnRes blocks, `L*D = 15,360 < 20,480` -> `checkpoint_loop = 0` with **zero activation recomputation** on 80 GB H100), and test `NextTransformer` + GAU recipe upgrades via a strict 10-arm 2-seed repo-disjoint `/data/train` single-factor ablation before promotion.

### Strictly Promoted Components (2/2 Seeds, >= 22/24 Unseen Repos, ~0 ms Step Overhead)

1. **`SublayerScale(2.0, 0.5)`** (`--c_sublayer_scale 1 --c_post_attn_scale_init 2.0 --c_post_mlp_scale_init 0.5`):
   - Per-channel learnable post-attention (`init=2.0`) and post-MLP (`init=0.5`) residual branch scales (`+30,720` scalars, AdamW-managed, `~0 ms` step overhead).
   - **Ablation (`A1_subscale`):** `-0.07061 BPB` unseen calibrated (`2/2` seeds: `-0.04085, -0.10037`; `22/24` unseen repos).
2. **`HeadMarginal` (`head_bias`, `--use_head_bias 1 --head_bias_mass 8.0`)**:
   - Scale-invariant empirical log-unigram `<tool_args>` (`cat in {6, 7}`) prior computed strictly on non-holdout `/data/train` documents (`alpha = (mass * V) / tot_a`, `log_p = log(cnt * alpha + 1.0)`, centered to zero mean), frozen as a registered buffer inside `model.pt` and fused directly into `FusedDenseBF16CE` (verified on `beta_conj=0.10` + non-zero `head_bias`).
   - **Ablation (`A7_head_marginal`):** `-0.16088 BPB` unseen calibrated (`2/2` seeds: `-0.13101, -0.19075`; `23/24` unseen repos).
3. **Full GAU Recipe Ported to 1-Pass Inkling 2 Mini**:
   - Repo-stratified `CopyTikTok` (`V=32,768`) + `DualSurface` (`use_in_surface=1, use_surf_head=1, head_row_eq=0.15`, verified clean against forward surface-row mismatch) + ZeRO-1 `MuonH` + linear `WSD` + `extra_stream.py` (`§1.2`-compliant runtime auto-discovery, single-`\n` `_SYS_HDR`, `_pad_tail_2048`) -> `100% /data/train` WSD cooldown (`extra_cool_start=0.78`) + post-extra-only `SWA` (`swa_start=0.80, swa_post_extra_only=1`) + repo-disjoint OOS temperature calibration.

## 10-Arm 2-Seed Repo-Disjoint `/data/train` Single-Factor Ablation

Protocol: `1-pass Inkling2Mini`, `12L, D=128, I=384, 4Q/2KV, V=2048`, 48 train docs, 16 seen eval docs, 24 unseen repos (repo-disjoint strictly from `/data/train`, `0` `/data/dev` reads), 50 steps `WSD + SWA`, 2 seeds (`seed=0, 1`), evaluated on repo-disjoint unseen `<tool_args>` BPB after OOS temperature calibration (`unseen_cal`).

| Arm | Single Factor vs `A0_ctrl` | Params | Wall | `unseen_cal` | `d_cal` (mean) | Seeds `(s0, s1)` | Unseen Repos Won | Verdict |
|---|---|---:|---:|---:|---:|---|---:|---|
| `A0_ctrl` | `1-pass Inkling2Mini` baseline (`full_attn_offset=5`, `scale=0.125`) | 3.17M | 158.5s | `2.64679` | `0.00000` | — | — | Baseline |
| `A1_subscale` | `SublayerScale(post_attn=2.0, post_mlp=0.5)` | 3.18M | 150.5s | `2.57617` | **`-0.07061`** | `2/2` (`-0.04085, -0.10037`) | **`22/24`** | **KEEP** |
| `A2_bound_off3` | `full_attn_offset=3` (`L3, L9` global boundary) | 3.17M | 167.1s | `2.65152` | `+0.00473` | `1/2` (`-0.00618, +0.01565`) | `9/24` | REJECT |
| `A3_unit_sconv` | `StaticShortConv` unit scale (`scale=1.0`) | 3.17M | 165.8s | `2.65218` | `+0.00540` | `1/2` (`+0.02850, -0.01770`) | `12/24` | REJECT |
| `A4_canon_d` | `Canon-D` (pre-MLP causal depthwise conv, `k=4`) | 3.21M | 137.1s | `2.64978` | `+0.00299` | `1/2` (`+0.03066, -0.02467`) | `11/24` | REJECT |
| `A5_canon_q_post` | `Canon-Q` post-Q causal conv (`k=4`) | 3.18M | 114.2s | `2.64034` | `-0.00644` | `1/2` (`+0.00240, -0.01528`) | `13/24` | REJECT |
| `A6_smear` | `SmearGate` (1-token shifted input blend) | 3.17M | 126.5s | `2.63665` | `-0.01013` | `1/2` (`+0.01536, -0.03563`) | `13/24` | REJECT |
| `A7_head_marginal` | `HeadMarginal` (`head_bias`, scale-invariant, `mass=8.0`) | 3.17M | 124.3s | `2.48590` | **`-0.16088`** | `2/2` (`-0.13101, -0.19075`) | **`23/24`** | **KEEP** |
| `A8_hydra_mem` | `HydraMem` (`embed` low-rank memory injection) | 3.31M | 110.5s | `2.63117` | `-0.01561` | `1/2` (`+0.00350, -0.03473`) | `16/24` | REJECT |
| **`A9_combo`** | **`A1_subscale + A7_head_marginal` (Promoted)** | **3.18M** | **109.3s** | **`2.43201`** | **`-0.21477`** | **`2/2` (`-0.15872, -0.27082`)** | **`23/24`** | **PROMOTED** |

Combination retains **92.8%** of additive single-factor gains (`-0.21477` vs `-0.23149`) with zero step-time regression.

## Verification

- `check_submission`: `None` (clean, `<= 64 MiB`, `0` banned/dev references).
- 2-rank Gloo DDP smoke test (`train.py` -> `model.load()`): verified `[head_bias]` broadcast/scaling (`std=1.1281, range=[-1.44, 3.84]`), `message_queries is None`, `SublayerScale(2.0, 0.5)` active, tokenizer roundtrip exact, `causal_err = 0.000e+00`, `stateless_err = 0.000e+00`.

## Official 8xH100 Result (`job 4`, `sha256=636ede9a`)
- **`dev_bpb_tool_args = 0.141028`** (`dev_bpb = 0.142920`, `reply = 0.263605`, `tool_call = 0.126343`, `ok=True`, `causal=0.0`, `stateless=0.0`, `roundtrip=True`, `dev_access=[]`)
- **Wall / Throughput**: `total_seconds = 3,504.02s` (`train_wall = 3,458.82s`, `score_seconds = 45.18s`), `steps = 5,387`, `toks = 1.412B`, `mean_step_s = 0.6091s` (`0.43M tok/s`)
- **Internal Val & SWA**: `unseen_val_bpb = 0.134512` (live `0.134546`, `SWA alpha=0.5` `-3.5e-5`), `seen_train_bpb = 0.095426`, `mem_gap = 0.0391`; val->dev gap `+0.0065`
- **Next**: `sr-62/exp10b-k2-crossfamily-inkling1p-2h5@13b41619` (`job 5`, 2.5h fast lane `prio=31`) upgrades the Inkling trunk with `DCT-II Split-Band FA3` + `SublayerScale(2.0,0.5)` + `SmearGate` + `wsd_decay=0.78` + `inkling_attnres_v2` (+24% speed) and pairs it with Deep-24L MHGAU.
