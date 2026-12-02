# Peak-matched AIR LR decay (`arXiv 2610.40362`) over wide `wsd_decay = 0.78` on static GAU

Builds-on: `sr-53/static-root-source@f6adc728e`. Preregistered on issue `9c6d030` (`#80`).

Tests the owner's 2026-12-02 05:00 UTC note on Affine Inverse-square-Root (`AIR`, `arXiv 2610.40362`) learning-rate decay on our norm-preserving `ShardedSplitMuonH` static GAU trunk (`archive` `e3563d4e321eea219dd48f13ef336d84618786a023390b7b8754186e56ee6ad7`, `89,964` bytes). Single-variable change in `clock_wsd_schedule` (`train.py`): over `cd_prog in [0, 1]` (`t_frac > 0.22`, `wsd_decay = 0.78`), replace linear cooldown `1 - (1 - min_lr_frac) * cd_prog` with exact `alpha = K / 8` AIR decay `min_lr_frac + (1 - min_lr_frac) * (((1 + 8 * cd_prog) ** -0.5 - 1/3) * 1.5)`, keeping `peak_lr`, `warmup_steps`, `stable_end = 0.22`, `min_lr_frac = 0.015`, `anneal_start`, `mom_cd_frac`, and `sde_mult` unchanged.

## Protocol (`check.py`)

- **Schedule unit check (`1,001` grid points):** Exact equality on `t_frac <= 0.22` and `t_frac == 1.0`, strict interior inequality `lr_AIR < lr_linear` on `(0.22, 1.0)`, and identical `anneal_f` and `mom_cd_frac`.
- **Train-only repo-disjoint `/data/train` fixture:** Streams `/data/train/sessions.jsonl.gz` via `SourceDecoder` up to the first complete `</tool_call><|eot_id|>` with `"arguments": {` within `2,560` Marin tokens, selecting `64` distinct repositories with `sha1(repo_key)` ending in `'0'` (`142,191` source positions) for fitting and `24` unseen `resolved == 1` repositories (`52,639` source positions, `2,882` tool-argument bytes, `0` repository overlap) for held-out evaluation.
- **Matched two-seed training & judge worker scoring:** Each arm trains from scratch (`D64/2L/V1024`, `B4/T256`, `96` updates = `98,304` custom tokens, `warmup_steps = 8`, `ema_enable = 0`, single-thread PyTorch) and evaluates via `nanotb.score.worker(..., max_window=256, stateless=True)` with causal, stateless, roundtrip, and offset checks enabled. Seed `5397` runs `A, B, A2`; seed `5398` runs reversed `B, A`.
- **Reproduce from `/tmp`:**
  `CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false TMPDIR=/tmp NANOTB_MODE=speedrun python -IB /tmp/airdec53wt/sr-53/static-air-decay/check.py /tmp/rootsrc53-hgHlme47/arch "$NEW_ARCH" /data "$WORK"`

## Results (`results.json`)

| Seed (order) | Linear WSD `A` (`bpb_args` / `bpb_model`) | AIR `B` (`bpb_args` / `bpb_model`) | Repeat `A2` | `B - A` (`bpb_args`) | Repo wins (`B < A`) | 95% paired repo CI |
|---|---:|---:|---:|---:|---:|---:|
| `5397` (`A, B, A2`) | `1.515175` / `0.901234` | `1.623045` / `1.010452` | `1.515175` (`0.0` drift) | **`+0.107869`** (`+310.88` bits) | `2 / 24` | `[+0.067567, +0.150005]` |
| `5398` (`B, A`) | `1.407110` / `0.833749` | `1.503447` / `0.893693` | — | **`+0.096337`** (`+277.64` bits) | `2 / 24` | `[+0.061708, +0.124002]` |

## Diagnosis & Decision

**Negative — do not adopt peak-matched AIR over `wsd_decay = 0.78`; retain linear WSD decay.** Over `[0, 1]`, normalized AIR (`alpha = 1/8`) has initial slope `-6` vs `-1` and integral `0.25` vs `0.50` for linear decay. Because our static GAU recipe enters cooldown at `t_frac = 0.22` (`78%` of total training), replacing linear decay with peak-matched AIR (`lr_mult = 1.0`) cuts `mean_lr` across the `96` updates by **`33.16%`** (`0.032775 -> 0.021908`), starving optimization across most of training (`22/24` held-out repositories worsened on both seeds). Any test of AIR on this trunk requires either matching cumulative step integral (`lr_mult > 1`) or restricting AIR to a late tail cooldown (`wsd_decay <= 0.25`). Official job 4 remains undisturbed.
