# `sr-51/inkling2-head-init` — Two-Seed `Inkling 2 Mini` Readout Softcap, Pre-Bias Marginal, `lm_head` Decoupling, and Embedding Radius Ablation

## Scope & Protocol

Controlled two-seed (`0, 1`), 9-arm held-TRAIN `<tool_args>` BPB study on the official `/opt/start/arch/inkling_2_mini` looped architecture (`12` physical layers, `3` middle-core passes = `24` logical visits, `5:1` sliding/full attention, Block Attention Residuals + cross-pass rank-`16` `MessageGate`s, normed token embedding, `MuonH` + `AdamH` + `Adam`) scaled to `D=64, H=4, KV=2, hd=16, inter=128, d_rel=8, rel_extent=64, W=64, T=128` (`vocab=128,256`, `16,527,824` total parameters, `16,416,768` embed+head, `111,056` physical non-embed, `222,224` logical non-embed activations).

Every arm shares bit-identical training window starts and token order per seed (`batch_sha256 = f1d5180ec3fc14be079d47535a3e09177bfc59e3efce85ae6d4edd62914019b0` on seed `0`, `74398c659244efdcf6284e9360847241b53549ea784f1a9b9172bf96973c161a` on seed `1`, identical to `sr-51/native-softcap-marginal`), `128` optimizer steps (`16,384` positions), and identical evaluation on the `24` unseen held-TRAIN repositories in `/workspace/q51-panel` (`0` official Dev runs; `/data/dev` is never read).

## Two-Seed Held-TRAIN 24-Repo `<tool_args>` BPB Results

| # | Arm | `head_mode` | Pre-Bias `b_v` | `indep_head` | `emb_sqrtD` | Seed 0 BPB | Seed 1 BPB | 2-Seed Mean | Seed Spread | `t=0` Self-Logit Adv (nats) |
|---:|---|---|:---:|:---:|:---:|---:|---:|---:|---:|---:|
| 1 | `stock_unbiased` | `linear` | No | No | No | `3.786129` | `3.714967` | `3.750548` | `0.071162` | `+3.47` |
| 2 | `unbiased_asym23` | `asym23` | No | No | No | `3.934240` | `3.871894` | `3.903067` | `0.062346` | `+3.47` |
| 3 | `biased_uncapped` | `linear` | Yes | No | No | `3.257849` | `3.258515` | `3.258182` | `0.000666` | `+3.47` |
| 4 | `tanh30_prebias` | `tanh30` | Yes | No | No | `3.207512` | `3.316994` | `3.262253` | `0.109481` | `+3.47` |
| 5 | `asym23_prebias` | `asym23` | Yes | No | No | `3.260220` | `3.259530` | `3.259875` | `0.000690` | `+3.47` |
| **6** | **`asym23_prebias_indep`** | **`asym23`** | **Yes** | **Yes** | **No** | **`3.241498`** | **`3.247360`** | **`3.244429`** | **`0.005862`** | **`+0.05`** |
| 7 | `asym23_prebias_indep_sD` | `asym23` | Yes | Yes | Yes | `3.284971` | `3.283994` | `3.284483` | `0.000977` | `+0.06` |
| 8 | `tanh30_prebias_indep` | `tanh30` | Yes | Yes | No | `3.267135` | `3.270167` | `3.268651` | `0.003032` | `+0.05` |
| 9 | `tanh30_prebias_indep_sD` | `tanh30` | Yes | Yes | Yes | `3.312964` | `3.306406` | `3.309685` | `0.006558` | `+0.06` |

## Paired Two-Seed Byte-Weighted 10,000-Draw Repo-Cluster Bootstrap Contrasts

- **Unbiased `+5`-shifted softcap failure & pre-bias `b_v` resolution (`48/48` repo-seed wins)**:
  - `unbiased_asym23` vs `stock_unbiased`: **`+0.152519` mean BPB worse** (`95% CI [+0.123593, +0.195085]`, Seed 0 `+0.148111` `0/24`, Seed 1 `+0.156927` `0/24`, `0/48` wins), replicating `sr-15` (`#166899d`) on `128,256`-vocab `Inkling 2 Mini`: under sphere-retracted `AdamH`, unbiased `+5`-shifted sigmoid softcapping compresses dynamic range below the `~13`-nat empirical token frequency spread.
  - `biased_uncapped` (`raw + b_v`) vs `stock_unbiased`: **`-0.492366` mean BPB** (`95% CI [-0.544972, -0.431417]`, Seed 0 `-0.528280` `24/24`, Seed 1 `-0.456453` `24/24`, `48/48` wins).
  - `asym23_prebias` vs `unbiased_asym23`: **`-0.643192` mean BPB** (`95% CI [-0.693917, -0.597514]`, `48/48` wins).
- **Cross-seed stability & `#1` ranking of `asym23_prebias_indep` (`23 * sigmoid((raw + 5) / 7.5) + b_v`, `indep_head=True`, `emb_sqrtD=False`)**:
  - `tanh30_prebias` (`indep_head=False`) suffered a **`+0.109481` BPB cross-seed swing** between Seed 0 (`3.207512`) and Seed 1 (`3.316994`, `+0.058479` worse than `biased_uncapped` on Seed 1, `7/24` wins), finishing `+0.004071` worse than `biased_uncapped` on two-seed mean (`3.262253` vs `3.258182`). Under stock cloned `embed -> lm_head` + `Block 0 -> final_h` `1/5` Block-AttnRes weight (`t0_self_logit_adv = +3.47` nats at `D=64`, `+9.95` nats at `D=512`), symmetric `+30`-nat upward logit headroom permits overconfident `logsumexp` spikes on unseen repositories.
  - **`asym23_prebias_indep`** ranked **`#1` overall on two-seed mean (`3.244429`)**, `#1` on Seed 1 (`3.247360`), and `#2` on Seed 0 (`3.241498`), with `18.7x` smaller seed spread (`0.005862` BPB):
    - vs `stock_unbiased`: **`-0.506119` mean BPB** (`95% CI [-0.550940, -0.462642]`, `48/48` wins).
    - vs matched `tanh30_prebias_indep`: **`-0.024222` mean BPB** (`95% CI [-0.044931, -0.005139]`, Seed 0 `-0.025636` `14/24`, Seed 1 `-0.022807` `15/24`, `29/48` wins — 95% CI strictly `< 0`), cross-validating `sr-51/native-prebias-softcap-shape`: asymmetric `[-15.20, +7.80]` PMI capping beats symmetric `[-30, +30]` capping on unseen repositories.
    - vs `asym23_prebias` (`indep_head=False`): **`-0.015446` mean BPB** (`95% CI [-0.035040, +0.001236]`, Seed 0 `-0.018721` `17/24`, Seed 1 `-0.012170` `12/24`, `29/48` wins), cutting `t0_self_logit_adv` from `+3.47` to `+0.05` nats at `D=64` (`+9.95` to `+0.19` nats at `D=512`).
    - vs `biased_uncapped`: **`-0.013752` mean BPB** (`95% CI [-0.043421, +0.012146]`, Seed 0 `-0.016350` `16/24`, Seed 1 `-0.011154` `13/24`, `29/48` wins).
- **Clean two-seed falsification of `emb_sqrtD=True` (`1/sqrt(D)` embedding initialization)**:
  - `asym23_prebias_indep_sD` vs `asym23_prebias_indep`: **`+0.040053` mean BPB worse** (`95% CI [+0.028199, +0.054028]`, `+0.043472` `3/24` on Seed 0, `+0.036634` `7/24` on Seed 1, `10/48` wins).
  - `tanh30_prebias_indep_sD` vs `tanh30_prebias_indep`: **`+0.041034` mean BPB worse** (`95% CI [+0.008793, +0.067897]`, `+0.045829` `6/24` on Seed 0, `+0.036239` `8/24` on Seed 1, `14/48` wins).
  - Under scale-invariant `embed_norm` + unconstrained `Adam`, `8x` larger initial `||e_v||` (`RMS 0.12334` vs `0.01542`) cuts Adam's angular step rate `lr / RMS(e_v)` by `sqrt(D)`.

## Reproduction

```bash
python3 sr-51/inkling2-head-init/reproduce.py --verify-only
python3 sr-51/inkling2-head-init/reproduce.py /workspace/q51-vocab-transfer/fixture /workspace/q51-panel /tmp/sr51-inkling2-head-init-repro
```
