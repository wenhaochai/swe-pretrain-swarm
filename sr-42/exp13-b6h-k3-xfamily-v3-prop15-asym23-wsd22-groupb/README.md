# sr-42/exp13-b6h-k3-xfamily-v3-prop15-asym23-wsd22-groupb

**Group B — Data Efficiency | Pure-Static `6h` `K=3` Cross-Family v3 Flagship**
(`budget.json = {"seconds": 21600, "test_time_adaptation": false}`, `target_train_wall = 20820s`)

Builds-on: `sr-42/exp12-b6h-k3-xfamily-inkling-deep24-wide16-groupb@dd64e2aa`, `nanotb/395` (`0.10257`), `nanotb/399` (`0.14028`), `nanotb/361` (`0.11467`).

## v3 Upgrades Over `exp12`

1. **`--wsd_decay 0.22` (`stable_end = 0.78`) + neftune/emb_drop anneal fix + aligned post-`0.78` `Sphere-SWA`/`Sphere-PEMA`**: Fixes `t_frac_sched <= args.wsd_decay` bug to `stable_end = 1.0 - args.wsd_decay`, completes `extra/` cooldown by `t=0.76`, and initializes both `Sphere-SWA` and `Sphere-PEMA` strictly in pure-primary cooldown.
2. **Exact `prop15` Proportional Arg-Dense Windowing (`--window_prop_alpha 0.15`, `--golden_part_tile 0`)**: Samples `p(w) ∝ n_args(w) + 0.15 * mean(n_args)` in BOTH primary (`build_block_arg_cs(cats_mmap, block=256)`, `0.20s / 50M toks`) and `extra_stream.py` (`_TierPacker._enqueue_session` exact token-level `arg_cs`), with `warm = min(ctx_warmup, T // 2)`.
3. **`asym23` Asymmetric Sigmoid Logit Softcap (`SOFTCAP_MODE=1`) on all 3 members** (`--inkling_readout asym23`, `--mhgau_readout asym23`).
4. **Calibrated `--res0_rel 0.12`** (`83–85% res==1`) + **`--sys_macro_strip_bpe 0`** (fit BPE on full docs, apply BOS-safe `SysMacro` at encode time).
5. **`--inkling_lexmix_layers ""`** on `m0` `Inkling2Mini` (removes conflict with `HydraMem(src0) + Canon-D/AC`), keeping All-18L DCT-II Split-Band FA3 (`near=64, freqs=32`), `BoundFull[3,9,15]`, `SublayerScale(2.0, 0.5)`, `SmearGate`, `ArgsOnly-LSE0` `sqrt_repo`.

## Verification

- Unit tests: `prop15` TV `0.00984`, `extra_stream` `prop15` `919/1000`, `wsd_decay=0.22` schedule exact.
- Full-scale meta-device init: `m0=286.65M`, `m1=457.50M`, `m2=482.62M`, all `softcap_mode=1` (`asym23`).
- 8-rank loopback Gloo DDP `K=3` smoke test: `8/8` ranks exit `0`, all v3 controls verified in `config.json`.
- Isolated `spec_from_file_location('x', 'model.py')` scorer (`beta_geo=0.0` & `0.45`): `stateless=0.000e+00`, `causal=0.000e+00`.
- `nanotb.judge.check_submission == None`, `0` scanner hits, `0` `__pycache__`.
