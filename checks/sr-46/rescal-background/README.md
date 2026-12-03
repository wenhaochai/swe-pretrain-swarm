# General token-frequency error explains part of the argument correction

Fit the same model-residual formula in two ways: on the 9,785 argument targets alone, or on all 22,673 eligible lexical targets of the **same** 360 fit windows. Each uses `0.5 * log((observed+1)/(expected+1))`; expected counts sum raw checkpoint probabilities at the corresponding predictors. The third bias, argument minus all, is their vector difference applied once. Readouts are unconditional, with no feature or label gate. Both frozen main-only seeds use the earlier six-repo check panel of 5,743 literal argument bytes and 7,466 other targets. No tuning or model training.

| Fitted on | Δ argument BPB vs raw (4601 / 4602) | Δ other bits/token vs raw |
|---|---:|---:|
| All lexical targets | −0.06542 / −0.05110 | −0.04788 / −0.05153 |
| Arguments only | −0.13202 / −0.11153 | +0.12283 / +0.13229 |
| Argument bias minus all-target bias | −0.07324 / −0.06427 | +0.16398 / +0.18128 |

Some of the gain can be had **without targeting arguments**: correcting the marginal on all selected lexical positions improves both metrics in both small models. Fitting specifically to arguments gives a bigger argument improvement, at the cost of other tokens. Subtracting the general bias also worsens off-target performance compared with keeping the argument bias intact. Logit adjustments compose linearly; negative log likelihood does not, so these are not additive shares of the score change. The sample was stratified for argument presence and is not representative of all corpus tokens. No official throughput, later-checkpoint or speedrun BPB implied.

Set up the parent `../residual-calibration` and `../rescal-match` studies under `/workspace`. Copy `run.py` to an empty directory and run `python3 -IB /absolute/path/to/run.py`. `python3 -IB check.py ../rescal-match/results.json` verifies source/fit/panel provenance and exact raw/argument-only replay within 1e-7 bits. No fitted vectors, tokenizer, checkpoints or raw sessions distributed.
