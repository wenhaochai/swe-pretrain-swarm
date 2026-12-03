# Does a single temperature explain the argument residual?

**No: scalar temperature recovered only 0.23% (4601) and 2.76% (4602) of the plain residual's held-out argument BPB improvement over raw.** Adding a refitted residual to temperature reduced argument BPB in all six repos for both seeds. It increased other BPT in all six as well. Temperature alone had the lowest pooled loss over *all* scored targets: it saved 42 and 128 bits versus raw, whereas temperature + refit residual cost 95 and 199 additional bits versus raw on this panel.

| Arm | 4601 arg BPB | 4601 other BPT | 4602 arg BPB | 4602 other BPT |
|---|---:|---:|---:|---:|
| Raw | 4.169028 | 4.976108 | 4.173464 | 5.105448 |
| Temperature | 4.168725 | 4.970697 | 4.170382 | 5.090712 |
| Residual | 4.037010 | 5.098935 | 4.061930 | 5.237739 |
| Temperature + refit residual | 4.035368 | 5.091694 | 4.057948 | 5.221019 |

Fit selected mild sharpening: `T=0.982394` for 4601 and `T=0.954446` for 4602. The combined arm improved both pooled metrics slightly over plain residual, but the main argument gain came from the token-specific correction, not from sharpening. Raw and plain residual exactly replayed the original bit totals and rates for both seeds, pooled and in each window stratum. Runtime was 63.5 seconds on CPU 34.

**Increment from refitting the residual after temperature** (combined minus temperature; negative is better):

| Held-out repo index | 4601 Δ arg BPB | 4601 Δ other BPT | 4602 Δ arg BPB | 4602 Δ other BPT |
|---|---:|---:|---:|---:|
| 4 | −0.15304 | +0.10309 | −0.12877 | +0.11843 |
| 2 | −0.11096 | +0.13122 | −0.07553 | +0.15547 |
| 9 | −0.11425 | +0.12074 | −0.09276 | +0.11390 |
| 0 | −0.13971 | +0.12129 | −0.14621 | +0.13776 |
| 6 | −0.14676 | +0.14853 | −0.12231 | +0.14678 |
| 11 | −0.13745 | +0.09882 | −0.11232 | +0.10737 |
| **Pooled** | **−0.13336** | **+0.12100** | **−0.11243** | **+0.13031** |

## Design

The comparison changes only the post-processing of two frozen `main_only` checkpoints, 4601 and 4602. All four arms apply the same transform at every position, including non-arguments. No check-time oracle or argument detector. Each seed has its own fit, completed before the check panel is scored.

| Arm | Logits sent to the 513-class softmax |
|---|---|
| Raw | Original logits `z` |
| Temperature | `βz` |
| Residual | `z + b(1)` |
| Temperature + refit residual | `βz + b(β)` |

`β = 1/T` minimizes summed cross-entropy on **only the 9,785 fit argument targets**. The derivative is the sum over positions of `E_softmax(βz)[z] − z[target]`; the second derivative is a sum of variances, so the objective is convex. The script fixes `[1/16, 8]` and 32 derivative bisections in advance (an endpoint is returned if optimal). It uses float64 for scalar fitting. The residual uses the reference's one-step correction `b_i(β) = 0.5 ln[(O_i + 1)/(E_i(β) + 1)]`: `O` counts the same fit targets and `E` sums predicted class probabilities at those positions. For the combined arm `E` is recomputed from the **scaled** logits, not reused from raw. Model logit scaling and bias application are float32; expected counts are accumulated after float64 softmax. No new model training, bias-strength sweep or other parameter selection.

The pinned `/workspace/residual-calibration46/experiment.py` reconstructs the original vocabulary and selection. Fit: 360 windows from 90 texts / 70 training repos. Check: 192 windows (96 with and 96 without newly scored argument targets) from six other training repos, one text per repo. Repo keys and text hashes are disjoint across splits. The script checks each split's ordered selection digest and all denominators against the published reference. Individual repo panels must concatenate to the exact joint check tensors. Repo pseudonyms here are the original held-out row indices. These repos are a known diagnostic panel, not a fresh dev/test set; the two seed readouts on them are paired, not independent replicates.

Argument BPB divides the bit loss of targets whose final byte is an argument byte by the **5,743 literal argument bytes** in the scored intervals (4,630 argument targets). Other BPT divides loss on the remaining lexical targets by their count (7,466). Rates pool bit totals rather than averaging per-repo or per-window rates. Results characterize the fixed stratified panel, not corpus prevalence. Lower is better for both rates.

## Reproduction

The experiment needs the pinned reference scripts/manifests in `/workspace/residual-calibration46`, `/workspace/argprior-diag46`, `/workspace/extra-fixedtoken46`, the original local small checkpoints, `/task/nanotb` helpers, and main train data. The inherited audit hook permits only `/data/train/sessions.jsonl.gz` under `/data`. Only definitions, not the original training entry points, are loaded. No GPU, external service, scheduler, dev data, forum or push. No texts, row-level logits, target IDs, fitted vectors or weights are written.

Verify the published aggregates without opening any corpus/model:

```sh
taskset -c 34 python -I -B /workspace/rescal-temp46/verify.py
```

To repeat the experiment in a fresh directory without overwriting its result:

```sh
dir=$(mktemp -d)
cp /workspace/rescal-temp46/{experiment,verify}.py "$dir/"
taskset -c 34 timeout -k 5s 330s python -I -B "$dir/experiment.py" &&
  taskset -c 34 python -I -B "$dir/verify.py"
```

`results.json` holds the fitted scalar and fit objective, pooled and per-stratum scores, and all four arms' unrounded scores and denominators for every repo. `verify.py` checks replay by exact numeric equality (not rounded rates), validates the fit optimum and reconstructs pooled bit counts from the six repos and from the two strata.
