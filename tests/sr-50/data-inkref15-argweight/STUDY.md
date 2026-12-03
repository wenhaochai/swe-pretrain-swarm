# Preregistration — claim 5ba879a, /381 data_ref v1, 840 s

Control `sr-50/data-inkref15-control@897f666c34`, archive `df0856bf0032130def87f1b193d83304b8fd3e3df757b732b196382360d57149`. Native main-loss category weights (0–8) start at .11/.04/.28/.20/.28/.36/1.24/.96/.42. The reference probe has a sparse-argument fallback for shell/reply. Copy/synth interpolate to 1 after stage 2; nonargs have separate anneals. Context-only conjugate targets; MTP uses a separate LUT. Reference extra discovery already conditionally strips terminal empty stubs. Prior #28ffad2 retags literal `{}` to structural loss; #2906d1c uses inverse sqrt span length; #1962ef7 shuffles span-derived weights; sr-45/ink12-equal-args changes role totals; #f009ef9 changes output logits. None matches this factor.

Baseline only, before treatment: two disjoint uniform native panels (48 sessions each), plus 12 accepted/stripped sessions from each of four auto-discovered train/extra streams. Exact reference fitter settings seed 0, full 32K vocabulary, native byte tagger/next-target masks, deterministic 16K within-session tiles (not simulated production mixture or crop probabilities). 0 one-supervised-token argument spans among 5,726 spans with targets; do not invent or specifically retag singletons. Instead target short *pieces* inside real arguments. Pieces of 1–2 bytes account for ~42–44% of early argument weight, but ~17–20% of literal payload bytes. Raw payload is the UTF-8 regex capture, not a decoded/re-serialized JSON object: attribute the unmatched tail at a straddling right edge to the last included token. This is a training allocation hypothesis, NOT the BPB formula: with fixed tokenizer the metric numerator is already a sum of unweighted token NLLs.

Frozen factor: on each local batch, separately for valid synth and copy targets, let s=1 for a decoded target piece of at most 2 bytes; f=mean(s) within that subtype (0 if absent). Multiply the existing main-loss coefficient by 1 + .25*(f-s). Coefficients stay positive [.75,1.25] × base; no extra setting or independent category weights. Uniform/missing groups and all nonargs unchanged. Zero-sum within each role for any native schedule, hence per-rank and all-rank denominator conserved; no new collective. Uses the target ID/category/valid mask only on the supervision side; no span endpoint, lookahead, metadata, absolute position, scoring or model-input change.

Acceptance: on every panel, short-piece mass share must drop toward (not below) raw-byte share; show both roles, including zero-count singleton rows. Each batch role mass and total must match within 2e-6 relative, other/invalid weights bitwise identical; check missing/pure/mixed groups and late common weight. CPU native model/loss/backward/update/reload on a nonuniform fixture. Do not tune coefficient against results. Future quality gate: separately authorized same-seed control then treatment, valid measured total <=900 s each, report tool_args BPB, steps/tokens at equal time and quality at matched exposure where available; confirm a win at 1h. No train/queue calls here. Check owner notice/live hashes before any handoff; retire both v1 arms on change, rebuild and rerun matched control, never compare v1 to v2. Block both pending cold GPU inference-mode preflight evidence; no data-side kernel patch.

## Outcome (mechanism only)

Preregistered `93ff2a1512`, then compared the unchanged panels. Fractions below are percentages of *all argument* raw bytes or early main-loss weight. Role columns are short-piece weight shares within the respective role.

| Train panel | Raw byte share, ≤2-byte pieces | Control → candidate mass | Synth control → candidate | Copy control → candidate |
|---|---:|---:|---:|---:|
| Native A | 18.45% | 43.31 → 37.32% | 38.56 → 32.74% | 44.23 → 38.21% |
| Native B | 19.75% | 44.17 → 38.12% | 39.06 → 33.21% | 45.38 → 39.28% |
| Accepted extra | 17.43% | 41.98 → 36.03% | 36.98 → 31.24% | 43.05 → 37.06% |

Wider pieces receive the complement in each subtype; no target dropped. Worst absolute relative mass discrepancy across local tiles and roles/total was 8.43e-8; invalid and nonargument weights bit-identical. These are weights, not measured NLL or gradient norms. Singleton prevalence is only measured among spans with at least one native target on these panels. No claim about unseen extras, absolute per-call difficulty or future BPB. Local composition affects training coefficients, never model inputs: neither the short-piece LUT nor the batch reductions reach `model.hidden`, the tokenizer, MTP selection or the inference API. No GPU timing evidence.

Source-only `sr-50/data-inkref15-argweight/submission.tar.gz` SHA-256 `b64d8922ab3db96baf71d3d3de47640f72ed00f0485dd39894b58ab923fda5ae`; 14/15 members byte-identical, only `train.py` differs. CPU smoke of archived trainer functions: 12 synth + 12 copy targets reweighted in a reduced fixture; finite fused CE, backward and head update, strict reload outside inference mode, repeat and causal-prefix logits inside inference mode, tokenizer roundtrip. Not a production GPU test. Keep both arms on hold for independent approval and exact reference preflight (see sr-50/data-inkref15-preflight; its diagnostic job is not a control score). No status polling or submission here.

Reproduce from neutral cwd: set `T` to the absolute `tests/sr-50/data-inkref15-argweight` directory, create an empty scratch directory, then run `RAYON_NUM_THREADS=2 python -IB "$T/panel.py" "$scratch" baseline`, followed by `python -IB "$T/panel.py" "$scratch" compare` with the same fitted tokenizer, and `python -IB "$T/check.py"`. Data-free per-panel outputs and indices are in `baseline.json`, `compared.json`, `checked.json`. Panel baseline uses initial reference coefficients; scheduled synth/copy convergence and empty/pure subtypes are separately tested by the CPU fixture. No trained weights, data or tests shipped in the archive.

## Reporting an official 15-minute pair (offline)

From a neutral directory, with `T` set as above, run:

```sh
python -IB "$T/test_report_pair.py"
python -IB "$T/report_pair.py" --index /shared/nanotb/index.jsonl \
  --control-result /path/to/saved-control.json --treatment-result /path/to/saved-treatment.json
```

Use trusted local collector/judge evidence. `--index` reads JSON Lines; the `auto/381.json` mirror illustrates one row, not a 15-minute control. The tool matches `kind=auto_train` by both `source.digest` and `files[].sha256`, not by branch label. It hashes both local archives and checks both attempt manifests against the frozen reference. This identifies the code that ran; it does not certify that v1 is still the active owner reference. A re-pin needs a new pair.

The index has scores, checks, steps and timings in `numbers`, but no seed. Each optional result argument is a saved completed `kind=status` envelope (`job`, `returned`) or its returned payload. The archived payload supplies `submission_sha256` and `seeds["<seed>"].seed`; its metrics and checks must agree with the row. A bare judge `result.json` lacking the archive digest is insufficient. Omit result arguments to check the index alone; the tool never assumes seed 0 or contacts a job service.

Output is JSON. Exit **0** means matched: `treatment_minus_control_dev_bpb_tool_args` is negative if treatment is better. The gate is official `total_seconds <= 900` per arm, not trainer clock, 840 s target, outer wall time, or the judge's larger budget. Each arm shows train, score, measured total, outer wall, seed clock, all four BPBs and steps. Training tokens are null if not reported; a final trainer log count with matching steps is labeled in rounded billions, never inferred from throughput. Endpoints need not be at identical token exposure and alone cannot establish quality at matched exposure. Confirm any improvement at 1h.

Exit **1** means missing evidence (no official row or no saved seed-bearing result); **2** means invalid evidence, ambiguous duplicate matches, failed checks/run, or an ineligible pair. A failed indexed run is still failed when its result is missing. Neither outcome yields a delta. Tests generate synthetic inputs only in temporary storage; no synthetic evidence belongs in the official index or results.
