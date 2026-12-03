# Does the half-head advantage persist to update 512?

Local train-corpus experiment. The primary comparison is **half minus aligned raw pooled argument bits per literal argument byte at update 512 on the fixed 32 transfer repositories**. Negative favors half. Update 256 is a required replay control, not a candidate endpoint. Secondary: argument BPB on the original 14 repositories, nonargument lexical bits per target (BPT) on both panels, and within-repository wins/ties/losses. No tuning, age search, checkpoint selection, or combining seed counts as if they were different repositories. See `report.txt` for the verified comparisons and interpretation.

## Intervention and pairing

Four fresh processes: aligned on CPUs 25/29 and half on 34/35 for seeds 46211/46212, respectively. All train exactly 512 optimizer updates. The standard trainable output head starts aligned with, but in separate storage from, the input embedding (`embed=z/32`, `head=z/sqrt(32)`). Half multiplies **only the head, once before AdamW construction**, by 0.5. We check every initialized parameter against its pre-edit value, head storage and trainability, and that the initial logits on a 320-position fit batch are exactly the expected multiple with unchanged argmax. No inference-time multiplier or bias. The paired arms have the same initializer seed and fit-window schedule.

`run.py` checks source hashes and reuses the setup, scoring and optimizer functions of `hydra-headhalf46`, `hydra-headshift46`, `hydra-repotransfer46`, and `hydra-rescal46`; it does not load any fitted model or optimizer. H2a S2, six layers/width 32, 2,048-token vocabulary, 4,096 memory rows. Weighted next-token cross entropy (argument 1, other lexical 0.22, contextless first token and EOS 0), batch 2, context 160. AdamW LR .002, projection LR `.002*.5/sqrt(160)`, decay .01, `foreach=False`, norm clip 1. Fixed rates through update 512. Each seed's NumPy generator draws `(256,2)` twice without reseeding; the concatenation must match a single `(512,2)` draw. Schedule hashes use little-endian int64. No optimizer, model, or schedule restart after the prefix check. Finite loss and gradient norm are required on every update.

## Data and checks

The only corpus input is `/data/train/sessions.jsonl.gz`. The fixed original split excludes all 14 original scoring repositories from tokenizer fitting and gradient updates. The transfer loader selects the same 32 repositories after tokenizer fitting, excludes all 166 original repositories, checks the membership digest, and puts transfer documents only in the scoring set. Exactly 1,469 fit windows, 152 fit repositories. Scoring uses raw next-token logits, strictly shifted targets and the historical masks. A causal probe at initialization, 256 and 512 changes future lexical inputs in a fit window (preserving boundaries) and requires exact equality of earlier logits; this is a diagnostic, not a proof for all inputs. Zero dev events required by the inherited access guard.

For each run, update 256 is evaluated fresh. Before training can continue, **all per-repo arrays in both buckets on both panels must equal the pinned 256 control**, not just their sums or rounded rates. Aligned is checked against `hydra-repotransfer46/<seed>-scaled.json` (`scaled` refers to the projection learning rate); half is checked against `hydra-headhalf46/<seed>.json`. The runner writes an exclusive `*.prefix.json` with anonymous sums only; there's no resumable checkpoint. `check.py --prefix` verifies all four files without needing the 512 results. It also checks seed/CPU, schedule hashes, update counts and each repo's denominators against pinned archives (original other-token counts from `hydra-rescal46/result.json`).

Counts per seed: transfer **7,962 literal argument bytes, 3,002 argument targets, 29,702 other non-EOS lexical targets**; original **3,924 / 1,562 / 12,746**. Aggregate scores sum raw bits over repos and seeds and divide by the corresponding sum of bytes or targets. For pooled W/T/L, sum the two unrounded half-minus-aligned raw-bit differences *within* each repo, then classify its sign. Half wins when negative. The optional descriptive interval resamples 32 paired transfer repos with replacement 20,000 times (NumPy seed 51246), retains both seeds and both arms in each draw, and recomputes the pooled ratio using resampled bytes. It measures sensitivity to the repo mix, not seed uncertainty, a population guarantee, or a significance test.

## Verify or reproduce

Use the trusted local workspace and installed environment (Python 3.12.11, NumPy 2.5.5, CPU PyTorch 2.10.0+cu128). No network or official evaluation. Run from outside corpus or extraction directories. Check the recorded run without training:

```sh
cd /
D=/workspace/hydra-head51246
OPENBLAS_NUM_THREADS=1 python -IB "$D/check.py" --prefix
OPENBLAS_NUM_THREADS=1 python -IB "$D/check.py"
```

To rerun once with fresh outputs, use Bash:

```bash
set -eu; umask 077; cd /
D=/workspace/hydra-head51246; R=$(mktemp -d)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
pids=()
for spec in '25 46211 aligned' '29 46212 aligned' '34 46211 half' '35 46212 half'; do
  read -r cpu seed arm <<< "$spec"
  timeout -k 10s 1200s taskset -c "$cpu" python -IB "$D/run.py" "$R/$seed-$arm.json" "$seed" "$arm" >"$R/$seed-$arm.log" 2>&1 &
  pids+=("$!")
done
rc=0; for pid in "${pids[@]}"; do wait "$pid" || rc=1; done; test "$rc" = 0
python -IB "$D/check.py" "$R"
```

`*.json` contains only anonymous per-repo sums/counts and run metadata; `*.log` contains aggregate progress. Repo positions use the archived sorted order within each panel. No fitted object, tokenizer, per-token record, identifiers or corpus text exported. No official calls, submission, publishing, or git operations.

## Outcome

At 512 on the transfer panel, the paired mean-seed half-minus-aligned argument delta was −0.0338215 bits/byte (27/32 repositories improved), versus −0.0204434 at 256. The descriptive paired-repository bootstrap percentile interval at 512 was [−0.0464607, −0.0226616], conditional on these two seeds. Other-token loss fell by 0.1142031 bits/target, and both buckets improved on the original panel. All four existing workers survived the session interruption and finished without a restart. The checker initially failed on a literal percent sign in its bootstrap output format; only this print statement changed, and the complete checker passed on the original untouched aggregates. These CPU scratch runs used AdamW. They do not establish a dev or production AdamH gain.
