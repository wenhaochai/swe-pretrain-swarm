# Matched native-extra training arm (source only)

Use the [trainer](../inkling2-unloop24-xsa-mhar-60m/recipe/train.py) from this branch. The control is `--strict_primary_split`; the treatment adds **only** `--native_extra`. Leave seed, primary holdout target, tokenizer, model, schedule, and optimizer budget unchanged. `--native_extra` without the strict split is an error. Neither the default nor the strict control discovers or reads extra sessions. No archive, scoring model, or GPU handoff changed.

**Admission.** The trainer broadcasts the actual frozen held keys, not the smaller eval panel or a manifest. Each rank independently profiles non-held primary TRAIN rows and bounded prefixes under `train/extra/*/sessions.jsonl.gz`. Explicit repo metadata must resolve unambiguously before a row can influence discovery or enter the pool. No prompt rewriting, tokenizer refit, or extra-specific loss. Candidates must round-trip as native bytes and pass the control role tagger. After checking the pool, ranks compare a SHA-256 digest of ordered provenance, IDs and categories; a disagreement, admission failure or empty pool stops training.

The [pool builder](../inkling2-unloop24-xsa-mhar-60m/recipe/native_extra.py) examines up to 16 sorted candidate sources. Each pass reads at most 12 MiB compressed and uncompressed per file (96 primary profile lines, 48 source profile lines, 96 emission lines). A 1 MiB JSON line limit and 512 KiB UTF-8 limit precede encoding; a 131,072-token session limit precedes tagging. Admission interleaves sources, deduplicates rendered-text digests, and caps work at 12 encodes / 4 MiB of encode input per source. The retained pool is at most 64 sessions, 2,097,152 tokens, 6 MiB of ID/category/provenance payload and 8 MiB of represented UTF-8. These are not process RSS caps.

**Replacement and accounting.** The primary packer still sets row count, document boundaries and eligible target positions. One lane in each complete group of eight global rows is a candidate; a partial group may select none. Only full opening/interior rows with a matching donor window are replaced. Warmup and evaluation remain primary-only. In `config.json` → `train_summary.native_extra`, `tokens` counts full donor **input** positions including warm context, while `synth_targets` and `copy_targets` count valid, shifted category 6 and 7 targets. `arg_targets` is their sum. Counts are added only after an optimizer step consumes that batch, summed across ranks, and exclude queued rows discarded at stop or handoff. Check `rows`, `candidates`, and `skipped`: a nonempty pool does not guarantee any realized exposure.

**Synthetic CPU evidence.** From `sr-51/inkling2-unloop24-xsa-mhar-60m`, on one allowed CPU:

```sh
cpu=$(awk '/Cpus_allowed_list/{split($2,a,/[-,]/);print a[1]}' /proc/self/status)
for test in check_primary_split.py check_native_pool.py; do
  nice -n 19 taskset -c "$cpu" env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false python -IB "$test" || exit 1
done
```

The seven trainer/split checks include a direct strict-control/treatment pair: byte-identical split audit and tokenizer, matching learning rates and target masks, and two optimizer steps of 8 × 128 tokens (2,048 positions) per arm. At the optimizer the treatment saw **2 extra rows, 256 extra tokens, 192 argument targets (50 synthesis, 142 copy)**; the reported counters matched. The held alias never entered the pool, and non-replaced rows matched the control. Five pool/mixer checks cover held-key filtering during discovery and emission, caps, multi-source fairness, digest sensitivity, ineligible rows, and simulated eight-rank cursor replay.

A separate two-rank CPU/Gloo treatment smoke on one low-priority core completed both optimizer steps with identical ordered pool digests across ranks and the same global 256 extra tokens / 192 argument targets. An earlier subprocess attempt hit its 75-second test timeout before producing results. Actual eight-rank execution, cross-rank digest disagreement/error paths, and multi-stage distributed handoff were not exercised.

**Limits.** Discovery is prefix-only and assumes immutable inputs and truthful repo metadata. It cannot identify mislabeled or copied content across repos. Source or session caps can omit useful data, including sessions long enough for production windows. All ranks repeat bounded discovery. Setup is charged to the trainer's whole-run wall budget; equal wall budgets need not yield equal steps. No mounted-corpus, scale, GPU/NCCL, throughput, or quality result is claimed.

**Credit.** Strict primary split: `sr-51/inkling2-extra-split-control@81e25eeb`. Native admission and window replacement: `sr-51/inkling2-extra-transfer-pilot@de79a43d` (mixer `fd3d7122`), adapting Tier 0 discovery from `sr-34/exp09-b60m-inkling2-groupb-datatools@ea66ba7a` with sr-67, sr-38 and sr-24 antecedents. The primary trainer retains the sr-52 unlooped Inkling trunk and its control tagger/optimizer; this is not the donor's full data engine.
