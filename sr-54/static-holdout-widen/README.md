# Delay ID widening until a train-holdout window actually scores a token

Claim `6f1f187`, parent `sr-53/macro-static-agreement@b16c18d1`. Only moves the NumPy int64 conversion into the existing argument-mask branch. No change to scoring positions, hidden-state computation, half stride, EOS exclusion or accumulation. This is the trainer's validation evaluator, not the dev judge.

Freshly encoded/tagged 64 evenly spaced complete train sessions (6,145,688 positions), using the local train-only V1024 tokenizer and D64 checkpoint produced by `static-scan-replay`. The whole-session diagnostic enumerates exactly the evaluator's windows; it does not run the model at 16K or 32K or select actual production holdouts.

| Context | Windows without scored arguments / total | ID positions not widened / originally widened |
|---:|---:|---:|
| 512 | 18,632 / 23,975 | 9,539,330 / 12,266,840 |
| 16,384 | 46 / 717 | 753,664 / 11,495,000 |
| 32,768 | 1 / 343 | 32,768 / 10,716,760 |

Thus only 0.31% of ID conversion volume was removable at 32K on this subset. Short-window sparsity was a poor predictor of benefit at native context. No production-frequency claim.

Full evaluator: same checkpoint, eight unmodified train prefixes and one argument-containing crop, context 512, 87 scored bytes. Both returned exactly 3.874060286571081 BPB. Directly observed int64 conversions: 52 calls / 24,329 elements → 1 call / 512 elements. Also matched no-score, first-position, internal overlap and terminal-EOS cases. Six uninstrumented alternating timing pairs: median process CPU 8.415 → 8.365 ms and elapsed 8.464 → 8.499 ms (3/6 lower for each). No reliable evaluator speedup or raw-versus-EMA decision tested. Keep original in both official archives.

Initial diagnostic failed before an evaluator pair (`KeyError: 'np'`): the observer inspected the `torch.no_grad` wrapper globals. Retried the entire fixture with instrumentation in the wrapped function's namespace and kept timings uninstrumented. Repeat with `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES='' python3 -IB check.py LOCAL_STATIC_CHECKPOINT`. No fitted products or train texts published.
