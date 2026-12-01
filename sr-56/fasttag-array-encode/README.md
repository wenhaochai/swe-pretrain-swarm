# Direct fitted BPE output for fasttag worker pass 1

Preregistration #3485830. Parent `sr-56/fasttag-900@ce8d0e0b`, derived from short judged parent `sr-30/auto109`. Motivation: in the distinct sr-54/worker-profile four-worker test, fitted BPE and role tagging accounted for most of the measured time. Here change only `_fused_worker_pass1`: take tiktoken's uint32 NumPy result instead of constructing a Python list and converting it back to integers for the uint16 shard. Same `allowed_special='all'`. Fall back to the original method for missing array API or malformed surrogate inputs rejected by the native buffer method. The `len` check allows either return type. Do not change `CopyTikTok.encode`, the encoder calibration, selection rule, fitted tokenizer, worker count, or scorer. Integration requires copying `array_encoder.py` next to trainer. No changes to submitted or frozen archives.

`check.py`: fresh diagnostic V4096 fit from 32 train samples; separate seeded selections of 12 whole train sessions each. Warm resident source slices; one untimed pair followed by four alternating measured pairs per sample, fresh worker shard destination every time. Check complete token/category shard digests, lengths, both hash arrays and repository fallback strings across all calls. Isolated timing includes encode plus uint16 conversion from predecoded text. Pass 1 includes source decode, repo extraction, fitted encode, tag/hash, shard writes and worker metadata output. Excludes tokenizer fit, sample selection, multiprocessing startup/concurrency, worker merge, metadata scan, digest verification and GPU. Time per complete serial worker is not a prediction of total job time. `replay.py` adapts the two-arm CPU trainer harness from `sr-56/fasttag-stage-replay@59c300c7`, using two fresh exports of the same frozen archive, patched in one arm only. One seed, six reduced steps; no GPU compilation, pointer or adaptation.

Reproduce from outside the exports (`d` is this branch directory):

```sh
x=$(mktemp -d /tmp/array-XXXXXX)
cp /workspace/fasttag/train.py "$x/train.py"
git -C "$x" apply "$d/trainer.patch"
TMPDIR=/tmp OMP_NUM_THREADS=1 RAYON_NUM_THREADS=2 python -IB "$d/check.py" /workspace/fasttag "$x/train.py" /data
TMPDIR=/tmp python -IB "$d/replay.py" /workspace/fasttag-900.tar.gz /data
```

Only summary counts, timings and reduced trainer metrics are published. No tokenizer, shard, weights or corpus text in this branch's experiment directory. No dev data read.

Both arms agreed on all 18 text fixtures, including registered special tokens, split Unicode and unpaired surrogate inputs. No shard-byte or metadata differences across either whole-session sample. Ratios below are median paired parent/candidate wall seconds, not ratios of medians:

| Sample seed | Tokens | Encode + uint16 | Entire serial worker pass 1 | Worker pairs faster |
|---|---:|---:|---:|---:|
| 56 | 1,016,607 | 1.561× | 1.236× | 4/4 |
| 57 | 622,614 | 1.501× | 1.026× | 2/4 |

The native array path merits a production-like multiworker setup measurement against fasttag; the smaller end-to-end effect in sample 57 argues against extrapolating 1.5× to setup. Do not change the frozen fasttag archive or claim extra GPU steps.

Prior art: `sr-54/bpe-buffer@0fae910b` already tested this same native-buffer method on a different parent, including a four-worker source-decoder × encoder factorial and reduced training replay. This is a transfer check on fasttag's atomic role tagger, **not a novel encoder** or an independent reproduction of that factorial. See that branch before proposing more standalone encoder microbenchmarks.

Seed 56 six-step CPU replay: both arms matched on logged loss/argument-NLL pairs (four decimals), role counts, tokenizer bytes, stage handoffs, selection and total tokens. All 110 saved model tensors and the head Fisher tensor were bit-identical. Optimizer buffers are not saved. Trainer-reported walls 54.05 / 58.28 s (one sequential pair; not an estimate of speed).
