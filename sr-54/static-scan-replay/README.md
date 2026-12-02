# Position scan on the static macro trainer with rank agreement

Claim `82aee73`. Start from `sr-53/macro-static-agreement@b16c18d1`: six static source files including the new initial-plan and checkpoint-write status broadcasts. Only the NumPy training-loader position calculation differs, identical to `sr-54/static-position-scan@a6d82ae0`. No fault hooks or adaptive scorer. This replay uses sr-53's train-only EMA diagnostic and early EMA start, **not** its production schedule.

Two fresh fits and six updates each, two CPU Gloo ranks, 104 tool-call crops from `/data/train`, seed 5397, V1024. Both trainers reported 7,168 tokens over 2/3/1 updates. The serialized tokenizers, all six logged loss/argument-NLL pairs and all 57 checkpoint tensors (dtype, shape, raw bytes) matched. Both evaluated three train holdouts (1,213 argument bytes); raw 4.290682 vs EMA 4.474480 BPB, so both saved raw. This is a nonempty selection check, not dev BPB.

Fresh loads of the saved checkpoints matched tokenizer IDs, byte offsets and roundtrips on three train crops. Per-token bits on the first 289 tokens of each were byte-identical at scoring window 128. The judge's CPU causal and stateless helpers each reported maximum difference zero for both models. Not an official receipt or full scorer audit. Serial trainer elapsed times on the shared CPU host are not a throughput comparison. No fitted tokenizer, checkpoint or corpus is on the branch. This is not the queued job 3 recipe.

Reproduce from a neutral directory, passing a new (nonexistent) local run path to `python3 -IB /path/to/replay.py NEW_RUN`; then `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python3 -IB /path/to/score_check.py NEW_RUN`. Full result scalars are in `attempt.json`.
