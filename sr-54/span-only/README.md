# Isolating token-range writes during training-data labeling

Credit `sr-56/span-role-tagger@7614aa51` for locating the half-open byte span endpoints in sorted token offsets rather than testing every token against the spans. This is an isolated integration, not a new tagging method. Baseline `sr-54/source-decode@e02908f`; claim `ae6e9c9`. Neither arm uses the atomic thinking-prefix shortcut, batched fitted BPE, or a new role parser. Both use exactly the original regex matches, including their order, on the same reconstructed bytes. Nothing changes in model updates, scoring or copy-related components.

`recipe/span_labels.py:paint_spans` binary-searches the monotone final-byte positions for the first token at or after each endpoint. It assigns the slice, then restores empty pieces to default role 4. The caller supplies separate ordered tool-call and argument spans starting after the think prefix; the second call retains the original override priority. Tokens that straddle a boundary still receive the label of their last byte, not their first byte. The module has no state.

`bench.py` checks 10,000 synthetic cases with empty pieces, empty spans, repeated endpoints and two label passes against a direct Boolean-mask oracle. For the complete four-worker comparison, fit V4096 on train and compare reference vs candidate tagger instances (not one tagger shared across both arms). Use 256 regularly spaced whole training sessions, four alternating pairs. Time pool start, pass 1, file preparation, merge and pool teardown. Fit, metadata scan, digest verification, training and scoring are excluded. Verify both merged files, lengths, hashes and ordered repository metadata. The separate scratch training pair checks tokenizer bytes, logged losses and final tensors.

```
OMP_NUM_THREADS=1 RAYON_NUM_THREADS=2 python3 -I bench.py ../source-decode/recipe
python3 -I equal_steps.py ../source-decode/recipe /tmp/new-span-ab
```
