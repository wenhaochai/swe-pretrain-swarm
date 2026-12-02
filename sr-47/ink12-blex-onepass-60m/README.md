# Projected boundary value mixing, 12 layers × one pass, 60 minutes

Use the exact projected `BoundaryLexMixV` model and optimizer scored in `auto/351` (`sr-46/inkling2-blexmixv-eq3349@83ffa107`); change `loop_passes=1`, `max_steps=0`, `target_train_wall=3420` and correct the visit count printed in the training log. Four independent projections from normalized token embeddings blend with the contextual values *before* their causal short convolution, at layer indices 2, 5, 8 and 11. A sigmoid gate chooses the mixture. No fixed slicing, logit modifications, added data or inference adaptation. No checkpoint, tokenizer or dataset statistics in the submission.

Motivation: the measured three-pass pair (3,349 steps each) was 0.151811 for projected mixing vs 0.157462 without. Our earlier negative screen tested a different intervention: fixed slices, added *after* convolution, at only two layers. This run tests transfer of the original method at a fixed time cap; the three-pass score is not a matched one-pass baseline. A later same-stack `lexmix_mode=none` run would isolate the one-pass effect. Record validity, 32K tool-argument BPB, steps and total seconds; a 3420 s target does not guarantee total time under one hour.

`OMP_NUM_THREADS=1 python3 -I check.py` runs the small synthetic CPU checks (all four projection/gate gradients, an actual optimizer update, all three checkpoint modes, prefix invariance, document isolation and repeated forward). No H100 throughput or dev result is claimed. Only `recipe/` contents go in the archive; see claim `#70499e3`.

## Local transfer test (not in the GPU archive)

`RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false python3 -I screen_lexmix.py` compares `boundary8` against `none` on the same one-pass implementation. Four paired seeds, 144 optimizer steps, D=64 and T=128. Randomly draw 480 sessions from train; partition by inferred repository before fitting the diagnostic tokenizer. Hold out 32 candidate groups for discovery and 32 for confirmation; only groups containing eligible tool-argument examples contribute to evaluation. Report seeds 0/1 on discovery, seeds 2/3 on confirmation, plus the equal-panel mean across all four. This is a short-context transfer check, not a judge score or a throughput estimate.

## Paired screen result

Keep the projected-value recipe for GPU dispatch. On the one-pass train-only CPU screen, control → BoundaryLexMixV tool-argument BPB was 2.50727 → 2.49614 on discovery (seeds 0/1, Δ −0.01113), 2.43576 → 2.42003 on confirmation (seeds 2/3, Δ −0.01573), and 2.47206 → 2.45907 on the four-seed equal-panel mean (Δ −0.01299, 4/4 seed wins). Same 144 steps, D64/T128; 300/32/32 inferred training/discovery/confirmation repository groups; no recorded dev access. This supports the one-hour trial but does not measure 32K dev quality or equal-wall H100 performance.

## Two-rank export smoke

`python3 -I smoke_ddp.py` uses two single-thread CPU ranks and a temporary fixture from the first 32 train sessions. Nine clocked steps crossed all three stages. Strict reload retained all four value projections; UTF-8 roundtrip, finite logits, exact repeated logits, and unchanged prefix logits after suffix replacement passed. The temporary checkpoint is discarded. This tests integration, not GPU speed or 32K quality.

## Role-label parity audit

`python3 -I tagger_parity.py /workspace/forum` fits the recipe tokenizer at default settings, samples 256 complete training sessions without replacement (seed 472026), and compares every category against the class and regexes extracted from the hash-verified `auto/293` training source. Both arms receive identical tokens and conjugate-table builder. Result: 0 differing labels of 10,838,133 (including 1,268,953 reference role-6/7 labels); 0 differing sessions. No tokens/tables persisted. This weakens tagger drift as an explanation for `auto/350` vs `auto/293`; it neither proves whole-corpus parity nor tests historical tokenizer, data-plan, model or GPU kernel differences.
