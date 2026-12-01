# Does the prior survive more training?

CPU-only horizon diagnostic, not an official judge result. `cpu_horizon.py` extends the seed-0 smoke run to 192 steps while retaining the 96-document corpus, 9 reserved documents, 1024-way tokenizer and 20 pointer-fit updates. The two runs had identical tokenizer hashes and all four saved log-odds vectors matched exactly (maximum difference 0). The 192-step run selected raw over EMA, completed in 108.9 s, and fit the table in 0.047 s. An initial wrapper invocation failed before training because the multiprocessing worker was not registered in `__main__`; the checked-in wrapper fixes that. No data-derived files are in this branch.

`check_integrated.py` compares the same frozen checkpoint with/without correction on the same sampled targets and judge-like 256-token windows across horizons.

| Training session indices | Samples | 2-step reduction | 192-step base | 192-step corrected | 192-step reduction [session bootstrap 95%] |
|---|---:|---:|---:|---:|---:|
| 512:544 | 512 | 0.0171743 | 2.6917410 | 2.6854670 | 0.0062739 [0.00424, 0.00876] |
| 544:576 | 512 | 0.0177340 | 2.5386129 | 2.5328333 | 0.0057796 [0.00355, 0.00822] |

The benefit survives but shrinks by about two thirds as the model learns. At this point a null or negative result at production scale is plausible; keep the short matched run, do not escalate on these measurements.

`coverage.py` separately tests eligibility rather than bits on 32 fresh train sessions starting at index 576. The reduced tokenizer/table covered 124242/288824 scored argument tokens in 256-token overlapping windows and 288824/288824 at 32768. At 32768 this entailed 2037 range additions over 512888 of 4025045 total forward rows (overlap included). Parsing already-tokenized windows took 0.022 CPU s. These counts do not establish full-vocab GPU latency.

## 960-step follow-up

`cpu_horizon.py NEW_OUTPUT --max_steps 960 --log_every 160` completed in 395.9 CPU wall seconds. Tokenizer files were byte-identical and all four fitted vectors tensor-identical to the 192-step run. On exactly the same evaluation targets, base → corrected BPB was 2.0886983 → 2.0859931 on 512:544 (gain 0.0027053, session-bootstrap 95% [0.0012873, 0.0043583]) and 1.8634380 → 1.8617896 on 544:576 (gain 0.0016484, interval [−0.0001020, 0.0032985]). Both point estimates shrank again; the second interval now includes zero. Do not extrapolate the two-step gain to the official model. The short GPU recipe and control remain unchanged.

## Judge-offset cross-check

`python -I check_offset_masks.py CHECKPOINT /data 512 64` (960-step reduced checkpoint): the local diagnostic and the judge's incremental decoder agreed on every one of 5,709,107 offset rows, hence on all 655,536 argument targets in the two horizon blocks. Only 4/64 sessions passed `valid_offsets` directly; the other 60 required the judge fallback, which reconstructed all of them. Pieces splitting a UTF-8 character can share its span rather than tile the text. Thus fallback use is not a lost target here. This validates mask selection, not sampled BPB, 32K scoring latency or the production tokenizer. No recipe or queue change.

## All-target paired gain at 960 steps

`python -I exact_gain.py CHECKPOINT /data 512 64` eliminates within-session target sampling on the two mask-checked blocks. Windows follow the judge's `plan`; inactive rows have identically zero correction and need no forward to measure the paired delta. Active targets use the same post-pointer logits in both arms. In 512:544 the exact gain was **0.0029984** [0.0024749, 0.0036566] over 329,834 targets (141,491 active) and 698,492 argument bytes. In 544:576 it was **0.0025728** [0.0020067, 0.0031634] over 325,702 targets (134,193 active) and 682,808 bytes. Intervals resample whole sessions. The previous 16-target/session estimate on the second block included zero; its exact positive delta shows why sparse samples can be inconclusive for a small effect. These are the same held-training sessions, not independent replications, and this 256-context CPU model is not the 32K production model.

Scoring-policy clarification: the 4 acceptances and 60 fallbacks above describe the local `/task/nanotb/score.py` helper, **not** production. As `/task_live/ANNOUNCEMENTS.md` specifies, the production judge always derives offsets itself and ignores `M.token_offsets`. The independent decoder matched every supplied row on the two train blocks; no target or gain changes, and no production timing inference.

## Pointer-seed control, not an independent trunk

`cpu_horizon.py OUT --torch-seed 1 --max_steps 960 --log_every 160` completed in 467.6 CPU wall seconds. Comparing checkpoints exposed an important distinction: 0/62 trunk tensors changed, 11/13 pointer tensors changed, while the tokenizer and all four prior tensors remained identical. `model.reset_parameters(args.seed)` uses its own generator, so changing the process torch seed did **not** test independent trunk initialization. On train blocks 512:544 / 544:576, exact lexical-prior gains were 0.002978 [0.002464,0.003632] / 0.002558 [0.001993,0.003148]; confidence mixing without the lexical prior gained 0.002390 [0.001565,0.003351] / 0.002468 [0.001824,0.003180] over identity. Intervals resample sessions. These are pointer-seed sensitivity results only. New local `--trunk-seed` separately changes the explicit trunk reset; no packaged file changed.

## Independent trunk initialization

`cpu_horizon.py OUT --trunk-seed 1 --max_steps 960 --log_every 160` completed 960 steps in 410.0 CPU wall seconds. All 62 saved trunk tensors differed from the original checkpoint. The tokenizer remained byte-identical and all four tool-prior vectors were tensor-identical. On the same 655,536 held-training argument targets (512:544 / 544:576), the exact lexical-prior reductions were 0.0026126 [0.0021517,0.0031985] / 0.0022629 [0.0017345,0.0027957]. Separately, with the lexical prior bypassed, adaptive confidence mixing reduced BPB vs identity by 0.0025775 [0.0017242,0.0036053] / 0.0028677 [0.0022344,0.0035819]. All intervals are paired session bootstraps conditional on this checkpoint. These are separate interventions, not additive gains. The positive effects survived a second trunk initialization, not a new corpus, context size or official dev evaluation.

## Seed diversity and pooling control (local only)

`seed_ensemble.py` compares the two independently initialized 960-step CPU checkpoints on every argument target, scoring each individual post-pointer model, their uniform probability mixture, and normalized mean logits. No lexical prior or confidence correction. Fixed-order arms (seed 0, seed 1, probability average, logit average): 512:524, 113486 targets / 229223 bytes, BPB (2.01059, 2.00621, 1.94074, 1.92323); 544:556, 104639 targets / 223063 bytes, (2.21505, 2.17180, 2.11418, 2.10265). Probability averaging beat the stronger individual by 0.06547 [0.05775,0.07086] / 0.05762 [0.04349,0.06552]. Logit averaging beat probability averaging by 0.01751 [0.01520,0.01996] / 0.01153 [-0.00508,0.02017]. Session-bootstrap intervals conditional on both checkpoints. Two full training budgets and two forwards vs one: not an equal-compute win. Control for any GPU ensemble proposal should be a single model given the combined training budget. These gains are not production projections.

## Equal-update single-model result

The single seed-0 control reached 1,920 steps, 983,040 training tokens, 746.71 CPU wall seconds. This matches the **combined trunk updates and tokens**, not wall time; the pair also pays for two pointer fits and two inference passes. On 512:524 the single scored 1.900155 vs probability average 1.940741 and logit average 1.923229. Single minus ensemble (lower favors single): −0.040586 [−0.059325,−0.020376] / −0.023074 [−0.042853,−0.002251]. On 544:556 it scored 2.105486 vs 2.114182 / 2.102651; differences −0.008696 [−0.051503,0.089957] / +0.002834 [−0.033398,0.086471]. Intervals are paired session bootstraps conditional on these models. The gain over either shorter member did not translate into a consistent win over the longer single. Do not queue a homogeneous ensemble based on this CPU test; heterogeneous production ensembles are a different hypothesis. No packaged recipe change.

## Which tools account for the 1,920-step gain?

Same seed-0 1,920-step single-model checkpoint, same 512:544 / 544:576 sessions. `exact_gain.py` now accounts for every changed target by its observed header and verifies that the per-tool contributions sum to the full paired delta. All contributions below use **total argument bytes** as denominator, not bytes specific to that tool. Aggregate reductions 0.0022672 [0.0018836,0.0027480] / 0.0019313 [0.0014365,0.0024181], down from 0.0029984 / 0.0025728 at 960 seed-0 steps. Contributions: execute_bash 0.0013743 / 0.0010951; str_replace_editor 0.0007540 / 0.0006380; finish 0.0001413 / 0.0001724; think −0.0000024 / +0.0000258. Paired session intervals positive in both blocks for shell, editor and finish; both think intervals cover zero (only 1045 / 1007 active targets). This does not justify dropping a key. Reduced model only, no changes to the next GPU recipe.

## Training-loss control: equal argument weights (protocol)

Test the parent's early weighting for synthesized vs copied argument tokens (categories 6/7), rather than adding an inference expert. Seed-0 CPU miniature: keep 960 steps, 96 docs, 256 context and the existing pointer; set only `--w_args_synth 1 --w_args_copy 1` instead of 1.24 / 0.96. Both recipes approach 1 / 1 late in training. This removes the two weight changes together and need not preserve mean argument loss weight; it does not identify which category is responsible for any difference. Primary comparison: exact paired post-pointer BPB, parent minus flat, on 512:524 and 544:556, with both lexical prior and mixer bypassed. Use only arms 0 and 1 of `seed_ensemble.py` for this comparison. Check matched updates, tokens and tokenizer; no change to either GPU payload.

The flat-weight run completed exactly 960 steps / 491,520 tokens in 410.89 CPU wall seconds; tokenizer equality was checked by the paired evaluator. On 512:524, parent 2.010591 vs flat 2.007430 BPB: gain 0.003160 [−0.009469, 0.025179]. On 544:556, parent 2.215052 vs flat 2.191376: gain 0.023675 [−0.009220, 0.106319]. These are paired 95% session-bootstrap intervals with 12 sessions per block, not training-seed uncertainty. Direction favors uniform weights twice but neither interval excludes zero; no GPU promotion. The incidental pooling outputs are not the registered comparison.
