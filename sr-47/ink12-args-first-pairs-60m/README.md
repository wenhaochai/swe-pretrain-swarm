# Argument-rich crop first, 12-layer one-pass Inkling

Parent: `sr-69/exp08-inkling-noloop-60m@89eb75f5`. Claim: `#b3319f7`.
Only `recipe/train.py` differs from the parent recipe. No changes to logits, losses, tokenizer, role tags, optimizer or scoring. Target training wall: 3420 s; judge objective: 32K `dev_bpb_tool_args`, total time includes scoring. The archive contains `recipe/` contents at root. To reproduce the sources, pack only that directory with `/task/helpers/pack.py`.

For each long session and fixed window length, take the two crops the original schedule would visit on epochs 2k and 2k+1. Count existing training role tags 6 and 7 in each predictable suffix, excluding context warmup and the first position. Visit the higher-count crop first; leave ties unchanged. The unordered pair is preserved *for the same session at the same window length*; PPS inclusion, stage changes and stopping mid-pair mean the realized token mix can differ. This front-loads relevant targets without permanently selecting the richest crop. Extra scanning time counts against the training budget. No data-derived artifacts are shipped.

`python3 -I check_pairs.py --train-panel` checks ordering, document boundaries, cost parity, pair preservation and ties (by the parent ordering rule), then measures eligible tag counts on an evenly spaced 128-session sample of `/data/train` with a diagnostic tokenizer fit. At 16K, 54 sessions changed crop and first-epoch count rose 221565 → 268475; at 32K, 33 changed and count rose 390071 → 430590. This is exposure, not a loss measurement; it does not establish GPU throughput or dev improvement. Compare the judged result to the stated 12L parent, not to the distinct 18L Job 10.

## Dispatch decision

Train-only CPU decision: do not queue args-first. At 144 equal steps, 12-layer D=64/T=128, tool-argument BPB rose from 2.65407 to 2.70034 on discovery seeds 0/1 and from 2.79488 to 2.83804 on confirmation seeds 2/3. Mean across both panels and all four seeds: 2.72157 to 2.76419 (2/4 seed wins). Increased first-epoch tag exposure did not translate into better BPB in this screen. No GPU result or 32K quality claim.
