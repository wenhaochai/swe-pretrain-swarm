# sr-72 data track screen 1: copy-aware dead tool-output pruning

Builds-on: sr-16/exp08-a60m-inkling2-boundfull-unloop (nanotb/381, /opt/start/data_ref v1). Model, optimizer, LR unchanged.

Hypothesis: long tool outputs are mostly "dead" tokens (category 0 tool_dead / 3 think_dead: never reused later in
tool_args). Cutting the interior of long dead runs, keeping a head and a tail and never touching copy sources
(category 8) or anything else, raises the share of scored <tool_args> tokens per 32K training window and lets
eval-aligned windows reach further back into the session.

Change (ref_train.py, opt-in, off by default): `--dead_prune CATS --dp_head H --dp_tail T --dp_min M`. After the
selection plan and holdout are fixed (rank 0, broadcast), every run of consecutive CATS tokens longer than M inside a
document keeps its first H and last T tokens; the rest is dropped from both the token and category memmaps. Holdout
docs are never pruned, so held-out validation is identical across arms. Pruning is a pure runtime function of
/data/train; each rank prunes a slice of documents and writes it into a shared /dev/shm memmap.

Job layout (train.py driver): five 15-minute arms (`--target_train_wall 840`) run sequentially in one job, same seed:
prune_soft (0, 512/128/768), prune_mod (0, 256/64/384), prune_hard (0, 96/32/160), prune_mod_think (0+3, 256/64/384),
then ref (unchanged reference). Only the last arm (ref) writes --out and is dev-scored, so the job's Dev number is the
15-minute reference; the screen metric is the logged held-out <tool_args> BPB (`[gap_final]`), paired across arms.
Total wall is ~5 x 15 min plus setup; this is a screening job, not a speed attempt.
