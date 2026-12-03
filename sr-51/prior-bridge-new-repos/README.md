# Does the training prior transfer to new held-TRAIN repositories?

Builds-on: sr-51/train-prior-bridge@4da5cb82b. Original two-seed mean −0.021848 argument BPB on a reused TRAIN panel. Keep the trained-model comparison fixed: same original-order 384 windows, seeds 2/3, fit tokenizer, prior formula, scorer, and target sampling protocol. Refit four models from scratch, since the discovery runs did not save weights. Compare control to bridge on each seed. Verify hashes of all training arrays against discovery.

Freeze the next 48 globally singleton TRAIN repos under the donor's existing keyed digest order, excluding *all* donor fit, legacy, earlier U and discovery repositories by key. Freeze without looking at text, loss or arg counts; keep zero-arg repos without replacements. Evaluate each new panel session with up to 32 uniformly sampled argument targets, T128. This estimates transfer across repos, not new optimization seeds. Require lower pooled byte-weighted argument BPB at both seeds. Report per-seed BPB, deltas, wins and descriptive paired 95% repo-bootstrap interval. No retuning. Passing warrants a role-weighted trainer parity check, not an official leaderboard claim. No panel metadata or fitted artifacts are part of the official recipe.

Run `python -IB panel_test.py prepare NEW_OUT ORIGINAL_384_ROOT`; after `verified`, run `arm OUT SEED control|bridge` for each pair; then `report OUT`.

## Independent panel result

| Seed | Control BPB | Separate priors BPB | Difference | Repositories improved |
|---|---:|---:|---:|---:|
| 2 | 3.496171 | 3.465122 | −0.031049 | 33/48 |
| 3 | 3.481445 | 3.462849 | −0.018596 | 30/48 |

Both seeds passed. Mean paired change −0.024823 BPB; conditional paired-repository 95% interval [−0.047941, −0.001988]. Sample: 1,536 of 351,212 eligible targets, 1,013,743 argument bytes. Frozen panel manifest SHA-256: `8986f73a2c1e4774ec861be29c3b39ada16873765d54e359435db22b235729a1`. Independent repositories, unchanged optimization seeds, no dev evaluation. Next: test role-weighted target counting and loss-path parity before considering GPU use.
