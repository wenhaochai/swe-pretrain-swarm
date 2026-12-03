# Argument focus versus auxiliary next-token supervision

Does background language modeling help the argument metric after accounting for its share of the training loss? Compare constant background weights **0.11, 0.22 and 0.44** (half, same, double). Every argument label has weight 1; omitted labels retain 0. No change to sampled examples, label masks, total positions, inference or model capacity. Cross entropy is divided by **the sum of the active weights in that minibatch** before joint gradient clipping and AdamW. Thus halving background emphasis increases relative argument emphasis; it is not half the learning rate or half as many nonargument tokens. This intervention is during training only. At evaluation every arm outputs ordinary next-token logits at every position.

Six width-32, six-layer H2a models trained from scratch; seeds 46211/46212, two 160-position windows/update, learned hash entries, projection at `0.5/sqrt(160)` times base AdamW rate .002. Original 14 fit-disjoint training repos: 3924 literal argument bytes and 12746 other non-EOS targets. Transfer panel: 32 other repos, 7962 argument bytes and 29702 other targets. Seeds and arms share each panel. Both panels have been used before, not blind dev estimates; keep results separate. No dev reads, external data, weights or fitted assets in these artifacts.

`run.py` pins the parent transfer experiment and replaces its training weight tensor only on the `0.22` mask. Fresh 0.22 controls must match both panels' earlier checked per-repo scores at 32/96/256 (552 bit sums). `check.py` checks schedule identities, scheduled counts, denominator vectors and all endpoint contrasts. Primary measure: pooled argument BPB at 256 on the 32-repo panel in each seed. Secondary measures: original panel, earlier checkpoints, other-token BPT and repo wins. Leave-one-repo-out range is a sensitivity check, not uncertainty across samples. Negative changes indicate lower loss; never combine BPB and BPT directly.

The production optimizer uses nine categories, multiple heads/losses, annealing, a different data distribution and different absolute rates. Mapping a local 0.11 background weight directly onto any one production CLI default is not justified. Equal updates are not H100 timing. Jobs 4 and 5 are unchanged.

Reproduce on the original workspace: `timeout 1300 taskset -c CPU python3 -IB /workspace/hydra-otherweight46/run.py NEW_JSON SEED CONDITION`; use CPUs 25/29 (half), 34/35 (same), 37/39 (double), seeds respectively 46211/46212. Run `python3 -IB /workspace/hydra-otherweight46/check.py` on the six completed JSONs. The dependency is `sr-46/hash-depth-controls@3a9f4b41`; the scripts record hashes and per-repo aggregates, not fitted models or training text.

## Results

Six workers exited zero. Control replays exact (552 sums). Same updates and targets in all three conditions within each seed: 21,399/21,930 scheduled argument labels and 59,497/58,966 other active labels respectively, counting repeats. The 32-repo transfer panel gives the following deltas versus .22. Seed order 46211 / 46212; negative favors the modified arm.

| Updates | Half: argument BPB | Double: argument BPB |
|---:|---:|---:|
|32|−.046092 / −.024654|+.046748 / +.053522|
|96|−.014410 / −.020622|+.049922 / +.035789|
|256|+.000772 / +.001881|+.022291 / −.000384|

At step 256 halving wins 18/32 and 17/32 repos but loses the **byte-pooled** argument comparison by small margins; deleting one repo changes the sign in 6/32 or 1/32 cases. It increases other-token BPT by .269100/.292518 and loses on other tokens in all 32 repos in both seeds. On the original panel argument signs split (−.026186/+.001061). Doubling at 256 has mixed argument effects on transfer, with substantial other-token gains (−.241598/−.172611 BPT). See contrasts.txt for every checkpoint and bucket. Do not promote a constant weight change: early argument gains from halving do not persist on the primary panel. A schedule that changes only late emphasis is a separate hypothesis, not a result of this screen.
