# Fresh-repository confirmation: direct neural copy loss

**Question fixed before scoring:** At update 256 on 32 fresh training-corpus repositories, does weakening copying only after two conflicting successors lower literal argument bits/byte against *both* fixed .8 and fixed .2? Update 96, agree-only and other non-EOS bits/target are secondary. This is a deterministic short-window scratch-model panel; the two seeds are not independent samples of repositories. It is not a dev or full-context estimate.

## Verified result

**Conflict-only beat both fixed weights on fresh argument BPB at update 256 in both seeds.** In the table, Δ is conflict-only minus comparator, so negative is better. W/T/L are paired repo wins/ties/losses on arguments.

| Seed | Conflict-only arg BPB | Δ vs .8 | W/T/L vs .8 | Δ vs .2 | W/T/L vs .2 | Other BPT Δ vs .8 | Other BPT Δ vs .2 |
|---|---:|---:|:---:|---:|:---:|---:|---:|
| 46211 | 0.9122392 | −0.0116881 | 25/7/0 | −0.0922980 | 31/0/1 | −0.0726124 | −0.3697127 |
| 46212 | 0.9154256 | −0.0116439 | 24/7/1 | −0.0898397 | 31/0/1 | −0.0744621 | −0.3332467 |

On other tokens, conflict-only beat both fixed weights on 32/32 repos in both seeds. At 96 it also beat both fixed weights on both pooled metrics. By contrast, at 256 agree-only beat fixed .2 but **lost to fixed .8 on arguments** (+0.0224202 / +0.0216844 BPB), despite improving other-token BPT (−0.0270279 / −0.0370360). Against .8, weakening first matches as well as conflicts protected more misses, but paid more on correct argument predictions than it saved.

The 32 fresh windows contain 7,456 literal argument bytes, 2,791 argument targets and 29,913 other non-EOS targets. Only 59 argument targets had conflicting successors: 50 misses and 9 hits. Against .8 this saved exactly 100 bits on misses, at a measured hit cost of 12.853865 / 13.183237 bits at update 256 (maximum 18 bits). The realized pooled BPB changes fall inside the same analytic interval [−0.0134120, −0.0109979]. On other tokens the 1,385 conflict misses saved 2,770 bits, with 362 hits costing 597.943933 / 542.616030 bits (maximum 724). These counts describe this panel, not a prevalence estimate for longer windows.

The first 78 eligible rows from offset 1800 yielded the 32 fresh repositories (32 distinct values of each field, 64 strings in their alias union). Their observed alias union intersected none of the 332 original aliases (166 repos), 64 old-transfer aliases (32 repos), or 24 diagnostic aliases (12 distinct `repo_key` and 12 distinct `repo` values). Both completed seeds reproduced all **336** pinned historical per-repo sums exactly. Timed harness durations were 418.3 / 424.7 seconds; both commands exited 0 within the external hard cap. The training runs did not access dev data, dispatch jobs or modify production archives.

## Design and matching

- One unbranched scratch trajectory per seed, 46211 on CPU 25 and 46212 on CPU 29. Both run for 256 updates with read-only scoring at 96 and 256. Each OS command has a hard 1,800-second limit. No checkpoints or trained/fitted objects are saved.
- `run.py` checks SHA-256 of the inherited transfer, causal copy, lookup, confidence-tag and diagnostic selection code, and both relevant historical results for each run. The transfer harness pins its S2 base, which pins the Stage-5 loader. The unchanged S2 tokenizer (V=2048), original 14-way repository holdout, 1,469 fit windows, batch size 2, context 160, seeded schedules, six-layer width-32 H2a model, and scaled projection AdamW setup are reused. Only held-out docs are appended *after* tokenizer fitting, not to training. No gate sees the evaluation mask or true label when choosing its candidate or weight.
- Eligible rows have at least 1,024 characters of text. Keep original S2 eligible `[220,460)` and exclude every repository used by that loader, not just repositories producing complete fit windows. Rebuild the old 32 from eligible `[960,1600)` with the original selection code; check the in-memory sorted-key digest against pinned history, then discard those docs. Rebuild the exact pinned full-text selection of the 12 diagnostic holdouts from the first 768 **raw** rows, using its `repo_key`, size, hash-side, and text deduplication rules. Cross-check each selected diagnostic session's literal argument bytes with pinned diagnostic history. No diagnostic indices or keys are exported.
- Fresh selection uses eligible `[1800,3000)` only, in order. Require nonempty `repo` and `repo_key`, a parsed assistant tool argument and no alias overlap. Use `strip().casefold()` on both fields; compare each candidate's union of both strings against the unions for original rows, selected old transfer rows, diagnostic holdouts, and earlier fresh selections. This checks equality of observed normalized aliases, not unknown external renames. Select one row per repository; no loading extra repositories to replace unfavorable scores. All code and aggregates produced by this study are local to this folder.
- Complete roles, calls and arguments are parsed **before** cropping. Inherit the crop (start up to 256 characters before the first argument; at most 20,480 characters), unbroken decoded-character boundaries, first qualifying held-out block (up to 1,023 lexical tokens plus a separator), causal shift, and literal UTF-8 `span_bytes` accounting. Token zero is context only. Other targets exclude arguments and EOS. Report total bits divided by total literal argument bytes or total other targets, not unweighted averages of repository rates. Lower is better; repo wins/ties/losses compare matched bit sums using the same denominator per repo. BPB and BPT must not be added.
- Each window starts empty. At each non-EOS input, register that input as the successor of earlier suffixes, then query longest matching suffix (8,4,2); EOS clears history. Candidate is the latest observed successor. `first` has one observation, `agree`/`conflict` compare the two most recent observations of that **same suffix**. A common candidate and common neural forward pass serve every arm; the candidates/order are also checked pointwise against the pinned historical lookup. `raw` is unmodified. On active predictions, fixed weights are .2 or .8; **conflict-only** uses .2 on conflict and .8 otherwise; **agree-only** uses .8 on agreement and .2 otherwise. All arms use raw neural probabilities when inactive.
- For neural target probability `p`, the readout probability is `(1-w)*p + w*hit`. On a downweighted miss, changing .8 to .2 quadruples that probability, so the contrast (gate minus .8) is exactly **−2 bits**. On a downweighted hit, the cost is `log2((.8+.2*p)/(.2+.8*p))`, between **0 and 2 bits**. Unchanged rows contribute zero. The runner checks every scored row within 1e-12 bits; the checker sums saved miss and paid hit bits by confidence and reconciles them with the independently accumulated arm differences. This is measured neural NLL, not a wrong-copy floor.

## Files and reproduction

`46211.json` and `46212.json` contain only aggregate bit sums and counts, with anonymous matched repository order on each panel. `groups` contains row counts, hits, and separate realized hit/miss contrasts in bits for both gates versus .8, per seed/age/bucket/confidence. Inactive rows have zero hits and contribute zero to both contrasts; they are not wrong active predictions. `controls` contains the original-panel raw/.2/.8 sums. `verification.txt` is the actual standard output of the checker: all pooled rates, paired contrasts, and decompositions. No token IDs, raw text, repo names/keys, fitted parameters, dev data or per-token traces are needed to check these results.

Verify the supplied aggregates anywhere with standard-library Python, without the training corpus or any prior study:

```
python3 -IB checks/sr-46/hydra-conflictconfirm/check.py
```

The checker contains canonical SHA-256 fingerprints computed independently from the pinned historical raw/.2/.8 arrays for each seed and age. During training, the runner also compares all individual bit sums by exact equality to `/workspace/hydra-copystrength46/{seed}.json` on the original panel (14 repos × 2 buckets × 3 controls × 2 ages × 2 seeds). Counts, rates, repo wins and group bounds can all be recomputed without repo identities.

To reproduce training, copy `run.py` and `check.py` to an empty results directory on the original workspace with the pinned harnesses and `/data/train` available. Set `STUDY` to that new directory. Outputs must not exist. Run in two terminals:

```
timeout -s KILL 1800 taskset -c 25 python3 -IB "$STUDY/run.py" "$STUDY/46211.json" 46211
timeout -s KILL 1800 taskset -c 29 python3 -IB "$STUDY/run.py" "$STUDY/46212.json" 46212
python3 -IB "$STUDY/check.py"
```
