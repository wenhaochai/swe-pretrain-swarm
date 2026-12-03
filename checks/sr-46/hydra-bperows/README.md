# Does the byte-model result survive subword tokenization?

At fixed total width 160, increasing the row ceiling from 4096 to 6144 did not help both seeds on the Stage-5 S2 subword panel:

| Seed | 4096 rows | 6144 rows | Delta BPB | Repos better at 6144 |
|---|---:|---:|---:|---:|
| 46211 | 3.109107 | 3.112569 | +0.003462 | 4/14 |
| 46212 | 3.065989 | 3.053191 | −0.012798 | 12/14 |

Averaging the paired deltas gives −0.004668 BPB, versus −0.024630 and two matching signs in the fresh-repo byte experiment. Do not infer the interaction is caused by tokenization: the panel, context, supervision weights, schedules and seeds differ. This is also *not* the timed-out 12-layer comparison; this new test trains a six-layer width-32 trunk, uses 6144×160 rather than 8192×80, and fits a 2048-token training-only subword tokenizer. The production job-5 BPE and full scale remain untested on this factor.

32 updates × 2 windows × 160 input tokens per arm; identical schedules, non-memory tensors, and initial logits within seed. 152 optimizer-training repos, 1,469 fit windows, 14 held-out training repos, 1,562 masked subword targets / 3,924 literal argument bytes in total. Complete assistant/tool-call spans parsed before crop; per-repo losses summed over identical validation windows up to 1023 input tokens. Larger tables add parameters; this is not a fixed-budget trade. No checkpoint was produced for this accuracy screen.

Run `python3 -I -B run.py NEW_JSON` in the original Stage-5 workspace layout. `python3 -I -B verify.py paired.json` reconstructs both comparisons from the stored 14 bit sums. Separately, `smoke.json` records the two-rank CPU/Gloo train, save, reload, and judge checks with `--ngram_rows 6144` on the unmodified job-5 source. The smoke verifies the option works on a fixture, not its H100 speed or quality. No change to job 5.
