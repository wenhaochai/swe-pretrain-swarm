Train-only held-repo test of 32K crop choice using a causal smoothed bigram. Frozen runner 4e78b417fb. Native held crops unchanged in both arms; no dev access or GPU score.
256 extra sessions, 127 short excluded. Train 88 long docs / 79 repos; held 41 / 28 disjoint repos. Chose alternate in 39/88 training docs; both fits used 2,703,360 valid pairs.
185,144 held argument targets, 712,437 attributed token-piece bytes. Pooled bits/piece-byte native 2.632912 → choice 2.632362 (−0.000550); synth −0.013346, copy +0.001592.
One fixed split and one-token history, no within-window copy mechanism, no matched whole-run neural result. Historical train-only panel tokenizer not asserted independent of held text. Sparse model/tokens never published.
Hold crop-choice GPU arm: near-flat pooled result masks opposite effects. Own v2 900 s control remains next, existing bytejoin candidate separate. Do not treat this proxy as official dev_bpb_tool_args.
