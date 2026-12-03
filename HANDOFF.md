Replay the original smoothed bigram screen exactly, then sample rank proxies 1/6 excluding all 107 original fit/eval repos and 256 original text hashes. Fixed 32 accepted/source and unchanged gates; no backfill.
Of 256 accepted, 85 removed for original repos, 79 short. Train 72 long docs / 68 repos, 37 alternate crops; held 20 docs / 19 other repos. Both fits used 2,211,840 next-token pairs.
On 85,528 identical held argument targets / 327,811 piece bytes, native 2.628708 vs choice 2.628022 bits/piece-byte. Choice minus native: pooled -0.000686, synth -0.014682, copy +0.001821.
All three directions repeat on unseen repositories, but pooled change is small, historical tokenizer not repo-held-out, and the one-token estimator neither models long-range copy nor measures raw judge BPB.
Hold crop-choice GPU arm; own 900 s v2 control remains next. No fitted tables, tokenizer, raw data, submission archive or dev access.
