# Extend learned relative-lag reach at fixed window 64

Local from-scratch D112 block3/96 experiment (#6389edd), building on #7c3fda4. Both fits use a 64-token content window, window-32 packing costs, full attention at 5/11, and the native objective. The candidate extends learned position bias from lags 0–31 to 0–63 in **all** layers. After native initialization it appends 32 zero rows to each of the twelve projections (+3,072 weights). All common initial tensors or prefixes matched bitwise; logits on a synthetic 96-token sequence matched exactly. The changed matrix shapes also change what the optimizer updates, so this is a training treatment, not an inference-only bias toggle.

`bash probe.sh SEED FIT_DIR WINDOW64_LAG32_EXPORT NEW_DIR PREVIOUS_WINDOW_REPORT_DIR` fits and scores the extension. Seed 7 passed the 96-step / 49,152-token, tokenizer, schedule and config gates. Every added row became nonzero. Both previous window-64 controls and panel hashes reproduced.

| Excluded train panel | Lag 32 | Lag 64 | 64 − 32 BPB [paired repo-bootstrap 95%] | Repos favoring 64 |
|---|---:|---:|---:|---:|
| Original | 3.00403 | 2.99511 | −0.00892 [−0.01999,+0.00539] | 20/32 |
| Disjoint | 3.09552 | 3.07620 | −0.01932 [−0.03143,−0.00930] | 24/32 |

At fixed window 64 the extension helped on both point estimates, with only the disjoint interval excluding zero. It did not beat the earlier smaller window32/lag32 baseline (2.96099 / 3.06600). Replicate at seed 19 before promotion; no evidence on timed H100 throughput or official dev.

**Seed 19 replication.** All 337 shared initial tensors or prefixes matched, and the 96-token synthetic logits matched exactly. The fit completed 96 updates / 49,152 tokens and every added row became nonzero. Both frozen lag-32 BPBs and panel hashes reproduced.

| Panel | Lag 32 | Lag 64 | 64 − 32 BPB [paired repo-bootstrap 95%] | Repos favoring 64 |
|---|---:|---:|---:|---:|
| Original | 3.00912 | 2.99522 | −0.01389 [−0.03129,+0.00594] | 14/32 |
| Disjoint | 3.11506 | 3.11853 | +0.00347 [−0.00919,+0.01795] | 10/32 |

The original-panel pooled gain repeated, but neither seed's original-panel interval excludes zero. The disjoint-panel improvement at seed 7 reversed at seed 19. At seed 19 the combined window64/lag64 endpoint happens to beat window32/lag32 (3.00356 / 3.12100) on both point estimates, unlike seed 7; that comparison changes both settings and cannot isolate the lag treatment. Keep official payloads unchanged.
