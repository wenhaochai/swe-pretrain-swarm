# Extend learned relative-lag reach at fixed window 64

Local from-scratch D112 block3/96 experiment (#6389edd), building on #7c3fda4. Both fits use a 64-token content window, window-32 packing costs, full attention at 5/11, and the native objective. The candidate extends learned position bias from lags 0–31 to 0–63 in **all** layers. After native initialization it appends 32 zero rows to each of the twelve projections (+3,072 weights). All common initial tensors or prefixes matched bitwise; logits on a synthetic 96-token sequence matched exactly. The changed matrix shapes also change what the optimizer updates, so this is a training treatment, not an inference-only bias toggle.

`bash probe.sh SEED FIT_DIR WINDOW64_LAG32_EXPORT NEW_DIR PREVIOUS_WINDOW_REPORT_DIR` fits and scores the extension. Seed 7 passed the 96-step / 49,152-token, tokenizer, schedule and config gates. Every added row became nonzero. Both previous window-64 controls and panel hashes reproduced.

| Excluded train panel | Lag 32 | Lag 64 | 64 − 32 BPB [paired repo-bootstrap 95%] | Repos favoring 64 |
|---|---:|---:|---:|---:|
| Original | 3.00403 | 2.99511 | −0.00892 [−0.01999,+0.00539] | 20/32 |
| Disjoint | 3.09552 | 3.07620 | −0.01932 [−0.03143,−0.00930] | 24/32 |

At fixed window 64 the extension helped on both point estimates, with only the disjoint interval excluding zero. It did not beat the earlier smaller window32/lag32 baseline (2.96099 / 3.06600). Replicate at seed 19 before promotion; no evidence on timed H100 throughput or official dev.
