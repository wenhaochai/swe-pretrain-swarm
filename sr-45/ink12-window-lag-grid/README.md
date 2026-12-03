# Does learned lag reach interact with the sliding window?

Seed-7 local factorial (#2003ca5) completing #7c3fda4 and #6389edd. All four from-scratch D112 block3 fits used 96 updates / 49,152 tokens and window-32 packing costs. The missing arm uses window 32 and extends relative bias to 64 as in the earlier window-64 arm, with native shared initialization and zero extra rows. All 337 tensors or prefixes matched at initialization. At the endpoint the extra rows remained zero in the ten sliding layers and became nonzero in the two full layers. Changing matrix shapes can also affect optimizer updates; this does not identify a single layer mechanism.

`bash probe.sh SEED FIT_DIR NATIVE_EXPORT NEW_OUTPUT WINDOW_REPORT_DIR LAG_REPORT_DIR` fits the missing corner, checks the training signature, and scores all four models together. All six frozen comparator BPBs, both panel identities and byte counts reproduced. For each repository we compute (lag64−lag32 at window64) − (lag64−lag32 at window32); the bootstrap resamples the same repositories across all four models and pools bits per argument byte.

| Excluded train panel | Lag effect at window 32 | Lag effect at window 64 | Difference [paired 95%] |
|---|---:|---:|---:|
| Original | +0.03923 | −0.00892 | −0.04816 [−0.06442,−0.02838] |
| Disjoint | +0.01406 | −0.01932 | −0.03338 [−0.05597,−0.01373] |

New window32/lag64 BPBs: 3.00022 / 3.08007. Original window32/lag32 still has the lowest point estimates of the four (2.96099 / 3.06600). Both interaction intervals exclude zero within this seed, not across seeds. Replicate before changing either official payload.

## Seed 19 replication

The window32/lag64 arm reached 96 steps / 49,152 tokens, with raw-final export. Shared initialization and far-row activation checks passed as at seed 7. The three frozen arms reproduced all six prior panel scores exactly. New-arm BPB: 2.995860 on the original 16,736 argument bytes and 3.111044 on the disjoint 13,584 bytes.

| Panel | Lag effect at window 32 [paired 95%] | Lag effect at window 64 [paired 95%] | Difference [paired 95%] |
|---|---:|---:|---:|
| Original | −0.00770 [−0.02452,+0.00810] | −0.01389 [−0.03129,+0.00594] | −0.00619 [−0.03584,+0.02597] |
| Disjoint | −0.00995 [−0.02317,+0.00566] | +0.00347 [−0.00919,+0.01795] | +0.01342 [−0.00821,+0.03422] |

The negative seed-7 interaction shrank on the original panel and reversed on the disjoint panel. Both seed-19 intervals span zero. These intervals resample repositories conditional on the fits, not training seeds. No reproducible reason to couple a larger window with longer learned bias; leave the official comparison unchanged.
