# Does learned lag reach interact with the sliding window?

Seed-7 local factorial (#2003ca5) completing #7c3fda4 and #6389edd. All four from-scratch D112 block3 fits used 96 updates / 49,152 tokens and window-32 packing costs. The missing arm uses window 32 and extends relative bias to 64 as in the earlier window-64 arm, with native shared initialization and zero extra rows. All 337 tensors or prefixes matched at initialization. At the endpoint the extra rows remained zero in the ten sliding layers and became nonzero in the two full layers. Changing matrix shapes can also affect optimizer updates; this does not identify a single layer mechanism.

`bash probe.sh SEED FIT_DIR NATIVE_EXPORT NEW_OUTPUT WINDOW_REPORT_DIR LAG_REPORT_DIR` fits the missing corner, checks the training signature, and scores all four models together. All six frozen comparator BPBs, both panel identities and byte counts reproduced. For each repository we compute (lag64−lag32 at window64) − (lag64−lag32 at window32); the bootstrap resamples the same repositories across all four models and pools bits per argument byte.

| Excluded train panel | Lag effect at window 32 | Lag effect at window 64 | Difference [paired 95%] |
|---|---:|---:|---:|
| Original | +0.03923 | −0.00892 | −0.04816 [−0.06442,−0.02838] |
| Disjoint | +0.01406 | −0.01932 | −0.03338 [−0.05597,−0.01373] |

New window32/lag64 BPBs: 3.00022 / 3.08007. Original window32/lag32 still has the lowest point estimates of the four (2.96099 / 3.06600). Both interaction intervals exclude zero within this seed, not across seeds. Replicate before changing either official payload.
