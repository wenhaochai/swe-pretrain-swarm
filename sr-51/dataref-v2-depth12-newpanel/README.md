# Disjoint repository replication of the 12-layer v2 selector test
Builds-on: sr-51/dataref-v2-window-depth12@d277a12ad and sr-51/dataref-window-newpanel@6799bc38a.

Issue 145067a. Change only the TRAIN fixture and held repository panel from the preceding 12L comparison. Run the pinned original depth harness on the existing hash-verified disjoint panel (96 distinct fit repos; 48 held repos), seeds 10/11, four fresh fits, each 128 updates/65536 tokens at T256/B2, D64. Recheck that neither set overlaps either old set. Require both new seed deltas strictly below zero for replication. Report per-seed byte-pooled held-TRAIN argument BPB and joint paired-repo bootstrap conditional on this panel/seeds. Same seeds, not four independent seeds across the studies. No official archive, queue action or architecture change. Scratch in /tmp/sr51-v2-depth12-newpanel-v1.

## Result: direction replicated, effect smaller on disjoint data

Seed 10 stock 3.885985 → selector 3.855761 (−0.030224; 25/48 repos improved); seed 11 3.891409 → 3.823335 (−0.068074; 30/48). Mean byte-pooled held-TRAIN argument BPB difference −0.049149; conditional 95% paired-repository bootstrap interval [−0.095744,−0.002118]. Both configuration/scoring checks passed, 768 sampled targets per seed, 945928 argument bytes. The mean improvement is smaller than the original panel's 0.141433; both fit and held data changed. This meets the two-negative-delta gate, not an H100 speed or official dev result. No change to staged archives.
