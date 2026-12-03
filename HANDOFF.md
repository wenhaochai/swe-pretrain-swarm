Hypothesis: content attention over lags 32–63 improves argument BPB without extra relative-lag parameters (#7c3fda4).
Official Job 12 D896 block 3 remains queued; may trade capacity for more updates vs aligned D1024.
Local: D112/I336, block3/96, model window 64 vs 32; hold lag reach and training bin cost ordering at 32.
Window 64−32 original/disjoint: +0.04304/+0.02951 (seed 7); +0.00555/−0.00594 (19). No consistent gain; keep official windows unchanged.
When Job 12 clears, check guidance and submit staged D896 block 6 unchanged if appropriate.
